#include "halo_bed_codec.hpp"

#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_lzma.hpp"
#include "halo_zstd.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace halo::bed {
namespace {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

constexpr std::uint8_t kModeBedBlock = 0;
constexpr std::uint8_t kModeBedGzip = 1;
constexpr std::uint8_t kModeBedIndexedMultiBlock = 2;

constexpr std::uint8_t kFmtGff = 1;
constexpr std::uint8_t kFmtBed = 2;
constexpr std::uint8_t kFmtPaf = 3;

constexpr std::uint64_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxStreamRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxRecords = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxGzipMembers = 524288U;
constexpr std::size_t kMaxGzipRecipesBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedBlockTargetBytes = 8ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedMinRawBytes = 16ULL * 1024ULL;
constexpr std::size_t kMaxMultiBlocks = 8192U;
constexpr std::size_t kMaxChroms = 1048576U;
constexpr std::size_t kMaxTemplates = 65536U;
constexpr std::size_t kMaxAttrKeys = 65536U;
constexpr std::size_t kZstdFastThreshold = 16U * 1024U;

[[noreturn]] void fail(const char* msg) {
    throw std::runtime_error(std::string("HBG1: ") + msg);
}

void need(bool cond, const char* msg) {
    if (!cond) fail(msg);
}

void put_u8(Bytes& out, std::uint8_t v) { out.push_back(v); }

void put_varint(Bytes& out, std::uint64_t v) {
    do {
        const std::uint8_t low = static_cast<std::uint8_t>(v & 0x7FU);
        v >>= 7U;
        out.push_back(static_cast<std::uint8_t>(low | (v ? 0x80U : 0U)));
    } while (v != 0U);
}

std::uint64_t zigzag_enc(std::int64_t v) noexcept {
    return (static_cast<std::uint64_t>(v) << 1U) ^ static_cast<std::uint64_t>(v >> 63);
}

std::int64_t zigzag_dec(std::uint64_t v) noexcept {
    return static_cast<std::int64_t>((v >> 1U) ^ (~(v & 1U) + 1U));
}

struct Reader {
    View data;
    std::size_t pos = 0;

    std::uint8_t u8() {
        need(pos < data.size(), "truncated u8");
        return data[pos++];
    }

    std::uint64_t varint(std::uint64_t limit = std::numeric_limits<std::uint64_t>::max()) {
        std::uint64_t v = 0;
        for (unsigned shift = 0; shift < 64; shift += 7) {
            const std::uint8_t b = u8();
            if (shift == 63 && (b & 0xFEU)) fail("varint overflow");
            v |= static_cast<std::uint64_t>(b & 0x7FU) << shift;
            if ((b & 0x80U) == 0U) {
                need(v <= limit, "varint exceeds bound");
                return v;
            }
        }
        fail("unterminated varint");
    }

    View take(std::size_t n) {
        need(n <= data.size() - pos, "truncated span");
        const View s = data.subspan(pos, n);
        pos += n;
        return s;
    }

    void finish() const {
        need(pos == data.size(), "trailing bytes in HBG1");
    }
};

void write_blob(Bytes& out, View raw, bool try_lzma = false) {
    if (raw.empty()) {
        put_u8(out, 0U);
        put_varint(out, 0U);
        put_varint(out, 0U);
        return;
    }
    halo::zstd::EncodeOptions opts{};
    if (raw.size() <= kZstdFastThreshold) opts.level = 19;
    else if (raw.size() <= 2U * 1024U * 1024U) opts.level = 9;
    else opts.level = 3;
    Bytes best;
    std::uint8_t best_tag = 0U;
    std::size_t best_size = raw.size();
    try {
        Bytes z = halo::zstd::compress(raw, opts);
        if (!z.empty() && z.size() < best_size) {
            best = std::move(z);
            best_tag = 1U;
            best_size = best.size();
        }
    } catch (...) {
    }
    if (try_lzma && raw.size() >= 1024U && raw.size() <= 16ULL * 1024ULL * 1024ULL) {
        try {
            halo::lzma::Options lopts{};
            lopts.dictionary_bytes = std::min<std::size_t>(8U * 1024U * 1024U, std::max<std::size_t>(65536U, raw.size()));
            lopts.search_depth = 32U;
            Bytes l = halo::lzma::encode(raw, lopts);
            if (!l.empty() && l.size() + 16U < best_size) {
                best = std::move(l);
                best_tag = 2U;
                best_size = best.size();
            }
        } catch (...) {
        }
    }
    if (best_tag != 0U) {
        put_u8(out, best_tag);
        put_varint(out, raw.size());
        put_varint(out, best.size());
        out.insert(out.end(), best.begin(), best.end());
    } else {
        put_u8(out, 0U);
        put_varint(out, raw.size());
        put_varint(out, raw.size());
        out.insert(out.end(), raw.begin(), raw.end());
    }
}

Bytes read_blob(Reader& r, std::size_t max_raw) {
    const std::uint8_t tag = r.u8();
    const std::size_t raw_len = static_cast<std::size_t>(r.varint(max_raw));
    const std::size_t comp_len = static_cast<std::size_t>(r.varint(max_raw + 65536U));
    const View comp = r.take(comp_len);
    if (tag == 0U) {
        need(comp_len == raw_len, "raw blob length mismatch");
        return Bytes(comp.begin(), comp.end());
    }
    if (tag == 1U) {
        Bytes dec = halo::zstd::decompress(comp);
        need(dec.size() == raw_len, "zstd blob length mismatch");
        return dec;
    }
    if (tag == 2U) {
        halo::lzma::Limits lim{};
        lim.output_bytes = raw_len;
        lim.dictionary_bytes = 64U * 1024U * 1024U;
        Bytes dec = halo::lzma::decode(comp, lim);
        need(dec.size() == raw_len, "lzma blob length mismatch");
        return dec;
    }
    fail("unknown blob compression tag");
}

struct LineSpan {
    std::size_t off = 0;
    std::size_t len = 0;       // payload bytes without EOL
    std::uint8_t eol = 0;      // 0 = LF, 1 = CRLF, 2 = NONE
};

bool next_line(View data, std::size_t& pos, LineSpan& out) noexcept {
    if (pos >= data.size()) return false;
    const std::size_t start = pos;
    const void* nl = std::memchr(data.data() + pos, '\n', data.size() - pos);
    if (!nl) {
        out = {start, data.size() - start, 2U};
        pos = data.size();
        return true;
    }
    const std::size_t nl_pos = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl) - data.data());
    if (nl_pos > start && data[nl_pos - 1U] == '\r') {
        out = {start, nl_pos - 1U - start, 1U};
    } else {
        out = {start, nl_pos - start, 0U};
    }
    pos = nl_pos + 1U;
    return true;
}

void append_eol(Bytes& out, std::uint8_t eol) {
    if (eol == 0U) {
        out.push_back('\n');
    } else if (eol == 1U) {
        out.push_back('\r');
        out.push_back('\n');
    }
}

bool parse_u64_strict(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty() || s.size() > 20U) return false;
    if (s.size() > 1U && s[0] == '0') return false;  // preserve leading zeros verbatim if any
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_u64_any(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty() || s.size() > 20U) return false;
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

void append_u64_ascii(Bytes& out, std::uint64_t v) {
    char buf[32];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        out.insert(out.end(), buf, ptr);
    }
}

bool chrom_matches(std::string_view a, std::string_view b) noexcept {
    if (a == b) return true;
    auto strip_chr = [](std::string_view s) noexcept {
        if (s.size() > 3U && (s[0] == 'c' || s[0] == 'C') &&
            (s[1] == 'h' || s[1] == 'H') && (s[2] == 'r' || s[2] == 'R')) {
            return s.substr(3U);
        }
        return s;
    };
    return strip_chr(a) == strip_chr(b);
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> cols;
    cols.reserve(12U);
    std::size_t cur = 0;
    while (cur <= line.size()) {
        const std::size_t tab = line.find('\t', cur);
        if (tab == std::string_view::npos) {
            cols.push_back(line.substr(cur));
            break;
        }
        cols.push_back(line.substr(cur, tab - cur));
        cur = tab + 1U;
    }
    return cols;
}

bool is_comment_or_track(std::string_view sv) noexcept {
    if (sv.empty()) return true;
    if (sv[0] == '#') return true;
    if (sv.size() >= 6U && sv.substr(0U, 6U) == "track ") return true;
    if (sv.size() >= 8U && sv.substr(0U, 8U) == "browser ") return true;
    return false;
}

bool looks_like_chrom_token(std::string_view c) noexcept {
    if (c.empty() || c.size() > 64U) return false;
    for (const char ch : c) {
        if (ch <= ' ' || ch == '\t' || ch == ',' || ch == '"' || ch == '\'') return false;
    }
    if (c.size() >= 3U && (c.substr(0U, 3U) == "chr" || c.substr(0U, 3U) == "Chr" || c.substr(0U, 3U) == "CHR")) {
        return true;
    }
    if (c.size() >= 3U && c[2] == '_' &&
        (c.substr(0U, 2U) == "NC" || c.substr(0U, 2U) == "NW" || c.substr(0U, 2U) == "NT" ||
         c.substr(0U, 2U) == "GL" || c.substr(0U, 2U) == "KI" || c.substr(0U, 2U) == "JH")) {
        return true;
    }
    if (c == "X" || c == "Y" || c == "M" || c == "MT") return true;
    if (c.size() <= 2U && c[0] >= '1' && c[0] <= '9' &&
        (c.size() == 1U || (c[1] >= '0' && c[1] <= '9'))) {
        return true;
    }
    return false;
}

// --- Format Detection (Zero False Positives) --------------------------------

std::uint8_t detect_plain_format(View data) noexcept {
    if (data.size() < 24U) return 0U;
    const std::size_t scan_limit = std::min<std::size_t>(data.size(), 256U * 1024U);
    bool saw_gff_hdr = false;
    bool saw_bed_hdr = false;
    std::size_t gff_ok = 0;
    std::size_t bed_ok = 0;
    std::size_t paf_ok = 0;
    std::size_t data_rows = 0;
    std::size_t chrom_like = 0;

    std::size_t pos = 0;
    while (pos < scan_limit && data_rows < 64U) {
        LineSpan ls{};
        if (!next_line(data, pos, ls)) break;
        if (pos == scan_limit && ls.eol == 2U && scan_limit < data.size()) break;  // partial line at scan_limit
        const std::string_view sv(reinterpret_cast<const char*>(data.data() + ls.off), ls.len);
        if (sv.empty()) continue;
        if (sv[0] == '#') {
            if (sv == "##FASTA") break;
            if (sv.find("##gff-version") == 0U || sv.find("##gtf-version") == 0U ||
                sv.find("##description: evidence-based annotation") == 0U ||
                sv.find("##provider: GENCODE") == 0U || sv.find("#!genome-build") == 0U) {
                saw_gff_hdr = true;
            }
            if (sv.find("##fileformat=VCF") == 0U) return 0U;  // leave VCF to HVC1
            continue;
        }
        if (sv.size() >= 6U && (sv.substr(0U, 6U) == "track " || sv.substr(0U, 8U) == "browser ")) {
            saw_bed_hdr = true;
            continue;
        }
        if (sv[0] == '@' || sv[0] == '>') return 0U;  // FASTQ/FASTA -> HFQ1

        const auto cols = split_tabs(sv);
        if (cols.size() < 3U) return 0U;
        ++data_rows;
        if (looks_like_chrom_token(cols[0])) ++chrom_like;

        // Check GFF3 / GTF (exactly 9 cols, start <= end, strand, phase)
        if (cols.size() == 9U) {
            std::uint64_t st = 0, en = 0;
            const bool strand_ok = cols[6].size() == 1U &&
                (cols[6][0] == '+' || cols[6][0] == '-' || cols[6][0] == '.' || cols[6][0] == '?');
            const bool phase_ok = cols[7].size() == 1U &&
                (cols[7][0] == '.' || cols[7][0] == '0' || cols[7][0] == '1' || cols[7][0] == '2');
            if (parse_u64_strict(cols[3], st) && parse_u64_strict(cols[4], en) &&
                st >= 1U && en >= st && strand_ok && phase_ok) {
                ++gff_ok;
            }
        }
        // Check PAF (>= 12 cols, qlen/qstart/qend, strand +/-, tlen/tstart/tend, nmatch/alen/mapq)
        if (cols.size() >= 12U) {
            std::uint64_t v1 = 0, v2 = 0, v3 = 0, v6 = 0, v7 = 0, v8 = 0, v9 = 0, v10 = 0, v11 = 0;
            const bool st_ok = cols[4].size() == 1U && (cols[4][0] == '+' || cols[4][0] == '-');
            if (st_ok && parse_u64_strict(cols[1], v1) && parse_u64_strict(cols[2], v2) &&
                parse_u64_strict(cols[3], v3) && v3 >= v2 && v1 >= v3 &&
                parse_u64_strict(cols[6], v6) && parse_u64_strict(cols[7], v7) &&
                parse_u64_strict(cols[8], v8) && v8 >= v7 && v6 >= v8 &&
                parse_u64_strict(cols[9], v9) && parse_u64_strict(cols[10], v10) &&
                parse_u64_strict(cols[11], v11) && v11 <= 255U) {
                ++paf_ok;
            }
        }
        // Check BED (3..12 cols, chromStart <= chromEnd, optional col 5 strand)
        if (cols.size() >= 3U && cols.size() <= 12U) {
            std::uint64_t st = 0, en = 0;
            bool ok = parse_u64_strict(cols[1], st) && parse_u64_strict(cols[2], en) && en >= st;
            if (ok && cols.size() >= 6U) {
                ok = (cols[5].size() == 1U && (cols[5][0] == '+' || cols[5][0] == '-' || cols[5][0] == '.'));
            }
            if (ok) ++bed_ok;
        }
    }

    if (data_rows == 0U) return 0U;
    if (gff_ok == data_rows && (data_rows >= 4U || (saw_gff_hdr && data_rows >= 2U))) return kFmtGff;
    if (paf_ok == data_rows && data_rows >= 4U) return kFmtPaf;
    if (bed_ok == data_rows && (data_rows >= 8U || (saw_bed_hdr && data_rows >= 2U)) &&
        (saw_bed_hdr || chrom_like * 2U >= data_rows)) {
        return kFmtBed;
    }
    return 0U;
}

std::optional<std::size_t> parse_gzip_header(View data, std::size_t off) noexcept {
    if (off + 10U > data.size()) return std::nullopt;
    if (data[off] != 0x1FU || data[off + 1U] != 0x8BU || data[off + 2U] != 0x08U) return std::nullopt;
    const std::uint8_t flg = data[off + 3U];
    if ((flg & 0xE0U) != 0U) return std::nullopt;
    std::size_t p = off + 10U;
    if (flg & 0x04U) {
        if (p + 2U > data.size()) return std::nullopt;
        const std::size_t xlen = static_cast<std::size_t>(data[p]) | (static_cast<std::size_t>(data[p + 1U]) << 8U);
        p += 2U;
        if (p + xlen > data.size()) return std::nullopt;
        p += xlen;
    }
    if (flg & 0x08U) {
        while (p < data.size() && data[p] != 0U) ++p;
        if (p >= data.size()) return std::nullopt;
        ++p;
    }
    if (flg & 0x10U) {
        while (p < data.size() && data[p] != 0U) ++p;
        if (p >= data.size()) return std::nullopt;
        ++p;
    }
    if (flg & 0x02U) {
        if (p + 2U > data.size()) return std::nullopt;
        p += 2U;
    }
    return p;
}

bool sniff_gzip_bed(View data) noexcept {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return false;
    Bytes sample;
    std::size_t p = 0;
    std::size_t members = 0;
    while (p < data.size() && sample.size() < 256U * 1024U && members < 16U) {
        const auto h = parse_gzip_header(data, p);
        if (!h) break;
        const std::size_t room = data.size() - *h;
        auto inf = halo::deflate_replay::inflate(data.subspan(*h, room), 256U * 1024U);
        if (!inf || inf->bytes.empty()) {
            // Single large member > 256 KiB: try up to 4 MiB just for prefix sniff
            if (members == 0U) {
                inf = halo::deflate_replay::inflate(data.subspan(*h, room), 8U * 1024U * 1024U);
            }
            if (!inf || inf->bytes.empty()) return false;
        }
        const std::size_t take_n = std::min<std::size_t>(inf->bytes.size(), 256U * 1024U - sample.size());
        sample.insert(sample.end(), inf->bytes.begin(), inf->bytes.begin() + static_cast<std::ptrdiff_t>(take_n));
        const std::size_t trailer = *h + inf->consumed;
        if (inf->consumed == 0U || trailer + 8U > data.size()) break;
        p = trailer + 8U;
        ++members;
    }
    return detect_plain_format(sample) != 0U;
}

// --- Pure-Integer String Dictionary + Bit Writer/Reader ---------------------

struct StringDict {
    std::unordered_map<std::string, std::uint32_t> map;
    std::vector<std::string> items;

    std::uint32_t intern(std::string_view sv) {
        std::string key(sv);
        const auto it = map.find(key);
        if (it != map.end()) return it->second;
        const std::uint32_t id = static_cast<std::uint32_t>(items.size());
        map.emplace(key, id);
        items.push_back(std::move(key));
        return id;
    }

    Bytes serialize() const {
        Bytes out;
        put_varint(out, items.size());
        for (const auto& s : items) {
            put_varint(out, s.size());
            out.insert(out.end(), s.begin(), s.end());
        }
        return out;
    }
};

std::vector<std::string> deserialize_dict(View blob, std::size_t max_entries) {
    Reader r{blob, 0U};
    const std::size_t n = static_cast<std::size_t>(r.varint(max_entries));
    std::vector<std::string> items;
    items.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t len = static_cast<std::size_t>(r.varint(64U * 1024U * 1024U));
        const View v = r.take(len);
        items.emplace_back(reinterpret_cast<const char*>(v.data()), v.size());
    }
    r.finish();
    return items;
}

struct BitPacker {
    Bytes bytes;
    std::uint8_t cur = 0;
    unsigned bit = 0;

    void push(bool b) {
        if (b) cur |= static_cast<std::uint8_t>(1U << bit);
        if (++bit == 8U) {
            bytes.push_back(cur);
            cur = 0;
            bit = 0;
        }
    }

    void flush() {
        if (bit > 0U) {
            bytes.push_back(cur);
            cur = 0;
            bit = 0;
        }
    }
};

struct BitUnpacker {
    View bytes;
    std::size_t idx = 0;
    unsigned bit = 0;

    bool next() {
        need(idx < bytes.size(), "truncated bit stream");
        const bool b = ((bytes[idx] >> bit) & 1U) != 0U;
        if (++bit == 8U) {
            bit = 0;
            ++idx;
        }
        return b;
    }
};

// --- GFF3/GTF Per-Key Template + Consecutive-Row Carryover Engine -----------
// Losslessly parses attribute strings like:
//   GTF:  gene_id "ENSG00000223972.6"; transcript_id "ENST00000456328.2"; exon_number 1;
//   GFF3: ID=exon:1;Parent=tx:1;gene_name=DDX11L2
// Splits into:
//   - template string (literal keys/spaces/semicolons + 0x01 value slots)
//   - per-key 1-bit `same_as_prev` carryover bitmap
//   - per-key stream of changed values
// Any unparseable/exotic attribute line falls back to a 0-slot raw-value slot (100% lossless).

constexpr char kSlotSentinel = '\x01';

bool is_attr_key_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' || c == ':';
}

struct AttrTemplate {
    std::string skeleton;
    std::vector<std::uint32_t> key_ids;
};

struct AttrColumnEncoder {
    std::unordered_map<std::string, std::uint32_t> key_map;
    std::vector<std::string> keys;
    std::vector<std::string> prev_val;
    std::vector<BitPacker> same_bits;
    std::vector<Bytes> val_streams;

    std::unordered_map<std::string, std::uint32_t> tpl_map;
    std::vector<AttrTemplate> templates;
    Bytes row_tpl_ids;

    std::uint32_t intern_key(std::string_view k) {
        std::string ks(k);
        const auto it = key_map.find(ks);
        if (it != key_map.end()) return it->second;
        need(keys.size() < kMaxAttrKeys, "too many attribute keys");
        const std::uint32_t id = static_cast<std::uint32_t>(keys.size());
        key_map.emplace(ks, id);
        keys.push_back(std::move(ks));
        prev_val.emplace_back();
        same_bits.emplace_back();
        val_streams.emplace_back();
        return id;
    }

    void add_row(std::string_view attr) {
        // Fallback sentinel if attribute contains our internal 0x01 marker
        bool can_parse = (attr.find(kSlotSentinel) == std::string_view::npos);
        std::string skel;
        std::vector<std::uint32_t> row_keys;
        std::vector<std::string_view> row_vals;
        if (can_parse) {
            skel.reserve(attr.size());
            std::size_t pos = 0;
            while (pos < attr.size()) {
                // Find next ';' outside double quotes
                bool in_q = false;
                std::size_t seg_end = pos;
                while (seg_end < attr.size()) {
                    const char ch = attr[seg_end];
                    if (ch == '"') in_q = !in_q;
                    else if (ch == ';' && !in_q) break;
                    ++seg_end;
                }
                const bool has_semi = (seg_end < attr.size());
                const std::string_view seg = attr.substr(pos, seg_end - pos);

                // Leading spaces inside segment
                std::size_t ws = 0;
                while (ws < seg.size() && (seg[ws] == ' ' || seg[ws] == '\t')) ++ws;
                skel.append(seg.substr(0U, ws));

                const std::string_view body = seg.substr(ws);
                if (!body.empty()) {
                    std::size_t klen = 0;
                    while (klen < body.size() && is_attr_key_char(body[klen])) ++klen;
                    if (klen > 0U && klen + 1U < body.size() &&
                        (body[klen] == '=' || body[klen] == ' ') &&
                        row_keys.size() < 64U) {
                        const std::string_view key_sv = body.substr(0U, klen);
                        const char sep = body[klen];
                        const std::string_view val_sv = body.substr(klen + 1U);
                        skel.append(key_sv);
                        skel.push_back(sep);
                        skel.push_back(kSlotSentinel);
                        row_keys.push_back(intern_key(key_sv));
                        row_vals.push_back(val_sv);
                    } else {
                        can_parse = false;
                        break;
                    }
                }
                if (has_semi) skel.push_back(';');
                pos = has_semi ? (seg_end + 1U) : seg_end;
            }
        }

        if (!can_parse || tpl_map.size() >= kMaxTemplates) {
            // Raw literal fallback slot under special key "__raw__"
            skel.clear();
            skel.push_back(kSlotSentinel);
            row_keys.clear();
            row_vals.clear();
            row_keys.push_back(intern_key("__raw__"));
            row_vals.push_back(attr);
        }

        std::uint32_t tid = 0;
        const auto tit = tpl_map.find(skel);
        if (tit == tpl_map.end()) {
            tid = static_cast<std::uint32_t>(templates.size());
            tpl_map.emplace(skel, tid);
            templates.push_back({std::move(skel), row_keys});
        } else {
            tid = tit->second;
        }
        put_varint(row_tpl_ids, tid);

        for (std::size_t s = 0; s < row_keys.size(); ++s) {
            const std::uint32_t kid = row_keys[s];
            const std::string_view val = row_vals[s];
            if (val == prev_val[kid]) {
                same_bits[kid].push(true);
            } else {
                same_bits[kid].push(false);
                prev_val[kid].assign(val);
                put_varint(val_streams[kid], val.size());
                val_streams[kid].insert(val_streams[kid].end(), val.begin(), val.end());
            }
        }
    }

    Bytes finish() {
        Bytes out;
        put_varint(out, keys.size());
        for (const auto& k : keys) {
            put_varint(out, k.size());
            out.insert(out.end(), k.begin(), k.end());
        }
        put_varint(out, templates.size());
        for (const auto& t : templates) {
            put_varint(out, t.skeleton.size());
            out.insert(out.end(), t.skeleton.begin(), t.skeleton.end());
            put_varint(out, t.key_ids.size());
            for (const std::uint32_t kid : t.key_ids) put_varint(out, kid);
        }
        write_blob(out, row_tpl_ids, /*try_lzma=*/true);

        // Pack all same-bits into one blob and all key value streams into one blob
        Bytes all_bits;
        Bytes all_vals;
        for (std::size_t k = 0; k < keys.size(); ++k) {
            same_bits[k].flush();
            put_varint(all_bits, same_bits[k].bytes.size());
            all_bits.insert(all_bits.end(), same_bits[k].bytes.begin(), same_bits[k].bytes.end());
            put_varint(all_vals, val_streams[k].size());
            all_vals.insert(all_vals.end(), val_streams[k].begin(), val_streams[k].end());
        }
        write_blob(out, all_bits, /*try_lzma=*/true);
        write_blob(out, all_vals, /*try_lzma=*/true);
        return out;
    }
};

std::vector<std::string> decode_attr_column(View blob, std::size_t num_rows) {
    Reader r{blob, 0U};
    const std::size_t nkeys = static_cast<std::size_t>(r.varint(kMaxAttrKeys));
    for (std::size_t i = 0; i < nkeys; ++i) {
        const std::size_t kl = static_cast<std::size_t>(r.varint(4096U));
        (void)r.take(kl);
    }
    const std::size_t ntpl = static_cast<std::size_t>(r.varint(kMaxTemplates + 1U));
    std::vector<AttrTemplate> templates(ntpl);
    for (std::size_t i = 0; i < ntpl; ++i) {
        const std::size_t sl = static_cast<std::size_t>(r.varint(65536U));
        const View sv = r.take(sl);
        templates[i].skeleton.assign(reinterpret_cast<const char*>(sv.data()), sv.size());
        const std::size_t nk = static_cast<std::size_t>(r.varint(128U));
        templates[i].key_ids.resize(nk);
        for (std::size_t j = 0; j < nk; ++j) {
            const std::uint32_t kid = static_cast<std::uint32_t>(r.varint(nkeys));
            need(kid < nkeys, "attr key id out of range");
            templates[i].key_ids[j] = kid;
        }
    }
    const Bytes tpl_ids_raw = read_blob(r, num_rows * 5U + 64U);
    const Bytes all_bits_raw = read_blob(r, kMaxRawBytes);
    const Bytes all_vals_raw = read_blob(r, kMaxRawBytes);
    r.finish();

    std::vector<BitUnpacker> bit_readers(nkeys);
    {
        Reader br{all_bits_raw, 0U};
        for (std::size_t k = 0; k < nkeys; ++k) {
            const std::size_t bl = static_cast<std::size_t>(br.varint(all_bits_raw.size()));
            bit_readers[k] = {br.take(bl), 0U, 0U};
        }
        br.finish();
    }
    std::vector<Reader> val_readers;
    val_readers.reserve(nkeys);
    {
        Reader vr{all_vals_raw, 0U};
        for (std::size_t k = 0; k < nkeys; ++k) {
            const std::size_t vl = static_cast<std::size_t>(vr.varint(all_vals_raw.size()));
            val_readers.push_back({vr.take(vl), 0U});
        }
        vr.finish();
    }

    std::vector<std::string> prev_val(nkeys);
    std::vector<std::string> rows;
    rows.reserve(num_rows);
    Reader tr{tpl_ids_raw, 0U};
    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t tid = static_cast<std::size_t>(tr.varint(ntpl));
        need(tid < ntpl, "attr template id out of range");
        const auto& tpl = templates[tid];
        std::string out;
        out.reserve(tpl.skeleton.size() + 64U);
        std::size_t slot = 0;
        for (const char ch : tpl.skeleton) {
            if (ch == kSlotSentinel) {
                need(slot < tpl.key_ids.size(), "attr template slot mismatch");
                const std::uint32_t kid = tpl.key_ids[slot++];
                if (!bit_readers[kid].next()) {
                    const std::size_t vl = static_cast<std::size_t>(val_readers[kid].varint(kMaxRawBytes));
                    const View vv = val_readers[kid].take(vl);
                    prev_val[kid].assign(reinterpret_cast<const char*>(vv.data()), vv.size());
                }
                out.append(prev_val[kid]);
            } else {
                out.push_back(ch);
            }
        }
        need(slot == tpl.key_ids.size(), "unused attr template slots");
        rows.push_back(std::move(out));
    }
    tr.finish();
    return rows;
}

// --- Mode 0: Single-Block Columnar GFF3/GTF/BED/PAF Codec -------------------

Bytes encode_bed_block(View raw, std::uint8_t fmt, EncodeStats* stats) {
    need(!raw.empty() && raw.size() <= kMaxRawBytes, "HBG1 block size out of bounds");
    need(fmt == kFmtGff || fmt == kFmtBed || fmt == kFmtPaf, "invalid HBG1 format");

    // Line-by-line split into comment/raw lines vs structured records
    // For total bit-exactness, any unexpected line (or ##FASTA tail in GFF3) is recorded verbatim!
    Bytes line_kind_stream;  // 0 = structured record, 1 = verbatim line (comment/header/blank/unusual)
    Bytes verbatim_stream;   // varint(len) + raw line + u8(eol)
    Bytes eol_stream;        // for structured records: u8(eol)

    StringDict chrom_dict;
    Bytes chrom_ids;
    Bytes start_deltas;
    Bytes lengths;
    std::vector<std::uint64_t> prev_start_by_chrom;
    std::uint32_t last_chrom = 0;
    bool has_last_chrom = false;

    // GFF3/GTF specific
    StringDict src_dict;
    StringDict feat_dict;
    StringDict score_dict;
    Bytes src_ids;
    Bytes feat_ids;
    Bytes score_ids;
    Bytes strand_phase;
    AttrColumnEncoder attr_enc;

    // BED specific
    Bytes bed_ncols;
    std::array<Bytes, 9U> bed_extra_cols;  // cols 3..11 (varint(len)+bytes per row that has it)

    // PAF specific
    Bytes paf_qname;
    Bytes paf_qlen;
    Bytes paf_qstart;
    Bytes paf_qspan;
    Bytes paf_strand;
    Bytes paf_tlen;
    Bytes paf_nmatch;
    Bytes paf_alen;
    Bytes paf_mapq;
    Bytes paf_tags;

    std::size_t num_lines = 0;
    std::size_t num_records = 0;
    std::size_t pos = 0;
    bool in_fasta_tail = false;

    while (pos < raw.size()) {
        LineSpan ls{};
        if (!next_line(raw, pos, ls)) break;
        ++num_lines;
        const std::string_view sv(reinterpret_cast<const char*>(raw.data() + ls.off), ls.len);

        if (fmt == kFmtGff && !in_fasta_tail && sv == "##FASTA") {
            in_fasta_tail = true;
        }
        bool structured = false;
        if (!in_fasta_tail && !is_comment_or_track(sv)) {
            const auto cols = split_tabs(sv);
            if (fmt == kFmtGff && cols.size() == 9U) {
                std::uint64_t st = 0, en = 0;
                const bool strand_ok = cols[6].size() == 1U &&
                    (cols[6][0] == '+' || cols[6][0] == '-' || cols[6][0] == '.' || cols[6][0] == '?');
                const bool phase_ok = cols[7].size() == 1U &&
                    (cols[7][0] == '.' || cols[7][0] == '0' || cols[7][0] == '1' || cols[7][0] == '2');
                if (parse_u64_strict(cols[3], st) && parse_u64_strict(cols[4], en) &&
                    en >= st && strand_ok && phase_ok) {
                    structured = true;
                    const std::uint32_t cid = chrom_dict.intern(cols[0]);
                    if (cid >= prev_start_by_chrom.size()) prev_start_by_chrom.resize(cid + 1U, 0U);
                    const std::int64_t cdelta = has_last_chrom
                        ? (static_cast<std::int64_t>(cid) - static_cast<std::int64_t>(last_chrom))
                        : static_cast<std::int64_t>(cid);
                    last_chrom = cid;
                    has_last_chrom = true;
                    put_varint(chrom_ids, zigzag_enc(cdelta));

                    const std::int64_t sdelta = static_cast<std::int64_t>(st) - static_cast<std::int64_t>(prev_start_by_chrom[cid]);
                    prev_start_by_chrom[cid] = st;
                    put_varint(start_deltas, zigzag_enc(sdelta));
                    put_varint(lengths, en - st);

                    put_varint(src_ids, src_dict.intern(cols[1]));
                    put_varint(feat_ids, feat_dict.intern(cols[2]));
                    put_varint(score_ids, score_dict.intern(cols[5]));

                    const std::uint8_t s_code = (cols[6][0] == '+') ? 0U : (cols[6][0] == '-') ? 1U : (cols[6][0] == '.') ? 2U : 3U;
                    const std::uint8_t p_code = (cols[7][0] == '.') ? 0U : (cols[7][0] == '0') ? 1U : (cols[7][0] == '1') ? 2U : 3U;
                    put_u8(strand_phase, static_cast<std::uint8_t>((s_code << 2U) | p_code | (ls.eol << 4U)));

                    attr_enc.add_row(cols[8]);
                }
            } else if (fmt == kFmtBed && cols.size() >= 3U && cols.size() <= 12U) {
                std::uint64_t st = 0, en = 0;
                if (parse_u64_strict(cols[1], st) && parse_u64_strict(cols[2], en) && en >= st) {
                    structured = true;
                    const std::uint32_t cid = chrom_dict.intern(cols[0]);
                    if (cid >= prev_start_by_chrom.size()) prev_start_by_chrom.resize(cid + 1U, 0U);
                    const std::int64_t cdelta = has_last_chrom
                        ? (static_cast<std::int64_t>(cid) - static_cast<std::int64_t>(last_chrom))
                        : static_cast<std::int64_t>(cid);
                    last_chrom = cid;
                    has_last_chrom = true;
                    put_varint(chrom_ids, zigzag_enc(cdelta));

                    const std::int64_t sdelta = static_cast<std::int64_t>(st) - static_cast<std::int64_t>(prev_start_by_chrom[cid]);
                    prev_start_by_chrom[cid] = st;
                    put_varint(start_deltas, zigzag_enc(sdelta));
                    put_varint(lengths, en - st);

                    put_u8(bed_ncols, static_cast<std::uint8_t>((cols.size() & 0x0FU) | (ls.eol << 4U)));
                    for (std::size_t c = 3U; c < cols.size(); ++c) {
                        auto& dst = bed_extra_cols[c - 3U];
                        put_varint(dst, cols[c].size());
                        dst.insert(dst.end(), cols[c].begin(), cols[c].end());
                    }
                }
            } else if (fmt == kFmtPaf && cols.size() >= 12U) {
                std::uint64_t v1 = 0, v2 = 0, v3 = 0, v6 = 0, v7 = 0, v8 = 0, v9 = 0, v10 = 0, v11 = 0;
                const bool st_ok = cols[4].size() == 1U && (cols[4][0] == '+' || cols[4][0] == '-');
                if (st_ok && parse_u64_strict(cols[1], v1) && parse_u64_strict(cols[2], v2) &&
                    parse_u64_strict(cols[3], v3) && v3 >= v2 &&
                    parse_u64_strict(cols[6], v6) && parse_u64_strict(cols[7], v7) &&
                    parse_u64_strict(cols[8], v8) && v8 >= v7 &&
                    parse_u64_strict(cols[9], v9) && parse_u64_strict(cols[10], v10) &&
                    parse_u64_strict(cols[11], v11)) {
                    structured = true;
                    const std::uint32_t cid = chrom_dict.intern(cols[5]);
                    if (cid >= prev_start_by_chrom.size()) prev_start_by_chrom.resize(cid + 1U, 0U);
                    const std::int64_t cdelta = has_last_chrom
                        ? (static_cast<std::int64_t>(cid) - static_cast<std::int64_t>(last_chrom))
                        : static_cast<std::int64_t>(cid);
                    last_chrom = cid;
                    has_last_chrom = true;
                    put_varint(chrom_ids, zigzag_enc(cdelta));

                    const std::int64_t sdelta = static_cast<std::int64_t>(v7) - static_cast<std::int64_t>(prev_start_by_chrom[cid]);
                    prev_start_by_chrom[cid] = v7;
                    put_varint(start_deltas, zigzag_enc(sdelta));
                    put_varint(lengths, v8 - v7);

                    put_varint(paf_qname, cols[0].size());
                    paf_qname.insert(paf_qname.end(), cols[0].begin(), cols[0].end());
                    put_varint(paf_qlen, v1);
                    put_varint(paf_qstart, v2);
                    put_varint(paf_qspan, v3 - v2);
                    put_u8(paf_strand, static_cast<std::uint8_t>((cols[4][0] == '+' ? 0U : 1U) | (ls.eol << 4U)));
                    put_varint(paf_tlen, v6);
                    put_varint(paf_nmatch, v9);
                    put_varint(paf_alen, v10);
                    put_varint(paf_mapq, v11);

                    // Remainder tags col 12..end joined by '\t'
                    std::size_t tag_start = cols[11].data() - sv.data() + cols[11].size();
                    std::string_view tag_rest = (tag_start < sv.size()) ? sv.substr(tag_start) : std::string_view{};
                    put_varint(paf_tags, tag_rest.size());
                    paf_tags.insert(paf_tags.end(), tag_rest.begin(), tag_rest.end());
                }
            }
        }

        if (structured) {
            put_u8(line_kind_stream, 0U);
            ++num_records;
        } else {
            put_u8(line_kind_stream, 1U);
            put_varint(verbatim_stream, sv.size());
            verbatim_stream.insert(verbatim_stream.end(), sv.begin(), sv.end());
            put_u8(verbatim_stream, ls.eol);
        }
    }

    Bytes out;
    out.insert(out.end(), {'H', 'B', 'G', '1'});
    put_u8(out, kModeBedBlock);
    put_u8(out, fmt);
    put_varint(out, raw.size());
    put_varint(out, num_lines);
    put_varint(out, num_records);

    write_blob(out, line_kind_stream, /*try_lzma=*/false);
    write_blob(out, verbatim_stream, /*try_lzma=*/true);

    const std::size_t coord_start = out.size();
    write_blob(out, chrom_dict.serialize(), /*try_lzma=*/false);
    write_blob(out, chrom_ids, /*try_lzma=*/true);
    write_blob(out, start_deltas, /*try_lzma=*/true);
    write_blob(out, lengths, /*try_lzma=*/true);
    const std::size_t coord_bytes = out.size() - coord_start;

    std::size_t attr_bytes = 0;
    if (fmt == kFmtGff) {
        write_blob(out, src_dict.serialize(), /*try_lzma=*/false);
        write_blob(out, feat_dict.serialize(), /*try_lzma=*/false);
        write_blob(out, score_dict.serialize(), /*try_lzma=*/false);
        write_blob(out, src_ids, /*try_lzma=*/true);
        write_blob(out, feat_ids, /*try_lzma=*/true);
        write_blob(out, score_ids, /*try_lzma=*/true);
        write_blob(out, strand_phase, /*try_lzma=*/true);
        const std::size_t a_start = out.size();
        const Bytes attr_payload = attr_enc.finish();
        put_varint(out, attr_payload.size());
        out.insert(out.end(), attr_payload.begin(), attr_payload.end());
        attr_bytes = out.size() - a_start;
    } else if (fmt == kFmtBed) {
        write_blob(out, bed_ncols, /*try_lzma=*/true);
        for (std::size_t c = 0; c < 9U; ++c) {
            write_blob(out, bed_extra_cols[c], /*try_lzma=*/true);
        }
    } else if (fmt == kFmtPaf) {
        write_blob(out, paf_qname, /*try_lzma=*/true);
        write_blob(out, paf_qlen, /*try_lzma=*/true);
        write_blob(out, paf_qstart, /*try_lzma=*/true);
        write_blob(out, paf_qspan, /*try_lzma=*/true);
        write_blob(out, paf_strand, /*try_lzma=*/true);
        write_blob(out, paf_tlen, /*try_lzma=*/true);
        write_blob(out, paf_nmatch, /*try_lzma=*/true);
        write_blob(out, paf_alen, /*try_lzma=*/true);
        write_blob(out, paf_mapq, /*try_lzma=*/true);
        write_blob(out, paf_tags, /*try_lzma=*/true);
    }

    if (stats) {
        stats->mode = kModeBedBlock;
        stats->format = fmt;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->num_records = num_records;
        stats->coord_bytes = coord_bytes;
        stats->attr_bytes = attr_bytes;
    }
    return out;
}

Bytes decode_bed_block_body(Reader& r) {
    const std::uint8_t fmt = r.u8();
    need(fmt == kFmtGff || fmt == kFmtBed || fmt == kFmtPaf, "unknown HBG1 format");
    const std::size_t raw_size = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    const std::size_t num_lines = static_cast<std::size_t>(r.varint(kMaxRecords));
    const std::size_t num_records = static_cast<std::size_t>(r.varint(num_lines));

    const Bytes line_kind = read_blob(r, num_lines + 16U);
    need(line_kind.size() == num_lines, "line kind count mismatch");
    const Bytes verbatim_raw = read_blob(r, raw_size + num_lines * 8U + 64U);
    const Bytes chrom_dict_raw = read_blob(r, raw_size + 65536U);
    const auto chroms = deserialize_dict(chrom_dict_raw, kMaxChroms);
    const Bytes chrom_ids_raw = read_blob(r, num_records * 10U + 64U);
    const Bytes start_deltas_raw = read_blob(r, num_records * 10U + 64U);
    const Bytes lengths_raw = read_blob(r, num_records * 10U + 64U);

    // Format-specific streams
    std::vector<std::string> srcs, feats, scores, attrs;
    Bytes src_ids_raw, feat_ids_raw, score_ids_raw, strand_phase_raw;
    Bytes bed_ncols_raw;
    std::array<Bytes, 9U> bed_extra_raw;
    Bytes paf_qname_raw, paf_qlen_raw, paf_qstart_raw, paf_qspan_raw, paf_strand_raw;
    Bytes paf_tlen_raw, paf_nmatch_raw, paf_alen_raw, paf_mapq_raw, paf_tags_raw;

    if (fmt == kFmtGff) {
        srcs = deserialize_dict(read_blob(r, raw_size + 65536U), 1048576U);
        feats = deserialize_dict(read_blob(r, raw_size + 65536U), 1048576U);
        scores = deserialize_dict(read_blob(r, raw_size + 65536U), 1048576U);
        src_ids_raw = read_blob(r, num_records * 5U + 64U);
        feat_ids_raw = read_blob(r, num_records * 5U + 64U);
        score_ids_raw = read_blob(r, num_records * 5U + 64U);
        strand_phase_raw = read_blob(r, num_records + 16U);
        need(strand_phase_raw.size() == num_records, "strand_phase length mismatch");
        const std::size_t attr_plen = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        const View attr_p = r.take(attr_plen);
        attrs = decode_attr_column(attr_p, num_records);
    } else if (fmt == kFmtBed) {
        bed_ncols_raw = read_blob(r, num_records + 16U);
        need(bed_ncols_raw.size() == num_records, "bed_ncols length mismatch");
        for (std::size_t c = 0; c < 9U; ++c) {
            bed_extra_raw[c] = read_blob(r, raw_size + num_records * 5U + 64U);
        }
    } else if (fmt == kFmtPaf) {
        paf_qname_raw = read_blob(r, raw_size + num_records * 5U + 64U);
        paf_qlen_raw = read_blob(r, num_records * 10U + 64U);
        paf_qstart_raw = read_blob(r, num_records * 10U + 64U);
        paf_qspan_raw = read_blob(r, num_records * 10U + 64U);
        paf_strand_raw = read_blob(r, num_records + 16U);
        need(paf_strand_raw.size() == num_records, "paf_strand length mismatch");
        paf_tlen_raw = read_blob(r, num_records * 10U + 64U);
        paf_nmatch_raw = read_blob(r, num_records * 10U + 64U);
        paf_alen_raw = read_blob(r, num_records * 10U + 64U);
        paf_mapq_raw = read_blob(r, num_records * 5U + 64U);
        paf_tags_raw = read_blob(r, raw_size + num_records * 5U + 64U);
    }

    Reader vr{verbatim_raw, 0U};
    Reader cr{chrom_ids_raw, 0U};
    Reader sr{start_deltas_raw, 0U};
    Reader lr{lengths_raw, 0U};
    Reader g_src{src_ids_raw, 0U};
    Reader g_feat{feat_ids_raw, 0U};
    Reader g_score{score_ids_raw, 0U};
    std::array<Reader, 9U> bed_ex_r;
    for (std::size_t c = 0; c < 9U; ++c) bed_ex_r[c] = {bed_extra_raw[c], 0U};
    Reader pqn{paf_qname_raw, 0U}, pql{paf_qlen_raw, 0U}, pqs{paf_qstart_raw, 0U}, pqsp{paf_qspan_raw, 0U};
    Reader ptl{paf_tlen_raw, 0U}, pnm{paf_nmatch_raw, 0U}, pal{paf_alen_raw, 0U}, pmq{paf_mapq_raw, 0U}, ptg{paf_tags_raw, 0U};

    std::vector<std::uint64_t> prev_start(chroms.size(), 0U);
    std::int64_t cur_chrom = 0;
    bool has_chrom = false;

    Bytes out;
    out.reserve(raw_size);
    std::size_t rec_idx = 0;
    static constexpr char kStrandLut[4] = {'+', '-', '.', '?'};
    static constexpr char kPhaseLut[4] = {'.', '0', '1', '2'};

    for (std::size_t li = 0; li < num_lines; ++li) {
        if (line_kind[li] == 1U) {
            const std::size_t len = static_cast<std::size_t>(vr.varint(raw_size));
            const View lv = vr.take(len);
            const std::uint8_t eol = vr.u8();
            out.insert(out.end(), lv.begin(), lv.end());
            append_eol(out, eol);
            continue;
        }
        need(line_kind[li] == 0U && rec_idx < num_records, "invalid line_kind");
        const std::int64_t cd = zigzag_dec(cr.varint());
        cur_chrom = has_chrom ? (cur_chrom + cd) : cd;
        has_chrom = true;
        need(cur_chrom >= 0 && static_cast<std::size_t>(cur_chrom) < chroms.size(), "chrom id out of range");
        const std::size_t cid = static_cast<std::size_t>(cur_chrom);

        const std::int64_t sd = zigzag_dec(sr.varint());
        const std::int64_t st_i = static_cast<std::int64_t>(prev_start[cid]) + sd;
        need(st_i >= 0, "negative start coordinate");
        const std::uint64_t st = static_cast<std::uint64_t>(st_i);
        prev_start[cid] = st;
        const std::uint64_t len = lr.varint();
        const std::uint64_t en = st + len;

        if (fmt == kFmtGff) {
            const std::size_t sid = static_cast<std::size_t>(g_src.varint(srcs.size()));
            const std::size_t fid = static_cast<std::size_t>(g_feat.varint(feats.size()));
            const std::size_t scid = static_cast<std::size_t>(g_score.varint(scores.size()));
            need(sid < srcs.size() && fid < feats.size() && scid < scores.size(), "gff dict id out of range");
            const std::uint8_t sp = strand_phase_raw[rec_idx];
            const char strand_c = kStrandLut[(sp >> 2U) & 3U];
            const char phase_c = kPhaseLut[sp & 3U];
            const std::uint8_t eol = (sp >> 4U) & 3U;

            const auto& cstr = chroms[cid];
            out.insert(out.end(), cstr.begin(), cstr.end());
            out.push_back('\t');
            out.insert(out.end(), srcs[sid].begin(), srcs[sid].end());
            out.push_back('\t');
            out.insert(out.end(), feats[fid].begin(), feats[fid].end());
            out.push_back('\t');
            append_u64_ascii(out, st);
            out.push_back('\t');
            append_u64_ascii(out, en);
            out.push_back('\t');
            out.insert(out.end(), scores[scid].begin(), scores[scid].end());
            out.push_back('\t');
            out.push_back(static_cast<std::uint8_t>(strand_c));
            out.push_back('\t');
            out.push_back(static_cast<std::uint8_t>(phase_c));
            out.push_back('\t');
            const auto& astr = attrs[rec_idx];
            out.insert(out.end(), astr.begin(), astr.end());
            append_eol(out, eol);
        } else if (fmt == kFmtBed) {
            const std::uint8_t nc_byte = bed_ncols_raw[rec_idx];
            const std::size_t ncols = nc_byte & 0x0FU;
            const std::uint8_t eol = (nc_byte >> 4U) & 3U;
            need(ncols >= 3U && ncols <= 12U, "bed ncols out of range");

            const auto& cstr = chroms[cid];
            out.insert(out.end(), cstr.begin(), cstr.end());
            out.push_back('\t');
            append_u64_ascii(out, st);
            out.push_back('\t');
            append_u64_ascii(out, en);
            for (std::size_t c = 3U; c < ncols; ++c) {
                out.push_back('\t');
                const std::size_t flen = static_cast<std::size_t>(bed_ex_r[c - 3U].varint(raw_size));
                const View fv = bed_ex_r[c - 3U].take(flen);
                out.insert(out.end(), fv.begin(), fv.end());
            }
            append_eol(out, eol);
        } else if (fmt == kFmtPaf) {
            const std::size_t qn_len = static_cast<std::size_t>(pqn.varint(raw_size));
            const View qn = pqn.take(qn_len);
            const std::uint64_t qlen = pql.varint();
            const std::uint64_t qst = pqs.varint();
            const std::uint64_t qsp = pqsp.varint();
            const std::uint8_t ps = paf_strand_raw[rec_idx];
            const char strand_c = (ps & 1U) ? '-' : '+';
            const std::uint8_t eol = (ps >> 4U) & 3U;
            const std::uint64_t tlen = ptl.varint();
            const std::uint64_t nmatch = pnm.varint();
            const std::uint64_t alen = pal.varint();
            const std::uint64_t mapq = pmq.varint();
            const std::size_t tg_len = static_cast<std::size_t>(ptg.varint(raw_size));
            const View tg = ptg.take(tg_len);

            out.insert(out.end(), qn.begin(), qn.end());
            out.push_back('\t');
            append_u64_ascii(out, qlen);
            out.push_back('\t');
            append_u64_ascii(out, qst);
            out.push_back('\t');
            append_u64_ascii(out, qst + qsp);
            out.push_back('\t');
            out.push_back(static_cast<std::uint8_t>(strand_c));
            out.push_back('\t');
            out.insert(out.end(), chroms[cid].begin(), chroms[cid].end());
            out.push_back('\t');
            append_u64_ascii(out, tlen);
            out.push_back('\t');
            append_u64_ascii(out, st);
            out.push_back('\t');
            append_u64_ascii(out, en);
            out.push_back('\t');
            append_u64_ascii(out, nmatch);
            out.push_back('\t');
            append_u64_ascii(out, alen);
            out.push_back('\t');
            append_u64_ascii(out, mapq);
            out.insert(out.end(), tg.begin(), tg.end());
            append_eol(out, eol);
        }
        ++rec_idx;
    }

    need(rec_idx == num_records, "decoded record count mismatch");
    need(out.size() == raw_size, "decoded HBG1 raw size mismatch");
    return out;
}

// --- Mode 2: Self-Indexed Genomic Interval Multi-Block HBG1 -----------------

std::vector<std::pair<std::size_t, std::size_t>> plan_plain_bed_spans(
    View data,
    std::size_t target_chunk_bytes
) {
    if (data.empty()) return {};
    if (target_chunk_bytes < 1024U) target_chunk_bytes = 1024U;
    if (target_chunk_bytes > kMaxRawBytes) target_chunk_bytes = kMaxRawBytes;
    if (data.size() <= target_chunk_bytes) return {{0U, data.size()}};

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    const std::size_t min_tail = target_chunk_bytes / 4U;
    std::size_t pos = 0;
    std::size_t chunk_start = 0;
    while (pos < data.size()) {
        const std::size_t line_start = pos;
        LineSpan ls{};
        if (!next_line(data, pos, ls)) break;
        const std::size_t cur_len = pos - chunk_start;
        const std::size_t rem = data.size() - pos;
        if (cur_len > kMaxRawBytes && line_start > chunk_start) {
            spans.push_back({chunk_start, line_start - chunk_start});
            chunk_start = line_start;
        } else if (cur_len >= target_chunk_bytes && rem >= min_tail) {
            spans.push_back({chunk_start, cur_len});
            chunk_start = pos;
        }
    }
    if (chunk_start < data.size()) {
        if (data.size() - chunk_start > kMaxRawBytes) return {};
        spans.push_back({chunk_start, data.size() - chunk_start});
    }
    return spans;
}

struct LocalRange {
    std::uint32_t chrom_id = 0;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct LocalMeta {
    std::uint64_t record_count = 0;
    std::vector<LocalRange> ranges;
};

LocalMeta scan_bed_block_meta(
    View slice,
    std::uint8_t fmt,
    std::unordered_map<std::string, std::uint32_t>& chrom_map,
    std::vector<std::string>& chroms
) {
    LocalMeta meta{};
    std::unordered_map<std::uint32_t, std::size_t> local_idx;
    std::size_t pos = 0;
    bool in_fasta = false;
    while (pos < slice.size()) {
        LineSpan ls{};
        if (!next_line(slice, pos, ls)) break;
        const std::string_view sv(reinterpret_cast<const char*>(slice.data() + ls.off), ls.len);
        if (fmt == kFmtGff && sv == "##FASTA") {
            in_fasta = true;
            continue;
        }
        if (in_fasta || is_comment_or_track(sv)) continue;
        const auto cols = split_tabs(sv);
        std::string_view c_sv;
        std::uint64_t st = 0, en = 0;
        if (fmt == kFmtGff && cols.size() == 9U) {
            c_sv = cols[0];
            if (!parse_u64_any(cols[3], st) || !parse_u64_any(cols[4], en) || en < st) continue;
        } else if (fmt == kFmtBed && cols.size() >= 3U) {
            c_sv = cols[0];
            if (!parse_u64_any(cols[1], st) || !parse_u64_any(cols[2], en) || en < st) continue;
        } else if (fmt == kFmtPaf && cols.size() >= 12U) {
            c_sv = cols[5];
            if (!parse_u64_any(cols[7], st) || !parse_u64_any(cols[8], en) || en < st) continue;
        } else {
            continue;
        }
        std::uint32_t cid = 0;
        const std::string ckey(c_sv);
        const auto it = chrom_map.find(ckey);
        if (it == chrom_map.end()) {
            need(chroms.size() < kMaxChroms, "too many chroms in HBG1");
            cid = static_cast<std::uint32_t>(chroms.size());
            chrom_map.emplace(ckey, cid);
            chroms.push_back(ckey);
        } else {
            cid = it->second;
        }
        const auto lit = local_idx.find(cid);
        if (lit == local_idx.end()) {
            local_idx.emplace(cid, meta.ranges.size());
            meta.ranges.push_back({cid, st, en});
        } else {
            auto& rg = meta.ranges[lit->second];
            if (st < rg.pos_min) rg.pos_min = st;
            if (en > rg.pos_max) rg.pos_max = en;
        }
        ++meta.record_count;
    }
    return meta;
}

Bytes encode_bed_indexed_multiblock(View data, std::uint8_t fmt, std::size_t target_chunk_bytes, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "HBG1 indexed multiblock size out of bounds");
    const auto spans = plan_plain_bed_spans(data, target_chunk_bytes);
    need(!spans.empty() && spans.size() <= kMaxMultiBlocks, "cannot plan HBG1 blocks");

    const std::size_t nb = spans.size();
    std::unordered_map<std::string, std::uint32_t> chrom_map;
    std::vector<std::string> chroms;
    std::vector<LocalMeta> metas(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        metas[i] = scan_bed_block_meta(data.subspan(spans[i].first, spans[i].second), fmt, chrom_map, chroms);
    }

    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            encoded[i] = encode_bed_block(data.subspan(spans[i].first, spans[i].second), fmt, stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        encoded[i] = encode_bed_block(data.subspan(spans[i].first, spans[i].second), fmt, stats ? &bstats[i] : nullptr);
                    } catch (...) {
                        errs[i] = std::current_exception();
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (std::size_t i = 0; i < nb; ++i) {
            if (errs[i]) std::rethrow_exception(errs[i]);
        }
    }

    Bytes out;
    out.insert(out.end(), {'H', 'B', 'G', '1'});
    put_u8(out, kModeBedIndexedMultiBlock);
    put_u8(out, fmt);
    put_varint(out, data.size());
    put_varint(out, nb);
    put_varint(out, chroms.size());
    for (const auto& c : chroms) {
        put_varint(out, c.size());
        out.insert(out.end(), c.begin(), c.end());
    }
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        put_varint(out, metas[i].record_count);
        put_varint(out, metas[i].ranges.size());
        for (const auto& rg : metas[i].ranges) {
            put_varint(out, rg.chrom_id);
            put_varint(out, rg.pos_min);
            put_varint(out, rg.pos_max - rg.pos_min);
        }
    }
    for (std::size_t i = 0; i < nb; ++i) {
        out.insert(out.end(), encoded[i].begin(), encoded[i].end());
    }

    if (stats) {
        *stats = {};
        stats->mode = kModeBedIndexedMultiBlock;
        stats->format = fmt;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_records += bs.num_records;
            stats->coord_bytes += bs.coord_bytes;
            stats->attr_bytes += bs.attr_bytes;
        }
    }
    return out;
}

BedIndexSummary parse_bed_indexed_directory(Reader& r, std::size_t base_offset, bool is_gzip_wrapped, std::uint64_t comp_bytes) {
    BedIndexSummary summary{};
    summary.indexed = true;
    summary.is_gzip_wrapped = is_gzip_wrapped;
    summary.compressed_bytes = comp_bytes;
    summary.format = r.u8();
    need(summary.format >= 1U && summary.format <= 3U, "invalid indexed HBG1 format");
    summary.raw_bytes = r.varint(kMaxStreamRawBytes);
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(summary.raw_bytes >= 1U && nb >= 1U, "invalid indexed HBG1 header");
    summary.num_blocks = nb;

    const std::size_t nchroms = static_cast<std::size_t>(r.varint(kMaxChroms));
    std::vector<std::string> chroms;
    chroms.reserve(nchroms);
    for (std::size_t i = 0; i < nchroms; ++i) {
        const std::size_t cl = static_cast<std::size_t>(r.varint(4096U));
        const View cv = r.take(cl);
        chroms.emplace_back(reinterpret_cast<const char*>(cv.data()), cv.size());
    }

    summary.blocks.resize(nb);
    std::unordered_map<std::string, std::size_t> merged_idx;
    std::uint64_t raw_acc = 0;
    std::uint64_t payload_sum = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        auto& bm = summary.blocks[i];
        bm.raw_offset = raw_acc;
        bm.raw_size = r.varint(kMaxRawBytes);
        bm.payload_size = r.varint(kMaxRawBytes);
        bm.record_count = r.varint(kMaxRecords);
        need(bm.raw_size >= 1U && bm.raw_size <= summary.raw_bytes - raw_acc, "indexed HBG1 raw overflow");
        need(bm.payload_size >= 5U && bm.payload_size <= r.data.size() - payload_sum, "indexed HBG1 payload overflow");
        const std::size_t nr = static_cast<std::size_t>(r.varint(kMaxChroms));
        bm.ranges.reserve(nr);
        for (std::size_t k = 0; k < nr; ++k) {
            const std::size_t cid = static_cast<std::size_t>(r.varint(nchroms));
            need(cid < nchroms, "indexed HBG1 chrom id out of range");
            const std::uint64_t pmin = r.varint();
            const std::uint64_t span = r.varint();
            need(span <= std::numeric_limits<std::uint64_t>::max() - pmin, "indexed HBG1 pos overflow");
            const std::uint64_t pmax = pmin + span;
            bm.ranges.push_back({chroms[cid], pmin, pmax});
            const auto mit = merged_idx.find(chroms[cid]);
            if (mit == merged_idx.end()) {
                merged_idx.emplace(chroms[cid], summary.chrom_ranges.size());
                summary.chrom_ranges.push_back({chroms[cid], pmin, pmax});
            } else {
                auto& mr = summary.chrom_ranges[mit->second];
                if (pmin < mr.pos_min) mr.pos_min = pmin;
                if (pmax > mr.pos_max) mr.pos_max = pmax;
            }
        }
        raw_acc += bm.raw_size;
        payload_sum += bm.payload_size;
        summary.total_records += bm.record_count;
    }
    need(raw_acc == summary.raw_bytes, "indexed HBG1 raw sum mismatch");
    need(r.pos <= r.data.size() && payload_sum == r.data.size() - r.pos, "indexed HBG1 payload sum mismatch");

    std::uint64_t cur_poff = static_cast<std::uint64_t>(base_offset + r.pos);
    for (std::size_t i = 0; i < nb; ++i) {
        summary.blocks[i].payload_offset = cur_poff;
        cur_poff += summary.blocks[i].payload_size;
    }
    return summary;
}

Bytes decode_bed_indexed_multiblock_body(Reader& r) {
    const BedIndexSummary dir = parse_bed_indexed_directory(r, 0U, false, r.data.size());
    const std::size_t nb = dir.blocks.size();
    std::vector<View> payloads(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        const View pl = r.take(static_cast<std::size_t>(dir.blocks[i].payload_size));
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HBG1", 4U) == 0 && pl[4] == kModeBedBlock,
             "invalid indexed HBG1 leaf sub-block");
        payloads[i] = pl;
    }

    Bytes out(static_cast<std::size_t>(dir.raw_bytes));
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(payloads[i]);
            need(dec.size() == dir.blocks[i].raw_size, "indexed HBG1 sub-block size mismatch");
            std::memcpy(out.data() + dir.blocks[i].raw_offset, dec.data(), dec.size());
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        const Bytes dec = decode_payload(payloads[i]);
                        need(dec.size() == dir.blocks[i].raw_size, "indexed HBG1 sub-block size mismatch");
                        std::memcpy(out.data() + dir.blocks[i].raw_offset, dec.data(), dec.size());
                    } catch (...) {
                        errs[i] = std::current_exception();
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (std::size_t i = 0; i < nb; ++i) {
            if (errs[i]) std::rethrow_exception(errs[i]);
        }
    }
    return out;
}

// --- Mode 1: Byte-Exact .gtf.gz / .gff3.gz / .bed.gz / .paf.gz Replay -------

struct BgzfMemberSpan {
    std::size_t deflate_off = 0;
    std::size_t deflate_len = 0;
    std::size_t trailer_off = 0;
};

std::vector<BgzfMemberSpan> scan_bgzf_members(View raw) noexcept {
    std::vector<BgzfMemberSpan> spans;
    std::size_t p = 0;
    while (p < raw.size() && spans.size() < kMaxGzipMembers) {
        if (p + 18U > raw.size()) return {};
        if (raw[p] != 0x1FU || raw[p + 1U] != 0x8BU || raw[p + 2U] != 0x08U) return {};
        if ((raw[p + 3U] & 0x04U) == 0U) return {};
        const auto hdr_end = parse_gzip_header(raw, p);
        if (!hdr_end) return {};
        const std::size_t xlen = static_cast<std::size_t>(raw[p + 10U]) | (static_cast<std::size_t>(raw[p + 11U]) << 8U);
        if (p + 12U + xlen > *hdr_end) return {};
        std::size_t bsize = 0;
        bool found_bc = false;
        for (std::size_t xp = p + 12U; xp + 4U <= p + 12U + xlen;) {
            const std::uint8_t si1 = raw[xp];
            const std::uint8_t si2 = raw[xp + 1U];
            const std::size_t slen = static_cast<std::size_t>(raw[xp + 2U]) | (static_cast<std::size_t>(raw[xp + 3U]) << 8U);
            xp += 4U;
            if (xp + slen > p + 12U + xlen) return {};
            if (si1 == 'B' && si2 == 'C' && slen == 2U) {
                bsize = (static_cast<std::size_t>(raw[xp]) | (static_cast<std::size_t>(raw[xp + 1U]) << 8U)) + 1U;
                found_bc = true;
                break;
            }
            xp += slen;
        }
        if (!found_bc || bsize < (*hdr_end - p) + 9U || p + bsize > raw.size()) return {};
        const std::size_t trailer_off = p + bsize - 8U;
        spans.push_back({*hdr_end, trailer_off - *hdr_end, trailer_off});
        p += bsize;
    }
    if (p != raw.size() || spans.empty()) return {};
    return spans;
}

Bytes encode_bed_gzip(View raw, EncodeStats* stats) {
    need(raw.size() >= 18U && raw.size() <= kMaxStreamRawBytes, "gzip HBG1 size out of bounds");
    struct Member {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        Bytes recipe;
    };
    const auto rd32 = [&](std::size_t off) noexcept {
        return static_cast<std::uint32_t>(raw[off]) |
               (static_cast<std::uint32_t>(raw[off + 1U]) << 8U) |
               (static_cast<std::uint32_t>(raw[off + 2U]) << 16U) |
               (static_cast<std::uint32_t>(raw[off + 3U]) << 24U);
    };
    std::vector<Member> members;
    Bytes inflated_all;

    const auto bgzf_spans = scan_bgzf_members(raw);
    if (bgzf_spans.size() >= 2U) {
        const std::size_t nm = bgzf_spans.size();
        members.resize(nm);
        std::vector<Bytes> inf_parts(nm);
        std::vector<std::exception_ptr> errs(nm, nullptr);
        halo::deflate_replay::AnalyzeHint bgzf_hint{};
        bgzf_hint.fast_predictive = true;
        const std::size_t probe_n = std::min<std::size_t>(nm, 2U);
        for (std::size_t pi = 0; pi < probe_n; ++pi) {
            const auto& sp = bgzf_spans[pi];
            auto ap = halo::deflate_replay::analyze(
                raw.subspan(sp.deflate_off, sp.deflate_len), 256U * 1024U, 256U * 1024U, &bgzf_hint);
            if (!ap || ap->consumed != sp.deflate_len || ap->recipe.empty()) fail("BGZF deflate replay analysis failed");
            need(halo::crc32(ap->inflated.data(), ap->inflated.size()) == rd32(sp.trailer_off) &&
                 static_cast<std::uint32_t>(ap->inflated.size()) == rd32(sp.trailer_off + 4U),
                 "BGZF CRC32/ISIZE mismatch");
            if (ap->recipe.size() == 3U && ap->recipe[0] == 1U) {
                bgzf_hint.has_mode1 = true;
                bgzf_hint.mode1_a = ap->recipe[1];
                bgzf_hint.mode1_b = ap->recipe[2];
            }
            members[pi] = {sp.deflate_off, sp.deflate_len, ap->inflated.size(), std::move(ap->recipe)};
            inf_parts[pi] = std::move(ap->inflated);
        }
        bgzf_hint.skip_mode1_grid = true;
        if (nm > probe_n) {
            const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
            const std::size_t nthreads = std::min<std::size_t>({nm - probe_n, hw, 32U});
            std::vector<std::thread> pool;
            pool.reserve(nthreads);
            for (std::size_t t = 0; t < nthreads; ++t) {
                pool.emplace_back([&, t]() {
                    for (std::size_t i = probe_n + t; i < nm; i += nthreads) {
                        try {
                            const auto& sp = bgzf_spans[i];
                            auto a = halo::deflate_replay::analyze(
                                raw.subspan(sp.deflate_off, sp.deflate_len), 256U * 1024U, 256U * 1024U, &bgzf_hint);
                            if (!a || a->consumed != sp.deflate_len || a->recipe.empty()) fail("BGZF deflate replay analysis failed");
                            need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd32(sp.trailer_off) &&
                                 static_cast<std::uint32_t>(a->inflated.size()) == rd32(sp.trailer_off + 4U),
                                 "BGZF CRC32/ISIZE mismatch");
                            members[i] = {sp.deflate_off, sp.deflate_len, a->inflated.size(), std::move(a->recipe)};
                            inf_parts[i] = std::move(a->inflated);
                        } catch (...) {
                            errs[i] = std::current_exception();
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }
        std::size_t total_inf = 0;
        for (std::size_t i = 0; i < nm; ++i) {
            if (errs[i]) std::rethrow_exception(errs[i]);
            need(inf_parts[i].size() <= kMaxStreamRawBytes - total_inf, "BGZF total inflated overflow");
            total_inf += inf_parts[i].size();
        }
        inflated_all.reserve(total_inf);
        for (auto& part : inf_parts) {
            inflated_all.insert(inflated_all.end(), part.begin(), part.end());
            part.clear();
            part.shrink_to_fit();
        }
    } else {
        std::size_t p = 0;
        std::size_t recipe_total = 0;
        while (p < raw.size() && members.size() < kMaxGzipMembers) {
            const auto h = parse_gzip_header(raw, p);
            if (!h) break;
            const std::size_t room = raw.size() - *h;
            const std::size_t inf_budget = std::min<std::size_t>(512U * 1024U * 1024U, kMaxStreamRawBytes - inflated_all.size());
            const std::size_t rec_budget = kMaxGzipRecipesBytes - recipe_total;
            auto a = halo::deflate_replay::analyze(raw.subspan(*h, room), inf_budget, rec_budget);
            if (!a || a->consumed == 0U || a->consumed > room || a->recipe.empty()) fail("deflate replay analysis failed");
            const std::size_t trailer_pos = *h + a->consumed;
            need(raw.size() - trailer_pos >= 8U, "truncated gzip trailer");
            need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd32(trailer_pos) &&
                 static_cast<std::uint32_t>(a->inflated.size()) == rd32(trailer_pos + 4U),
                 "gzip CRC32/ISIZE mismatch");
            recipe_total += a->recipe.size();
            members.push_back({*h, a->consumed, a->inflated.size(), std::move(a->recipe)});
            inflated_all.insert(inflated_all.end(), a->inflated.begin(), a->inflated.end());
            p = trailer_pos + 8U;
        }
    }
    need(!members.empty() && !inflated_all.empty(), "no valid gzip HBG1 members");
    const std::uint8_t fmt = detect_plain_format(inflated_all);
    need(fmt != 0U, "inflated gzip stream is not BED/GFF3/GTF/PAF");

    EncodeStats inner_stats{};
    Bytes inner_hbg1 = (inflated_all.size() >= kIndexedMinRawBytes)
        ? encode_bed_indexed_multiblock(inflated_all, fmt, kIndexedBlockTargetBytes, &inner_stats)
        : encode_bed_block(inflated_all, fmt, &inner_stats);

    Bytes meta;
    std::size_t removed = 0;
    for (const auto& m : members) {
        put_varint(meta, m.offset);
        put_varint(meta, m.compressed);
        put_varint(meta, m.inflated_len);
        put_varint(meta, m.recipe.size());
        meta.insert(meta.end(), m.recipe.begin(), m.recipe.end());
        removed += m.compressed;
    }
    put_varint(meta, raw.size() - removed);
    std::size_t cursor = 0;
    for (const auto& m : members) {
        meta.insert(meta.end(), raw.begin() + static_cast<std::ptrdiff_t>(cursor),
                    raw.begin() + static_cast<std::ptrdiff_t>(m.offset));
        cursor = m.offset + m.compressed;
    }
    meta.insert(meta.end(), raw.begin() + static_cast<std::ptrdiff_t>(cursor), raw.end());

    Bytes out;
    out.insert(out.end(), {'H', 'B', 'G', '1'});
    put_u8(out, kModeBedGzip);
    put_varint(out, raw.size());
    put_varint(out, inflated_all.size());
    put_varint(out, members.size());
    const std::size_t gz_meta_start = out.size();
    write_blob(out, meta, /*try_lzma=*/false);
    const std::size_t gz_meta_bytes = out.size() - gz_meta_start;
    put_varint(out, inner_hbg1.size());
    out.insert(out.end(), inner_hbg1.begin(), inner_hbg1.end());

    if (stats) {
        *stats = inner_stats;
        stats->mode = kModeBedGzip;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->gzip_replay_bytes = gz_meta_bytes;
    }
    return out;
}

Bytes decode_bed_gzip_body(Reader& r) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t num_members = static_cast<std::size_t>(r.varint(kMaxGzipMembers));
    need(num_members >= 1U && orig_gz_size >= 18U, "invalid gzip HBG1 header");

    const Bytes meta = read_blob(r, kMaxGzipRecipesBytes + orig_gz_size + 65536U);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner_payload = r.take(inner_len);
    need(inner_payload.size() >= 5U && std::memcmp(inner_payload.data(), "HBG1", 4U) == 0, "invalid inner HBG1");
    need(inner_payload[4] == kModeBedBlock || inner_payload[4] == kModeBedIndexedMultiBlock, "nested gzip HBG1 forbidden");

    const Bytes inflated = decode_payload(inner_payload);
    need(inflated.size() == inflated_total, "gzip HBG1 inflated size mismatch");

    Reader mr{meta, 0U};
    struct Rec { std::size_t offset; std::size_t compressed; std::size_t inflated_len; View recipe; };
    std::vector<Rec> recs;
    recs.reserve(num_members);
    std::size_t prev_end = 0;
    std::size_t removed = 0;
    std::size_t inf_sum = 0;
    for (std::size_t i = 0; i < num_members; ++i) {
        const std::size_t off = static_cast<std::size_t>(mr.varint(orig_gz_size));
        const std::size_t comp = static_cast<std::size_t>(mr.varint(orig_gz_size));
        const std::size_t ilen = static_cast<std::size_t>(mr.varint(inflated_total - inf_sum));
        const std::size_t rlen = static_cast<std::size_t>(mr.varint(kMaxGzipRecipesBytes));
        need(off >= prev_end && comp >= 1U && comp <= orig_gz_size - off && rlen >= 1U, "invalid gzip HBG1 member bounds");
        recs.push_back({off, comp, ilen, mr.take(rlen)});
        prev_end = off + comp;
        removed += comp;
        inf_sum += ilen;
    }
    need(inf_sum == inflated_total, "gzip HBG1 inflated sum mismatch");
    const std::size_t skel_len = static_cast<std::size_t>(mr.varint(orig_gz_size));
    need(skel_len == orig_gz_size - removed, "gzip HBG1 skeleton size mismatch");
    const View skel = mr.take(skel_len);
    mr.finish();

    Bytes out;
    out.reserve(orig_gz_size);
    if (recs.size() >= 4U) {
        std::vector<std::size_t> inf_offs(recs.size(), 0U);
        std::size_t acc = 0;
        for (std::size_t i = 0; i < recs.size(); ++i) { inf_offs[i] = acc; acc += recs[i].inflated_len; }
        std::vector<Bytes> rebuilt_parts(recs.size());
        std::vector<std::exception_ptr> errs(recs.size(), nullptr);
        const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
        const std::size_t nthreads = std::min<std::size_t>({recs.size(), hw, 32U});
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < recs.size(); i += nthreads) {
                    try {
                        Bytes b = halo::deflate_replay::reconstruct(
                            View(inflated).subspan(inf_offs[i], recs[i].inflated_len), recs[i].recipe, recs[i].compressed);
                        need(b.size() == recs[i].compressed, "reconstructed gzip HBG1 deflate size mismatch");
                        rebuilt_parts[i] = std::move(b);
                    } catch (...) {
                        errs[i] = std::current_exception();
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (std::size_t i = 0; i < recs.size(); ++i) if (errs[i]) std::rethrow_exception(errs[i]);
        std::size_t sp = 0;
        for (std::size_t i = 0; i < recs.size(); ++i) {
            const std::size_t lit_n = recs[i].offset - out.size();
            need(sp + lit_n <= skel.size(), "truncated gzip HBG1 skeleton");
            out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp),
                       skel.begin() + static_cast<std::ptrdiff_t>(sp + lit_n));
            sp += lit_n;
            out.insert(out.end(), rebuilt_parts[i].begin(), rebuilt_parts[i].end());
        }
        out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp), skel.end());
    } else {
        std::size_t sp = 0;
        std::size_t ip = 0;
        for (const auto& rec : recs) {
            const std::size_t lit_n = rec.offset - out.size();
            need(sp + lit_n <= skel.size(), "truncated gzip HBG1 skeleton");
            out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp),
                       skel.begin() + static_cast<std::ptrdiff_t>(sp + lit_n));
            sp += lit_n;
            const Bytes rebuilt = halo::deflate_replay::reconstruct(
                View(inflated).subspan(ip, rec.inflated_len), rec.recipe, rec.compressed);
            need(rebuilt.size() == rec.compressed, "reconstructed gzip HBG1 deflate size mismatch");
            out.insert(out.end(), rebuilt.begin(), rebuilt.end());
            ip += rec.inflated_len;
        }
        out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp), skel.end());
    }
    need(out.size() == orig_gz_size, "reconstructed gzip HBG1 size mismatch");
    return out;
}

View unwrap_gzip_inner_hbg1_no_decode(View payload) {
    Reader r{payload, 5U};
    (void)r.varint(kMaxStreamRawBytes);
    (void)r.varint(kMaxStreamRawBytes);
    (void)r.varint(kMaxGzipMembers);
    const std::uint8_t blob_tag = r.u8();
    need(blob_tag <= 2U, "invalid gzip meta blob tag");
    (void)r.varint(kMaxGzipRecipesBytes + kMaxStreamRawBytes);
    const std::size_t meta_comp_len = static_cast<std::size_t>(r.varint(kMaxGzipRecipesBytes + kMaxStreamRawBytes));
    (void)r.take(meta_comp_len);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner = r.take(inner_len);
    r.finish();
    need(inner.size() >= 5U && std::memcmp(inner.data(), "HBG1", 4U) == 0, "invalid inner HBG1");
    return inner;
}

bool bed_block_overlaps(const BedBlockMeta& bm, const BedQuery& q) noexcept {
    if (q.chrom.empty() && q.pos_start == 0U && q.pos_end == 0U) return true;
    for (const auto& rg : bm.ranges) {
        if (!q.chrom.empty() && !chrom_matches(rg.chrom, q.chrom)) continue;
        if (q.pos_start != 0U && rg.pos_max < q.pos_start) continue;
        if (q.pos_end != 0U && rg.pos_min > q.pos_end) continue;
        return true;
    }
    return false;
}

void filter_decoded_bed_block(
    View raw,
    std::uint8_t fmt,
    const BedQuery& q,
    std::size_t max_rows,
    BedQueryResult& res
) {
    std::size_t pos = 0;
    bool in_fasta = false;
    while (pos < raw.size()) {
        LineSpan ls{};
        if (!next_line(raw, pos, ls)) break;
        const std::string_view sv(reinterpret_cast<const char*>(raw.data() + ls.off), ls.len);
        if (sv.empty()) continue;
        if (fmt == kFmtGff && sv == "##FASTA") {
            in_fasta = true;
            continue;
        }
        if (in_fasta) continue;
        if (is_comment_or_track(sv)) {
            if (q.include_header) res.header_lines.emplace_back(sv);
            continue;
        }
        const auto cols = split_tabs(sv);
        std::string_view c_sv;
        std::uint64_t st = 0, en = 0;
        if (fmt == kFmtGff && cols.size() == 9U) {
            c_sv = cols[0];
            if (!parse_u64_any(cols[3], st) || !parse_u64_any(cols[4], en)) continue;
        } else if (fmt == kFmtBed && cols.size() >= 3U) {
            c_sv = cols[0];
            if (!parse_u64_any(cols[1], st) || !parse_u64_any(cols[2], en)) continue;
        } else if (fmt == kFmtPaf && cols.size() >= 12U) {
            c_sv = cols[5];
            if (!parse_u64_any(cols[7], st) || !parse_u64_any(cols[8], en)) continue;
        } else {
            continue;
        }
        if (!q.chrom.empty() && !chrom_matches(c_sv, q.chrom)) continue;
        if (q.pos_start != 0U && en < q.pos_start) continue;
        if (q.pos_end != 0U && st > q.pos_end) continue;
        if (!q.feature.empty()) {
            bool feat_hit = false;
            if (fmt == kFmtGff) {
                if (cols[2] == q.feature) {
                    feat_hit = true;
                } else {
                    const bool is_std_type =
                        (q.feature == "gene" || q.feature == "transcript" || q.feature == "exon" ||
                         q.feature == "CDS" || q.feature == "UTR" || q.feature == "mRNA" ||
                         q.feature == "start_codon" || q.feature == "stop_codon" ||
                         q.feature == "five_prime_UTR" || q.feature == "three_prime_UTR");
                    if (!is_std_type && cols[8].find(q.feature) != std::string_view::npos) {
                        feat_hit = true;
                    }
                }
            } else {
                feat_hit = (sv.find(q.feature) != std::string_view::npos);
            }
            if (!feat_hit) continue;
        }
        ++res.records_matched;
        if (res.matched_lines.size() < max_rows) {
            res.matched_lines.emplace_back(sv);
        } else {
            res.truncated = true;
        }
    }
}

}  // namespace

// --- Public API -------------------------------------------------------------

bool is_gzip_bed_candidate(View data) {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return false;
    if (data[0] != 0x1FU || data[1] != 0x8BU || data[2] != 0x08U) return false;
    return sniff_gzip_bed(data);
}

bool is_bed_stream_candidate(View data) {
    if (data.size() < 24U) return false;
    const View prefix = data.subspan(0U, std::min<std::size_t>(data.size(), 256U * 1024U));
    if (prefix[0] == 0x1FU && prefix[1] == 0x8BU && prefix[2] == 0x08U) {
        return data.size() <= kMaxStreamRawBytes && sniff_gzip_bed(data);
    }
    return detect_plain_format(prefix) != 0U;
}

bool is_bed_candidate(View data) {
    if (data.size() < 24U || data.size() > kMaxRawBytes) return false;
    if (data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) return sniff_gzip_bed(data);
    return detect_plain_format(data) != 0U;
}

std::vector<std::pair<std::size_t, std::size_t>> plan_bed_chunks(
    View data,
    std::size_t target_chunk_bytes
) {
    if (data.empty()) return {};
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        if (data.size() <= kMaxStreamRawBytes) return {{0U, data.size()}};
        return {};
    }
    return plan_plain_bed_spans(data, target_chunk_bytes);
}

Bytes encode_payload_with_stats(View data, EncodeStats* stats) {
    if (stats) *stats = {};
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "HBG1 input size out of bounds");
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        return encode_bed_gzip(data, stats);
    }
    const std::uint8_t fmt = detect_plain_format(data);
    need(fmt != 0U, "input is not BED/GFF3/GTF/PAF");
    if (data.size() >= kIndexedMinRawBytes) {
        return encode_bed_indexed_multiblock(data, fmt, kIndexedBlockTargetBytes, stats);
    }
    return encode_bed_block(data, fmt, stats);
}

Bytes encode_payload(View data) {
    return encode_payload_with_stats(data, nullptr);
}

Bytes decode_payload(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBG1", 4U) == 0, "invalid HBG1 magic");
    Reader r{payload, 4U};
    const std::uint8_t mode = r.u8();
    Bytes out;
    if (mode == kModeBedBlock) {
        out = decode_bed_block_body(r);
    } else if (mode == kModeBedGzip) {
        out = decode_bed_gzip_body(r);
    } else if (mode == kModeBedIndexedMultiBlock) {
        out = decode_bed_indexed_multiblock_body(r);
    } else {
        fail("unknown HBG1 mode");
    }
    r.finish();
    return out;
}

BedIndexSummary inspect_bed_index(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBG1", 4U) == 0, "invalid HBG1 magic");
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeBedGzip) {
        is_gz = true;
        inner = unwrap_gzip_inner_hbg1_no_decode(payload);
    }
    const std::uint8_t imode = inner[4];
    if (imode == kModeBedIndexedMultiBlock) {
        const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
        Reader r{inner, 5U};
        return parse_bed_indexed_directory(r, base_off, is_gz, payload.size());
    }
    BedIndexSummary s{};
    s.indexed = false;
    s.is_gzip_wrapped = is_gz;
    s.format = inner.size() >= 6U ? inner[5] : 0U;
    s.compressed_bytes = payload.size();
    s.num_blocks = 1U;
    return s;
}

BedQueryResult query_bed_payload(View payload, const BedQuery& query) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBG1", 4U) == 0, "invalid HBG1 magic");
    BedQueryResult res{};
    res.index = inspect_bed_index(payload);
    if (query.info_only) return res;

    const std::size_t max_rows = (query.limit == 0U) ? 100000U : query.limit;
    if (res.index.indexed) {
        bool decoded_block0 = false;
        for (std::size_t i = 0; i < res.index.blocks.size(); ++i) {
            const auto& bm = res.index.blocks[i];
            const bool need_hdr = (i == 0U && query.include_header);
            const bool overlaps = bed_block_overlaps(bm, query);
            if (!overlaps && !need_hdr) continue;
            if (!overlaps && need_hdr && decoded_block0) continue;

            const View sub = payload.subspan(
                static_cast<std::size_t>(bm.payload_offset),
                static_cast<std::size_t>(bm.payload_size));
            const Bytes dec = decode_payload(sub);
            ++res.blocks_decoded;
            res.raw_bytes_decoded += dec.size();
            if (i == 0U) decoded_block0 = true;

            if (overlaps) {
                filter_decoded_bed_block(dec, res.index.format, query, max_rows, res);
            } else if (need_hdr) {
                std::size_t pos = 0;
                while (pos < dec.size()) {
                    LineSpan ls{};
                    if (!next_line(dec, pos, ls)) break;
                    const std::string_view sv(reinterpret_cast<const char*>(dec.data() + ls.off), ls.len);
                    if (!is_comment_or_track(sv)) break;
                    res.header_lines.emplace_back(sv);
                }
            }
            if (res.truncated && (!query.include_header || decoded_block0)) break;
        }
        return res;
    }

    View target = payload;
    if (payload[4] == kModeBedGzip) {
        target = unwrap_gzip_inner_hbg1_no_decode(payload);
    }
    const Bytes dec = decode_payload(target);
    res.blocks_decoded = 1U;
    res.raw_bytes_decoded = dec.size();
    res.index.raw_bytes = dec.size();
    filter_decoded_bed_block(dec, res.index.format, query, max_rows, res);
    return res;
}

}  // namespace halo::bed
