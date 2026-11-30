#include "halo_bam_codec.hpp"

#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_fastq_codec.hpp"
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

namespace halo::bam {
namespace {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

constexpr std::uint8_t kModeBamBlock = 0;
constexpr std::uint8_t kModeBamGzip = 1;
constexpr std::uint8_t kModeBamIndexed = 2;
constexpr std::uint8_t kModeSamBlock = 3;
constexpr std::uint8_t kModeSamIndexed = 4;
constexpr std::uint8_t kModeSamGzip = 5;

constexpr std::uint64_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxStreamRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxReads = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxGzipMembers = 524288U;
constexpr std::size_t kMaxGzipRecipesBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedBlockTargetBytes = 8ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedMinRawBytes = 16ULL * 1024ULL;
constexpr std::size_t kMaxMultiBlocks = 8192U;
constexpr std::size_t kMaxRefs = 1048576U;
constexpr std::size_t kMaxTemplates = 65536U;
constexpr std::size_t kMaxTagKeys = 65536U;
constexpr std::size_t kZstdFastThreshold = 16U * 1024U;

[[noreturn]] void fail(const char* msg) {
    throw std::runtime_error(std::string("HBM1: ") + msg);
}

void need(bool cond, const char* msg) {
    if (!cond) fail(msg);
}

void put_u8(Bytes& out, std::uint8_t v) { out.push_back(v); }

void put_u16le(Bytes& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void put_u32le(Bytes& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

std::uint16_t rd_u16le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8U);
}

std::uint32_t rd_u32le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
}

std::int32_t rd_i32le(const std::uint8_t* p) noexcept {
    return static_cast<std::int32_t>(rd_u32le(p));
}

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
        need(pos == data.size(), "trailing bytes in HBM1");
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
    else if (raw.size() <= 64U * 1024U) opts.level = 9;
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
    if (try_lzma && raw.size() >= 1024U && raw.size() <= 4ULL * 1024ULL * 1024ULL) {
        try {
            halo::lzma::Options lopts{};
            lopts.dictionary_bytes = std::min<std::size_t>(4U * 1024U * 1024U, std::max<std::size_t>(65536U, raw.size()));
            lopts.search_depth = 16U;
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

void write_qual_smart(
    Bytes& out,
    View qual_stream,
    const std::vector<std::uint32_t>& qual_lens,
    bool bam_raw_phred
) {
    bool use_rans = !qual_stream.empty() && !qual_lens.empty();
    std::size_t sum_len = 0;
    if (use_rans) {
        for (const std::uint32_t l : qual_lens) sum_len += l;
        if (sum_len != qual_stream.size()) use_rans = false;
    }
    Bytes shifted;
    if (use_rans) {
        if (bam_raw_phred) {
            shifted.resize(qual_stream.size());
            for (std::size_t i = 0; i < qual_stream.size(); ++i) {
                if (qual_stream[i] > 93U) { use_rans = false; break; }
                shifted[i] = static_cast<std::uint8_t>(qual_stream[i] + 33U);
            }
        } else {
            for (const std::uint8_t c : qual_stream) {
                if (c < 33U || c > 126U) { use_rans = false; break; }
            }
        }
    }
    if (use_rans) {
        try {
            const View src = bam_raw_phred ? View(shifted) : qual_stream;
            const Bytes rcomp = halo::bio::encode_phred_block(src, qual_lens);
            put_u8(out, 1U);
            put_varint(out, rcomp.size());
            out.insert(out.end(), rcomp.begin(), rcomp.end());
            return;
        } catch (...) {
        }
    }
    put_u8(out, 0U);
    write_blob(out, qual_stream, /*try_lzma=*/false);
}

Bytes read_qual_smart(
    Reader& r,
    std::size_t max_raw,
    const std::vector<std::uint32_t>& qual_lens,
    bool bam_raw_phred
) {
    const std::uint8_t qmode = r.u8();
    if (qmode == 0U) return read_blob(r, max_raw);
    need(qmode == 1U, "unknown HBM1 qual mode");
    const std::size_t clen = static_cast<std::size_t>(r.varint(max_raw + 65536U));
    const View comp = r.take(clen);
    Bytes dec = halo::bio::decode_phred_block(comp, qual_lens);
    if (bam_raw_phred) {
        for (std::uint8_t& c : dec) {
            need(c >= 33U, "corrupt BAM Phred+33 byte");
            c = static_cast<std::uint8_t>(c - 33U);
        }
    }
    return dec;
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

struct LineSpan {
    std::size_t off = 0;
    std::size_t len = 0;
    std::uint8_t eol = 0;  // 0 = LF, 1 = CRLF, 2 = NONE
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
    if (eol == 0U) out.push_back('\n');
    else if (eol == 1U) {
        out.push_back('\r');
        out.push_back('\n');
    }
}

bool parse_i64_strict(std::string_view s, std::int64_t& out) noexcept {
    if (s.empty() || s.size() > 21U) return false;
    if (s.size() > 1U && s[0] == '0') return false;
    if (s.size() > 2U && s[0] == '-' && s[1] == '0') return false;
    std::int64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_u64_strict(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty() || s.size() > 20U) return false;
    if (s.size() > 1U && s[0] == '0') return false;
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

void append_i64_ascii(Bytes& out, std::int64_t v) {
    char buf[32];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.insert(out.end(), buf, ptr);
}

void append_u64_ascii(Bytes& out, std::uint64_t v) {
    char buf[32];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.insert(out.end(), buf, ptr);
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
    cols.reserve(16U);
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

// --- Pure-Integer Sliding-Pileup Reference-Free Consensus (Zero External Ref) -

struct PileupSlot {
    std::int32_t ref_id = -2;
    std::int32_t ref_pos = -1;
    std::array<std::uint8_t, 4U> cnt = {0U, 0U, 0U, 0U};  // A, C, G, T
    std::uint8_t best = 1U;                               // 4-bit BAM code (1,2,4,8)
};

struct PileupConsensus {
    static constexpr std::size_t kMask = 65535U;
    std::vector<PileupSlot> table;

    PileupConsensus() : table(kMask + 1U) {}

    std::uint8_t predict(std::int32_t ref_id, std::int32_t rpos) const noexcept {
        const auto& s = table[static_cast<std::size_t>(rpos) & kMask];
        if (s.ref_id == ref_id && s.ref_pos == rpos) return s.best;
        return 1U;
    }

    void update(std::int32_t ref_id, std::int32_t rpos, std::uint8_t b4) noexcept {
        auto& s = table[static_cast<std::size_t>(rpos) & kMask];
        if (s.ref_id != ref_id || s.ref_pos != rpos) {
            s.ref_id = ref_id;
            s.ref_pos = rpos;
            s.cnt = {0U, 0U, 0U, 0U};
            s.best = (b4 == 1U || b4 == 2U || b4 == 4U || b4 == 8U) ? b4 : 1U;
        }
        unsigned idx = 4U;
        if (b4 == 1U) idx = 0U;
        else if (b4 == 2U) idx = 1U;
        else if (b4 == 4U) idx = 2U;
        else if (b4 == 8U) idx = 3U;
        if (idx < 4U) {
            if (s.cnt[idx] < 255U) ++s.cnt[idx];
            static constexpr std::uint8_t kCode[4] = {1U, 2U, 4U, 8U};
            std::uint8_t best_c = s.cnt[0];
            std::uint8_t best_b = kCode[0];
            for (unsigned i = 1U; i < 4U; ++i) {
                if (s.cnt[i] > best_c) {
                    best_c = s.cnt[i];
                    best_b = kCode[i];
                }
            }
            s.best = best_b;
        }
    }
};

// Pure-integer BAM reg2bin(beg, end) per SAMv1 spec Section 5.3
std::uint16_t bam_reg2bin(std::int32_t beg, std::int32_t end) noexcept {
    if (beg < 0) return 4680U;
    if (end <= beg) end = beg + 1;
    --end;
    if ((beg >> 14) == (end >> 14)) return static_cast<std::uint16_t>(((1 << 15) - 1) / 7 + (beg >> 14));
    if ((beg >> 17) == (end >> 17)) return static_cast<std::uint16_t>(((1 << 12) - 1) / 7 + (beg >> 17));
    if ((beg >> 20) == (end >> 20)) return static_cast<std::uint16_t>(((1 << 9) - 1) / 7 + (beg >> 20));
    if ((beg >> 23) == (end >> 23)) return static_cast<std::uint16_t>(((1 << 6) - 1) / 7 + (beg >> 23));
    if ((beg >> 26) == (end >> 26)) return static_cast<std::uint16_t>(((1 << 3) - 1) / 7 + (beg >> 26));
    return 0U;
}

std::int32_t cigar_ref_len(const std::uint32_t* cigar, std::size_t n_op) noexcept {
    std::int64_t rlen = 0;
    for (std::size_t i = 0; i < n_op; ++i) {
        const std::uint32_t op = cigar[i] & 0x0FU;
        const std::uint32_t len = cigar[i] >> 4U;
        if (op == 0U || op == 2U || op == 3U || op == 7U || op == 8U) rlen += len;
    }
    return static_cast<std::int32_t>(std::min<std::int64_t>(rlen, std::numeric_limits<std::int32_t>::max()));
}

constexpr char kBamBaseLut[16] = {'=', 'A', 'C', 'M', 'G', 'R', 'S', 'V', 'T', 'W', 'Y', 'H', 'K', 'D', 'B', 'N'};
constexpr char kCigarOpLut[16] = {'M', 'I', 'D', 'N', 'S', 'H', 'P', '=', 'X', '?', '?', '?', '?', '?', '?', '?'};

std::uint8_t ascii_to_bam4(char c) noexcept {
    switch (c) {
        case '=': return 0U;
        case 'A': case 'a': return 1U;
        case 'C': case 'c': return 2U;
        case 'M': case 'm': return 3U;
        case 'G': case 'g': return 4U;
        case 'R': case 'r': return 5U;
        case 'S': case 's': return 6U;
        case 'V': case 'v': return 7U;
        case 'T': case 't': return 8U;
        case 'W': case 'w': return 9U;
        case 'Y': case 'y': return 10U;
        case 'H': case 'h': return 11U;
        case 'K': case 'k': return 12U;
        case 'D': case 'd': return 13U;
        case 'B': case 'b': return 14U;
        case 'N': case 'n': return 15U;
        default: return 15U;
    }
}

bool parse_sam_cigar(std::string_view sv, std::vector<std::uint32_t>& ops) {
    ops.clear();
    if (sv == "*") return true;
    std::size_t i = 0;
    while (i < sv.size()) {
        std::uint32_t len = 0;
        const std::size_t start = i;
        while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') {
            if (len > 26843545U) return false;
            len = len * 10U + static_cast<std::uint32_t>(sv[i] - '0');
            ++i;
        }
        if (i == start || i >= sv.size() || len == 0U) return false;
        std::uint32_t op = 15U;
        switch (sv[i++]) {
            case 'M': op = 0U; break;
            case 'I': op = 1U; break;
            case 'D': op = 2U; break;
            case 'N': op = 3U; break;
            case 'S': op = 4U; break;
            case 'H': op = 5U; break;
            case 'P': op = 6U; break;
            case '=': op = 7U; break;
            case 'X': op = 8U; break;
            default: return false;
        }
        ops.push_back((len << 4U) | op);
    }
    return !ops.empty();
}

// --- Per-Tag Template + 1-Bit Consecutive-Row Carryover (Binary BAM Aux & Text SAM Tags) -

std::size_t bam_aux_elem_size(char t) noexcept {
    switch (t) {
        case 'A': case 'c': case 'C': return 1U;
        case 's': case 'S': return 2U;
        case 'i': case 'I': case 'f': return 4U;
        default: return 0U;
    }
}

struct TagColumnEncoder {
    std::unordered_map<std::string, std::uint32_t> key_map;
    std::vector<std::string> keys;
    std::vector<Bytes> prev_val;
    std::vector<BitPacker> same_bits;
    std::vector<Bytes> val_streams;

    std::unordered_map<std::string, std::uint32_t> tpl_map;
    std::vector<std::vector<std::uint32_t>> templates;
    Bytes row_tpl_ids;

    std::uint32_t intern_key(const std::string& k) {
        const auto it = key_map.find(k);
        if (it != key_map.end()) return it->second;
        need(keys.size() < kMaxTagKeys, "too many distinct BAM/SAM aux tag keys");
        const std::uint32_t id = static_cast<std::uint32_t>(keys.size());
        key_map.emplace(k, id);
        keys.push_back(k);
        prev_val.emplace_back();
        same_bits.emplace_back();
        val_streams.emplace_back();
        return id;
    }

    void emit_row(const std::vector<std::uint32_t>& rkeys, const std::vector<View>& rvals) {
        std::string tsig;
        tsig.reserve(rkeys.size() * 4U);
        for (const std::uint32_t kid : rkeys) {
            tsig.push_back(static_cast<char>(kid & 0xFFU));
            tsig.push_back(static_cast<char>((kid >> 8U) & 0xFFU));
            tsig.push_back(static_cast<char>((kid >> 16U) & 0xFFU));
            tsig.push_back(static_cast<char>((kid >> 24U) & 0xFFU));
        }
        std::uint32_t tid = 0;
        const auto tit = tpl_map.find(tsig);
        if (tit == tpl_map.end()) {
            need(templates.size() < kMaxTemplates, "too many aux tag templates");
            tid = static_cast<std::uint32_t>(templates.size());
            tpl_map.emplace(std::move(tsig), tid);
            templates.push_back(rkeys);
        } else {
            tid = tit->second;
        }
        put_varint(row_tpl_ids, tid);
        for (std::size_t i = 0; i < rkeys.size(); ++i) {
            const std::uint32_t kid = rkeys[i];
            const View v = rvals[i];
            if (prev_val[kid].size() == v.size() &&
                (v.empty() || std::memcmp(prev_val[kid].data(), v.data(), v.size()) == 0)) {
                same_bits[kid].push(true);
            } else {
                same_bits[kid].push(false);
                prev_val[kid].assign(v.begin(), v.end());
                put_varint(val_streams[kid], v.size());
                val_streams[kid].insert(val_streams[kid].end(), v.begin(), v.end());
            }
        }
    }

    void add_bam_aux(View aux) {
        if (aux.empty()) {
            emit_row({}, {});
            return;
        }
        std::vector<std::uint32_t> rkeys;
        std::vector<View> rvals;
        std::size_t p = 0;
        bool ok = true;
        while (p < aux.size()) {
            if (aux.size() - p < 3U || rkeys.size() >= 64U) {
                ok = false;
                break;
            }
            const char t0 = static_cast<char>(aux[p]);
            const char t1 = static_cast<char>(aux[p + 1U]);
            const char vt = static_cast<char>(aux[p + 2U]);
            p += 3U;
            std::size_t vlen = 0;
            if (const std::size_t es = bam_aux_elem_size(vt); es > 0U) {
                if (aux.size() - p < es) { ok = false; break; }
                vlen = es;
            } else if (vt == 'Z' || vt == 'H') {
                const void* z = std::memchr(aux.data() + p, 0, aux.size() - p);
                if (!z) { ok = false; break; }
                vlen = static_cast<std::size_t>(static_cast<const std::uint8_t*>(z) - (aux.data() + p)) + 1U;
            } else if (vt == 'B') {
                if (aux.size() - p < 5U) { ok = false; break; }
                const std::size_t sub_sz = bam_aux_elem_size(static_cast<char>(aux[p]));
                const std::uint32_t cnt = rd_u32le(aux.data() + p + 1U);
                if (sub_sz == 0U || cnt > (aux.size() - p - 5U) / sub_sz) { ok = false; break; }
                vlen = 5U + static_cast<std::size_t>(cnt) * sub_sz;
            } else {
                ok = false;
                break;
            }
            std::string k;
            k.push_back(t0);
            k.push_back(t1);
            k.push_back(vt);
            rkeys.push_back(intern_key(k));
            rvals.push_back(aux.subspan(p, vlen));
            p += vlen;
        }
        if (!ok || tpl_map.size() + 2U >= kMaxTemplates) {
            rkeys.clear();
            rvals.clear();
            rkeys.push_back(intern_key(""));
            rvals.push_back(aux);
        }
        emit_row(rkeys, rvals);
    }

    void add_sam_tags(std::string_view tags_with_leading_tab) {
        if (tags_with_leading_tab.empty()) {
            emit_row({}, {});
            return;
        }
        std::vector<std::uint32_t> rkeys;
        std::vector<View> rvals;
        bool ok = (tags_with_leading_tab[0] == '\t');
        std::size_t p = 1U;
        while (ok && p <= tags_with_leading_tab.size()) {
            const std::size_t tab = tags_with_leading_tab.find('\t', p);
            const std::string_view tok = (tab == std::string_view::npos)
                ? tags_with_leading_tab.substr(p)
                : tags_with_leading_tab.substr(p, tab - p);
            if (tok.size() >= 5U && tok[2] == ':' && tok[4] == ':' && rkeys.size() < 64U) {
                std::string k(tok.substr(0U, 5U));
                const std::string_view val = tok.substr(5U);
                rkeys.push_back(intern_key(k));
                rvals.push_back(View(reinterpret_cast<const std::uint8_t*>(val.data()), val.size()));
            } else {
                ok = false;
                break;
            }
            if (tab == std::string_view::npos) break;
            p = tab + 1U;
        }
        if (!ok || tpl_map.size() + 2U >= kMaxTemplates) {
            rkeys.clear();
            rvals.clear();
            rkeys.push_back(intern_key(""));
            rvals.push_back(View(reinterpret_cast<const std::uint8_t*>(tags_with_leading_tab.data()), tags_with_leading_tab.size()));
        }
        emit_row(rkeys, rvals);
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
            put_varint(out, t.size());
            for (const std::uint32_t kid : t) put_varint(out, kid);
        }
        write_blob(out, row_tpl_ids, /*try_lzma=*/true);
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

std::vector<Bytes> decode_tag_column(View blob, std::size_t num_rows, bool is_sam_text) {
    Reader r{blob, 0U};
    const std::size_t nkeys = static_cast<std::size_t>(r.varint(kMaxTagKeys));
    std::vector<std::string> keys(nkeys);
    for (std::size_t i = 0; i < nkeys; ++i) {
        const std::size_t kl = static_cast<std::size_t>(r.varint(64U));
        const View kv = r.take(kl);
        keys[i].assign(reinterpret_cast<const char*>(kv.data()), kv.size());
    }
    const std::size_t ntpl = static_cast<std::size_t>(r.varint(kMaxTemplates + 1U));
    std::vector<std::vector<std::uint32_t>> templates(ntpl);
    for (std::size_t i = 0; i < ntpl; ++i) {
        const std::size_t nk = static_cast<std::size_t>(r.varint(128U));
        templates[i].resize(nk);
        for (std::size_t j = 0; j < nk; ++j) {
            const std::uint32_t kid = static_cast<std::uint32_t>(r.varint(nkeys));
            need(kid < nkeys, "aux tag key id out of range");
            templates[i][j] = kid;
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

    std::vector<Bytes> prev_val(nkeys);
    std::vector<Bytes> rows(num_rows);
    Reader tr{tpl_ids_raw, 0U};
    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t tid = static_cast<std::size_t>(tr.varint(ntpl));
        need(tid < ntpl, "aux template id out of range");
        auto& out = rows[row];
        for (const std::uint32_t kid : templates[tid]) {
            if (!bit_readers[kid].next()) {
                const std::size_t vl = static_cast<std::size_t>(val_readers[kid].varint(kMaxRawBytes));
                const View vv = val_readers[kid].take(vl);
                prev_val[kid].assign(vv.begin(), vv.end());
            }
            const auto& kstr = keys[kid];
            if (!kstr.empty()) {
                if (is_sam_text) out.push_back('\t');
                out.insert(out.end(), kstr.begin(), kstr.end());
            }
            out.insert(out.end(), prev_val[kid].begin(), prev_val[kid].end());
        }
    }
    tr.finish();
    return rows;
}

// --- Format Detection (BAM\x01 Binary & Plain SAM Text) ---------------------

bool sniff_bam_plain(View data) noexcept {
    if (data.size() < 12U) return false;
    if (std::memcmp(data.data(), "BAM\x01", 4U) != 0) return false;
    const std::uint32_t l_text = rd_u32le(data.data() + 4U);
    if (static_cast<std::uint64_t>(8U) + l_text + 4U > data.size()) return true;  // truncated sniff prefix of large BAM header
    const std::int32_t n_ref = rd_i32le(data.data() + 8U + l_text);
    return n_ref >= 0 && n_ref <= static_cast<std::int32_t>(kMaxRefs);
}

bool sniff_sam_plain(View data) noexcept {
    if (data.size() < 24U) return false;
    const std::size_t scan = std::min<std::size_t>(data.size(), 256U * 1024U);
    bool saw_sam_hdr = false;
    std::size_t aln_ok = 0;
    std::size_t data_rows = 0;
    std::size_t pos = 0;
    while (pos < scan && data_rows < 32U) {
        LineSpan ls{};
        if (!next_line(data, pos, ls)) break;
        if (pos == scan && ls.eol == 2U && scan < data.size()) break;
        const std::string_view sv(reinterpret_cast<const char*>(data.data() + ls.off), ls.len);
        if (sv.empty()) continue;
        if (sv[0] == '@') {
            if (sv.size() >= 4U && sv[3] == '\t' &&
                (sv.substr(0U, 3U) == "@HD" || sv.substr(0U, 3U) == "@SQ" ||
                 sv.substr(0U, 3U) == "@RG" || sv.substr(0U, 3U) == "@PG" || sv.substr(0U, 3U) == "@CO")) {
                saw_sam_hdr = true;
                continue;
            }
            return false;  // FASTQ header starts with '@' without @HD/@SQ/@RG/@PG\t!
        }
        if (sv[0] == '#' || sv[0] == '>') return false;
        const auto cols = split_tabs(sv);
        if (cols.size() < 11U) return false;
        ++data_rows;
        std::uint64_t flag = 0, gpos = 0, mapq = 0, pnext = 0;
        std::int64_t tlen = 0;
        if (parse_u64_strict(cols[1], flag) && flag <= 65535U &&
            parse_u64_strict(cols[3], gpos) &&
            parse_u64_strict(cols[4], mapq) && mapq <= 255U &&
            parse_u64_strict(cols[7], pnext) &&
            parse_i64_strict(cols[8], tlen) &&
            (cols[9] == "*" || cols[10] == "*" || cols[9].size() == cols[10].size())) {
            ++aln_ok;
        }
    }
    if (saw_sam_hdr && (data_rows == 0U || aln_ok == data_rows)) return true;
    return data_rows >= 4U && aln_ok == data_rows;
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

// Returns 1 if gzip wraps BAM\x01, 2 if gzip wraps SAM, 0 otherwise.
std::uint8_t sniff_gzip_bam_or_sam(View data) noexcept {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return 0U;
    Bytes sample;
    std::size_t p = 0;
    std::size_t members = 0;
    while (p < data.size() && sample.size() < 256U * 1024U && members < 16U) {
        const auto h = parse_gzip_header(data, p);
        if (!h) break;
        const std::size_t room = data.size() - *h;
        auto inf = halo::deflate_replay::inflate(data.subspan(*h, room), 256U * 1024U);
        if (!inf) {
            if (members == 0U) inf = halo::deflate_replay::inflate(data.subspan(*h, room), 8U * 1024U * 1024U);
            if (!inf) return 0U;
        }
        if (inf->bytes.empty()) {
            if (members == 0U) return 0U;
            break;  // BGZF empty EOF block
        }
        const std::size_t take_n = std::min<std::size_t>(inf->bytes.size(), 256U * 1024U - sample.size());
        sample.insert(sample.end(), inf->bytes.begin(), inf->bytes.begin() + static_cast<std::ptrdiff_t>(take_n));
        const std::size_t trailer = *h + inf->consumed;
        if (inf->consumed == 0U || trailer + 8U > data.size()) break;
        p = trailer + 8U;
        ++members;
    }
    if (sniff_bam_plain(sample)) return 1U;
    if (sniff_sam_plain(sample)) return 2U;
    return 0U;
}

// --- BAM Header Parsing & Record-Aligned Multi-Block Slicing ----------------

struct BamHeaderInfo {
    std::size_t header_end = 0;  // byte offset where alignment records begin
    std::vector<std::string> ref_names;
};

BamHeaderInfo parse_bam_header(View bam_raw) {
    need(bam_raw.size() >= 12U && std::memcmp(bam_raw.data(), "BAM\x01", 4U) == 0, "invalid BAM magic");
    const std::uint32_t l_text = rd_u32le(bam_raw.data() + 4U);
    need(static_cast<std::uint64_t>(8U) + l_text + 4U <= bam_raw.size(), "truncated BAM header text");
    std::size_t p = 8U + l_text;
    const std::int32_t n_ref = rd_i32le(bam_raw.data() + p);
    need(n_ref >= 0 && static_cast<std::size_t>(n_ref) <= kMaxRefs, "invalid BAM n_ref");
    p += 4U;

    BamHeaderInfo info{};
    info.ref_names.reserve(static_cast<std::size_t>(n_ref));
    for (std::int32_t i = 0; i < n_ref; ++i) {
        need(bam_raw.size() - p >= 4U, "truncated BAM ref l_name");
        const std::uint32_t l_name = rd_u32le(bam_raw.data() + p);
        p += 4U;
        need(l_name >= 1U && bam_raw.size() - p >= static_cast<std::uint64_t>(l_name) + 4U, "truncated BAM ref entry");
        const std::size_t slen = (bam_raw[p + l_name - 1U] == 0U) ? (l_name - 1U) : l_name;
        info.ref_names.emplace_back(reinterpret_cast<const char*>(bam_raw.data() + p), slen);
        p += l_name + 4U;  // skip name + l_ref
    }
    info.header_end = p;
    return info;
}

// --- Mode 0: Single-Block Binary BAM Records Codec (Headerless or With Header) -

Bytes encode_bam_records_block(View recs_raw, EncodeStats* stats) {
    need(recs_raw.size() <= kMaxRawBytes, "BAM block size out of bounds");
    PileupConsensus pileup;

    Bytes ref_deltas;
    Bytes pos_deltas;
    Bytes flag_stream;
    Bytes mapq_stream;
    Bytes bin_residuals;
    Bytes lseq_stream;
    Bytes next_ref_deltas;
    Bytes next_pos_deltas;
    Bytes tlen_stream;
    Bytes qname_lcp;
    Bytes qname_suffix;
    Bytes ncigar_stream;
    Bytes cigar_ops_stream;
    Bytes seq_aligned_res;
    Bytes seq_unaligned;
    Bytes seq_odd_pad;
    BitPacker qual_missing_bits;
    Bytes qual_stream;
    std::vector<std::uint32_t> qual_lens;
    TagColumnEncoder aux_enc;

    std::string prev_qname;
    std::int32_t prev_ref = 0;
    std::unordered_map<std::int32_t, std::int32_t> prev_pos_by_ref;
    std::uint64_t num_reads = 0;
    std::size_t p = 0;
    std::vector<std::uint32_t> cigar_buf;

    while (p < recs_raw.size()) {
        need(recs_raw.size() - p >= 36U, "truncated BAM record header");
        const std::uint32_t block_size = rd_u32le(recs_raw.data() + p);
        p += 4U;
        need(block_size >= 32U && block_size <= recs_raw.size() - p, "invalid BAM block_size");
        const View rec = recs_raw.subspan(p, block_size);
        p += block_size;

        const std::int32_t ref_id = rd_i32le(rec.data() + 0U);
        const std::int32_t pos = rd_i32le(rec.data() + 4U);
        const std::uint8_t l_read_name = rec[8U];
        const std::uint8_t mapq = rec[9U];
        const std::uint16_t bin = rd_u16le(rec.data() + 10U);
        const std::uint16_t n_cigar_op = rd_u16le(rec.data() + 12U);
        const std::uint16_t flag = rd_u16le(rec.data() + 14U);
        const std::int32_t l_seq = rd_i32le(rec.data() + 16U);
        const std::int32_t next_ref = rd_i32le(rec.data() + 20U);
        const std::int32_t next_pos = rd_i32le(rec.data() + 24U);
        const std::int32_t tlen = rd_i32le(rec.data() + 28U);
        need(l_read_name >= 1U && l_seq >= 0, "invalid BAM record fields");

        const std::size_t seq_bytes = static_cast<std::size_t>((l_seq + 1) / 2);
        const std::size_t cigar_bytes = static_cast<std::size_t>(n_cigar_op) * 4U;
        const std::size_t fixed_body = 32U + static_cast<std::size_t>(l_read_name) + cigar_bytes + seq_bytes + static_cast<std::size_t>(l_seq);
        need(fixed_body <= block_size, "BAM record variable fields overflow block_size");

        const std::size_t qn_off = 32U;
        const std::size_t cig_off = qn_off + l_read_name;
        const std::size_t seq_off = cig_off + cigar_bytes;
        const std::size_t qual_off = seq_off + seq_bytes;
        const std::size_t aux_off = qual_off + static_cast<std::size_t>(l_seq);

        // Coordinate & core field deltas
        put_varint(ref_deltas, zigzag_enc(static_cast<std::int64_t>(ref_id) - static_cast<std::int64_t>(prev_ref)));
        prev_ref = ref_id;
        const std::int32_t pp = prev_pos_by_ref[ref_id];
        put_varint(pos_deltas, zigzag_enc(static_cast<std::int64_t>(pos) - static_cast<std::int64_t>(pp)));
        prev_pos_by_ref[ref_id] = pos;

        put_u16le(flag_stream, flag);
        put_u8(mapq_stream, mapq);
        put_varint(lseq_stream, static_cast<std::uint64_t>(l_seq));
        put_varint(next_ref_deltas, zigzag_enc(static_cast<std::int64_t>(next_ref) - static_cast<std::int64_t>(ref_id)));
        put_varint(next_pos_deltas, zigzag_enc(static_cast<std::int64_t>(next_pos) - static_cast<std::int64_t>(pos)));
        put_varint(tlen_stream, zigzag_enc(static_cast<std::int64_t>(tlen)));

        // QNAME prefix-delta (stores exact l_read_name bytes including NUL!)
        const std::string_view qn(reinterpret_cast<const char*>(rec.data() + qn_off), l_read_name);
        std::size_t lcp = 0;
        const std::size_t lmax = std::min<std::size_t>({prev_qname.size(), qn.size(), 255U});
        while (lcp < lmax && prev_qname[lcp] == qn[lcp]) ++lcp;
        put_u8(qname_lcp, static_cast<std::uint8_t>(lcp));
        put_varint(qname_suffix, qn.size() - lcp);
        qname_suffix.insert(qname_suffix.end(), qn.begin() + static_cast<std::ptrdiff_t>(lcp), qn.end());
        prev_qname.assign(qn);

        // CIGAR
        cigar_buf.resize(n_cigar_op);
        for (std::size_t i = 0; i < n_cigar_op; ++i) {
            cigar_buf[i] = rd_u32le(rec.data() + cig_off + i * 4U);
            put_varint(cigar_ops_stream, cigar_buf[i]);
        }
        put_varint(ncigar_stream, n_cigar_op);

        // Bin residual via pure-integer reg2bin
        const std::int32_t rlen = (n_cigar_op > 0U && !(flag & 4U)) ? cigar_ref_len(cigar_buf.data(), n_cigar_op) : 1;
        const std::uint16_t pred_bin = (ref_id >= 0 && pos >= 0) ? bam_reg2bin(pos, pos + std::max<std::int32_t>(1, rlen)) : 4680U;
        put_u16le(bin_residuals, static_cast<std::uint16_t>(bin ^ pred_bin));

        // SEQ via Sliding-Pileup Reference-Free Consensus
        const std::uint8_t* seq_p = rec.data() + seq_off;
        auto get_base = [&](std::size_t qi) noexcept -> std::uint8_t {
            const std::uint8_t b = seq_p[qi >> 1U];
            return (qi & 1U) ? (b & 0x0FU) : (b >> 4U);
        };
        if (l_seq > 0) {
            if (ref_id >= 0 && pos >= 0 && !(flag & 4U) && n_cigar_op > 0U) {
                std::int32_t rpos = pos;
                std::size_t qpos = 0;
                for (const std::uint32_t cop : cigar_buf) {
                    const std::uint32_t op = cop & 0x0FU;
                    const std::uint32_t clen = cop >> 4U;
                    if (op == 0U || op == 7U || op == 8U) {
                        for (std::uint32_t k = 0; k < clen && qpos < static_cast<std::size_t>(l_seq); ++k) {
                            const std::uint8_t actual = get_base(qpos++);
                            const std::uint8_t pred = pileup.predict(ref_id, rpos);
                            seq_aligned_res.push_back(static_cast<std::uint8_t>(actual ^ pred));
                            pileup.update(ref_id, rpos, actual);
                            ++rpos;
                        }
                    } else if (op == 1U || op == 4U) {
                        for (std::uint32_t k = 0; k < clen && qpos < static_cast<std::size_t>(l_seq); ++k) {
                            seq_unaligned.push_back(get_base(qpos++));
                        }
                    } else if (op == 2U || op == 3U) {
                        rpos += static_cast<std::int32_t>(clen);
                    }
                }
                while (qpos < static_cast<std::size_t>(l_seq)) {
                    seq_unaligned.push_back(get_base(qpos++));
                }
            } else {
                for (std::size_t qi = 0; qi < static_cast<std::size_t>(l_seq); ++qi) {
                    seq_unaligned.push_back(get_base(qi));
                }
            }
            if ((l_seq & 1) != 0) {
                seq_odd_pad.push_back(static_cast<std::uint8_t>(seq_p[seq_bytes - 1U] & 0x0FU));
            }
        }

        // QUAL (compact 1-bit all-0xFF missing flag)
        const View qual_v = rec.subspan(qual_off, static_cast<std::size_t>(l_seq));
        bool all_ff = !qual_v.empty();
        for (const std::uint8_t q : qual_v) {
            if (q != 0xFFU) { all_ff = false; break; }
        }
        qual_missing_bits.push(all_ff);
        if (!all_ff && !qual_v.empty()) {
            qual_stream.insert(qual_stream.end(), qual_v.begin(), qual_v.end());
            qual_lens.push_back(static_cast<std::uint32_t>(qual_v.size()));
        }

        // AUX tags via per-tag carryover
        aux_enc.add_bam_aux(rec.subspan(aux_off));
        ++num_reads;
    }

    qual_missing_bits.flush();

    Bytes out;
    out.insert(out.end(), {'H', 'B', 'M', '1'});
    put_u8(out, kModeBamBlock);
    put_varint(out, recs_raw.size());
    put_varint(out, num_reads);

    write_blob(out, ref_deltas, /*try_lzma=*/false);
    write_blob(out, pos_deltas, /*try_lzma=*/false);
    write_blob(out, flag_stream, /*try_lzma=*/false);
    write_blob(out, mapq_stream, /*try_lzma=*/false);
    write_blob(out, bin_residuals, /*try_lzma=*/false);
    write_blob(out, lseq_stream, /*try_lzma=*/false);
    write_blob(out, next_ref_deltas, /*try_lzma=*/false);
    write_blob(out, next_pos_deltas, /*try_lzma=*/false);
    write_blob(out, tlen_stream, /*try_lzma=*/false);

    const std::size_t qn_start = out.size();
    write_blob(out, qname_lcp, /*try_lzma=*/false);
    write_blob(out, qname_suffix, /*try_lzma=*/true);
    const std::size_t qname_bytes = out.size() - qn_start;

    write_blob(out, ncigar_stream, /*try_lzma=*/false);
    write_blob(out, cigar_ops_stream, /*try_lzma=*/false);

    const std::size_t sq_start = out.size();
    write_blob(out, seq_aligned_res, /*try_lzma=*/true);
    write_blob(out, seq_unaligned, /*try_lzma=*/false);
    write_blob(out, seq_odd_pad, /*try_lzma=*/false);
    const std::size_t seq_bytes_comp = out.size() - sq_start;

    const std::size_t ql_start = out.size();
    write_blob(out, qual_missing_bits.bytes, /*try_lzma=*/false);
    write_qual_smart(out, qual_stream, qual_lens, /*bam_raw_phred=*/true);
    const std::size_t qual_bytes_comp = out.size() - ql_start;

    const std::size_t ax_start = out.size();
    const Bytes aux_blob = aux_enc.finish();
    put_varint(out, aux_blob.size());
    out.insert(out.end(), aux_blob.begin(), aux_blob.end());
    const std::size_t aux_bytes_comp = out.size() - ax_start;

    if (stats) {
        stats->mode = kModeBamBlock;
        stats->raw_bytes = recs_raw.size();
        stats->total_encoded_bytes = out.size();
        stats->num_reads = num_reads;
        stats->seq_bytes = seq_bytes_comp;
        stats->qual_bytes = qual_bytes_comp;
        stats->aux_bytes = aux_bytes_comp;
        stats->qname_bytes = qname_bytes;
    }
    return out;
}

Bytes decode_bam_records_block_body(Reader& r) {
    const std::size_t raw_size = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    const std::size_t num_reads = static_cast<std::size_t>(r.varint(kMaxReads));

    const Bytes ref_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes pos_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes flags = read_blob(r, num_reads * 2U + 64U);
    const Bytes mapqs = read_blob(r, num_reads + 64U);
    const Bytes bin_res = read_blob(r, num_reads * 2U + 64U);
    const Bytes lseqs = read_blob(r, num_reads * 10U + 64U);
    const Bytes nref_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes npos_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes tlens = read_blob(r, num_reads * 10U + 64U);
    const Bytes qn_lcp = read_blob(r, num_reads + 64U);
    const Bytes qn_suf = read_blob(r, raw_size + num_reads * 5U + 64U);
    const Bytes ncig = read_blob(r, num_reads * 5U + 64U);
    const Bytes cig_ops = read_blob(r, raw_size + 64U);
    const Bytes seq_al = read_blob(r, raw_size * 2U + 64U);
    const Bytes seq_un = read_blob(r, raw_size * 2U + 64U);
    const Bytes seq_pad = read_blob(r, num_reads + 64U);
    const Bytes qual_mb = read_blob(r, num_reads / 8U + 64U);
    std::vector<std::uint32_t> qual_lens;
    {
        Reader rl_pre{lseqs, 0U};
        BitUnpacker qmb_pre{qual_mb, 0U, 0U};
        qual_lens.reserve(num_reads);
        for (std::size_t ri = 0; ri < num_reads; ++ri) {
            const std::uint32_t ls = static_cast<std::uint32_t>(rl_pre.varint(kMaxRawBytes));
            const bool all_ff = qmb_pre.next();
            if (!all_ff && ls > 0U) qual_lens.push_back(ls);
        }
    }
    const Bytes qual_raw = read_qual_smart(r, raw_size + 64U, qual_lens, /*bam_raw_phred=*/true);
    const std::size_t aux_len = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    const View aux_blob = r.take(aux_len);
    const auto aux_rows = decode_tag_column(aux_blob, num_reads, /*is_sam_text=*/false);

    need(flags.size() == num_reads * 2U && mapqs.size() == num_reads &&
         bin_res.size() == num_reads * 2U && qn_lcp.size() == num_reads,
         "BAM fixed stream length mismatch");

    Reader rr{ref_d, 0U}, rp{pos_d, 0U}, rl{lseqs, 0U}, rnr{nref_d, 0U}, rnp{npos_d, 0U}, rt{tlens, 0U};
    Reader rqs{qn_suf, 0U}, rnc{ncig, 0U}, rco{cig_ops, 0U};
    BitUnpacker qmb{qual_mb, 0U, 0U};

    std::size_t ai = 0, ui = 0, pi = 0, qi_off = 0;
    PileupConsensus pileup;
    std::string prev_qname;
    std::int32_t prev_ref = 0;
    std::unordered_map<std::int32_t, std::int32_t> prev_pos_by_ref;
    std::vector<std::uint32_t> cigar_buf;
    Bytes seq_nibbles;

    Bytes out;
    out.reserve(raw_size);

    for (std::size_t ri = 0; ri < num_reads; ++ri) {
        const std::int32_t ref_id = static_cast<std::int32_t>(static_cast<std::int64_t>(prev_ref) + zigzag_dec(rr.varint()));
        prev_ref = ref_id;
        const std::int32_t pp = prev_pos_by_ref[ref_id];
        const std::int32_t pos = static_cast<std::int32_t>(static_cast<std::int64_t>(pp) + zigzag_dec(rp.varint()));
        prev_pos_by_ref[ref_id] = pos;

        const std::uint16_t flag = rd_u16le(flags.data() + ri * 2U);
        const std::uint8_t mapq = mapqs[ri];
        const std::uint16_t bres = rd_u16le(bin_res.data() + ri * 2U);
        const std::int32_t l_seq = static_cast<std::int32_t>(rl.varint(kMaxRawBytes));
        const std::int32_t next_ref = static_cast<std::int32_t>(static_cast<std::int64_t>(ref_id) + zigzag_dec(rnr.varint()));
        const std::int32_t next_pos = static_cast<std::int32_t>(static_cast<std::int64_t>(pos) + zigzag_dec(rnp.varint()));
        const std::int32_t tlen = static_cast<std::int32_t>(zigzag_dec(rt.varint()));

        const std::size_t lcp = qn_lcp[ri];
        need(lcp <= prev_qname.size(), "BAM QNAME lcp overflow");
        const std::size_t slen = static_cast<std::size_t>(rqs.varint(255U));
        const View suf = rqs.take(slen);
        std::string qname = prev_qname.substr(0U, lcp);
        qname.append(reinterpret_cast<const char*>(suf.data()), suf.size());
        need(qname.size() >= 1U && qname.size() <= 255U, "BAM QNAME length out of range");
        prev_qname = qname;

        const std::uint16_t n_cigar = static_cast<std::uint16_t>(rnc.varint(65535U));
        cigar_buf.resize(n_cigar);
        for (std::size_t c = 0; c < n_cigar; ++c) cigar_buf[c] = static_cast<std::uint32_t>(rco.varint(0xFFFFFFFFULL));

        const std::int32_t rlen = (n_cigar > 0U && !(flag & 4U)) ? cigar_ref_len(cigar_buf.data(), n_cigar) : 1;
        const std::uint16_t pred_bin = (ref_id >= 0 && pos >= 0) ? bam_reg2bin(pos, pos + std::max<std::int32_t>(1, rlen)) : 4680U;
        const std::uint16_t bin = static_cast<std::uint16_t>(pred_bin ^ bres);

        seq_nibbles.clear();
        seq_nibbles.reserve(static_cast<std::size_t>(l_seq));
        if (l_seq > 0) {
            if (ref_id >= 0 && pos >= 0 && !(flag & 4U) && n_cigar > 0U) {
                std::int32_t rpos = pos;
                std::size_t qpos = 0;
                for (const std::uint32_t cop : cigar_buf) {
                    const std::uint32_t op = cop & 0x0FU;
                    const std::uint32_t clen = cop >> 4U;
                    if (op == 0U || op == 7U || op == 8U) {
                        for (std::uint32_t k = 0; k < clen && qpos < static_cast<std::size_t>(l_seq); ++k) {
                            need(ai < seq_al.size(), "truncated BAM seq_aligned_res");
                            const std::uint8_t pred = pileup.predict(ref_id, rpos);
                            const std::uint8_t actual = static_cast<std::uint8_t>((seq_al[ai++] ^ pred) & 0x0FU);
                            pileup.update(ref_id, rpos, actual);
                            seq_nibbles.push_back(actual);
                            ++qpos;
                            ++rpos;
                        }
                    } else if (op == 1U || op == 4U) {
                        for (std::uint32_t k = 0; k < clen && qpos < static_cast<std::size_t>(l_seq); ++k) {
                            need(ui < seq_un.size(), "truncated BAM seq_unaligned");
                            seq_nibbles.push_back(seq_un[ui++] & 0x0FU);
                            ++qpos;
                        }
                    } else if (op == 2U || op == 3U) {
                        rpos += static_cast<std::int32_t>(clen);
                    }
                }
                while (qpos < static_cast<std::size_t>(l_seq)) {
                    need(ui < seq_un.size(), "truncated BAM seq_unaligned tail");
                    seq_nibbles.push_back(seq_un[ui++] & 0x0FU);
                    ++qpos;
                }
            } else {
                for (std::size_t qi = 0; qi < static_cast<std::size_t>(l_seq); ++qi) {
                    need(ui < seq_un.size(), "truncated BAM seq_unaligned unmapped");
                    seq_nibbles.push_back(seq_un[ui++] & 0x0FU);
                }
            }
        }

        const bool all_ff = qmb.next();
        const std::size_t seq_bytes = static_cast<std::size_t>((l_seq + 1) / 2);
        const auto& aux = aux_rows[ri];
        const std::uint32_t block_size = static_cast<std::uint32_t>(
            32U + qname.size() + static_cast<std::size_t>(n_cigar) * 4U + seq_bytes +
            static_cast<std::size_t>(l_seq) + aux.size());

        put_u32le(out, block_size);
        put_u32le(out, static_cast<std::uint32_t>(ref_id));
        put_u32le(out, static_cast<std::uint32_t>(pos));
        put_u8(out, static_cast<std::uint8_t>(qname.size()));
        put_u8(out, mapq);
        put_u16le(out, bin);
        put_u16le(out, n_cigar);
        put_u16le(out, flag);
        put_u32le(out, static_cast<std::uint32_t>(l_seq));
        put_u32le(out, static_cast<std::uint32_t>(next_ref));
        put_u32le(out, static_cast<std::uint32_t>(next_pos));
        put_u32le(out, static_cast<std::uint32_t>(tlen));
        out.insert(out.end(), qname.begin(), qname.end());
        for (const std::uint32_t cop : cigar_buf) put_u32le(out, cop);
        for (std::size_t bi = 0; bi + 1U < static_cast<std::size_t>(l_seq); bi += 2U) {
            out.push_back(static_cast<std::uint8_t>((seq_nibbles[bi] << 4U) | seq_nibbles[bi + 1U]));
        }
        if ((l_seq & 1) != 0) {
            need(pi < seq_pad.size(), "truncated BAM odd seq pad");
            out.push_back(static_cast<std::uint8_t>((seq_nibbles.back() << 4U) | (seq_pad[pi++] & 0x0FU)));
        }
        if (all_ff) {
            out.insert(out.end(), static_cast<std::size_t>(l_seq), 0xFFU);
        } else {
            need(qi_off + static_cast<std::size_t>(l_seq) <= qual_raw.size(), "truncated BAM qual");
            out.insert(out.end(), qual_raw.begin() + static_cast<std::ptrdiff_t>(qi_off),
                       qual_raw.begin() + static_cast<std::ptrdiff_t>(qi_off + static_cast<std::size_t>(l_seq)));
            qi_off += static_cast<std::size_t>(l_seq);
        }
        out.insert(out.end(), aux.begin(), aux.end());
    }

    need(out.size() == raw_size, "decoded BAM block size mismatch");
    return out;
}

// --- Mode 2: Self-Indexed Multi-Block Binary BAM (Header + 8 MiB Record Blocks) -

struct LocalBamRange {
    std::uint32_t ref_idx = 0;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct LocalBamMeta {
    std::uint64_t read_count = 0;
    std::vector<LocalBamRange> ranges;
};

Bytes encode_bam_indexed(View bam_raw, EncodeStats* stats) {
    need(bam_raw.size() <= kMaxStreamRawBytes, "BAM size out of bounds");
    const BamHeaderInfo hdr = parse_bam_header(bam_raw);
    const View header_slice = bam_raw.subspan(0U, hdr.header_end);
    const View recs_all = bam_raw.subspan(hdr.header_end);

    // Plan record-aligned 8 MiB sub-blocks & extract exact per-block (ref, [pos_min, pos_max])!
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::vector<LocalBamMeta> metas;
    {
        std::size_t p = 0;
        std::size_t bstart = 0;
        LocalBamMeta cur{};
        std::unordered_map<std::uint32_t, std::size_t> local_idx;
        const std::size_t min_tail = kIndexedBlockTargetBytes / 4U;

        while (p < recs_all.size()) {
            need(recs_all.size() - p >= 36U, "truncated BAM record during planning");
            const std::uint32_t bsz = rd_u32le(recs_all.data() + p);
            need(bsz >= 32U && static_cast<std::uint64_t>(bsz) + 4U <= recs_all.size() - p, "invalid BAM block_size");
            const std::int32_t ref_id = rd_i32le(recs_all.data() + p + 4U);
            const std::int32_t pos = rd_i32le(recs_all.data() + p + 8U);
            const std::uint16_t n_cigar = rd_u16le(recs_all.data() + p + 16U);
            const std::uint16_t flag = rd_u16le(recs_all.data() + p + 18U);
            const std::uint8_t l_rn = recs_all[p + 12U];

            if (ref_id >= 0 && static_cast<std::size_t>(ref_id) < hdr.ref_names.size() && pos >= 0) {
                const std::uint64_t p1 = static_cast<std::uint64_t>(pos) + 1ULL;
                std::uint64_t pe = p1;
                if (n_cigar > 0U && !(flag & 4U) &&
                    static_cast<std::size_t>(36U + l_rn) + static_cast<std::size_t>(n_cigar) * 4U <= bsz + 4U) {
                    std::int64_t rl = 0;
                    const std::uint8_t* cp = recs_all.data() + p + 36U + l_rn;
                    for (std::size_t ci = 0; ci < n_cigar; ++ci) {
                        const std::uint32_t cop = rd_u32le(cp + ci * 4U);
                        const std::uint32_t op = cop & 0x0FU;
                        if (op == 0U || op == 2U || op == 3U || op == 7U || op == 8U) rl += (cop >> 4U);
                    }
                    if (rl > 1) pe = p1 + static_cast<std::uint64_t>(rl - 1);
                }
                const std::uint32_t ridx = static_cast<std::uint32_t>(ref_id);
                const auto lit = local_idx.find(ridx);
                if (lit == local_idx.end()) {
                    local_idx.emplace(ridx, cur.ranges.size());
                    cur.ranges.push_back({ridx, p1, pe});
                } else {
                    auto& rg = cur.ranges[lit->second];
                    if (p1 < rg.pos_min) rg.pos_min = p1;
                    if (pe > rg.pos_max) rg.pos_max = pe;
                }
            }
            ++cur.read_count;
            p += 4U + bsz;

            const std::size_t clen = p - bstart;
            const std::size_t rem = recs_all.size() - p;
            if ((clen >= kIndexedBlockTargetBytes && rem >= min_tail) || clen >= kMaxRawBytes / 2U) {
                spans.push_back({bstart, clen});
                metas.push_back(std::move(cur));
                cur = {};
                local_idx.clear();
                bstart = p;
            }
        }
        if (bstart < recs_all.size() || spans.empty()) {
            spans.push_back({bstart, recs_all.size() - bstart});
            metas.push_back(std::move(cur));
        }
    }
    need(spans.size() <= kMaxMultiBlocks, "too many BAM sub-blocks");

    const std::size_t nb = spans.size();
    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            encoded[i] = encode_bam_records_block(recs_all.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        encoded[i] = encode_bam_records_block(recs_all.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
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
    out.insert(out.end(), {'H', 'B', 'M', '1'});
    put_u8(out, kModeBamIndexed);
    put_varint(out, bam_raw.size());
    put_varint(out, nb);
    write_blob(out, header_slice, /*try_lzma=*/false);
    put_varint(out, hdr.ref_names.size());
    for (const auto& rn : hdr.ref_names) {
        put_varint(out, rn.size());
        out.insert(out.end(), rn.begin(), rn.end());
    }
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        put_varint(out, metas[i].read_count);
        put_varint(out, metas[i].ranges.size());
        for (const auto& rg : metas[i].ranges) {
            put_varint(out, rg.ref_idx);
            put_varint(out, rg.pos_min);
            put_varint(out, rg.pos_max - rg.pos_min);
        }
    }
    for (std::size_t i = 0; i < nb; ++i) {
        out.insert(out.end(), encoded[i].begin(), encoded[i].end());
    }

    if (stats) {
        *stats = {};
        stats->mode = kModeBamIndexed;
        stats->raw_bytes = bam_raw.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_reads += bs.num_reads;
            stats->seq_bytes += bs.seq_bytes;
            stats->qual_bytes += bs.qual_bytes;
            stats->aux_bytes += bs.aux_bytes;
            stats->qname_bytes += bs.qname_bytes;
        }
    }
    return out;
}

struct BamIndexedDir {
    BamIndexSummary summary;
    Bytes bam_header_raw;
};

BamIndexedDir parse_bam_indexed_dir(Reader& r, std::size_t base_offset, bool is_gzip_wrapped, std::uint64_t comp_bytes) {
    BamIndexedDir res{};
    auto& s = res.summary;
    s.indexed = true;
    s.is_bam = true;
    s.is_gzip_wrapped = is_gzip_wrapped;
    s.compressed_bytes = comp_bytes;
    s.raw_bytes = r.varint(kMaxStreamRawBytes);
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(nb >= 1U && s.raw_bytes >= 12U, "invalid indexed BAM header");
    s.num_blocks = nb;

    res.bam_header_raw = read_blob(r, 128ULL * 1024ULL * 1024ULL);
    const std::size_t nrefs = static_cast<std::size_t>(r.varint(kMaxRefs));
    s.references.reserve(nrefs);
    for (std::size_t i = 0; i < nrefs; ++i) {
        const std::size_t rl = static_cast<std::size_t>(r.varint(4096U));
        const View rv = r.take(rl);
        s.references.emplace_back(reinterpret_cast<const char*>(rv.data()), rv.size());
    }

    s.blocks.resize(nb);
    std::unordered_map<std::string, std::size_t> merged;
    std::uint64_t raw_acc = res.bam_header_raw.size();
    std::uint64_t pl_sum = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        auto& bm = s.blocks[i];
        bm.raw_offset = raw_acc;
        bm.raw_size = r.varint(kMaxRawBytes);
        bm.payload_size = r.varint(kMaxRawBytes);
        bm.read_count = r.varint(kMaxReads);
        need(bm.raw_size <= s.raw_bytes - raw_acc, "indexed BAM raw overflow");
        need(bm.payload_size >= 5U && bm.payload_size <= r.data.size() - pl_sum, "indexed BAM payload overflow");
        const std::size_t nr = static_cast<std::size_t>(r.varint(kMaxRefs));
        bm.ranges.reserve(nr);
        for (std::size_t k = 0; k < nr; ++k) {
            const std::size_t rid = static_cast<std::size_t>(r.varint(nrefs));
            need(rid < nrefs, "indexed BAM ref id out of range");
            const std::uint64_t pmin = r.varint();
            const std::uint64_t span = r.varint();
            need(span <= std::numeric_limits<std::uint64_t>::max() - pmin, "indexed BAM pos overflow");
            const std::uint64_t pmax = pmin + span;
            bm.ranges.push_back({s.references[rid], pmin, pmax});
            const auto mit = merged.find(s.references[rid]);
            if (mit == merged.end()) {
                merged.emplace(s.references[rid], s.chrom_ranges.size());
                s.chrom_ranges.push_back({s.references[rid], pmin, pmax});
            } else {
                auto& mr = s.chrom_ranges[mit->second];
                if (pmin < mr.pos_min) mr.pos_min = pmin;
                if (pmax > mr.pos_max) mr.pos_max = pmax;
            }
        }
        raw_acc += bm.raw_size;
        pl_sum += bm.payload_size;
        s.total_reads += bm.read_count;
    }
    need(raw_acc == s.raw_bytes, "indexed BAM raw sum mismatch");
    need(r.pos <= r.data.size() && pl_sum == r.data.size() - r.pos, "indexed BAM payload table mismatch");

    std::uint64_t cur_poff = static_cast<std::uint64_t>(base_offset + r.pos);
    for (std::size_t i = 0; i < nb; ++i) {
        s.blocks[i].payload_offset = cur_poff;
        cur_poff += s.blocks[i].payload_size;
    }
    return res;
}

Bytes decode_bam_indexed_body(Reader& r) {
    const BamIndexedDir dir = parse_bam_indexed_dir(r, 0U, false, r.data.size());
    const std::size_t nb = dir.summary.blocks.size();
    std::vector<View> payloads(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        const View pl = r.take(static_cast<std::size_t>(dir.summary.blocks[i].payload_size));
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HBM1", 4U) == 0 && pl[4] == kModeBamBlock,
             "invalid indexed BAM leaf block");
        payloads[i] = pl;
    }

    Bytes out(static_cast<std::size_t>(dir.summary.raw_bytes));
    std::memcpy(out.data(), dir.bam_header_raw.data(), dir.bam_header_raw.size());

    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(payloads[i]);
            need(dec.size() == dir.summary.blocks[i].raw_size, "indexed BAM sub-block size mismatch");
            if (!dec.empty()) std::memcpy(out.data() + dir.summary.blocks[i].raw_offset, dec.data(), dec.size());
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        const Bytes dec = decode_payload(payloads[i]);
                        need(dec.size() == dir.summary.blocks[i].raw_size, "indexed BAM sub-block size mismatch");
                        if (!dec.empty()) std::memcpy(out.data() + dir.summary.blocks[i].raw_offset, dec.data(), dec.size());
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

// --- Mode 3 & 4: Plain-Text SAM Columnar + Sliding-Pileup Codec -------------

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
        const std::size_t l = static_cast<std::size_t>(r.varint(64U * 1024U * 1024U));
        const View v = r.take(l);
        items.emplace_back(reinterpret_cast<const char*>(v.data()), v.size());
    }
    r.finish();
    return items;
}

Bytes encode_sam_block(View raw, EncodeStats* stats) {
    need(!raw.empty() && raw.size() <= kMaxRawBytes, "SAM block size out of bounds");
    PileupConsensus pileup;

    Bytes line_kind;
    Bytes verbatim;
    StringDict rname_dict;
    StringDict rnext_dict;
    Bytes qname_lcp;
    Bytes qname_suf;
    Bytes flag_stream;
    Bytes rname_ids;
    Bytes pos_deltas;
    Bytes mapq_stream;
    Bytes ncigar_stream;
    Bytes cigar_ops_stream;
    Bytes rnext_ids;
    Bytes pnext_deltas;
    Bytes tlen_stream;
    Bytes seq_len_stream;
    Bytes seq_aligned_res;
    Bytes seq_unaligned;
    Bytes qual_stream;
    std::vector<std::uint32_t> qual_lens;
    bool sam_has_star_seq_with_qual = false;
    BitPacker qual_star_bits;
    Bytes eol_stream;
    TagColumnEncoder tag_enc;

    std::string prev_qname;
    std::unordered_map<std::uint32_t, std::uint64_t> prev_pos_by_ref;
    std::uint32_t last_rid = 0;
    bool has_last_rid = false;
    std::vector<std::uint32_t> cigar_buf;

    std::size_t num_lines = 0;
    std::size_t num_reads = 0;
    std::size_t pos = 0;

    while (pos < raw.size()) {
        LineSpan ls{};
        if (!next_line(raw, pos, ls)) break;
        ++num_lines;
        const std::string_view sv(reinterpret_cast<const char*>(raw.data() + ls.off), ls.len);

        bool structured = false;
        if (!sv.empty() && sv[0] != '@') {
            const auto cols = split_tabs(sv);
            std::uint64_t flag = 0, gpos = 0, mapq = 0, pnext = 0;
            std::int64_t tlen = 0;
            if (cols.size() >= 11U &&
                parse_u64_strict(cols[1], flag) && flag <= 65535U &&
                parse_u64_strict(cols[3], gpos) &&
                parse_u64_strict(cols[4], mapq) && mapq <= 255U &&
                parse_u64_strict(cols[7], pnext) &&
                parse_i64_strict(cols[8], tlen) &&
                parse_sam_cigar(cols[5], cigar_buf)) {
                // Verify SEQ is uppercase canonical BAM alphabet (or '*') so 4-bit roundtrip is 100% bit-exact!
                bool seq_exact = (cols[9] == "*");
                if (!seq_exact) {
                    seq_exact = true;
                    for (const char ch : cols[9]) {
                        if (kBamBaseLut[ascii_to_bam4(ch)] != ch) { seq_exact = false; break; }
                    }
                }
                if (seq_exact && (cols[10] == "*" || cols[9] == "*" || cols[9].size() == cols[10].size())) {
                    structured = true;
                    const std::string_view qn = cols[0];
                    std::size_t lcp = 0;
                    const std::size_t lmax = std::min<std::size_t>({prev_qname.size(), qn.size(), 255U});
                    while (lcp < lmax && prev_qname[lcp] == qn[lcp]) ++lcp;
                    put_u8(qname_lcp, static_cast<std::uint8_t>(lcp));
                    put_varint(qname_suf, qn.size() - lcp);
                    qname_suf.insert(qname_suf.end(), qn.begin() + static_cast<std::ptrdiff_t>(lcp), qn.end());
                    prev_qname.assign(qn);

                    put_u16le(flag_stream, static_cast<std::uint16_t>(flag));
                    const std::uint32_t rid = rname_dict.intern(cols[2]);
                    const std::int64_t rdelta = has_last_rid
                        ? (static_cast<std::int64_t>(rid) - static_cast<std::int64_t>(last_rid))
                        : static_cast<std::int64_t>(rid);
                    last_rid = rid;
                    has_last_rid = true;
                    put_varint(rname_ids, zigzag_enc(rdelta));

                    const std::uint64_t pp = prev_pos_by_ref[rid];
                    put_varint(pos_deltas, zigzag_enc(static_cast<std::int64_t>(gpos) - static_cast<std::int64_t>(pp)));
                    prev_pos_by_ref[rid] = gpos;

                    put_u8(mapq_stream, static_cast<std::uint8_t>(mapq));
                    put_varint(ncigar_stream, cigar_buf.size());
                    for (const std::uint32_t cop : cigar_buf) put_varint(cigar_ops_stream, cop);

                    put_varint(rnext_ids, rnext_dict.intern(cols[6]));
                    put_varint(pnext_deltas, zigzag_enc(static_cast<std::int64_t>(pnext) - static_cast<std::int64_t>(gpos)));
                    put_varint(tlen_stream, zigzag_enc(tlen));

                    const bool star_seq = (cols[9] == "*");
                    put_varint(seq_len_stream, star_seq ? 0ULL : cols[9].size());
                    if (!star_seq) {
                        const std::size_t lseq = cols[9].size();
                        if (cols[2] != "*" && gpos > 0U && !(flag & 4U) && !cigar_buf.empty()) {
                            std::int32_t rpos = static_cast<std::int32_t>(gpos - 1U);
                            const std::int32_t ref_i = static_cast<std::int32_t>(rid);
                            std::size_t qpos = 0;
                            for (const std::uint32_t cop : cigar_buf) {
                                const std::uint32_t op = cop & 0x0FU;
                                const std::uint32_t clen = cop >> 4U;
                                if (op == 0U || op == 7U || op == 8U) {
                                    for (std::uint32_t k = 0; k < clen && qpos < lseq; ++k) {
                                        const std::uint8_t actual = ascii_to_bam4(cols[9][qpos++]);
                                        const std::uint8_t pred = pileup.predict(ref_i, rpos);
                                        seq_aligned_res.push_back(static_cast<std::uint8_t>(actual ^ pred));
                                        pileup.update(ref_i, rpos, actual);
                                        ++rpos;
                                    }
                                } else if (op == 1U || op == 4U) {
                                    for (std::uint32_t k = 0; k < clen && qpos < lseq; ++k) {
                                        seq_unaligned.push_back(ascii_to_bam4(cols[9][qpos++]));
                                    }
                                } else if (op == 2U || op == 3U) {
                                    rpos += static_cast<std::int32_t>(clen);
                                }
                            }
                            while (qpos < lseq) seq_unaligned.push_back(ascii_to_bam4(cols[9][qpos++]));
                        } else {
                            for (const char ch : cols[9]) seq_unaligned.push_back(ascii_to_bam4(ch));
                        }
                    }

                    const bool star_qual = (cols[10] == "*");
                    qual_star_bits.push(star_qual);
                    if (!star_qual) {
                        if (star_seq) {
                            sam_has_star_seq_with_qual = true;
                            put_varint(qual_stream, cols[10].size());
                        } else {
                            qual_lens.push_back(static_cast<std::uint32_t>(cols[10].size()));
                        }
                        qual_stream.insert(qual_stream.end(), cols[10].begin(), cols[10].end());
                    }

                    const std::size_t tag_start = static_cast<std::size_t>(cols[10].data() - sv.data()) + cols[10].size();
                    const std::string_view tag_rest = (tag_start < sv.size()) ? sv.substr(tag_start) : std::string_view{};
                    tag_enc.add_sam_tags(tag_rest);
                    put_u8(eol_stream, ls.eol);
                }
            }
        }

        if (structured) {
            put_u8(line_kind, 0U);
            ++num_reads;
        } else {
            put_u8(line_kind, 1U);
            put_varint(verbatim, sv.size());
            verbatim.insert(verbatim.end(), sv.begin(), sv.end());
            put_u8(verbatim, ls.eol);
        }
    }

    qual_star_bits.flush();

    Bytes out;
    out.insert(out.end(), {'H', 'B', 'M', '1'});
    put_u8(out, kModeSamBlock);
    put_varint(out, raw.size());
    put_varint(out, num_lines);
    put_varint(out, num_reads);

    write_blob(out, line_kind, false);
    write_blob(out, verbatim, true);
    write_blob(out, rname_dict.serialize(), false);
    write_blob(out, rnext_dict.serialize(), false);

    const std::size_t qn_s = out.size();
    write_blob(out, qname_lcp, false);
    write_blob(out, qname_suf, true);
    const std::size_t qn_bytes = out.size() - qn_s;

    write_blob(out, flag_stream, false);
    write_blob(out, rname_ids, false);
    write_blob(out, pos_deltas, false);
    write_blob(out, mapq_stream, false);
    write_blob(out, ncigar_stream, false);
    write_blob(out, cigar_ops_stream, false);
    write_blob(out, rnext_ids, false);
    write_blob(out, pnext_deltas, false);
    write_blob(out, tlen_stream, false);
    write_blob(out, seq_len_stream, false);

    const std::size_t sq_s = out.size();
    write_blob(out, seq_aligned_res, true);
    write_blob(out, seq_unaligned, false);
    const std::size_t sq_bytes = out.size() - sq_s;

    const std::size_t ql_s = out.size();
    write_blob(out, qual_star_bits.bytes, false);
    if (sam_has_star_seq_with_qual) {
        put_u8(out, 0U);
        write_blob(out, qual_stream, false);
    } else {
        write_qual_smart(out, qual_stream, qual_lens, /*bam_raw_phred=*/false);
    }
    const std::size_t ql_bytes = out.size() - ql_s;

    write_blob(out, eol_stream, false);
    const std::size_t ax_s = out.size();
    const Bytes tblob = tag_enc.finish();
    put_varint(out, tblob.size());
    out.insert(out.end(), tblob.begin(), tblob.end());
    const std::size_t ax_bytes = out.size() - ax_s;

    if (stats) {
        stats->mode = kModeSamBlock;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->num_reads = num_reads;
        stats->qname_bytes = qn_bytes;
        stats->seq_bytes = sq_bytes;
        stats->qual_bytes = ql_bytes;
        stats->aux_bytes = ax_bytes;
    }
    return out;
}

Bytes decode_sam_block_body(Reader& r) {
    const std::size_t raw_size = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    const std::size_t num_lines = static_cast<std::size_t>(r.varint(kMaxReads));
    const std::size_t num_reads = static_cast<std::size_t>(r.varint(num_lines));

    const Bytes line_kind = read_blob(r, num_lines + 16U);
    need(line_kind.size() == num_lines, "SAM line_kind mismatch");
    const Bytes verbatim = read_blob(r, raw_size + num_lines * 8U + 64U);
    const auto rnames = deserialize_dict(read_blob(r, raw_size + 65536U), kMaxRefs);
    const auto rnexts = deserialize_dict(read_blob(r, raw_size + 65536U), kMaxRefs);
    const Bytes qn_lcp = read_blob(r, num_reads + 64U);
    const Bytes qn_suf = read_blob(r, raw_size + num_reads * 5U + 64U);
    const Bytes flags = read_blob(r, num_reads * 2U + 64U);
    const Bytes rname_ids = read_blob(r, num_reads * 10U + 64U);
    const Bytes pos_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes mapqs = read_blob(r, num_reads + 64U);
    const Bytes ncig = read_blob(r, num_reads * 5U + 64U);
    const Bytes cig_ops = read_blob(r, raw_size + 64U);
    const Bytes rnext_ids = read_blob(r, num_reads * 5U + 64U);
    const Bytes pnext_d = read_blob(r, num_reads * 10U + 64U);
    const Bytes tlens = read_blob(r, num_reads * 10U + 64U);
    const Bytes seq_lens = read_blob(r, num_reads * 10U + 64U);
    const Bytes seq_al = read_blob(r, raw_size + 64U);
    const Bytes seq_un = read_blob(r, raw_size + 64U);
    const Bytes qual_sb = read_blob(r, num_reads / 8U + 64U);
    std::vector<std::uint32_t> qual_lens;
    {
        Reader rsl_pre{seq_lens, 0U};
        BitUnpacker qsb_pre{qual_sb, 0U, 0U};
        qual_lens.reserve(num_reads);
        for (std::size_t ri = 0; ri < num_reads; ++ri) {
            const std::uint32_t ls = static_cast<std::uint32_t>(rsl_pre.varint(kMaxRawBytes));
            const bool star_q = qsb_pre.next();
            if (!star_q && ls > 0U) qual_lens.push_back(ls);
        }
    }
    const Bytes qual_raw = read_qual_smart(r, raw_size + 64U, qual_lens, /*bam_raw_phred=*/false);
    const Bytes eols = read_blob(r, num_reads + 64U);
    const std::size_t tlen_b = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    const View tblob = r.take(tlen_b);
    const auto tag_rows = decode_tag_column(tblob, num_reads, /*is_sam_text=*/true);

    need(qn_lcp.size() == num_reads && flags.size() == num_reads * 2U &&
         mapqs.size() == num_reads && eols.size() == num_reads, "SAM stream size mismatch");

    Reader vr{verbatim, 0U}, rqs{qn_suf, 0U}, rrid{rname_ids, 0U}, rpd{pos_d, 0U};
    Reader rnc{ncig, 0U}, rco{cig_ops, 0U}, rrn{rnext_ids, 0U}, rpn{pnext_d, 0U}, rtl{tlens, 0U}, rsl{seq_lens, 0U};
    Reader rqr{qual_raw, 0U};
    BitUnpacker qsb{qual_sb, 0U, 0U};

    PileupConsensus pileup;
    std::string prev_qname;
    std::vector<std::uint64_t> prev_pos(rnames.size(), 0U);
    std::int64_t cur_rid = 0;
    bool has_rid = false;
    std::size_t ai = 0, ui = 0, ri = 0;
    std::vector<std::uint32_t> cigar_buf;

    Bytes out;
    out.reserve(raw_size);

    for (std::size_t li = 0; li < num_lines; ++li) {
        if (line_kind[li] == 1U) {
            const std::size_t len = static_cast<std::size_t>(vr.varint(raw_size));
            const View lv = vr.take(len);
            const std::uint8_t eol = vr.u8();
            out.insert(out.end(), lv.begin(), lv.end());
            append_eol(out, eol);
            continue;
        }
        need(line_kind[li] == 0U && ri < num_reads, "invalid SAM line_kind");
        const std::size_t lcp = qn_lcp[ri];
        need(lcp <= prev_qname.size(), "SAM QNAME lcp overflow");
        const std::size_t slen = static_cast<std::size_t>(rqs.varint(4096U));
        const View suf = rqs.take(slen);
        std::string qname = prev_qname.substr(0U, lcp);
        qname.append(reinterpret_cast<const char*>(suf.data()), suf.size());
        prev_qname = qname;

        const std::uint16_t flag = rd_u16le(flags.data() + ri * 2U);
        const std::int64_t rdelta = zigzag_dec(rrid.varint());
        cur_rid = has_rid ? (cur_rid + rdelta) : rdelta;
        has_rid = true;
        need(cur_rid >= 0 && static_cast<std::size_t>(cur_rid) < rnames.size(), "SAM rname id out of range");
        const std::size_t rid = static_cast<std::size_t>(cur_rid);

        const std::int64_t gp_i = static_cast<std::int64_t>(prev_pos[rid]) + zigzag_dec(rpd.varint());
        need(gp_i >= 0, "SAM negative pos");
        const std::uint64_t gpos = static_cast<std::uint64_t>(gp_i);
        prev_pos[rid] = gpos;

        const std::uint8_t mapq = mapqs[ri];
        const std::size_t n_cigar = static_cast<std::size_t>(rnc.varint(65535U));
        cigar_buf.resize(n_cigar);
        for (std::size_t c = 0; c < n_cigar; ++c) cigar_buf[c] = static_cast<std::uint32_t>(rco.varint(0xFFFFFFFFULL));

        const std::size_t rnid = static_cast<std::size_t>(rrn.varint(rnexts.size()));
        need(rnid < rnexts.size(), "SAM rnext id out of range");
        const std::int64_t pn_i = static_cast<std::int64_t>(gpos) + zigzag_dec(rpn.varint());
        need(pn_i >= 0, "SAM negative pnext");
        const std::int64_t tlen = zigzag_dec(rtl.varint());
        const std::size_t lseq = static_cast<std::size_t>(rsl.varint(kMaxRawBytes));

        out.insert(out.end(), qname.begin(), qname.end());
        out.push_back('\t');
        append_u64_ascii(out, flag);
        out.push_back('\t');
        out.insert(out.end(), rnames[rid].begin(), rnames[rid].end());
        out.push_back('\t');
        append_u64_ascii(out, gpos);
        out.push_back('\t');
        append_u64_ascii(out, mapq);
        out.push_back('\t');
        if (cigar_buf.empty()) {
            out.push_back('*');
        } else {
            for (const std::uint32_t cop : cigar_buf) {
                append_u64_ascii(out, cop >> 4U);
                out.push_back(static_cast<std::uint8_t>(kCigarOpLut[cop & 0x0FU]));
            }
        }
        out.push_back('\t');
        out.insert(out.end(), rnexts[rnid].begin(), rnexts[rnid].end());
        out.push_back('\t');
        append_u64_ascii(out, static_cast<std::uint64_t>(pn_i));
        out.push_back('\t');
        append_i64_ascii(out, tlen);
        out.push_back('\t');

        if (lseq == 0U) {
            out.push_back('*');
        } else if (rnames[rid] != "*" && gpos > 0U && !(flag & 4U) && !cigar_buf.empty()) {
            std::int32_t rpos = static_cast<std::int32_t>(gpos - 1U);
            const std::int32_t ref_i = static_cast<std::int32_t>(rid);
            std::size_t qpos = 0;
            for (const std::uint32_t cop : cigar_buf) {
                const std::uint32_t op = cop & 0x0FU;
                const std::uint32_t clen = cop >> 4U;
                if (op == 0U || op == 7U || op == 8U) {
                    for (std::uint32_t k = 0; k < clen && qpos < lseq; ++k) {
                        need(ai < seq_al.size(), "truncated SAM seq_aligned_res");
                        const std::uint8_t pred = pileup.predict(ref_i, rpos);
                        const std::uint8_t actual = static_cast<std::uint8_t>((seq_al[ai++] ^ pred) & 0x0FU);
                        pileup.update(ref_i, rpos, actual);
                        out.push_back(static_cast<std::uint8_t>(kBamBaseLut[actual]));
                        ++qpos;
                        ++rpos;
                    }
                } else if (op == 1U || op == 4U) {
                    for (std::uint32_t k = 0; k < clen && qpos < lseq; ++k) {
                        need(ui < seq_un.size(), "truncated SAM seq_unaligned");
                        out.push_back(static_cast<std::uint8_t>(kBamBaseLut[seq_un[ui++] & 0x0FU]));
                        ++qpos;
                    }
                } else if (op == 2U || op == 3U) {
                    rpos += static_cast<std::int32_t>(clen);
                }
            }
            while (qpos < lseq) {
                need(ui < seq_un.size(), "truncated SAM seq_unaligned tail");
                out.push_back(static_cast<std::uint8_t>(kBamBaseLut[seq_un[ui++] & 0x0FU]));
                ++qpos;
            }
        } else {
            for (std::size_t qi = 0; qi < lseq; ++qi) {
                need(ui < seq_un.size(), "truncated SAM seq_unaligned unmapped");
                out.push_back(static_cast<std::uint8_t>(kBamBaseLut[seq_un[ui++] & 0x0FU]));
            }
        }
        out.push_back('\t');

        if (qsb.next()) {
            out.push_back('*');
        } else {
            const std::size_t ql = (lseq == 0U) ? static_cast<std::size_t>(rqr.varint(kMaxRawBytes)) : lseq;
            const View qv = rqr.take(ql);
            out.insert(out.end(), qv.begin(), qv.end());
        }
        out.insert(out.end(), tag_rows[ri].begin(), tag_rows[ri].end());
        append_eol(out, eols[ri]);
        ++ri;
    }

    need(ri == num_reads && out.size() == raw_size, "decoded SAM block size mismatch");
    return out;
}

std::vector<std::pair<std::size_t, std::size_t>> plan_plain_sam_spans(View data, std::size_t target_chunk_bytes) {
    if (data.empty()) return {};
    if (target_chunk_bytes < 1024U) target_chunk_bytes = 1024U;
    if (target_chunk_bytes > kMaxRawBytes) target_chunk_bytes = kMaxRawBytes;
    if (data.size() <= target_chunk_bytes) return {{0U, data.size()}};

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    const std::size_t min_tail = target_chunk_bytes / 4U;
    std::size_t pos = 0;
    std::size_t chunk_start = 0;
    bool in_header = true;
    while (pos < data.size()) {
        const std::size_t line_start = pos;
        LineSpan ls{};
        if (!next_line(data, pos, ls)) break;
        if (in_header && ls.len > 0U && data[ls.off] == '@') continue;
        in_header = false;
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

LocalBamMeta scan_sam_block_meta(
    View slice,
    std::unordered_map<std::string, std::uint32_t>& ref_map,
    std::vector<std::string>& refs
) {
    LocalBamMeta meta{};
    std::unordered_map<std::uint32_t, std::size_t> local_idx;
    std::vector<std::uint32_t> cbuf;
    std::size_t pos = 0;
    while (pos < slice.size()) {
        LineSpan ls{};
        if (!next_line(slice, pos, ls)) break;
        const std::string_view sv(reinterpret_cast<const char*>(slice.data() + ls.off), ls.len);
        if (sv.empty() || sv[0] == '@') continue;
        const auto cols = split_tabs(sv);
        if (cols.size() < 11U) continue;
        ++meta.read_count;
        if (cols[2] == "*") continue;
        std::uint64_t gpos = 0, flag = 0;
        if (!parse_u64_strict(cols[3], gpos) || gpos == 0U || !parse_u64_strict(cols[1], flag)) continue;
        std::uint64_t pend = gpos;
        if (!(flag & 4U) && parse_sam_cigar(cols[5], cbuf) && !cbuf.empty()) {
            const std::int32_t rl = cigar_ref_len(cbuf.data(), cbuf.size());
            if (rl > 1) pend = gpos + static_cast<std::uint64_t>(rl - 1);
        }
        std::uint32_t rid = 0;
        const std::string rkey(cols[2]);
        const auto it = ref_map.find(rkey);
        if (it == ref_map.end()) {
            need(refs.size() < kMaxRefs, "too many SAM references");
            rid = static_cast<std::uint32_t>(refs.size());
            ref_map.emplace(rkey, rid);
            refs.push_back(rkey);
        } else {
            rid = it->second;
        }
        const auto lit = local_idx.find(rid);
        if (lit == local_idx.end()) {
            local_idx.emplace(rid, meta.ranges.size());
            meta.ranges.push_back({rid, gpos, pend});
        } else {
            auto& rg = meta.ranges[lit->second];
            if (gpos < rg.pos_min) rg.pos_min = gpos;
            if (pend > rg.pos_max) rg.pos_max = pend;
        }
    }
    return meta;
}

Bytes encode_sam_indexed(View data, std::size_t target_chunk_bytes, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "SAM indexed size out of bounds");
    const auto spans = plan_plain_sam_spans(data, target_chunk_bytes);
    need(!spans.empty() && spans.size() <= kMaxMultiBlocks, "cannot plan SAM blocks");

    const std::size_t nb = spans.size();
    std::unordered_map<std::string, std::uint32_t> ref_map;
    std::vector<std::string> refs;
    std::vector<LocalBamMeta> metas(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        metas[i] = scan_sam_block_meta(data.subspan(spans[i].first, spans[i].second), ref_map, refs);
    }

    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            encoded[i] = encode_sam_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        encoded[i] = encode_sam_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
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
    out.insert(out.end(), {'H', 'B', 'M', '1'});
    put_u8(out, kModeSamIndexed);
    put_varint(out, data.size());
    put_varint(out, nb);
    put_varint(out, refs.size());
    for (const auto& rn : refs) {
        put_varint(out, rn.size());
        out.insert(out.end(), rn.begin(), rn.end());
    }
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        put_varint(out, metas[i].read_count);
        put_varint(out, metas[i].ranges.size());
        for (const auto& rg : metas[i].ranges) {
            put_varint(out, rg.ref_idx);
            put_varint(out, rg.pos_min);
            put_varint(out, rg.pos_max - rg.pos_min);
        }
    }
    for (std::size_t i = 0; i < nb; ++i) {
        out.insert(out.end(), encoded[i].begin(), encoded[i].end());
    }

    if (stats) {
        *stats = {};
        stats->mode = kModeSamIndexed;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_reads += bs.num_reads;
            stats->seq_bytes += bs.seq_bytes;
            stats->qual_bytes += bs.qual_bytes;
            stats->aux_bytes += bs.aux_bytes;
            stats->qname_bytes += bs.qname_bytes;
        }
    }
    return out;
}

BamIndexSummary parse_sam_indexed_dir(Reader& r, std::size_t base_offset, bool is_gzip_wrapped, std::uint64_t comp_bytes) {
    BamIndexSummary s{};
    s.indexed = true;
    s.is_bam = false;
    s.is_gzip_wrapped = is_gzip_wrapped;
    s.compressed_bytes = comp_bytes;
    s.raw_bytes = r.varint(kMaxStreamRawBytes);
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(nb >= 1U && s.raw_bytes >= 1U, "invalid indexed SAM header");
    s.num_blocks = nb;

    const std::size_t nrefs = static_cast<std::size_t>(r.varint(kMaxRefs));
    s.references.reserve(nrefs);
    for (std::size_t i = 0; i < nrefs; ++i) {
        const std::size_t rl = static_cast<std::size_t>(r.varint(4096U));
        const View rv = r.take(rl);
        s.references.emplace_back(reinterpret_cast<const char*>(rv.data()), rv.size());
    }

    s.blocks.resize(nb);
    std::unordered_map<std::string, std::size_t> merged;
    std::uint64_t raw_acc = 0;
    std::uint64_t pl_sum = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        auto& bm = s.blocks[i];
        bm.raw_offset = raw_acc;
        bm.raw_size = r.varint(kMaxRawBytes);
        bm.payload_size = r.varint(kMaxRawBytes);
        bm.read_count = r.varint(kMaxReads);
        need(bm.raw_size >= 1U && bm.raw_size <= s.raw_bytes - raw_acc, "indexed SAM raw overflow");
        need(bm.payload_size >= 5U && bm.payload_size <= r.data.size() - pl_sum, "indexed SAM payload overflow");
        const std::size_t nr = static_cast<std::size_t>(r.varint(kMaxRefs));
        bm.ranges.reserve(nr);
        for (std::size_t k = 0; k < nr; ++k) {
            const std::size_t rid = static_cast<std::size_t>(r.varint(nrefs));
            need(rid < nrefs, "indexed SAM ref id out of range");
            const std::uint64_t pmin = r.varint();
            const std::uint64_t span = r.varint();
            need(span <= std::numeric_limits<std::uint64_t>::max() - pmin, "indexed SAM pos overflow");
            const std::uint64_t pmax = pmin + span;
            bm.ranges.push_back({s.references[rid], pmin, pmax});
            const auto mit = merged.find(s.references[rid]);
            if (mit == merged.end()) {
                merged.emplace(s.references[rid], s.chrom_ranges.size());
                s.chrom_ranges.push_back({s.references[rid], pmin, pmax});
            } else {
                auto& mr = s.chrom_ranges[mit->second];
                if (pmin < mr.pos_min) mr.pos_min = pmin;
                if (pmax > mr.pos_max) mr.pos_max = pmax;
            }
        }
        raw_acc += bm.raw_size;
        pl_sum += bm.payload_size;
        s.total_reads += bm.read_count;
    }
    need(raw_acc == s.raw_bytes, "indexed SAM raw sum mismatch");
    need(r.pos <= r.data.size() && pl_sum == r.data.size() - r.pos, "indexed SAM payload table mismatch");

    std::uint64_t cur_poff = static_cast<std::uint64_t>(base_offset + r.pos);
    for (std::size_t i = 0; i < nb; ++i) {
        s.blocks[i].payload_offset = cur_poff;
        cur_poff += s.blocks[i].payload_size;
    }
    return s;
}

Bytes decode_sam_indexed_body(Reader& r) {
    const BamIndexSummary dir = parse_sam_indexed_dir(r, 0U, false, r.data.size());
    const std::size_t nb = dir.blocks.size();
    std::vector<View> payloads(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        const View pl = r.take(static_cast<std::size_t>(dir.blocks[i].payload_size));
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HBM1", 4U) == 0 && pl[4] == kModeSamBlock,
             "invalid indexed SAM leaf block");
        payloads[i] = pl;
    }

    Bytes out(static_cast<std::size_t>(dir.raw_bytes));
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(payloads[i]);
            need(dec.size() == dir.blocks[i].raw_size, "indexed SAM sub-block size mismatch");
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
                        need(dec.size() == dir.blocks[i].raw_size, "indexed SAM sub-block size mismatch");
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

// --- Mode 1 (BGZF .bam) & Mode 5 (.sam.gz) Byte-Exact DEFLATE Replay --------

// Fast BGZF member offset scanner using RFC 1952 FEXTRA "BC" BSIZE subfield.
// Returns non-empty member spans if the entire file is clean BGZF framing.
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
        if ((raw[p + 3U] & 0x04U) == 0U) return {};  // FEXTRA required for BGZF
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

Bytes encode_gzip_bam_or_sam(View raw, EncodeStats* stats) {
    need(raw.size() >= 18U && raw.size() <= kMaxStreamRawBytes, "gzip HBM1 size out of bounds");
    struct Member {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        Bytes recipe;
    };
    std::vector<Member> members;
    Bytes inflated_all;

    const auto bgzf_spans = scan_bgzf_members(raw);
    if (bgzf_spans.size() >= 2U) {
        // Probe member 0 (header) and member 1 (first data block) to discover exact Mode-1
        // params, then set skip_mode1_grid=true so members 2..nm-1 never burn 3,150 trials!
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
                raw.subspan(sp.deflate_off, sp.deflate_len),
                256U * 1024U,
                256U * 1024U,
                &bgzf_hint);
            if (!ap || ap->consumed != sp.deflate_len || ap->recipe.empty()) {
                fail("BGZF deflate replay analysis failed");
            }
            const std::uint32_t crc_exp = rd_u32le(raw.data() + sp.trailer_off);
            const std::uint32_t isz_exp = rd_u32le(raw.data() + sp.trailer_off + 4U);
            need(halo::crc32(ap->inflated.data(), ap->inflated.size()) == crc_exp &&
                 static_cast<std::uint32_t>(ap->inflated.size()) == isz_exp,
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
                                raw.subspan(sp.deflate_off, sp.deflate_len),
                                256U * 1024U,
                                256U * 1024U,
                                &bgzf_hint);
                            if (!a || a->consumed != sp.deflate_len || a->recipe.empty()) {
                                fail("BGZF deflate replay analysis failed");
                            }
                            const std::uint32_t crc_exp = rd_u32le(raw.data() + sp.trailer_off);
                            const std::uint32_t isz_exp = rd_u32le(raw.data() + sp.trailer_off + 4U);
                            need(halo::crc32(a->inflated.data(), a->inflated.size()) == crc_exp &&
                                 static_cast<std::uint32_t>(a->inflated.size()) == isz_exp,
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
            const std::uint32_t crc_exp = rd_u32le(raw.data() + trailer_pos);
            const std::uint32_t isz_exp = rd_u32le(raw.data() + trailer_pos + 4U);
            need(halo::crc32(a->inflated.data(), a->inflated.size()) == crc_exp &&
                 static_cast<std::uint32_t>(a->inflated.size()) == isz_exp,
                 "gzip CRC32/ISIZE mismatch");
            recipe_total += a->recipe.size();
            members.push_back({*h, a->consumed, a->inflated.size(), std::move(a->recipe)});
            inflated_all.insert(inflated_all.end(), a->inflated.begin(), a->inflated.end());
            p = trailer_pos + 8U;
        }
    }
    need(!members.empty() && !inflated_all.empty(), "no valid gzip HBM1 members");

    const bool is_bam = sniff_bam_plain(inflated_all);
    const bool is_sam = !is_bam && sniff_sam_plain(inflated_all);
    need(is_bam || is_sam, "inflated gzip stream is neither BAM nor SAM");

    EncodeStats inner_stats{};
    Bytes inner;
    if (is_bam) {
        inner = encode_bam_indexed(inflated_all, &inner_stats);
    } else if (inflated_all.size() >= kIndexedMinRawBytes) {
        inner = encode_sam_indexed(inflated_all, kIndexedBlockTargetBytes, &inner_stats);
    } else {
        inner = encode_sam_block(inflated_all, &inner_stats);
    }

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
    out.insert(out.end(), {'H', 'B', 'M', '1'});
    put_u8(out, is_bam ? kModeBamGzip : kModeSamGzip);
    put_varint(out, raw.size());
    put_varint(out, inflated_all.size());
    put_varint(out, members.size());
    const std::size_t gz_meta_start = out.size();
    write_blob(out, meta, false);
    const std::size_t gz_meta_bytes = out.size() - gz_meta_start;
    put_varint(out, inner.size());
    out.insert(out.end(), inner.begin(), inner.end());

    if (stats) {
        *stats = inner_stats;
        stats->mode = is_bam ? kModeBamGzip : kModeSamGzip;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->gzip_replay_bytes = gz_meta_bytes;
    }
    return out;
}

Bytes decode_gzip_bam_or_sam_body(Reader& r) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t num_members = static_cast<std::size_t>(r.varint(kMaxGzipMembers));
    need(num_members >= 1U && orig_gz_size >= 18U, "invalid gzip HBM1 header");

    const Bytes meta = read_blob(r, kMaxGzipRecipesBytes + orig_gz_size + 65536U);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner = r.take(inner_len);
    need(inner.size() >= 5U && std::memcmp(inner.data(), "HBM1", 4U) == 0, "invalid inner HBM1");
    need(inner[4] == kModeBamIndexed || inner[4] == kModeSamBlock || inner[4] == kModeSamIndexed,
         "nested gzip HBM1 forbidden");

    const Bytes inflated = decode_payload(inner);
    need(inflated.size() == inflated_total, "gzip HBM1 inflated size mismatch");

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
        need(off >= prev_end && comp >= 1U && comp <= orig_gz_size - off && rlen >= 1U, "invalid gzip HBM1 member bounds");
        recs.push_back({off, comp, ilen, mr.take(rlen)});
        prev_end = off + comp;
        removed += comp;
        inf_sum += ilen;
    }
    need(inf_sum == inflated_total, "gzip HBM1 inflated sum mismatch");
    const std::size_t skel_len = static_cast<std::size_t>(mr.varint(orig_gz_size));
    need(skel_len == orig_gz_size - removed, "gzip HBM1 skeleton size mismatch");
    const View skel = mr.take(skel_len);
    mr.finish();

    Bytes out(orig_gz_size);
    // Precompute inflated offsets + skeleton offsets, then reconstruct all DEFLATE members in parallel!
    std::vector<std::size_t> inf_offs(recs.size());
    std::size_t sp = 0;
    std::size_t ip = 0;
    std::size_t cur_out = 0;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const std::size_t lit_n = recs[i].offset - cur_out;
        need(sp + lit_n <= skel.size(), "truncated gzip HBM1 skeleton");
        if (lit_n > 0U) std::memcpy(out.data() + cur_out, skel.data() + sp, lit_n);
        sp += lit_n;
        cur_out = recs[i].offset + recs[i].compressed;
        inf_offs[i] = ip;
        ip += recs[i].inflated_len;
    }
    const std::size_t tail_n = skel.size() - sp;
    need(cur_out + tail_n == orig_gz_size, "reconstructed gzip HBM1 size mismatch");
    if (tail_n > 0U) std::memcpy(out.data() + cur_out, skel.data() + sp, tail_n);

    const std::size_t nm = recs.size();
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nm, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nm; ++i) {
            const Bytes rebuilt = halo::deflate_replay::reconstruct(
                View(inflated).subspan(inf_offs[i], recs[i].inflated_len), recs[i].recipe, recs[i].compressed);
            need(rebuilt.size() == recs[i].compressed, "reconstructed gzip HBM1 deflate size mismatch");
            std::memcpy(out.data() + recs[i].offset, rebuilt.data(), rebuilt.size());
        }
    } else {
        std::vector<std::exception_ptr> errs(nm, nullptr);
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nm; i += nthreads) {
                    try {
                        const Bytes rebuilt = halo::deflate_replay::reconstruct(
                            View(inflated).subspan(inf_offs[i], recs[i].inflated_len), recs[i].recipe, recs[i].compressed);
                        need(rebuilt.size() == recs[i].compressed, "reconstructed gzip HBM1 deflate size mismatch");
                        std::memcpy(out.data() + recs[i].offset, rebuilt.data(), rebuilt.size());
                    } catch (...) {
                        errs[i] = std::current_exception();
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        for (std::size_t i = 0; i < nm; ++i) {
            if (errs[i]) std::rethrow_exception(errs[i]);
        }
    }
    return out;
}

// --- Zero-Decode Index Inspection & Sub-Block Alignment Querying (BAM -> SAM) -

View unwrap_gzip_inner_hbm1_no_decode(View payload) {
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
    need(inner.size() >= 5U && std::memcmp(inner.data(), "HBM1", 4U) == 0, "invalid inner HBM1");
    return inner;
}

bool bam_block_overlaps(const BamBlockMeta& bm, const BamQuery& q) noexcept {
    if (q.chrom.empty() && q.pos_start == 0U && q.pos_end == 0U) return true;
    for (const auto& rg : bm.ranges) {
        if (!q.chrom.empty() && !chrom_matches(rg.chrom, q.chrom)) continue;
        if (q.pos_start != 0U && rg.pos_max < q.pos_start) continue;
        if (q.pos_end != 0U && rg.pos_min > q.pos_end) continue;
        return true;
    }
    return false;
}

std::string format_bam_record_as_sam(View rec, const std::vector<std::string>& refs) {
    const std::int32_t ref_id = rd_i32le(rec.data() + 0U);
    const std::int32_t pos = rd_i32le(rec.data() + 4U);
    const std::uint8_t l_rn = rec[8U];
    const std::uint8_t mapq = rec[9U];
    const std::uint16_t n_cigar = rd_u16le(rec.data() + 12U);
    const std::uint16_t flag = rd_u16le(rec.data() + 14U);
    const std::int32_t l_seq = rd_i32le(rec.data() + 16U);
    const std::int32_t next_ref = rd_i32le(rec.data() + 20U);
    const std::int32_t next_pos = rd_i32le(rec.data() + 24U);
    const std::int32_t tlen = rd_i32le(rec.data() + 28U);

    const std::size_t qn_off = 32U;
    const std::size_t cig_off = qn_off + l_rn;
    const std::size_t seq_off = cig_off + static_cast<std::size_t>(n_cigar) * 4U;
    const std::size_t qual_off = seq_off + static_cast<std::size_t>((l_seq + 1) / 2);
    const std::size_t aux_off = qual_off + static_cast<std::size_t>(l_seq);

    std::string s;
    s.reserve(128U + static_cast<std::size_t>(l_seq) * 2U);
    const std::size_t qn_len = (l_rn > 0U && rec[qn_off + l_rn - 1U] == 0U) ? (l_rn - 1U) : l_rn;
    s.append(reinterpret_cast<const char*>(rec.data() + qn_off), qn_len);
    s.push_back('\t');
    s += std::to_string(flag);
    s.push_back('\t');
    if (ref_id >= 0 && static_cast<std::size_t>(ref_id) < refs.size()) s += refs[static_cast<std::size_t>(ref_id)];
    else s.push_back('*');
    s.push_back('\t');
    s += std::to_string(pos >= 0 ? (pos + 1) : 0);
    s.push_back('\t');
    s += std::to_string(mapq);
    s.push_back('\t');
    if (n_cigar == 0U) {
        s.push_back('*');
    } else {
        for (std::size_t c = 0; c < n_cigar; ++c) {
            const std::uint32_t cop = rd_u32le(rec.data() + cig_off + c * 4U);
            s += std::to_string(cop >> 4U);
            s.push_back(kCigarOpLut[cop & 0x0FU]);
        }
    }
    s.push_back('\t');
    if (next_ref < 0 || static_cast<std::size_t>(next_ref) >= refs.size()) s.push_back('*');
    else if (next_ref == ref_id) s.push_back('=');
    else s += refs[static_cast<std::size_t>(next_ref)];
    s.push_back('\t');
    s += std::to_string(next_pos >= 0 ? (next_pos + 1) : 0);
    s.push_back('\t');
    s += std::to_string(tlen);
    s.push_back('\t');
    if (l_seq == 0) {
        s.push_back('*');
    } else {
        for (std::size_t qi = 0; qi < static_cast<std::size_t>(l_seq); ++qi) {
            const std::uint8_t b = rec[seq_off + (qi >> 1U)];
            const std::uint8_t nib = (qi & 1U) ? (b & 0x0FU) : (b >> 4U);
            s.push_back(kBamBaseLut[nib]);
        }
    }
    s.push_back('\t');
    if (l_seq == 0 || rec[qual_off] == 0xFFU) {
        s.push_back('*');
    } else {
        for (std::size_t qi = 0; qi < static_cast<std::size_t>(l_seq); ++qi) {
            s.push_back(static_cast<char>(rec[qual_off + qi] + 33U));
        }
    }
    // Format common integer/string aux tags cleanly (pure integer!)
    std::size_t ap = aux_off;
    while (ap + 3U <= rec.size()) {
        const char t0 = static_cast<char>(rec[ap]);
        const char t1 = static_cast<char>(rec[ap + 1U]);
        const char vt = static_cast<char>(rec[ap + 2U]);
        ap += 3U;
        if (vt == 'A' && ap + 1U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'A', ':', static_cast<char>(rec[ap++])};
        } else if (vt == 'c' && ap + 1U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(static_cast<int>(static_cast<std::int8_t>(rec[ap++])));
        } else if (vt == 'C' && ap + 1U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(static_cast<unsigned>(rec[ap++]));
        } else if (vt == 's' && ap + 2U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(static_cast<std::int16_t>(rd_u16le(rec.data() + ap)));
            ap += 2U;
        } else if (vt == 'S' && ap + 2U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(rd_u16le(rec.data() + ap));
            ap += 2U;
        } else if (vt == 'i' && ap + 4U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(rd_i32le(rec.data() + ap));
            ap += 4U;
        } else if (vt == 'I' && ap + 4U <= rec.size()) {
            s += {'\t', t0, t1, ':', 'i', ':'};
            s += std::to_string(rd_u32le(rec.data() + ap));
            ap += 4U;
        } else if ((vt == 'Z' || vt == 'H') && ap < rec.size()) {
            const void* z = std::memchr(rec.data() + ap, 0, rec.size() - ap);
            if (!z) break;
            const std::size_t sl = static_cast<std::size_t>(static_cast<const std::uint8_t*>(z) - (rec.data() + ap));
            s += {'\t', t0, t1, ':', vt, ':'};
            s.append(reinterpret_cast<const char*>(rec.data() + ap), sl);
            ap += sl + 1U;
        } else if (vt == 'f' && ap + 4U <= rec.size()) {
            ap += 4U;  // skip IEEE-754 float tag in pure-integer SAM preview
        } else if (vt == 'B' && ap + 5U <= rec.size()) {
            const std::size_t es = bam_aux_elem_size(static_cast<char>(rec[ap]));
            const std::uint32_t cnt = rd_u32le(rec.data() + ap + 1U);
            if (es == 0U || cnt > (rec.size() - ap - 5U) / es) break;
            ap += 5U + static_cast<std::size_t>(cnt) * es;
        } else {
            break;
        }
    }
    return s;
}

void filter_decoded_bam_records(
    View recs,
    const std::vector<std::string>& refs,
    const BamQuery& q,
    std::size_t max_rows,
    BamQueryResult& res
) {
    std::size_t p = 0;
    while (p + 36U <= recs.size()) {
        const std::uint32_t bsz = rd_u32le(recs.data() + p);
        if (bsz < 32U || static_cast<std::uint64_t>(bsz) + 4U > recs.size() - p) break;
        const View rec = recs.subspan(p + 4U, bsz);
        p += 4U + bsz;

        const std::int32_t ref_id = rd_i32le(rec.data() + 0U);
        const std::int32_t pos = rd_i32le(rec.data() + 4U);
        const std::uint8_t l_rn = rec[8U];
        const std::uint16_t n_cigar = rd_u16le(rec.data() + 12U);
        const std::uint16_t flag = rd_u16le(rec.data() + 14U);

        std::string_view rname = (ref_id >= 0 && static_cast<std::size_t>(ref_id) < refs.size())
            ? std::string_view(refs[static_cast<std::size_t>(ref_id)])
            : std::string_view("*");
        if (!q.chrom.empty() && !chrom_matches(rname, q.chrom)) continue;

        const std::uint64_t p1 = (pos >= 0) ? static_cast<std::uint64_t>(pos) + 1ULL : 0ULL;
        std::uint64_t pe = p1;
        if (p1 > 0U && n_cigar > 0U && !(flag & 4U) &&
            32U + static_cast<std::size_t>(l_rn) + static_cast<std::size_t>(n_cigar) * 4U <= bsz) {
            std::int64_t rl = 0;
            const std::uint8_t* cp = rec.data() + 32U + l_rn;
            for (std::size_t c = 0; c < n_cigar; ++c) {
                const std::uint32_t cop = rd_u32le(cp + c * 4U);
                const std::uint32_t op = cop & 0x0FU;
                if (op == 0U || op == 2U || op == 3U || op == 7U || op == 8U) rl += (cop >> 4U);
            }
            if (rl > 1) pe = p1 + static_cast<std::uint64_t>(rl - 1);
        }
        if (q.pos_start != 0U && (pe == 0U || pe < q.pos_start)) continue;
        if (q.pos_end != 0U && (p1 == 0U || p1 > q.pos_end)) continue;

        if (!q.qname.empty()) {
            const std::size_t qn_len = (l_rn > 0U && rec[32U + l_rn - 1U] == 0U) ? (l_rn - 1U) : l_rn;
            const std::string_view qn(reinterpret_cast<const char*>(rec.data() + 32U), qn_len);
            if (qn.find(q.qname) == std::string_view::npos) continue;
        }
        ++res.reads_matched;
        if (res.matched_lines.size() < max_rows) {
            res.matched_lines.push_back(format_bam_record_as_sam(rec, refs));
        } else {
            res.truncated = true;
        }
    }
}

void filter_decoded_sam_lines(
    View raw,
    const BamQuery& q,
    std::size_t max_rows,
    BamQueryResult& res
) {
    std::vector<std::uint32_t> cbuf;
    std::size_t pos = 0;
    while (pos < raw.size()) {
        LineSpan ls{};
        if (!next_line(raw, pos, ls)) break;
        const std::string_view sv(reinterpret_cast<const char*>(raw.data() + ls.off), ls.len);
        if (sv.empty()) continue;
        if (sv[0] == '@') {
            if (q.include_header) res.header_lines.emplace_back(sv);
            continue;
        }
        const auto cols = split_tabs(sv);
        if (cols.size() < 11U) continue;
        if (!q.chrom.empty() && !chrom_matches(cols[2], q.chrom)) continue;
        std::uint64_t p1 = 0, flag = 0;
        if (!parse_u64_strict(cols[3], p1) || !parse_u64_strict(cols[1], flag)) continue;
        std::uint64_t pe = p1;
        if (p1 > 0U && !(flag & 4U) && parse_sam_cigar(cols[5], cbuf) && !cbuf.empty()) {
            const std::int32_t rl = cigar_ref_len(cbuf.data(), cbuf.size());
            if (rl > 1) pe = p1 + static_cast<std::uint64_t>(rl - 1);
        }
        if (q.pos_start != 0U && (pe == 0U || pe < q.pos_start)) continue;
        if (q.pos_end != 0U && (p1 == 0U || p1 > q.pos_end)) continue;
        if (!q.qname.empty() && sv.find(q.qname) == std::string_view::npos) continue;
        ++res.reads_matched;
        if (res.matched_lines.size() < max_rows) {
            res.matched_lines.emplace_back(sv);
        } else {
            res.truncated = true;
        }
    }
}

}  // namespace

// --- Public API -------------------------------------------------------------

bool is_gzip_bam_candidate(View data) {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return false;
    if (data[0] != 0x1FU || data[1] != 0x8BU || data[2] != 0x08U) return false;
    return sniff_gzip_bam_or_sam(data) != 0U;
}

bool is_bam_stream_candidate(View data) {
    if (data.size() < 24U) return false;
    const View prefix = data.subspan(0U, std::min<std::size_t>(data.size(), 256U * 1024U));
    if (prefix[0] == 0x1FU && prefix[1] == 0x8BU && prefix[2] == 0x08U) {
        return data.size() <= kMaxStreamRawBytes && sniff_gzip_bam_or_sam(data) != 0U;
    }
    return sniff_sam_plain(prefix);
}

bool is_bam_candidate(View data) {
    if (data.size() < 24U || data.size() > kMaxRawBytes) return false;
    if (data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) return sniff_gzip_bam_or_sam(data) != 0U;
    return sniff_sam_plain(data);
}

std::vector<std::pair<std::size_t, std::size_t>> plan_bam_chunks(View data, std::size_t target_chunk_bytes) {
    if (data.empty()) return {};
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        if (data.size() <= kMaxStreamRawBytes) return {{0U, data.size()}};
        return {};
    }
    return plan_plain_sam_spans(data, target_chunk_bytes);
}

Bytes encode_payload_with_stats(View data, EncodeStats* stats) {
    if (stats) *stats = {};
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "HBM1 input size out of bounds");
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        return encode_gzip_bam_or_sam(data, stats);
    }
    if (sniff_bam_plain(data)) {
        return encode_bam_indexed(data, stats);
    }
    need(sniff_sam_plain(data), "input is not SAM or BAM");
    if (data.size() >= kIndexedMinRawBytes) {
        return encode_sam_indexed(data, kIndexedBlockTargetBytes, stats);
    }
    return encode_sam_block(data, stats);
}

Bytes encode_payload(View data) {
    return encode_payload_with_stats(data, nullptr);
}

Bytes decode_payload(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBM1", 4U) == 0, "invalid HBM1 magic");
    Reader r{payload, 4U};
    const std::uint8_t mode = r.u8();
    Bytes out;
    if (mode == kModeBamBlock) {
        out = decode_bam_records_block_body(r);
    } else if (mode == kModeBamGzip || mode == kModeSamGzip) {
        out = decode_gzip_bam_or_sam_body(r);
    } else if (mode == kModeBamIndexed) {
        out = decode_bam_indexed_body(r);
    } else if (mode == kModeSamBlock) {
        out = decode_sam_block_body(r);
    } else if (mode == kModeSamIndexed) {
        out = decode_sam_indexed_body(r);
    } else {
        fail("unknown HBM1 mode");
    }
    r.finish();
    return out;
}

BamIndexSummary inspect_bam_index(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBM1", 4U) == 0, "invalid HBM1 magic");
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeBamGzip || mode == kModeSamGzip) {
        is_gz = true;
        inner = unwrap_gzip_inner_hbm1_no_decode(payload);
    }
    const std::uint8_t imode = inner[4];
    const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
    if (imode == kModeBamIndexed) {
        Reader r{inner, 5U};
        return parse_bam_indexed_dir(r, base_off, is_gz, payload.size()).summary;
    }
    if (imode == kModeSamIndexed) {
        Reader r{inner, 5U};
        return parse_sam_indexed_dir(r, base_off, is_gz, payload.size());
    }
    BamIndexSummary s{};
    s.indexed = false;
    s.is_bam = (imode == kModeBamBlock);
    s.is_gzip_wrapped = is_gz;
    s.compressed_bytes = payload.size();
    s.num_blocks = 1U;
    return s;
}

BamQueryResult query_bam_payload(View payload, const BamQuery& query) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HBM1", 4U) == 0, "invalid HBM1 magic");
    BamQueryResult res{};
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeBamGzip || mode == kModeSamGzip) {
        is_gz = true;
        inner = unwrap_gzip_inner_hbm1_no_decode(payload);
    }
    const std::uint8_t imode = inner[4];
    const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
    const std::size_t max_rows = (query.limit == 0U) ? 100000U : query.limit;

    if (imode == kModeBamIndexed) {
        Reader r{inner, 5U};
        const BamIndexedDir dir = parse_bam_indexed_dir(r, base_off, is_gz, payload.size());
        res.index = dir.summary;
        if (query.include_header && dir.bam_header_raw.size() >= 8U) {
            const std::uint32_t l_text = rd_u32le(dir.bam_header_raw.data() + 4U);
            if (8U + static_cast<std::uint64_t>(l_text) <= dir.bam_header_raw.size()) {
                const View txt(dir.bam_header_raw.data() + 8U, l_text);
                std::size_t hp = 0;
                while (hp < txt.size()) {
                    LineSpan ls{};
                    if (!next_line(txt, hp, ls)) break;
                    res.header_lines.emplace_back(reinterpret_cast<const char*>(txt.data() + ls.off), ls.len);
                }
            }
        }
        if (query.info_only) return res;

        for (const auto& bm : res.index.blocks) {
            if (!bam_block_overlaps(bm, query)) continue;
            const View sub = payload.subspan(
                static_cast<std::size_t>(bm.payload_offset),
                static_cast<std::size_t>(bm.payload_size));
            const Bytes dec = decode_payload(sub);
            ++res.blocks_decoded;
            res.raw_bytes_decoded += dec.size();
            filter_decoded_bam_records(dec, res.index.references, query, max_rows, res);
            if (res.truncated) break;
        }
        return res;
    }

    if (imode == kModeSamIndexed) {
        Reader r{inner, 5U};
        res.index = parse_sam_indexed_dir(r, base_off, is_gz, payload.size());
        if (query.info_only) return res;

        bool decoded_b0 = false;
        for (std::size_t i = 0; i < res.index.blocks.size(); ++i) {
            const auto& bm = res.index.blocks[i];
            const bool need_hdr = (i == 0U && query.include_header);
            const bool ov = bam_block_overlaps(bm, query);
            if (!ov && !need_hdr) continue;
            if (!ov && need_hdr && decoded_b0) continue;
            const View sub = payload.subspan(
                static_cast<std::size_t>(bm.payload_offset),
                static_cast<std::size_t>(bm.payload_size));
            const Bytes dec = decode_payload(sub);
            ++res.blocks_decoded;
            res.raw_bytes_decoded += dec.size();
            if (i == 0U) decoded_b0 = true;
            if (ov) {
                filter_decoded_sam_lines(dec, query, max_rows, res);
            } else if (need_hdr) {
                std::size_t hp = 0;
                while (hp < dec.size()) {
                    LineSpan ls{};
                    if (!next_line(dec, hp, ls)) break;
                    if (ls.len == 0U || dec[ls.off] != '@') break;
                    res.header_lines.emplace_back(reinterpret_cast<const char*>(dec.data() + ls.off), ls.len);
                }
            }
            if (res.truncated && (!query.include_header || decoded_b0)) break;
        }
        return res;
    }

    res.index = inspect_bam_index(payload);
    if (query.info_only) return res;
    const Bytes dec = decode_payload(inner);
    res.blocks_decoded = 1U;
    res.raw_bytes_decoded = dec.size();
    res.index.raw_bytes = dec.size();
    if (!res.index.is_bam) {
        filter_decoded_sam_lines(dec, query, max_rows, res);
    } else if (dec.size() >= 12U && std::memcmp(dec.data(), "BAM\x01", 4U) == 0) {
        const BamHeaderInfo hdr = parse_bam_header(dec);
        res.index.references = hdr.ref_names;
        if (query.include_header && hdr.header_end >= 8U) {
            const std::uint32_t l_text = rd_u32le(dec.data() + 4U);
            if (8U + static_cast<std::uint64_t>(l_text) <= hdr.header_end) {
                const View txt(dec.data() + 8U, l_text);
                std::size_t hp = 0;
                while (hp < txt.size()) {
                    LineSpan ls{};
                    if (!next_line(txt, hp, ls)) break;
                    res.header_lines.emplace_back(reinterpret_cast<const char*>(txt.data() + ls.off), ls.len);
                }
            }
        }
        if (hdr.header_end < dec.size()) {
            filter_decoded_bam_records(View(dec).subspan(hdr.header_end), hdr.ref_names, query, max_rows, res);
        }
    }
    return res;
}

}  // namespace halo::bam
