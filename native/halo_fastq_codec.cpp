#include "halo_fastq_codec.hpp"

#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_sketch.hpp"
#include "halo_zstd.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

namespace halo::bio {
namespace {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

constexpr std::uint8_t kModeFastq = 0;
constexpr std::uint8_t kModeFasta = 1;
constexpr std::uint8_t kModeGzip = 2;
constexpr std::uint8_t kModeMultiBlock = 3;
constexpr std::uint8_t kModeFastqPaired = 4;
constexpr std::uint8_t kModeGzipFastqPaired = 5;

constexpr std::uint64_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxStreamRawBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxRecords = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxTemplates = 255U;
constexpr std::size_t kMaxColsPerTemplate = 64U;
constexpr std::size_t kMaxGzipMembers = 262144U;
constexpr std::size_t kMaxGzipRecipesBytes = 128ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMultiBlockTargetBytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxMultiBlocks = 4096U;
constexpr std::size_t kZstdFastThreshold = 16U * 1024U;
constexpr std::size_t kDnaLookback = 256U;
constexpr std::size_t kQualBlockBases = 2U * 1024U * 1024U;
constexpr std::size_t kDnaRansBlockBases = 2U * 1024U * 1024U;

constexpr std::uint32_t kRansBits = 12U;
constexpr std::uint32_t kRansScale = 1U << kRansBits;  // 4096
constexpr std::uint32_t kRansL = 1U << 23;

[[noreturn]] void fail(const char* msg) {
    throw std::runtime_error(std::string("HFQ1: ") + msg);
}

void need(bool cond, const char* msg) {
    if (!cond) fail(msg);
}

// --- Pure-integer varint / LE serialization helpers -------------------------

void put_u8(Bytes& out, std::uint8_t v) { out.push_back(v); }

void put_u32_le(Bytes& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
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

    std::uint32_t u32_le() {
        need(pos <= data.size() && data.size() - pos >= 4U, "truncated u32");
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(data[pos++]) << (8 * i);
        return v;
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
        fail("varint too long");
    }

    View take(std::size_t n) {
        need(pos <= data.size() && n <= data.size() - pos, "truncated span");
        View s = data.subspan(pos, n);
        pos += n;
        return s;
    }

    void finish() const { need(pos == data.size(), "trailing bytes in HFQ1 payload"); }
};

// Respect AGENTS.md rule: fast level 3 for streams > 16 KiB, level 19 for tiny metadata <= 16 KiB.
Bytes zstd_smart_compress(View src) {
    if (src.empty()) return {};
    halo::zstd::EncodeOptions opts;
    opts.level = (src.size() <= kZstdFastThreshold) ? 19 : 3;
    return halo::zstd::compress(src, opts);
}

// Wrapped sub-stream: [u8 tag (0=raw, 1=zstd)][varint raw_len][varint stored_len][bytes]
void write_blob(Bytes& out, View raw) {
    if (raw.empty()) {
        put_u8(out, 0);
        put_varint(out, 0);
        return;
    }
    Bytes comp = zstd_smart_compress(raw);
    if (!comp.empty() && comp.size() < raw.size()) {
        put_u8(out, 1);
        put_varint(out, raw.size());
        put_varint(out, comp.size());
        out.insert(out.end(), comp.begin(), comp.end());
    } else {
        put_u8(out, 0);
        put_varint(out, raw.size());
        out.insert(out.end(), raw.begin(), raw.end());
    }
}

Bytes read_blob(Reader& r, std::size_t max_raw) {
    const std::uint8_t tag = r.u8();
    const std::size_t raw_len = static_cast<std::size_t>(r.varint(max_raw));
    if (raw_len == 0U) {
        need(tag == 0U, "non-zero tag for empty blob");
        return {};
    }
    if (tag == 0U) {
        const View v = r.take(raw_len);
        return Bytes(v.begin(), v.end());
    }
    if (tag == 1U) {
        const std::size_t stored_len = static_cast<std::size_t>(r.varint(max_raw + 1024U));
        const View v = r.take(stored_len);
        halo::zstd::DecodeOptions dopts;
        dopts.max_output = raw_len;
        Bytes dec = halo::zstd::decompress(v, dopts);
        need(dec.size() == raw_len, "blob zstd size mismatch");
        return dec;
    }
    fail("unknown blob tag");
}

// --- Alphabet checks --------------------------------------------------------

constexpr std::array<std::uint8_t, 256> make_dna_valid_table(bool allow_fasta_extra) {
    std::array<std::uint8_t, 256> t{};
    const char* core = "ACGTUNacgtunRYSWKMBDHVryswkmbdhv";
    for (std::size_t i = 0; core[i] != '\0'; ++i) t[static_cast<std::uint8_t>(core[i])] = 1;
    if (allow_fasta_extra) {
        t[static_cast<std::uint8_t>('-')] = 1;
        t[static_cast<std::uint8_t>('.')] = 1;
        t[static_cast<std::uint8_t>('*')] = 1;
    }
    return t;
}

constexpr std::array<std::uint8_t, 256> kValidFastqBase = make_dna_valid_table(false);
constexpr std::array<std::uint8_t, 256> kValidFastaBase = make_dna_valid_table(true);

constexpr std::array<std::uint8_t, 256> make_acgt_code_table() {
    std::array<std::uint8_t, 256> t{};
    for (auto& x : t) x = 255U;
    t['A'] = 0; t['a'] = 0;
    t['C'] = 1; t['c'] = 1;
    t['G'] = 2; t['g'] = 2;
    t['T'] = 3; t['t'] = 3;
    return t;
}

constexpr std::array<std::uint8_t, 256> kAcgtCode = make_acgt_code_table();
constexpr char kCodeToUpper[4] = {'A', 'C', 'G', 'T'};

inline bool is_valid_phred(std::uint8_t c) noexcept { return c >= 33U && c <= 126U; }

// --- Line scanning & format sniffing ----------------------------------------

struct LineSpan {
    std::size_t off = 0;
    std::size_t len = 0;
    bool crlf = false;
    bool has_nl = false;
};

bool next_line(View data, std::size_t& pos, LineSpan& out) noexcept {
    if (pos >= data.size()) return false;
    const std::size_t start = pos;
    const void* nl_ptr = std::memchr(data.data() + pos, '\n', data.size() - pos);
    if (nl_ptr == nullptr) {
        out.off = start;
        out.len = data.size() - start;
        out.crlf = false;
        out.has_nl = false;
        pos = data.size();
        return true;
    }
    const std::size_t nl = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl_ptr) - data.data());
    out.off = start;
    out.has_nl = true;
    if (nl > start && data[nl - 1] == '\r') {
        out.len = nl - start - 1;
        out.crlf = true;
    } else {
        out.len = nl - start;
        out.crlf = false;
    }
    pos = nl + 1;
    return true;
}

bool sniff_fastq_prefix(View data) noexcept {
    if (data.size() < 8U || data[0] != '@') return false;
    std::size_t pos = 0;
    std::size_t records = 0;
    bool expected_crlf = false;
    while (pos < data.size() && records < 8U) {
        LineSpan l1, l2, l3, l4;
        if (!next_line(data, pos, l1)) break;
        if (records == 0) expected_crlf = l1.crlf;
        if (l1.len < 2U || data[l1.off] != '@' || !l1.has_nl || l1.crlf != expected_crlf) return false;
        if (!next_line(data, pos, l2) || l2.len == 0U || !l2.has_nl || l2.crlf != expected_crlf) return false;
        for (std::size_t i = 0; i < l2.len; ++i) {
            if (!kValidFastqBase[data[l2.off + i]]) return false;
        }
        if (!next_line(data, pos, l3) || l3.len == 0U || data[l3.off] != '+' || !l3.has_nl || l3.crlf != expected_crlf) return false;
        if (!next_line(data, pos, l4)) return false;
        if (l4.has_nl && l4.crlf != expected_crlf) return false;
        // For prefix sniff on truncated gzip peek, allow partial last line if records >= 1.
        if (!l4.has_nl && pos == data.size() && l4.len < l2.len && records >= 1U) return true;
        if (l4.len != l2.len) return false;
        for (std::size_t i = 0; i < l4.len; ++i) {
            if (!is_valid_phred(data[l4.off + i])) return false;
        }
        ++records;
    }
    return records >= 1U;
}

bool sniff_fasta_prefix(View data) noexcept {
    if (data.size() < 70U || data[0] != '>') return false;
    std::size_t pos = 0;
    LineSpan hdr;
    if (!next_line(data, pos, hdr) || hdr.len < 2U || !hdr.has_nl) return false;
    const bool expected_crlf = hdr.crlf;
    std::size_t seq_chars = 0;
    std::size_t acgt_chars = 0;
    std::size_t lines_checked = 0;
    while (pos < data.size() && lines_checked < 64U) {
        LineSpan line;
        if (!next_line(data, pos, line)) break;
        if (line.has_nl && line.crlf != expected_crlf) return false;
        if (line.len == 0U) return false;
        if (data[line.off] == '>') {
            if (seq_chars == 0U || line.len < 2U) return false;
            ++lines_checked;
            continue;
        }
        for (std::size_t i = 0; i < line.len; ++i) {
            const std::uint8_t c = data[line.off + i];
            if (!kValidFastaBase[c]) return false;
            if (kAcgtCode[c] < 4U) ++acgt_chars;
        }
        seq_chars += line.len;
        ++lines_checked;
    }
    // Require >= 64 valid sequence chars and >= 80% canonical ACGT/acgt so prose quotes never trigger.
    return seq_chars >= 64U && acgt_chars * 5U >= seq_chars * 4U;
}

std::optional<std::size_t> parse_gzip_header(View s, std::size_t p) noexcept {
    const std::size_t start = p;
    if (p + 10U > s.size() || s[p] != 0x1FU || s[p + 1] != 0x8BU || s[p + 2] != 0x08U || (s[p + 3] & 0xE0U) != 0U) {
        return std::nullopt;
    }
    const std::uint8_t flags = s[p + 3];
    p += 10U;
    if (flags & 4U) {
        if (s.size() - p < 2U) return std::nullopt;
        const std::size_t n = static_cast<std::size_t>(s[p]) | (static_cast<std::size_t>(s[p + 1]) << 8U);
        p += 2U;
        if (n > s.size() - p) return std::nullopt;
        p += n;
    }
    for (std::uint8_t bit : {std::uint8_t{8}, std::uint8_t{16}}) {
        if (flags & bit) {
            while (p < s.size() && s[p] != 0U) ++p;
            if (p == s.size()) return std::nullopt;
            ++p;
        }
    }
    if (flags & 2U) {
        if (s.size() - p < 2U) return std::nullopt;
        const std::uint32_t expected = static_cast<std::uint32_t>(s[p]) | (static_cast<std::uint32_t>(s[p + 1]) << 8U);
        if ((halo::crc32(s.data() + start, p - start) & 0xFFFFU) != expected) return std::nullopt;
        p += 2U;
    }
    return p;
}

// Bounded prefix inflate of first gzip member (without allocating full file) to quickly sniff .fastq.gz/.fasta.gz.
bool sniff_gzip_bio(View raw) noexcept {
    const auto hdr_end = parse_gzip_header(raw, 0U);
    if (!hdr_end) return false;
    // Try inflating up to 128 KiB from first member (covers BGZF 64 KiB blocks and regular gzip streams).
    // Note: deflate_replay::inflate returns nullopt if stream exceeds max_inflated, so for large single-member
    // gzip we check progressively or use a tiny streaming prefix inflater? Wait: let's write a tiny 40-line
    // RFC 1951 prefix sniff or check if raw is small; actually let's test inflate up to 256 MiB? No, for
    // sniffing we must be < 1 ms even on a 100 MB .tar.gz! Let's check deflate_replay::inflate on a small cap
    // first (handles BGZF 64 KiB members in < 0.2 ms), and if that returns nullopt, do a quick bounded
    // RFC1951 8 KiB prefix inflate!
    try {
        if (auto inf = halo::deflate_replay::inflate(raw.subspan(*hdr_end), 128U * 1024U)) {
            return sniff_fastq_prefix(inf->bytes) || sniff_fasta_prefix(inf->bytes);
        }
    } catch (...) {
        return false;
    }
    // Single-member gzip > 128 KiB inflated: do a lightweight bounded RFC 1951 prefix decode of the first 8 KiB.
    struct PrefixBits {
        View s;
        std::size_t bitpos = 0;
        bool ok = true;
        std::uint32_t get(unsigned n) noexcept {
            if (!ok || n > 16U || bitpos + n > s.size() * 8U) { ok = false; return 0; }
            std::uint32_t v = 0;
            for (unsigned i = 0; i < n; ++i, ++bitpos) {
                v |= static_cast<std::uint32_t>((s[bitpos >> 3U] >> (bitpos & 7U)) & 1U) << i;
            }
            return v;
        }
        void align() noexcept { bitpos = (bitpos + 7U) & ~std::size_t{7U}; }
    };
    struct PrefixHuff {
        std::array<std::uint16_t, 16> count{};
        std::array<std::uint16_t, 16> first{};
        std::array<std::uint16_t, 16> offs{};
        std::array<std::uint16_t, 288> sym{};
        unsigned max_len = 0;
        bool build(const std::uint8_t* lens, unsigned n) noexcept {
            count.fill(0);
            max_len = 0;
            for (unsigned i = 0; i < n; ++i) {
                if (lens[i] > 15U) return false;
                if (lens[i]) { ++count[lens[i]]; if (lens[i] > max_len) max_len = lens[i]; }
            }
            if (max_len == 0U) return true;
            int rem = 1;
            std::uint16_t code = 0;
            std::uint16_t off = 0;
            for (unsigned l = 1; l <= 15U; ++l) {
                rem = rem * 2 - static_cast<int>(count[l]);
                if (rem < 0) return false;
                first[l] = code;
                offs[l] = off;
                code = static_cast<std::uint16_t>((code + count[l]) << 1U);
                off = static_cast<std::uint16_t>(off + count[l]);
            }
            auto cur = offs;
            for (unsigned i = 0; i < n; ++i) {
                if (lens[i]) sym[cur[lens[i]]++] = static_cast<std::uint16_t>(i);
            }
            return true;
        }
        unsigned decode(PrefixBits& b) const noexcept {
            std::uint32_t code = 0;
            for (unsigned l = 1; l <= max_len; ++l) {
                code = (code << 1U) | b.get(1U);
                if (!b.ok) return 0xFFFFU;
                if (count[l] && code >= first[l] && code - first[l] < count[l]) {
                    return sym[offs[l] + (code - first[l])];
                }
            }
            b.ok = false;
            return 0xFFFFU;
        }
    };
    static constexpr std::array<std::uint16_t, 29> kLenBase{
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    static constexpr std::array<std::uint8_t, 29> kLenExtra{
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    static constexpr std::array<std::uint16_t, 30> kDistBase{
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static constexpr std::array<std::uint8_t, 30> kDistExtra{
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    static constexpr std::array<std::uint8_t, 19> kOrder{
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

    constexpr std::size_t kPeekTarget = 8192U;
    Bytes peek;
    peek.reserve(kPeekTarget);
    PrefixBits bits{raw.subspan(*hdr_end), 0U, true};
    while (bits.ok && peek.size() < kPeekTarget) {
        const unsigned bfinal = bits.get(1U);
        const unsigned btype = bits.get(2U);
        if (!bits.ok) return false;
        if (btype == 0U) {
            bits.align();
            const unsigned len = bits.get(16U);
            const unsigned nlen = bits.get(16U);
            if (!bits.ok || ((len ^ nlen) & 0xFFFFU) != 0xFFFFU) return false;
            const std::size_t bp = bits.bitpos >> 3U;
            if (bp + len > bits.s.size()) return false;
            const std::size_t take = std::min<std::size_t>(len, kPeekTarget - peek.size());
            peek.insert(peek.end(), bits.s.begin() + static_cast<std::ptrdiff_t>(bp),
                        bits.s.begin() + static_cast<std::ptrdiff_t>(bp + take));
            bits.bitpos += static_cast<std::size_t>(len) * 8U;
        } else if (btype == 1U || btype == 2U) {
            PrefixHuff lit, dist;
            std::array<std::uint8_t, 288> ll{};
            std::array<std::uint8_t, 32> dl{};
            if (btype == 1U) {
                for (unsigned i = 0; i < 144U; ++i) ll[i] = 8;
                for (unsigned i = 144; i < 256U; ++i) ll[i] = 9;
                for (unsigned i = 256; i < 280U; ++i) ll[i] = 7;
                for (unsigned i = 280; i < 288U; ++i) ll[i] = 8;
                dl.fill(5);
                if (!lit.build(ll.data(), 288U) || !dist.build(dl.data(), 32U)) return false;
            } else {
                const unsigned hlit = bits.get(5U) + 257U;
                const unsigned hdist = bits.get(5U) + 1U;
                const unsigned hclen = bits.get(4U) + 4U;
                if (!bits.ok || hlit > 286U || hdist > 30U) return false;
                std::array<std::uint8_t, 19> cl{};
                for (unsigned i = 0; i < hclen; ++i) cl[kOrder[i]] = static_cast<std::uint8_t>(bits.get(3U));
                PrefixHuff ch;
                if (!bits.ok || !ch.build(cl.data(), 19U)) return false;
                std::array<std::uint8_t, 320> lens{};
                unsigned idx = 0;
                const unsigned total = hlit + hdist;
                while (idx < total) {
                    const unsigned sym = ch.decode(bits);
                    if (!bits.ok) return false;
                    if (sym < 16U) {
                        lens[idx++] = static_cast<std::uint8_t>(sym);
                    } else if (sym == 16U) {
                        if (idx == 0U) return false;
                        const unsigned rep = bits.get(2U) + 3U;
                        if (!bits.ok || idx + rep > total) return false;
                        const std::uint8_t prev = lens[idx - 1];
                        for (unsigned k = 0; k < rep; ++k) lens[idx++] = prev;
                    } else if (sym == 17U) {
                        const unsigned rep = bits.get(3U) + 3U;
                        if (!bits.ok || idx + rep > total) return false;
                        for (unsigned k = 0; k < rep; ++k) lens[idx++] = 0;
                    } else if (sym == 18U) {
                        const unsigned rep = bits.get(7U) + 11U;
                        if (!bits.ok || idx + rep > total) return false;
                        for (unsigned k = 0; k < rep; ++k) lens[idx++] = 0;
                    } else {
                        return false;
                    }
                }
                if (!lit.build(lens.data(), hlit) || !dist.build(lens.data() + hlit, hdist)) return false;
            }
            while (bits.ok && peek.size() < kPeekTarget) {
                const unsigned sym = lit.decode(bits);
                if (!bits.ok) return false;
                if (sym < 256U) {
                    peek.push_back(static_cast<std::uint8_t>(sym));
                } else if (sym == 256U) {
                    break;
                } else if (sym <= 285U) {
                    const unsigned lc = sym - 257U;
                    const unsigned mlen = kLenBase[lc] + bits.get(kLenExtra[lc]);
                    const unsigned dc = dist.decode(bits);
                    if (!bits.ok || dc >= 30U) return false;
                    const unsigned mdist = kDistBase[dc] + bits.get(kDistExtra[dc]);
                    if (!bits.ok || mdist == 0U || mdist > peek.size()) return false;
                    for (unsigned k = 0; k < mlen && peek.size() < kPeekTarget; ++k) {
                        peek.push_back(peek[peek.size() - mdist]);
                    }
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }
        if (bfinal) break;
    }
    return sniff_fastq_prefix(peek) || sniff_fasta_prefix(peek);
}

// --- Stream A: Tokenized Header Column Encoder / Decoder --------------------

struct HeaderTemplate {
    std::vector<std::string> pieces;  // size = num_cols + 1
    std::string key;
};

void tokenize_header(
    std::string_view hdr,
    std::vector<std::string>& pieces_out,
    std::vector<std::uint64_t>& ints_out
) {
    pieces_out.clear();
    ints_out.clear();
    std::size_t i = 0;
    std::size_t text_start = 0;
    while (i < hdr.size()) {
        if (hdr[i] >= '0' && hdr[i] <= '9') {
            const std::size_t dstart = i;
            while (i < hdr.size() && hdr[i] >= '0' && hdr[i] <= '9') ++i;
            const std::size_t dlen = i - dstart;
            // Pure-integer column token: 1..18 digits, no leading zeros (unless single "0"),
            // and cap columns per template to kMaxColsPerTemplate.
            if (dlen >= 1U && dlen <= 18U && (dlen == 1U || hdr[dstart] != '0') &&
                ints_out.size() < kMaxColsPerTemplate) {
                std::uint64_t val = 0;
                for (std::size_t k = dstart; k < i; ++k) {
                    val = val * 10ULL + static_cast<std::uint64_t>(hdr[k] - '0');
                }
                pieces_out.emplace_back(hdr.substr(text_start, dstart - text_start));
                ints_out.push_back(val);
                text_start = i;
            }
        } else {
            ++i;
        }
    }
    pieces_out.emplace_back(hdr.substr(text_start));
}

std::string template_key_from_pieces(const std::vector<std::string>& pieces) {
    std::string key;
    for (const auto& p : pieces) {
        key.append(p);
        key.push_back('\x1F');
    }
    return key;
}

Bytes bitpack_u64(const std::vector<std::uint64_t>& vals, std::uint64_t min_v, unsigned bw) {
    if (bw == 0U || vals.empty()) return {};
    const std::size_t total_bits = vals.size() * static_cast<std::size_t>(bw);
    Bytes out((total_bits + 7U) / 8U, 0U);
    std::size_t bitpos = 0;
    for (const std::uint64_t raw_v : vals) {
        std::uint64_t v = raw_v - min_v;
        unsigned rem = bw;
        while (rem > 0U) {
            const std::size_t byte_idx = bitpos >> 3U;
            const unsigned bit_off = static_cast<unsigned>(bitpos & 7U);
            const unsigned take = std::min<unsigned>(rem, 8U - bit_off);
            const std::uint8_t mask = static_cast<std::uint8_t>((1U << take) - 1U);
            out[byte_idx] |= static_cast<std::uint8_t>((v & mask) << bit_off);
            v >>= take;
            bitpos += take;
            rem -= take;
        }
    }
    return out;
}

std::vector<std::uint64_t> bitunpack_u64(View packed, std::size_t count, std::uint64_t min_v, unsigned bw) {
    std::vector<std::uint64_t> out(count, min_v);
    if (bw == 0U || count == 0U) return out;
    need(bw <= 64U, "invalid bitpack width");
    const std::size_t need_bytes = (count * static_cast<std::size_t>(bw) + 7U) / 8U;
    need(packed.size() == need_bytes, "bitpack byte size mismatch");
    std::size_t bitpos = 0;
    for (std::size_t idx = 0; idx < count; ++idx) {
        std::uint64_t v = 0;
        unsigned shift = 0;
        unsigned rem = bw;
        while (rem > 0U) {
            const std::size_t byte_idx = bitpos >> 3U;
            const unsigned bit_off = static_cast<unsigned>(bitpos & 7U);
            const unsigned take = std::min<unsigned>(rem, 8U - bit_off);
            const std::uint64_t mask = (1ULL << take) - 1ULL;
            v |= ((static_cast<std::uint64_t>(packed[byte_idx]) >> bit_off) & mask) << shift;
            shift += take;
            bitpos += take;
            rem -= take;
        }
        out[idx] = min_v + v;
    }
    return out;
}

// Column modes:
//   0 = constant (varint v0)
//   1 = linear stride (varint v0, varint zigzag(stride))
//   2 = min-shifted bitpacked (varint min_v, u8 bw, raw bitpacked bytes)
//   3 = min-shifted LE byte-width + blob (varint min_v, u8 bytes_per_val [1|2|4|8], blob)
//   4 = delta-zigzag varints + blob (varint v0, blob)
void encode_int_column(Bytes& out, const std::vector<std::uint64_t>& col) {
    if (col.empty()) {
        put_u8(out, 0);
        put_varint(out, 0);
        return;
    }
    std::uint64_t min_v = col[0], max_v = col[0];
    bool is_const = true;
    bool is_linear = (col.size() >= 2U);
    const std::int64_t stride = col.size() >= 2U
        ? static_cast<std::int64_t>(col[1] - col[0])
        : 0;
    for (std::size_t i = 1; i < col.size(); ++i) {
        const std::uint64_t v = col[i];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        if (v != col[0]) is_const = false;
        if (is_linear && static_cast<std::int64_t>(v - col[i - 1]) != stride) is_linear = false;
    }
    if (is_const) {
        put_u8(out, 0);
        put_varint(out, col[0]);
        return;
    }
    if (is_linear) {
        put_u8(out, 1);
        put_varint(out, col[0]);
        put_varint(out, zigzag_enc(stride));
        return;
    }
    const std::uint64_t range = max_v - min_v;
    const unsigned bw = static_cast<unsigned>(std::bit_width(range));

    // Candidate 2: min-shifted bitpack (exact minimal bits, zero decompression work)
    Bytes cand2;
    put_u8(cand2, 2);
    put_varint(cand2, min_v);
    put_u8(cand2, static_cast<std::uint8_t>(bw));
    Bytes bp = bitpack_u64(col, min_v, bw);
    put_varint(cand2, bp.size());
    cand2.insert(cand2.end(), bp.begin(), bp.end());

    // Candidate 3: min-shifted byte-width + zstd (crushes clustered tile numbers)
    Bytes cand3;
    const std::uint8_t width_bytes = (range <= 0xFFULL) ? 1U
                                   : (range <= 0xFFFFULL) ? 2U
                                   : (range <= 0xFFFFFFFFULL) ? 4U
                                   : 8U;
    Bytes raw3;
    raw3.reserve(col.size() * width_bytes);
    for (const std::uint64_t v : col) {
        const std::uint64_t d = v - min_v;
        for (std::uint8_t b = 0; b < width_bytes; ++b) {
            raw3.push_back(static_cast<std::uint8_t>((d >> (8U * b)) & 0xFFU));
        }
    }
    put_u8(cand3, 3);
    put_varint(cand3, min_v);
    put_u8(cand3, width_bytes);
    write_blob(cand3, raw3);

    // Candidate 4: delta-zigzag varints + zstd (crushes smooth/sorted coords)
    Bytes cand4;
    Bytes raw4;
    raw4.reserve(col.size() * 2U);
    for (std::size_t i = 1; i < col.size(); ++i) {
        const std::int64_t d = static_cast<std::int64_t>(col[i] - col[i - 1]);
        put_varint(raw4, zigzag_enc(d));
    }
    put_u8(cand4, 4);
    put_varint(cand4, col[0]);
    write_blob(cand4, raw4);

    const Bytes* best = &cand2;
    if (cand3.size() < best->size()) best = &cand3;
    if (cand4.size() < best->size()) best = &cand4;
    out.insert(out.end(), best->begin(), best->end());
}

std::vector<std::uint64_t> decode_int_column(Reader& r, std::size_t count) {
    const std::uint8_t mode = r.u8();
    if (count == 0U) {
        need(mode == 0U, "non-zero mode for empty column");
        (void)r.varint();
        return {};
    }
    if (mode == 0U) {
        const std::uint64_t v0 = r.varint();
        return std::vector<std::uint64_t>(count, v0);
    }
    if (mode == 1U) {
        const std::uint64_t v0 = r.varint();
        const std::int64_t stride = zigzag_dec(r.varint());
        std::vector<std::uint64_t> out(count);
        std::uint64_t cur = v0;
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = cur;
            cur = static_cast<std::uint64_t>(static_cast<std::int64_t>(cur) + stride);
        }
        return out;
    }
    if (mode == 2U) {
        const std::uint64_t min_v = r.varint();
        const unsigned bw = r.u8();
        need(bw <= 64U, "invalid column bitpack width");
        const std::size_t nbytes = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        const View packed = r.take(nbytes);
        return bitunpack_u64(packed, count, min_v, bw);
    }
    if (mode == 3U) {
        const std::uint64_t min_v = r.varint();
        const std::uint8_t width_bytes = r.u8();
        need(width_bytes == 1U || width_bytes == 2U || width_bytes == 4U || width_bytes == 8U,
             "invalid column byte width");
        need(count <= kMaxRawBytes / width_bytes, "column byte size overflow");
        const Bytes raw = read_blob(r, count * width_bytes);
        need(raw.size() == count * width_bytes, "column byte length mismatch");
        std::vector<std::uint64_t> out(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::uint64_t d = 0;
            for (std::uint8_t b = 0; b < width_bytes; ++b) {
                d |= static_cast<std::uint64_t>(raw[i * width_bytes + b]) << (8U * b);
            }
            out[i] = min_v + d;
        }
        return out;
    }
    if (mode == 4U) {
        const std::uint64_t v0 = r.varint();
        const Bytes raw = read_blob(r, count * 10U);
        std::vector<std::uint64_t> out(count);
        out[0] = v0;
        Reader dr{raw, 0U};
        for (std::size_t i = 1; i < count; ++i) {
            const std::int64_t d = zigzag_dec(dr.varint());
            out[i] = static_cast<std::uint64_t>(static_cast<std::int64_t>(out[i - 1]) + d);
        }
        dr.finish();
        return out;
    }
    fail("unknown header column mode");
}

Bytes encode_headers(const std::vector<std::string_view>& headers) {
    const std::size_t n = headers.size();
    // Fallback raw candidate: newline-separated headers compressed with zstd.
    Bytes raw_joined;
    std::size_t total_hdr_bytes = 0;
    for (const auto h : headers) total_hdr_bytes += h.size() + 1U;
    raw_joined.reserve(total_hdr_bytes);
    for (const auto h : headers) {
        raw_joined.insert(raw_joined.end(), h.begin(), h.end());
        raw_joined.push_back('\n');
    }
    Bytes fallback;
    put_u8(fallback, 0);  // header mode 0 = plain zstd blob
    write_blob(fallback, raw_joined);

    // Structured tokenized column candidate (mode 1)
    std::vector<HeaderTemplate> templates;
    std::unordered_map<std::string, std::uint8_t> key_to_id;
    Bytes tids(n, 0U);
    std::vector<std::vector<std::vector<std::uint64_t>>> tmpl_cols;
    Bytes escapes;
    std::size_t num_escapes = 0;

    std::vector<std::string> pieces;
    std::vector<std::uint64_t> ints;
    for (std::size_t i = 0; i < n; ++i) {
        tokenize_header(headers[i], pieces, ints);
        const std::string key = template_key_from_pieces(pieces);
        auto it = key_to_id.find(key);
        if (it != key_to_id.end()) {
            const std::uint8_t tid = it->second;
            tids[i] = tid;
            auto& cols = tmpl_cols[tid];
            for (std::size_t c = 0; c < ints.size(); ++c) cols[c].push_back(ints[c]);
        } else if (templates.size() < kMaxTemplates) {
            const std::uint8_t tid = static_cast<std::uint8_t>(templates.size());
            key_to_id.emplace(key, tid);
            HeaderTemplate ht;
            ht.pieces = pieces;
            ht.key = key;
            templates.push_back(std::move(ht));
            tmpl_cols.emplace_back(ints.size());
            tids[i] = tid;
            auto& cols = tmpl_cols[tid];
            for (std::size_t c = 0; c < ints.size(); ++c) cols[c].push_back(ints[c]);
        } else {
            tids[i] = 255U;
            put_varint(escapes, headers[i].size());
            escapes.insert(escapes.end(), headers[i].begin(), headers[i].end());
            ++num_escapes;
        }
    }

    Bytes structured;
    put_u8(structured, 1);  // header mode 1 = tokenized template + integer columns
    put_varint(structured, templates.size());
    Bytes tmpl_dict;
    for (const auto& t : templates) {
        put_varint(tmpl_dict, t.pieces.size());
        for (const auto& p : t.pieces) {
            put_varint(tmpl_dict, p.size());
            tmpl_dict.insert(tmpl_dict.end(), p.begin(), p.end());
        }
    }
    write_blob(structured, tmpl_dict);

    const bool single_template = (templates.size() == 1U && num_escapes == 0U);
    put_u8(structured, single_template ? 1U : 0U);
    if (!single_template) write_blob(structured, tids);
    put_varint(structured, num_escapes);
    if (num_escapes > 0U) write_blob(structured, escapes);

    for (std::size_t t = 0; t < templates.size(); ++t) {
        const std::size_t num_cols = tmpl_cols[t].size();
        const std::size_t tcount = (num_cols > 0U) ? tmpl_cols[t][0].size() : 0U;
        put_varint(structured, tcount);
        for (std::size_t c = 0; c < num_cols; ++c) {
            encode_int_column(structured, tmpl_cols[t][c]);
        }
    }

    return (structured.size() < fallback.size()) ? structured : fallback;
}

std::vector<std::string> decode_headers(Reader& r, std::size_t n) {
    const std::uint8_t mode = r.u8();
    std::vector<std::string> out;
    out.reserve(n);
    if (mode == 0U) {
        const Bytes joined = read_blob(r, kMaxRawBytes);
        std::size_t pos = 0;
        for (std::size_t i = 0; i < n; ++i) {
            need(pos < joined.size(), "truncated fallback header list");
            const void* nl = std::memchr(joined.data() + pos, '\n', joined.size() - pos);
            need(nl != nullptr, "missing newline in fallback header list");
            const std::size_t end = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl) - joined.data());
            out.emplace_back(reinterpret_cast<const char*>(joined.data() + pos), end - pos);
            pos = end + 1U;
        }
        need(pos == joined.size(), "trailing bytes in fallback header list");
        return out;
    }
    need(mode == 1U, "unknown header mode");
    const std::size_t num_templates = static_cast<std::size_t>(r.varint(kMaxTemplates));
    const Bytes tmpl_dict = read_blob(r, 16U * 1024U * 1024U);
    Reader tr{tmpl_dict, 0U};
    std::vector<std::vector<std::string>> templates(num_templates);
    for (std::size_t t = 0; t < num_templates; ++t) {
        const std::size_t np = static_cast<std::size_t>(tr.varint(kMaxColsPerTemplate + 1U));
        need(np >= 1U, "empty template");
        templates[t].resize(np);
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t plen = static_cast<std::size_t>(tr.varint(1024U * 1024U));
            const View pv = tr.take(plen);
            templates[t][p].assign(reinterpret_cast<const char*>(pv.data()), pv.size());
        }
    }
    tr.finish();

    const std::uint8_t single_template = r.u8();
    need(single_template <= 1U, "invalid single_template flag");
    Bytes tids;
    if (single_template) {
        need(num_templates == 1U, "single_template requires 1 template");
        tids.assign(n, 0U);
    } else {
        tids = read_blob(r, n);
        need(tids.size() == n, "template id array length mismatch");
    }
    const std::size_t num_escapes = static_cast<std::size_t>(r.varint(n));
    Bytes escapes;
    if (num_escapes > 0U) escapes = read_blob(r, kMaxRawBytes);

    std::vector<std::size_t> expected_counts(num_templates, 0U);
    std::size_t seen_escapes = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (tids[i] == 255U) {
            ++seen_escapes;
        } else {
            need(tids[i] < num_templates, "template id out of range");
            ++expected_counts[tids[i]];
        }
    }
    need(seen_escapes == num_escapes, "header escape count mismatch");

    std::vector<std::vector<std::vector<std::uint64_t>>> tmpl_cols(num_templates);
    for (std::size_t t = 0; t < num_templates; ++t) {
        const std::size_t num_cols = templates[t].size() - 1U;
        const std::size_t tcount = static_cast<std::size_t>(r.varint(n));
        if (num_cols > 0U) {
            need(tcount == expected_counts[t], "template column count mismatch");
        } else {
            need(tcount == 0U, "non-zero count for zero-column template");
        }
        tmpl_cols[t].resize(num_cols);
        for (std::size_t c = 0; c < num_cols; ++c) {
            tmpl_cols[t][c] = decode_int_column(r, tcount);
        }
    }

    std::vector<std::size_t> tmpl_cursor(num_templates, 0U);
    Reader er{escapes, 0U};
    char numbuf[32];
    for (std::size_t i = 0; i < n; ++i) {
        if (tids[i] == 255U) {
            const std::size_t hlen = static_cast<std::size_t>(er.varint(1024U * 1024U));
            const View hv = er.take(hlen);
            out.emplace_back(reinterpret_cast<const char*>(hv.data()), hv.size());
        } else {
            const std::uint8_t tid = tids[i];
            const std::size_t row = tmpl_cursor[tid]++;
            const auto& pieces = templates[tid];
            const auto& cols = tmpl_cols[tid];
            std::string h;
            h.reserve(64U);
            for (std::size_t c = 0; c < cols.size(); ++c) {
                h.append(pieces[c]);
                auto [ptr, ec] = std::to_chars(numbuf, numbuf + sizeof(numbuf), cols[c][row]);
                need(ec == std::errc{}, "to_chars failed");
                h.append(numbuf, static_cast<std::size_t>(ptr - numbuf));
            }
            h.append(pieces.back());
            out.push_back(std::move(h));
        }
    }
    er.finish();
    return out;
}

// --- Pure-Integer Adaptive 12-bit 4-Way Interleaved rANS Engine -------------

struct AdaptiveModel {
    std::uint32_t alpha = 0;
    std::uint32_t num_ctx = 0;
    std::vector<std::uint16_t> freq;   // num_ctx * alpha
    std::vector<std::uint16_t> total;  // num_ctx
    std::vector<std::uint16_t> hits;   // num_ctx
    std::vector<std::uint16_t> step;   // num_ctx (rebuild cadence: 1,2,4,8,16,32,64)
    std::vector<std::uint16_t> cdf;    // num_ctx * (alpha + 1)

    void init(std::uint32_t a, std::uint32_t nc) {
        alpha = a;
        num_ctx = nc;
        freq.assign(static_cast<std::size_t>(nc) * a, 1U);
        total.assign(nc, static_cast<std::uint16_t>(a));
        hits.assign(nc, 0U);
        step.assign(nc, 1U);
        cdf.resize(static_cast<std::size_t>(nc) * (a + 1U));
        for (std::uint32_t c = 0; c < nc; ++c) rebuild_cdf(c);
    }

    inline void rebuild_cdf(std::uint32_t c) noexcept {
        const std::uint16_t* f = &freq[static_cast<std::size_t>(c) * alpha];
        std::uint16_t* cd = &cdf[static_cast<std::size_t>(c) * (alpha + 1U)];
        const std::uint32_t tot = total[c];
        const std::uint32_t avail = kRansScale - alpha;
        std::uint32_t sum = 0;
        std::uint32_t max_s = 0;
        std::uint16_t max_f = 0;
        std::array<std::uint16_t, 128> scaled{};
        for (std::uint32_t s = 0; s < alpha; ++s) {
            const std::uint16_t fs = f[s];
            if (fs > max_f) { max_f = fs; max_s = s; }
            const std::uint16_t sc = static_cast<std::uint16_t>(
                1U + static_cast<std::uint32_t>((static_cast<std::uint64_t>(fs) * avail) / tot));
            scaled[s] = sc;
            sum += sc;
        }
        scaled[max_s] = static_cast<std::uint16_t>(scaled[max_s] + (kRansScale - sum));
        std::uint16_t acc = 0;
        cd[0] = 0;
        for (std::uint32_t s = 0; s < alpha; ++s) {
            acc = static_cast<std::uint16_t>(acc + scaled[s]);
            cd[s + 1U] = acc;
        }
    }

    inline void update(std::uint32_t c, std::uint32_t sym) noexcept {
        std::uint16_t* f = &freq[static_cast<std::size_t>(c) * alpha];
        f[sym] = static_cast<std::uint16_t>(f[sym] + 2U);
        std::uint16_t tot = static_cast<std::uint16_t>(total[c] + 2U);
        if (tot >= 4096U) {
            std::uint16_t new_tot = 0;
            for (std::uint32_t s = 0; s < alpha; ++s) {
                f[s] = static_cast<std::uint16_t>((f[s] + 1U) >> 1U);
                new_tot = static_cast<std::uint16_t>(new_tot + f[s]);
            }
            tot = new_tot;
        }
        total[c] = tot;
        const std::uint16_t h = static_cast<std::uint16_t>(hits[c] + 1U);
        if (h >= step[c]) {
            hits[c] = 0U;
            if (step[c] < 64U) step[c] = static_cast<std::uint16_t>(step[c] << 1U);
            rebuild_cdf(c);
        } else {
            hits[c] = h;
        }
    }

    inline const std::uint16_t* cdf_of(std::uint32_t c) const noexcept {
        return &cdf[static_cast<std::size_t>(c) * (alpha + 1U)];
    }
};

struct RansInterval {
    std::uint16_t lo;
    std::uint16_t freq;
};

Bytes rans4_encode_intervals(const std::vector<RansInterval>& ivs) {
    std::array<std::uint32_t, 4> st{kRansL, kRansL, kRansL, kRansL};
    Bytes rev;
    rev.reserve(ivs.size() / 2U + 32U);
    for (std::size_t i = ivs.size(); i-- > 0;) {
        const std::size_t lane = i & 3U;
        const std::uint32_t lo = ivs[i].lo;
        const std::uint32_t fr = ivs[i].freq;
        std::uint32_t x = st[lane];
        const std::uint32_t x_max = ((kRansL >> kRansBits) << 8U) * fr;
        while (x >= x_max) {
            rev.push_back(static_cast<std::uint8_t>(x & 0xFFU));
            x >>= 8U;
        }
        st[lane] = ((x / fr) << kRansBits) + (x % fr) + lo;
    }
    Bytes out;
    out.reserve(16U + rev.size());
    for (std::size_t lane = 0; lane < 4U; ++lane) put_u32_le(out, st[lane]);
    for (auto it = rev.rbegin(); it != rev.rend(); ++it) out.push_back(*it);
    return out;
}

struct Rans4Decoder {
    View data;
    std::size_t pos = 0;
    std::array<std::uint32_t, 4> st{};

    explicit Rans4Decoder(View payload) : data(payload) {
        need(data.size() >= 16U, "truncated rANS4 header");
        for (std::size_t lane = 0; lane < 4U; ++lane) {
            std::uint32_t v = 0;
            for (int b = 0; b < 4; ++b) {
                v |= static_cast<std::uint32_t>(data[lane * 4U + static_cast<std::size_t>(b)]) << (8 * b);
            }
            need(v >= kRansL, "invalid rANS4 initial state");
            st[lane] = v;
        }
        pos = 16U;
    }

    inline std::uint32_t decode_sym(std::size_t lane, const std::uint16_t* cd, std::uint32_t alpha,
                                    std::uint32_t hint) noexcept {
        const std::uint32_t x = st[lane];
        const std::uint32_t slot = x & (kRansScale - 1U);
        std::uint32_t sym = 0;
        if (hint < alpha && slot >= cd[hint] && slot < cd[hint + 1U]) {
            sym = hint;
        } else if (alpha == 4U) {
            sym = static_cast<std::uint32_t>(slot >= cd[1]) +
                  static_cast<std::uint32_t>(slot >= cd[2]) +
                  static_cast<std::uint32_t>(slot >= cd[3]);
        } else if (alpha <= 8U) {
            while (sym + 1U < alpha && slot >= cd[sym + 1U]) ++sym;
        } else {
            std::uint32_t lo = 0, hi = alpha;
            while (lo + 1U < hi) {
                const std::uint32_t mid = (lo + hi) >> 1U;
                if (cd[mid] <= slot) lo = mid; else hi = mid;
            }
            sym = lo;
        }
        const std::uint32_t c_lo = cd[sym];
        const std::uint32_t fr = static_cast<std::uint32_t>(cd[sym + 1U] - c_lo);
        std::uint32_t nx = fr * (x >> kRansBits) + (slot - c_lo);
        while (nx < kRansL && pos < data.size()) {
            nx = (nx << 8U) | data[pos++];
        }
        st[lane] = nx;
        return sym;
    }

    void finish() const {
        need(pos == data.size(), "unused rANS4 bytes");
        for (std::size_t lane = 0; lane < 4U; ++lane) {
            need(st[lane] == kRansL, "rANS4 final state mismatch");
        }
    }
};

// --- Order-5 / Order-6 Markov 2-bit DNA rANS (for literal bases & FASTA) ----

Bytes encode_dna_markov_rans(View bases_0123, unsigned order) {
    const std::size_t n = bases_0123.size();
    const std::uint32_t ctx_mask = (1U << (2U * order)) - 1U;
    const std::uint32_t num_ctx = 1U << (2U * order);
    const std::size_t num_blocks = (n + kDnaRansBlockBases - 1U) / kDnaRansBlockBases;

    std::vector<Bytes> block_payloads(num_blocks);
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workers = std::min<std::size_t>(num_blocks, hw);

    auto worker_fn = [&](std::size_t tid) {
        AdaptiveModel model;
        std::vector<RansInterval> ivs;
        for (std::size_t b = tid; b < num_blocks; b += workers) {
            const std::size_t start = b * kDnaRansBlockBases;
            const std::size_t blen = std::min<std::size_t>(kDnaRansBlockBases, n - start);
            model.init(4U, num_ctx);
            ivs.resize(blen);
            std::uint32_t ctx = 0;
            for (std::size_t i = 0; i < blen; ++i) {
                const std::uint32_t sym = bases_0123[start + i] & 3U;
                const std::uint16_t* cd = model.cdf_of(ctx);
                ivs[i] = {cd[sym], static_cast<std::uint16_t>(cd[sym + 1U] - cd[sym])};
                model.update(ctx, sym);
                ctx = ((ctx << 2U) | sym) & ctx_mask;
            }
            block_payloads[b] = rans4_encode_intervals(ivs);
        }
    };

    if (workers <= 1U) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(worker_fn, t);
        for (auto& th : threads) th.join();
    }

    Bytes out;
    put_u8(out, static_cast<std::uint8_t>(order));
    put_varint(out, num_blocks);
    for (const auto& bp : block_payloads) {
        put_varint(out, bp.size());
        out.insert(out.end(), bp.begin(), bp.end());
    }
    return out;
}

Bytes decode_dna_markov_rans(Reader& r, std::size_t n) {
    const unsigned order = r.u8();
    need(order >= 1U && order <= 7U, "invalid DNA Markov order");
    const std::uint32_t ctx_mask = (1U << (2U * order)) - 1U;
    const std::uint32_t num_ctx = 1U << (2U * order);
    const std::size_t expected_blocks = (n + kDnaRansBlockBases - 1U) / kDnaRansBlockBases;
    const std::size_t num_blocks = static_cast<std::size_t>(r.varint(expected_blocks));
    need(num_blocks == expected_blocks, "DNA Markov block count mismatch");

    std::vector<View> block_views(num_blocks);
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t bsz = static_cast<std::size_t>(r.varint(kDnaRansBlockBases * 2U + 1024U));
        block_views[b] = r.take(bsz);
    }

    Bytes out(n);
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workers = std::min<std::size_t>(num_blocks, hw);
    std::vector<std::string> errors(workers);

    auto worker_fn = [&](std::size_t tid) {
        try {
            AdaptiveModel model;
            for (std::size_t b = tid; b < num_blocks; b += workers) {
                const std::size_t start = b * kDnaRansBlockBases;
                const std::size_t blen = std::min<std::size_t>(kDnaRansBlockBases, n - start);
                model.init(4U, num_ctx);
                Rans4Decoder dec(block_views[b]);
                std::uint32_t ctx = 0;
                for (std::size_t i = 0; i < blen; ++i) {
                    const std::uint16_t* cd = model.cdf_of(ctx);
                    const std::uint32_t sym = dec.decode_sym(i & 3U, cd, 4U, 4U);
                    out[start + i] = static_cast<std::uint8_t>(sym);
                    model.update(ctx, sym);
                    ctx = ((ctx << 2U) | sym) & ctx_mask;
                }
                dec.finish();
            }
        } catch (const std::exception& e) {
            errors[tid] = e.what();
        }
    };

    if (workers <= 1U) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(worker_fn, t);
        for (auto& th : threads) th.join();
    }
    for (const auto& err : errors) {
        if (!err.empty()) throw std::runtime_error(err);
    }
    return out;
}

Bytes pack_2bit(View bases_0123) {
    const std::size_t n = bases_0123.size();
    Bytes out((n + 3U) / 4U, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        out[i >> 2U] |= static_cast<std::uint8_t>((bases_0123[i] & 3U) << ((i & 3U) * 2U));
    }
    return out;
}

Bytes unpack_2bit(View packed, std::size_t n) {
    need(packed.size() == (n + 3U) / 4U, "2-bit DNA length mismatch");
    Bytes out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::uint8_t>((packed[i >> 2U] >> ((i & 3U) * 2U)) & 3U);
    }
    return out;
}

// Encodes a 0..3 base stream choosing the smallest of:
//   0 = raw 2-bit packed (exact 2.00 bits/base)
//   1 = zstd over 2-bit packed
//   2 = zstd over 1-byte-per-base (catches base-aligned repeats)
//   3 = adaptive order-5/6 Markov 2-bit rANS
void write_base_stream(Bytes& out, View bases_0123, unsigned markov_order = 5U) {
    const std::size_t n = bases_0123.size();
    put_varint(out, n);
    if (n == 0U) return;

    Bytes packed = pack_2bit(bases_0123);
    std::uint8_t best_mode = 0U;
    Bytes best_payload = packed;

    Bytes z2 = zstd_smart_compress(packed);
    if (!z2.empty() && z2.size() < best_payload.size()) {
        best_mode = 1U;
        best_payload = std::move(z2);
    }

    Bytes z1 = zstd_smart_compress(bases_0123);
    if (!z1.empty() && z1.size() < best_payload.size()) {
        best_mode = 2U;
        best_payload = std::move(z1);
    }

    if (n >= 256U) {
        Bytes mr = encode_dna_markov_rans(bases_0123, markov_order);
        if (mr.size() < best_payload.size()) {
            best_mode = 3U;
            best_payload = std::move(mr);
        }
    }

    put_u8(out, best_mode);
    if (best_mode != 0U) put_varint(out, best_payload.size());
    out.insert(out.end(), best_payload.begin(), best_payload.end());
}

Bytes read_base_stream(Reader& r, std::size_t max_bases) {
    const std::size_t n = static_cast<std::size_t>(r.varint(max_bases));
    if (n == 0U) return {};
    const std::uint8_t mode = r.u8();
    if (mode == 0U) {
        const View packed = r.take((n + 3U) / 4U);
        return unpack_2bit(packed, n);
    }
    if (mode == 1U) {
        const std::size_t csz = static_cast<std::size_t>(r.varint(n + 1024U));
        const View comp = r.take(csz);
        halo::zstd::DecodeOptions dopts;
        dopts.max_output = (n + 3U) / 4U;
        const Bytes packed = halo::zstd::decompress(comp, dopts);
        return unpack_2bit(packed, n);
    }
    if (mode == 2U) {
        const std::size_t csz = static_cast<std::size_t>(r.varint(n + 1024U));
        const View comp = r.take(csz);
        halo::zstd::DecodeOptions dopts;
        dopts.max_output = n;
        Bytes bases = halo::zstd::decompress(comp, dopts);
        need(bases.size() == n, "zstd base stream length mismatch");
        for (const auto b : bases) need(b < 4U, "invalid base value in zstd base stream");
        return bases;
    }
    if (mode == 3U) {
        const std::size_t csz = static_cast<std::size_t>(r.varint(n * 2U + 65536U));
        const View comp = r.take(csz);
        Reader mr{comp, 0U};
        Bytes bases = decode_dna_markov_rans(mr, n);
        mr.finish();
        return bases;
    }
    fail("unknown base stream mode");
}

// --- Stream B: Open-Closed Syncmer Clustering + Overlap-Delta DNA Codec -----

struct SyncmerAnchor {
    std::uint64_t h1 = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t h2 = std::numeric_limits<std::uint64_t>::max();
    std::uint32_t read_id = 0;
    std::uint16_t pos1 = 0;
    std::uint16_t pos2 = 0;
    std::uint8_t strand1 = 0;
    std::uint8_t strand2 = 0;
};

// Extracts the two smallest-hashed canonical Open-Closed Syncmers from a 2-bit DNA read.
// Reuses halo::sketch::mix64 and Open-Closed Syncmer selection (k=19,s=7,t=6 or k=13,s=5,t=4).
SyncmerAnchor extract_dna_open_closed_syncmers(const std::uint8_t* seq, std::size_t len, std::uint32_t read_id) noexcept {
    SyncmerAnchor out;
    out.read_id = read_id;

    // Choose k/s/t based on read length; short reads reuse exact halo::sketch::kSyncmerK/S/T.
    std::size_t k = 19U, s = 7U, t = 6U;
    if (len < 24U) {
        k = halo::sketch::kSyncmerK;  // 13
        s = halo::sketch::kSyncmerS;  // 5
        t = halo::sketch::kSyncmerT;  // 4
    }
    if (len < k) return out;

    const std::size_t w = k - s + 1U;
    const std::size_t num_smers = len - s + 1U;
    const std::size_t num_kmers = len - k + 1U;
    const std::uint64_t smask = (1ULL << (2U * s)) - 1ULL;
    const std::uint64_t kmask = (1ULL << (2U * k)) - 1ULL;
    const unsigned kshift = static_cast<unsigned>(2U * (k - 1U));
    const unsigned sshift = static_cast<unsigned>(2U * (s - 1U));

    // Stack buffer for reads <= 512 bp (covers all Illumina short reads with zero heap allocs).
    std::array<std::uint64_t, 520> sh_stack{};
    std::vector<std::uint64_t> sh_heap;
    std::uint64_t* sh = sh_stack.data();
    if (num_smers > sh_stack.size()) {
        sh_heap.resize(num_smers);
        sh = sh_heap.data();
    }

    // Compute canonical s-mer hashes so syncmer positions are strand-symmetric!
    std::uint64_t sfwd = 0, src = 0;
    for (std::size_t i = 0; i < len; ++i) {
        const std::uint64_t b = seq[i] & 3U;
        sfwd = ((sfwd << 2U) | b) & smask;
        src = (src >> 2U) | ((3ULL ^ b) << sshift);
        if (i + 1U >= s) {
            const std::uint64_t can = (sfwd <= src) ? sfwd : src;
            sh[i + 1U - s] = halo::sketch::mix64(can ^ 0x517cc1b727220a95ULL);
        }
    }

    auto consider = [&](std::size_t p, std::uint64_t kfwd, std::uint64_t krc) noexcept {
        const std::uint8_t strand = (krc < kfwd) ? 1U : 0U;
        const std::uint64_t canon = strand ? krc : kfwd;
        const std::uint64_t kh = halo::sketch::mix64(canon ^ 0xa0761d6478bd642fULL);
        const std::uint16_t oriented_pos = static_cast<std::uint16_t>(
            strand ? (len - k - p) : p);
        if (kh < out.h1) {
            if (out.h1 != kh) {
                out.h2 = out.h1;
                out.pos2 = out.pos1;
                out.strand2 = out.strand1;
            }
            out.h1 = kh;
            out.pos1 = oriented_pos;
            out.strand1 = strand;
        } else if (kh > out.h1 && kh < out.h2) {
            out.h2 = kh;
            out.pos2 = oriented_pos;
            out.strand2 = strand;
        }
    };

    // Rolling canonical k-mer + Open-Closed Syncmer window scan.
    std::uint64_t kfwd = 0, krc = 0;
    std::size_t since_sync = w;  // allow closed-syncmer fallback if gap >= w
    for (std::size_t i = 0; i < len; ++i) {
        const std::uint64_t b = seq[i] & 3U;
        kfwd = ((kfwd << 2U) | b) & kmask;
        krc = (krc >> 2U) | ((3ULL ^ b) << kshift);
        if (i + 1U < k) continue;
        const std::size_t p = i + 1U - k;
        // Find minimum s-mer index in [p, p + w - 1]
        std::uint64_t min_h = sh[p];
        std::size_t min_idx = 0;
        for (std::size_t j = 1; j < w; ++j) {
            if (sh[p + j] < min_h) {
                min_h = sh[p + j];
                min_idx = j;
            }
        }
        const bool is_open = (min_idx == t);
        const bool is_closed_fallback = (since_sync >= w) && (min_idx == 0U || min_idx == w - 1U);
        if (is_open || is_closed_fallback) {
            consider(p, kfwd, krc);
            since_sync = 0;
        } else {
            ++since_sync;
        }
    }
    // Fallback for tiny/degenerate reads with no syncmer: hash first k-mer.
    if (out.h1 == std::numeric_limits<std::uint64_t>::max() && num_kmers > 0U) {
        kfwd = 0; krc = 0;
        for (std::size_t i = 0; i < k; ++i) {
            const std::uint64_t b = seq[i] & 3U;
            kfwd = (kfwd << 2U) | b;
            krc = (krc >> 2U) | ((3ULL ^ b) << kshift);
        }
        consider(0U, kfwd, krc);
    }
    return out;
}

// Bitplane storage for ultra-fast shifted 64-base-at-a-time Hamming mismatch counting.
struct ReadPlanes {
    std::uint32_t len = 0;
    std::uint32_t word_offset = 0;  // index into lo_words / hi_words
};

inline std::uint64_t extract_u64_unaligned(const std::uint64_t* words, std::uint32_t bit_off, std::uint32_t total_words) noexcept {
    const std::uint32_t w = bit_off >> 6U;
    const unsigned sh = bit_off & 63U;
    std::uint64_t lo = words[w] >> sh;
    if (sh != 0U && w + 1U < total_words) {
        lo |= words[w + 1U] << (64U - sh);
    }
    return lo;
}

inline std::uint32_t count_mismatches_shifted(
    const std::uint64_t* cur_lo, const std::uint64_t* cur_hi, std::uint32_t cur_words, std::uint32_t c0,
    const std::uint64_t* ref_lo, const std::uint64_t* ref_hi, std::uint32_t ref_words, std::uint32_t r0,
    std::uint32_t ov, std::uint32_t max_mm
) noexcept {
    std::uint32_t mm = 0;
    std::uint32_t pos = 0;
    while (pos < ov) {
        const std::uint32_t rem = ov - pos;
        const std::uint64_t mask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
        const std::uint64_t clo = extract_u64_unaligned(cur_lo, c0 + pos, cur_words);
        const std::uint64_t chi = extract_u64_unaligned(cur_hi, c0 + pos, cur_words);
        const std::uint64_t rlo = extract_u64_unaligned(ref_lo, r0 + pos, ref_words);
        const std::uint64_t rhi = extract_u64_unaligned(ref_hi, r0 + pos, ref_words);
        const std::uint64_t diff = ((clo ^ rlo) | (chi ^ rhi)) & mask;
        mm += static_cast<std::uint32_t>(std::popcount(diff));
        if (mm > max_mm) return mm;
        pos += 64U;
    }
    return mm;
}

struct DnaEncoded {
    Bytes payload;
    std::uint64_t perm_bytes = 0;
    std::uint64_t matched_reads = 0;
    bool reordered = false;
};

struct RollingSlot {
    std::uint32_t j_idx = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t kmer30 = 0;
    std::uint16_t pos = 0;
};

inline std::uint32_t read_kmer15(const std::uint8_t* seq, std::size_t pos) noexcept {
    std::uint32_t k = 0;
    for (std::size_t i = 0; i < 15U; ++i) k = (k << 2U) | (seq[pos + i] & 3U);
    return k;
}

// Encodes DNA reads in a chosen order (either syncmer-clustered or original order).
DnaEncoded encode_dna_ordered(
    const Bytes& all_bases,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens,
    const std::vector<SyncmerAnchor>& order,
    bool reordered,
    bool external_perm = false
) {
    const std::size_t n = read_lens.size();
    // Build oriented read planes in a compact flat buffer.
    std::vector<ReadPlanes> planes(n);
    std::size_t total_words = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const std::uint32_t len = read_lens[order[j].read_id];
        planes[j] = {len, static_cast<std::uint32_t>(total_words)};
        total_words += (len + 63U) / 64U;
    }
    std::vector<std::uint64_t> lo_words(total_words, 0ULL);
    std::vector<std::uint64_t> hi_words(total_words, 0ULL);

    // Sub-streams
    Bytes match_flags((n + 7U) / 8U, 0U);
    Bytes strand_bits((n + 7U) / 8U, 0U);
    Bytes ref_deltas;
    Bytes shifts_varint;
    Bytes mm_counts;
    Bytes mm_pos_deltas;
    Bytes mm_diffs;
    Bytes lit_bases;
    lit_bases.reserve(all_bases.size() / 2U + 64U);

    constexpr std::size_t kTableBits = 18U;
    constexpr std::size_t kTableSize = 1U << kTableBits;
    constexpr std::uint32_t kTableMask = static_cast<std::uint32_t>(kTableSize - 1U);
    std::vector<RollingSlot> rtable(kTableSize);
    const bool allow_dynamic_rc = !reordered || external_perm;

    // Scratch buffer for current oriented read (avoids per-read heap allocations).
    Bytes cur_seq;
    cur_seq.reserve(512U);
    Bytes rc_seq;
    rc_seq.reserve(512U);
    std::vector<std::uint64_t> tmp_rc_lo;
    std::vector<std::uint64_t> tmp_rc_hi;

    std::uint64_t matched_reads = 0;
    bool any_strand_rc = false;

    for (std::size_t j = 0; j < n; ++j) {
        const auto& a = order[j];
        const std::uint32_t rid = a.read_id;
        const std::uint32_t len = read_lens[rid];
        const std::uint8_t* orig = all_bases.data() + read_offsets[rid];
        bool is_rc = reordered && !external_perm && (a.strand1 != 0U);

        cur_seq.resize(len);
        if (!is_rc) {
            std::memcpy(cur_seq.data(), orig, len);
        } else {
            for (std::uint32_t i = 0; i < len; ++i) {
                cur_seq[i] = static_cast<std::uint8_t>(3U ^ orig[len - 1U - i]);
            }
        }

        // Pack bitplanes for read j
        const std::uint32_t woff = planes[j].word_offset;
        const std::uint32_t cur_words = (len + 63U) / 64U;
        for (std::uint32_t i = 0; i < len; ++i) {
            const std::uint64_t bit = 1ULL << (i & 63U);
            if (cur_seq[i] & 1U) lo_words[woff + (i >> 6U)] |= bit;
            if (cur_seq[i] & 2U) hi_words[woff + (i >> 6U)] |= bit;
        }

        // Find best overlap predecessor within last kDnaLookback reads.
        bool found = false;
        bool best_use_rc = false;
        std::uint32_t best_ref_delta = 1;
        std::int32_t best_shift = 0;
        std::uint32_t best_mm = 0;
        std::uint32_t best_cost = 2U * len;  // standalone cost in bits

        auto eval_cand_planes = [&](
            const std::uint64_t* clo_p, const std::uint64_t* chi_p, bool cand_rc,
            std::uint32_t ref_j, std::int32_t shift
        ) noexcept {
            const std::uint32_t rlen = planes[ref_j].len;
            if (shift <= -static_cast<std::int32_t>(len) + 16 || shift >= static_cast<std::int32_t>(rlen) - 16) return;
            const std::uint32_t c0 = (shift < 0) ? static_cast<std::uint32_t>(-shift) : 0U;
            const std::uint32_t r0 = (shift > 0) ? static_cast<std::uint32_t>(shift) : 0U;
            const std::uint32_t ov = std::min<std::uint32_t>(len - c0, rlen - r0);
            if (ov < 16U) return;
            const std::uint32_t new_bases = len - ov;
            const std::uint32_t ref_delta = static_cast<std::uint32_t>(j - ref_j);
            const std::uint32_t base_overhead = 10U + (ref_delta > 1U ? 6U : 0U);
            const std::uint32_t fixed_cost = base_overhead + 2U * new_bases;
            if (fixed_cost >= best_cost) return;
            const std::uint32_t max_mm = std::min<std::uint32_t>(255U, (best_cost - fixed_cost - 1U) / 9U);
            const std::uint32_t rwoff = planes[ref_j].word_offset;
            const std::uint32_t rwords = (rlen + 63U) / 64U;
            const std::uint32_t mm = count_mismatches_shifted(
                clo_p, chi_p, cur_words, c0,
                &lo_words[rwoff], &hi_words[rwoff], rwords, r0,
                ov, max_mm);
            if (mm <= max_mm) {
                const std::uint32_t cost = fixed_cost + mm * 9U;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_ref_delta = ref_delta;
                    best_shift = shift;
                    best_mm = mm;
                    best_use_rc = cand_rc;
                    found = true;
                }
            }
        };

        if (j > 0U && len >= 20U) {
            // Fast path 1: immediately previous read
            if (reordered && a.h1 == order[j - 1U].h1 && a.h1 != std::numeric_limits<std::uint64_t>::max()) {
                const std::int32_t ashift = static_cast<std::int32_t>(order[j - 1U].pos1) - static_cast<std::int32_t>(a.pos1);
                eval_cand_planes(&lo_words[woff], &hi_words[woff], false, static_cast<std::uint32_t>(j - 1U), ashift);
            } else {
                eval_cand_planes(&lo_words[woff], &hi_words[woff], false, static_cast<std::uint32_t>(j - 1U), 0);
            }

            const bool fast_hit = found && best_ref_delta == 1U && best_mm <= 1U &&
                                  best_shift >= 0 && best_shift <= 8;
            if (!fast_hit) {
                if (j >= 2U && reordered && a.h1 == order[j - 2U].h1 &&
                    a.h1 != std::numeric_limits<std::uint64_t>::max()) {
                    const std::int32_t ashift = static_cast<std::int32_t>(order[j - 2U].pos1) - static_cast<std::int32_t>(a.pos1);
                    eval_cand_planes(&lo_words[woff], &hi_words[woff], false, static_cast<std::uint32_t>(j - 2U), ashift);
                }
                // Probe 6 15-mers in rolling recent-read table to bridge SNPs/bucket boundaries/shifts.
                if (len >= 15U) {
                    const std::uint32_t max_p = len - 15U;
                    const std::array<std::uint32_t, 6> probes{
                        0U,
                        max_p / 5U,
                        (2U * max_p) / 5U,
                        (3U * max_p) / 5U,
                        (4U * max_p) / 5U,
                        max_p
                    };
                    for (const std::uint32_t ppos : probes) {
                        const std::uint32_t k30 = read_kmer15(cur_seq.data(), ppos);
                        const std::uint32_t slot = static_cast<std::uint32_t>(halo::sketch::mix64(k30)) & kTableMask;
                        const auto& hit = rtable[slot];
                        if (hit.kmer30 == k30 && hit.j_idx < j && (j - hit.j_idx) <= kDnaLookback) {
                            const std::int32_t cshift = static_cast<std::int32_t>(hit.pos) - static_cast<std::int32_t>(ppos);
                            eval_cand_planes(&lo_words[woff], &hi_words[woff], false, hit.j_idx, cshift);
                        }
                    }
                    // When in original order (coordinate-sorted FASTQ), also test RC orientation against recent reads!
                    if (allow_dynamic_rc && !(found && best_mm == 0U && best_shift >= -4 && best_shift <= 4)) {
                        rc_seq.resize(len);
                        for (std::uint32_t i = 0; i < len; ++i) {
                            rc_seq[i] = static_cast<std::uint8_t>(3U ^ cur_seq[len - 1U - i]);
                        }
                        bool rc_planes_built = false;
                        for (const std::uint32_t ppos : probes) {
                            const std::uint32_t k30 = read_kmer15(rc_seq.data(), ppos);
                            const std::uint32_t slot = static_cast<std::uint32_t>(halo::sketch::mix64(k30)) & kTableMask;
                            const auto& hit = rtable[slot];
                            if (hit.kmer30 == k30 && hit.j_idx < j && (j - hit.j_idx) <= kDnaLookback) {
                                if (!rc_planes_built) {
                                    tmp_rc_lo.assign(cur_words, 0ULL);
                                    tmp_rc_hi.assign(cur_words, 0ULL);
                                    for (std::uint32_t i = 0; i < len; ++i) {
                                        const std::uint64_t bit = 1ULL << (i & 63U);
                                        if (rc_seq[i] & 1U) tmp_rc_lo[i >> 6U] |= bit;
                                        if (rc_seq[i] & 2U) tmp_rc_hi[i >> 6U] |= bit;
                                    }
                                    rc_planes_built = true;
                                }
                                const std::int32_t cshift = static_cast<std::int32_t>(hit.pos) - static_cast<std::int32_t>(ppos);
                                eval_cand_planes(tmp_rc_lo.data(), tmp_rc_hi.data(), true, hit.j_idx, cshift);
                            }
                        }
                    }
                }
            }
        }

        if (found && best_use_rc) {
            is_rc = true;
            cur_seq.swap(rc_seq);
            std::memcpy(&lo_words[woff], tmp_rc_lo.data(), cur_words * sizeof(std::uint64_t));
            std::memcpy(&hi_words[woff], tmp_rc_hi.data(), cur_words * sizeof(std::uint64_t));
        }
        if (is_rc) {
            strand_bits[j >> 3U] |= static_cast<std::uint8_t>(1U << (j & 7U));
            any_strand_rc = true;
        }

        if (found && best_cost + 4U < 2U * len) {
            ++matched_reads;
            match_flags[j >> 3U] |= static_cast<std::uint8_t>(1U << (j & 7U));
            ref_deltas.push_back(static_cast<std::uint8_t>(best_ref_delta - 1U));
            put_varint(shifts_varint, zigzag_enc(best_shift));
            mm_counts.push_back(static_cast<std::uint8_t>(best_mm));

            // Reconstruct oriented ref read for exact mismatch extraction
            const std::uint32_t ref_j = static_cast<std::uint32_t>(j - best_ref_delta);
            const std::uint32_t rlen = planes[ref_j].len;
            const std::uint32_t rrid = order[ref_j].read_id;
            const std::uint8_t* rorig = all_bases.data() + read_offsets[rrid];
            const bool ref_rc = ((strand_bits[ref_j >> 3U] >> (ref_j & 7U)) & 1U) != 0U;

            const std::uint32_t c0 = (best_shift < 0) ? static_cast<std::uint32_t>(-best_shift) : 0U;
            const std::uint32_t r0 = (best_shift > 0) ? static_cast<std::uint32_t>(best_shift) : 0U;
            const std::uint32_t ov = std::min<std::uint32_t>(len - c0, rlen - r0);

            // Prefix literals (before overlap)
            for (std::uint32_t i = 0; i < c0; ++i) lit_bases.push_back(cur_seq[i]);
            // Overlap mismatches
            if (best_mm > 0U) {
                std::uint32_t prev_p = 0;
                std::uint32_t emitted = 0;
                for (std::uint32_t k = 0; k < ov; ++k) {
                    const std::uint8_t rb = ref_rc
                        ? static_cast<std::uint8_t>(3U ^ rorig[rlen - 1U - (r0 + k)])
                        : rorig[r0 + k];
                    const std::uint8_t cb = cur_seq[c0 + k];
                    if (cb != rb) {
                        put_varint(mm_pos_deltas, static_cast<std::uint64_t>(k - prev_p));
                        prev_p = k;
                        mm_diffs.push_back(static_cast<std::uint8_t>(cb ^ rb));  // in {1,2,3}
                        ++emitted;
                    }
                }
                need(emitted == best_mm, "internal mismatch count divergence");
            }
            // Suffix literals (after overlap)
            for (std::uint32_t i = c0 + ov; i < len; ++i) lit_bases.push_back(cur_seq[i]);
        } else {
            // Standalone literal read
            lit_bases.insert(lit_bases.end(), cur_seq.begin(), cur_seq.end());
        }

        // Insert 6 15-mers of read j into rolling table for future reads
        if (len >= 15U) {
            const std::uint32_t max_p = len - 15U;
            const std::array<std::uint32_t, 6> ins{
                0U,
                max_p / 5U,
                (2U * max_p) / 5U,
                (3U * max_p) / 5U,
                (4U * max_p) / 5U,
                max_p
            };
            for (const std::uint32_t ppos : ins) {
                const std::uint32_t k30 = read_kmer15(cur_seq.data(), ppos);
                const std::uint32_t slot = static_cast<std::uint32_t>(halo::sketch::mix64(k30)) & kTableMask;
                rtable[slot] = {static_cast<std::uint32_t>(j), k30, static_cast<std::uint16_t>(ppos)};
            }
        }
    }

    DnaEncoded res;
    res.matched_reads = matched_reads;
    res.reordered = reordered;

    Bytes& out = res.payload;
    const std::uint8_t dna_flags = static_cast<std::uint8_t>(
        ((reordered && !external_perm) ? 1U : 0U) |
        (any_strand_rc ? 2U : 0U) |
        (external_perm ? 4U : 0U));
    put_u8(out, dna_flags);
    if (any_strand_rc) write_blob(out, strand_bits);
    if (reordered && !external_perm) {
        // Encode exact permutation perm[j] = order[j].read_id (smallest of bitpack vs delta-zstd)
        const std::size_t perm_start = out.size();
        std::vector<std::uint64_t> perm_vals(n);
        for (std::size_t j = 0; j < n; ++j) perm_vals[j] = order[j].read_id;
        encode_int_column(out, perm_vals);
        res.perm_bytes = out.size() - perm_start;
    }
    write_blob(out, match_flags);
    write_blob(out, ref_deltas);
    write_blob(out, shifts_varint);
    write_blob(out, mm_counts);
    write_blob(out, mm_pos_deltas);
    write_blob(out, mm_diffs);
    write_base_stream(out, lit_bases, 5U);
    return res;
}

// Compute syncmer-clustered read ordering with 2-pass singleton rescue.
std::vector<SyncmerAnchor> build_syncmer_order(
    const Bytes& all_bases,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens
) {
    const std::size_t n = read_lens.size();
    std::vector<SyncmerAnchor> anchors(n);

    // Parallel syncmer extraction (deterministic per-read)
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workers = (n >= 4096U) ? std::min<std::size_t>(hw, 8U) : 1U;
    auto extract_fn = [&](std::size_t tid) {
        const std::size_t chunk = (n + workers - 1U) / workers;
        const std::size_t lo = tid * chunk;
        const std::size_t hi = std::min<std::size_t>(n, lo + chunk);
        for (std::size_t i = lo; i < hi; ++i) {
            anchors[i] = extract_dna_open_closed_syncmers(
                all_bases.data() + read_offsets[i], read_lens[i], static_cast<std::uint32_t>(i));
        }
    };
    if (workers <= 1U) {
        extract_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(extract_fn, t);
        for (auto& th : threads) th.join();
    }

    auto cmp = [](const SyncmerAnchor& a, const SyncmerAnchor& b) noexcept {
        if (a.h1 != b.h1) return a.h1 < b.h1;
        if (a.pos1 != b.pos1) return a.pos1 > b.pos1;  // descending anchor_pos => left-to-right genomic order!
        return a.read_id < b.read_id;
    };

    std::sort(anchors.begin(), anchors.end(), cmp);

    // Pass 2: Rescue singletons (e.g. SNP in primary syncmer) into existing multi-read buckets via h2.
    std::vector<std::uint64_t> multi_buckets;
    multi_buckets.reserve(n / 4U + 1U);
    for (std::size_t i = 0; i < n; ) {
        std::size_t j = i + 1U;
        while (j < n && anchors[j].h1 == anchors[i].h1) ++j;
        if (j - i >= 2U && anchors[i].h1 != std::numeric_limits<std::uint64_t>::max()) {
            multi_buckets.push_back(anchors[i].h1);
        }
        i = j;
    }

    bool rescued_any = false;
    if (!multi_buckets.empty()) {
        for (std::size_t i = 0; i < n; ) {
            std::size_t j = i + 1U;
            while (j < n && anchors[j].h1 == anchors[i].h1) ++j;
            if (j - i == 1U && anchors[i].h2 != std::numeric_limits<std::uint64_t>::max()) {
                if (std::binary_search(multi_buckets.begin(), multi_buckets.end(), anchors[i].h2)) {
                    anchors[i].h1 = anchors[i].h2;
                    anchors[i].pos1 = anchors[i].pos2;
                    anchors[i].strand1 = anchors[i].strand2;
                    rescued_any = true;
                }
            }
            i = j;
        }
    }
    if (rescued_any) std::sort(anchors.begin(), anchors.end(), cmp);

    // Pass 3: Greedy Contig Chaining across syncmer buckets!
    // Glue adjacent genomic buckets together by matching 17-mers from the tail read of bucket b
    // into head reads of unvisited buckets (handling both forward and reverse-complement links).
    struct BucketRange {
        std::uint32_t begin = 0;
        std::uint32_t end = 0;
    };
    std::vector<BucketRange> buckets;
    buckets.reserve(n / 4U + 1U);
    for (std::size_t i = 0; i < n; ) {
        std::size_t j = i + 1U;
        while (j < n && anchors[j].h1 == anchors[i].h1) ++j;
        buckets.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
        i = j;
    }

    if (buckets.size() >= 2U && buckets.size() <= 4U * 1024U * 1024U) {
        constexpr std::uint32_t kChainK = 17U;
        constexpr std::uint64_t kChainMask = (1ULL << (2U * kChainK)) - 1ULL;

        auto extract_kmer17 = [&](const SyncmerAnchor& a, std::uint32_t pos, bool want_rc,
                                  std::uint64_t& out_k) -> bool {
            const std::uint32_t rid = a.read_id;
            const std::uint32_t len = read_lens[rid];
            if (len < kChainK || pos + kChainK > len) return false;
            const std::uint8_t* orig = all_bases.data() + read_offsets[rid];
            const bool eff_rc = (a.strand1 != 0U) ^ want_rc;
            std::uint64_t k = 0;
            if (!eff_rc) {
                for (std::uint32_t i = 0; i < kChainK; ++i) k = (k << 2U) | (orig[pos + i] & 3U);
            } else {
                for (std::uint32_t i = 0; i < kChainK; ++i) k = (k << 2U) | (3U ^ (orig[len - 1U - (pos + i)] & 3U));
            }
            out_k = k;
            return true;
        };

        // Compact open-addressed hash table: head kmer17 -> (bucket_idx, is_flipped)
        std::size_t hcap = 1024U;
        while (hcap < buckets.size() * 8U) hcap <<= 1U;
        const std::size_t hmask = hcap - 1U;
        struct ChainSlot {
            std::uint64_t kmer = std::numeric_limits<std::uint64_t>::max();
            std::uint32_t bucket_and_flip = 0;  // (bucket << 1) | flip
        };
        std::vector<ChainSlot> htab(hcap);
        auto h_insert = [&](std::uint64_t kmer, std::uint32_t bidx, std::uint32_t flip) noexcept {
            std::size_t slot = static_cast<std::size_t>(halo::sketch::mix64(kmer)) & hmask;
            for (unsigned probe = 0; probe < 8U; ++probe) {
                if (htab[slot].kmer == std::numeric_limits<std::uint64_t>::max()) {
                    htab[slot].kmer = kmer;
                    htab[slot].bucket_and_flip = (bidx << 1U) | flip;
                    return;
                }
                slot = (slot + 1U) & hmask;
            }
        };

        // Index pos=0 and pos=24 of each bucket's head (both forward and RC-flipped head).
        for (std::uint32_t b = 0; b < static_cast<std::uint32_t>(buckets.size()); ++b) {
            const auto& first_a = anchors[buckets[b].begin];
            const auto& last_a = anchors[buckets[b].end - 1U];
            std::uint64_t k = 0;
            if (extract_kmer17(first_a, 0U, false, k)) h_insert(k, b, 0U);
            if (extract_kmer17(first_a, 24U, false, k)) h_insert(k, b, 0U);
            if (extract_kmer17(last_a, 0U, true, k)) h_insert(k, b, 1U);
            if (extract_kmer17(last_a, 24U, true, k)) h_insert(k, b, 1U);
        }

        Bytes visited(buckets.size(), 0U);
        std::vector<SyncmerAnchor> chained;
        chained.reserve(n);
        Bytes tail_seq;
        tail_seq.reserve(512U);

        for (std::uint32_t start_b = 0; start_b < static_cast<std::uint32_t>(buckets.size()); ++start_b) {
            if (visited[start_b]) continue;
            std::uint32_t cur_b = start_b;
            std::uint32_t cur_flip = 0U;
            while (true) {
                visited[cur_b] = 1U;
                const auto br = buckets[cur_b];
                if (cur_flip == 0U) {
                    for (std::uint32_t i = br.begin; i < br.end; ++i) chained.push_back(anchors[i]);
                } else {
                    for (std::uint32_t i = br.end; i-- > br.begin;) {
                        SyncmerAnchor a = anchors[i];
                        const std::uint32_t alen = read_lens[a.read_id];
                        const std::uint32_t ak = (alen < 24U) ? static_cast<std::uint32_t>(halo::sketch::kSyncmerK) : 19U;
                        a.strand1 ^= 1U;
                        if (alen >= ak && a.pos1 <= alen - ak) {
                            a.pos1 = static_cast<std::uint16_t>(alen - ak - a.pos1);
                        }
                        chained.push_back(a);
                    }
                }
                // Rolling 17-mer scan across EVERY offset p=0..tlen-17 of tail_a (smallest shift = max overlap first!)
                const auto& tail_a = chained.back();
                const std::uint32_t tlen = read_lens[tail_a.read_id];
                bool found_next = false;
                if (tlen >= 24U) {
                    const std::uint8_t* orig = all_bases.data() + read_offsets[tail_a.read_id];
                    tail_seq.resize(tlen);
                    if (tail_a.strand1 == 0U) {
                        std::memcpy(tail_seq.data(), orig, tlen);
                    } else {
                        for (std::uint32_t i = 0; i < tlen; ++i) {
                            tail_seq[i] = static_cast<std::uint8_t>(3U ^ orig[tlen - 1U - i]);
                        }
                    }
                    std::uint64_t rk = 0;
                    for (std::uint32_t i = 0; i < tlen; ++i) {
                        rk = ((rk << 2U) | (tail_seq[i] & 3U)) & kChainMask;
                        if (i + 1U < kChainK) continue;
                        std::size_t slot = static_cast<std::size_t>(halo::sketch::mix64(rk)) & hmask;
                        for (unsigned probe = 0; probe < 8U; ++probe) {
                            if (htab[slot].kmer == std::numeric_limits<std::uint64_t>::max()) break;
                            if (htab[slot].kmer == rk) {
                                const std::uint32_t nb = htab[slot].bucket_and_flip >> 1U;
                                if (!visited[nb]) {
                                    cur_b = nb;
                                    cur_flip = htab[slot].bucket_and_flip & 1U;
                                    found_next = true;
                                    break;
                                }
                            }
                            slot = (slot + 1U) & hmask;
                        }
                        if (found_next) break;
                    }
                }
                if (!found_next) break;
            }
        }
        anchors = std::move(chained);
    }
    return anchors;
}

// Fast heuristic check: are adjacent reads in original order already heavily overlapping?
bool original_order_looks_sorted(
    const Bytes& all_bases,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens
) noexcept {
    const std::size_t n = read_lens.size();
    if (n < 16U) return true;
    const std::size_t sample = std::min<std::size_t>(n - 1U, 1024U);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < sample; ++i) {
        const std::uint32_t l0 = read_lens[i];
        const std::uint32_t l1 = read_lens[i + 1U];
        if (l0 < 20U || l1 < 20U) continue;
        const std::uint8_t* s0 = all_bases.data() + read_offsets[i];
        const std::uint8_t* s1 = all_bases.data() + read_offsets[i + 1U];
        const std::uint32_t k_fwd = read_kmer15(s1, l1 / 3U);
        std::uint32_t k_rc = 0;
        for (std::uint32_t q = 0; q < 15U; ++q) {
            k_rc = (k_rc << 2U) | (3U ^ (s1[l1 / 3U + 14U - q] & 3U));
        }
        bool matched = false;
        for (std::uint32_t p = 0; p + 15U <= l0; p += 1U) {
            const std::uint32_t k0 = read_kmer15(s0, p);
            if (k0 == k_fwd || k0 == k_rc) { matched = true; break; }
        }
        if (matched) ++hits;
    }
    return hits * 8U >= sample;  // >= 12.5% adjacent forward/RC overlap
}

DnaEncoded encode_dna_stream(
    const Bytes& all_bases,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens
) {
    const std::size_t n = read_lens.size();
    if (n == 0U) {
        DnaEncoded empty;
        put_u8(empty.payload, 0U);
        for (int i = 0; i < 6; ++i) write_blob(empty.payload, {});
        write_base_stream(empty.payload, {}, 5U);
        return empty;
    }

    auto sync_order = build_syncmer_order(all_bases, read_offsets, read_lens);
    DnaEncoded best = encode_dna_ordered(all_bases, read_offsets, read_lens, sync_order, true);

    // If original order already exhibits overlap (e.g. coordinate-sorted BAM->FASTQ or amplicons),
    // or if syncmer clustering matched very few reads (so permutation overhead hurts),
    // also evaluate original order (zero permutation overhead!) and pick strictly smaller.
    const bool try_orig = (n <= 256U) ||
                          (best.matched_reads * 4U < n) ||
                          original_order_looks_sorted(all_bases, read_offsets, read_lens);
    if (try_orig) {
        std::vector<SyncmerAnchor> orig_order(n);
        for (std::size_t i = 0; i < n; ++i) orig_order[i].read_id = static_cast<std::uint32_t>(i);
        DnaEncoded orig = encode_dna_ordered(all_bases, read_offsets, read_lens, orig_order, false);
        if (orig.payload.size() < best.payload.size()) {
            best = std::move(orig);
        }
    }
    return best;
}

Bytes decode_dna_stream(
    Reader& r,
    std::size_t n,
    std::size_t total_bases,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens,
    const std::vector<std::uint32_t>* external_perm = nullptr
) {
    const std::uint8_t dna_flags = r.u8();
    need((dna_flags & ~7U) == 0U, "invalid DNA flags");
    const bool reordered = (dna_flags & 1U) != 0U;
    const bool has_strand_bits = (dna_flags & 2U) != 0U;
    const bool use_ext_perm = (dna_flags & 4U) != 0U;
    need(!(reordered && use_ext_perm), "conflicting DNA permutation flags");

    Bytes strand_bits;
    std::vector<std::uint64_t> perm;
    if (has_strand_bits) {
        strand_bits = read_blob(r, (n + 7U) / 8U);
        need(strand_bits.size() == (n + 7U) / 8U, "strand_bits length mismatch");
    }
    if (reordered) {
        perm = decode_int_column(r, n);
        // Hostile-input safety: verify perm is an exact bijection on [0..n-1].
        Bytes seen((n + 7U) / 8U, 0U);
        for (std::size_t j = 0; j < n; ++j) {
            need(perm[j] < n, "permutation index out of range");
            const std::size_t id = static_cast<std::size_t>(perm[j]);
            const std::uint8_t bit = static_cast<std::uint8_t>(1U << (id & 7U));
            need((seen[id >> 3U] & bit) == 0U, "duplicate index in permutation");
            seen[id >> 3U] |= bit;
        }
    } else if (use_ext_perm) {
        need(external_perm != nullptr && external_perm->size() == n, "missing or mismatched external mate permutation");
    }

    const Bytes match_flags = read_blob(r, (n + 7U) / 8U);
    need(match_flags.size() == (n + 7U) / 8U, "match_flags length mismatch");
    std::size_t matched_count = 0;
    for (std::size_t j = 0; j < n; ++j) {
        if ((match_flags[j >> 3U] >> (j & 7U)) & 1U) ++matched_count;
    }

    const Bytes ref_deltas = read_blob(r, matched_count);
    need(ref_deltas.size() == matched_count, "ref_deltas length mismatch");
    const Bytes shifts_bytes = read_blob(r, matched_count * 10U);
    const Bytes mm_counts = read_blob(r, matched_count);
    need(mm_counts.size() == matched_count, "mm_counts length mismatch");
    std::size_t total_mm = 0;
    for (const auto c : mm_counts) total_mm += c;
    const Bytes mm_pos_bytes = read_blob(r, total_mm * 10U);
    const Bytes mm_diffs = read_blob(r, total_mm);
    need(mm_diffs.size() == total_mm, "mm_diffs length mismatch");
    const Bytes lit_bases = read_base_stream(r, total_bases);

    // Decode into original read-order buffer using a ring buffer of last kDnaLookback oriented reads.
    // Decode into a separate scratch buffer `cur` before swapping into `ring[j & (kDnaLookback - 1)]`
    // so ref_delta == kDnaLookback never aliases &cur with &ref.
    Bytes out(total_bases, 0U);
    std::array<Bytes, kDnaLookback> ring;
    Bytes cur;
    Reader sr{shifts_bytes, 0U};
    Reader pr{mm_pos_bytes, 0U};
    std::size_t m_idx = 0;
    std::size_t diff_idx = 0;
    std::size_t lit_idx = 0;

    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t rid = use_ext_perm ? static_cast<std::size_t>((*external_perm)[j])
                                             : (reordered ? static_cast<std::size_t>(perm[j]) : j);
        const std::uint32_t len = read_lens[rid];
        const bool is_match = ((match_flags[j >> 3U] >> (j & 7U)) & 1U) != 0U;

        cur.resize(len);

        if (!is_match) {
            need(lit_idx + len <= lit_bases.size(), "truncated literal DNA bases");
            std::memcpy(cur.data(), lit_bases.data() + lit_idx, len);
            lit_idx += len;
        } else {
            const std::size_t ref_delta = static_cast<std::size_t>(ref_deltas[m_idx]) + 1U;
            need(ref_delta <= j && ref_delta <= kDnaLookback, "invalid DNA ref_delta");
            const std::int64_t shift = zigzag_dec(sr.varint());
            const std::uint8_t nm = mm_counts[m_idx];
            ++m_idx;

            const Bytes& ref = ring[(j - ref_delta) & (kDnaLookback - 1U)];
            const std::int64_t rlen = static_cast<std::int64_t>(ref.size());
            const std::int64_t clen = static_cast<std::int64_t>(len);
            need(shift > -clen && shift < rlen, "DNA shift out of bounds");
            const std::uint32_t c0 = (shift < 0) ? static_cast<std::uint32_t>(-shift) : 0U;
            const std::uint32_t r0 = (shift > 0) ? static_cast<std::uint32_t>(shift) : 0U;
            const std::uint32_t ov = std::min<std::uint32_t>(len - c0, static_cast<std::uint32_t>(rlen) - r0);

            // Prefix literals
            need(lit_idx + c0 <= lit_bases.size(), "truncated DNA prefix literals");
            if (c0 > 0U) {
                std::memcpy(cur.data(), lit_bases.data() + lit_idx, c0);
                lit_idx += c0;
            }
            // Overlap copy
            std::memcpy(cur.data() + c0, ref.data() + r0, ov);
            // Apply mismatches
            std::uint64_t prev_p = 0;
            for (std::uint8_t k = 0; k < nm; ++k) {
                const std::uint64_t delta_p = pr.varint(ov);
                const std::uint64_t p = prev_p + delta_p;
                need(p < ov, "DNA mismatch position out of overlap");
                prev_p = p;
                need(diff_idx < mm_diffs.size(), "truncated DNA mismatch diffs");
                const std::uint8_t xv = mm_diffs[diff_idx++];
                need(xv >= 1U && xv <= 3U, "invalid DNA mismatch diff");
                cur[c0 + static_cast<std::size_t>(p)] ^= xv;
            }
            // Suffix literals
            const std::uint32_t suf = len - (c0 + ov);
            need(lit_idx + suf <= lit_bases.size(), "truncated DNA suffix literals");
            if (suf > 0U) {
                std::memcpy(cur.data() + c0 + ov, lit_bases.data() + lit_idx, suf);
                lit_idx += suf;
            }
        }

        // Write back to original read order, reversing complement if strand == 1.
        const bool is_rc = has_strand_bits && (((strand_bits[j >> 3U] >> (j & 7U)) & 1U) != 0U);
        std::uint8_t* dst = out.data() + read_offsets[rid];
        if (!is_rc) {
            std::memcpy(dst, cur.data(), len);
        } else {
            for (std::uint32_t i = 0; i < len; ++i) {
                dst[i] = static_cast<std::uint8_t>(3U ^ cur[len - 1U - i]);
            }
        }
        ring[j & (kDnaLookback - 1U)].swap(cur);
    }

    sr.finish();
    pr.finish();
    need(diff_idx == total_mm, "unused DNA mismatch diffs");
    need(lit_idx == lit_bases.size(), "unused DNA literal bases");
    return out;
}

// --- Stream D: Position x Prev-Quality Adaptive 12-bit rANS Quality Coder ---

inline std::uint32_t qual_pos_bin_small(std::uint32_t pos, std::uint32_t rlen) noexcept {
    if (pos < 4U) return pos;  // 0,1,2,3
    if (rlen <= 12U) return 4U + std::min<std::uint32_t>(3U, pos - 4U);
    return 4U + std::min<std::uint32_t>(3U, static_cast<std::uint32_t>((static_cast<std::uint64_t>(pos) * 4U) / rlen));
}

inline std::uint32_t qual_pos_bin_large(std::uint32_t pos, std::uint32_t rlen) noexcept {
    if (pos < 4U) return pos;
    if (pos < 8U) return 4U;
    if (rlen <= 16U) return 5U;
    return 5U + std::min<std::uint32_t>(2U, static_cast<std::uint32_t>((static_cast<std::uint64_t>(pos) * 3U) / rlen));
}

// Pure-integer quality context computation (supports NovaSeq <=8 bins, HiSeq/MiSeq <=94 bins,
// and Oxford Nanopore / PacBio HiFi homopolymer-conditioned long-read quality coding).
struct QualContextSpec {
    std::uint32_t alpha = 0;
    bool small_alpha = false;
    bool long_read_hp = false;
    std::uint32_t num_ctx = 0;
    std::uint32_t n_ctx = 0;
    std::uint32_t prev_bins = 0;

    void configure(std::uint32_t a, bool lr_hp = false) noexcept {
        alpha = a;
        small_alpha = (a <= 8U);
        long_read_hp = lr_hp && !small_alpha;
        if (small_alpha) {
            // NovaSeq / NextSeq binned qualities (typically A = 4):
            // Context = pos_bin(8) x bad_bin(4) x prev1(A) x prev2(A) + start-of-read + is_N!
            num_ctx = 32U * a * a + 2U;
            n_ctx = num_ctx - 1U;
        } else if (long_read_hp) {
            // ONT / PacBio long reads: condition on homopolymer state (4) x volatility (2) x prev1(<=64) x trend(3)
            prev_bins = std::min<std::uint32_t>(a, 64U);
            num_ctx = 8U * prev_bins * 3U + 2U;
            n_ctx = num_ctx - 1U;
        } else {
            // HiSeq / MiSeq full-spectrum qualities (typically A = 38..42):
            // Keep exact prev1 up to alpha <= 48 so the q[p]==q[p-1] peak is never quantized away!
            prev_bins = std::min<std::uint32_t>(a, 48U);
            num_ctx = 8U * prev_bins * 3U + 2U;
            n_ctx = num_ctx - 1U;
        }
    }

    inline std::uint32_t context_of(
        std::uint32_t pos, std::uint32_t rlen,
        std::uint32_t prev1, std::uint32_t prev2, std::uint32_t bad_count, bool is_n,
        std::uint32_t hp_ctx = 0U
    ) const noexcept {
        if (is_n) return n_ctx;
        if (pos == 0U) return n_ctx - 1U;
        if (small_alpha) {
            const std::uint32_t pb = qual_pos_bin_small(pos, rlen);
            const std::uint32_t bb = (bad_count == 0U) ? 0U : (bad_count == 1U ? 1U : (bad_count <= 3U ? 2U : 3U));
            const std::uint32_t p2 = (pos >= 2U) ? prev2 : prev1;
            return ((pb * 4U + bb) * alpha + prev1) * alpha + p2;
        }
        if (long_read_hp) {
            const std::uint32_t p1b = (alpha <= 64U) ? prev1 : ((prev1 * 64U) / alpha);
            const std::uint32_t diff = (prev1 >= prev2) ? (prev1 - prev2) : (prev2 - prev1);
            const std::uint32_t vol = (pos >= 2U && diff >= 4U) ? 1U : 0U;
            const std::uint32_t trend = (pos < 2U) ? 1U : (prev1 < prev2 ? 0U : (prev1 == prev2 ? 1U : 2U));
            const std::uint32_t bucket = (hp_ctx & 3U) * 2U + vol;
            return (bucket * prev_bins + p1b) * 3U + trend;
        }
        const std::uint32_t pb = qual_pos_bin_large(pos, rlen);
        const std::uint32_t p1b = (alpha <= 48U) ? prev1 : ((prev1 * 48U) / alpha);
        const std::uint32_t trend = (pos < 2U) ? 1U : (prev1 < prev2 ? 0U : (prev1 == prev2 ? 1U : 2U));
        return (pb * prev_bins + p1b) * 3U + trend;
    }
};

inline std::uint8_t base_code_2bit(std::uint8_t c, bool is_ascii) noexcept {
    if (!is_ascii) return c & 3U;
    const std::uint8_t u = c & 0xDFU;
    if (u == 'C') return 1U;
    if (u == 'G') return 2U;
    if (u == 'T') return 3U;
    return 0U;
}

struct QualBlockSpan {
    std::size_t read_begin = 0;
    std::size_t read_end = 0;
    std::size_t base_begin = 0;
    std::size_t base_count = 0;
};

std::vector<QualBlockSpan> partition_qual_blocks(
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens
) {
    std::vector<QualBlockSpan> blocks;
    const std::size_t n = read_lens.size();
    std::size_t r = 0;
    while (r < n) {
        const std::size_t rb = r;
        const std::size_t bb = read_offsets[r];
        std::size_t bc = 0;
        while (r < n && (bc == 0U || bc + read_lens[r] <= kQualBlockBases)) {
            bc += read_lens[r];
            ++r;
        }
        blocks.push_back({rb, r, bb, bc});
    }
    return blocks;
}

Bytes encode_qualities(
    const Bytes& raw_quals,
    const Bytes& is_n_flags,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens,
    const Bytes* bases_2bit = nullptr,
    bool long_read_hp = false
) {
    Bytes out;
    // Collect distinct quality symbols
    std::array<std::uint8_t, 256> present{};
    for (const std::uint8_t q : raw_quals) present[q] = 1U;
    std::vector<std::uint8_t> alphabet;
    std::array<std::uint8_t, 256> sym_map{};
    for (std::uint32_t c = 0; c < 256U; ++c) {
        if (present[c]) {
            sym_map[c] = static_cast<std::uint8_t>(alphabet.size());
            alphabet.push_back(static_cast<std::uint8_t>(c));
        }
    }
    need(alphabet.size() <= 127U, "quality alphabet too large");
    put_u8(out, static_cast<std::uint8_t>(alphabet.size()));
    out.insert(out.end(), alphabet.begin(), alphabet.end());
    if (alphabet.size() <= 1U || raw_quals.empty()) {
        return out;  // Constant quality: 0 payload bytes!
    }

    QualContextSpec spec;
    spec.configure(static_cast<std::uint32_t>(alphabet.size()), long_read_hp && bases_2bit != nullptr);

    const auto blocks = partition_qual_blocks(read_offsets, read_lens);
    const std::size_t num_blocks = blocks.size();
    std::vector<Bytes> block_payloads(num_blocks);

    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workers = std::min<std::size_t>(num_blocks, hw);

    auto worker_fn = [&](std::size_t tid) {
        AdaptiveModel model;
        std::vector<RansInterval> ivs;
        for (std::size_t b = tid; b < num_blocks; b += workers) {
            const auto& blk = blocks[b];
            model.init(spec.alpha, spec.num_ctx);
            ivs.resize(blk.base_count);
            std::size_t out_i = 0;
            for (std::size_t r = blk.read_begin; r < blk.read_end; ++r) {
                const std::uint32_t rlen = read_lens[r];
                const std::size_t roff = read_offsets[r];
                std::uint32_t prev1 = 0, prev2 = 0, bad_count = 0;
                const std::uint32_t top_q = spec.alpha - 1U;
                for (std::uint32_t p = 0; p < rlen; ++p) {
                    const std::size_t gidx = roff + p;
                    const bool is_n = !is_n_flags.empty() && ((is_n_flags[gidx >> 3U] >> (gidx & 7U)) & 1U) != 0U;
                    std::uint32_t hp_ctx = 0U;
                    if (spec.long_read_hp) {
                        const std::uint8_t cur_b = base_code_2bit((*bases_2bit)[gidx], false);
                        const bool sp = (p > 0U) && (base_code_2bit((*bases_2bit)[gidx - 1U], false) == cur_b);
                        const bool sn = (p + 1U < rlen) && (base_code_2bit((*bases_2bit)[gidx + 1U], false) == cur_b);
                        hp_ctx = (sp ? 2U : 0U) | (sn ? 1U : 0U);
                    }
                    const std::uint32_t ctx = spec.context_of(p, rlen, prev1, prev2, bad_count, is_n, hp_ctx);
                    const std::uint32_t sym = sym_map[raw_quals[gidx]];
                    const std::uint16_t* cd = model.cdf_of(ctx);
                    ivs[out_i++] = {cd[sym], static_cast<std::uint16_t>(cd[sym + 1U] - cd[sym])};
                    model.update(ctx, sym);
                    if (sym < top_q) ++bad_count;
                    prev2 = prev1;
                    prev1 = sym;
                }
            }
            block_payloads[b] = rans4_encode_intervals(ivs);
        }
    };

    if (workers <= 1U) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(worker_fn, t);
        for (auto& th : threads) th.join();
    }

    put_varint(out, num_blocks);
    for (const auto& bp : block_payloads) {
        put_varint(out, bp.size());
        out.insert(out.end(), bp.begin(), bp.end());
    }
    return out;
}

Bytes decode_qualities(
    Reader& r,
    std::size_t total_bases,
    const Bytes& is_n_flags,
    const std::vector<std::uint32_t>& read_offsets,
    const std::vector<std::uint32_t>& read_lens,
    const Bytes* bases_ascii = nullptr,
    bool long_read_hp = false
) {
    const std::uint8_t alpha_sz = r.u8();
    need(alpha_sz <= 127U, "invalid quality alphabet size");
    const View alpha_view = r.take(alpha_sz);
    for (const auto c : alpha_view) need(is_valid_phred(c), "invalid Phred symbol in alphabet");
    if (total_bases == 0U) return {};
    need(alpha_sz >= 1U, "empty quality alphabet for non-empty bases");
    if (alpha_sz == 1U) {
        return Bytes(total_bases, alpha_view[0]);
    }

    QualContextSpec spec;
    spec.configure(alpha_sz, long_read_hp && bases_ascii != nullptr);

    const auto blocks = partition_qual_blocks(read_offsets, read_lens);
    const std::size_t num_blocks = static_cast<std::size_t>(r.varint(blocks.size()));
    need(num_blocks == blocks.size(), "quality block count mismatch");

    std::vector<View> block_views(num_blocks);
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t bsz = static_cast<std::size_t>(r.varint(blocks[b].base_count * 2U + 1024U));
        block_views[b] = r.take(bsz);
    }

    Bytes out(total_bases);
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t workers = std::min<std::size_t>(num_blocks, hw);
    std::vector<std::string> errors(workers);

    auto worker_fn = [&](std::size_t tid) {
        try {
            AdaptiveModel model;
            for (std::size_t b = tid; b < num_blocks; b += workers) {
                const auto& blk = blocks[b];
                model.init(spec.alpha, spec.num_ctx);
                Rans4Decoder dec(block_views[b]);
                std::size_t sym_i = 0;
                for (std::size_t rr = blk.read_begin; rr < blk.read_end; ++rr) {
                    const std::uint32_t rlen = read_lens[rr];
                    const std::size_t roff = read_offsets[rr];
                    std::uint32_t prev1 = 0, prev2 = 0, bad_count = 0;
                    const std::uint32_t top_q = spec.alpha - 1U;
                    for (std::uint32_t p = 0; p < rlen; ++p) {
                        const std::size_t gidx = roff + p;
                        const bool is_n = !is_n_flags.empty() && ((is_n_flags[gidx >> 3U] >> (gidx & 7U)) & 1U) != 0U;
                        std::uint32_t hp_ctx = 0U;
                        if (spec.long_read_hp) {
                            const std::uint8_t cur_b = base_code_2bit((*bases_ascii)[gidx], true);
                            const bool sp = (p > 0U) && (base_code_2bit((*bases_ascii)[gidx - 1U], true) == cur_b);
                            const bool sn = (p + 1U < rlen) && (base_code_2bit((*bases_ascii)[gidx + 1U], true) == cur_b);
                            hp_ctx = (sp ? 2U : 0U) | (sn ? 1U : 0U);
                        }
                        const std::uint32_t ctx = spec.context_of(p, rlen, prev1, prev2, bad_count, is_n, hp_ctx);
                        const std::uint16_t* cd = model.cdf_of(ctx);
                        const std::uint32_t hint = (p > 0U && !is_n) ? prev1 : spec.alpha;
                        const std::uint32_t sym = dec.decode_sym(sym_i & 3U, cd, spec.alpha, hint);
                        ++sym_i;
                        out[gidx] = alpha_view[sym];
                        model.update(ctx, sym);
                        if (sym < top_q) ++bad_count;
                        prev2 = prev1;
                        prev1 = sym;
                    }
                }
                dec.finish();
            }
        } catch (const std::exception& e) {
            errors[tid] = e.what();
        }
    };

    if (workers <= 1U) {
        worker_fn(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t t = 0; t < workers; ++t) threads.emplace_back(worker_fn, t);
        for (auto& th : threads) th.join();
    }
    for (const auto& err : errors) {
        if (!err.empty()) throw std::runtime_error(err);
    }
    return out;
}

// --- Non-ACGT & Lowercase Mask Helpers --------------------------------------

struct BaseExceptions {
    bool has_lower = false;
    Bytes lower_bits;       // 1 bit per base (only populated if has_lower)
    bool has_non_acgt = false;
    Bytes non_acgt_deltas;  // varint delta of global base index
    Bytes non_acgt_chars;   // exact ASCII char (e.g. 'N', 'n', IUPAC)
    Bytes is_n_bits;        // 1 bit per base for 'N'/'n' (used by quality coder)
};

void write_exceptions(Bytes& out, const BaseExceptions& ex) {
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (ex.has_lower ? 1U : 0U) | (ex.has_non_acgt ? 2U : 0U));
    put_u8(out, flags);
    if (ex.has_lower) write_blob(out, ex.lower_bits);
    if (ex.has_non_acgt) {
        put_varint(out, ex.non_acgt_chars.size());
        write_blob(out, ex.non_acgt_deltas);
        write_blob(out, ex.non_acgt_chars);
    }
}

void apply_exceptions(Reader& r, Bytes& ascii_dna, Bytes& is_n_bits_out, std::size_t total_bases) {
    const std::uint8_t flags = r.u8();
    need((flags & ~3U) == 0U, "invalid DNA exception flags");
    const bool has_lower = (flags & 1U) != 0U;
    const bool has_non_acgt = (flags & 2U) != 0U;

    if (has_lower) {
        const Bytes lbits = read_blob(r, (total_bases + 7U) / 8U);
        need(lbits.size() == (total_bases + 7U) / 8U, "lower_bits length mismatch");
        for (std::size_t i = 0; i < total_bases; ++i) {
            if ((lbits[i >> 3U] >> (i & 7U)) & 1U) {
                ascii_dna[i] = static_cast<std::uint8_t>(ascii_dna[i] + 32U);  // 'A'->'a'
            }
        }
    }
    if (has_non_acgt) {
        const std::size_t count = static_cast<std::size_t>(r.varint(total_bases));
        const Bytes deltas = read_blob(r, count * 10U);
        const Bytes chars = read_blob(r, count);
        need(chars.size() == count, "non_acgt_chars length mismatch");
        is_n_bits_out.assign((total_bases + 7U) / 8U, 0U);
        Reader dr{deltas, 0U};
        std::size_t gidx = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint64_t d = dr.varint(total_bases);
            gidx += static_cast<std::size_t>(d) + (i > 0U ? 1U : 0U);
            need(gidx < total_bases, "non_acgt index out of range");
            const std::uint8_t ch = chars[i];
            ascii_dna[gidx] = ch;
            if (ch == 'N' || ch == 'n') {
                is_n_bits_out[gidx >> 3U] |= static_cast<std::uint8_t>(1U << (gidx & 7U));
            }
        }
        dr.finish();
    }
}

// --- Mode 0 & Mode 4: Plain FASTQ + Paired-End R1->R2 Mate Delta ------------

struct PairedMateDonor {
    std::vector<std::string_view> r1_headers;
    std::vector<std::uint32_t> r1_perm;
};

PairedMateDonor extract_r1_donor(View r1_data, bool build_perm) {
    need(!r1_data.empty() && r1_data.size() <= kMaxRawBytes && r1_data[0] == '@',
         "paired donor R1 must be plain FASTQ");
    PairedMateDonor donor;
    Bytes r1_bases;
    std::vector<std::uint32_t> r1_offsets;
    std::vector<std::uint32_t> r1_lens;
    if (build_perm) r1_bases.reserve(r1_data.size() / 2U);

    std::size_t pos = 0;
    bool crlf = false;
    while (pos < r1_data.size()) {
        LineSpan l1{}, l2{}, l3{}, l4{};
        need(next_line(r1_data, pos, l1), "truncated donor R1 header");
        if (donor.r1_headers.empty()) crlf = l1.crlf;
        need(l1.len >= 2U && r1_data[l1.off] == '@' && l1.has_nl && l1.crlf == crlf, "invalid donor R1 header");
        need(next_line(r1_data, pos, l2) && l2.len >= 1U && l2.has_nl && l2.crlf == crlf, "invalid donor R1 seq");
        need(next_line(r1_data, pos, l3) && l3.len >= 1U && r1_data[l3.off] == '+' && l3.has_nl && l3.crlf == crlf,
             "invalid donor R1 plus");
        need(next_line(r1_data, pos, l4) && l4.len == l2.len, "invalid donor R1 qual");
        if (l4.has_nl) need(l4.crlf == crlf, "mixed CRLF in donor R1");

        donor.r1_headers.emplace_back(reinterpret_cast<const char*>(r1_data.data() + l1.off + 1U), l1.len - 1U);
        if (build_perm) {
            const std::uint32_t rlen = static_cast<std::uint32_t>(l2.len);
            const std::size_t base_start = r1_bases.size();
            r1_offsets.push_back(static_cast<std::uint32_t>(base_start));
            r1_lens.push_back(rlen);
            r1_bases.resize(base_start + rlen);
            for (std::uint32_t i = 0; i < rlen; ++i) {
                const std::uint8_t c = kAcgtCode[r1_data[l2.off + i]];
                r1_bases[base_start + i] = (c < 4U) ? c : 0U;
            }
        }
    }
    if (build_perm && !r1_lens.empty()) {
        auto anchors = build_syncmer_order(r1_bases, r1_offsets, r1_lens);
        donor.r1_perm.resize(anchors.size());
        for (std::size_t j = 0; j < anchors.size(); ++j) donor.r1_perm[j] = anchors[j].read_id;
    }
    return donor;
}

Bytes encode_paired_headers(
    const std::vector<std::string_view>& r2_headers,
    const std::vector<std::string_view>& r1_headers
) {
    const std::size_t n = r2_headers.size();
    need(r1_headers.size() == n, "paired mate read count mismatch");
    Bytes tags(n, 3U);
    Bytes lits;
    for (std::size_t i = 0; i < n; ++i) {
        const std::string_view h1 = r1_headers[i];
        const std::string_view h2 = r2_headers[i];
        if (h1 == h2) {
            tags[i] = 0U;
            continue;
        }
        // Tag 1: ENA/SRA trailing '1' -> '2' (e.g. ".../1" -> ".../2")
        if (h1.size() == h2.size() && h1.size() >= 2U &&
            h1.back() == '1' && h2.back() == '2' &&
            h1.substr(0U, h1.size() - 1U) == h2.substr(0U, h2.size() - 1U)) {
            tags[i] = 1U;
            continue;
        }
        // Tag 2: Illumina Casava 1.8 first " 1:" -> " 2:"
        if (h1.size() == h2.size()) {
            const std::size_t sp = h1.find(" 1:");
            if (sp != std::string_view::npos &&
                h1.substr(0U, sp) == h2.substr(0U, sp) &&
                h2.substr(sp, 3U) == " 2:" &&
                h1.substr(sp + 3U) == h2.substr(sp + 3U)) {
                tags[i] = 2U;
                continue;
            }
        }
        tags[i] = 3U;
        put_varint(lits, h2.size());
        lits.insert(lits.end(), h2.begin(), h2.end());
    }
    Bytes out;
    write_blob(out, tags);
    write_blob(out, lits);
    return out;
}

std::vector<std::string> decode_paired_headers(
    Reader& r,
    std::size_t n,
    const std::vector<std::string_view>& r1_headers
) {
    need(r1_headers.size() == n, "paired donor R1 read count mismatch");
    const Bytes tags = read_blob(r, n);
    need(tags.size() == n, "paired header tags size mismatch");
    const Bytes lits = read_blob(r, kMaxRawBytes);
    Reader lr{lits, 0U};

    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t t = tags[i];
        const std::string_view h1 = r1_headers[i];
        if (t == 0U) {
            out.emplace_back(h1);
        } else if (t == 1U) {
            need(!h1.empty() && h1.back() == '1', "invalid paired header tag 1");
            std::string s(h1);
            s.back() = '2';
            out.push_back(std::move(s));
        } else if (t == 2U) {
            const std::size_t sp = h1.find(" 1:");
            need(sp != std::string_view::npos, "invalid paired header tag 2");
            std::string s(h1);
            s[sp + 1U] = '2';
            out.push_back(std::move(s));
        } else if (t == 3U) {
            const std::size_t slen = static_cast<std::size_t>(lr.varint(kMaxRawBytes));
            const View sv = lr.take(slen);
            out.emplace_back(reinterpret_cast<const char*>(sv.data()), sv.size());
        } else {
            fail("unknown paired header tag");
        }
    }
    lr.finish();
    return out;
}

Bytes encode_fastq(View data, EncodeStats* stats, const PairedMateDonor* mate = nullptr) {
    need(!data.empty() && data.size() <= kMaxRawBytes, "FASTQ size out of bounds");
    need(data[0] == '@', "not FASTQ");

    std::vector<std::string_view> headers;
    std::vector<std::uint32_t> read_offsets;
    std::vector<std::uint32_t> read_lens;
    Bytes all_bases;
    Bytes all_quals;
    BaseExceptions ex;
    Bytes plus_tags;  // 0 = bare "+", 1 = "+" + header_body, 2 = custom literal
    Bytes plus_literals;
    bool has_plus_extra = false;

    all_bases.reserve(data.size() / 2U);
    all_quals.reserve(data.size() / 2U);

    std::size_t pos = 0;
    bool crlf = false;
    bool trailing_nl = true;
    std::size_t prev_non_acgt = 0;
    bool first_non_acgt = true;
    std::uint32_t min_len = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t max_len = 0;

    while (pos < data.size()) {
        LineSpan l1, l2, l3, l4;
        need(next_line(data, pos, l1), "truncated FASTQ header");
        if (headers.empty()) crlf = l1.crlf;
        need(l1.len >= 2U && data[l1.off] == '@' && l1.has_nl && l1.crlf == crlf, "invalid FASTQ header line");

        need(next_line(data, pos, l2) && l2.len >= 1U && l2.has_nl && l2.crlf == crlf, "invalid FASTQ sequence line");
        need(next_line(data, pos, l3) && l3.len >= 1U && data[l3.off] == '+' && l3.has_nl && l3.crlf == crlf,
             "invalid FASTQ plus line");
        need(next_line(data, pos, l4) && l4.len == l2.len, "invalid FASTQ quality line");
        if (l4.has_nl) {
            need(l4.crlf == crlf, "mixed CRLF/LF in FASTQ");
            trailing_nl = true;
        } else {
            need(pos == data.size(), "missing newline before EOF");
            trailing_nl = false;
        }

        const std::string_view hdr(reinterpret_cast<const char*>(data.data() + l1.off + 1U), l1.len - 1U);
        headers.push_back(hdr);

        const std::uint32_t rlen = static_cast<std::uint32_t>(l2.len);
        if (rlen < min_len) min_len = rlen;
        if (rlen > max_len) max_len = rlen;
        const std::size_t base_start = all_bases.size();
        read_offsets.push_back(static_cast<std::uint32_t>(base_start));
        read_lens.push_back(rlen);

        all_bases.resize(base_start + rlen);
        all_quals.resize(base_start + rlen);
        for (std::uint32_t i = 0; i < rlen; ++i) {
            const std::uint8_t b = data[l2.off + i];
            need(kValidFastqBase[b] != 0U, "invalid DNA byte in FASTQ");
            const std::uint8_t q = data[l4.off + i];
            need(is_valid_phred(q), "invalid Phred byte in FASTQ");
            all_quals[base_start + i] = q;

            const std::uint8_t code = kAcgtCode[b];
            if (code < 4U) {
                all_bases[base_start + i] = code;
                if (b >= 'a') {
                    if (!ex.has_lower) {
                        ex.has_lower = true;
                        ex.lower_bits.assign((data.size() / 2U + 7U) / 8U + 16U, 0U);
                    }
                    const std::size_t gidx = base_start + i;
                    if ((gidx >> 3U) >= ex.lower_bits.size()) ex.lower_bits.resize((gidx >> 3U) + 1024U, 0U);
                    ex.lower_bits[gidx >> 3U] |= static_cast<std::uint8_t>(1U << (gidx & 7U));
                }
            } else {
                all_bases[base_start + i] = 0U;
                const std::size_t gidx = base_start + i;
                ex.has_non_acgt = true;
                put_varint(ex.non_acgt_deltas, first_non_acgt ? gidx : (gidx - prev_non_acgt - 1U));
                prev_non_acgt = gidx;
                first_non_acgt = false;
                ex.non_acgt_chars.push_back(b);
                if (b == 'N' || b == 'n') {
                    if ((gidx >> 3U) >= ex.is_n_bits.size()) ex.is_n_bits.resize((gidx >> 3U) + 1024U, 0U);
                    ex.is_n_bits[gidx >> 3U] |= static_cast<std::uint8_t>(1U << (gidx & 7U));
                }
            }
        }

        // Stream C: '+' separator classification
        if (l3.len == 1U) {
            plus_tags.push_back(0U);
        } else {
            has_plus_extra = true;
            const std::string_view pbody(reinterpret_cast<const char*>(data.data() + l3.off + 1U), l3.len - 1U);
            if (pbody == hdr) {
                plus_tags.push_back(1U);
            } else {
                plus_tags.push_back(2U);
                put_varint(plus_literals, pbody.size());
                plus_literals.insert(plus_literals.end(), pbody.begin(), pbody.end());
            }
        }
    }

    const std::size_t num_reads = headers.size();
    const std::size_t total_bases = all_bases.size();
    need(num_reads >= 1U && num_reads <= kMaxRecords, "FASTQ read count out of bounds");
    if (ex.has_lower) ex.lower_bits.resize((total_bases + 7U) / 8U, 0U);
    if (!ex.is_n_bits.empty()) ex.is_n_bits.resize((total_bases + 7U) / 8U, 0U);

    const bool fixed_len = (min_len == max_len);
    const bool long_read_hp = (total_bases / num_reads >= 512U);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (crlf ? 1U : 0U) |
        (trailing_nl ? 2U : 0U) |
        (fixed_len ? 4U : 0U) |
        (has_plus_extra ? 8U : 0U) |
        (long_read_hp ? 16U : 0U));

    Bytes out;
    out.insert(out.end(), {'H', 'F', 'Q', '1'});
    put_u8(out, mate != nullptr ? kModeFastqPaired : kModeFastq);
    put_u8(out, flags);
    put_varint(out, num_reads);
    put_varint(out, total_bases);
    if (fixed_len) {
        put_varint(out, min_len);
    } else {
        std::vector<std::uint64_t> rl64(num_reads);
        for (std::size_t i = 0; i < num_reads; ++i) rl64[i] = read_lens[i];
        encode_int_column(out, rl64);
    }

    // Stream A: Headers (tokenized standalone, or cross-mate delta against R1)
    const std::size_t h_start = out.size();
    const Bytes hdr_blob = mate != nullptr ? encode_paired_headers(headers, mate->r1_headers)
                                           : encode_headers(headers);
    out.insert(out.end(), hdr_blob.begin(), hdr_blob.end());
    const std::size_t h_bytes = out.size() - h_start;

    // Stream C: '+' Separator (1-bit / 2-bit elision)
    const std::size_t p_start = out.size();
    if (has_plus_extra) {
        // Pack 2 bits per read if literals exist, else 1 bit per read!
        const bool has_lit = !plus_literals.empty();
        put_u8(out, has_lit ? 2U : 1U);
        if (!has_lit) {
            Bytes bits((num_reads + 7U) / 8U, 0U);
            for (std::size_t i = 0; i < num_reads; ++i) {
                if (plus_tags[i] == 1U) bits[i >> 3U] |= static_cast<std::uint8_t>(1U << (i & 7U));
            }
            write_blob(out, bits);
        } else {
            write_blob(out, plus_tags);
            write_blob(out, plus_literals);
        }
    }
    const std::size_t p_bytes = out.size() - p_start;

    // Stream B: DNA (2-bit + Syncmer clustering or R1 inherited locus permutation with 0 perm bytes!)
    const std::size_t d_start = out.size();
    DnaEncoded dna;
    if (mate != nullptr && mate->r1_perm.size() == num_reads && num_reads >= 16U) {
        std::vector<SyncmerAnchor> ext_order(num_reads);
        for (std::size_t j = 0; j < num_reads; ++j) ext_order[j].read_id = mate->r1_perm[j];
        DnaEncoded inherited = encode_dna_ordered(all_bases, read_offsets, read_lens, ext_order, true, /*external_perm=*/true);
        // Also compare against independent syncmer order (in case mate insert size is huge/chimeric)
        DnaEncoded own = encode_dna_stream(all_bases, read_offsets, read_lens);
        dna = (inherited.payload.size() <= own.payload.size()) ? std::move(inherited) : std::move(own);
    } else {
        dna = encode_dna_stream(all_bases, read_offsets, read_lens);
    }
    out.insert(out.end(), dna.payload.begin(), dna.payload.end());
    write_exceptions(out, ex);
    const std::size_t d_bytes = out.size() - d_start;

    // Stream D: Phred Qualities (Position x Prev-Quality or ONT Homopolymer-Conditioned adaptive 12-bit rANS)
    const std::size_t q_start = out.size();
    const Bytes qual_blob = encode_qualities(all_quals, ex.is_n_bits, read_offsets, read_lens, &all_bases, long_read_hp);
    out.insert(out.end(), qual_blob.begin(), qual_blob.end());
    const std::size_t q_bytes = out.size() - q_start;

    if (stats) {
        stats->mode = kModeFastq;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        stats->num_records = num_reads;
        stats->total_bases = total_bases;
        stats->header_bytes = h_bytes;
        stats->dna_bytes = d_bytes - dna.perm_bytes;
        stats->perm_bytes = dna.perm_bytes;
        stats->plus_bytes = p_bytes;
        stats->qual_bytes = q_bytes;
        stats->matched_reads = dna.matched_reads;
        stats->reordered = dna.reordered;
    }
    return out;
}

Bytes decode_fastq_body(Reader& r, const PairedMateDonor* mate = nullptr) {
    const std::uint8_t flags = r.u8();
    need((flags & ~0x1FU) == 0U, "invalid FASTQ flags");
    const bool crlf = (flags & 1U) != 0U;
    const bool trailing_nl = (flags & 2U) != 0U;
    const bool fixed_len = (flags & 4U) != 0U;
    const bool has_plus_extra = (flags & 8U) != 0U;
    const bool long_read_hp = (flags & 16U) != 0U;

    const std::size_t num_reads = static_cast<std::size_t>(r.varint(kMaxRecords));
    const std::size_t total_bases = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    need(num_reads >= 1U && total_bases >= num_reads, "invalid FASTQ record/base counts");

    std::vector<std::uint32_t> read_lens(num_reads);
    std::vector<std::uint32_t> read_offsets(num_reads);
    if (fixed_len) {
        const std::uint64_t fl = r.varint(total_bases);
        need(fl >= 1U && fl * num_reads == total_bases, "fixed read length mismatch");
        for (std::size_t i = 0; i < num_reads; ++i) {
            read_lens[i] = static_cast<std::uint32_t>(fl);
            read_offsets[i] = static_cast<std::uint32_t>(i * fl);
        }
    } else {
        const auto rl64 = decode_int_column(r, num_reads);
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < num_reads; ++i) {
            need(rl64[i] >= 1U && rl64[i] <= total_bases - acc, "variable read length overflow");
            read_offsets[i] = static_cast<std::uint32_t>(acc);
            read_lens[i] = static_cast<std::uint32_t>(rl64[i]);
            acc += rl64[i];
        }
        need(acc == total_bases, "variable read length sum mismatch");
    }

    // Stream A: Headers
    const std::vector<std::string> headers = mate != nullptr
        ? decode_paired_headers(r, num_reads, mate->r1_headers)
        : decode_headers(r, num_reads);

    // Stream C: '+' Separator
    Bytes plus_tags;
    Bytes plus_literals;
    if (has_plus_extra) {
        const std::uint8_t pmode = r.u8();
        if (pmode == 1U) {
            const Bytes bits = read_blob(r, (num_reads + 7U) / 8U);
            need(bits.size() == (num_reads + 7U) / 8U, "plus_bits length mismatch");
            plus_tags.resize(num_reads);
            for (std::size_t i = 0; i < num_reads; ++i) {
                plus_tags[i] = static_cast<std::uint8_t>((bits[i >> 3U] >> (i & 7U)) & 1U);
            }
        } else if (pmode == 2U) {
            plus_tags = read_blob(r, num_reads);
            need(plus_tags.size() == num_reads, "plus_tags length mismatch");
            plus_literals = read_blob(r, kMaxRawBytes);
        } else {
            fail("invalid plus mode");
        }
    }

    // Stream B: DNA + N/case mask
    Bytes bases = decode_dna_stream(
        r, num_reads, total_bases, read_offsets, read_lens,
        mate != nullptr ? &mate->r1_perm : nullptr);
    for (std::size_t i = 0; i < total_bases; ++i) {
        bases[i] = static_cast<std::uint8_t>(kCodeToUpper[bases[i] & 3U]);
    }
    Bytes is_n_bits;
    apply_exceptions(r, bases, is_n_bits, total_bases);

    // Stream D: Qualities
    const Bytes quals = decode_qualities(r, total_bases, is_n_bits, read_offsets, read_lens, &bases, long_read_hp);

    // Reassemble byte-exact FASTQ output
    const std::size_t nl_len = crlf ? 2U : 1U;
    std::size_t est_size = total_bases * 2U + num_reads * (2U + 4U * nl_len);
    for (const auto& h : headers) est_size += h.size() + 1U;
    Bytes out;
    out.reserve(std::min<std::size_t>(est_size + 64U, kMaxRawBytes));

    auto push_nl = [&]() {
        if (crlf) out.push_back('\r');
        out.push_back('\n');
    };

    Reader plr{plus_literals, 0U};
    for (std::size_t i = 0; i < num_reads; ++i) {
        out.push_back('@');
        out.insert(out.end(), headers[i].begin(), headers[i].end());
        push_nl();

        const std::size_t off = read_offsets[i];
        const std::size_t len = read_lens[i];
        out.insert(out.end(), bases.begin() + static_cast<std::ptrdiff_t>(off),
                   bases.begin() + static_cast<std::ptrdiff_t>(off + len));
        push_nl();

        out.push_back('+');
        if (has_plus_extra) {
            const std::uint8_t pt = plus_tags[i];
            if (pt == 1U) {
                out.insert(out.end(), headers[i].begin(), headers[i].end());
            } else if (pt == 2U) {
                const std::size_t plen = static_cast<std::size_t>(plr.varint(1024U * 1024U));
                const View pv = plr.take(plen);
                out.insert(out.end(), pv.begin(), pv.end());
            } else {
                need(pt == 0U, "invalid plus tag");
            }
        }
        push_nl();

        out.insert(out.end(), quals.begin() + static_cast<std::ptrdiff_t>(off),
                   quals.begin() + static_cast<std::ptrdiff_t>(off + len));
        if (i + 1U < num_reads || trailing_nl) push_nl();
    }
    if (has_plus_extra && !plus_literals.empty()) plr.finish();
    return out;
}

// --- Mode 1: Plain FASTA Encoder / Decoder ----------------------------------

Bytes encode_fasta(View data, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxRawBytes, "FASTA size out of bounds");
    need(data[0] == '>', "not FASTA");

    std::vector<std::string_view> headers;
    std::vector<std::uint32_t> rec_offsets;
    std::vector<std::uint32_t> rec_lens;
    Bytes all_bases;
    BaseExceptions ex;
    Bytes wrap_stream;

    all_bases.reserve(data.size());

    std::size_t pos = 0;
    bool crlf = false;
    bool trailing_nl = true;
    std::size_t prev_non_acgt = 0;
    bool first_non_acgt = true;
    std::uint32_t max_rec_len = 0;

    LineSpan cur_line;
    need(next_line(data, pos, cur_line), "empty FASTA");
    crlf = cur_line.crlf;
    bool have_line = true;

    while (have_line) {
        need(cur_line.len >= 2U && data[cur_line.off] == '>' && cur_line.has_nl && cur_line.crlf == crlf,
             "invalid FASTA header");
        headers.emplace_back(reinterpret_cast<const char*>(data.data() + cur_line.off + 1U), cur_line.len - 1U);

        const std::size_t base_start = all_bases.size();
        rec_offsets.push_back(static_cast<std::uint32_t>(base_start));

        std::vector<std::uint32_t> line_lens;
        have_line = false;
        while (next_line(data, pos, cur_line)) {
            if (cur_line.len > 0U && data[cur_line.off] == '>') {
                have_line = true;
                break;
            }
            if (cur_line.has_nl) {
                need(cur_line.crlf == crlf, "mixed CRLF/LF in FASTA");
                trailing_nl = true;
            } else {
                need(pos == data.size(), "missing newline before EOF in FASTA");
                trailing_nl = false;
            }
            need(cur_line.len > 0U, "blank line in FASTA");
            line_lens.push_back(static_cast<std::uint32_t>(cur_line.len));
            const std::size_t lstart = all_bases.size();
            all_bases.resize(lstart + cur_line.len);
            for (std::size_t i = 0; i < cur_line.len; ++i) {
                const std::uint8_t b = data[cur_line.off + i];
                need(kValidFastaBase[b] != 0U, "invalid FASTA sequence byte");
                const std::uint8_t code = kAcgtCode[b];
                if (code < 4U) {
                    all_bases[lstart + i] = code;
                    if (b >= 'a') {
                        if (!ex.has_lower) {
                            ex.has_lower = true;
                            ex.lower_bits.assign((data.size() + 7U) / 8U + 16U, 0U);
                        }
                        const std::size_t gidx = lstart + i;
                        if ((gidx >> 3U) >= ex.lower_bits.size()) ex.lower_bits.resize((gidx >> 3U) + 1024U, 0U);
                        ex.lower_bits[gidx >> 3U] |= static_cast<std::uint8_t>(1U << (gidx & 7U));
                    }
                } else {
                    all_bases[lstart + i] = 0U;
                    const std::size_t gidx = lstart + i;
                    ex.has_non_acgt = true;
                    put_varint(ex.non_acgt_deltas, first_non_acgt ? gidx : (gidx - prev_non_acgt - 1U));
                    prev_non_acgt = gidx;
                    first_non_acgt = false;
                    ex.non_acgt_chars.push_back(b);
                }
            }
        }
        need(!line_lens.empty(), "FASTA record with empty sequence");
        const std::uint32_t rlen = static_cast<std::uint32_t>(all_bases.size() - base_start);
        rec_lens.push_back(rlen);
        if (rlen > max_rec_len) max_rec_len = rlen;

        // Check uniform line wrap width (e.g. 60, 70, 80 chars/line)
        bool uniform_wrap = true;
        const std::uint32_t w0 = line_lens[0];
        for (std::size_t i = 1; i + 1U < line_lens.size(); ++i) {
            if (line_lens[i] != w0) { uniform_wrap = false; break; }
        }
        if (line_lens.size() > 1U && line_lens.back() > w0) uniform_wrap = false;
        if (uniform_wrap) {
            put_u8(wrap_stream, 0U);
            put_varint(wrap_stream, w0);
        } else {
            put_u8(wrap_stream, 1U);
            put_varint(wrap_stream, line_lens.size());
            for (const std::uint32_t ll : line_lens) put_varint(wrap_stream, ll);
        }
    }

    const std::size_t num_recs = headers.size();
    const std::size_t total_bases = all_bases.size();
    need(num_recs >= 1U && total_bases >= 1U, "empty FASTA");
    if (ex.has_lower) ex.lower_bits.resize((total_bases + 7U) / 8U, 0U);

    // Use short-read clustering if many short reads; otherwise Order-6 Markov/zstd contig coding.
    const bool use_short_read_dna = (num_recs >= 16U && max_rec_len <= 1024U);
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (crlf ? 1U : 0U) |
        (trailing_nl ? 2U : 0U) |
        (use_short_read_dna ? 4U : 0U));

    Bytes out;
    out.insert(out.end(), {'H', 'F', 'Q', '1'});
    put_u8(out, kModeFasta);
    put_u8(out, flags);
    put_varint(out, num_recs);
    put_varint(out, total_bases);
    {
        std::vector<std::uint64_t> rl64(num_recs);
        for (std::size_t i = 0; i < num_recs; ++i) rl64[i] = rec_lens[i];
        encode_int_column(out, rl64);
    }

    const std::size_t h_start = out.size();
    const Bytes hdr_blob = encode_headers(headers);
    out.insert(out.end(), hdr_blob.begin(), hdr_blob.end());
    write_blob(out, wrap_stream);
    const std::size_t h_bytes = out.size() - h_start;

    const std::size_t d_start = out.size();
    std::uint64_t perm_bytes = 0;
    std::uint64_t matched_reads = 0;
    bool reordered = false;
    if (use_short_read_dna) {
        const DnaEncoded dna = encode_dna_stream(all_bases, rec_offsets, rec_lens);
        out.insert(out.end(), dna.payload.begin(), dna.payload.end());
        perm_bytes = dna.perm_bytes;
        matched_reads = dna.matched_reads;
        reordered = dna.reordered;
    } else {
        write_base_stream(out, all_bases, 6U);
    }
    write_exceptions(out, ex);
    const std::size_t d_bytes = out.size() - d_start;

    if (stats) {
        stats->mode = kModeFasta;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        stats->num_records = num_recs;
        stats->total_bases = total_bases;
        stats->header_bytes = h_bytes;
        stats->dna_bytes = d_bytes - perm_bytes;
        stats->perm_bytes = perm_bytes;
        stats->matched_reads = matched_reads;
        stats->reordered = reordered;
    }
    return out;
}

Bytes decode_fasta_body(Reader& r) {
    const std::uint8_t flags = r.u8();
    need((flags & ~7U) == 0U, "invalid FASTA flags");
    const bool crlf = (flags & 1U) != 0U;
    const bool trailing_nl = (flags & 2U) != 0U;
    const bool use_short_read_dna = (flags & 4U) != 0U;

    const std::size_t num_recs = static_cast<std::size_t>(r.varint(kMaxRecords));
    const std::size_t total_bases = static_cast<std::size_t>(r.varint(kMaxRawBytes));
    need(num_recs >= 1U && total_bases >= num_recs, "invalid FASTA counts");

    const auto rl64 = decode_int_column(r, num_recs);
    std::vector<std::uint32_t> rec_lens(num_recs);
    std::vector<std::uint32_t> rec_offsets(num_recs);
    std::uint64_t acc = 0;
    for (std::size_t i = 0; i < num_recs; ++i) {
        need(rl64[i] >= 1U && rl64[i] <= total_bases - acc, "FASTA record length overflow");
        rec_offsets[i] = static_cast<std::uint32_t>(acc);
        rec_lens[i] = static_cast<std::uint32_t>(rl64[i]);
        acc += rl64[i];
    }
    need(acc == total_bases, "FASTA record length sum mismatch");

    const std::vector<std::string> headers = decode_headers(r, num_recs);
    const Bytes wrap_stream = read_blob(r, kMaxRawBytes);

    Bytes bases;
    if (use_short_read_dna) {
        bases = decode_dna_stream(r, num_recs, total_bases, rec_offsets, rec_lens);
    } else {
        bases = read_base_stream(r, total_bases);
        need(bases.size() == total_bases, "FASTA base count mismatch");
    }
    for (std::size_t i = 0; i < total_bases; ++i) {
        bases[i] = static_cast<std::uint8_t>(kCodeToUpper[bases[i] & 3U]);
    }
    Bytes unused_n;
    apply_exceptions(r, bases, unused_n, total_bases);

    Bytes out;
    out.reserve(std::min<std::size_t>(total_bases + total_bases / 50U + num_recs * 64U, kMaxRawBytes));
    auto push_nl = [&]() {
        if (crlf) out.push_back('\r');
        out.push_back('\n');
    };

    Reader wr{wrap_stream, 0U};
    for (std::size_t i = 0; i < num_recs; ++i) {
        out.push_back('>');
        out.insert(out.end(), headers[i].begin(), headers[i].end());
        push_nl();

        const std::size_t roff = rec_offsets[i];
        const std::size_t rlen = rec_lens[i];
        const std::uint8_t wmode = wr.u8();
        if (wmode == 0U) {
            const std::size_t w0 = static_cast<std::size_t>(wr.varint(rlen));
            need(w0 >= 1U, "zero FASTA wrap width");
            for (std::size_t off = 0; off < rlen; off += w0) {
                const std::size_t chunk = std::min<std::size_t>(w0, rlen - off);
                out.insert(out.end(), bases.begin() + static_cast<std::ptrdiff_t>(roff + off),
                           bases.begin() + static_cast<std::ptrdiff_t>(roff + off + chunk));
                const bool is_last_line = (i + 1U == num_recs) && (off + chunk == rlen);
                if (!is_last_line || trailing_nl) push_nl();
            }
        } else if (wmode == 1U) {
            const std::size_t nlines = static_cast<std::size_t>(wr.varint(rlen));
            need(nlines >= 1U, "zero FASTA line count");
            std::size_t off = 0;
            for (std::size_t l = 0; l < nlines; ++l) {
                const std::size_t ll = static_cast<std::size_t>(wr.varint(rlen - off));
                need(ll >= 1U, "zero FASTA line length");
                out.insert(out.end(), bases.begin() + static_cast<std::ptrdiff_t>(roff + off),
                           bases.begin() + static_cast<std::ptrdiff_t>(roff + off + ll));
                off += ll;
                const bool is_last_line = (i + 1U == num_recs) && (l + 1U == nlines);
                if (!is_last_line || trailing_nl) push_nl();
            }
            need(off == rlen, "FASTA irregular wrap length sum mismatch");
        } else {
            fail("unknown FASTA wrap mode");
        }
    }
    wr.finish();
    return out;
}

// --- Record-Aligned Multi-Block Splitter & Parallel Mode 3 ------------------

std::vector<std::pair<std::size_t, std::size_t>> plan_plain_bio_spans(
    View data,
    std::size_t target_chunk_bytes
) {
    if (data.empty()) return {};
    if (target_chunk_bytes < 1024U) target_chunk_bytes = 1024U;
    if (target_chunk_bytes > kMaxRawBytes) target_chunk_bytes = kMaxRawBytes;
    if (data.size() <= target_chunk_bytes) return {{0U, data.size()}};

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    const std::size_t min_tail = target_chunk_bytes / 4U;

    if (data[0] == '@') {
        std::size_t pos = 0;
        std::size_t chunk_start = 0;
        bool expected_crlf = false;
        bool have_rec = false;
        while (pos < data.size()) {
            const std::size_t rec_start = pos;
            LineSpan l1{}, l2{}, l3{}, l4{};
            if (!next_line(data, pos, l1)) return {};
            if (!have_rec) {
                expected_crlf = l1.crlf;
                have_rec = true;
            }
            if (l1.len < 2U || data[l1.off] != '@' || !l1.has_nl || l1.crlf != expected_crlf) return {};
            if (!next_line(data, pos, l2) || l2.len == 0U || !l2.has_nl || l2.crlf != expected_crlf) return {};
            if (!next_line(data, pos, l3) || l3.len == 0U || data[l3.off] != '+' || !l3.has_nl || l3.crlf != expected_crlf) return {};
            if (!next_line(data, pos, l4) || l4.len != l2.len) return {};
            if (l4.has_nl && l4.crlf != expected_crlf) return {};

            const std::size_t cur_len = pos - chunk_start;
            const std::size_t rem = data.size() - pos;
            if (cur_len > kMaxRawBytes && rec_start > chunk_start) {
                spans.push_back({chunk_start, rec_start - chunk_start});
                chunk_start = rec_start;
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

    if (data[0] == '>') {
        std::size_t pos = 0;
        std::size_t chunk_start = 0;
        std::size_t recs_in_chunk = 0;
        while (pos < data.size()) {
            const std::size_t line_start = pos;
            LineSpan line{};
            if (!next_line(data, pos, line)) break;
            if (line.len > 0U && data[line.off] == '>') {
                if (recs_in_chunk > 0U) {
                    const std::size_t cur_len = line_start - chunk_start;
                    const std::size_t rem = data.size() - line_start;
                    if (cur_len >= target_chunk_bytes && rem >= min_tail) {
                        spans.push_back({chunk_start, cur_len});
                        chunk_start = line_start;
                        recs_in_chunk = 0;
                    }
                }
                ++recs_in_chunk;
            }
        }
        if (chunk_start < data.size()) {
            if (data.size() - chunk_start > kMaxRawBytes) return {};
            spans.push_back({chunk_start, data.size() - chunk_start});
        }
        return spans;
    }

    return {};
}

Bytes encode_multiblock(View data, std::size_t target_chunk_bytes, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "multiblock input size out of bounds");
    const bool is_fastq = (data[0] == '@');
    const bool is_fasta = (data[0] == '>');
    need(is_fastq || is_fasta, "multiblock requires plain FASTQ or FASTA");

    const auto spans = plan_plain_bio_spans(data, target_chunk_bytes);
    need(!spans.empty() && spans.size() <= kMaxMultiBlocks, "cannot plan record-aligned blocks");
    if (spans.size() == 1U) {
        return is_fastq ? encode_fastq(data, stats) : encode_fasta(data, stats);
    }

    const std::size_t nb = spans.size();
    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);

    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const View s = data.subspan(spans[i].first, spans[i].second);
            encoded[i] = is_fastq ? encode_fastq(s, stats ? &bstats[i] : nullptr)
                                  : encode_fasta(s, stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        const View s = data.subspan(spans[i].first, spans[i].second);
                        encoded[i] = is_fastq ? encode_fastq(s, stats ? &bstats[i] : nullptr)
                                              : encode_fasta(s, stats ? &bstats[i] : nullptr);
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
    out.insert(out.end(), {'H', 'F', 'Q', '1'});
    put_u8(out, kModeMultiBlock);
    put_varint(out, data.size());
    put_varint(out, nb);
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        out.insert(out.end(), encoded[i].begin(), encoded[i].end());
    }

    if (stats) {
        *stats = {};
        stats->mode = kModeMultiBlock;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_records += bs.num_records;
            stats->total_bases += bs.total_bases;
            stats->header_bytes += bs.header_bytes;
            stats->dna_bytes += bs.dna_bytes;
            stats->perm_bytes += bs.perm_bytes;
            stats->plus_bytes += bs.plus_bytes;
            stats->qual_bytes += bs.qual_bytes;
            stats->matched_reads += bs.matched_reads;
            stats->reordered = stats->reordered || bs.reordered;
        }
    }
    return out;
}

Bytes decode_multiblock_body(Reader& r) {
    const std::size_t total_raw = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(total_raw >= 1U && nb >= 1U, "invalid multiblock header");

    struct BlockRef {
        std::size_t out_off = 0;
        std::size_t raw_len = 0;
        View payload;
    };
    std::vector<BlockRef> blocks;
    blocks.reserve(nb);
    std::size_t acc = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::size_t rlen = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        const std::size_t plen = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        need(rlen >= 1U && rlen <= total_raw - acc, "multiblock raw size overflow");
        const View pl = r.take(plen);
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HFQ1", 4U) == 0, "invalid sub-block HFQ1 magic");
        need(pl[4] == kModeFastq || pl[4] == kModeFasta, "nested non-leaf HFQ1 sub-block forbidden");
        blocks.push_back({acc, rlen, pl});
        acc += rlen;
    }
    need(acc == total_raw, "multiblock raw sum mismatch");

    Bytes out(total_raw);
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(blocks[i].payload);
            need(dec.size() == blocks[i].raw_len, "multiblock sub-block size mismatch");
            std::memcpy(out.data() + blocks[i].out_off, dec.data(), dec.size());
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        const Bytes dec = decode_payload(blocks[i].payload);
                        need(dec.size() == blocks[i].raw_len, "multiblock sub-block size mismatch");
                        std::memcpy(out.data() + blocks[i].out_off, dec.data(), dec.size());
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

// --- Mode 2: Gzip / BGZF-Wrapped FASTQ/FASTA via halo_deflate_replay --------

Bytes encode_gzip_bio(View raw, EncodeStats* stats) {
    need(raw.size() <= kMaxStreamRawBytes, "gzip input too large");
    struct Member {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        Bytes recipe;
    };
    std::vector<Member> members;
    Bytes inflated_all;
    std::size_t p = 0;
    std::size_t recipe_total = 0;

    while (p < raw.size() && members.size() < kMaxGzipMembers) {
        const auto h = parse_gzip_header(raw, p);
        if (!h) break;
        const std::size_t room = raw.size() - *h;
        const std::size_t inf_budget = std::min<std::size_t>(512U * 1024U * 1024U, kMaxStreamRawBytes - inflated_all.size());
        const std::size_t rec_budget = std::min<std::size_t>(8U * 1024U * 1024U, kMaxGzipRecipesBytes - recipe_total);
        auto a = halo::deflate_replay::analyze(raw.subspan(*h, room), inf_budget, rec_budget);
        if (!a || a->consumed == 0U || a->consumed > room || a->recipe.empty()) fail("deflate replay analysis failed");
        const std::size_t trailer_pos = *h + a->consumed;
        need(raw.size() - trailer_pos >= 8U, "truncated gzip trailer");
        const auto rd32 = [&](std::size_t off) noexcept {
            return static_cast<std::uint32_t>(raw[off]) |
                   (static_cast<std::uint32_t>(raw[off + 1U]) << 8U) |
                   (static_cast<std::uint32_t>(raw[off + 2U]) << 16U) |
                   (static_cast<std::uint32_t>(raw[off + 3U]) << 24U);
        };
        const std::uint32_t crc_exp = rd32(trailer_pos);
        const std::uint32_t isz_exp = rd32(trailer_pos + 4U);
        need(halo::crc32(a->inflated.data(), a->inflated.size()) == crc_exp &&
             static_cast<std::uint32_t>(a->inflated.size()) == isz_exp,
             "gzip CRC32/ISIZE mismatch");
        recipe_total += a->recipe.size();
        members.push_back({*h, a->consumed, a->inflated.size(), std::move(a->recipe)});
        inflated_all.insert(inflated_all.end(), a->inflated.begin(), a->inflated.end());
        p = trailer_pos + 8U;
    }
    need(!members.empty() && !inflated_all.empty(), "no valid gzip bio members");

    // Compress the inflated bio stream with Mode 0/1 (or parallel Mode 3 if >64 MiB).
    EncodeStats inner_stats{};
    Bytes inner_hfq1;
    if (inflated_all[0] == '@' || inflated_all[0] == '>') {
        if (inflated_all.size() > kMultiBlockTargetBytes) {
            inner_hfq1 = encode_multiblock(inflated_all, kMultiBlockTargetBytes, &inner_stats);
        } else if (inflated_all[0] == '@') {
            inner_hfq1 = encode_fastq(inflated_all, &inner_stats);
        } else {
            inner_hfq1 = encode_fasta(inflated_all, &inner_stats);
        }
    } else {
        fail("inflated gzip payload is neither FASTQ nor FASTA");
    }

    // Build replay metadata + skeleton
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
    out.insert(out.end(), {'H', 'F', 'Q', '1'});
    put_u8(out, kModeGzip);
    put_varint(out, raw.size());
    put_varint(out, inflated_all.size());
    put_varint(out, members.size());
    const std::size_t gz_meta_start = out.size();
    write_blob(out, meta);
    const std::size_t gz_meta_bytes = out.size() - gz_meta_start;
    put_varint(out, inner_hfq1.size());
    out.insert(out.end(), inner_hfq1.begin(), inner_hfq1.end());

    if (stats) {
        *stats = inner_stats;
        stats->mode = kModeGzip;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->gzip_replay_bytes = gz_meta_bytes;
    }
    return out;
}

Bytes decode_gzip_bio_body(Reader& r) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t num_members = static_cast<std::size_t>(r.varint(kMaxGzipMembers));
    need(num_members >= 1U && orig_gz_size >= 18U, "invalid gzip bio header");

    const Bytes meta = read_blob(r, kMaxGzipRecipesBytes + orig_gz_size + 65536U);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner_payload = r.take(inner_len);

    // Decode inner HFQ1 (Mode 0, Mode 1, or Mode 3 — no recursive Mode 2!)
    need(inner_payload.size() >= 5U && std::memcmp(inner_payload.data(), "HFQ1", 4U) == 0, "invalid inner HFQ1");
    need(inner_payload[4] == kModeFastq || inner_payload[4] == kModeFasta || inner_payload[4] == kModeMultiBlock,
         "nested gzip HFQ1 forbidden");
    const Bytes inflated = decode_payload(inner_payload);
    need(inflated.size() == inflated_total, "gzip bio inflated size mismatch");

    // Parse replay metadata + reconstruct byte-exact gzip members
    Reader mr{meta, 0U};
    struct Rec {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        View recipe;
    };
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
        need(off >= prev_end && comp >= 1U && comp <= orig_gz_size - off && rlen >= 1U, "invalid gzip member bounds");
        recs.push_back({off, comp, ilen, mr.take(rlen)});
        prev_end = off + comp;
        removed += comp;
        inf_sum += ilen;
    }
    need(inf_sum == inflated_total, "gzip member inflated sum mismatch");
    const std::size_t skel_len = static_cast<std::size_t>(mr.varint(orig_gz_size));
    need(skel_len == orig_gz_size - removed, "gzip skeleton size mismatch");
    const View skel = mr.take(skel_len);
    mr.finish();

    Bytes out;
    out.reserve(orig_gz_size);
    std::size_t sp = 0;
    std::size_t ip = 0;
    for (const auto& rec : recs) {
        const std::size_t lit_n = rec.offset - out.size();
        need(sp + lit_n <= skel.size(), "truncated gzip skeleton");
        out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp),
                   skel.begin() + static_cast<std::ptrdiff_t>(sp + lit_n));
        sp += lit_n;
        const Bytes rebuilt = halo::deflate_replay::reconstruct(
            View(inflated).subspan(ip, rec.inflated_len), rec.recipe, rec.compressed);
        need(rebuilt.size() == rec.compressed, "reconstructed deflate size mismatch");
        out.insert(out.end(), rebuilt.begin(), rebuilt.end());
        ip += rec.inflated_len;
    }
    out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp), skel.end());
    need(out.size() == orig_gz_size, "reconstructed gzip size mismatch");
    return out;
}

Bytes inflate_gzip_only(View raw) {
    need(raw.size() >= 18U && raw.size() <= kMaxRawBytes, "gzip donor size out of bounds");
    Bytes inflated_all;
    std::size_t p = 0;
    std::size_t members = 0;
    while (p < raw.size() && members < kMaxGzipMembers) {
        const auto h = parse_gzip_header(raw, p);
        if (!h) break;
        const std::size_t room = raw.size() - *h;
        const std::size_t inf_budget = kMaxRawBytes - inflated_all.size();
        auto inf = halo::deflate_replay::inflate(raw.subspan(*h, room), inf_budget);
        if (!inf || inf->consumed == 0U || inf->consumed > room) fail("gzip donor inflate failed");
        const std::size_t trailer_pos = *h + inf->consumed;
        need(raw.size() - trailer_pos >= 8U, "truncated gzip donor trailer");
        inflated_all.insert(inflated_all.end(), inf->bytes.begin(), inf->bytes.end());
        p = trailer_pos + 8U;
        ++members;
    }
    need(members > 0U && !inflated_all.empty(), "empty inflated gzip donor");
    return inflated_all;
}

Bytes encode_gzip_fastq_paired(View r2_gz, View r1_plain) {
    need(r2_gz.size() >= 18U && r2_gz.size() <= kMaxRawBytes, "gzip paired R2 size out of bounds");
    struct Member {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        Bytes recipe;
    };
    std::vector<Member> members;
    Bytes inflated_all;
    std::size_t p = 0;
    std::size_t recipe_total = 0;
    while (p < r2_gz.size() && members.size() < kMaxGzipMembers) {
        const auto h = parse_gzip_header(r2_gz, p);
        if (!h) break;
        const std::size_t room = r2_gz.size() - *h;
        const std::size_t inf_budget = kMaxRawBytes - inflated_all.size();
        const std::size_t rec_budget = std::min<std::size_t>(8U * 1024U * 1024U, kMaxGzipRecipesBytes - recipe_total);
        auto a = halo::deflate_replay::analyze(r2_gz.subspan(*h, room), inf_budget, rec_budget);
        if (!a || a->consumed == 0U || a->consumed > room || a->recipe.empty()) {
            fail("deflate replay analysis failed on paired R2.fastq.gz");
        }
        const std::size_t trailer_pos = *h + a->consumed;
        need(r2_gz.size() - trailer_pos >= 8U, "truncated gzip paired R2 trailer");
        const auto rd32 = [&](std::size_t off) noexcept {
            return static_cast<std::uint32_t>(r2_gz[off]) |
                   (static_cast<std::uint32_t>(r2_gz[off + 1U]) << 8U) |
                   (static_cast<std::uint32_t>(r2_gz[off + 2U]) << 16U) |
                   (static_cast<std::uint32_t>(r2_gz[off + 3U]) << 24U);
        };
        need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd32(trailer_pos) &&
             static_cast<std::uint32_t>(a->inflated.size()) == rd32(trailer_pos + 4U),
             "gzip paired R2 CRC32/ISIZE mismatch");
        recipe_total += a->recipe.size();
        members.push_back({*h, a->consumed, a->inflated.size(), std::move(a->recipe)});
        inflated_all.insert(inflated_all.end(), a->inflated.begin(), a->inflated.end());
        p = trailer_pos + 8U;
    }
    need(!members.empty() && !inflated_all.empty() && inflated_all[0] == '@',
         "inflated paired R2 is not FASTQ");

    const PairedMateDonor mate = extract_r1_donor(r1_plain, /*build_perm=*/true);
    const Bytes inner_paired = encode_fastq(inflated_all, nullptr, &mate);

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
    put_varint(meta, r2_gz.size() - removed);
    std::size_t cursor = 0;
    for (const auto& m : members) {
        meta.insert(meta.end(), r2_gz.begin() + static_cast<std::ptrdiff_t>(cursor),
                    r2_gz.begin() + static_cast<std::ptrdiff_t>(m.offset));
        cursor = m.offset + m.compressed;
    }
    meta.insert(meta.end(), r2_gz.begin() + static_cast<std::ptrdiff_t>(cursor), r2_gz.end());

    Bytes out;
    out.insert(out.end(), {'H', 'F', 'Q', '1'});
    put_u8(out, kModeGzipFastqPaired);
    put_varint(out, r2_gz.size());
    put_varint(out, inflated_all.size());
    put_varint(out, members.size());
    write_blob(out, meta);
    put_varint(out, inner_paired.size());
    out.insert(out.end(), inner_paired.begin(), inner_paired.end());
    return out;
}

Bytes decode_gzip_fastq_paired_body(Reader& r, View r1_plain) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t num_members = static_cast<std::size_t>(r.varint(kMaxGzipMembers));
    need(num_members >= 1U && orig_gz_size >= 18U, "invalid gzip paired header");

    const Bytes meta = read_blob(r, kMaxGzipRecipesBytes + orig_gz_size + 65536U);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner_payload = r.take(inner_len);
    need(inner_payload.size() >= 5U && std::memcmp(inner_payload.data(), "HFQ1", 4U) == 0 &&
             inner_payload[4] == kModeFastqPaired,
         "invalid inner paired HFQ1");

    const Bytes inflated = decode_paired_payload(inner_payload, r1_plain);
    need(inflated.size() == inflated_total, "gzip paired inflated size mismatch");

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
        need(off >= prev_end && comp >= 1U && comp <= orig_gz_size - off && rlen >= 1U, "invalid gzip paired member bounds");
        recs.push_back({off, comp, ilen, mr.take(rlen)});
        prev_end = off + comp;
        removed += comp;
        inf_sum += ilen;
    }
    need(inf_sum == inflated_total, "gzip paired inflated sum mismatch");
    const std::size_t skel_len = static_cast<std::size_t>(mr.varint(orig_gz_size));
    need(skel_len == orig_gz_size - removed, "gzip paired skeleton size mismatch");
    const View skel = mr.take(skel_len);
    mr.finish();

    Bytes out;
    out.reserve(orig_gz_size);
    std::size_t sp = 0;
    std::size_t ip = 0;
    for (const auto& rec : recs) {
        const std::size_t lit_n = rec.offset - out.size();
        need(sp + lit_n <= skel.size(), "truncated gzip paired skeleton");
        out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp),
                   skel.begin() + static_cast<std::ptrdiff_t>(sp + lit_n));
        sp += lit_n;
        const Bytes rebuilt = halo::deflate_replay::reconstruct(
            View(inflated).subspan(ip, rec.inflated_len), rec.recipe, rec.compressed);
        need(rebuilt.size() == rec.compressed, "reconstructed gzip paired deflate size mismatch");
        out.insert(out.end(), rebuilt.begin(), rebuilt.end());
        ip += rec.inflated_len;
    }
    out.insert(out.end(), skel.begin() + static_cast<std::ptrdiff_t>(sp), skel.end());
    need(out.size() == orig_gz_size, "reconstructed gzip paired size mismatch");
    return out;
}

}  // namespace

// --- Public API -------------------------------------------------------------

bool is_gzip_bio_candidate(View data) {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return false;
    if (data[0] != 0x1FU || data[1] != 0x8BU || data[2] != 0x08U) return false;
    return sniff_gzip_bio(data);
}

bool is_bio_stream_candidate(View data) {
    if (data.size() < 8U) return false;
    const View prefix = data.subspan(0U, std::min<std::size_t>(data.size(), 1024U * 1024U));
    if (prefix[0] == '@') return sniff_fastq_prefix(prefix);
    if (prefix[0] == '>') return sniff_fasta_prefix(prefix);
    if (data.size() >= 18U && prefix[0] == 0x1FU && prefix[1] == 0x8BU && prefix[2] == 0x08U) {
        return data.size() <= kMaxStreamRawBytes && sniff_gzip_bio(data);
    }
    return false;
}

bool is_bio_candidate(View data) {
    if (data.size() < 8U || data.size() > kMaxRawBytes) return false;
    if (data[0] == '@') return sniff_fastq_prefix(data);
    if (data[0] == '>') return sniff_fasta_prefix(data);
    if (data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) return sniff_gzip_bio(data);
    return false;
}

std::vector<std::pair<std::size_t, std::size_t>> plan_bio_chunks(
    View data,
    std::size_t target_chunk_bytes
) {
    if (data.empty()) return {};
    if (data[0] == '@' || data[0] == '>') {
        return plan_plain_bio_spans(data, target_chunk_bytes);
    }
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        if (data.size() <= kMaxStreamRawBytes) return {{0U, data.size()}};
        return {};
    }
    return {};
}

Bytes encode_payload_with_stats(View data, EncodeStats* stats) {
    if (stats) *stats = {};
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "input size out of bounds");
    if (data[0] == '@') {
        if (data.size() > kMaxRawBytes) return encode_multiblock(data, kMultiBlockTargetBytes, stats);
        return encode_fastq(data, stats);
    }
    if (data[0] == '>') {
        if (data.size() > kMaxRawBytes) return encode_multiblock(data, kMultiBlockTargetBytes, stats);
        return encode_fasta(data, stats);
    }
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        return encode_gzip_bio(data, stats);
    }
    fail("unrecognized genomics input format");
}

Bytes encode_payload(View data) {
    return encode_payload_with_stats(data, nullptr);
}

Bytes decode_payload(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HFQ1", 4U) == 0, "invalid HFQ1 magic");
    Reader r{payload, 4U};
    const std::uint8_t mode = r.u8();
    Bytes out;
    if (mode == kModeFastq) {
        out = decode_fastq_body(r);
    } else if (mode == kModeFasta) {
        out = decode_fasta_body(r);
    } else if (mode == kModeGzip) {
        out = decode_gzip_bio_body(r);
    } else if (mode == kModeMultiBlock) {
        out = decode_multiblock_body(r);
    } else {
        fail("unknown HFQ1 mode");
    }
    r.finish();
    return out;
}

Bytes encode_paired_payload(View r2_data, View r1_data) {
    need(!r2_data.empty() && r2_data.size() <= kMaxRawBytes, "paired R2 size out of bounds");
    need(!r1_data.empty() && r1_data.size() <= kMaxRawBytes, "paired R1 size out of bounds");
    Bytes r1_storage;
    View r1_plain = r1_data;
    if (r1_data.size() >= 18U && r1_data[0] == 0x1FU && r1_data[1] == 0x8BU && r1_data[2] == 0x08U) {
        r1_storage = inflate_gzip_only(r1_data);
        r1_plain = r1_storage;
    }
    need(!r1_plain.empty() && r1_plain[0] == '@', "paired R1 must be FASTQ or .fastq.gz");
    if (r2_data.size() >= 18U && r2_data[0] == 0x1FU && r2_data[1] == 0x8BU && r2_data[2] == 0x08U) {
        return encode_gzip_fastq_paired(r2_data, r1_plain);
    }
    need(r2_data[0] == '@', "paired R2 must be FASTQ or .fastq.gz");
    const PairedMateDonor mate = extract_r1_donor(r1_plain, /*build_perm=*/true);
    return encode_fastq(r2_data, nullptr, &mate);
}

Bytes decode_paired_payload(View payload, View r1_data) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HFQ1", 4U) == 0, "invalid HFQ1 paired magic");
    Bytes r1_storage;
    View r1_plain = r1_data;
    if (r1_data.size() >= 18U && r1_data[0] == 0x1FU && r1_data[1] == 0x8BU && r1_data[2] == 0x08U) {
        r1_storage = inflate_gzip_only(r1_data);
        r1_plain = r1_storage;
    }
    Reader r{payload, 4U};
    const std::uint8_t mode = r.u8();
    Bytes out;
    if (mode == kModeFastqPaired) {
        const PairedMateDonor mate = extract_r1_donor(r1_plain, /*build_perm=*/true);
        out = decode_fastq_body(r, &mate);
    } else if (mode == kModeGzipFastqPaired) {
        out = decode_gzip_fastq_paired_body(r, r1_plain);
    } else {
        fail("expected HFQ1 Mode 4 or 5 (paired-end mate)");
    }
    r.finish();
    return out;
}

Bytes encode_phred_block(View quals, const std::vector<std::uint32_t>& read_lens) {
    std::vector<std::uint32_t> offsets(read_lens.size());
    std::size_t total = 0;
    for (std::size_t i = 0; i < read_lens.size(); ++i) {
        offsets[i] = static_cast<std::uint32_t>(total);
        total += read_lens[i];
    }
    need(total == quals.size(), "phred block length mismatch");
    for (const std::uint8_t c : quals) need(is_valid_phred(c), "invalid Phred+33 byte");
    const Bytes qvec(quals.begin(), quals.end());
    const Bytes empty_n;
    return encode_qualities(qvec, empty_n, offsets, read_lens, nullptr, false);
}

Bytes decode_phred_block(View payload, const std::vector<std::uint32_t>& read_lens) {
    std::vector<std::uint32_t> offsets(read_lens.size());
    std::size_t total = 0;
    for (std::size_t i = 0; i < read_lens.size(); ++i) {
        offsets[i] = static_cast<std::uint32_t>(total);
        total += read_lens[i];
    }
    Reader r{payload, 0U};
    const Bytes empty_n;
    Bytes out = decode_qualities(r, total, empty_n, offsets, read_lens, nullptr, false);
    r.finish();
    return out;
}

}  // namespace halo::bio
