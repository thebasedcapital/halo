#include "halo_vcf_codec.hpp"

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

namespace halo::vcf {
namespace {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

constexpr std::uint8_t kModeVcf = 0;
constexpr std::uint8_t kModeVcfGzip = 1;
constexpr std::uint8_t kModeVcfMultiBlock = 2;
constexpr std::uint8_t kModeVcfIndexedMultiBlock = 3;

constexpr std::uint64_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxStreamRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxVariants = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxSamples = 1048576ULL;
constexpr std::size_t kMaxGzipMembers = 524288U;
constexpr std::size_t kMaxGzipRecipesBytes = 256ULL * 1024ULL * 1024ULL;
[[maybe_unused]] constexpr std::size_t kMultiBlockTargetBytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedBlockTargetBytes = 8ULL * 1024ULL * 1024ULL;
constexpr std::size_t kIndexedMinRawBytes = 16ULL * 1024ULL;
constexpr std::size_t kMaxMultiBlocks = 8192U;
constexpr std::size_t kMaxChroms = 1048576U;
constexpr std::size_t kZstdFastThreshold = 16U * 1024U;

[[noreturn]] void fail(const char* msg) {
    throw std::runtime_error(std::string("HVC1: ") + msg);
}

void need(bool cond, const char* msg) {
    if (!cond) fail(msg);
}

// --- Pure-integer varint / ZigZag / blob serialization ----------------------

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
        fail("varint too long");
    }

    View take(std::size_t n) {
        need(pos <= data.size() && n <= data.size() - pos, "truncated span");
        View s = data.subspan(pos, n);
        pos += n;
        return s;
    }

    void finish() const { need(pos == data.size(), "trailing bytes in HVC1 payload"); }
};

Bytes zstd_smart_compress(View src) {
    if (src.empty()) return {};
    halo::zstd::EncodeOptions opts{};
    if (src.size() <= kZstdFastThreshold) opts.level = 19;
    else if (src.size() <= 2U * 1024U * 1024U) opts.level = 9;
    else opts.level = 3;
    return halo::zstd::compress(src, opts);
}

void write_blob(Bytes& out, View raw, bool try_lzma = false) {
    if (raw.empty()) {
        put_u8(out, 0);
        put_varint(out, 0);
        return;
    }
    const Bytes zcomp = zstd_smart_compress(raw);
    Bytes best;
    std::uint8_t best_tag = 0U;
    std::size_t best_sz = raw.size();
    if (!zcomp.empty() && zcomp.size() < best_sz) {
        best = zcomp;
        best_tag = 1U;
        best_sz = zcomp.size();
    }
    if (try_lzma && raw.size() >= 4096U && raw.size() <= 16U * 1024U * 1024U) {
        halo::lzma::Options lopt{};
        lopt.dictionary_bytes = std::min<std::size_t>(8U * 1024U * 1024U, std::max<std::size_t>(65536U, raw.size()));
        lopt.search_depth = 32U;
        const Bytes lcomp = halo::lzma::encode(raw, lopt);
        if (!lcomp.empty() && lcomp.size() < best_sz) {
            best = lcomp;
            best_tag = 2U;
            best_sz = lcomp.size();
        }
    }
    if (best_tag != 0U) {
        put_u8(out, best_tag);
        put_varint(out, raw.size());
        put_varint(out, best.size());
        out.insert(out.end(), best.begin(), best.end());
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
        const std::size_t comp_len = static_cast<std::size_t>(r.varint(max_raw + 65536U));
        const View comp = r.take(comp_len);
        Bytes dec = halo::zstd::decompress(comp);
        need(dec.size() == raw_len, "blob zstd size mismatch");
        return dec;
    }
    if (tag == 2U) {
        const std::size_t comp_len = static_cast<std::size_t>(r.varint(max_raw + 65536U));
        const View comp = r.take(comp_len);
        halo::lzma::Limits lim{};
        lim.output_bytes = raw_len;
        lim.dictionary_bytes = 64U * 1024U * 1024U;
        Bytes dec = halo::lzma::decode(comp, lim);
        need(dec.size() == raw_len, "blob lzma size mismatch");
        return dec;
    }
    fail("unknown blob tag");
}

// --- Line scanner & gzip prefix sniffer -------------------------------------

struct LineSpan {
    std::size_t off = 0;
    std::size_t len = 0;  // without CR/LF
    bool has_nl = false;
    bool crlf = false;
};

bool next_line(View data, std::size_t& pos, LineSpan& out) noexcept {
    if (pos >= data.size()) return false;
    const std::size_t start = pos;
    const void* nl_ptr = std::memchr(data.data() + start, '\n', data.size() - start);
    if (nl_ptr == nullptr) {
        out.off = start;
        out.len = data.size() - start;
        out.has_nl = false;
        out.crlf = false;
        pos = data.size();
        return true;
    }
    const std::size_t nl = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl_ptr) - data.data());
    out.off = start;
    out.has_nl = true;
    if (nl > start && data[nl - 1U] == '\r') {
        out.crlf = true;
        out.len = (nl - 1U) - start;
    } else {
        out.crlf = false;
        out.len = nl - start;
    }
    pos = nl + 1U;
    return true;
}

inline std::string_view sv_of(View data, std::size_t off, std::size_t len) noexcept {
    return std::string_view(reinterpret_cast<const char*>(data.data() + off), len);
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool sniff_vcf_prefix(View data) noexcept {
    if (data.size() < 24U) return false;
    std::size_t pos = 0;
    LineSpan line{};
    if (!next_line(data, pos, line)) return false;
    const std::string_view first = sv_of(data, line.off, line.len);
    if (starts_with(first, "##fileformat=VCF")) return true;
    if (starts_with(first, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")) return true;
    return false;
}

std::optional<std::size_t> parse_gzip_header(View data, std::size_t pos) noexcept {
    if (pos + 10U > data.size()) return std::nullopt;
    if (data[pos] != 0x1FU || data[pos + 1U] != 0x8BU || data[pos + 2U] != 0x08U) return std::nullopt;
    const std::uint8_t flg = data[pos + 3U];
    if ((flg & 0xE0U) != 0U) return std::nullopt;
    std::size_t p = pos + 10U;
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

bool sniff_gzip_vcf(View raw) noexcept {
    const auto hdr_end = parse_gzip_header(raw, 0U);
    if (!hdr_end || *hdr_end >= raw.size()) return false;
    // Use tiny bounded prefix inflate via deflate_replay on the first member if small,
    // or direct lightweight DEFLATE prefix decode for giant single-member gzip streams.
    struct PrefixBits {
        View s;
        std::size_t bitpos = 0;
        bool ok = true;
        unsigned get(unsigned n) noexcept {
            unsigned v = 0;
            for (unsigned i = 0; i < n; ++i) {
                const std::size_t byte_idx = bitpos >> 3U;
                if (byte_idx >= s.size()) { ok = false; return 0; }
                v |= static_cast<unsigned>((s[byte_idx] >> (bitpos & 7U)) & 1U) << i;
                ++bitpos;
            }
            return v;
        }
        void align() noexcept { bitpos = (bitpos + 7U) & ~std::size_t(7U); }
    };
    struct PrefixHuff {
        std::array<std::uint16_t, 16> count{};
        std::array<std::uint16_t, 16> first{};
        std::array<std::uint16_t, 16> offs{};
        std::array<std::uint16_t, 320> sym{};
        unsigned max_len = 0;
        bool build(const std::uint8_t* lens, unsigned n, bool allow_empty = false) noexcept {
            count.fill(0);
            max_len = 0;
            for (unsigned i = 0; i < n; ++i) {
                if (lens[i] > 15U) return false;
                if (lens[i] > 0U) { ++count[lens[i]]; if (lens[i] > max_len) max_len = lens[i]; }
            }
            if (max_len == 0U) return allow_empty;
            unsigned code = 0, off = 0;
            for (unsigned l = 1; l <= 15U; ++l) {
                code <<= 1U;
                first[l] = static_cast<std::uint16_t>(code);
                offs[l] = static_cast<std::uint16_t>(off);
                code += count[l];
                off += count[l];
                if (code > (1U << l)) return false;
            }
            std::array<std::uint16_t, 16> next = offs;
            for (unsigned i = 0; i < n; ++i) {
                if (lens[i] > 0U) sym[next[lens[i]]++] = static_cast<std::uint16_t>(i);
            }
            return true;
        }
        unsigned decode(PrefixBits& b) const noexcept {
            unsigned code = 0;
            for (unsigned l = 1; l <= max_len; ++l) {
                code = (code << 1U) | b.get(1U);
                if (!b.ok) return 0xFFFFU;
                if (code >= first[l] && code - first[l] < count[l]) {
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

    constexpr std::size_t kPeekTarget = 1024U;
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
                        const std::uint8_t prev = lens[idx - 1U];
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
                if (!lit.build(lens.data(), hlit) || !dist.build(lens.data() + hlit, hdist, true)) return false;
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
    return sniff_vcf_prefix(peek);
}

// --- Columnar Encoders / Decoders (Pure Integer) ----------------------------

// Dictionary + RLE encoder for low-cardinality string columns (CHROM, QUAL, FILTER, FORMAT).
void encode_dict_rle_column(Bytes& out, const std::vector<std::string_view>& col) {
    Bytes raw;
    std::vector<std::string_view> dict;
    std::unordered_map<std::string_view, std::uint32_t> map;
    map.reserve(64U);

    struct Run { std::uint32_t id; std::uint32_t len; };
    std::vector<Run> runs;
    runs.reserve(std::min<std::size_t>(col.size(), 4096U));

    for (const std::string_view s : col) {
        auto it = map.find(s);
        std::uint32_t id = 0;
        if (it == map.end()) {
            id = static_cast<std::uint32_t>(dict.size());
            dict.push_back(s);
            map.emplace(s, id);
        } else {
            id = it->second;
        }
        if (!runs.empty() && runs.back().id == id) {
            ++runs.back().len;
        } else {
            runs.push_back({id, 1U});
        }
    }

    put_varint(raw, dict.size());
    for (const std::string_view s : dict) {
        put_varint(raw, s.size());
        raw.insert(raw.end(), s.begin(), s.end());
    }
    put_varint(raw, runs.size());
    for (const auto& r : runs) {
        put_varint(raw, r.id);
        put_varint(raw, r.len - 1U);
    }
    write_blob(out, raw);
}

std::vector<std::string> decode_dict_rle_column(Reader& r, std::size_t n) {
    const Bytes raw = read_blob(r, kMaxRawBytes);
    Reader mr{raw, 0U};
    const std::size_t dict_n = static_cast<std::size_t>(mr.varint(std::max<std::size_t>(n, 1U)));
    std::vector<std::string> dict;
    dict.reserve(dict_n);
    for (std::size_t i = 0; i < dict_n; ++i) {
        const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
        const View s = mr.take(slen);
        dict.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
    }
    const std::size_t runs_n = static_cast<std::size_t>(mr.varint(n));
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < runs_n; ++i) {
        const std::size_t id = static_cast<std::size_t>(mr.varint(dict_n));
        need(id < dict_n, "dict_rle id out of range");
        const std::size_t rlen = static_cast<std::size_t>(mr.varint(n - out.size())) + 1U;
        need(rlen <= n - out.size(), "dict_rle run overflow");
        for (std::size_t k = 0; k < rlen; ++k) out.push_back(dict[id]);
    }
    need(out.size() == n, "dict_rle count mismatch");
    mr.finish();
    return out;
}

// Allele dictionary encoder (top 254 alleles -> 1 byte, escape 255 -> literal).
void encode_allele_column(Bytes& out, const std::vector<std::string_view>& col) {
    std::unordered_map<std::string_view, std::uint32_t> freq;
    freq.reserve(256U);
    for (const auto s : col) ++freq[s];

    std::vector<std::pair<std::uint32_t, std::string_view>> sorted;
    sorted.reserve(freq.size());
    for (const auto& [k, v] : freq) sorted.push_back({v, k});
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    const std::size_t dict_n = std::min<std::size_t>(sorted.size(), 255U);
    std::unordered_map<std::string_view, std::uint8_t> idx;
    idx.reserve(dict_n * 2U + 1U);

    Bytes raw;
    put_varint(raw, dict_n);
    for (std::size_t i = 0; i < dict_n; ++i) {
        const std::string_view s = sorted[i].second;
        idx.emplace(s, static_cast<std::uint8_t>(i));
        put_varint(raw, s.size());
        raw.insert(raw.end(), s.begin(), s.end());
    }
    for (const auto s : col) {
        const auto it = idx.find(s);
        if (it != idx.end()) {
            put_u8(raw, it->second);
        } else {
            put_u8(raw, 255U);
            put_varint(raw, s.size());
            raw.insert(raw.end(), s.begin(), s.end());
        }
    }
    write_blob(out, raw);
}

std::vector<std::string> decode_allele_column(Reader& r, std::size_t n) {
    const Bytes raw = read_blob(r, kMaxRawBytes);
    Reader mr{raw, 0U};
    const std::size_t dict_n = static_cast<std::size_t>(mr.varint(255U));
    std::vector<std::string> dict;
    dict.reserve(dict_n);
    for (std::size_t i = 0; i < dict_n; ++i) {
        const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
        const View s = mr.take(slen);
        dict.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
    }
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t code = mr.u8();
        if (code < dict_n) {
            out.push_back(dict[code]);
        } else {
            need(code == 255U, "invalid allele dictionary index");
            const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
            const View s = mr.take(slen);
            out.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
        }
    }
    mr.finish();
    return out;
}

bool parse_strict_uint64(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty() || s.size() > 19U) return false;
    if (s.size() > 1U && s[0] == '0') return false;
    std::uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10U + static_cast<std::uint64_t>(c - '0');
    }
    out = v;
    return true;
}

void encode_pos_column(Bytes& out, const std::vector<std::string_view>& chrom, const std::vector<std::string_view>& pos_col) {
    const std::size_t n = pos_col.size();
    std::vector<std::uint64_t> nums;
    nums.reserve(n);
    bool all_int = true;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t v = 0;
        if (!parse_strict_uint64(pos_col[i], v) || v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            all_int = false;
            break;
        }
        nums.push_back(v);
    }
    if (all_int) {
        put_u8(out, 1U);
        Bytes raw;
        raw.reserve(n * 2U + 16U);
        std::int64_t prev = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0U && chrom[i] != chrom[i - 1U]) prev = 0;
            const std::int64_t cur = static_cast<std::int64_t>(nums[i]);
            put_varint(raw, zigzag_enc(cur - prev));
            prev = cur;
        }
        write_blob(out, raw);
    } else {
        put_u8(out, 0U);
        Bytes raw;
        for (const auto s : pos_col) {
            put_varint(raw, s.size());
            raw.insert(raw.end(), s.begin(), s.end());
        }
        write_blob(out, raw);
    }
}

std::vector<std::string> decode_pos_column(Reader& r, const std::vector<std::string>& chrom, std::size_t n) {
    const std::uint8_t mode = r.u8();
    const Bytes raw = read_blob(r, kMaxRawBytes);
    Reader mr{raw, 0U};
    std::vector<std::string> out;
    out.reserve(n);
    if (mode == 1U) {
        std::int64_t prev = 0;
        char buf[32];
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0U && chrom[i] != chrom[i - 1U]) prev = 0;
            const std::int64_t delta = zigzag_dec(mr.varint());
            const std::int64_t cur = prev + delta;
            need(cur >= 0, "negative decoded VCF POS");
            const auto res = std::to_chars(buf, buf + sizeof(buf), cur);
            out.emplace_back(buf, static_cast<std::size_t>(res.ptr - buf));
            prev = cur;
        }
    } else if (mode == 0U) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
            const View s = mr.take(slen);
            out.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
        }
    } else {
        fail("unknown POS column mode");
    }
    mr.finish();
    return out;
}

// ID column: 0 = ".", 1 = "rs" + zigzag delta, 2 = literal
void encode_id_column(Bytes& out, const std::vector<std::string_view>& col) {
    Bytes raw;
    raw.reserve(col.size() * 2U + 16U);
    std::int64_t prev_rs = 0;
    std::size_t i = 0;
    while (i < col.size()) {
        if (col[i] == ".") {
            std::size_t run = 1;
            while (i + run < col.size() && col[i + run] == ".") ++run;
            put_u8(raw, 0U);
            put_varint(raw, run - 1U);
            i += run;
            continue;
        }
        std::uint64_t rs_num = 0;
        if (col[i].size() >= 3U && col[i][0] == 'r' && col[i][1] == 's' &&
            parse_strict_uint64(col[i].substr(2U), rs_num) &&
            rs_num <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            put_u8(raw, 1U);
            const std::int64_t cur = static_cast<std::int64_t>(rs_num);
            put_varint(raw, zigzag_enc(cur - prev_rs));
            prev_rs = cur;
        } else {
            put_u8(raw, 2U);
            put_varint(raw, col[i].size());
            raw.insert(raw.end(), col[i].begin(), col[i].end());
        }
        ++i;
    }
    write_blob(out, raw);
}

std::vector<std::string> decode_id_column(Reader& r, std::size_t n) {
    const Bytes raw = read_blob(r, kMaxRawBytes);
    Reader mr{raw, 0U};
    std::vector<std::string> out;
    out.reserve(n);
    std::int64_t prev_rs = 0;
    char buf[36];
    buf[0] = 'r';
    buf[1] = 's';
    while (out.size() < n) {
        const std::uint8_t tag = mr.u8();
        if (tag == 0U) {
            const std::size_t run = static_cast<std::size_t>(mr.varint(n - out.size())) + 1U;
            need(run <= n - out.size(), "ID dot-run overflow");
            for (std::size_t k = 0; k < run; ++k) out.emplace_back(".");
        } else if (tag == 1U) {
            const std::int64_t cur = prev_rs + zigzag_dec(mr.varint());
            need(cur >= 0, "negative rsID");
            const auto res = std::to_chars(buf + 2, buf + sizeof(buf), cur);
            out.emplace_back(buf, static_cast<std::size_t>(res.ptr - buf));
            prev_rs = cur;
        } else if (tag == 2U) {
            const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
            const View s = mr.take(slen);
            out.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
        } else {
            fail("unknown ID tag");
        }
    }
    mr.finish();
    return out;
}

void encode_raw_string_column(Bytes& out, const std::vector<std::string_view>& col) {
    Bytes raw;
    std::size_t total = col.size() * 2U;
    for (const auto s : col) total += s.size();
    raw.reserve(total);
    for (const auto s : col) {
        put_varint(raw, s.size());
        raw.insert(raw.end(), s.begin(), s.end());
    }
    write_blob(out, raw);
}

std::vector<std::string> decode_raw_string_column(Reader& r, std::size_t n) {
    const Bytes raw = read_blob(r, kMaxRawBytes);
    Reader mr{raw, 0U};
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t slen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
        const View s = mr.take(slen);
        out.emplace_back(reinterpret_cast<const char*>(s.data()), s.size());
    }
    mr.finish();
    return out;
}

// Template-tokenized columnar INFO encoder (collapses repeated KEY= prefixes across 1000G/biobank VCFs).
constexpr std::size_t kMaxInfoTemplates = 254U;
constexpr std::size_t kMaxInfoCols = 64U;

struct InfoTemplate {
    std::vector<std::string> tokens;     // e.g. "AA=", "EX_TARGET", "AF="
    std::vector<std::uint8_t> has_val;   // 1 if token ends with '=' and takes a value slot
    std::size_t num_vals = 0;
};

void encode_info_value_column(Bytes& out, const std::vector<std::string_view>& col) {
    const std::size_t n = col.size();
    if (n == 0U) {
        put_u8(out, 0U);
        return;
    }
    // Check 1: all strict non-negative integers -> ZigZag delta varint
    bool all_int = true;
    std::vector<std::uint64_t> nums;
    nums.reserve(n);
    for (const auto s : col) {
        std::uint64_t v = 0;
        if (!parse_strict_uint64(s, v) || v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            all_int = false;
            break;
        }
        nums.push_back(v);
    }
    if (all_int) {
        put_u8(out, 1U);
        Bytes raw;
        raw.reserve(n * 2U + 16U);
        std::int64_t prev = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t cur = static_cast<std::int64_t>(nums[i]);
            put_varint(raw, zigzag_enc(cur - prev));
            prev = cur;
        }
        write_blob(out, raw, true);
        return;
    }
    // Check 2: low-cardinality dictionary + RLE (handles VT=SNP, AA=A, 0.0000, etc.)
    std::unordered_map<std::string_view, std::uint32_t> uniq;
    uniq.reserve(128U);
    const std::size_t max_dict = std::max<std::size_t>(64U, n / 4U);
    bool low_card = true;
    for (const auto s : col) {
        if (uniq.emplace(s, 0U).second && uniq.size() > max_dict) {
            low_card = false;
            break;
        }
    }
    if (low_card) {
        put_u8(out, 2U);
        encode_dict_rle_column(out, col);
        return;
    }
    // Fallback: raw string column
    put_u8(out, 3U);
    encode_raw_string_column(out, col);
}

std::vector<std::string> decode_info_value_column(Reader& r, std::size_t n) {
    const std::uint8_t mode = r.u8();
    if (mode == 0U) {
        need(n == 0U, "empty INFO value col with non-zero rows");
        return {};
    }
    if (mode == 1U) {
        const Bytes raw = read_blob(r, kMaxRawBytes);
        Reader mr{raw, 0U};
        std::vector<std::string> out;
        out.reserve(n);
        std::int64_t prev = 0;
        char buf[32];
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t cur = prev + zigzag_dec(mr.varint());
            need(cur >= 0, "negative INFO integer value");
            const auto res = std::to_chars(buf, buf + sizeof(buf), cur);
            out.emplace_back(buf, static_cast<std::size_t>(res.ptr - buf));
            prev = cur;
        }
        mr.finish();
        return out;
    }
    if (mode == 2U) return decode_dict_rle_column(r, n);
    if (mode == 3U) return decode_raw_string_column(r, n);
    fail("unknown INFO value column mode");
}

void encode_info_column(Bytes& out, const std::vector<std::string_view>& col) {
    const std::size_t n = col.size();
    std::vector<InfoTemplate> tmpls;
    std::unordered_map<std::string, std::uint8_t> tmpl_map;
    std::vector<std::uint8_t> row_tids(n, 255U);
    std::vector<std::vector<std::vector<std::string_view>>> tmpl_vals;
    std::vector<std::string_view> fallback_rows;

    std::string key_buf;
    std::vector<std::string_view> vals_buf;
    std::vector<std::string_view> toks_buf;
    std::vector<std::uint8_t> has_val_buf;

    for (std::size_t i = 0; i < n; ++i) {
        const std::string_view s = col[i];
        if (s.empty() || s == ".") {
            // Treat "." as a 0-value template token cleanly!
        }
        key_buf.clear();
        vals_buf.clear();
        toks_buf.clear();
        has_val_buf.clear();

        bool ok = true;
        std::size_t p = 0;
        while (p <= s.size()) {
            const std::size_t semi = s.find(';', p);
            const std::size_t end = (semi == std::string_view::npos) ? s.size() : semi;
            const std::string_view part = s.substr(p, end - p);
            if (part.empty()) {
                ok = false;
                break;
            }
            const std::size_t eq = part.find('=');
            if (eq != std::string_view::npos) {
                if (vals_buf.size() >= kMaxInfoCols) { ok = false; break; }
                const std::string_view k = part.substr(0U, eq + 1U);
                const std::string_view v = part.substr(eq + 1U);
                toks_buf.push_back(k);
                has_val_buf.push_back(1U);
                vals_buf.push_back(v);
                key_buf.append(k);
                key_buf.push_back('\x01');
            } else {
                toks_buf.push_back(part);
                has_val_buf.push_back(0U);
                key_buf.append(part);
                key_buf.push_back('\x02');
            }
            if (toks_buf.size() > kMaxInfoCols) { ok = false; break; }
            if (semi == std::string_view::npos) break;
            p = semi + 1U;
        }

        if (!ok) {
            row_tids[i] = 255U;
            fallback_rows.push_back(s);
            continue;
        }

        auto it = tmpl_map.find(key_buf);
        std::uint8_t tid = 255U;
        if (it != tmpl_map.end()) {
            tid = it->second;
        } else if (tmpls.size() < kMaxInfoTemplates) {
            tid = static_cast<std::uint8_t>(tmpls.size());
            InfoTemplate t;
            t.tokens.reserve(toks_buf.size());
            for (const auto tk : toks_buf) t.tokens.emplace_back(tk);
            t.has_val = has_val_buf;
            t.num_vals = vals_buf.size();
            tmpls.push_back(std::move(t));
            tmpl_map.emplace(key_buf, tid);
            tmpl_vals.emplace_back(vals_buf.size());
        } else {
            row_tids[i] = 255U;
            fallback_rows.push_back(s);
            continue;
        }

        row_tids[i] = tid;
        for (std::size_t c = 0; c < vals_buf.size(); ++c) {
            tmpl_vals[tid][c].push_back(vals_buf[c]);
        }
    }

    // Emit template mode = 1
    put_u8(out, 1U);
    Bytes meta;
    put_varint(meta, tmpls.size());
    for (const auto& t : tmpls) {
        put_varint(meta, t.tokens.size());
        for (std::size_t k = 0; k < t.tokens.size(); ++k) {
            put_u8(meta, t.has_val[k]);
            put_varint(meta, t.tokens[k].size());
            meta.insert(meta.end(), t.tokens[k].begin(), t.tokens[k].end());
        }
    }
    write_blob(out, meta);
    write_blob(out, row_tids);
    for (std::size_t tid = 0; tid < tmpls.size(); ++tid) {
        for (std::size_t c = 0; c < tmpls[tid].num_vals; ++c) {
            encode_info_value_column(out, tmpl_vals[tid][c]);
        }
    }
    put_varint(out, fallback_rows.size());
    if (!fallback_rows.empty()) encode_raw_string_column(out, fallback_rows);
}

std::vector<std::string> decode_info_column(Reader& r, std::size_t n) {
    const std::uint8_t mode = r.u8();
    if (mode == 0U) return decode_raw_string_column(r, n);
    need(mode == 1U, "unknown INFO column mode");

    const Bytes meta = read_blob(r, kMaxRawBytes);
    Reader mr{meta, 0U};
    const std::size_t nt = static_cast<std::size_t>(mr.varint(kMaxInfoTemplates));
    std::vector<InfoTemplate> tmpls(nt);
    for (std::size_t tid = 0; tid < nt; ++tid) {
        const std::size_t ntok = static_cast<std::size_t>(mr.varint(kMaxInfoCols));
        tmpls[tid].tokens.reserve(ntok);
        tmpls[tid].has_val.reserve(ntok);
        for (std::size_t k = 0; k < ntok; ++k) {
            const std::uint8_t hv = mr.u8();
            need(hv <= 1U, "invalid INFO has_val flag");
            const std::size_t tlen = static_cast<std::size_t>(mr.varint(kMaxRawBytes));
            const View tv = mr.take(tlen);
            tmpls[tid].tokens.emplace_back(reinterpret_cast<const char*>(tv.data()), tv.size());
            tmpls[tid].has_val.push_back(hv);
            if (hv) ++tmpls[tid].num_vals;
        }
    }
    mr.finish();

    const Bytes row_tids = read_blob(r, n + 16U);
    need(row_tids.size() == n, "INFO row_tids size mismatch");
    std::vector<std::size_t> t_counts(nt, 0U);
    std::size_t fb_count = 0U;
    for (const std::uint8_t tid : row_tids) {
        if (tid == 255U) {
            ++fb_count;
        } else {
            need(tid < nt, "INFO template id out of bounds");
            ++t_counts[tid];
        }
    }

    std::vector<std::vector<std::vector<std::string>>> vals(nt);
    for (std::size_t tid = 0; tid < nt; ++tid) {
        vals[tid].resize(tmpls[tid].num_vals);
        for (std::size_t c = 0; c < tmpls[tid].num_vals; ++c) {
            vals[tid][c] = decode_info_value_column(r, t_counts[tid]);
        }
    }

    const std::size_t fb_n = static_cast<std::size_t>(r.varint(n));
    need(fb_n == fb_count, "INFO fallback count mismatch");
    std::vector<std::string> fb_rows;
    if (fb_n > 0U) fb_rows = decode_raw_string_column(r, fb_n);

    std::vector<std::size_t> t_cursor(nt, 0U);
    std::size_t fb_cursor = 0U;
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t tid = row_tids[i];
        if (tid == 255U) {
            out.push_back(std::move(fb_rows[fb_cursor++]));
            continue;
        }
        const auto& t = tmpls[tid];
        const std::size_t ridx = t_cursor[tid]++;
        std::string s;
        std::size_t vc = 0U;
        for (std::size_t k = 0; k < t.tokens.size(); ++k) {
            if (k > 0U) s.push_back(';');
            s.append(t.tokens[k]);
            if (t.has_val[k]) s.append(vals[tid][vc++][ridx]);
        }
        out.push_back(std::move(s));
    }
    return out;
}

// --- Shared Durbin O(M) Pure-Integer PBWT Row Coder -------------------------

void pbwt_encode_row(
    Bytes& rle_out,
    const std::vector<std::uint8_t>& bits,
    std::vector<std::uint32_t>& ppa,
    std::vector<std::uint32_t>& a_buf,
    std::vector<std::uint32_t>& b_buf
) {
    const std::size_t M = ppa.size();
    const std::uint8_t first_bit = bits[ppa[0]];
    std::size_t run_count = 1U;
    std::uint8_t cur_bit = first_bit;
    for (std::size_t i = 1U; i < M; ++i) {
        const std::uint8_t b = bits[ppa[i]];
        if (b != cur_bit) {
            ++run_count;
            cur_bit = b;
        }
    }
    if (run_count == 1U) {
        put_u8(rle_out, first_bit);
    } else {
        put_u8(rle_out, static_cast<std::uint8_t>(2U + first_bit));
        put_varint(rle_out, run_count - 2U);
        std::size_t run_len = 1U;
        std::size_t emitted = 0U;
        cur_bit = first_bit;
        for (std::size_t i = 1U; i < M; ++i) {
            const std::uint8_t b = bits[ppa[i]];
            if (b == cur_bit) {
                ++run_len;
            } else {
                put_varint(rle_out, run_len - 1U);
                ++emitted;
                cur_bit = b;
                run_len = 1U;
                if (emitted + 1U == run_count) break;
            }
        }
    }

    if (run_count == 1U) return;  // Constant row leaves ppa unchanged!
    a_buf.clear();
    b_buf.clear();
    for (std::size_t i = 0; i < M; ++i) {
        const std::uint32_t idx = ppa[i];
        if (bits[idx] == 0U) a_buf.push_back(idx);
        else b_buf.push_back(idx);
    }
    if (!a_buf.empty()) std::memcpy(ppa.data(), a_buf.data(), a_buf.size() * sizeof(std::uint32_t));
    if (!b_buf.empty()) std::memcpy(ppa.data() + a_buf.size(), b_buf.data(), b_buf.size() * sizeof(std::uint32_t));
}

void pbwt_decode_row(
    Reader& pr,
    std::vector<std::uint8_t>& bits,
    std::vector<std::uint32_t>& ppa,
    std::vector<std::uint32_t>& a_buf,
    std::vector<std::uint32_t>& b_buf
) {
    const std::size_t M = ppa.size();
    const std::uint8_t tag = pr.u8();
    if (tag == 0U || tag == 1U) {
        std::memset(bits.data(), tag, M);
        return;  // Constant row leaves ppa unchanged!
    }
    need(tag == 2U || tag == 3U, "invalid PBWT row tag");
    std::uint8_t bit = static_cast<std::uint8_t>(tag - 2U);
    const std::size_t run_count = static_cast<std::size_t>(pr.varint(M)) + 2U;
    need(run_count <= M, "PBWT run_count exceeds M");
    std::size_t p_idx = 0;
    for (std::size_t rc = 0; rc + 1U < run_count; ++rc) {
        const std::size_t rlen = static_cast<std::size_t>(pr.varint(M - p_idx)) + 1U;
        need(rlen <= M - p_idx, "PBWT run length overflow");
        for (std::size_t k = 0; k < rlen; ++k) bits[ppa[p_idx++]] = bit;
        bit ^= 1U;
    }
    need(p_idx < M, "PBWT trailing run empty");
    while (p_idx < M) bits[ppa[p_idx++]] = bit;

    a_buf.clear();
    b_buf.clear();
    for (std::size_t i = 0; i < M; ++i) {
        const std::uint32_t idx = ppa[i];
        if (bits[idx] == 0U) a_buf.push_back(idx);
        else b_buf.push_back(idx);
    }
    if (!a_buf.empty()) std::memcpy(ppa.data(), a_buf.data(), a_buf.size() * sizeof(std::uint32_t));
    if (!b_buf.empty()) std::memcpy(ppa.data() + a_buf.size(), b_buf.data(), b_buf.size() * sizeof(std::uint32_t));
}

// --- Mode 0: Plain VCF Encoder / Decoder with Durbin Pure-Integer PBWT ------

Bytes encode_vcf_block(View data, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxRawBytes, "VCF block size out of bounds");

    std::size_t pos = 0;
    bool crlf = false;
    bool have_line = false;
    bool trailing_nl = false;

    std::size_t header_end = 0;
    std::vector<LineSpan> var_lines;
    var_lines.reserve(4096U);

    while (pos < data.size()) {
        LineSpan line{};
        if (!next_line(data, pos, line)) break;
        if (!have_line) {
            crlf = line.crlf;
            have_line = true;
        } else if (line.has_nl) {
            need(line.crlf == crlf, "mixed CRLF/LF line endings in VCF");
        }
        trailing_nl = line.has_nl;

        if (var_lines.empty() && line.len > 0U && data[line.off] == '#') {
            header_end = pos;
            continue;
        }
        need(line.len > 0U, "empty variant line in VCF");
        need(var_lines.size() < kMaxVariants, "too many VCF variants");
        var_lines.push_back(line);
    }

    const std::size_t num_vars = var_lines.size();
    need(num_vars >= 1U || header_end > 0U, "empty VCF input");

    // Parse fixed columns + sample slices per variant row.
    std::vector<std::string_view> c_chrom, c_pos, c_id, c_ref, c_alt, c_qual, c_filt, c_info, c_fmt;
    c_chrom.reserve(num_vars);
    c_pos.reserve(num_vars);
    c_id.reserve(num_vars);
    c_ref.reserve(num_vars);
    c_alt.reserve(num_vars);
    c_qual.reserve(num_vars);
    c_filt.reserve(num_vars);
    c_info.reserve(num_vars);

    bool has_format_and_samples = false;
    std::size_t num_samples = 0;
    std::vector<std::size_t> sample_region_off;
    std::vector<std::size_t> sample_region_end;

    for (std::size_t row = 0; row < num_vars; ++row) {
        const std::size_t start = var_lines[row].off;
        const std::size_t end = start + var_lines[row].len;
        const std::uint8_t* base = data.data();

        auto next_tab = [&](std::size_t p) noexcept -> std::size_t {
            const void* t = std::memchr(base + p, '\t', end - p);
            return t ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(t) - base) : end;
        };

        std::array<std::string_view, 9> fixed{};
        std::size_t p = start;
        std::size_t col_i = 0;
        while (col_i < 8U) {
            need(p <= end, "truncated VCF fixed columns");
            const std::size_t t = next_tab(p);
            need(col_i < 7U ? (t < end) : true, "fewer than 8 tab-separated VCF columns");
            fixed[col_i] = sv_of(data, p, t - p);
            p = (t < end) ? (t + 1U) : (end + 1U);
            ++col_i;
        }
        c_chrom.push_back(fixed[0]);
        c_pos.push_back(fixed[1]);
        c_id.push_back(fixed[2]);
        c_ref.push_back(fixed[3]);
        c_alt.push_back(fixed[4]);
        c_qual.push_back(fixed[5]);
        c_filt.push_back(fixed[6]);
        c_info.push_back(fixed[7]);

        const bool row_has_9th = (p <= end);
        if (row == 0U) {
            has_format_and_samples = row_has_9th;
            if (has_format_and_samples) {
                c_fmt.reserve(num_vars);
                sample_region_off.reserve(num_vars);
                sample_region_end.reserve(num_vars);
            }
        } else {
            need(row_has_9th == has_format_and_samples, "inconsistent FORMAT column presence");
        }

        if (has_format_and_samples) {
            const std::size_t t = next_tab(p);
            c_fmt.push_back(sv_of(data, p, t - p));
            const std::size_t s_off = (t < end) ? (t + 1U) : end;
            sample_region_off.push_back(s_off);
            sample_region_end.push_back(end);

            // Count tabs in sample region to enforce exact column count.
            std::size_t row_samples = 0;
            if (t < end) {
                row_samples = 1U;
                std::size_t sp = s_off;
                while (sp < end) {
                    const void* nt = std::memchr(base + sp, '\t', end - sp);
                    if (!nt) break;
                    ++row_samples;
                    sp = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nt) - base) + 1U;
                }
            }
            if (row == 0U) {
                need(row_samples <= kMaxSamples, "too many VCF samples");
                num_samples = row_samples;
            } else {
                need(row_samples == num_samples, "inconsistent sample count across VCF rows");
            }
        }
    }

    // Decide whether to engage Durbin PBWT on sample genotypes.
    bool use_pbwt = false;
    bool pbwt_haploid = false;
    if (has_format_and_samples && num_samples >= 4U && num_vars >= 1U) {
        // Probe up to 128 rows to check diploid vs haploid biallelic dominance.
        const std::size_t probe_rows = std::min<std::size_t>(num_vars, 128U);
        std::uint64_t diploid_hits = 0;
        std::uint64_t haploid_hits = 0;
        std::uint64_t total_probed = 0;
        const std::uint8_t* base = data.data();
        for (std::size_t row = 0; row < probe_rows; ++row) {
            if (c_fmt[row].size() < 2U || c_fmt[row][0] != 'G' || c_fmt[row][1] != 'T' ||
                (c_fmt[row].size() > 2U && c_fmt[row][2] != ':')) {
                continue;
            }
            std::size_t sp = sample_region_off[row];
            const std::size_t send = sample_region_end[row];
            std::size_t s_checked = 0;
            while (sp <= send && s_checked < std::min<std::size_t>(num_samples, 64U)) {
                const void* nt = std::memchr(base + sp, '\t', send - sp);
                const std::size_t cell_end = nt ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(nt) - base) : send;
                const void* colon = std::memchr(base + sp, ':', cell_end - sp);
                const std::size_t gt_end = colon ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(colon) - base) : cell_end;
                const std::size_t glen = gt_end - sp;
                if (glen == 3U && (base[sp] == '0' || base[sp] == '1') &&
                    (base[sp + 1U] == '|' || base[sp + 1U] == '/') &&
                    (base[sp + 2U] == '0' || base[sp + 2U] == '1')) {
                    ++diploid_hits;
                } else if (glen == 1U && (base[sp] == '0' || base[sp] == '1')) {
                    ++haploid_hits;
                }
                ++total_probed;
                ++s_checked;
                if (!nt) break;
                sp = cell_end + 1U;
            }
        }
        if (total_probed > 0U && (diploid_hits + haploid_hits) * 100U >= total_probed * 50U) {
            use_pbwt = true;
            pbwt_haploid = (haploid_hits > diploid_hits);
        }
    }

    const std::uint8_t flags = static_cast<std::uint8_t>(
        (crlf ? 1U : 0U) |
        (trailing_nl ? 2U : 0U) |
        (has_format_and_samples ? 4U : 0U) |
        (use_pbwt ? 8U : 0U) |
        (pbwt_haploid ? 16U : 0U));

    Bytes out;
    out.reserve(std::min<std::size_t>(data.size() / 4U + 4096U, kMaxRawBytes));
    out.insert(out.end(), {'H', 'V', 'C', '1'});
    put_u8(out, kModeVcf);
    put_u8(out, flags);
    put_varint(out, num_vars);
    put_varint(out, num_samples);

    const std::size_t hdr_start = out.size();
    write_blob(out, data.subspan(0U, header_end));
    const std::size_t hdr_bytes = out.size() - hdr_start;

    const std::size_t fixed_start = out.size();
    if (num_vars > 0U) {
        encode_dict_rle_column(out, c_chrom);
        encode_pos_column(out, c_chrom, c_pos);
        encode_id_column(out, c_id);
        encode_allele_column(out, c_ref);
        encode_allele_column(out, c_alt);
        encode_dict_rle_column(out, c_qual);
        encode_dict_rle_column(out, c_filt);
        encode_info_column(out, c_info);
        if (has_format_and_samples) {
            encode_dict_rle_column(out, c_fmt);
        }
    }
    const std::size_t fixed_bytes = out.size() - fixed_start;

    std::size_t pbwt_bytes = 0;
    std::size_t exc_bytes = 0;
    std::size_t extra_bytes = 0;

    if (has_format_and_samples && num_samples > 0U && num_vars > 0U) {
        const std::uint8_t* base = data.data();
        if (use_pbwt) {
            const std::size_t ploidy = pbwt_haploid ? 1U : 2U;
            const std::size_t M = num_samples * ploidy;

            std::vector<std::uint32_t> ppa(M);
            for (std::size_t i = 0; i < M; ++i) ppa[i] = static_cast<std::uint32_t>(i);
            std::vector<std::uint32_t> miss_ppa(num_samples);
            for (std::size_t i = 0; i < num_samples; ++i) miss_ppa[i] = static_cast<std::uint32_t>(i);
            std::vector<std::uint32_t> a_buf;
            std::vector<std::uint32_t> b_buf;
            a_buf.reserve(M);
            b_buf.reserve(M);
            std::vector<std::uint8_t> h_row(M);
            std::vector<std::uint8_t> m_row(num_samples);

            Bytes sep_bits((num_vars + 7U) / 8U, 0U);
            Bytes row_extra_bits((num_vars + 7U) / 8U, 0U);
            Bytes pbwt_rle;
            pbwt_rle.reserve(num_vars * 16U + 1024U);
            Bytes miss_pbwt_rle;
            miss_pbwt_rle.reserve(num_vars * 4U + 1024U);
            bool any_miss = false;
            Bytes gt_exc;
            Bytes extra_stream;
            bool any_extra = false;
            std::uint64_t prev_exc_idx = 0;
            std::uint64_t exc_count = 0;
            Bytes row_extra_scratch;

            for (std::size_t row = 0; row < num_vars; ++row) {
                std::size_t sp = sample_region_off[row];
                const std::size_t send = sample_region_end[row];

                // Determine majority separator ('|' vs '/') for diploid rows.
                char row_sep = '|';
                if (ploidy == 2U) {
                    std::size_t n_pipe = 0;
                    std::size_t n_slash = 0;
                    std::size_t probe_p = sp;
                    for (std::size_t k = 0; k < std::min<std::size_t>(num_samples, 32U) && probe_p < send; ++k) {
                        const void* nt = std::memchr(base + probe_p, '\t', send - probe_p);
                        const std::size_t ce = nt ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(nt) - base) : send;
                        if (ce - probe_p >= 3U) {
                            if (base[probe_p + 1U] == '|') ++n_pipe;
                            else if (base[probe_p + 1U] == '/') ++n_slash;
                        }
                        if (!nt) break;
                        probe_p = ce + 1U;
                    }
                    if (n_slash > n_pipe) {
                        row_sep = '/';
                        sep_bits[row >> 3U] |= static_cast<std::uint8_t>(1U << (row & 7U));
                    }
                }

                bool row_has_miss = false;
                bool row_has_extra = false;
                row_extra_scratch.clear();
                for (std::size_t s = 0; s < num_samples; ++s) {
                    const void* nt = (s + 1U < num_samples) ? std::memchr(base + sp, '\t', send - sp) : nullptr;
                    const std::size_t cell_end = nt ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(nt) - base) : send;
                    const void* colon = std::memchr(base + sp, ':', cell_end - sp);
                    const std::size_t gt_end = colon ? static_cast<std::size_t>(static_cast<const std::uint8_t*>(colon) - base) : cell_end;
                    const std::size_t glen = gt_end - sp;

                    bool standard = false;
                    m_row[s] = 0U;
                    if (ploidy == 2U) {
                        if (glen == 3U &&
                            (base[sp] == '0' || base[sp] == '1') &&
                            static_cast<char>(base[sp + 1U]) == row_sep &&
                            (base[sp + 2U] == '0' || base[sp + 2U] == '1')) {
                            h_row[2U * s] = static_cast<std::uint8_t>(base[sp] - '0');
                            h_row[2U * s + 1U] = static_cast<std::uint8_t>(base[sp + 2U] - '0');
                            standard = true;
                        } else if (glen == 3U && base[sp] == '.' &&
                                   static_cast<char>(base[sp + 1U]) == row_sep &&
                                   base[sp + 2U] == '.') {
                            h_row[2U * s] = 0U;
                            h_row[2U * s + 1U] = 0U;
                            m_row[s] = 1U;
                            row_has_miss = true;
                            standard = true;
                        } else {
                            h_row[2U * s] = 0U;
                            h_row[2U * s + 1U] = 0U;
                        }
                    } else {
                        if (glen == 1U && (base[sp] == '0' || base[sp] == '1')) {
                            h_row[s] = static_cast<std::uint8_t>(base[sp] - '0');
                            standard = true;
                        } else if (glen == 1U && base[sp] == '.') {
                            h_row[s] = 0U;
                            m_row[s] = 1U;
                            row_has_miss = true;
                            standard = true;
                        } else {
                            h_row[s] = 0U;
                        }
                    }

                    if (!standard) {
                        const std::uint64_t flat = static_cast<std::uint64_t>(row) * num_samples + s;
                        put_varint(gt_exc, flat - prev_exc_idx);
                        prev_exc_idx = flat;
                        put_varint(gt_exc, glen);
                        gt_exc.insert(gt_exc.end(), base + sp, base + gt_end);
                        ++exc_count;
                    }

                    const std::size_t elen = cell_end - gt_end;
                    if (elen > 0U) {
                        if (!row_has_extra) {
                            row_has_extra = true;
                            row_extra_scratch.assign(s, 0U);  // elen=0 varints for preceding samples on this row only
                        }
                        put_varint(row_extra_scratch, elen);
                        row_extra_scratch.insert(row_extra_scratch.end(), base + gt_end, base + cell_end);
                    } else if (row_has_extra) {
                        put_u8(row_extra_scratch, 0U);
                    }

                    sp = cell_end + 1U;
                }
                if (row_has_extra) {
                    any_extra = true;
                    row_extra_bits[row >> 3U] |= static_cast<std::uint8_t>(1U << (row & 7U));
                    extra_stream.insert(extra_stream.end(), row_extra_scratch.begin(), row_extra_scratch.end());
                }

                // Dual Durbin PBWT: Allele PBWT + Missingness PBWT!
                pbwt_encode_row(pbwt_rle, h_row, ppa, a_buf, b_buf);
                if (row_has_miss) any_miss = true;
                pbwt_encode_row(miss_pbwt_rle, m_row, miss_ppa, a_buf, b_buf);
            }

            const std::size_t p_start = out.size();
            if (ploidy == 2U) write_blob(out, sep_bits);
            write_blob(out, pbwt_rle, true);
            put_u8(out, any_miss ? 1U : 0U);
            if (any_miss) write_blob(out, miss_pbwt_rle, true);
            pbwt_bytes = out.size() - p_start;

            const std::size_t e_start = out.size();
            put_varint(out, exc_count);
            write_blob(out, gt_exc, true);
            exc_bytes = out.size() - e_start;

            const std::size_t x_start = out.size();
            put_u8(out, any_extra ? 1U : 0U);
            if (any_extra) {
                write_blob(out, row_extra_bits);
                write_blob(out, extra_stream, true);
            }
            extra_bytes = out.size() - x_start;
        } else {
            // Non-PBWT sample matrix fallback (e.g. < 4 samples or non-GT FORMAT): exact blob.
            const std::size_t x_start = out.size();
            Bytes raw_samples;
            for (std::size_t row = 0; row < num_vars; ++row) {
                const std::size_t s_off = sample_region_off[row];
                const std::size_t s_len = sample_region_end[row] - s_off;
                put_varint(raw_samples, s_len);
                raw_samples.insert(raw_samples.end(), base + s_off, base + s_off + s_len);
            }
            write_blob(out, raw_samples);
            extra_bytes = out.size() - x_start;
        }
    }

    if (stats) {
        stats->mode = kModeVcf;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        stats->num_variants = num_vars;
        stats->num_samples = num_samples;
        stats->header_bytes = hdr_bytes;
        stats->fixed_col_bytes = fixed_bytes;
        stats->gt_pbwt_bytes = pbwt_bytes;
        stats->gt_exc_bytes = exc_bytes;
        stats->extra_fmt_bytes = extra_bytes;
        stats->used_pbwt = use_pbwt;
        stats->pbwt_haploid = pbwt_haploid;
    }
    return out;
}

Bytes decode_vcf_body(Reader& r) {
    const std::uint8_t flags = r.u8();
    need((flags & ~31U) == 0U, "invalid VCF flags");
    const bool crlf = (flags & 1U) != 0U;
    const bool trailing_nl = (flags & 2U) != 0U;
    const bool has_format_and_samples = (flags & 4U) != 0U;
    const bool use_pbwt = (flags & 8U) != 0U;
    const bool pbwt_haploid = (flags & 16U) != 0U;

    const std::size_t num_vars = static_cast<std::size_t>(r.varint(kMaxVariants));
    const std::size_t num_samples = static_cast<std::size_t>(r.varint(kMaxSamples));
    if (use_pbwt) need(has_format_and_samples && num_samples >= 4U, "invalid PBWT sample count");

    const Bytes header_raw = read_blob(r, kMaxRawBytes);

    std::vector<std::string> c_chrom, c_pos, c_id, c_ref, c_alt, c_qual, c_filt, c_info, c_fmt;
    if (num_vars > 0U) {
        c_chrom = decode_dict_rle_column(r, num_vars);
        c_pos = decode_pos_column(r, c_chrom, num_vars);
        c_id = decode_id_column(r, num_vars);
        c_ref = decode_allele_column(r, num_vars);
        c_alt = decode_allele_column(r, num_vars);
        c_qual = decode_dict_rle_column(r, num_vars);
        c_filt = decode_dict_rle_column(r, num_vars);
        c_info = decode_info_column(r, num_vars);
        if (has_format_and_samples) {
            c_fmt = decode_dict_rle_column(r, num_vars);
        }
    }

    Bytes out;
    out.reserve(std::min<std::size_t>(header_raw.size() + num_vars * (64U + num_samples * 4U), kMaxRawBytes));
    out.insert(out.end(), header_raw.begin(), header_raw.end());

    auto push_sv = [&](std::string_view s) {
        out.insert(out.end(), s.begin(), s.end());
    };
    auto push_nl = [&]() {
        if (crlf) out.push_back('\r');
        out.push_back('\n');
    };

    if (num_vars == 0U) return out;

    if (!has_format_and_samples || num_samples == 0U) {
        for (std::size_t row = 0; row < num_vars; ++row) {
            push_sv(c_chrom[row]); out.push_back('\t');
            push_sv(c_pos[row]);   out.push_back('\t');
            push_sv(c_id[row]);    out.push_back('\t');
            push_sv(c_ref[row]);   out.push_back('\t');
            push_sv(c_alt[row]);   out.push_back('\t');
            push_sv(c_qual[row]);  out.push_back('\t');
            push_sv(c_filt[row]);  out.push_back('\t');
            push_sv(c_info[row]);
            if (has_format_and_samples) { out.push_back('\t'); push_sv(c_fmt[row]); }
            if (row + 1U < num_vars || trailing_nl) push_nl();
        }
        return out;
    }

    if (use_pbwt) {
        const std::size_t ploidy = pbwt_haploid ? 1U : 2U;
        need(num_samples <= kMaxRawBytes / ploidy, "PBWT M overflow");
        const std::size_t M = num_samples * ploidy;

        Bytes sep_bits;
        if (ploidy == 2U) {
            sep_bits = read_blob(r, (num_vars + 7U) / 8U + 16U);
            need(sep_bits.size() == (num_vars + 7U) / 8U, "PBWT sep_bits size mismatch");
        }
        const Bytes pbwt_rle = read_blob(r, kMaxRawBytes);
        const std::uint8_t any_miss = r.u8();
        need(any_miss <= 1U, "invalid any_miss flag");
        Bytes miss_pbwt_rle;
        if (any_miss) miss_pbwt_rle = read_blob(r, kMaxRawBytes);
        const std::uint64_t total_cells = static_cast<std::uint64_t>(num_vars) * num_samples;
        const std::size_t exc_count = static_cast<std::size_t>(r.varint(total_cells));
        const Bytes gt_exc = read_blob(r, kMaxRawBytes);
        const std::uint8_t any_extra = r.u8();
        need(any_extra <= 1U, "invalid any_extra flag");
        Bytes row_extra_bits;
        Bytes extra_stream;
        if (any_extra) {
            row_extra_bits = read_blob(r, (num_vars + 7U) / 8U + 16U);
            need(row_extra_bits.size() == (num_vars + 7U) / 8U, "row_extra_bits size mismatch");
            extra_stream = read_blob(r, kMaxRawBytes);
        }

        // Parse exception cursor lazily in row-major order (O(1) per cell!).
        Reader er{gt_exc, 0U};
        std::size_t exc_rem = exc_count;
        std::uint64_t next_exc_flat = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t cur_exc_acc = 0;
        View next_exc_val{};
        auto load_next_exc = [&]() {
            if (exc_rem == 0U) {
                next_exc_flat = std::numeric_limits<std::uint64_t>::max();
                return;
            }
            const std::uint64_t delta = er.varint(total_cells);
            need(delta <= total_cells - cur_exc_acc, "GT exception index overflow");
            cur_exc_acc += delta;
            next_exc_flat = cur_exc_acc;
            const std::size_t glen = static_cast<std::size_t>(er.varint(kMaxRawBytes));
            next_exc_val = er.take(glen);
            --exc_rem;
        };
        load_next_exc();

        Reader pr{pbwt_rle, 0U};
        Reader mpr{miss_pbwt_rle, 0U};
        Reader xr{extra_stream, 0U};

        std::vector<std::uint32_t> ppa(M);
        for (std::size_t i = 0; i < M; ++i) ppa[i] = static_cast<std::uint32_t>(i);
        std::vector<std::uint32_t> miss_ppa(num_samples);
        for (std::size_t i = 0; i < num_samples; ++i) miss_ppa[i] = static_cast<std::uint32_t>(i);
        std::vector<std::uint32_t> a_buf;
        std::vector<std::uint32_t> b_buf;
        a_buf.reserve(M);
        b_buf.reserve(M);
        std::vector<std::uint8_t> h_row(M);
        std::vector<std::uint8_t> m_row(num_samples, 0U);

        for (std::size_t row = 0; row < num_vars; ++row) {
            pbwt_decode_row(pr, h_row, ppa, a_buf, b_buf);
            if (any_miss) pbwt_decode_row(mpr, m_row, miss_ppa, a_buf, b_buf);

            // Reconstruct exact VCF line
            push_sv(c_chrom[row]); out.push_back('\t');
            push_sv(c_pos[row]);   out.push_back('\t');
            push_sv(c_id[row]);    out.push_back('\t');
            push_sv(c_ref[row]);   out.push_back('\t');
            push_sv(c_alt[row]);   out.push_back('\t');
            push_sv(c_qual[row]);  out.push_back('\t');
            push_sv(c_filt[row]);  out.push_back('\t');
            push_sv(c_info[row]);  out.push_back('\t');
            push_sv(c_fmt[row]);

            const char row_sep = (ploidy == 2U && ((sep_bits[row >> 3U] >> (row & 7U)) & 1U) != 0U) ? '/' : '|';
            const bool row_has_extra = any_extra && (((row_extra_bits[row >> 3U] >> (row & 7U)) & 1U) != 0U);
            const std::uint64_t row_base = static_cast<std::uint64_t>(row) * num_samples;
            for (std::size_t s = 0; s < num_samples; ++s) {
                out.push_back('\t');
                const std::uint64_t flat = row_base + s;
                if (flat == next_exc_flat) {
                    out.insert(out.end(), next_exc_val.begin(), next_exc_val.end());
                    load_next_exc();
                } else if (any_miss && m_row[s] != 0U) {
                    if (ploidy == 2U) {
                        out.push_back('.');
                        out.push_back(static_cast<std::uint8_t>(row_sep));
                        out.push_back('.');
                    } else {
                        out.push_back('.');
                    }
                } else if (ploidy == 2U) {
                    out.push_back(static_cast<std::uint8_t>('0' + h_row[2U * s]));
                    out.push_back(static_cast<std::uint8_t>(row_sep));
                    out.push_back(static_cast<std::uint8_t>('0' + h_row[2U * s + 1U]));
                } else {
                    out.push_back(static_cast<std::uint8_t>('0' + h_row[s]));
                }
                if (row_has_extra) {
                    const std::size_t elen = static_cast<std::size_t>(xr.varint(kMaxRawBytes));
                    if (elen > 0U) {
                        const View ev = xr.take(elen);
                        out.insert(out.end(), ev.begin(), ev.end());
                    }
                }
            }
            if (row + 1U < num_vars || trailing_nl) push_nl();
        }

        pr.finish();
        if (any_miss) mpr.finish();
        er.finish();
        need(exc_rem == 0U && next_exc_flat == std::numeric_limits<std::uint64_t>::max(), "unconsumed GT exceptions");
        if (any_extra) xr.finish();
    } else {
        const Bytes raw_samples = read_blob(r, kMaxRawBytes);
        Reader sr{raw_samples, 0U};
        for (std::size_t row = 0; row < num_vars; ++row) {
            push_sv(c_chrom[row]); out.push_back('\t');
            push_sv(c_pos[row]);   out.push_back('\t');
            push_sv(c_id[row]);    out.push_back('\t');
            push_sv(c_ref[row]);   out.push_back('\t');
            push_sv(c_alt[row]);   out.push_back('\t');
            push_sv(c_qual[row]);  out.push_back('\t');
            push_sv(c_filt[row]);  out.push_back('\t');
            push_sv(c_info[row]);  out.push_back('\t');
            push_sv(c_fmt[row]);   out.push_back('\t');
            const std::size_t s_len = static_cast<std::size_t>(sr.varint(kMaxRawBytes));
            const View sv = sr.take(s_len);
            out.insert(out.end(), sv.begin(), sv.end());
            if (row + 1U < num_vars || trailing_nl) push_nl();
        }
        sr.finish();
    }
    return out;
}

// --- Line-Aligned Multi-Block Splitter & Parallel Mode 2 --------------------

std::vector<std::pair<std::size_t, std::size_t>> plan_plain_vcf_spans(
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
    bool in_header = true;
    while (pos < data.size()) {
        const std::size_t line_start = pos;
        LineSpan line{};
        if (!next_line(data, pos, line)) break;
        if (in_header && line.len > 0U && data[line.off] == '#') {
            continue;
        }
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

[[maybe_unused]] Bytes encode_vcf_multiblock(View data, std::size_t target_chunk_bytes, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "VCF multiblock size out of bounds");
    const auto spans = plan_plain_vcf_spans(data, target_chunk_bytes);
    need(!spans.empty() && spans.size() <= kMaxMultiBlocks, "cannot plan VCF blocks");
    if (spans.size() == 1U) {
        return encode_vcf_block(data, stats);
    }

    const std::size_t nb = spans.size();
    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);

    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            encoded[i] = encode_vcf_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        encoded[i] = encode_vcf_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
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
    out.insert(out.end(), {'H', 'V', 'C', '1'});
    put_u8(out, kModeVcfMultiBlock);
    put_varint(out, data.size());
    put_varint(out, nb);
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        out.insert(out.end(), encoded[i].begin(), encoded[i].end());
    }

    if (stats) {
        *stats = {};
        stats->mode = kModeVcfMultiBlock;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_variants += bs.num_variants;
            stats->num_samples = std::max(stats->num_samples, bs.num_samples);
            stats->header_bytes += bs.header_bytes;
            stats->fixed_col_bytes += bs.fixed_col_bytes;
            stats->gt_pbwt_bytes += bs.gt_pbwt_bytes;
            stats->gt_exc_bytes += bs.gt_exc_bytes;
            stats->extra_fmt_bytes += bs.extra_fmt_bytes;
            stats->used_pbwt = stats->used_pbwt || bs.used_pbwt;
            stats->pbwt_haploid = stats->pbwt_haploid || bs.pbwt_haploid;
        }
    }
    return out;
}

Bytes decode_vcf_multiblock_body(Reader& r) {
    const std::size_t total_raw = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(total_raw >= 1U && nb >= 1U, "invalid VCF multiblock header");

    struct BlockRef { std::size_t out_off; std::size_t raw_len; View payload; };
    std::vector<BlockRef> blocks;
    blocks.reserve(nb);
    std::size_t acc = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        const std::size_t rlen = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        const std::size_t plen = static_cast<std::size_t>(r.varint(kMaxRawBytes));
        need(rlen >= 1U && rlen <= total_raw - acc, "VCF multiblock raw overflow");
        const View pl = r.take(plen);
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HVC1", 4U) == 0 && pl[4] == kModeVcf,
             "invalid leaf VCF sub-block");
        blocks.push_back({acc, rlen, pl});
        acc += rlen;
    }
    need(acc == total_raw, "VCF multiblock sum mismatch");

    Bytes out(total_raw);
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(blocks[i].payload);
            need(dec.size() == blocks[i].raw_len, "VCF sub-block size mismatch");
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
                        need(dec.size() == blocks[i].raw_len, "VCF sub-block size mismatch");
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

// --- Mode 3: Self-Indexed Genomic Interval Multi-Block HVC1 -----------------

struct LocalBlockRange {
    std::uint32_t chrom_id = 0;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct LocalBlockMeta {
    std::uint64_t variant_count = 0;
    std::vector<LocalBlockRange> ranges;
};

bool parse_u64_sv(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty()) return false;
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

std::string_view strip_eol_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1U);
    return s;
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

bool rsid_matches(std::string_view id_col, std::string_view want) noexcept {
    if (want.empty()) return true;
    if (id_col == want) return true;
    std::size_t pos = 0;
    while (pos < id_col.size()) {
        const std::size_t semi = id_col.find(';', pos);
        const std::string_view tok = (semi == std::string_view::npos)
            ? id_col.substr(pos)
            : id_col.substr(pos, semi - pos);
        if (tok == want) return true;
        if (semi == std::string_view::npos) break;
        pos = semi + 1U;
    }
    return false;
}

LocalBlockMeta scan_block_index_meta(
    View slice,
    std::unordered_map<std::string, std::uint32_t>& chrom_map,
    std::vector<std::string>& chroms,
    std::vector<std::string>* samples_out
) {
    LocalBlockMeta meta{};
    std::unordered_map<std::uint32_t, std::size_t> local_idx;
    std::size_t pos = 0;
    while (pos < slice.size()) {
        LineSpan line{};
        if (!next_line(slice, pos, line)) break;
        if (line.len == 0U) continue;
        const std::string_view sv(
            reinterpret_cast<const char*>(slice.data() + line.off),
            line.len);
        if (sv[0] == '#') {
            if (samples_out && samples_out->empty() &&
                sv.size() >= 6U && sv.substr(0U, 6U) == "#CHROM") {
                std::size_t col = 0;
                std::size_t cur = 0;
                while (cur <= sv.size()) {
                    const std::size_t tab = sv.find('\t', cur);
                    const std::string_view fld = (tab == std::string_view::npos)
                        ? sv.substr(cur)
                        : sv.substr(cur, tab - cur);
                    if (col >= 9U) samples_out->emplace_back(fld);
                    ++col;
                    if (tab == std::string_view::npos) break;
                    cur = tab + 1U;
                }
            }
            continue;
        }
        const std::size_t t1 = sv.find('\t');
        if (t1 == std::string_view::npos || t1 == 0U) continue;
        const std::size_t t2 = sv.find('\t', t1 + 1U);
        if (t2 == std::string_view::npos) continue;
        const std::string_view chrom_sv = sv.substr(0U, t1);
        const std::string_view pos_sv = sv.substr(t1 + 1U, t2 - (t1 + 1U));
        std::uint64_t gpos = 0;
        if (!parse_u64_sv(pos_sv, gpos)) continue;

        std::uint32_t cid = 0;
        const std::string chrom_key(chrom_sv);
        const auto it = chrom_map.find(chrom_key);
        if (it == chrom_map.end()) {
            need(chroms.size() < kMaxChroms, "too many distinct chromosomes in VCF");
            cid = static_cast<std::uint32_t>(chroms.size());
            chrom_map.emplace(chrom_key, cid);
            chroms.push_back(chrom_key);
        } else {
            cid = it->second;
        }
        const auto lit = local_idx.find(cid);
        if (lit == local_idx.end()) {
            local_idx.emplace(cid, meta.ranges.size());
            meta.ranges.push_back({cid, gpos, gpos});
        } else {
            auto& r = meta.ranges[lit->second];
            if (gpos < r.pos_min) r.pos_min = gpos;
            if (gpos > r.pos_max) r.pos_max = gpos;
        }
        ++meta.variant_count;
    }
    return meta;
}

Bytes encode_vcf_indexed_multiblock(View data, std::size_t target_chunk_bytes, EncodeStats* stats) {
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "VCF indexed multiblock size out of bounds");
    const auto spans = plan_plain_vcf_spans(data, target_chunk_bytes);
    need(!spans.empty() && spans.size() <= kMaxMultiBlocks, "cannot plan indexed VCF blocks");

    const std::size_t nb = spans.size();
    std::unordered_map<std::string, std::uint32_t> chrom_map;
    std::vector<std::string> chroms;
    std::vector<std::string> samples;
    std::vector<LocalBlockMeta> metas(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        metas[i] = scan_block_index_meta(
            data.subspan(spans[i].first, spans[i].second),
            chrom_map,
            chroms,
            i == 0U ? &samples : nullptr);
    }

    std::vector<Bytes> encoded(nb);
    std::vector<EncodeStats> bstats(nb);
    std::vector<std::exception_ptr> errs(nb, nullptr);

    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            encoded[i] = encode_vcf_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
        }
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                for (std::size_t i = t; i < nb; i += nthreads) {
                    try {
                        encoded[i] = encode_vcf_block(data.subspan(spans[i].first, spans[i].second), stats ? &bstats[i] : nullptr);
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

    Bytes samples_blob;
    put_varint(samples_blob, samples.size());
    for (const auto& s : samples) {
        put_varint(samples_blob, s.size());
        samples_blob.insert(samples_blob.end(), s.begin(), s.end());
    }

    Bytes out;
    out.insert(out.end(), {'H', 'V', 'C', '1'});
    put_u8(out, kModeVcfIndexedMultiBlock);
    put_varint(out, data.size());
    put_varint(out, nb);
    put_varint(out, chroms.size());
    for (const auto& c : chroms) {
        put_varint(out, c.size());
        out.insert(out.end(), c.begin(), c.end());
    }
    write_blob(out, samples_blob);
    for (std::size_t i = 0; i < nb; ++i) {
        put_varint(out, spans[i].second);
        put_varint(out, encoded[i].size());
        put_varint(out, metas[i].variant_count);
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
        stats->mode = kModeVcfIndexedMultiBlock;
        stats->raw_bytes = data.size();
        stats->total_encoded_bytes = out.size();
        for (const auto& bs : bstats) {
            stats->num_variants += bs.num_variants;
            stats->num_samples = std::max(stats->num_samples, bs.num_samples);
            stats->header_bytes += bs.header_bytes;
            stats->fixed_col_bytes += bs.fixed_col_bytes;
            stats->gt_pbwt_bytes += bs.gt_pbwt_bytes;
            stats->gt_exc_bytes += bs.gt_exc_bytes;
            stats->extra_fmt_bytes += bs.extra_fmt_bytes;
            stats->used_pbwt = stats->used_pbwt || bs.used_pbwt;
            stats->pbwt_haploid = stats->pbwt_haploid || bs.pbwt_haploid;
        }
    }
    return out;
}

VcfIndexSummary parse_indexed_directory(Reader& r, std::size_t base_offset, bool is_gzip_wrapped, std::uint64_t comp_bytes) {
    VcfIndexSummary summary{};
    summary.indexed = true;
    summary.is_gzip_wrapped = is_gzip_wrapped;
    summary.compressed_bytes = comp_bytes;
    summary.raw_bytes = r.varint(kMaxStreamRawBytes);
    const std::size_t nb = static_cast<std::size_t>(r.varint(kMaxMultiBlocks));
    need(summary.raw_bytes >= 1U && nb >= 1U, "invalid indexed VCF header");
    summary.num_blocks = nb;

    const std::size_t nchroms = static_cast<std::size_t>(r.varint(kMaxChroms));
    std::vector<std::string> chroms;
    chroms.reserve(nchroms);
    for (std::size_t i = 0; i < nchroms; ++i) {
        const std::size_t clen = static_cast<std::size_t>(r.varint(4096U));
        const View cv = r.take(clen);
        chroms.emplace_back(reinterpret_cast<const char*>(cv.data()), cv.size());
    }

    const Bytes sblob = read_blob(r, 64ULL * 1024ULL * 1024ULL);
    Reader sr{sblob, 0U};
    const std::size_t nsamp = static_cast<std::size_t>(sr.varint(kMaxSamples));
    summary.samples.reserve(nsamp);
    for (std::size_t i = 0; i < nsamp; ++i) {
        const std::size_t slen = static_cast<std::size_t>(sr.varint(4096U));
        const View sv = sr.take(slen);
        summary.samples.emplace_back(reinterpret_cast<const char*>(sv.data()), sv.size());
    }
    sr.finish();

    summary.blocks.resize(nb);
    std::unordered_map<std::string, std::size_t> merged_idx;
    std::uint64_t raw_acc = 0;
    std::uint64_t payload_sum = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        auto& bm = summary.blocks[i];
        bm.raw_offset = raw_acc;
        bm.raw_size = r.varint(kMaxRawBytes);
        bm.payload_size = r.varint(kMaxRawBytes);
        bm.variant_count = r.varint(kMaxVariants);
        need(bm.raw_size >= 1U && bm.raw_size <= summary.raw_bytes - raw_acc, "indexed VCF raw overflow");
        need(bm.payload_size >= 5U && bm.payload_size <= r.data.size() - payload_sum, "indexed VCF payload overflow");
        const std::size_t nr = static_cast<std::size_t>(r.varint(kMaxChroms));
        bm.ranges.reserve(nr);
        for (std::size_t k = 0; k < nr; ++k) {
            const std::size_t cid = static_cast<std::size_t>(r.varint(nchroms));
            need(cid < nchroms, "indexed VCF chrom id out of range");
            const std::uint64_t pmin = r.varint();
            const std::uint64_t span = r.varint();
            need(span <= std::numeric_limits<std::uint64_t>::max() - pmin, "indexed VCF pos overflow");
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
        summary.total_variants += bm.variant_count;
    }
    need(raw_acc == summary.raw_bytes, "indexed VCF raw sum mismatch");
    need(r.pos <= r.data.size() && payload_sum == r.data.size() - r.pos, "indexed VCF payload table size mismatch");

    std::uint64_t cur_poff = static_cast<std::uint64_t>(base_offset + r.pos);
    for (std::size_t i = 0; i < nb; ++i) {
        summary.blocks[i].payload_offset = cur_poff;
        cur_poff += summary.blocks[i].payload_size;
    }
    return summary;
}

Bytes decode_vcf_indexed_multiblock_body(Reader& r) {
    const VcfIndexSummary dir = parse_indexed_directory(r, 0U, false, r.data.size());
    const std::size_t nb = dir.blocks.size();
    std::vector<View> payloads(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        const View pl = r.take(static_cast<std::size_t>(dir.blocks[i].payload_size));
        need(pl.size() >= 5U && std::memcmp(pl.data(), "HVC1", 4U) == 0 && pl[4] == kModeVcf,
             "invalid indexed leaf VCF sub-block");
        payloads[i] = pl;
    }

    Bytes out(static_cast<std::size_t>(dir.raw_bytes));
    std::vector<std::exception_ptr> errs(nb, nullptr);
    const std::size_t hw = std::max<std::size_t>(1U, std::thread::hardware_concurrency());
    const std::size_t nthreads = std::min<std::size_t>({nb, hw, 32U});
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < nb; ++i) {
            const Bytes dec = decode_payload(payloads[i]);
            need(dec.size() == dir.blocks[i].raw_size, "indexed VCF sub-block size mismatch");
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
                        need(dec.size() == dir.blocks[i].raw_size, "indexed VCF sub-block size mismatch");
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

// Skip gzip replay metadata in Mode 1 and locate the inner HVC1 slice without inflating.
View unwrap_gzip_inner_hvc1_no_decode(View payload) {
    Reader r{payload, 5U};
    (void)r.varint(kMaxStreamRawBytes);  // orig_gz_size
    (void)r.varint(kMaxStreamRawBytes);  // inflated_total
    (void)r.varint(kMaxGzipMembers);     // num_members
    const std::uint8_t blob_tag = r.u8();
    need(blob_tag <= 2U, "invalid gzip meta blob tag");
    const std::size_t meta_raw_len = static_cast<std::size_t>(r.varint(kMaxGzipRecipesBytes + kMaxStreamRawBytes));
    if (meta_raw_len > 0U) {
        const std::size_t skip_len = (blob_tag == 0U)
            ? meta_raw_len
            : static_cast<std::size_t>(r.varint(kMaxGzipRecipesBytes + kMaxStreamRawBytes));
        (void)r.take(skip_len);
    }
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner = r.take(inner_len);
    r.finish();
    need(inner.size() >= 5U && std::memcmp(inner.data(), "HVC1", 4U) == 0, "invalid inner HVC1");
    return inner;
}

std::string project_vcf_line_samples(
    std::string_view line,
    const std::vector<std::size_t>& sample_indices
) {
    if (sample_indices.empty()) return std::string(line);
    std::vector<std::string_view> cols;
    std::size_t cur = 0;
    while (cur <= line.size()) {
        const std::size_t tab = line.find('\t', cur);
        cols.push_back(tab == std::string_view::npos ? line.substr(cur) : line.substr(cur, tab - cur));
        if (tab == std::string_view::npos) break;
        cur = tab + 1U;
    }
    if (cols.size() <= 9U) return std::string(line);
    std::string out;
    for (std::size_t c = 0; c < 9U; ++c) {
        if (c > 0U) out.push_back('\t');
        out.append(cols[c]);
    }
    for (const std::size_t si : sample_indices) {
        out.push_back('\t');
        if (9U + si < cols.size()) out.append(cols[9U + si]);
        else out.push_back('.');
    }
    return out;
}

bool block_overlaps_query(const VcfBlockMeta& bm, const VcfQuery& q) noexcept {
    if (q.chrom.empty() && q.pos_start == 0U && q.pos_end == 0U) return true;
    for (const auto& rg : bm.ranges) {
        if (!q.chrom.empty() && !chrom_matches(rg.chrom, q.chrom)) continue;
        if (q.pos_start != 0U && rg.pos_max < q.pos_start) continue;
        if (q.pos_end != 0U && rg.pos_min > q.pos_end) continue;
        return true;
    }
    return false;
}

void filter_decoded_vcf_block(
    View raw,
    const VcfQuery& q,
    const std::vector<std::size_t>& sample_indices,
    std::size_t max_rows,
    VcfQueryResult& res
) {
    std::size_t pos = 0;
    while (pos < raw.size()) {
        LineSpan line{};
        if (!next_line(raw, pos, line)) break;
        if (line.len == 0U) continue;
        const std::string_view sv = strip_eol_sv(std::string_view(
            reinterpret_cast<const char*>(raw.data() + line.off), line.len));
        if (sv.empty()) continue;
        if (sv[0] == '#') {
            if (q.include_header) {
                if (!sample_indices.empty() && sv.size() >= 6U && sv.substr(0U, 6U) == "#CHROM") {
                    res.header_lines.push_back(project_vcf_line_samples(sv, sample_indices));
                } else {
                    res.header_lines.emplace_back(sv);
                }
            }
            continue;
        }
        const std::size_t t1 = sv.find('\t');
        if (t1 == std::string_view::npos) continue;
        const std::size_t t2 = sv.find('\t', t1 + 1U);
        if (t2 == std::string_view::npos) continue;
        const std::size_t t3 = sv.find('\t', t2 + 1U);
        const std::string_view chrom_sv = sv.substr(0U, t1);
        const std::string_view pos_sv = sv.substr(t1 + 1U, t2 - (t1 + 1U));
        const std::string_view id_sv = (t3 == std::string_view::npos)
            ? sv.substr(t2 + 1U)
            : sv.substr(t2 + 1U, t3 - (t2 + 1U));

        if (!q.chrom.empty() && !chrom_matches(chrom_sv, q.chrom)) continue;
        std::uint64_t gpos = 0;
        if (!parse_u64_sv(pos_sv, gpos)) continue;
        if (q.pos_start != 0U && gpos < q.pos_start) continue;
        if (q.pos_end != 0U && gpos > q.pos_end) continue;
        if (!q.rsid.empty() && !rsid_matches(id_sv, q.rsid)) continue;

        ++res.variants_matched;
        if (res.matched_lines.size() < max_rows) {
            res.matched_lines.push_back(project_vcf_line_samples(sv, sample_indices));
        } else {
            res.truncated = true;
        }
    }
}

// --- Mode 1: Byte-Exact .vcf.gz / BGZF Replay -------------------------------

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

Bytes encode_vcf_gzip(View raw, EncodeStats* stats) {
    need(raw.size() <= kMaxStreamRawBytes, "gzip VCF input too large");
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
    need(!members.empty() && !inflated_all.empty(), "no valid gzip VCF members");
    need(sniff_vcf_prefix(inflated_all), "inflated gzip stream is not VCF");

    EncodeStats inner_stats{};
    Bytes inner_hvc1 = (inflated_all.size() >= kIndexedMinRawBytes)
        ? encode_vcf_indexed_multiblock(inflated_all, kIndexedBlockTargetBytes, &inner_stats)
        : encode_vcf_block(inflated_all, &inner_stats);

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
    out.insert(out.end(), {'H', 'V', 'C', '1'});
    put_u8(out, kModeVcfGzip);
    put_varint(out, raw.size());
    put_varint(out, inflated_all.size());
    put_varint(out, members.size());
    const std::size_t gz_meta_start = out.size();
    write_blob(out, meta);
    const std::size_t gz_meta_bytes = out.size() - gz_meta_start;
    put_varint(out, inner_hvc1.size());
    out.insert(out.end(), inner_hvc1.begin(), inner_hvc1.end());

    if (stats) {
        *stats = inner_stats;
        stats->mode = kModeVcfGzip;
        stats->raw_bytes = raw.size();
        stats->total_encoded_bytes = out.size();
        stats->gzip_replay_bytes = gz_meta_bytes;
    }
    return out;
}

Bytes decode_vcf_gzip_body(Reader& r) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const std::size_t num_members = static_cast<std::size_t>(r.varint(kMaxGzipMembers));
    need(num_members >= 1U && orig_gz_size >= 18U, "invalid gzip VCF header");

    const Bytes meta = read_blob(r, kMaxGzipRecipesBytes + orig_gz_size + 65536U);
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(kMaxStreamRawBytes));
    const View inner_payload = r.take(inner_len);

    need(inner_payload.size() >= 5U && std::memcmp(inner_payload.data(), "HVC1", 4U) == 0, "invalid inner HVC1");
    need(inner_payload[4] == kModeVcf || inner_payload[4] == kModeVcfMultiBlock ||
             inner_payload[4] == kModeVcfIndexedMultiBlock,
         "nested gzip HVC1 forbidden");
    const Bytes inflated = decode_payload(inner_payload);
    need(inflated.size() == inflated_total, "gzip VCF inflated size mismatch");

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
        need(off >= prev_end && comp >= 1U && comp <= orig_gz_size - off && rlen >= 1U, "invalid gzip member bounds");
        recs.push_back({off, comp, ilen, mr.take(rlen)});
        prev_end = off + comp;
        removed += comp;
        inf_sum += ilen;
    }
    need(inf_sum == inflated_total, "gzip VCF inflated sum mismatch");
    const std::size_t skel_len = static_cast<std::size_t>(mr.varint(orig_gz_size));
    need(skel_len == orig_gz_size - removed, "gzip VCF skeleton size mismatch");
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
                        need(b.size() == recs[i].compressed, "reconstructed deflate size mismatch");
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
            need(sp + lit_n <= skel.size(), "truncated gzip skeleton");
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
    }
    need(out.size() == orig_gz_size, "reconstructed gzip VCF size mismatch");
    return out;
}

}  // namespace

// --- Public API -------------------------------------------------------------

bool is_gzip_vcf_candidate(View data) {
    if (data.size() < 18U || data.size() > kMaxStreamRawBytes) return false;
    if (data[0] != 0x1FU || data[1] != 0x8BU || data[2] != 0x08U) return false;
    return sniff_gzip_vcf(data);
}

bool is_vcf_stream_candidate(View data) {
    if (data.size() < 24U) return false;
    const View prefix = data.subspan(0U, std::min<std::size_t>(data.size(), 64U * 1024U));
    if (prefix[0] == '#') return sniff_vcf_prefix(prefix);
    if (prefix[0] == 0x1FU && prefix[1] == 0x8BU && prefix[2] == 0x08U) {
        return data.size() <= kMaxStreamRawBytes && sniff_gzip_vcf(data);
    }
    return false;
}

bool is_vcf_candidate(View data) {
    if (data.size() < 24U || data.size() > kMaxRawBytes) return false;
    if (data[0] == '#') return sniff_vcf_prefix(data);
    if (data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) return sniff_gzip_vcf(data);
    return false;
}

std::vector<std::pair<std::size_t, std::size_t>> plan_vcf_chunks(
    View data,
    std::size_t target_chunk_bytes
) {
    if (data.empty()) return {};
    if (data[0] == '#') return plan_plain_vcf_spans(data, target_chunk_bytes);
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        if (data.size() <= kMaxStreamRawBytes) return {{0U, data.size()}};
        return {};
    }
    return {};
}

Bytes encode_payload_with_stats(View data, EncodeStats* stats) {
    if (stats) *stats = {};
    need(!data.empty() && data.size() <= kMaxStreamRawBytes, "VCF input size out of bounds");
    if (data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
        return encode_vcf_gzip(data, stats);
    }
    if (data.size() >= kIndexedMinRawBytes) {
        return encode_vcf_indexed_multiblock(data, kIndexedBlockTargetBytes, stats);
    }
    return encode_vcf_block(data, stats);
}

Bytes encode_payload(View data) {
    return encode_payload_with_stats(data, nullptr);
}

Bytes decode_payload(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HVC1", 4U) == 0, "invalid HVC1 magic");
    Reader r{payload, 4U};
    const std::uint8_t mode = r.u8();
    Bytes out;
    if (mode == kModeVcf) {
        out = decode_vcf_body(r);
    } else if (mode == kModeVcfGzip) {
        out = decode_vcf_gzip_body(r);
    } else if (mode == kModeVcfMultiBlock) {
        out = decode_vcf_multiblock_body(r);
    } else if (mode == kModeVcfIndexedMultiBlock) {
        out = decode_vcf_indexed_multiblock_body(r);
    } else {
        fail("unknown HVC1 mode");
    }
    r.finish();
    return out;
}

bool parse_region(
    std::string_view spec,
    std::string& chrom,
    std::uint64_t& start,
    std::uint64_t& end
) {
    chrom.clear();
    start = 0;
    end = 0;
    while (!spec.empty() && (spec.front() == ' ' || spec.front() == '\t')) spec.remove_prefix(1U);
    while (!spec.empty() && (spec.back() == ' ' || spec.back() == '\t')) spec.remove_suffix(1U);
    if (spec.empty()) return false;

    const std::size_t colon = spec.find(':');
    if (colon == std::string_view::npos) {
        chrom.assign(spec);
        return !chrom.empty();
    }
    chrom.assign(spec.substr(0U, colon));
    if (chrom.empty()) return false;
    std::string_view rest = spec.substr(colon + 1U);
    if (rest.empty()) return true;

    auto clean_num = [](std::string_view s, std::uint64_t& val) -> bool {
        std::string buf;
        buf.reserve(s.size());
        for (const char ch : s) {
            if (ch == ',' || ch == '_') continue;
            if (ch < '0' || ch > '9') return false;
            buf.push_back(ch);
        }
        return parse_u64_sv(buf, val);
    };

    const std::size_t dash = rest.find('-');
    if (dash == std::string_view::npos) {
        if (!clean_num(rest, start)) return false;
        end = start;
        return true;
    }
    const std::string_view left = rest.substr(0U, dash);
    const std::string_view right = rest.substr(dash + 1U);
    if (!left.empty() && !clean_num(left, start)) return false;
    if (!right.empty() && !clean_num(right, end)) return false;
    if (start != 0U && end != 0U && end < start) return false;
    return true;
}

VcfIndexSummary inspect_vcf_index(View payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HVC1", 4U) == 0, "invalid HVC1 magic");
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeVcfGzip) {
        is_gz = true;
        inner = unwrap_gzip_inner_hvc1_no_decode(payload);
    }
    const std::uint8_t imode = inner[4];
    if (imode == kModeVcfIndexedMultiBlock) {
        const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
        Reader r{inner, 5U};
        return parse_indexed_directory(r, base_off, is_gz, payload.size());
    }
    VcfIndexSummary s{};
    s.indexed = false;
    s.is_gzip_wrapped = is_gz;
    s.compressed_bytes = payload.size();
    s.num_blocks = 1U;
    return s;
}

VcfQueryResult query_vcf_payload(
    View payload,
    const VcfQuery& query,
    const std::vector<std::string>& fallback_samples
) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), "HVC1", 4U) == 0, "invalid HVC1 magic");
    VcfQueryResult res{};
    res.index = inspect_vcf_index(payload);
    if (query.info_only) return res;

    const std::size_t max_rows = (query.limit == 0U) ? 100000U : query.limit;
    const auto& avail_samples = !res.index.samples.empty() ? res.index.samples : fallback_samples;
    std::vector<std::size_t> sample_indices;
    if (!query.samples.empty() && !avail_samples.empty()) {
        std::unordered_map<std::string, std::size_t> smap;
        smap.reserve(avail_samples.size() * 2U);
        for (std::size_t i = 0; i < avail_samples.size(); ++i) smap.emplace(avail_samples[i], i);
        for (const auto& want : query.samples) {
            const auto it = smap.find(want);
            if (it != smap.end()) sample_indices.push_back(it->second);
        }
    }

    if (res.index.indexed) {
        bool decoded_block0 = false;
        for (std::size_t i = 0; i < res.index.blocks.size(); ++i) {
            const auto& bm = res.index.blocks[i];
            const bool need_hdr = (i == 0U && query.include_header);
            const bool overlaps = block_overlaps_query(bm, query);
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
                filter_decoded_vcf_block(dec, query, sample_indices, max_rows, res);
            } else if (need_hdr) {
                // Header-only extraction from block 0 when block 0 itself doesn't overlap region.
                std::size_t pos = 0;
                while (pos < dec.size()) {
                    LineSpan line{};
                    if (!next_line(dec, pos, line)) break;
                    if (line.len == 0U) continue;
                    const std::string_view sv = strip_eol_sv(std::string_view(
                        reinterpret_cast<const char*>(dec.data() + line.off), line.len));
                    if (sv.empty() || sv[0] != '#') break;
                    if (!sample_indices.empty() && sv.size() >= 6U && sv.substr(0U, 6U) == "#CHROM") {
                        res.header_lines.push_back(project_vcf_line_samples(sv, sample_indices));
                    } else {
                        res.header_lines.emplace_back(sv);
                    }
                }
            }
            if (res.truncated && (!query.include_header || decoded_block0)) break;
        }
        return res;
    }

    // Unindexed legacy/tiny HVC1 leaf: decode the single inner payload directly.
    View target = payload;
    if (payload[4] == kModeVcfGzip) {
        target = unwrap_gzip_inner_hvc1_no_decode(payload);
    }
    const Bytes dec = decode_payload(target);
    res.blocks_decoded = 1U;
    res.raw_bytes_decoded = dec.size();
    res.index.raw_bytes = dec.size();
    if (!query.samples.empty() && sample_indices.empty()) {
        // Parse #CHROM samples on the fly for small unindexed blocks.
        std::unordered_map<std::string, std::uint32_t> cm;
        std::vector<std::string> cl;
        std::vector<std::string> sm;
        (void)scan_block_index_meta(dec, cm, cl, &sm);
        res.index.samples = sm;
        const auto& eff = !sm.empty() ? sm : fallback_samples;
        std::unordered_map<std::string, std::size_t> smap;
        for (std::size_t i = 0; i < eff.size(); ++i) smap.emplace(eff[i], i);
        for (const auto& want : query.samples) {
            const auto it = smap.find(want);
            if (it != smap.end()) sample_indices.push_back(it->second);
        }
    }
    filter_decoded_vcf_block(dec, query, sample_indices, max_rows, res);
    return res;
}

}  // namespace halo::vcf
