#include "halo_sc_codec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::sc {
namespace {

using namespace halo::bio_common;

constexpr std::string_view kMagic = "HSC1";
constexpr std::uint8_t kModeIndexed = 0U;
constexpr std::uint8_t kModeGzip = 1U;

constexpr std::size_t kTargetBlockNnz = 131072U;
constexpr std::size_t kMaxBlockNnz = 524288U;
constexpr std::size_t kRowBitsetBytes = 64U;
constexpr std::size_t kRowBuckets = 512U;

constexpr std::uint64_t kMaxRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxNnz = 1ULL << 30U;
constexpr std::uint64_t kMaxBlocks = 65536U;
constexpr std::uint64_t kMaxIndexDim = 1ULL << 60U;

constexpr std::uint8_t kFlagRowModeMask = 0x03U;
constexpr std::uint8_t kFlagColArbitrary = 0x04U;
constexpr std::uint8_t kFlagAllPositive = 0x08U;
constexpr std::uint8_t kFlagHasEolOverrides = 0x10U;
constexpr std::uint8_t kFlagHasLinePatches = 0x20U;

GzipLimits sc_gzip_limits() noexcept {
    GzipLimits lim{};
    lim.max_stream_raw_bytes = kMaxRawBytes;
    lim.max_members = 524288U;
    lim.max_recipes_bytes = 256ULL * 1024ULL * 1024ULL;
    lim.verify_hcrc = false;
    lim.use_bgzf_parallel = true;
    lim.meta_blob_style = BlobHeaderStyle::AlwaysWriteCompLen;
    lim.tag = "HSC1";
    return lim;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

void split_ws(std::string_view s, std::vector<std::string_view>& out) {
    out.clear();
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= n) break;
        const std::size_t start = i;
        while (i < n && s[i] != ' ' && s[i] != '\t') ++i;
        out.push_back(s.substr(start, i - start));
    }
}

bool parse_u64_permissive(std::string_view s, std::uint64_t& out) noexcept {
    if (s.empty() || s.size() > 24U) return false;
    std::size_t i = 0;
    if (s[0] == '+') {
        i = 1U;
        if (i >= s.size()) return false;
    }
    std::uint64_t v = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10U) return false;
        v = v * 10U + d;
    }
    out = v;
    return true;
}

bool parse_i64_permissive(std::string_view s, std::int64_t& out) noexcept {
    if (s.empty() || s.size() > 24U) return false;
    bool neg = false;
    std::size_t i = 0;
    if (s[0] == '-') {
        neg = true;
        i = 1U;
    } else if (s[0] == '+') {
        i = 1U;
    }
    if (i >= s.size()) return false;
    std::uint64_t mag = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (mag > (std::numeric_limits<std::uint64_t>::max() - d) / 10U) return false;
        mag = mag * 10U + d;
    }
    if (neg) {
        const std::uint64_t max_neg = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL;
        if (mag > max_neg) return false;
        if (mag == max_neg) {
            out = std::numeric_limits<std::int64_t>::min();
        } else {
            out = -static_cast<std::int64_t>(mag);
        }
    } else {
        if (mag > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return false;
        out = static_cast<std::int64_t>(mag);
    }
    return true;
}

bool parse_banner_line(std::string_view line, std::uint8_t& subformat) {
    if (line.size() < 14U || line.substr(0, 14) != "%%MatrixMarket") return false;
    std::vector<std::string_view> tok;
    split_ws(line, tok);
    if (tok.size() != 5U) return false;
    if (tok[0] != "%%MatrixMarket") return false;
    if (!ascii_iequals(tok[1], "matrix")) return false;
    if (!ascii_iequals(tok[2], "coordinate")) return false;
    if (!ascii_iequals(tok[3], "integer")) return false;
    if (ascii_iequals(tok[4], "general")) {
        subformat = 0U;
        return true;
    }
    if (ascii_iequals(tok[4], "symmetric")) {
        subformat = 1U;
        return true;
    }
    if (ascii_iequals(tok[4], "skew-symmetric")) {
        subformat = 2U;
        return true;
    }
    return false;
}

bool parse_coord_line(
    std::string_view line,
    std::uint64_t& row,
    std::uint64_t& col,
    std::int64_t& val,
    bool& canonical) noexcept {
    // Fast single-space canonical path
    const std::size_t sp1 = line.find(' ');
    if (sp1 != std::string_view::npos && sp1 > 0U) {
        const std::size_t sp2 = line.find(' ', sp1 + 1U);
        if (sp2 != std::string_view::npos && sp2 > sp1 + 1U) {
            const std::string_view s0 = line.substr(0, sp1);
            const std::string_view s1 = line.substr(sp1 + 1U, sp2 - sp1 - 1U);
            const std::string_view s2 = line.substr(sp2 + 1U);
            if (parse_u64_strict(s0, row) && parse_u64_strict(s1, col) && parse_i64_strict(s2, val) &&
                row <= kMaxIndexDim && col <= kMaxIndexDim) {
                canonical = true;
                return true;
            }
        }
    }
    // Permissive whitespace/integer fallback (preserves exact line bytes via patch lane)
    std::array<std::string_view, 4> tok{};
    std::size_t ntok = 0;
    std::size_t i = 0;
    const std::size_t n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= n) break;
        if (ntok >= 3U) return false;
        const std::size_t start = i;
        while (i < n && line[i] != ' ' && line[i] != '\t') ++i;
        tok[ntok++] = line.substr(start, i - start);
    }
    if (ntok != 3U) return false;
    if (!parse_u64_permissive(tok[0], row) || !parse_u64_permissive(tok[1], col) ||
        !parse_i64_permissive(tok[2], val)) {
        return false;
    }
    if (row > kMaxIndexDim || col > kMaxIndexDim) return false;
    canonical = false;
    return true;
}

std::size_t row_bucket(std::uint64_t row, std::uint64_t num_rows) noexcept {
    if (row > num_rows) return kRowBuckets - 1U;
    std::uint64_t r = row;
    std::uint64_t d = num_rows;
    if (d > (std::numeric_limits<std::uint64_t>::max() / kRowBuckets) - 1U) {
        r >>= 10U;
        d >>= 10U;
    }
    const std::size_t b = static_cast<std::size_t>((r * kRowBuckets) / (d + 1U));
    return std::min<std::size_t>(kRowBuckets - 1U, b);
}

struct PrefixBitReader {
    View data;
    std::size_t byte_pos = 0;
    std::uint32_t bit_buf = 0;
    unsigned bit_cnt = 0;

    bool ensure(unsigned n) noexcept {
        while (bit_cnt < n) {
            if (byte_pos >= data.size()) return false;
            bit_buf |= static_cast<std::uint32_t>(data[byte_pos++]) << bit_cnt;
            bit_cnt += 8U;
        }
        return true;
    }

    bool read_bits(unsigned n, std::uint32_t& out) noexcept {
        if (n == 0U) {
            out = 0U;
            return true;
        }
        if (!ensure(n)) return false;
        out = bit_buf & ((1U << n) - 1U);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    void align_byte() noexcept {
        const unsigned drop = bit_cnt & 7U;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }
};

struct PrefixHuff {
    std::array<std::uint16_t, 16> count{};
    std::array<std::uint16_t, 320> sym{};

    bool build(const std::uint8_t* lens, std::size_t n) noexcept {
        if (n > sym.size()) return false;
        count.fill(0U);
        for (std::size_t i = 0; i < n; ++i) {
            if (lens[i] > 15U) return false;
            ++count[lens[i]];
        }
        if (count[0] == n) return true;
        int left = 1;
        for (int len = 1; len <= 15; ++len) {
            left <<= 1;
            left -= static_cast<int>(count[len]);
            if (left < 0) return false;
        }
        std::array<std::uint16_t, 16> offs{};
        for (int len = 1; len < 15; ++len) {
            offs[len + 1] = static_cast<std::uint16_t>(offs[len] + count[len]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (lens[i] != 0U) {
                sym[offs[lens[i]]++] = static_cast<std::uint16_t>(i);
            }
        }
        return true;
    }

    bool decode(PrefixBitReader& br, std::uint16_t& out_sym) const noexcept {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= 15; ++len) {
            std::uint32_t b = 0;
            if (!br.read_bits(1U, b)) return false;
            code |= static_cast<int>(b);
            const int c = static_cast<int>(count[len]);
            if (code - c < first) {
                out_sym = sym[static_cast<std::size_t>(index + (code - first))];
                return true;
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        return false;
    }
};

Bytes inflate_gzip_prefix_fast(View gz, std::size_t max_out) noexcept {
    const auto hdr = parse_gzip_header(gz, 0U, false);
    if (!hdr || *hdr >= gz.size()) return {};
    PrefixBitReader br{gz.subspan(*hdr), 0U, 0U, 0U};
    Bytes out;
    out.reserve(std::min<std::size_t>(max_out, 16384U));

    static constexpr std::array<std::uint16_t, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::array<std::uint8_t, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::array<std::uint16_t, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr std::array<std::uint8_t, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr std::array<std::uint8_t, 19> kClOrder = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    std::uint32_t bfinal = 0;
    do {
        std::uint32_t btype = 0;
        if (!br.read_bits(1U, bfinal) || !br.read_bits(2U, btype)) break;
        if (btype == 0U) {
            br.align_byte();
            if (br.byte_pos + 4U > br.data.size()) break;
            const std::uint16_t len = rd_u16le(br.data.data() + br.byte_pos);
            const std::uint16_t nlen = rd_u16le(br.data.data() + br.byte_pos + 2U);
            if ((len ^ 0xFFFFU) != nlen) break;
            br.byte_pos += 4U;
            const std::size_t avail = std::min<std::size_t>(len, br.data.size() - br.byte_pos);
            const std::size_t take = std::min<std::size_t>(avail, max_out - out.size());
            out.insert(out.end(), br.data.data() + br.byte_pos, br.data.data() + br.byte_pos + take);
            br.byte_pos += avail;
            if (avail < len || out.size() >= max_out) break;
            continue;
        }
        if (btype == 3U) break;

        PrefixHuff lit_tbl{};
        PrefixHuff dist_tbl{};
        if (btype == 1U) {
            std::array<std::uint8_t, 288> llens{};
            for (std::size_t i = 0; i <= 143U; ++i) llens[i] = 8U;
            for (std::size_t i = 144U; i <= 255U; ++i) llens[i] = 9U;
            for (std::size_t i = 256U; i <= 279U; ++i) llens[i] = 7U;
            for (std::size_t i = 280U; i <= 287U; ++i) llens[i] = 8U;
            std::array<std::uint8_t, 32> dlens{};
            dlens.fill(5U);
            if (!lit_tbl.build(llens.data(), llens.size()) || !dist_tbl.build(dlens.data(), dlens.size())) break;
        } else {
            std::uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
            if (!br.read_bits(5U, hlit_r) || !br.read_bits(5U, hdist_r) || !br.read_bits(4U, hclen_r)) break;
            const std::size_t hlit = hlit_r + 257U;
            const std::size_t hdist = hdist_r + 1U;
            const std::size_t hclen = hclen_r + 4U;
            if (hlit > 286U || hdist > 30U) break;
            std::array<std::uint8_t, 19> cl_lens{};
            bool ok = true;
            for (std::size_t i = 0; i < hclen; ++i) {
                std::uint32_t v = 0;
                if (!br.read_bits(3U, v)) { ok = false; break; }
                cl_lens[kClOrder[i]] = static_cast<std::uint8_t>(v);
            }
            PrefixHuff cl_tbl{};
            if (!ok || !cl_tbl.build(cl_lens.data(), cl_lens.size())) break;
            std::array<std::uint8_t, 320> all_lens{};
            std::size_t idx = 0;
            const std::size_t total = hlit + hdist;
            while (idx < total) {
                std::uint16_t s = 0;
                if (!cl_tbl.decode(br, s)) { ok = false; break; }
                if (s < 16U) {
                    all_lens[idx++] = static_cast<std::uint8_t>(s);
                } else {
                    std::uint32_t extra = 0;
                    std::uint8_t rep_val = 0;
                    std::size_t rep_len = 0;
                    if (s == 16U) {
                        if (idx == 0U || !br.read_bits(2U, extra)) { ok = false; break; }
                        rep_val = all_lens[idx - 1U];
                        rep_len = 3U + extra;
                    } else if (s == 17U) {
                        if (!br.read_bits(3U, extra)) { ok = false; break; }
                        rep_len = 3U + extra;
                    } else {
                        if (!br.read_bits(7U, extra)) { ok = false; break; }
                        rep_len = 11U + extra;
                    }
                    if (idx + rep_len > total) { ok = false; break; }
                    for (std::size_t k = 0; k < rep_len; ++k) all_lens[idx++] = rep_val;
                }
            }
            if (!ok || !lit_tbl.build(all_lens.data(), hlit) || !dist_tbl.build(all_lens.data() + hlit, hdist)) break;
        }

        while (out.size() < max_out) {
            std::uint16_t sym = 0;
            if (!lit_tbl.decode(br, sym)) { bfinal = 1U; break; }
            if (sym < 256U) {
                out.push_back(static_cast<std::uint8_t>(sym));
            } else if (sym == 256U) {
                break;
            } else {
                const std::size_t li = sym - 257U;
                if (li >= kLenBase.size()) { bfinal = 1U; break; }
                std::uint32_t lex = 0;
                if (!br.read_bits(kLenExtra[li], lex)) { bfinal = 1U; break; }
                const std::size_t match_len = kLenBase[li] + lex;
                std::uint16_t dsym = 0;
                if (!dist_tbl.decode(br, dsym) || dsym >= kDistBase.size()) { bfinal = 1U; break; }
                std::uint32_t dex = 0;
                if (!br.read_bits(kDistExtra[dsym], dex)) { bfinal = 1U; break; }
                const std::size_t dist = kDistBase[dsym] + dex;
                if (dist == 0U || dist > out.size()) { bfinal = 1U; break; }
                const std::size_t copy_n = std::min<std::size_t>(match_len, max_out - out.size());
                for (std::size_t k = 0; k < copy_n; ++k) {
                    out.push_back(out[out.size() - dist]);
                }
            }
        }
    } while (bfinal == 0U && out.size() < max_out);

    return out;
}

void set_bitset_bit(std::array<std::uint8_t, kRowBitsetBytes>& bs, std::size_t bit) noexcept {
    bs[bit >> 3U] |= static_cast<std::uint8_t>(1U << (bit & 7U));
}

bool bitset_any_in_range(const std::array<std::uint8_t, kRowBitsetBytes>& bs,
                         std::size_t lo, std::size_t hi) noexcept {
    if (lo > hi) return false;
    const std::size_t hi_clamped = std::min<std::size_t>(hi, kRowBuckets - 1U);
    for (std::size_t b = lo; b <= hi_clamped; ++b) {
        if ((bs[b >> 3U] & static_cast<std::uint8_t>(1U << (b & 7U))) != 0U) return true;
    }
    return false;
}

struct MtxHeaderInfo {
    std::uint8_t subformat = 0;
    std::uint64_t num_rows = 0;
    std::uint64_t num_cols = 0;
    std::uint64_t nnz = 0;
    std::uint8_t default_eol = 0;
    std::size_t data_offset = 0;
};

bool sniff_plain_mtx(View data, bool stream_prefix) noexcept {
    if (data.size() < 18U) return false;
    std::size_t pos = 0;
    LineSpan ls{};
    if (!next_line(data, pos, ls)) return false;
    if (stream_prefix && !ls.has_nl() && data.size() < 4096U) {
        // Still require the full banner line to parse
    }
    std::uint8_t subformat = 0;
    if (!parse_banner_line(sv_of(data, ls.off, ls.len), subformat)) return false;

    bool saw_dims = false;
    std::uint64_t num_rows = 0;
    std::uint64_t num_cols = 0;
    std::uint64_t nnz = 0;
    std::vector<std::string_view> tok;
    while (next_line(data, pos, ls)) {
        if (stream_prefix && !ls.has_nl() && pos == data.size()) {
            // Partial final line in a truncated stream prefix
            return true;
        }
        const std::string_view sv = sv_of(data, ls.off, ls.len);
        if (!sv.empty() && sv[0] == '%') continue;
        split_ws(sv, tok);
        if (tok.size() != 3U) return false;
        if (!parse_u64_permissive(tok[0], num_rows) ||
            !parse_u64_permissive(tok[1], num_cols) ||
            !parse_u64_permissive(tok[2], nnz)) {
            return false;
        }
        if (num_rows > kMaxIndexDim || num_cols > kMaxIndexDim || nnz > kMaxNnz) return false;
        saw_dims = true;
        break;
    }
    if (!saw_dims) return stream_prefix;
    if (nnz == 0U) {
        return stream_prefix || pos == data.size();
    }

    std::size_t checked = 0;
    constexpr std::size_t kMaxProbeLines = 64U;
    while (checked < kMaxProbeLines && next_line(data, pos, ls)) {
        if (stream_prefix && !ls.has_nl() && pos == data.size()) {
            return true;
        }
        std::uint64_t r = 0;
        std::uint64_t c = 0;
        std::int64_t v = 0;
        bool canon = false;
        if (!parse_coord_line(sv_of(data, ls.off, ls.len), r, c, v, canon)) return false;
        ++checked;
    }
    if (checked == 0U) return stream_prefix;
    if (!stream_prefix && nnz <= kMaxProbeLines) {
        return checked == nnz && pos == data.size();
    }
    return true;
}

struct ParsedEntry {
    std::uint64_t row = 0;
    std::uint64_t col = 0;
    std::int64_t val = 0;
    std::uint32_t line_off = 0;
    std::uint32_t line_len = 0;
    std::uint8_t eol = 0;
    bool canonical = true;
};

struct BlockSpec {
    std::size_t start_idx = 0;
    std::size_t end_idx = 0;
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
};

struct EncodedBlock {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t nnz = 0;
    std::uint64_t col_min = 0;
    std::uint64_t col_max = 0;
    std::uint64_t row_min = 0;
    std::uint64_t row_max = 0;
    std::array<std::uint8_t, kRowBitsetBytes> row_bitset{};
    Bytes payload;
};

EncodedBlock encode_one_block(
    View raw_data,
    const ParsedEntry* entries,
    const BlockSpec& spec,
    std::uint64_t num_rows,
    std::uint8_t default_eol) {
    EncodedBlock blk{};
    const std::size_t n = spec.end_idx - spec.start_idx;
    blk.raw_offset = spec.raw_offset;
    blk.raw_size = spec.raw_size;
    blk.nnz = n;

    std::uint64_t cmin = entries[spec.start_idx].col;
    std::uint64_t cmax = cmin;
    std::uint64_t rmin = entries[spec.start_idx].row;
    std::uint64_t rmax = rmin;
    bool col_monotonic = true;
    bool all_positive = true;
    bool has_eol_overrides = false;
    bool has_line_patches = false;

    for (std::size_t k = 0; k < n; ++k) {
        const auto& e = entries[spec.start_idx + k];
        cmin = std::min(cmin, e.col);
        cmax = std::max(cmax, e.col);
        rmin = std::min(rmin, e.row);
        rmax = std::max(rmax, e.row);
        set_bitset_bit(blk.row_bitset, row_bucket(e.row, num_rows));
        if (k > 0U && e.col < entries[spec.start_idx + k - 1U].col) col_monotonic = false;
        if (e.val < 1) all_positive = false;
        if (e.eol != default_eol) has_eol_overrides = true;
        if (!e.canonical) has_line_patches = true;
    }
    blk.col_min = cmin;
    blk.col_max = cmax;
    blk.row_min = rmin;
    blk.row_max = rmax;

    // Determine within-run row ordering
    bool can_asc = true;
    bool can_desc = true;
    for (std::size_t k = 1; k < n; ++k) {
        const auto& prev = entries[spec.start_idx + k - 1U];
        const auto& cur = entries[spec.start_idx + k];
        if (col_monotonic && cur.col != prev.col) continue;
        if (cur.row <= prev.row) can_asc = false;
        if (cur.row >= prev.row) can_desc = false;
        if (!can_asc && !can_desc) break;
    }
    const std::uint8_t row_order_mode = can_desc ? 1U : (can_asc ? 0U : 2U);

    const std::uint8_t flags = static_cast<std::uint8_t>(
        (row_order_mode & kFlagRowModeMask) |
        (col_monotonic ? 0U : kFlagColArbitrary) |
        (all_positive ? kFlagAllPositive : 0U) |
        (has_eol_overrides ? kFlagHasEolOverrides : 0U) |
        (has_line_patches ? kFlagHasLinePatches : 0U));

    Bytes col_lane;
    Bytes first_rows_lane;
    Bytes row_small;
    Bytes row_overflow;
    Bytes val_small;
    Bytes val_overflow;

    row_small.reserve(n);
    val_small.reserve(n);

    if (col_monotonic) {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
        runs.reserve(128U);
        std::uint64_t cur_c = entries[spec.start_idx].col;
        std::uint64_t cur_len = 1U;
        for (std::size_t k = 1; k < n; ++k) {
            const std::uint64_t c = entries[spec.start_idx + k].col;
            if (c == cur_c) {
                ++cur_len;
            } else {
                runs.emplace_back(cur_c, cur_len);
                cur_c = c;
                cur_len = 1U;
            }
        }
        runs.emplace_back(cur_c, cur_len);

        put_varint(col_lane, runs.size());
        put_varint(col_lane, runs[0].second - 1U);
        for (std::size_t r = 1; r < runs.size(); ++r) {
            put_varint(col_lane, runs[r].first - runs[r - 1U].first - 1U);
            put_varint(col_lane, runs[r].second - 1U);
        }

        std::size_t idx = 0;
        for (std::size_t r = 0; r < runs.size(); ++r) {
            const std::size_t rlen = static_cast<std::size_t>(runs[r].second);
            put_varint(first_rows_lane, entries[spec.start_idx + idx].row);
            for (std::size_t j = 1; j < rlen; ++j) {
                const std::uint64_t prev_r = entries[spec.start_idx + idx + j - 1U].row;
                const std::uint64_t cur_r = entries[spec.start_idx + idx + j].row;
                std::uint64_t d = 0;
                if (row_order_mode == 0U) {
                    d = cur_r - prev_r - 1U;
                } else if (row_order_mode == 1U) {
                    d = prev_r - cur_r - 1U;
                } else {
                    d = zigzag_enc(static_cast<std::int64_t>(cur_r) - static_cast<std::int64_t>(prev_r));
                }
                if (d < 255U) {
                    row_small.push_back(static_cast<std::uint8_t>(d));
                } else {
                    row_small.push_back(255U);
                    put_varint(row_overflow, d - 255U);
                }
            }
            idx += rlen;
        }
    } else {
        put_varint(col_lane, entries[spec.start_idx].col);
        for (std::size_t k = 1; k < n; ++k) {
            const std::int64_t dc =
                static_cast<std::int64_t>(entries[spec.start_idx + k].col) -
                static_cast<std::int64_t>(entries[spec.start_idx + k - 1U].col);
            put_varint(col_lane, zigzag_enc(dc));
        }
        put_varint(first_rows_lane, entries[spec.start_idx].row);
        for (std::size_t k = 1; k < n; ++k) {
            const std::uint64_t prev_r = entries[spec.start_idx + k - 1U].row;
            const std::uint64_t cur_r = entries[spec.start_idx + k].row;
            std::uint64_t d = 0;
            if (row_order_mode == 0U) {
                d = cur_r - prev_r - 1U;
            } else if (row_order_mode == 1U) {
                d = prev_r - cur_r - 1U;
            } else {
                d = zigzag_enc(static_cast<std::int64_t>(cur_r) - static_cast<std::int64_t>(prev_r));
            }
            if (d < 255U) {
                row_small.push_back(static_cast<std::uint8_t>(d));
            } else {
                row_small.push_back(255U);
                put_varint(row_overflow, d - 255U);
            }
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t v = entries[spec.start_idx + k].val;
        const std::uint64_t u = all_positive
            ? (static_cast<std::uint64_t>(v) - 1U)
            : zigzag_enc(v);
        if (u < 255U) {
            val_small.push_back(static_cast<std::uint8_t>(u));
        } else {
            val_small.push_back(255U);
            put_varint(val_overflow, u - 255U);
        }
    }

    const LaneCompressOptions opts = modern_lane_opts(true, true);
    Bytes out;
    put_u8(out, flags);
    compress_lane(out, col_lane, opts);
    compress_lane(out, first_rows_lane, opts);
    compress_lane(out, row_small, opts);
    compress_lane(out, row_overflow, opts);
    compress_lane(out, val_small, opts);
    compress_lane(out, val_overflow, opts);

    if (has_eol_overrides) {
        Bytes eols(n);
        for (std::size_t k = 0; k < n; ++k) eols[k] = entries[spec.start_idx + k].eol;
        compress_lane(out, eols, opts);
    }
    if (has_line_patches) {
        Bytes patches;
        std::vector<std::size_t> patch_indices;
        for (std::size_t k = 0; k < n; ++k) {
            if (!entries[spec.start_idx + k].canonical) patch_indices.push_back(k);
        }
        put_varint(patches, patch_indices.size());
        std::size_t prev_idx = 0;
        for (std::size_t idx : patch_indices) {
            put_varint(patches, idx - prev_idx);
            prev_idx = idx;
            const auto& e = entries[spec.start_idx + idx];
            put_varint(patches, e.line_len);
            patches.insert(patches.end(),
                           raw_data.data() + e.line_off,
                           raw_data.data() + e.line_off + e.line_len);
        }
        compress_lane(out, patches, opts);
    }

    blk.payload = std::move(out);
    return blk;
}

struct BlockDirectoryEntry {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::uint64_t nnz = 0;
    std::uint64_t col_min = 0;
    std::uint64_t col_max = 0;
    std::uint64_t row_min = 0;
    std::uint64_t row_max = 0;
    std::array<std::uint8_t, kRowBitsetBytes> row_bitset{};
};

struct InnerDirectory {
    std::uint8_t subformat = 0;
    std::uint64_t raw_bytes = 0;
    std::uint64_t num_rows = 0;
    std::uint64_t num_cols = 0;
    std::uint64_t total_nnz = 0;
    std::uint8_t default_eol = 0;
    std::size_t header_blob_offset = 0;
    std::vector<BlockDirectoryEntry> blocks;
};

InnerDirectory parse_inner_directory(View inner, std::size_t base_offset) {
    need(inner.size() >= 5U && std::memcmp(inner.data(), kMagic.data(), 4U) == 0, "HSC1", "bad inner magic");
    need(inner[4] == kModeIndexed, "HSC1", "unexpected inner mode");
    BioReader r(inner, 5U, "HSC1");
    InnerDirectory dir{};
    dir.subformat = r.u8();
    need(dir.subformat <= 2U, "HSC1", "invalid subformat");
    dir.raw_bytes = r.varint(kMaxRawBytes);
    dir.num_rows = r.varint(kMaxIndexDim);
    dir.num_cols = r.varint(kMaxIndexDim);
    dir.total_nnz = r.varint(kMaxNnz);
    dir.default_eol = r.u8();
    need(dir.default_eol <= 1U, "HSC1", "invalid default EOL");

    dir.header_blob_offset = r.pos;
    // Skip header blob without decompressing it during inspect_sc_index
    const std::uint8_t htag = r.u8();
    (void)htag;
    const std::size_t hraw = static_cast<std::size_t>(r.varint(64U * 1024U * 1024U));
    (void)hraw;
    const std::size_t hcomp = static_cast<std::size_t>(r.varint(64U * 1024U * 1024U + 65536U));
    r.skip(hcomp);

    const std::size_t nblocks = static_cast<std::size_t>(r.varint(kMaxBlocks));
    if (dir.total_nnz == 0U) {
        need(nblocks == 0U, "HSC1", "non-zero blocks for empty matrix");
    } else {
        need(nblocks > 0U, "HSC1", "zero blocks for non-empty matrix");
    }

    dir.blocks.resize(nblocks);
    std::uint64_t sum_nnz = 0;
    std::uint64_t sum_raw = 0;
    for (std::size_t i = 0; i < nblocks; ++i) {
        auto& b = dir.blocks[i];
        b.raw_offset = r.varint(dir.raw_bytes);
        b.raw_size = r.varint(dir.raw_bytes);
        b.payload_size = r.varint(kMaxRawBytes);
        b.nnz = r.varint(kMaxBlockNnz);
        need(b.nnz >= 1U, "HSC1", "empty block in directory");
        b.col_min = r.varint(kMaxIndexDim);
        b.col_max = r.varint(kMaxIndexDim);
        need(b.col_min <= b.col_max, "HSC1", "invalid block col bounds");
        b.row_min = r.varint(kMaxIndexDim);
        b.row_max = r.varint(kMaxIndexDim);
        need(b.row_min <= b.row_max, "HSC1", "invalid block row bounds");
        const View bs = r.take(kRowBitsetBytes);
        std::memcpy(b.row_bitset.data(), bs.data(), kRowBitsetBytes);
        sum_nnz += b.nnz;
        need(sum_nnz <= dir.total_nnz, "HSC1", "block nnz sum exceeds total");
        sum_raw += b.raw_size;
        need(sum_raw <= dir.raw_bytes, "HSC1", "block raw_size sum exceeds raw_bytes");
    }
    need(sum_nnz == dir.total_nnz, "HSC1", "block nnz sum mismatch");

    std::size_t cur = r.pos;
    for (std::size_t i = 0; i < nblocks; ++i) {
        dir.blocks[i].payload_offset = base_offset + cur;
        need(dir.blocks[i].payload_size <= inner.size() - cur, "HSC1", "truncated block payload");
        cur += static_cast<std::size_t>(dir.blocks[i].payload_size);
    }
    need(cur == inner.size(), "HSC1", "trailing bytes after HSC1 blocks");
    return dir;
}

struct DecodedBlockData {
    std::vector<std::uint64_t> rows;
    std::vector<std::uint64_t> cols;
    std::vector<std::int64_t> vals;
    std::vector<std::uint8_t> eols;
    bool has_patches = false;
    std::vector<std::uint32_t> patch_idx;
    std::vector<std::string> patch_str;
};

DecodedBlockData decode_block_data(
    View block_blob,
    std::uint64_t expected_nnz,
    std::uint64_t col_min,
    std::uint64_t col_max,
    std::uint8_t default_eol) {
    need(expected_nnz >= 1U && expected_nnz <= kMaxBlockNnz, "HSC1", "invalid block nnz");
    const std::size_t n = static_cast<std::size_t>(expected_nnz);
    BioReader r(block_blob, 0U, "HSC1");
    const std::uint8_t flags = r.u8();
    const std::uint8_t row_order_mode = flags & kFlagRowModeMask;
    need(row_order_mode <= 2U, "HSC1", "invalid row_order_mode");
    const bool col_arbitrary = (flags & kFlagColArbitrary) != 0U;
    const bool all_positive = (flags & kFlagAllPositive) != 0U;
    const bool has_eol_overrides = (flags & kFlagHasEolOverrides) != 0U;
    const bool has_line_patches = (flags & kFlagHasLinePatches) != 0U;

    const std::size_t max_lane = std::max<std::size_t>(65536U, n * 16U + 4096U);
    const Bytes col_lane = decompress_lane(r, max_lane, BlobHeaderStyle::AlwaysWriteCompLen);
    const Bytes first_rows_lane = decompress_lane(r, max_lane, BlobHeaderStyle::AlwaysWriteCompLen);
    const Bytes row_small = decompress_lane(r, n + 64U, BlobHeaderStyle::AlwaysWriteCompLen);
    const Bytes row_overflow = decompress_lane(r, max_lane, BlobHeaderStyle::AlwaysWriteCompLen);
    const Bytes val_small = decompress_lane(r, n + 64U, BlobHeaderStyle::AlwaysWriteCompLen);
    const Bytes val_overflow = decompress_lane(r, max_lane, BlobHeaderStyle::AlwaysWriteCompLen);

    DecodedBlockData out{};
    out.rows.resize(n);
    out.cols.resize(n);
    out.vals.resize(n);
    out.eols.assign(n, default_eol);

    if (has_eol_overrides) {
        const Bytes eol_bytes = decompress_lane(r, n + 64U, BlobHeaderStyle::AlwaysWriteCompLen);
        need(eol_bytes.size() == n, "HSC1", "eol lane size mismatch");
        for (std::size_t k = 0; k < n; ++k) {
            need(eol_bytes[k] <= 2U, "HSC1", "invalid eol value");
            out.eols[k] = eol_bytes[k];
        }
    }

    if (has_line_patches) {
        out.has_patches = true;
        const Bytes patch_bytes = decompress_lane(r, 128ULL * 1024ULL * 1024ULL, BlobHeaderStyle::AlwaysWriteCompLen);
        BioReader pr(patch_bytes, 0U, "HSC1");
        const std::size_t np = static_cast<std::size_t>(pr.varint(n));
        out.patch_idx.reserve(np);
        out.patch_str.reserve(np);
        std::size_t cur_idx = 0;
        for (std::size_t p = 0; p < np; ++p) {
            const std::size_t delta = static_cast<std::size_t>(pr.varint(n));
            cur_idx += delta;
            need(cur_idx < n, "HSC1", "patch index out of range");
            out.patch_idx.push_back(static_cast<std::uint32_t>(cur_idx));
            out.patch_str.push_back(pr.take_str(16U * 1024U * 1024U));
        }
        pr.finish("trailing bytes in patch lane");
    }

    r.finish("trailing bytes in HSC1 block");

    BioReader cr(col_lane, 0U, "HSC1");
    BioReader fr(first_rows_lane, 0U, "HSC1");
    BioReader ror(row_overflow, 0U, "HSC1");
    BioReader vor(val_overflow, 0U, "HSC1");

    std::size_t rs_pos = 0;
    auto next_row_delta = [&]() -> std::uint64_t {
        need(rs_pos < row_small.size(), "HSC1", "truncated row_small lane");
        const std::uint8_t b = row_small[rs_pos++];
        if (b < 255U) return b;
        return 255U + ror.varint(kMaxIndexDim);
    };

    auto step_row = [&](std::uint64_t prev_r, std::uint64_t d) -> std::uint64_t {
        if (row_order_mode == 0U) {
            const std::uint64_t rval = prev_r + 1U + d;
            need(rval <= kMaxIndexDim, "HSC1", "row overflow");
            return rval;
        }
        if (row_order_mode == 1U) {
            need(prev_r >= 1U + d, "HSC1", "descending row underflow");
            return prev_r - 1U - d;
        }
        const std::int64_t sr = static_cast<std::int64_t>(prev_r) + zigzag_dec(d);
        need(sr >= 0 && static_cast<std::uint64_t>(sr) <= kMaxIndexDim, "HSC1", "zigzag row out of bounds");
        return static_cast<std::uint64_t>(sr);
    };

    if (!col_arbitrary) {
        const std::size_t nruns = static_cast<std::size_t>(cr.varint(n));
        need(nruns >= 1U && nruns <= n, "HSC1", "invalid run count");
        need(row_small.size() == n - nruns, "HSC1", "row_small size mismatch");

        std::uint64_t cur_col = col_min;
        std::size_t out_idx = 0;
        for (std::size_t run = 0; run < nruns; ++run) {
            if (run > 0U) {
                const std::uint64_t cd = cr.varint(kMaxIndexDim);
                cur_col += 1U + cd;
                need(cur_col <= col_max, "HSC1", "run col exceeds col_max");
            }
            const std::uint64_t rlen_m1 = cr.varint(n - out_idx);
            const std::size_t rlen = static_cast<std::size_t>(rlen_m1) + 1U;
            need(rlen <= n - out_idx, "HSC1", "run length exceeds block nnz");

            std::uint64_t cur_row = fr.varint(kMaxIndexDim);
            out.cols[out_idx] = cur_col;
            out.rows[out_idx] = cur_row;
            ++out_idx;
            for (std::size_t j = 1; j < rlen; ++j) {
                cur_row = step_row(cur_row, next_row_delta());
                out.cols[out_idx] = cur_col;
                out.rows[out_idx] = cur_row;
                ++out_idx;
            }
        }
        need(out_idx == n, "HSC1", "run total nnz mismatch");
    } else {
        need(row_small.size() == n - 1U, "HSC1", "row_small size mismatch");
        std::uint64_t cur_col = cr.varint(kMaxIndexDim);
        std::uint64_t cur_row = fr.varint(kMaxIndexDim);
        out.cols[0] = cur_col;
        out.rows[0] = cur_row;
        for (std::size_t k = 1; k < n; ++k) {
            const std::int64_t dc = cr.svarint();
            const std::int64_t nc = static_cast<std::int64_t>(cur_col) + dc;
            need(nc >= 0 && static_cast<std::uint64_t>(nc) <= kMaxIndexDim, "HSC1", "arbitrary col out of bounds");
            cur_col = static_cast<std::uint64_t>(nc);
            cur_row = step_row(cur_row, next_row_delta());
            out.cols[k] = cur_col;
            out.rows[k] = cur_row;
        }
    }

    cr.finish("trailing bytes in col lane");
    fr.finish("trailing bytes in first_rows lane");
    ror.finish("trailing bytes in row_overflow lane");
    need(rs_pos == row_small.size(), "HSC1", "unused bytes in row_small lane");

    need(val_small.size() == n, "HSC1", "val_small size mismatch");
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint8_t b = val_small[k];
        const std::uint64_t u = (b < 255U) ? b : (255U + vor.varint());
        if (all_positive) {
            need(u < static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
                 "HSC1", "positive val overflow");
            out.vals[k] = static_cast<std::int64_t>(u + 1U);
        } else {
            out.vals[k] = zigzag_dec(u);
        }
    }
    vor.finish("trailing bytes in val_overflow lane");
    return out;
}

void format_block_bytes(const DecodedBlockData& blk, Bytes& out) {
    const std::size_t n = blk.rows.size();
    std::size_t p_cursor = 0;
    for (std::size_t k = 0; k < n; ++k) {
        if (blk.has_patches && p_cursor < blk.patch_idx.size() && blk.patch_idx[p_cursor] == k) {
            const std::string& ps = blk.patch_str[p_cursor++];
            out.insert(out.end(), ps.begin(), ps.end());
        } else {
            append_u64_ascii(out, blk.rows[k]);
            out.push_back(' ');
            append_u64_ascii(out, blk.cols[k]);
            out.push_back(' ');
            append_i64_ascii(out, blk.vals[k]);
        }
        append_eol(out, blk.eols[k]);
    }
}

Bytes encode_plain_mtx(View raw, EncodeStats* stats) {
    need(!raw.empty() && raw.size() <= kMaxRawBytes, "HSC1", "input size out of bounds");

    std::size_t pos = 0;
    LineSpan ls{};
    need(next_line(raw, pos, ls), "HSC1", "empty MatrixMarket input");
    std::uint8_t subformat = 0;
    need(parse_banner_line(sv_of(raw, ls.off, ls.len), subformat), "HSC1", "invalid MatrixMarket banner");
    std::uint8_t header_eol = ls.has_nl() ? ls.eol : 0U;

    bool saw_dims = false;
    std::uint64_t num_rows = 0;
    std::uint64_t num_cols = 0;
    std::uint64_t nnz = 0;
    std::vector<std::string_view> tok;
    while (next_line(raw, pos, ls)) {
        const std::string_view sv = sv_of(raw, ls.off, ls.len);
        if (!sv.empty() && sv[0] == '%') continue;
        split_ws(sv, tok);
        need(tok.size() == 3U, "HSC1", "invalid MatrixMarket dimensions line");
        need(parse_u64_permissive(tok[0], num_rows) &&
                 parse_u64_permissive(tok[1], num_cols) &&
                 parse_u64_permissive(tok[2], nnz),
             "HSC1", "invalid dimensions integers");
        need(num_rows <= kMaxIndexDim && num_cols <= kMaxIndexDim && nnz <= kMaxNnz,
             "HSC1", "dimensions exceed HSC1 bounds");
        if (ls.has_nl()) header_eol = ls.eol;
        saw_dims = true;
        break;
    }
    need(saw_dims, "HSC1", "missing MatrixMarket dimensions line");

    const std::size_t header_end = pos;
    const View header_raw = raw.subspan(0U, header_end);

    std::vector<ParsedEntry> entries;
    entries.resize(static_cast<std::size_t>(nnz));
    std::uint8_t default_eol = header_eol;
    bool set_default_eol = false;

    for (std::uint64_t i = 0; i < nnz; ++i) {
        need(next_line(raw, pos, ls), "HSC1", "truncated coordinate records");
        if (!set_default_eol && ls.has_nl()) {
            default_eol = ls.eol;
            set_default_eol = true;
        }
        auto& e = entries[static_cast<std::size_t>(i)];
        need(parse_coord_line(sv_of(raw, ls.off, ls.len), e.row, e.col, e.val, e.canonical),
             "HSC1", "invalid coordinate record");
        need(ls.off <= std::numeric_limits<std::uint32_t>::max() &&
                 ls.len <= std::numeric_limits<std::uint32_t>::max(),
             "HSC1", "line offset exceeds 32-bit span");
        e.line_off = static_cast<std::uint32_t>(ls.off);
        e.line_len = static_cast<std::uint32_t>(ls.len);
        e.eol = ls.eol;
    }
    need(pos == raw.size(), "HSC1", "trailing data after MatrixMarket records");

    // Partition into column-aligned blocks
    std::vector<BlockSpec> specs;
    if (nnz > 0U) {
        std::size_t b_start = 0;
        std::size_t raw_start = header_end;
        for (std::size_t i = 1; i < entries.size(); ++i) {
            const std::size_t cur_len = i - b_start;
            const bool col_boundary = (entries[i].col != entries[i - 1U].col);
            if ((cur_len >= kTargetBlockNnz && col_boundary) || cur_len >= kMaxBlockNnz) {
                const std::size_t b_raw_end = static_cast<std::size_t>(entries[i].line_off);
                specs.push_back({b_start, i, raw_start, b_raw_end - raw_start});
                b_start = i;
                raw_start = b_raw_end;
            }
        }
        specs.push_back({b_start, entries.size(), raw_start, raw.size() - raw_start});
        need(specs.size() <= kMaxBlocks, "HSC1", "too many blocks");
    }

    std::vector<EncodedBlock> encoded(specs.size());
    if (specs.size() >= 2U) {
        parallel_for(specs.size(), [&](std::size_t bi) {
            encoded[bi] = encode_one_block(raw, entries.data(), specs[bi], num_rows, default_eol);
        });
    } else if (specs.size() == 1U) {
        encoded[0] = encode_one_block(raw, entries.data(), specs[0], num_rows, default_eol);
    }

    BioWriter w;
    w.magic4(kMagic);
    w.u8(kModeIndexed);
    w.u8(subformat);
    w.varint(raw.size());
    w.varint(num_rows);
    w.varint(num_cols);
    w.varint(nnz);
    w.u8(default_eol);
    compress_lane(w.buf, header_raw, modern_lane_opts(true, false));

    w.varint(encoded.size());
    for (const auto& b : encoded) {
        w.varint(b.raw_offset);
        w.varint(b.raw_size);
        w.varint(b.payload.size());
        w.varint(b.nnz);
        w.varint(b.col_min);
        w.varint(b.col_max);
        w.varint(b.row_min);
        w.varint(b.row_max);
        w.bytes(View(b.row_bitset.data(), b.row_bitset.size()));
    }
    for (const auto& b : encoded) {
        w.bytes(b.payload);
    }

    Bytes out = w.take_bytes();
    if (stats) {
        stats->raw_bytes = raw.size();
        stats->encoded_bytes = out.size();
        stats->num_rows = num_rows;
        stats->num_cols = num_cols;
        stats->nnz = nnz;
        stats->is_gzip = false;
    }
    return out;
}

Bytes decode_inner_mtx(View inner) {
    const InnerDirectory dir = parse_inner_directory(inner, 0U);
    BioReader hr(inner, dir.header_blob_offset, "HSC1");
    const Bytes header_raw = decompress_lane(hr, 64U * 1024U * 1024U, BlobHeaderStyle::AlwaysWriteCompLen);

    const std::size_t nblocks = dir.blocks.size();
    std::vector<Bytes> block_outs(nblocks);
    if (nblocks >= 2U) {
        parallel_for(nblocks, [&](std::size_t bi) {
            const auto& bm = dir.blocks[bi];
            const View blob = inner.subspan(
                static_cast<std::size_t>(bm.payload_offset),
                static_cast<std::size_t>(bm.payload_size));
            const DecodedBlockData dec = decode_block_data(blob, bm.nnz, bm.col_min, bm.col_max, dir.default_eol);
            Bytes bout;
            bout.reserve(static_cast<std::size_t>(bm.raw_size));
            format_block_bytes(dec, bout);
            need(bout.size() == bm.raw_size, "HSC1", "decoded block byte length mismatch");
            block_outs[bi] = std::move(bout);
        });
    } else if (nblocks == 1U) {
        const auto& bm = dir.blocks[0];
        const View blob = inner.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        const DecodedBlockData dec = decode_block_data(blob, bm.nnz, bm.col_min, bm.col_max, dir.default_eol);
        block_outs[0].reserve(static_cast<std::size_t>(bm.raw_size));
        format_block_bytes(dec, block_outs[0]);
        need(block_outs[0].size() == bm.raw_size, "HSC1", "decoded block byte length mismatch");
    }

    Bytes out;
    out.reserve(static_cast<std::size_t>(dir.raw_bytes));
    out.insert(out.end(), header_raw.begin(), header_raw.end());
    for (const auto& bo : block_outs) {
        out.insert(out.end(), bo.begin(), bo.end());
    }
    need(out.size() == dir.raw_bytes, "HSC1", "decoded matrix size mismatch");
    return out;
}

enum class QueryAxis : std::uint8_t {
    Any = 0,
    Col = 1,
    Row = 2,
    Invalid = 3,
};

QueryAxis classify_query_axis(std::string_view key, std::uint64_t pos_start, std::uint64_t pos_end) noexcept {
    if (key == "col" || key == "cell") return QueryAxis::Col;
    if (key == "row" || key == "gene") return QueryAxis::Row;
    if (key.empty()) {
        return (pos_start > 0U || pos_end > 0U) ? QueryAxis::Col : QueryAxis::Any;
    }
    return QueryAxis::Invalid;
}

bool sc_block_matches(
    const BlockDirectoryEntry& bm,
    std::uint64_t num_rows,
    QueryAxis axis,
    std::uint64_t pos_start,
    std::uint64_t pos_end,
    bool has_exact_row,
    std::uint64_t exact_row) noexcept {
    if (axis == QueryAxis::Invalid) return false;
    if (axis == QueryAxis::Col) {
        if (pos_start > 0U && bm.col_max < pos_start) return false;
        if (pos_end > 0U && bm.col_min > pos_end) return false;
    } else if (axis == QueryAxis::Row) {
        if (pos_start > 0U && bm.row_max < pos_start) return false;
        if (pos_end > 0U && bm.row_min > pos_end) return false;
        if (pos_start > 0U || pos_end > 0U) {
            const std::uint64_t lo = (pos_start > 0U) ? std::max(pos_start, bm.row_min) : bm.row_min;
            const std::uint64_t hi = (pos_end > 0U) ? std::min(pos_end, bm.row_max) : bm.row_max;
            if (lo > hi) return false;
            const std::size_t blo = row_bucket(lo, num_rows);
            const std::size_t bhi = row_bucket(hi, num_rows);
            if (!bitset_any_in_range(bm.row_bitset, blo, bhi)) return false;
        }
    }
    if (has_exact_row) {
        if (exact_row < bm.row_min || exact_row > bm.row_max) return false;
        const std::size_t b = row_bucket(exact_row, num_rows);
        if (!bitset_any_in_range(bm.row_bitset, b, b)) return false;
    }
    return true;
}

bool sniff_gzip_mtx(View data) noexcept {
    Bytes pref = peek_gzip_prefix(data, 16384U, 16U, true);
    if (pref.empty()) pref = inflate_gzip_prefix_fast(data, 16384U);
    return !pref.empty() && sniff_plain_mtx(pref, true);
}

}  // namespace

bool is_sc_candidate(std::span<const std::uint8_t> data) noexcept {
    try {
        if (data.size() < 18U || data.size() > kMaxRawBytes) return false;
        if (data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U) {
            return sniff_gzip_mtx(data);
        }
        return sniff_plain_mtx(data, false);
    } catch (...) {
        return false;
    }
}

bool is_sc_stream(std::span<const std::uint8_t> prefix) noexcept {
    try {
        if (prefix.size() < 18U) return false;
        if (prefix[0] == 0x1FU && prefix[1] == 0x8BU && prefix[2] == 0x08U) {
            return sniff_gzip_mtx(prefix);
        }
        return sniff_plain_mtx(prefix, true);
    } catch (...) {
        return false;
    }
}

std::vector<std::uint8_t> encode_sc(std::span<const std::uint8_t> raw, EncodeStats* stats) {
    if (stats) *stats = {};
    need(!raw.empty() && raw.size() <= kMaxRawBytes, "HSC1", "input size out of bounds");

    if (raw.size() >= 18U && raw[0] == 0x1FU && raw[1] == 0x8BU && raw[2] == 0x08U) {
        const GzipLimits lim = sc_gzip_limits();
        const GzipAnalyzedStream analyzed = GzipReplayEnvelope::analyze_all(raw, lim);
        EncodeStats inner_stats{};
        const Bytes inner = encode_plain_mtx(analyzed.inflated, &inner_stats);
        Bytes out;
        GzipReplayEnvelope::write_envelope(out, kMagic, kModeGzip, analyzed, raw, inner, lim);
        if (stats) {
            *stats = inner_stats;
            stats->raw_bytes = raw.size();
            stats->encoded_bytes = out.size();
            stats->is_gzip = true;
        }
        return out;
    }

    return encode_plain_mtx(raw, stats);
}

std::vector<std::uint8_t> decode_sc(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), kMagic.data(), 4U) == 0,
         "HSC1", "invalid HSC1 magic");
    const std::uint8_t mode = payload[4];
    if (mode == kModeIndexed) {
        return decode_inner_mtx(payload);
    }
    if (mode == kModeGzip) {
        BioReader r(payload, 5U, "HSC1");
        return GzipReplayEnvelope::decode_envelope(
            r,
            [](View inner) { return decode_inner_mtx(inner); },
            sc_gzip_limits());
    }
    fail("HSC1", "unknown HSC1 mode");
}

BioIndexSummary inspect_sc_index(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), kMagic.data(), 4U) == 0,
         "HSC1", "invalid HSC1 magic");
    const std::uint8_t mode = payload[4];
    bool is_gz = false;
    View inner = payload;
    if (mode == kModeGzip) {
        is_gz = true;
        inner = GzipReplayEnvelope::unwrap_inner(payload, kMagic, kModeGzip, sc_gzip_limits());
    } else {
        need(mode == kModeIndexed, "HSC1", "unknown HSC1 mode");
    }

    const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
    const InnerDirectory dir = parse_inner_directory(inner, base_off);

    BioIndexSummary s{};
    s.indexed = true;
    s.is_gzip_wrapped = is_gz;
    s.subformat = dir.subformat;
    s.raw_bytes = dir.raw_bytes;
    s.compressed_bytes = payload.size();
    s.total_records = dir.total_nnz;
    s.num_blocks = dir.blocks.size();
    s.dict_keys = {"col", "row"};

    std::uint64_t g_col_min = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t g_col_max = 0;
    std::uint64_t g_row_min = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t g_row_max = 0;
    s.blocks.reserve(dir.blocks.size());
    for (const auto& b : dir.blocks) {
        BioBlockMeta bm{};
        bm.raw_offset = b.raw_offset;
        bm.raw_size = b.raw_size;
        bm.payload_offset = b.payload_offset;
        bm.payload_size = b.payload_size;
        bm.record_count = b.nnz;
        bm.ranges.push_back({"col", b.col_min, b.col_max});
        bm.ranges.push_back({"row", b.row_min, b.row_max});
        s.blocks.push_back(std::move(bm));
        g_col_min = std::min(g_col_min, b.col_min);
        g_col_max = std::max(g_col_max, b.col_max);
        g_row_min = std::min(g_row_min, b.row_min);
        g_row_max = std::max(g_row_max, b.row_max);
    }
    if (dir.blocks.empty()) {
        s.key_ranges.push_back({"col", 0U, dir.num_cols});
        s.key_ranges.push_back({"row", 0U, dir.num_rows});
    } else {
        s.key_ranges.push_back({"col", g_col_min, g_col_max});
        s.key_ranges.push_back({"row", g_row_min, g_row_max});
    }
    return s;
}

BioQueryResult query_sc_payload(std::span<const std::uint8_t> payload, const BioQuerySpec& q) {
    BioQueryResult res{};
    res.index = inspect_sc_index(payload);

    View inner = payload;
    if (payload[4] == kModeGzip) {
        inner = GzipReplayEnvelope::unwrap_inner(payload, kMagic, kModeGzip, sc_gzip_limits());
    }
    const std::size_t base_off = static_cast<std::size_t>(inner.data() - payload.data());
    const InnerDirectory dir = parse_inner_directory(inner, base_off);

    if (q.include_header) {
        BioReader hr(inner, dir.header_blob_offset, "HSC1");
        const Bytes header_raw = decompress_lane(hr, 64U * 1024U * 1024U, BlobHeaderStyle::AlwaysWriteCompLen);
        std::size_t hpos = 0;
        LineSpan hls{};
        while (next_line(header_raw, hpos, hls)) {
            res.header_lines.emplace_back(sv_of(header_raw, hls.off, hls.len));
        }
    }
    if (q.info_only) return res;

    const QueryAxis axis = classify_query_axis(q.key, q.pos_start, q.pos_end);
    if (axis == QueryAxis::Invalid) return res;

    bool has_min_count = false;
    std::int64_t min_count = 0;
    bool has_exact_row = false;
    std::uint64_t exact_row = 0;
    bool has_substr_filter = false;

    if (!q.filter_token.empty()) {
        const std::string_view ft(q.filter_token);
        if (ft.size() > 10U && ft.substr(0, 10) == "min_count=") {
            need(parse_i64_strict(ft.substr(10U), min_count) ||
                     parse_i64_permissive(ft.substr(10U), min_count),
                 "HSC1", "invalid min_count filter");
            has_min_count = true;
        } else if (parse_u64_strict(ft, exact_row) && exact_row <= kMaxIndexDim) {
            has_exact_row = true;
        } else {
            has_substr_filter = true;
        }
    }

    const std::size_t max_rows = (q.limit == 0U) ? 100000U : q.limit;

    for (const auto& bm : dir.blocks) {
        if (!sc_block_matches(bm, dir.num_rows, axis, q.pos_start, q.pos_end, has_exact_row, exact_row)) {
            continue;
        }
        const View blob = payload.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        const DecodedBlockData dec = decode_block_data(blob, bm.nnz, bm.col_min, bm.col_max, dir.default_eol);
        ++res.blocks_decoded;
        res.raw_bytes_decoded += bm.raw_size;

        const std::size_t n = dec.rows.size();
        std::size_t p_cursor = 0;
        Bytes line_bytes;
        line_bytes.reserve(64U);
        for (std::size_t k = 0; k < n; ++k) {
            const bool is_patched =
                (dec.has_patches && p_cursor < dec.patch_idx.size() && dec.patch_idx[p_cursor] == k);
            const std::string* patched_str = is_patched ? &dec.patch_str[p_cursor++] : nullptr;

            const std::uint64_t r = dec.rows[k];
            const std::uint64_t c = dec.cols[k];
            const std::int64_t v = dec.vals[k];

            if (axis == QueryAxis::Col) {
                if (q.pos_start > 0U && c < q.pos_start) continue;
                if (q.pos_end > 0U && c > q.pos_end) continue;
            } else if (axis == QueryAxis::Row) {
                if (q.pos_start > 0U && r < q.pos_start) continue;
                if (q.pos_end > 0U && r > q.pos_end) continue;
            }
            if (has_exact_row && r != exact_row) continue;
            if (has_min_count && v < min_count) continue;

            auto build_line = [&]() -> std::string {
                if (patched_str) return *patched_str;
                line_bytes.clear();
                append_u64_ascii(line_bytes, r);
                line_bytes.push_back(' ');
                append_u64_ascii(line_bytes, c);
                line_bytes.push_back(' ');
                append_i64_ascii(line_bytes, v);
                return std::string(reinterpret_cast<const char*>(line_bytes.data()), line_bytes.size());
            };

            if (has_substr_filter) {
                const std::string s = build_line();
                if (s.find(q.filter_token) == std::string::npos) continue;
                ++res.records_matched;
                if (res.matched_lines.size() < max_rows) {
                    res.matched_lines.push_back(s);
                } else {
                    res.truncated = true;
                }
            } else {
                ++res.records_matched;
                if (res.matched_lines.size() < max_rows) {
                    res.matched_lines.push_back(build_line());
                } else {
                    res.truncated = true;
                }
            }
        }
        if (res.truncated) break;
    }

    return res;
}

}  // namespace halo::sc
