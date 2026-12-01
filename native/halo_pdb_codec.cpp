#include "halo_pdb_codec.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace halo::pdb {
namespace {

using halo::bio_common::BioBlockMeta;
using halo::bio_common::BioIndexSummary;
using halo::bio_common::BioQueryResult;
using halo::bio_common::BioQuerySpec;
using halo::bio_common::BioRange;
using halo::bio_common::BioReader;
using halo::bio_common::BioWriter;
using halo::bio_common::BitPacker;
using halo::bio_common::BitUnpacker;
using halo::bio_common::BlobHeaderStyle;
using halo::bio_common::Bytes;
using halo::bio_common::GzipLimits;
using halo::bio_common::GzipReplayEnvelope;
using halo::bio_common::LaneCompressOptions;
using halo::bio_common::LineSpan;
using halo::bio_common::StringDict;
using halo::bio_common::View;
using halo::bio_common::append_eol;
using halo::bio_common::append_fixed_decimal;
using halo::bio_common::append_i64_ascii;
using halo::bio_common::block_overlaps_query;
using halo::bio_common::compress_lane;
using halo::bio_common::decompress_lane;
using halo::bio_common::deserialize_dict;
using halo::bio_common::fail;
using halo::bio_common::modern_lane_opts;
using halo::bio_common::need;
using halo::bio_common::next_line;
using halo::bio_common::parallel_for;
using halo::bio_common::parse_fixed_decimal_strict;
using halo::bio_common::parse_i64_strict;
using halo::bio_common::peek_gzip_prefix;
using halo::bio_common::put_u8;
using halo::bio_common::put_varint;
using halo::bio_common::sv_of;
using halo::bio_common::zigzag_dec;
using halo::bio_common::zigzag_enc;

constexpr const char* kTag = "HPD1";
constexpr std::uint8_t kModeIndexed = 0;
constexpr std::uint8_t kModeGzip = 1;

constexpr std::uint8_t kSubMmcif = 1;
constexpr std::uint8_t kSubPdb = 2;

constexpr std::size_t kAtomsPerBlock = 4096U;
constexpr std::uint64_t kMaxRawBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxStreamRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxAtoms = 64ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxBlocks = 65536U;
constexpr std::size_t kMaxCols = 512U;
constexpr std::size_t kMaxChains = 65536U;
constexpr std::size_t kMaxDictEntries = 1048576U;

enum class ColMode : std::uint8_t {
    Const = 1,
    Copy = 2,
    FixedDecimal = 3,
    IntDelta = 4,
    DictRle = 5,
    DictRaw = 6,
    Periodic = 7,
};

LaneCompressOptions lane_opts() noexcept {
    return modern_lane_opts(true, true);
}

bool has_gzip_magic(View data) noexcept {
    return data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U;
}

std::string_view trim_left_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1U);
    return sv;
}

std::string_view trim_ws(std::string_view sv) noexcept {
    sv = trim_left_ws(sv);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1U);
    return sv;
}

bool starts_with_kw(std::string_view trimmed, std::string_view kw) noexcept {
    if (trimmed.size() < kw.size() || trimmed.substr(0, kw.size()) != kw) return false;
    if (trimmed.size() == kw.size()) return true;
    const char next = trimmed[kw.size()];
    return next == ' ' || next == '\t';
}

bool is_mmcif_table_stop(std::string_view line) noexcept {
    const std::string_view t = trim_left_ws(line);
    if (t.empty()) return true;
    if (t[0] == '#' || t[0] == '_' || t[0] == ';') return true;
    return starts_with_kw(t, "loop_") || starts_with_kw(t, "data_") ||
           starts_with_kw(t, "save_") || starts_with_kw(t, "stop_") ||
           starts_with_kw(t, "global_");
}

bool is_valid_mmcif_tag(std::string_view trimmed) noexcept {
    if (trimmed.size() < 4U || trimmed[0] != '_') return false;
    const std::size_t dot = trimmed.find('.');
    if (dot == std::string_view::npos || dot == 1U || dot + 1U >= trimmed.size()) return false;
    for (char c : trimmed) {
        if (c <= ' ' || c > '~') return false;
    }
    return true;
}

bool is_pdb_record_prefix(std::string_view line) noexcept {
    if (line.size() < 6U) return false;
    const std::string_view p = line.substr(0, 6);
    static constexpr std::array<std::string_view, 51> kPrefixes = {
        "HEADER", "OBSLTE", "TITLE ", "SPLIT ", "CAVEAT", "COMPND", "SOURCE", "KEYWDS",
        "EXPDTA", "NUMMDL", "MDLTYP", "AUTHOR", "REVDAT", "SPRSDE", "JRNL  ", "REMARK",
        "DBREF ", "DBREF1", "DBREF2", "SEQADV", "SEQRES", "MODRES", "HET   ", "HETNAM",
        "HETSYN", "FORMUL", "HELIX ", "SHEET ", "SSBOND", "LINK  ", "CISPEP", "SITE  ",
        "CRYST1", "ORIGX1", "ORIGX2", "ORIGX3", "SCALE1", "SCALE2", "SCALE3", "MTRIX1",
        "MTRIX2", "MTRIX3", "MODEL ", "ATOM  ", "ANISOU", "TER   ", "HETATM", "ENDMDL",
        "CONECT", "MASTER", "END   ",
    };
    for (const auto& kw : kPrefixes) {
        if (p == kw) return true;
    }
    return false;
}

bool is_pdb_atom_line(std::string_view line) noexcept {
    return line.size() >= 6U &&
           (line.substr(0, 6) == "ATOM  " || line.substr(0, 6) == "HETATM");
}

std::uint8_t detect_plain_subformat(View data) noexcept {
    if (data.empty()) return 0U;
    const std::size_t nul_check = std::min<std::size_t>(data.size(), 4096U);
    if (std::memchr(data.data(), '\0', nul_check) != nullptr) return 0U;

    std::size_t pos = 0;
    std::size_t lines_seen = 0;
    bool seen_data = false;
    bool seen_cif_tag = false;
    bool seen_atom_site = false;

    std::size_t pdb_lines = 0;
    std::size_t pdb_strong = 0;
    std::size_t pdb_atom = 0;
    bool pdb_bad_line = false;

    LineSpan ls{};
    while (pos < data.size() && lines_seen < 400U && pos < 32768U) {
        if (!next_line(data, pos, ls)) break;
        ++lines_seen;
        const std::string_view line = sv_of(data, ls.off, ls.len);
        const std::string_view tr = trim_ws(line);

        if (!tr.empty() && tr[0] != '#') {
            if (tr.size() > 5U && tr.substr(0, 5) == "data_") {
                seen_data = true;
            } else {
                const std::size_t sp = tr.find_first_of(" \t");
                const std::string_view first_tok = (sp == std::string_view::npos) ? tr : tr.substr(0, sp);
                if (is_valid_mmcif_tag(first_tok)) {
                    seen_cif_tag = true;
                    if (first_tok.size() > 11U && first_tok.substr(0, 11) == "_atom_site.") {
                        seen_atom_site = true;
                    }
                }
            }
        }

        if (!pdb_bad_line && pdb_lines < 64U) {
            if (line.size() > 82U || !is_pdb_record_prefix(line)) {
                pdb_bad_line = true;
            } else {
                ++pdb_lines;
                const std::string_view p6 = line.substr(0, 6);
                if (p6 == "ATOM  " || p6 == "HETATM") {
                    if (line.size() >= 54U) {
                        ++pdb_atom;
                        ++pdb_strong;
                    } else {
                        pdb_bad_line = true;
                    }
                } else if (p6 == "HEADER" || p6 == "CRYST1" || p6 == "SEQRES" ||
                           p6 == "COMPND" || p6 == "DBREF " || p6 == "REMARK" ||
                           p6 == "TITLE " || p6 == "MODEL ") {
                    ++pdb_strong;
                }
            }
        }
    }

    if ((seen_data && seen_cif_tag) || seen_atom_site) return kSubMmcif;
    if (!pdb_bad_line && pdb_lines >= 1U &&
        (pdb_atom >= 1U || (pdb_lines >= 2U && pdb_strong >= 2U))) {
        return kSubPdb;
    }
    return 0U;
}

void skip_lane(BioReader& r, std::size_t max_raw) {
    (void)r.u8();
    (void)r.varint(max_raw);
    const std::size_t comp_len = static_cast<std::size_t>(r.varint(max_raw + 65536U));
    r.skip(comp_len);
}

// Parse right-aligned integer field of exact width (strictly bijective with format_right_i64).
bool parse_right_i64(std::string_view field, std::int64_t& out) noexcept {
    std::size_t lead = 0;
    while (lead < field.size() && field[lead] == ' ') ++lead;
    if (lead >= field.size()) return false;
    return parse_i64_strict(field.substr(lead), out);
}

void append_right_i64(Bytes& out, std::int64_t val, std::size_t width) {
    Bytes tmp;
    append_i64_ascii(tmp, val);
    need(tmp.size() <= width, kTag, "pdb integer field overflow");
    out.insert(out.end(), width - tmp.size(), static_cast<std::uint8_t>(' '));
    out.insert(out.end(), tmp.begin(), tmp.end());
}

// Parse right-aligned fixed-point decimal field of exact width (strictly bijective).
bool parse_right_fixed_decimal(std::string_view field, unsigned scale, std::int64_t& out) noexcept {
    std::size_t lead = 0;
    while (lead < field.size() && field[lead] == ' ') ++lead;
    if (lead >= field.size()) return false;
    return parse_fixed_decimal_strict(field.substr(lead), scale, out);
}

void append_right_fixed_decimal(Bytes& out, std::int64_t val, unsigned scale, std::size_t width) {
    Bytes tmp;
    append_fixed_decimal(tmp, val, scale);
    need(tmp.size() <= width, kTag, "pdb decimal field overflow");
    out.insert(out.end(), width - tmp.size(), static_cast<std::uint8_t>(' '));
    out.insert(out.end(), tmp.begin(), tmp.end());
}

std::uint8_t select_byte_width(std::uint64_t max_zz) noexcept {
    if (max_zz <= 0xFFULL) return 1U;
    if (max_zz <= 0xFFFFULL) return 2U;
    if (max_zz <= 0xFFFFFFULL) return 3U;
    if (max_zz <= 0xFFFFFFFFULL) return 4U;
    return 8U;
}

// Pure-integer spatiotemporal coordinate predictor for multi-model conformational ensembles.
// Modes:
//   0: 1D spatial chain delta:      v[i-1]
//   1: prev-model temporal delta:   v[i - S]
//   2: ref-model0 temporal delta:   v[i % S]
//   3: 2D parallelogram prev-model: v[i-1] + (v[i - S] - v[i - S - 1])
//   4: 2D parallelogram ref-model0: v[i-1] + (v[i % S] - v[(i % S) - 1])
inline std::int64_t predict_coord_val(
    std::uint8_t pred_mode,
    std::size_t i,
    std::size_t stride,
    const std::vector<std::int64_t>& vals
) noexcept {
    if (i == 0U) return 0;
    if (pred_mode == 0U || stride == 0U || i < stride) return vals[i - 1U];
    if (pred_mode == 1U) return vals[i - stride];
    if (pred_mode == 2U) return vals[i % stride];
    if (pred_mode == 3U) {
        if ((i % stride) == 0U) return vals[i - stride];
        return vals[i - 1U] + (vals[i - stride] - vals[i - stride - 1U]);
    }
    // pred_mode == 4U
    const std::size_t r = i % stride;
    if (r == 0U) return vals[0];
    return vals[i - 1U] + (vals[r] - vals[r - 1U]);
}

inline unsigned u64_bit_width(std::uint64_t x) noexcept {
    unsigned w = 1U;
    while (x >= (std::uint64_t{1} << w) && w < 64U) ++w;
    return w;
}

template <typename ParseFn>
void encode_fixed_decimal_values(
    BioWriter& w,
    const std::vector<std::string_view>& vals,
    unsigned scale,
    ParseFn&& parse_fn,
    std::size_t model_stride = 0U
) {
    const std::size_t n = vals.size();
    std::vector<std::int64_t> parsed(n, 0);
    BitPacker ok_bits;
    Bytes fb_raw;
    std::size_t fb_count = 0;

    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t v = 0;
        const bool ok = parse_fn(vals[i], scale, v);
        ok_bits.push(ok);
        if (ok) {
            parsed[i] = v;
        } else {
            ++fb_count;
            put_varint(fb_raw, vals[i].size());
            fb_raw.insert(fb_raw.end(), vals[i].begin(), vals[i].end());
        }
    }
    ok_bits.flush();

    std::uint8_t best_pred = 0U;
    if (fb_count == 0U && model_stride >= 8U && model_stride < n) {
        std::uint64_t best_cost = std::numeric_limits<std::uint64_t>::max();
        for (std::uint8_t pm = 0U; pm <= 4U; ++pm) {
            std::uint64_t cost = 0U;
            for (std::size_t i = 0; i < n; ++i) {
                const std::int64_t d = parsed[i] - predict_coord_val(pm, i, model_stride, parsed);
                cost += u64_bit_width(zigzag_enc(d));
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_pred = pm;
            }
        }
    }

    std::vector<std::uint64_t> zz(n, 0U);
    std::uint64_t max_zz = 0;
    if (best_pred == 0U) {
        std::int64_t prev = 0;
        BitUnpacker ok_scan{ok_bits.bytes, 0, 0, kTag};
        for (std::size_t i = 0; i < n; ++i) {
            const bool ok = (fb_count > 0U) ? ok_scan.next() : true;
            if (ok) {
                const std::int64_t delta = parsed[i] - prev;
                prev = parsed[i];
                const std::uint64_t z = zigzag_enc(delta);
                zz[i] = z;
                if (z > max_zz) max_zz = z;
            }
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t delta = parsed[i] - predict_coord_val(best_pred, i, model_stride, parsed);
            const std::uint64_t z = zigzag_enc(delta);
            zz[i] = z;
            if (z > max_zz) max_zz = z;
        }
    }

    const std::uint8_t bw = select_byte_width(max_zz);
    w.u8(static_cast<std::uint8_t>((scale & 0x0FU) | (best_pred << 4U)));
    if (best_pred > 0U) {
        w.varint(model_stride);
    }
    w.u8(bw);

    const LaneCompressOptions opts = lane_opts();
    Bytes plane(n);
    for (std::uint8_t b = 0; b < bw; ++b) {
        const unsigned shift = static_cast<unsigned>(b) * 8U;
        for (std::size_t i = 0; i < n; ++i) {
            plane[i] = static_cast<std::uint8_t>((zz[i] >> shift) & 0xFFU);
        }
        compress_lane(w.buf, plane, opts);
    }

    w.u8(fb_count > 0U ? 1U : 0U);
    if (fb_count > 0U) {
        compress_lane(w.buf, ok_bits.bytes, opts);
        compress_lane(w.buf, fb_raw, opts);
    }
}

template <typename AppendFn>
std::vector<std::string> decode_fixed_decimal_values(
    BioReader& r,
    std::size_t n,
    AppendFn&& append_fn
) {
    const std::uint8_t scale_byte = r.u8();
    const unsigned scale = scale_byte & 0x0FU;
    const std::uint8_t pred_mode = static_cast<std::uint8_t>(scale_byte >> 4U);
    need(scale >= 1U && scale <= 6U, kTag, "invalid fixed decimal scale");
    need(pred_mode <= 4U, kTag, "invalid fixed decimal pred_mode");
    std::size_t stride = 0U;
    if (pred_mode > 0U) {
        stride = static_cast<std::size_t>(r.varint(n));
        need(stride >= 1U && stride < n, kTag, "invalid fixed decimal stride");
    }
    const std::uint8_t bw = r.u8();
    need(bw == 1U || bw == 2U || bw == 3U || bw == 4U || bw == 8U, kTag, "invalid byte width");

    std::vector<std::uint64_t> zz(n, 0U);
    for (std::uint8_t b = 0; b < bw; ++b) {
        const Bytes plane = decompress_lane(r, n);
        need(plane.size() == n, kTag, "byte plane size mismatch");
        const unsigned shift = static_cast<unsigned>(b) * 8U;
        for (std::size_t i = 0; i < n; ++i) {
            zz[i] |= static_cast<std::uint64_t>(plane[i]) << shift;
        }
    }

    const bool has_fb = (r.u8() != 0U);
    need(!(pred_mode > 0U && has_fb), kTag, "spatiotemporal pred_mode incompatible with fallback");
    Bytes ok_bytes;
    Bytes fb_raw;
    if (has_fb) {
        ok_bytes = decompress_lane(r, (n + 7U) / 8U + 16U);
        need(ok_bytes.size() == (n + 7U) / 8U, kTag, "ok bitset size mismatch");
        fb_raw = decompress_lane(r, kMaxRawBytes);
    }
    BitUnpacker ok_bits{ok_bytes, 0, 0, kTag};
    BioReader fbr(fb_raw, 0, kTag);

    std::vector<std::string> out(n);
    Bytes tmp;
    if (pred_mode == 0U) {
        std::int64_t prev = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const bool ok = has_fb ? ok_bits.next() : true;
            if (ok) {
                const std::int64_t delta = zigzag_dec(zz[i]);
                prev += delta;
                tmp.clear();
                append_fn(tmp, prev, scale);
                out[i].assign(reinterpret_cast<const char*>(tmp.data()), tmp.size());
            } else {
                out[i] = fbr.take_str(65536U);
            }
        }
    } else {
        std::vector<std::int64_t> vals(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int64_t pred = predict_coord_val(pred_mode, i, stride, vals);
            vals[i] = pred + zigzag_dec(zz[i]);
            tmp.clear();
            append_fn(tmp, vals[i], scale);
            out[i].assign(reinterpret_cast<const char*>(tmp.data()), tmp.size());
        }
    }
    if (has_fb) fbr.finish("trailing bytes in fixed decimal fallback");
    return out;
}

template <typename ParseFn>
void encode_int_delta_values(
    BioWriter& w,
    const std::vector<std::string_view>& vals,
    ParseFn&& parse_fn
) {
    const std::size_t n = vals.size();
    Bytes deltas;
    deltas.reserve(n);
    BitPacker ok_bits;
    Bytes fb_raw;
    std::size_t fb_count = 0;
    std::int64_t prev = 0;

    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t v = 0;
        const bool ok = parse_fn(vals[i], v);
        ok_bits.push(ok);
        if (ok) {
            const std::int64_t d = v - prev;
            prev = v;
            put_varint(deltas, zigzag_enc(d));
        } else {
            ++fb_count;
            put_varint(fb_raw, vals[i].size());
            fb_raw.insert(fb_raw.end(), vals[i].begin(), vals[i].end());
        }
    }
    ok_bits.flush();

    const LaneCompressOptions opts = lane_opts();
    compress_lane(w.buf, deltas, opts);
    w.u8(fb_count > 0U ? 1U : 0U);
    if (fb_count > 0U) {
        compress_lane(w.buf, ok_bits.bytes, opts);
        compress_lane(w.buf, fb_raw, opts);
    }
}

template <typename AppendFn>
std::vector<std::string> decode_int_delta_values(
    BioReader& r,
    std::size_t n,
    AppendFn&& append_fn
) {
    const Bytes deltas = decompress_lane(r, n * 10U + 64U);
    const bool has_fb = (r.u8() != 0U);
    Bytes ok_bytes;
    Bytes fb_raw;
    if (has_fb) {
        ok_bytes = decompress_lane(r, (n + 7U) / 8U + 16U);
        need(ok_bytes.size() == (n + 7U) / 8U, kTag, "int ok bitset size mismatch");
        fb_raw = decompress_lane(r, kMaxRawBytes);
    }

    BioReader dr(deltas, 0, kTag);
    BitUnpacker ok_bits{ok_bytes, 0, 0, kTag};
    BioReader fbr(fb_raw, 0, kTag);

    std::vector<std::string> out(n);
    std::int64_t prev = 0;
    Bytes tmp;
    for (std::size_t i = 0; i < n; ++i) {
        const bool ok = has_fb ? ok_bits.next() : true;
        if (ok) {
            prev += dr.svarint();
            tmp.clear();
            append_fn(tmp, prev);
            out[i].assign(reinterpret_cast<const char*>(tmp.data()), tmp.size());
        } else {
            out[i] = fbr.take_str(65536U);
        }
    }
    dr.finish("trailing bytes in int delta stream");
    if (has_fb) fbr.finish("trailing bytes in int fallback");
    return out;
}

bool is_periodic_column(const std::vector<std::string_view>& vals, std::size_t stride) noexcept {
    if (stride == 0U || stride >= vals.size()) return false;
    for (std::size_t i = stride; i < vals.size(); ++i) {
        if (vals[i] != vals[i % stride]) return false;
    }
    return true;
}

void encode_dict_values(
    BioWriter& w,
    const std::vector<std::string_view>& vals,
    bool allow_rle,
    std::size_t model_stride = 0U
) {
    const std::size_t n = vals.size();
    StringDict dict;
    std::vector<std::uint32_t> ids(n);
    std::size_t same_prev = 0;
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = dict.intern(vals[i]);
        if (i > 0U && ids[i] == ids[i - 1U]) ++same_prev;
    }

    if (dict.items.size() == 1U) {
        w.u8(static_cast<std::uint8_t>(ColMode::Const));
        w.str_prefixed(dict.items[0]);
        return;
    }

    if (model_stride >= 8U && model_stride < n && is_periodic_column(vals, model_stride)) {
        w.u8(static_cast<std::uint8_t>(ColMode::Periodic));
        w.varint(model_stride);
        std::vector<std::string_view> period(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(model_stride));
        encode_dict_values(w, period, allow_rle, 0U);
        return;
    }

    const LaneCompressOptions opts = lane_opts();
    const bool use_rle = allow_rle && (same_prev * 2U > n);
    w.u8(static_cast<std::uint8_t>(use_rle ? ColMode::DictRle : ColMode::DictRaw));
    compress_lane(w.buf, dict.serialize(), opts);

    Bytes id_bytes;
    if (use_rle) {
        std::size_t i = 0;
        while (i < n) {
            std::size_t j = i + 1U;
            while (j < n && ids[j] == ids[i]) ++j;
            put_varint(id_bytes, ids[i]);
            put_varint(id_bytes, (j - i) - 1U);
            i = j;
        }
    } else if (dict.items.size() <= 256U) {
        id_bytes.resize(n);
        for (std::size_t i = 0; i < n; ++i) id_bytes[i] = static_cast<std::uint8_t>(ids[i]);
    } else {
        id_bytes.reserve(n * 2U);
        for (std::size_t i = 0; i < n; ++i) put_varint(id_bytes, ids[i]);
    }
    compress_lane(w.buf, id_bytes, opts);
}

std::vector<std::string> decode_dict_values(
    BioReader& r,
    std::size_t n,
    ColMode mode
) {
    std::vector<std::string> out(n);
    if (mode == ColMode::Const) {
        const std::string val = r.take_str(65536U);
        for (std::size_t i = 0; i < n; ++i) out[i] = val;
        return out;
    }
    if (mode == ColMode::Periodic) {
        const std::size_t stride = static_cast<std::size_t>(r.varint(n));
        need(stride >= 1U && stride < n, kTag, "invalid periodic dict stride");
        const std::uint8_t inner_m = r.u8();
        need(inner_m == static_cast<std::uint8_t>(ColMode::Const) ||
             inner_m == static_cast<std::uint8_t>(ColMode::DictRle) ||
             inner_m == static_cast<std::uint8_t>(ColMode::DictRaw), kTag, "invalid periodic inner dict mode");
        const std::vector<std::string> period = decode_dict_values(r, stride, static_cast<ColMode>(inner_m));
        for (std::size_t i = 0; i < n; ++i) out[i] = period[i % stride];
        return out;
    }

    const Bytes dict_blob = decompress_lane(r, kMaxRawBytes);
    const std::vector<std::string> dict = deserialize_dict(dict_blob, kMaxDictEntries, kTag);
    need(!dict.empty(), kTag, "empty dictionary");

    const Bytes id_bytes = decompress_lane(r, n * 5U + 64U);
    if (mode == ColMode::DictRle) {
        BioReader ir(id_bytes, 0, kTag);
        std::size_t pos = 0;
        while (pos < n) {
            const std::size_t id = static_cast<std::size_t>(ir.varint(dict.size() - 1U));
            const std::size_t run = static_cast<std::size_t>(ir.varint(n - pos - 1U)) + 1U;
            for (std::size_t k = 0; k < run; ++k) out[pos++] = dict[id];
        }
        ir.finish("trailing bytes in dict RLE");
    } else {
        need(mode == ColMode::DictRaw, kTag, "unexpected dict mode");
        if (dict.size() <= 256U) {
            need(id_bytes.size() == n, kTag, "u8 dict id size mismatch");
            for (std::size_t i = 0; i < n; ++i) {
                need(id_bytes[i] < dict.size(), kTag, "dict id out of range");
                out[i] = dict[id_bytes[i]];
            }
        } else {
            BioReader ir(id_bytes, 0, kTag);
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t id = static_cast<std::size_t>(ir.varint(dict.size() - 1U));
                out[i] = dict[id];
            }
            ir.finish("trailing bytes in dict varint ids");
        }
    }
    return out;
}

struct RangeAccum {
    std::vector<std::string> keys;
    std::unordered_map<std::string, std::uint32_t> key_to_idx;
    std::vector<BioRange> global_ranges;

    std::uint32_t intern_key(std::string_view key) {
        const std::string k(key);
        const auto it = key_to_idx.find(k);
        if (it != key_to_idx.end()) return it->second;
        const std::uint32_t idx = static_cast<std::uint32_t>(keys.size());
        key_to_idx.emplace(k, idx);
        keys.push_back(k);
        global_ranges.push_back({k, 0U, 0U});
        return idx;
    }

    static void merge_range(BioRange& dst, std::uint64_t pos) noexcept {
        if (pos == 0U) return;
        if (dst.pos_min == 0U || pos < dst.pos_min) dst.pos_min = pos;
        if (pos > dst.pos_max) dst.pos_max = pos;
    }
};

struct BlockRangeAcc {
    std::unordered_map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> map;
    std::vector<std::uint32_t> order;

    void add(std::uint32_t kidx, std::uint64_t pos) {
        auto it = map.find(kidx);
        if (it == map.end()) {
            map.emplace(kidx, std::make_pair(pos, pos));
            order.push_back(kidx);
        } else if (pos > 0U) {
            if (it->second.first == 0U || pos < it->second.first) it->second.first = pos;
            if (pos > it->second.second) it->second.second = pos;
        }
    }
};

// ---------------- mmCIF Parser & Encoder / Decoder ----------------

struct MmcifToken {
    std::uint32_t start = 0;
    std::uint32_t end = 0;
};

struct MmcifParsedRow {
    LineSpan ls{};
    bool fallback = false;
    bool all_spaces = true;
    std::uint32_t lead_ws = 0;
    std::uint32_t trail_ws = 0;
    std::vector<MmcifToken> toks;
};

bool tokenize_mmcif_row(std::string_view line, std::size_t expected_cols, MmcifParsedRow& out) {
    out.toks.clear();
    out.toks.reserve(expected_cols);
    out.all_spaces = true;
    const std::size_t n = line.size();
    std::size_t pos = 0;

    while (pos < n && (line[pos] == ' ' || line[pos] == '\t')) {
        if (line[pos] == '\t') out.all_spaces = false;
        ++pos;
    }
    out.lead_ws = static_cast<std::uint32_t>(pos);

    while (pos < n) {
        const std::size_t st = pos;
        if (line[pos] == '\'' || line[pos] == '"') {
            const char q = line[pos++];
            bool closed = false;
            while (pos < n) {
                if (line[pos] == q && (pos + 1U == n || line[pos + 1U] == ' ' || line[pos + 1U] == '\t')) {
                    ++pos;
                    closed = true;
                    break;
                }
                ++pos;
            }
            if (!closed) return false;
        } else {
            while (pos < n && line[pos] != ' ' && line[pos] != '\t') ++pos;
        }
        out.toks.push_back({static_cast<std::uint32_t>(st), static_cast<std::uint32_t>(pos)});
        if (out.toks.size() > expected_cols) return false;

        while (pos < n && (line[pos] == ' ' || line[pos] == '\t')) {
            if (line[pos] == '\t') out.all_spaces = false;
            ++pos;
        }
    }

    if (out.toks.size() != expected_cols) return false;
    out.trail_ws = static_cast<std::uint32_t>(n - out.toks.back().end);
    return true;
}

struct MmcifSchema {
    std::vector<std::string> col_names;
    std::vector<std::uint32_t> widths;
    std::uint32_t default_lead_ws = 0;
    std::uint32_t default_trail_ws = 1;
    std::uint8_t default_eol = 0;

    int col_index(std::string_view suffix) const noexcept {
        for (std::size_t i = 0; i < col_names.size(); ++i) {
            const std::string_view cn = col_names[i];
            if (cn.size() > 11U && cn.substr(0, 11) == "_atom_site." && cn.substr(11) == suffix) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    Bytes serialize() const {
        BioWriter w;
        w.varint(col_names.size());
        for (const auto& c : col_names) w.str_prefixed(c);
        for (std::uint32_t cw : widths) w.varint(cw);
        w.varint(default_lead_ws);
        w.varint(default_trail_ws);
        w.u8(default_eol);
        return w.take_bytes();
    }

    static MmcifSchema deserialize(View blob) {
        BioReader r(blob, 0, kTag);
        const std::size_t nc = static_cast<std::size_t>(r.varint(kMaxCols));
        need(nc >= 1U, kTag, "mmcif schema has 0 cols");
        MmcifSchema s;
        s.col_names.reserve(nc);
        for (std::size_t i = 0; i < nc; ++i) s.col_names.push_back(r.take_str(1024U));
        s.widths.resize(nc - 1U);
        for (std::size_t i = 0; i + 1U < nc; ++i) {
            s.widths[i] = static_cast<std::uint32_t>(r.varint(65536U));
        }
        s.default_lead_ws = static_cast<std::uint32_t>(r.varint(65536U));
        s.default_trail_ws = static_cast<std::uint32_t>(r.varint(65536U));
        s.default_eol = r.u8();
        need(s.default_eol <= 2U, kTag, "invalid mmcif eol");
        r.finish("trailing bytes in mmcif schema");
        return s;
    }
};

bool mmcif_col_is_coord3(std::string_view col_name) noexcept {
    return col_name == "_atom_site.Cartn_x" ||
           col_name == "_atom_site.Cartn_y" ||
           col_name == "_atom_site.Cartn_z";
}

bool mmcif_col_is_bfac2(std::string_view col_name) noexcept {
    return col_name == "_atom_site.B_iso_or_equiv";
}

bool mmcif_col_is_int_delta(std::string_view col_name) noexcept {
    return col_name == "_atom_site.id" ||
           col_name == "_atom_site.label_seq_id" ||
           col_name == "_atom_site.auth_seq_id" ||
           col_name == "_atom_site.pdbx_sifts_xref_db_num" ||
           col_name == "_atom_site.pdbx_PDB_model_num";
}

bool mmcif_col_allow_rle(std::string_view col_name) noexcept {
    return col_name != "_atom_site.label_atom_id" &&
           col_name != "_atom_site.auth_atom_id" &&
           col_name != "_atom_site.type_symbol";
}

Bytes encode_mmcif_block(
    View raw,
    const MmcifSchema& schema,
    const std::vector<MmcifParsedRow>& rows,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t model_stride = 0U
) {
    const std::size_t n_rows = row_end - row_begin;
    const std::size_t nc = schema.col_names.size();
    BioWriter w;
    w.varint(n_rows);

    std::vector<std::size_t> norm_indices;
    norm_indices.reserve(n_rows);
    std::size_t fb_count = 0;
    for (std::size_t i = 0; i < n_rows; ++i) {
        const auto& r = rows[row_begin + i];
        if (r.fallback) ++fb_count;
        else norm_indices.push_back(row_begin + i);
    }

    const LaneCompressOptions opts = lane_opts();
    w.u8(fb_count > 0U ? 1U : 0U);
    if (fb_count > 0U) {
        BitPacker fb_bits;
        Bytes fb_raw;
        for (std::size_t i = 0; i < n_rows; ++i) {
            const auto& r = rows[row_begin + i];
            fb_bits.push(r.fallback);
            if (r.fallback) {
                put_u8(fb_raw, r.ls.eol);
                const std::string_view line = sv_of(raw, r.ls.off, r.ls.len);
                put_varint(fb_raw, line.size());
                fb_raw.insert(fb_raw.end(), line.begin(), line.end());
            }
        }
        fb_bits.flush();
        compress_lane(w.buf, fb_bits.bytes, opts);
        compress_lane(w.buf, fb_raw, opts);
    }

    const std::size_t n_norm = norm_indices.size();
    if (n_norm == 0U) return w.take_bytes();

    // Check canonical spacing across all normal rows
    bool all_canonical_ws = true;
    for (std::size_t idx : norm_indices) {
        const auto& r = rows[idx];
        if (!r.all_spaces || r.lead_ws != schema.default_lead_ws ||
            r.trail_ws != schema.default_trail_ws || r.ls.eol != schema.default_eol) {
            all_canonical_ws = false;
            break;
        }
        for (std::size_t c = 0; c + 1U < nc; ++c) {
            const std::uint32_t tok_len = r.toks[c].end - r.toks[c].start;
            const std::uint32_t expected_gap =
                (tok_len < schema.widths[c]) ? (schema.widths[c] - tok_len) : 1U;
            const std::uint32_t actual_gap = r.toks[c + 1U].start - r.toks[c].end;
            if (actual_gap != expected_gap) {
                all_canonical_ws = false;
                break;
            }
        }
        if (!all_canonical_ws) break;
    }

    w.u8(all_canonical_ws ? 0U : 1U);
    if (!all_canonical_ws) {
        BitPacker canon_bits;
        Bytes ws_raw;
        for (std::size_t idx : norm_indices) {
            const auto& r = rows[idx];
            bool row_canon = r.all_spaces && r.lead_ws == schema.default_lead_ws &&
                             r.trail_ws == schema.default_trail_ws && r.ls.eol == schema.default_eol;
            if (row_canon) {
                for (std::size_t c = 0; c + 1U < nc; ++c) {
                    const std::uint32_t tok_len = r.toks[c].end - r.toks[c].start;
                    const std::uint32_t expected_gap =
                        (tok_len < schema.widths[c]) ? (schema.widths[c] - tok_len) : 1U;
                    const std::uint32_t actual_gap = r.toks[c + 1U].start - r.toks[c].end;
                    if (actual_gap != expected_gap) {
                        row_canon = false;
                        break;
                    }
                }
            }
            canon_bits.push(row_canon);
            if (!row_canon) {
                if (!r.all_spaces) {
                    put_u8(ws_raw, 1U);  // exact raw whitespace bytes mode
                    put_u8(ws_raw, r.ls.eol);
                    const std::string_view line = sv_of(raw, r.ls.off, r.ls.len);
                    const std::string_view lead = line.substr(0, r.toks[0].start);
                    put_varint(ws_raw, lead.size());
                    ws_raw.insert(ws_raw.end(), lead.begin(), lead.end());
                    for (std::size_t c = 0; c + 1U < nc; ++c) {
                        const std::string_view gap = line.substr(r.toks[c].end, r.toks[c + 1U].start - r.toks[c].end);
                        put_varint(ws_raw, gap.size());
                        ws_raw.insert(ws_raw.end(), gap.begin(), gap.end());
                    }
                    const std::string_view trail = line.substr(r.toks.back().end);
                    put_varint(ws_raw, trail.size());
                    ws_raw.insert(ws_raw.end(), trail.begin(), trail.end());
                } else {
                    put_u8(ws_raw, 0U);  // residual space counts mode
                    put_u8(ws_raw, r.ls.eol);
                    put_varint(ws_raw, r.lead_ws);
                    put_varint(ws_raw, r.trail_ws);
                    for (std::size_t c = 0; c + 1U < nc; ++c) {
                        const std::uint32_t tok_len = r.toks[c].end - r.toks[c].start;
                        const std::int64_t expected_gap = static_cast<std::int64_t>(
                            (tok_len < schema.widths[c]) ? (schema.widths[c] - tok_len) : 1U);
                        const std::int64_t actual_gap =
                            static_cast<std::int64_t>(r.toks[c + 1U].start - r.toks[c].end);
                        put_varint(ws_raw, zigzag_enc(actual_gap - expected_gap));
                    }
                }
            }
        }
        canon_bits.flush();
        compress_lane(w.buf, canon_bits.bytes, opts);
        compress_lane(w.buf, ws_raw, opts);
    }

    // Extract column vectors and encode column-by-column
    std::vector<std::vector<std::string_view>> cols(nc, std::vector<std::string_view>(n_norm));
    for (std::size_t r_i = 0; r_i < n_norm; ++r_i) {
        const auto& r = rows[norm_indices[r_i]];
        const std::string_view line = sv_of(raw, r.ls.off, r.ls.len);
        for (std::size_t c = 0; c < nc; ++c) {
            cols[c][r_i] = line.substr(r.toks[c].start, r.toks[c].end - r.toks[c].start);
        }
    }

    for (std::size_t c = 0; c < nc; ++c) {
        const auto& col_vals = cols[c];
        bool all_same = true;
        for (std::size_t i = 1; i < n_norm; ++i) {
            if (col_vals[i] != col_vals[0]) {
                all_same = false;
                break;
            }
        }
        if (all_same) {
            w.u8(static_cast<std::uint8_t>(ColMode::Const));
            w.str_prefixed(col_vals[0]);
            continue;
        }

        int copy_src = -1;
        for (std::size_t pc = 0; pc < c; ++pc) {
            if (cols[pc] == col_vals) {
                copy_src = static_cast<int>(pc);
                break;
            }
        }
        if (copy_src >= 0) {
            w.u8(static_cast<std::uint8_t>(ColMode::Copy));
            w.varint(static_cast<std::uint64_t>(copy_src));
            continue;
        }

        const std::size_t eff_stride =
            (model_stride >= 8U && n_norm > model_stride && (n_norm % model_stride) == 0U)
                ? model_stride
                : 0U;

        const std::string_view cname = schema.col_names[c];
        if (mmcif_col_is_coord3(cname)) {
            w.u8(static_cast<std::uint8_t>(ColMode::FixedDecimal));
            encode_fixed_decimal_values(w, col_vals, 3U, parse_fixed_decimal_strict, eff_stride);
        } else if (mmcif_col_is_bfac2(cname)) {
            w.u8(static_cast<std::uint8_t>(ColMode::FixedDecimal));
            encode_fixed_decimal_values(w, col_vals, 2U, parse_fixed_decimal_strict, eff_stride);
        } else if (eff_stride > 0U && is_periodic_column(col_vals, eff_stride)) {
            encode_dict_values(w, col_vals, mmcif_col_allow_rle(cname), eff_stride);
        } else if (mmcif_col_is_int_delta(cname)) {
            std::size_t int_ok = 0;
            std::int64_t tmp = 0;
            for (std::size_t i = 0; i < n_norm; ++i) {
                if (parse_i64_strict(col_vals[i], tmp)) ++int_ok;
            }
            if (int_ok * 2U >= n_norm) {
                w.u8(static_cast<std::uint8_t>(ColMode::IntDelta));
                encode_int_delta_values(w, col_vals, parse_i64_strict);
            } else {
                encode_dict_values(w, col_vals, mmcif_col_allow_rle(cname), eff_stride);
            }
        } else {
            encode_dict_values(w, col_vals, mmcif_col_allow_rle(cname), eff_stride);
        }
    }

    return w.take_bytes();
}

struct DecodedBlockLines {
    Bytes raw_bytes;
    std::vector<std::string> lines_no_eol;
    std::vector<std::vector<std::string>> cols;  // only populated for mmCIF normal rows or PDB fields when querying
    std::vector<bool> is_normal_row;
};

DecodedBlockLines decode_mmcif_block(
    View block_payload,
    const MmcifSchema& schema,
    std::size_t expected_records,
    bool collect_lines_for_query
) {
    BioReader r(block_payload, 0, kTag);
    const std::size_t n_rows = static_cast<std::size_t>(r.varint(kMaxAtoms));
    need(n_rows == expected_records, kTag, "mmcif block record count mismatch");
    const std::size_t nc = schema.col_names.size();

    const bool has_fb = (r.u8() != 0U);
    Bytes fb_bit_bytes;
    Bytes fb_raw;
    if (has_fb) {
        fb_bit_bytes = decompress_lane(r, (n_rows + 7U) / 8U + 16U);
        need(fb_bit_bytes.size() == (n_rows + 7U) / 8U, kTag, "mmcif fb bitset mismatch");
        fb_raw = decompress_lane(r, kMaxRawBytes);
    }
    BitUnpacker fb_bits{fb_bit_bytes, 0, 0, kTag};
    BioReader fbr(fb_raw, 0, kTag);

    std::vector<bool> is_fb(n_rows, false);
    std::size_t n_norm = 0;
    for (std::size_t i = 0; i < n_rows; ++i) {
        is_fb[i] = has_fb ? fb_bits.next() : false;
        if (!is_fb[i]) ++n_norm;
    }

    std::vector<bool> row_canon(n_norm, true);
    Bytes canon_bit_bytes;
    Bytes ws_raw;
    bool all_canonical_ws = true;
    if (n_norm > 0U) {
        all_canonical_ws = (r.u8() == 0U);
        if (!all_canonical_ws) {
            canon_bit_bytes = decompress_lane(r, (n_norm + 7U) / 8U + 16U);
            need(canon_bit_bytes.size() == (n_norm + 7U) / 8U, kTag, "mmcif canon ws bitset mismatch");
            ws_raw = decompress_lane(r, kMaxRawBytes);
        }
    }
    BitUnpacker canon_bits{canon_bit_bytes, 0, 0, kTag};
    BioReader wsr(ws_raw, 0, kTag);

    std::vector<std::vector<std::string>> cols(nc);
    if (n_norm > 0U) {
        for (std::size_t c = 0; c < nc; ++c) {
            const std::uint8_t m = r.u8();
            if (m == static_cast<std::uint8_t>(ColMode::Const)) {
                cols[c] = decode_dict_values(r, n_norm, ColMode::Const);
            } else if (m == static_cast<std::uint8_t>(ColMode::Copy)) {
                const std::size_t src = static_cast<std::size_t>(r.varint(c > 0U ? c - 1U : 0U));
                need(src < c, kTag, "invalid copy source column");
                cols[c] = cols[src];
            } else if (m == static_cast<std::uint8_t>(ColMode::FixedDecimal)) {
                cols[c] = decode_fixed_decimal_values(r, n_norm, append_fixed_decimal);
            } else if (m == static_cast<std::uint8_t>(ColMode::IntDelta)) {
                cols[c] = decode_int_delta_values(r, n_norm, append_i64_ascii);
            } else if (m == static_cast<std::uint8_t>(ColMode::DictRle)) {
                cols[c] = decode_dict_values(r, n_norm, ColMode::DictRle);
            } else if (m == static_cast<std::uint8_t>(ColMode::DictRaw)) {
                cols[c] = decode_dict_values(r, n_norm, ColMode::DictRaw);
            } else if (m == static_cast<std::uint8_t>(ColMode::Periodic)) {
                cols[c] = decode_dict_values(r, n_norm, ColMode::Periodic);
            } else {
                fail(kTag, "unknown mmcif column mode");
            }
        }
    }
    r.finish("trailing bytes in mmcif block");

    DecodedBlockLines res;
    if (collect_lines_for_query) {
        res.lines_no_eol.reserve(n_rows);
        res.cols.assign(nc, {});
        for (std::size_t c = 0; c < nc; ++c) res.cols[c].reserve(n_rows);
        res.is_normal_row.reserve(n_rows);
    }

    Bytes line_buf;
    std::size_t norm_i = 0;
    for (std::size_t i = 0; i < n_rows; ++i) {
        if (is_fb[i]) {
            const std::uint8_t eol = fbr.u8();
            need(eol <= 2U, kTag, "invalid mmcif fb eol");
            const std::string line = fbr.take_str(1048576U);
            res.raw_bytes.insert(res.raw_bytes.end(), line.begin(), line.end());
            append_eol(res.raw_bytes, eol);
            if (collect_lines_for_query) {
                res.lines_no_eol.push_back(line);
                for (std::size_t c = 0; c < nc; ++c) res.cols[c].emplace_back();
                res.is_normal_row.push_back(false);
            }
            continue;
        }

        line_buf.clear();
        std::uint8_t eol = schema.default_eol;
        const bool is_canon = all_canonical_ws ? true : canon_bits.next();
        if (is_canon) {
            line_buf.insert(line_buf.end(), schema.default_lead_ws, static_cast<std::uint8_t>(' '));
            for (std::size_t c = 0; c < nc; ++c) {
                const std::string& tok = cols[c][norm_i];
                line_buf.insert(line_buf.end(), tok.begin(), tok.end());
                if (c + 1U < nc) {
                    const std::size_t gap =
                        (tok.size() < schema.widths[c]) ? (schema.widths[c] - tok.size()) : 1U;
                    line_buf.insert(line_buf.end(), gap, static_cast<std::uint8_t>(' '));
                }
            }
            line_buf.insert(line_buf.end(), schema.default_trail_ws, static_cast<std::uint8_t>(' '));
        } else {
            const std::uint8_t ws_kind = wsr.u8();
            eol = wsr.u8();
            need(eol <= 2U, kTag, "invalid mmcif row eol");
            if (ws_kind == 1U) {
                const std::string lead = wsr.take_str(65536U);
                line_buf.insert(line_buf.end(), lead.begin(), lead.end());
                for (std::size_t c = 0; c < nc; ++c) {
                    const std::string& tok = cols[c][norm_i];
                    line_buf.insert(line_buf.end(), tok.begin(), tok.end());
                    if (c + 1U < nc) {
                        const std::string gap = wsr.take_str(65536U);
                        line_buf.insert(line_buf.end(), gap.begin(), gap.end());
                    }
                }
                const std::string trail = wsr.take_str(65536U);
                line_buf.insert(line_buf.end(), trail.begin(), trail.end());
            } else {
                need(ws_kind == 0U, kTag, "invalid mmcif ws kind");
                const std::size_t lead = static_cast<std::size_t>(wsr.varint(65536U));
                const std::size_t trail = static_cast<std::size_t>(wsr.varint(65536U));
                line_buf.insert(line_buf.end(), lead, static_cast<std::uint8_t>(' '));
                for (std::size_t c = 0; c < nc; ++c) {
                    const std::string& tok = cols[c][norm_i];
                    line_buf.insert(line_buf.end(), tok.begin(), tok.end());
                    if (c + 1U < nc) {
                        const std::int64_t expected_gap = static_cast<std::int64_t>(
                            (tok.size() < schema.widths[c]) ? (schema.widths[c] - tok.size()) : 1U);
                        const std::int64_t actual_gap = expected_gap + wsr.svarint();
                        need(actual_gap >= 1 && actual_gap <= 65536, kTag, "invalid mmcif residual gap");
                        line_buf.insert(line_buf.end(), static_cast<std::size_t>(actual_gap),
                                        static_cast<std::uint8_t>(' '));
                    }
                }
                line_buf.insert(line_buf.end(), trail, static_cast<std::uint8_t>(' '));
            }
        }

        if (collect_lines_for_query) {
            res.lines_no_eol.emplace_back(reinterpret_cast<const char*>(line_buf.data()), line_buf.size());
            for (std::size_t c = 0; c < nc; ++c) res.cols[c].push_back(std::move(cols[c][norm_i]));
            res.is_normal_row.push_back(true);
        }
        res.raw_bytes.insert(res.raw_bytes.end(), line_buf.begin(), line_buf.end());
        append_eol(res.raw_bytes, eol);
        ++norm_i;
    }

    if (has_fb) fbr.finish("trailing bytes in mmcif fb");
    if (!all_canonical_ws) wsr.finish("trailing bytes in mmcif ws");
    return res;
}

// ---------------- PDB Parser & Encoder / Decoder ----------------

bool is_standard_pdb_atom_line(std::string_view line) noexcept {
    if (line.size() != 80U) return false;
    const std::string_view rec = line.substr(0, 6);
    if (rec != "ATOM  " && rec != "HETATM") return false;
    if (line[11] != ' ' || line[20] != ' ') return false;
    if (line[27] != ' ' || line[28] != ' ' || line[29] != ' ') return false;
    return true;
}

struct PdbBlockSpan {
    std::size_t line_begin = 0;
    std::size_t line_end = 0;
    std::size_t atom_count = 0;
    std::size_t raw_offset = 0;
    std::size_t raw_size = 0;
};

Bytes encode_pdb_block(
    View raw,
    const std::vector<LineSpan>& all_lines,
    const PdbBlockSpan& span,
    std::size_t model_stride = 0U
) {
    const std::size_t m_lines = span.line_end - span.line_begin;
    const std::size_t n_atoms = span.atom_count;
    BioWriter w;
    w.varint(m_lines);
    w.varint(n_atoms);

    const LaneCompressOptions opts = lane_opts();
    const bool has_non_atom = (m_lines != n_atoms);
    w.u8(has_non_atom ? 1U : 0U);

    std::vector<LineSpan> atom_lines;
    atom_lines.reserve(n_atoms);
    if (has_non_atom) {
        BitPacker is_atom_bits;
        Bytes non_atom_raw;
        for (std::size_t li = span.line_begin; li < span.line_end; ++li) {
            const auto& ls = all_lines[li];
            const std::string_view sv = sv_of(raw, ls.off, ls.len);
            const bool is_a = is_pdb_atom_line(sv);
            is_atom_bits.push(is_a);
            if (is_a) {
                atom_lines.push_back(ls);
            } else {
                put_u8(non_atom_raw, ls.eol);
                put_varint(non_atom_raw, sv.size());
                non_atom_raw.insert(non_atom_raw.end(), sv.begin(), sv.end());
            }
        }
        is_atom_bits.flush();
        compress_lane(w.buf, is_atom_bits.bytes, opts);
        compress_lane(w.buf, non_atom_raw, opts);
    } else {
        for (std::size_t li = span.line_begin; li < span.line_end; ++li) {
            atom_lines.push_back(all_lines[li]);
        }
    }

    if (n_atoms == 0U) return w.take_bytes();

    std::array<std::size_t, 3> eol_counts{};
    for (const auto& ls : atom_lines) {
        if (ls.eol <= 2U) ++eol_counts[ls.eol];
    }
    std::uint8_t default_eol = 0U;
    if (eol_counts[1] > eol_counts[default_eol]) default_eol = 1U;
    if (eol_counts[2] > eol_counts[default_eol]) default_eol = 2U;
    w.u8(default_eol);

    std::vector<std::size_t> std_idx;
    std_idx.reserve(n_atoms);
    std::size_t fb_count = 0;
    for (std::size_t i = 0; i < n_atoms; ++i) {
        const auto& ls = atom_lines[i];
        const std::string_view sv = sv_of(raw, ls.off, ls.len);
        if (ls.eol == default_eol && is_standard_pdb_atom_line(sv)) {
            std_idx.push_back(i);
        } else {
            ++fb_count;
        }
    }

    w.u8(fb_count > 0U ? 1U : 0U);
    if (fb_count > 0U) {
        BitPacker fb_bits;
        Bytes fb_raw;
        for (std::size_t i = 0; i < n_atoms; ++i) {
            const auto& ls = atom_lines[i];
            const std::string_view sv = sv_of(raw, ls.off, ls.len);
            const bool is_fb = !(ls.eol == default_eol && is_standard_pdb_atom_line(sv));
            fb_bits.push(is_fb);
            if (is_fb) {
                put_u8(fb_raw, ls.eol);
                put_varint(fb_raw, sv.size());
                fb_raw.insert(fb_raw.end(), sv.begin(), sv.end());
            }
        }
        fb_bits.flush();
        compress_lane(w.buf, fb_bits.bytes, opts);
        compress_lane(w.buf, fb_raw, opts);
    }

    const std::size_t n_std = std_idx.size();
    if (n_std == 0U) return w.take_bytes();

    // 1. is_hetatm bitset (0=all ATOM, 1=all HETATM, 2=mixed)
    std::size_t het_count = 0;
    for (std::size_t idx : std_idx) {
        const std::string_view sv = sv_of(raw, atom_lines[idx].off, atom_lines[idx].len);
        if (sv[0] == 'H') ++het_count;
    }
    if (het_count == 0U) {
        w.u8(0U);
    } else if (het_count == n_std) {
        w.u8(1U);
    } else {
        w.u8(2U);
        BitPacker het_bits;
        for (std::size_t idx : std_idx) {
            const std::string_view sv = sv_of(raw, atom_lines[idx].off, atom_lines[idx].len);
            het_bits.push(sv[0] == 'H');
        }
        het_bits.flush();
        compress_lane(w.buf, het_bits.bytes, opts);
    }

    auto slice_col = [&](std::size_t off, std::size_t len) {
        std::vector<std::string_view> out(n_std);
        for (std::size_t i = 0; i < n_std; ++i) {
            const auto& ls = atom_lines[std_idx[i]];
            out[i] = sv_of(raw, ls.off + off, len);
        }
        return out;
    };

    const std::size_t eff_stride =
        (model_stride >= 8U && n_std > model_stride && (n_std % model_stride) == 0U)
            ? model_stride
            : 0U;

    encode_int_delta_values(w, slice_col(6U, 5U), parse_right_i64);                 // serial
    encode_dict_values(w, slice_col(12U, 4U), false, eff_stride);                   // atom_name
    encode_dict_values(w, slice_col(16U, 1U), true, eff_stride);                    // alt_loc
    encode_dict_values(w, slice_col(17U, 3U), true, eff_stride);                    // res_name
    encode_dict_values(w, slice_col(21U, 1U), true, eff_stride);                    // chain_id
    encode_int_delta_values(w, slice_col(22U, 4U), parse_right_i64);                // res_seq
    encode_dict_values(w, slice_col(26U, 1U), true, eff_stride);                    // icode
    encode_fixed_decimal_values(w, slice_col(30U, 8U), 3U, parse_right_fixed_decimal, eff_stride);  // x
    encode_fixed_decimal_values(w, slice_col(38U, 8U), 3U, parse_right_fixed_decimal, eff_stride);  // y
    encode_fixed_decimal_values(w, slice_col(46U, 8U), 3U, parse_right_fixed_decimal, eff_stride);  // z
    encode_dict_values(w, slice_col(54U, 6U), true, eff_stride);                    // occupancy
    encode_fixed_decimal_values(w, slice_col(60U, 6U), 2U, parse_right_fixed_decimal, eff_stride);  // bfactor
    encode_dict_values(w, slice_col(66U, 10U), true, eff_stride);                   // seg_area
    encode_dict_values(w, slice_col(76U, 2U), false, eff_stride);                   // elem
    encode_dict_values(w, slice_col(78U, 2U), true, eff_stride);                    // charge

    return w.take_bytes();
}

std::vector<std::string> decode_dict_field(BioReader& r, std::size_t n) {
    const std::uint8_t m = r.u8();
    need(m == static_cast<std::uint8_t>(ColMode::Const) ||
         m == static_cast<std::uint8_t>(ColMode::DictRle) ||
         m == static_cast<std::uint8_t>(ColMode::DictRaw) ||
         m == static_cast<std::uint8_t>(ColMode::Periodic), kTag, "invalid pdb dict col mode");
    return decode_dict_values(r, n, static_cast<ColMode>(m));
}

DecodedBlockLines decode_pdb_block(
    View block_payload,
    std::size_t expected_records,
    bool collect_lines_for_query
) {
    BioReader r(block_payload, 0, kTag);
    const std::size_t m_lines = static_cast<std::size_t>(r.varint(kMaxAtoms * 2U));
    const std::size_t n_atoms = static_cast<std::size_t>(r.varint(m_lines));
    need(n_atoms == expected_records, kTag, "pdb block atom count mismatch");

    const bool has_non_atom = (r.u8() != 0U);
    Bytes is_atom_bytes;
    Bytes non_atom_raw;
    if (has_non_atom) {
        is_atom_bytes = decompress_lane(r, (m_lines + 7U) / 8U + 16U);
        need(is_atom_bytes.size() == (m_lines + 7U) / 8U, kTag, "pdb non-atom bitset mismatch");
        non_atom_raw = decompress_lane(r, kMaxRawBytes);
    }
    BitUnpacker is_atom_bits{is_atom_bytes, 0, 0, kTag};
    BioReader nar(non_atom_raw, 0, kTag);

    DecodedBlockLines res;
    if (n_atoms == 0U) {
        r.finish("trailing bytes in empty pdb block");
        for (std::size_t li = 0; li < m_lines; ++li) {
            need(has_non_atom && !is_atom_bits.next(), kTag, "pdb empty atom mismatch");
            const std::uint8_t eol = nar.u8();
            need(eol <= 2U, kTag, "invalid pdb non-atom eol");
            const std::string line = nar.take_str(65536U);
            res.raw_bytes.insert(res.raw_bytes.end(), line.begin(), line.end());
            append_eol(res.raw_bytes, eol);
        }
        if (has_non_atom) nar.finish("trailing bytes in pdb non-atom");
        return res;
    }

    const std::uint8_t default_eol = r.u8();
    need(default_eol <= 2U, kTag, "invalid pdb default eol");

    const bool has_fb = (r.u8() != 0U);
    Bytes fb_bit_bytes;
    Bytes fb_raw;
    if (has_fb) {
        fb_bit_bytes = decompress_lane(r, (n_atoms + 7U) / 8U + 16U);
        need(fb_bit_bytes.size() == (n_atoms + 7U) / 8U, kTag, "pdb fb bitset mismatch");
        fb_raw = decompress_lane(r, kMaxRawBytes);
    }
    BitUnpacker fb_bits{fb_bit_bytes, 0, 0, kTag};
    BioReader fbr(fb_raw, 0, kTag);

    std::vector<bool> is_fb(n_atoms, false);
    std::size_t n_std = 0;
    for (std::size_t i = 0; i < n_atoms; ++i) {
        is_fb[i] = has_fb ? fb_bits.next() : false;
        if (!is_fb[i]) ++n_std;
    }

    std::uint8_t het_mode = 0U;
    Bytes het_bit_bytes;
    std::vector<std::string> f_serial, f_atom, f_alt, f_resname, f_chain, f_resseq, f_icode;
    std::vector<std::string> f_x, f_y, f_z, f_occ, f_bfac, f_seg, f_elem, f_charge;

    if (n_std > 0U) {
        het_mode = r.u8();
        need(het_mode <= 2U, kTag, "invalid pdb het mode");
        if (het_mode == 2U) {
            het_bit_bytes = decompress_lane(r, (n_std + 7U) / 8U + 16U);
            need(het_bit_bytes.size() == (n_std + 7U) / 8U, kTag, "pdb het bitset mismatch");
        }
        f_serial = decode_int_delta_values(
            r, n_std, [](Bytes& out, std::int64_t v) { append_right_i64(out, v, 5U); });
        f_atom = decode_dict_field(r, n_std);
        f_alt = decode_dict_field(r, n_std);
        f_resname = decode_dict_field(r, n_std);
        f_chain = decode_dict_field(r, n_std);
        f_resseq = decode_int_delta_values(
            r, n_std, [](Bytes& out, std::int64_t v) { append_right_i64(out, v, 4U); });
        f_icode = decode_dict_field(r, n_std);
        f_x = decode_fixed_decimal_values(
            r, n_std, [](Bytes& out, std::int64_t v, unsigned sc) { append_right_fixed_decimal(out, v, sc, 8U); });
        f_y = decode_fixed_decimal_values(
            r, n_std, [](Bytes& out, std::int64_t v, unsigned sc) { append_right_fixed_decimal(out, v, sc, 8U); });
        f_z = decode_fixed_decimal_values(
            r, n_std, [](Bytes& out, std::int64_t v, unsigned sc) { append_right_fixed_decimal(out, v, sc, 8U); });
        f_occ = decode_dict_field(r, n_std);
        f_bfac = decode_fixed_decimal_values(
            r, n_std, [](Bytes& out, std::int64_t v, unsigned sc) { append_right_fixed_decimal(out, v, sc, 6U); });
        f_seg = decode_dict_field(r, n_std);
        f_elem = decode_dict_field(r, n_std);
        f_charge = decode_dict_field(r, n_std);
    }
    r.finish("trailing bytes in pdb block");

    BitUnpacker het_bits{het_bit_bytes, 0, 0, kTag};
    if (collect_lines_for_query) {
        res.lines_no_eol.reserve(m_lines);
        res.cols.resize(2U);  // [0] = chain, [1] = resseq
        res.cols[0].reserve(m_lines);
        res.cols[1].reserve(m_lines);
        res.is_normal_row.reserve(m_lines);
    }

    std::size_t atom_i = 0;
    std::size_t std_i = 0;
    char line80[80];
    for (std::size_t li = 0; li < m_lines; ++li) {
        const bool is_a = has_non_atom ? is_atom_bits.next() : true;
        if (!is_a) {
            const std::uint8_t eol = nar.u8();
            need(eol <= 2U, kTag, "invalid pdb non-atom eol");
            const std::string line = nar.take_str(65536U);
            res.raw_bytes.insert(res.raw_bytes.end(), line.begin(), line.end());
            append_eol(res.raw_bytes, eol);
            if (collect_lines_for_query) {
                res.lines_no_eol.push_back(line);
                res.cols[0].emplace_back();
                res.cols[1].emplace_back();
                res.is_normal_row.push_back(false);
            }
            continue;
        }

        need(atom_i < n_atoms, kTag, "pdb atom index overflow");
        if (is_fb[atom_i]) {
            const std::uint8_t eol = fbr.u8();
            need(eol <= 2U, kTag, "invalid pdb fb eol");
            const std::string line = fbr.take_str(65536U);
            res.raw_bytes.insert(res.raw_bytes.end(), line.begin(), line.end());
            append_eol(res.raw_bytes, eol);
            if (collect_lines_for_query) {
                res.lines_no_eol.push_back(line);
                if (line.size() >= 26U) {
                    res.cols[0].push_back(std::string(trim_ws(std::string_view(line).substr(21U, 1U))));
                    res.cols[1].push_back(std::string(trim_ws(std::string_view(line).substr(22U, 4U))));
                } else {
                    res.cols[0].emplace_back();
                    res.cols[1].emplace_back();
                }
                res.is_normal_row.push_back(true);
            }
            ++atom_i;
            continue;
        }

        const bool is_het = (het_mode == 1U) || (het_mode == 2U && het_bits.next());
        std::memcpy(line80, is_het ? "HETATM" : "ATOM  ", 6U);
        auto copy_field = [&](std::size_t off, std::size_t len, const std::string& val) {
            need(val.size() == len, kTag, "pdb field width mismatch");
            std::memcpy(line80 + off, val.data(), len);
        };
        copy_field(6U, 5U, f_serial[std_i]);
        line80[11] = ' ';
        copy_field(12U, 4U, f_atom[std_i]);
        copy_field(16U, 1U, f_alt[std_i]);
        copy_field(17U, 3U, f_resname[std_i]);
        line80[20] = ' ';
        copy_field(21U, 1U, f_chain[std_i]);
        copy_field(22U, 4U, f_resseq[std_i]);
        copy_field(26U, 1U, f_icode[std_i]);
        line80[27] = ' ';
        line80[28] = ' ';
        line80[29] = ' ';
        copy_field(30U, 8U, f_x[std_i]);
        copy_field(38U, 8U, f_y[std_i]);
        copy_field(46U, 8U, f_z[std_i]);
        copy_field(54U, 6U, f_occ[std_i]);
        copy_field(60U, 6U, f_bfac[std_i]);
        copy_field(66U, 10U, f_seg[std_i]);
        copy_field(76U, 2U, f_elem[std_i]);
        copy_field(78U, 2U, f_charge[std_i]);

        res.raw_bytes.insert(res.raw_bytes.end(), line80, line80 + 80U);
        append_eol(res.raw_bytes, default_eol);

        if (collect_lines_for_query) {
            res.lines_no_eol.emplace_back(line80, 80U);
            res.cols[0].push_back(std::string(trim_ws(f_chain[std_i])));
            res.cols[1].push_back(std::string(trim_ws(f_resseq[std_i])));
            res.is_normal_row.push_back(true);
        }
        ++std_i;
        ++atom_i;
    }
    need(atom_i == n_atoms && std_i == n_std, kTag, "pdb block atom count shortfall");
    if (has_non_atom) nar.finish("trailing bytes in pdb non-atom");
    if (has_fb) fbr.finish("trailing bytes in pdb fb");
    return res;
}

// ---------------- Container Assembly & Inspection ----------------

struct BuiltContainer {
    Bytes payload;
    std::uint64_t atom_count = 0;
};

void write_directory_and_blobs(
    BioWriter& w,
    std::uint8_t subformat,
    std::uint64_t raw_bytes,
    std::uint64_t total_records,
    const RangeAccum& ra,
    const std::vector<BioBlockMeta>& metas,
    const std::vector<Bytes>& block_blobs,
    View prefix_bytes,
    View suffix_bytes,
    const MmcifSchema* schema
) {
    w.magic4(kTag);
    w.u8(kModeIndexed);
    w.u8(subformat);
    w.varint(raw_bytes);
    w.varint(total_records);
    w.varint(metas.size());

    w.varint(ra.keys.size());
    for (const auto& k : ra.keys) w.str_prefixed(k);

    w.varint(ra.global_ranges.size());
    for (const auto& gr : ra.global_ranges) {
        const auto it = ra.key_to_idx.find(gr.key);
        need(it != ra.key_to_idx.end(), kTag, "missing global key");
        w.varint(it->second);
        w.varint(gr.pos_min);
        w.varint(gr.pos_max);
    }

    for (std::size_t b = 0; b < metas.size(); ++b) {
        const auto& bm = metas[b];
        w.varint(bm.raw_offset);
        w.varint(bm.raw_size);
        w.varint(block_blobs[b].size());
        w.varint(bm.record_count);
        w.varint(bm.ranges.size());
        for (const auto& rg : bm.ranges) {
            const auto it = ra.key_to_idx.find(rg.key);
            need(it != ra.key_to_idx.end(), kTag, "missing block key");
            w.varint(it->second);
            w.varint(rg.pos_min);
            w.varint(rg.pos_max);
        }
    }

    const LaneCompressOptions opts = lane_opts();
    compress_lane(w.buf, prefix_bytes, opts);
    compress_lane(w.buf, suffix_bytes, opts);
    if (subformat == kSubMmcif && !metas.empty()) {
        need(schema != nullptr, kTag, "missing mmcif schema");
        compress_lane(w.buf, schema->serialize(), opts);
    }
    for (const auto& bb : block_blobs) w.bytes(bb);
}

BuiltContainer encode_mmcif_plain(View raw) {
    std::size_t pos = 0;
    LineSpan ls{};
    bool found_loop = false;
    std::size_t rows_start = raw.size();
    std::size_t rows_end = raw.size();
    std::vector<std::string> col_names;

    while (next_line(raw, pos, ls)) {
        const std::string_view tr = trim_ws(sv_of(raw, ls.off, ls.len));
        if (tr == "loop_") {
            std::size_t peek = pos;
            LineSpan cls{};
            std::vector<std::string> cand_cols;
            while (next_line(raw, peek, cls)) {
                const std::string_view ctr = trim_ws(sv_of(raw, cls.off, cls.len));
                if (ctr.size() > 11U && ctr.substr(0, 11) == "_atom_site." && is_valid_mmcif_tag(ctr)) {
                    cand_cols.emplace_back(ctr);
                    need(cand_cols.size() <= kMaxCols, kTag, "too many mmcif _atom_site columns");
                } else {
                    break;
                }
            }
            if (!cand_cols.empty()) {
                found_loop = true;
                col_names = std::move(cand_cols);
                pos = peek;
                // Rewind peek to start of first row after last _atom_site.* line
                std::size_t p2 = ls.off;
                LineSpan tmp{};
                next_line(raw, p2, tmp);  // loop_
                for (std::size_t c = 0; c < col_names.size(); ++c) next_line(raw, p2, tmp);
                rows_start = p2;
                pos = p2;
                break;
            }
        }
    }

    if (!found_loop) {
        BioWriter w;
        RangeAccum ra;
        std::vector<BioBlockMeta> metas;
        std::vector<Bytes> blobs;
        write_directory_and_blobs(w, kSubMmcif, raw.size(), 0U, ra, metas, blobs, raw, View{}, nullptr);
        return {w.take_bytes(), 0U};
    }

    std::vector<MmcifParsedRow> rows;
    rows_end = rows_start;
    while (pos < raw.size()) {
        const std::size_t line_start = pos;
        if (!next_line(raw, pos, ls)) break;
        const std::string_view line = sv_of(raw, ls.off, ls.len);
        if (is_mmcif_table_stop(line)) {
            pos = line_start;
            break;
        }
        MmcifParsedRow pr;
        pr.ls = ls;
        if (!tokenize_mmcif_row(line, col_names.size(), pr)) {
            pr.fallback = true;
        }
        rows.push_back(std::move(pr));
        rows_end = pos;
        need(rows.size() <= kMaxAtoms, kTag, "atom count exceeds cap");
    }

    if (rows.empty()) {
        BioWriter w;
        RangeAccum ra;
        std::vector<BioBlockMeta> metas;
        std::vector<Bytes> blobs;
        write_directory_and_blobs(w, kSubMmcif, raw.size(), 0U, ra, metas, blobs, raw, View{}, nullptr);
        return {w.take_bytes(), 0U};
    }

    const std::size_t nc = col_names.size();
    MmcifSchema schema;
    schema.col_names = std::move(col_names);
    schema.widths.assign(nc - 1U, 1U);

    // Pick mode column width per column, mode trail_ws, mode eol
    std::array<std::size_t, 3> eol_counts{};
    std::unordered_map<std::uint32_t, std::size_t> trail_counts;
    std::vector<std::unordered_map<std::uint32_t, std::size_t>> width_counts(nc - 1U);
    for (const auto& r : rows) {
        if (r.fallback) continue;
        if (r.ls.eol <= 2U) ++eol_counts[r.ls.eol];
        ++trail_counts[r.trail_ws];
        for (std::size_t c = 0; c + 1U < nc; ++c) {
            ++width_counts[c][r.toks[c + 1U].start - r.toks[c].start];
        }
    }
    if (eol_counts[1] > eol_counts[schema.default_eol]) schema.default_eol = 1U;
    if (eol_counts[2] > eol_counts[schema.default_eol]) schema.default_eol = 2U;

    std::size_t best_trail = 0;
    for (const auto& [tw, cnt] : trail_counts) {
        if (cnt > best_trail) {
            best_trail = cnt;
            schema.default_trail_ws = tw;
        }
    }
    for (std::size_t c = 0; c + 1U < nc; ++c) {
        std::size_t best_cnt = 0;
        for (const auto& [cw, cnt] : width_counts[c]) {
            if (cnt > best_cnt) {
                best_cnt = cnt;
                schema.widths[c] = cw;
            }
        }
    }

    const int lbl_asym_idx = schema.col_index("label_asym_id");
    const int auth_asym_idx = schema.col_index("auth_asym_id");
    const int lbl_seq_idx = schema.col_index("label_seq_id");
    const int auth_seq_idx = schema.col_index("auth_seq_id");
    const int model_num_idx = schema.col_index("pdbx_PDB_model_num");

    // Detect multi-model conformational ensemble stride (exact equal-sized MODEL frames).
    std::size_t model_stride = 0U;
    std::size_t block_atoms = kAtomsPerBlock;
    if (model_num_idx >= 0 && rows.size() >= 64U) {
        auto model_tok = [&](std::size_t ri) -> std::string_view {
            const auto& r = rows[ri];
            if (r.fallback || static_cast<std::size_t>(model_num_idx) >= r.toks.size()) return {};
            const auto& t = r.toks[static_cast<std::size_t>(model_num_idx)];
            return sv_of(raw, r.ls.off + t.start, t.end - t.start);
        };
        const std::string_view m0 = model_tok(0U);
        if (!m0.empty()) {
            std::size_t c0 = 0U;
            while (c0 < rows.size() && model_tok(c0) == m0) ++c0;
            if (c0 >= 32U && c0 <= 8192U && c0 < rows.size()) {
                const std::string_view m1 = model_tok(c0);
                std::size_t c1 = 0U;
                while (c0 + c1 < rows.size() && model_tok(c0 + c1) == m1) ++c1;
                if (!m1.empty() && m1 != m0 && c1 == c0) {
                    model_stride = c0;
                    const std::size_t models_per_blk = std::max<std::size_t>(2U, 8192U / model_stride);
                    block_atoms = models_per_blk * model_stride;
                }
            }
        }
    }

    const std::size_t num_blocks = (rows.size() + block_atoms - 1U) / block_atoms;
    need(num_blocks <= kMaxBlocks, kTag, "block count exceeds cap");

    RangeAccum ra;
    std::vector<BioBlockMeta> metas(num_blocks);
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t rb = b * block_atoms;
        const std::size_t re = std::min(rows.size(), rb + block_atoms);
        const std::size_t boff = rows[rb].ls.off;
        const auto& last_ls = rows[re - 1U].ls;
        const std::size_t bend = last_ls.off + last_ls.len +
                                 (last_ls.eol == 0U ? 1U : (last_ls.eol == 1U ? 2U : 0U));
        metas[b].raw_offset = boff;
        metas[b].raw_size = bend - boff;
        metas[b].record_count = re - rb;

        BlockRangeAcc bra;
        for (std::size_t i = rb; i < re; ++i) {
            const auto& r = rows[i];
            if (r.fallback) continue;
            const std::string_view line = sv_of(raw, r.ls.off, r.ls.len);
            auto tok_at = [&](int ci) -> std::string_view {
                if (ci < 0 || static_cast<std::size_t>(ci) >= r.toks.size()) return {};
                const auto& t = r.toks[static_cast<std::size_t>(ci)];
                return line.substr(t.start, t.end - t.start);
            };
            std::string_view chain = tok_at(lbl_asym_idx);
            if (chain.empty() || chain == "." || chain == "?") chain = tok_at(auth_asym_idx);
            if (chain.empty()) chain = ".";

            std::uint64_t seq_val = 0;
            std::int64_t tmp = 0;
            const std::string_view s_lbl = tok_at(lbl_seq_idx);
            if (!s_lbl.empty() && parse_i64_strict(s_lbl, tmp) && tmp > 0) {
                seq_val = static_cast<std::uint64_t>(tmp);
            } else {
                const std::string_view s_auth = tok_at(auth_seq_idx);
                if (!s_auth.empty() && parse_i64_strict(s_auth, tmp) && tmp > 0) {
                    seq_val = static_cast<std::uint64_t>(tmp);
                }
            }
            const std::uint32_t kidx = ra.intern_key(chain);
            need(ra.keys.size() <= kMaxChains, kTag, "too many chains");
            bra.add(kidx, seq_val);
            RangeAccum::merge_range(ra.global_ranges[kidx], seq_val);
        }
        for (std::uint32_t kidx : bra.order) {
            const auto [pmin, pmax] = bra.map[kidx];
            metas[b].ranges.push_back({ra.keys[kidx], pmin, pmax});
        }
    }

    std::vector<Bytes> block_blobs(num_blocks);
    parallel_for(num_blocks, [&](std::size_t b) {
        const std::size_t rb = b * block_atoms;
        const std::size_t re = std::min(rows.size(), rb + block_atoms);
        block_blobs[b] = encode_mmcif_block(raw, schema, rows, rb, re, model_stride);
    });

    BioWriter w;
    write_directory_and_blobs(
        w, kSubMmcif, raw.size(), rows.size(), ra, metas, block_blobs,
        raw.subspan(0, rows_start), raw.subspan(rows_end), &schema);
    return {w.take_bytes(), rows.size()};
}

BuiltContainer encode_pdb_plain(View raw) {
    std::vector<LineSpan> all_lines;
    std::size_t pos = 0;
    LineSpan ls{};
    std::size_t first_atom_line = std::numeric_limits<std::size_t>::max();
    std::size_t last_atom_line = 0;
    std::size_t total_atoms = 0;

    while (next_line(raw, pos, ls)) {
        const std::string_view sv = sv_of(raw, ls.off, ls.len);
        if (is_pdb_atom_line(sv)) {
            if (first_atom_line == std::numeric_limits<std::size_t>::max()) {
                first_atom_line = all_lines.size();
            }
            last_atom_line = all_lines.size();
            ++total_atoms;
            need(total_atoms <= kMaxAtoms, kTag, "pdb atom count exceeds cap");
        }
        all_lines.push_back(ls);
    }

    if (total_atoms == 0U) {
        BioWriter w;
        RangeAccum ra;
        std::vector<BioBlockMeta> metas;
        std::vector<Bytes> blobs;
        write_directory_and_blobs(w, kSubPdb, raw.size(), 0U, ra, metas, blobs, raw, View{}, nullptr);
        return {w.take_bytes(), 0U};
    }

    const std::size_t prefix_end = all_lines[first_atom_line].off;
    const auto& last_ls = all_lines[last_atom_line];
    const std::size_t suffix_start = last_ls.off + last_ls.len +
                                     (last_ls.eol == 0U ? 1U : (last_ls.eol == 1U ? 2U : 0U));

    // Detect multi-model PDB conformational ensemble stride (MODEL/ENDMDL equal atom count).
    std::size_t model_stride = 0U;
    std::size_t block_atoms = kAtomsPerBlock;
    {
        std::vector<std::size_t> model_atom_counts;
        std::size_t cur_m_atoms = 0U;
        for (std::size_t li = first_atom_line; li <= last_atom_line; ++li) {
            const std::string_view sv = sv_of(raw, all_lines[li].off, all_lines[li].len);
            if (is_pdb_atom_line(sv)) {
                ++cur_m_atoms;
            } else if (sv.size() >= 6U && (sv.substr(0, 6) == "ENDMDL" || sv.substr(0, 6) == "MODEL ")) {
                if (cur_m_atoms > 0U) {
                    model_atom_counts.push_back(cur_m_atoms);
                    cur_m_atoms = 0U;
                    if (model_atom_counts.size() >= 2U) break;
                }
            }
        }
        if (cur_m_atoms > 0U && model_atom_counts.size() < 2U) {
            model_atom_counts.push_back(cur_m_atoms);
        }
        if (model_atom_counts.size() >= 2U &&
            model_atom_counts[0] >= 32U && model_atom_counts[0] <= 8192U &&
            model_atom_counts[0] == model_atom_counts[1]) {
            model_stride = model_atom_counts[0];
            const std::size_t models_per_blk = std::max<std::size_t>(2U, 8192U / model_stride);
            block_atoms = models_per_blk * model_stride;
        }
    }

    std::vector<PdbBlockSpan> spans;
    std::size_t cur_begin = first_atom_line;
    std::size_t cur_atoms = 0;
    for (std::size_t li = first_atom_line; li <= last_atom_line; ++li) {
        if (is_pdb_atom_line(sv_of(raw, all_lines[li].off, all_lines[li].len))) {
            ++cur_atoms;
        }
        if (cur_atoms >= block_atoms || li == last_atom_line) {
            const std::size_t boff = all_lines[cur_begin].off;
            const auto& end_ls = all_lines[li];
            const std::size_t bend = end_ls.off + end_ls.len +
                                     (end_ls.eol == 0U ? 1U : (end_ls.eol == 1U ? 2U : 0U));
            spans.push_back({cur_begin, li + 1U, cur_atoms, boff, bend - boff});
            cur_begin = li + 1U;
            cur_atoms = 0;
        }
    }

    const std::size_t num_blocks = spans.size();
    need(num_blocks <= kMaxBlocks, kTag, "pdb block count exceeds cap");

    RangeAccum ra;
    std::vector<BioBlockMeta> metas(num_blocks);
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const auto& sp = spans[b];
        metas[b].raw_offset = sp.raw_offset;
        metas[b].raw_size = sp.raw_size;
        metas[b].record_count = sp.atom_count;

        BlockRangeAcc bra;
        for (std::size_t li = sp.line_begin; li < sp.line_end; ++li) {
            const std::string_view sv = sv_of(raw, all_lines[li].off, all_lines[li].len);
            if (!is_pdb_atom_line(sv)) continue;
            std::string_view chain = ".";
            if (sv.size() >= 22U) {
                const std::string_view c = trim_ws(sv.substr(21U, 1U));
                if (!c.empty()) chain = c;
            }
            std::uint64_t seq_val = 0;
            if (sv.size() >= 26U) {
                std::int64_t tmp = 0;
                if (parse_right_i64(sv.substr(22U, 4U), tmp) && tmp > 0) {
                    seq_val = static_cast<std::uint64_t>(tmp);
                }
            }
            const std::uint32_t kidx = ra.intern_key(chain);
            need(ra.keys.size() <= kMaxChains, kTag, "too many pdb chains");
            bra.add(kidx, seq_val);
            RangeAccum::merge_range(ra.global_ranges[kidx], seq_val);
        }
        for (std::uint32_t kidx : bra.order) {
            const auto [pmin, pmax] = bra.map[kidx];
            metas[b].ranges.push_back({ra.keys[kidx], pmin, pmax});
        }
    }

    std::vector<Bytes> block_blobs(num_blocks);
    parallel_for(num_blocks, [&](std::size_t b) {
        block_blobs[b] = encode_pdb_block(raw, all_lines, spans[b], model_stride);
    });

    BioWriter w;
    write_directory_and_blobs(
        w, kSubPdb, raw.size(), total_atoms, ra, metas, block_blobs,
        raw.subspan(0, prefix_end), raw.subspan(suffix_start), nullptr);
    return {w.take_bytes(), total_atoms};
}

struct ParsedContainerDir {
    BioIndexSummary summary;
    std::size_t prefix_blob_offset = 0;
    std::size_t suffix_blob_offset = 0;
    std::size_t schema_blob_offset = 0;
    std::size_t blocks_start_offset = 0;
    std::size_t inner_end_offset = 0;
};

ParsedContainerDir parse_container_directory(
    View full_payload,
    View inner,
    bool is_gzip
) {
    need(inner.size() >= 6U && std::memcmp(inner.data(), kTag, 4U) == 0, kTag, "invalid HPD1 magic");
    need(inner[4] == kModeIndexed, kTag, "expected mode 0 inner container");

    const std::size_t base_off = static_cast<std::size_t>(inner.data() - full_payload.data());
    BioReader r(inner, 5U, kTag);
    const std::uint8_t subformat = r.u8();
    need(subformat == kSubMmcif || subformat == kSubPdb, kTag, "unknown HPD1 subformat");

    const std::uint64_t raw_bytes = r.varint(kMaxRawBytes);
    const std::uint64_t total_records = r.varint(kMaxAtoms);
    const std::size_t num_blocks = static_cast<std::size_t>(r.varint(kMaxBlocks));

    const std::size_t num_keys = static_cast<std::size_t>(r.varint(kMaxChains));
    std::vector<std::string> dict_keys;
    dict_keys.reserve(num_keys);
    for (std::size_t i = 0; i < num_keys; ++i) {
        dict_keys.push_back(r.take_str(1024U));
    }

    const std::size_t num_global_ranges = static_cast<std::size_t>(r.varint(kMaxChains));
    std::vector<BioRange> key_ranges;
    key_ranges.reserve(num_global_ranges);
    for (std::size_t i = 0; i < num_global_ranges; ++i) {
        const std::size_t kidx = static_cast<std::size_t>(r.varint(num_keys > 0U ? num_keys - 1U : 0U));
        need(kidx < dict_keys.size(), kTag, "global range key out of bounds");
        const std::uint64_t pmin = r.varint(kMaxAtoms);
        const std::uint64_t pmax = r.varint(kMaxAtoms);
        need(pmin <= pmax || pmax == 0U, kTag, "invalid global range bounds");
        key_ranges.push_back({dict_keys[kidx], pmin, pmax});
    }

    std::vector<BioBlockMeta> blocks(num_blocks);
    std::uint64_t rec_sum = 0;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        auto& bm = blocks[b];
        bm.raw_offset = r.varint(raw_bytes);
        bm.raw_size = r.varint(raw_bytes);
        need(bm.raw_offset + bm.raw_size <= raw_bytes, kTag, "block raw range exceeds raw_bytes");
        bm.payload_size = r.varint(kMaxRawBytes);
        bm.record_count = r.varint(kMaxAtoms);
        rec_sum += bm.record_count;
        need(rec_sum <= total_records, kTag, "block record sum exceeds total_records");

        const std::size_t nr = static_cast<std::size_t>(r.varint(kMaxChains));
        bm.ranges.reserve(nr);
        for (std::size_t i = 0; i < nr; ++i) {
            const std::size_t kidx = static_cast<std::size_t>(r.varint(num_keys > 0U ? num_keys - 1U : 0U));
            need(kidx < dict_keys.size(), kTag, "block range key out of bounds");
            const std::uint64_t pmin = r.varint(kMaxAtoms);
            const std::uint64_t pmax = r.varint(kMaxAtoms);
            need(pmin <= pmax || pmax == 0U, kTag, "invalid block range bounds");
            bm.ranges.push_back({dict_keys[kidx], pmin, pmax});
        }
    }
    need(rec_sum == total_records, kTag, "block record sum mismatch");

    ParsedContainerDir dir;
    dir.prefix_blob_offset = r.pos;
    skip_lane(r, raw_bytes);
    dir.suffix_blob_offset = r.pos;
    skip_lane(r, raw_bytes);
    if (subformat == kSubMmcif && num_blocks > 0U) {
        dir.schema_blob_offset = r.pos;
        skip_lane(r, 1024U * 1024U);
    }
    dir.blocks_start_offset = r.pos;

    std::size_t cur_off = r.pos;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t psize = static_cast<std::size_t>(blocks[b].payload_size);
        need(psize <= inner.size() - cur_off, kTag, "truncated block payload");
        blocks[b].payload_offset = base_off + cur_off;
        cur_off += psize;
    }
    need(cur_off == inner.size(), kTag, "trailing bytes after HPD1 blocks");
    dir.inner_end_offset = cur_off;

    dir.summary.indexed = true;
    dir.summary.is_gzip_wrapped = is_gzip;
    dir.summary.subformat = subformat;
    dir.summary.raw_bytes = raw_bytes;
    dir.summary.compressed_bytes = full_payload.size();
    dir.summary.total_records = total_records;
    dir.summary.num_blocks = num_blocks;
    dir.summary.dict_keys = std::move(dict_keys);
    dir.summary.key_ranges = std::move(key_ranges);
    dir.summary.blocks = std::move(blocks);
    return dir;
}

Bytes decode_indexed_plain(View inner) {
    const ParsedContainerDir dir = parse_container_directory(inner, inner, false);
    const std::size_t raw_bytes = static_cast<std::size_t>(dir.summary.raw_bytes);
    const std::size_t num_blocks = dir.summary.blocks.size();

    BioReader pr(inner, dir.prefix_blob_offset, kTag);
    const Bytes prefix = decompress_lane(pr, raw_bytes);
    const Bytes suffix = decompress_lane(pr, raw_bytes);

    MmcifSchema schema;
    if (dir.summary.subformat == kSubMmcif && num_blocks > 0U) {
        const Bytes schema_raw = decompress_lane(pr, 1024U * 1024U);
        schema = MmcifSchema::deserialize(schema_raw);
    }

    std::vector<Bytes> decoded_blocks(num_blocks);
    parallel_for(num_blocks, [&](std::size_t b) {
        const auto& bm = dir.summary.blocks[b];
        const View bview = inner.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        DecodedBlockLines dec = (dir.summary.subformat == kSubMmcif)
            ? decode_mmcif_block(bview, schema, static_cast<std::size_t>(bm.record_count), false)
            : decode_pdb_block(bview, static_cast<std::size_t>(bm.record_count), false);
        need(dec.raw_bytes.size() == bm.raw_size, kTag, "decoded block raw_size mismatch");
        decoded_blocks[b] = std::move(dec.raw_bytes);
    });

    Bytes out;
    out.reserve(raw_bytes);
    out.insert(out.end(), prefix.begin(), prefix.end());
    for (const auto& db : decoded_blocks) out.insert(out.end(), db.begin(), db.end());
    out.insert(out.end(), suffix.begin(), suffix.end());
    need(out.size() == raw_bytes, kTag, "decoded total raw_bytes mismatch");
    return out;
}

GzipLimits gzip_limits() noexcept {
    GzipLimits lim{};
    lim.max_stream_raw_bytes = kMaxStreamRawBytes;
    lim.tag = kTag;
    return lim;
}

}  // namespace

bool is_pdb_stream(std::span<const std::uint8_t> prefix) noexcept {
    if (prefix.empty()) return false;
    if (has_gzip_magic(prefix)) {
        const Bytes inf = peek_gzip_prefix(prefix, 16384U, 16U, false);
        if (inf.empty()) return false;
        return detect_plain_subformat(inf) != 0U;
    }
    return detect_plain_subformat(prefix) != 0U;
}

bool is_pdb_candidate(std::span<const std::uint8_t> data) noexcept {
    if (data.empty() || data.size() > kMaxStreamRawBytes) return false;
    return is_pdb_stream(data);
}

std::vector<std::uint8_t> encode_pdb(std::span<const std::uint8_t> raw, EncodeStats* stats) {
    need(!raw.empty(), kTag, "empty input");
    need(raw.size() <= kMaxStreamRawBytes, kTag, "input exceeds max stream size");

    if (has_gzip_magic(raw)) {
        const GzipLimits lim = gzip_limits();
        const auto analyzed = GzipReplayEnvelope::analyze_all(raw, lim);
        const std::uint8_t sub = detect_plain_subformat(analyzed.inflated);
        need(sub != 0U, kTag, "gzip payload is not valid mmCIF or PDB");
        need(analyzed.inflated.size() <= kMaxRawBytes, kTag, "inflated structure exceeds max size");

        const BuiltContainer inner = (sub == kSubMmcif)
            ? encode_mmcif_plain(analyzed.inflated)
            : encode_pdb_plain(analyzed.inflated);

        Bytes out;
        GzipReplayEnvelope::write_envelope(out, kTag, kModeGzip, analyzed, raw, inner.payload, lim);
        if (stats) {
            stats->raw_bytes = raw.size();
            stats->encoded_bytes = out.size();
            stats->atom_count = inner.atom_count;
            stats->subformat = sub;
            stats->is_gzip = true;
        }
        return out;
    }

    const std::uint8_t sub = detect_plain_subformat(raw);
    need(sub != 0U, kTag, "input is not valid mmCIF or PDB");
    need(raw.size() <= kMaxRawBytes, kTag, "input exceeds max plain size");

    const BuiltContainer built = (sub == kSubMmcif)
        ? encode_mmcif_plain(raw)
        : encode_pdb_plain(raw);

    if (stats) {
        stats->raw_bytes = raw.size();
        stats->encoded_bytes = built.payload.size();
        stats->atom_count = built.atom_count;
        stats->subformat = sub;
        stats->is_gzip = false;
    }
    return built.payload;
}

std::vector<std::uint8_t> decode_pdb(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), kTag, 4U) == 0, kTag, "invalid HPD1 magic");
    const std::uint8_t mode = payload[4];
    if (mode == kModeIndexed) {
        return decode_indexed_plain(payload);
    }
    if (mode == kModeGzip) {
        BioReader r(payload, 5U, kTag);
        return GzipReplayEnvelope::decode_envelope(
            r,
            [](View inner) {
                need(inner.size() >= 5U && inner[4] == kModeIndexed, kTag, "invalid gzip inner mode");
                return decode_indexed_plain(inner);
            },
            gzip_limits());
    }
    fail(kTag, "unknown HPD1 mode");
}

BioIndexSummary inspect_pdb_index(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), kTag, 4U) == 0, kTag, "invalid HPD1 magic");
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeGzip) {
        is_gz = true;
        inner = GzipReplayEnvelope::unwrap_inner(payload, kTag, kModeGzip, gzip_limits());
    } else {
        need(mode == kModeIndexed, kTag, "unknown HPD1 mode");
    }
    return parse_container_directory(payload, inner, is_gz).summary;
}

BioQueryResult query_pdb_payload(std::span<const std::uint8_t> payload, const BioQuerySpec& q) {
    need(payload.size() >= 5U && std::memcmp(payload.data(), kTag, 4U) == 0, kTag, "invalid HPD1 magic");
    const std::uint8_t mode = payload[4];
    View inner = payload;
    bool is_gz = false;
    if (mode == kModeGzip) {
        is_gz = true;
        inner = GzipReplayEnvelope::unwrap_inner(payload, kTag, kModeGzip, gzip_limits());
    } else {
        need(mode == kModeIndexed, kTag, "unknown HPD1 mode");
    }

    const ParsedContainerDir dir = parse_container_directory(payload, inner, is_gz);
    BioQueryResult res;
    res.index = dir.summary;
    if (q.info_only) return res;

    const std::size_t raw_bytes = static_cast<std::size_t>(dir.summary.raw_bytes);
    if (q.include_header) {
        BioReader pr(inner, dir.prefix_blob_offset, kTag);
        const Bytes prefix = decompress_lane(pr, raw_bytes);
        std::size_t ppos = 0;
        LineSpan pls{};
        while (next_line(prefix, ppos, pls)) {
            res.header_lines.emplace_back(sv_of(prefix, pls.off, pls.len));
        }
    }

    const std::size_t num_blocks = dir.summary.blocks.size();
    if (num_blocks == 0U) return res;

    MmcifSchema schema;
    int lbl_asym_idx = -1;
    int auth_asym_idx = -1;
    int lbl_seq_idx = -1;
    int auth_seq_idx = -1;
    if (dir.summary.subformat == kSubMmcif) {
        BioReader sr(inner, dir.schema_blob_offset, kTag);
        const Bytes schema_raw = decompress_lane(sr, 1024U * 1024U);
        schema = MmcifSchema::deserialize(schema_raw);
        lbl_asym_idx = schema.col_index("label_asym_id");
        auth_asym_idx = schema.col_index("auth_asym_id");
        lbl_seq_idx = schema.col_index("label_seq_id");
        auth_seq_idx = schema.col_index("auth_seq_id");
    }

    const std::size_t max_rows = (q.limit == 0U) ? 100000U : q.limit;

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const auto& bm = dir.summary.blocks[b];
        if (!block_overlaps_query(bm, q, false)) continue;

        const View bview = payload.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        const DecodedBlockLines dec = (dir.summary.subformat == kSubMmcif)
            ? decode_mmcif_block(bview, schema, static_cast<std::size_t>(bm.record_count), true)
            : decode_pdb_block(bview, static_cast<std::size_t>(bm.record_count), true);

        ++res.blocks_decoded;
        res.raw_bytes_decoded += dec.raw_bytes.size();

        const std::size_t n_lines = dec.lines_no_eol.size();
        for (std::size_t li = 0; li < n_lines; ++li) {
            if (!dec.is_normal_row[li]) continue;
            const std::string& line = dec.lines_no_eol[li];

            if (!q.key.empty()) {
                bool key_ok = false;
                if (dir.summary.subformat == kSubMmcif) {
                    if (lbl_asym_idx >= 0 && dec.cols[static_cast<std::size_t>(lbl_asym_idx)][li] == q.key) {
                        key_ok = true;
                    } else if (auth_asym_idx >= 0 && dec.cols[static_cast<std::size_t>(auth_asym_idx)][li] == q.key) {
                        key_ok = true;
                    }
                } else {
                    key_ok = (dec.cols[0][li] == q.key);
                }
                if (!key_ok) continue;
            }

            if (q.pos_start > 0U || q.pos_end > 0U) {
                std::uint64_t seq = 0;
                std::int64_t tmp = 0;
                if (dir.summary.subformat == kSubMmcif) {
                    if (lbl_seq_idx >= 0 &&
                        parse_i64_strict(dec.cols[static_cast<std::size_t>(lbl_seq_idx)][li], tmp) && tmp > 0) {
                        seq = static_cast<std::uint64_t>(tmp);
                    } else if (auth_seq_idx >= 0 &&
                               parse_i64_strict(dec.cols[static_cast<std::size_t>(auth_seq_idx)][li], tmp) && tmp > 0) {
                        seq = static_cast<std::uint64_t>(tmp);
                    }
                } else {
                    if (parse_i64_strict(dec.cols[1][li], tmp) && tmp > 0) {
                        seq = static_cast<std::uint64_t>(tmp);
                    }
                }
                if (seq == 0U) continue;
                if (q.pos_start > 0U && seq < q.pos_start) continue;
                if (q.pos_end > 0U && seq > q.pos_end) continue;
            }

            if (!q.filter_token.empty() && line.find(q.filter_token) == std::string::npos) {
                continue;
            }

            if (res.matched_lines.size() < max_rows) {
                res.matched_lines.push_back(line);
                ++res.records_matched;
            } else {
                res.truncated = true;
                break;
            }
        }
        if (res.truncated) break;
    }

    return res;
}

}  // namespace halo::pdb
