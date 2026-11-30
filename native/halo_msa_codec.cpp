#include "halo_msa_codec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::msa {

namespace {

using halo::bio_common::BioBlockMeta;
using halo::bio_common::BioIndexSummary;
using halo::bio_common::BioQueryResult;
using halo::bio_common::BioQuerySpec;
using halo::bio_common::BioRange;
using halo::bio_common::BioReader;
using halo::bio_common::BioWriter;
using halo::bio_common::BlobHeaderStyle;
using halo::bio_common::Bytes;
using halo::bio_common::GzipAnalyzedStream;
using halo::bio_common::GzipLimits;
using halo::bio_common::GzipReplayEnvelope;
using halo::bio_common::LaneCompressOptions;
using halo::bio_common::LineSpan;
using halo::bio_common::StringDict;
using halo::bio_common::View;
using halo::bio_common::append_eol;
using halo::bio_common::block_overlaps_query;
using halo::bio_common::compress_lane;
using halo::bio_common::decompress_lane;
using halo::bio_common::deserialize_dict;
using halo::bio_common::fail;
using halo::bio_common::modern_lane_opts;
using halo::bio_common::need;
using halo::bio_common::next_line;
using halo::bio_common::parallel_for;
using halo::bio_common::parse_u64_strict;
using halo::bio_common::peek_gzip_prefix;
using halo::bio_common::put_u8;
using halo::bio_common::put_varint;
using halo::bio_common::sv_of;
using halo::bio_common::zigzag_dec;
using halo::bio_common::zigzag_enc;

constexpr std::string_view kMagic = "HMS1";
constexpr const char* kTag = "HMS1";

constexpr std::uint8_t kModeIndexed = 0U;
constexpr std::uint8_t kModeGzip = 1U;

constexpr std::uint8_t kSubA3m = 1U;
constexpr std::uint8_t kSubSto = 2U;

constexpr std::size_t kA3mBlockSeqs = 1024U;
constexpr std::size_t kStoBlockSeqs = 2048U;

constexpr std::uint64_t kMaxRawBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxLaneRawBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxBlockRawBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxSeqs = 100000000ULL;
constexpr std::uint64_t kMaxWidth = 10000000ULL;
constexpr std::size_t kMaxOps = 16ULL * 1024ULL * 1024ULL;

constexpr BlobHeaderStyle kBlobStyle = BlobHeaderStyle::AlwaysWriteCompLen;

LaneCompressOptions lane_opts() noexcept {
    LaneCompressOptions o = modern_lane_opts(true, true);
    o.zstd_med_threshold = 2U * 1024U * 1024U;
    o.lzma_max_dict = 8U * 1024U * 1024U;
    o.lzma_search_depth = 32U;
    return o;
}

GzipLimits msa_gzip_limits() noexcept {
    GzipLimits lim{};
    lim.max_stream_raw_bytes = kMaxRawBytes;
    lim.meta_blob_style = kBlobStyle;
    lim.tag = kTag;
    return lim;
}

bool is_gzip_magic(View data) noexcept {
    return data.size() >= 18U && data[0] == 0x1FU && data[1] == 0x8BU && data[2] == 0x08U;
}

bool is_lower_az(char c) noexcept {
    return c >= 'a' && c <= 'z';
}

bool is_stockholm_magic_line(std::string_view sv) noexcept {
    if (!sv.starts_with("# STOCKHOLM 1.0")) return false;
    if (sv.size() == 15U) return true;
    const char next = sv[15U];
    return next == ' ' || next == '\t';
}

bool detect_plain_msa(View data, bool allow_truncated_tail, std::uint8_t& out_sub) noexcept {
    if (data.empty()) return false;
    std::size_t pos = 0;
    LineSpan ls{};
    if (!next_line(data, pos, ls)) return false;
    const std::string_view first = sv_of(data, ls.off, ls.len);

    // 1. Check Stockholm (# STOCKHOLM 1.0)
    if (is_stockholm_magic_line(first)) {
        if (allow_truncated_tail) {
            out_sub = kSubSto;
            return true;
        }
        bool has_term = false;
        bool has_aln = false;
        while (next_line(data, pos, ls)) {
            const std::string_view sv = sv_of(data, ls.off, ls.len);
            if (sv.find('\0') != std::string_view::npos) return false;
            if (sv == "//") {
                has_term = true;
            } else if (!sv.empty() && sv[0] != '#') {
                if (sv.find(' ') == std::string_view::npos && sv.find('\t') == std::string_view::npos) {
                    return false;
                }
                has_aln = true;
            }
        }
        if (has_term && has_aln) {
            out_sub = kSubSto;
            return true;
        }
        return false;
    }

    // 2. Check A3M (FASTA-style > headers, >= 4 seqs, identical match-state length L >= 16,
    //    and at least one '-' gap or lowercase insertion so unaligned DNA FASTA stays HFQ1).
    pos = 0;
    bool saw_header = false;
    bool in_seq = false;
    std::size_t seq_count = 0;
    std::size_t complete_seqs = 0;
    std::size_t first_match_len = 0;
    std::size_t cur_match_len = 0;
    bool cur_has_seq_bytes = false;
    bool saw_gap_or_ins = false;

    auto finish_seq = [&](bool is_complete_boundary) -> bool {
        if (!in_seq) return true;
        if (!cur_has_seq_bytes) {
            return !is_complete_boundary && allow_truncated_tail;
        }
        if (complete_seqs == 0U) {
            if (!is_complete_boundary && allow_truncated_tail) {
                return cur_match_len <= kMaxWidth;
            }
            if (cur_match_len < 16U) return false;
            first_match_len = cur_match_len;
            ++complete_seqs;
            return true;
        }
        if (!is_complete_boundary && allow_truncated_tail) {
            if (cur_match_len > first_match_len) return false;
            if (cur_match_len == first_match_len) ++complete_seqs;
            return true;
        }
        if (cur_match_len != first_match_len) return false;
        ++complete_seqs;
        return true;
    };

    while (next_line(data, pos, ls)) {
        const std::string_view sv = sv_of(data, ls.off, ls.len);
        if (sv.find('\0') != std::string_view::npos) return false;
        if (!saw_header) {
            if (sv.empty()) return false;
            if (sv[0] == '#') continue;
            if (sv[0] != '>') return false;
            saw_header = true;
            in_seq = true;
            ++seq_count;
            cur_match_len = 0;
            cur_has_seq_bytes = false;
            continue;
        }
        if (sv.empty()) {
            // Only allow trailing blank lines at EOF in complete mode
            if (!allow_truncated_tail) {
                std::size_t p2 = pos;
                LineSpan ls2{};
                while (next_line(data, p2, ls2)) {
                    if (ls2.len != 0U) return false;
                }
                break;
            }
            return false;
        }
        if (sv[0] == '>') {
            if (!finish_seq(true)) return false;
            ++seq_count;
            cur_match_len = 0;
            cur_has_seq_bytes = false;
            continue;
        }
        for (char c : sv) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 33U || uc > 126U) return false;
            cur_has_seq_bytes = true;
            if (is_lower_az(c)) {
                saw_gap_or_ins = true;
            } else {
                ++cur_match_len;
                if (c == '-') saw_gap_or_ins = true;
            }
        }
    }

    if (!saw_header || !finish_seq(!allow_truncated_tail)) return false;
    const std::size_t ok_seqs = allow_truncated_tail ? complete_seqs : seq_count;
    if (ok_seqs < 4U || first_match_len < 16U || !saw_gap_or_ins) return false;
    out_sub = kSubA3m;
    return true;
}

void compress_best_matrix(
    View row_major,
    std::size_t n_rows,
    std::size_t width,
    bool uniform_width,
    Bytes& out_comp,
    std::uint8_t& out_layout
) {
    const LaneCompressOptions opts = lane_opts();
    Bytes row_comp;
    compress_lane(row_comp, row_major, opts);
    out_layout = 0U;
    out_comp = std::move(row_comp);

    if (uniform_width && n_rows > 1U && width > 1U && row_major.size() == n_rows * width) {
        Bytes col_major(row_major.size());
        for (std::size_t r = 0; r < n_rows; ++r) {
            const std::uint8_t* src = row_major.data() + r * width;
            for (std::size_t c = 0; c < width; ++c) {
                col_major[c * n_rows + r] = src[c];
            }
        }
        Bytes col_comp;
        compress_lane(col_comp, col_major, opts);
        if (col_comp.size() < out_comp.size()) {
            out_layout = 1U;
            out_comp = std::move(col_comp);
        }
    }
}

Bytes decompress_matrix(
    BioReader& r,
    std::uint8_t layout,
    std::size_t n_rows,
    std::size_t width,
    std::size_t expected_raw_len
) {
    Bytes raw = decompress_lane(r, kMaxBlockRawBytes, kBlobStyle);
    need(raw.size() == expected_raw_len, kTag, "matrix raw length mismatch");
    if (layout == 0U) return raw;
    need(layout == 1U, kTag, "unknown matrix layout");
    need(n_rows == 0U || width <= kMaxBlockRawBytes / n_rows, kTag, "matrix dimension overflow");
    need(raw.size() == n_rows * width, kTag, "column-major matrix size mismatch");
    Bytes row_major(raw.size());
    for (std::size_t c = 0; c < width; ++c) {
        const std::uint8_t* src = raw.data() + c * n_rows;
        for (std::size_t r_idx = 0; r_idx < n_rows; ++r_idx) {
            row_major[r_idx * width + c] = src[r_idx];
        }
    }
    return row_major;
}

// ======================= A3M (subformat = 1) =======================

struct A3mRecord {
    std::size_t hdr_off = 0;
    std::size_t hdr_len = 0;
    std::uint8_t hdr_eol = 0;
    std::size_t first_seq_line_idx = 0;
    std::size_t num_seq_lines = 0;
    std::size_t raw_off = 0;
    std::size_t raw_end = 0;
};

struct A3mSeqLine {
    std::size_t off = 0;
    std::size_t len = 0;
    std::uint8_t eol = 0;
};

struct A3mParsed {
    std::vector<std::pair<std::string_view, std::uint8_t>> leading_comments;
    std::vector<A3mRecord> records;
    std::vector<A3mSeqLine> seq_lines;
    std::vector<std::uint8_t> trailing_blank_eols;
    std::size_t match_width = 0;
};

A3mParsed parse_a3m(View raw) {
    A3mParsed p;
    std::size_t pos = 0;
    LineSpan ls{};
    bool in_records = false;
    bool in_trailing_blanks = false;

    while (next_line(raw, pos, ls)) {
        const std::string_view sv = sv_of(raw, ls.off, ls.len);
        need(sv.find('\0') == std::string_view::npos, kTag, "NUL byte in A3M");
        if (!in_records) {
            if (sv.empty()) fail(kTag, "unexpected blank line before A3M records");
            if (sv[0] == '#') {
                p.leading_comments.emplace_back(sv, ls.eol);
                continue;
            }
            need(sv[0] == '>', kTag, "A3M must start with '>' header");
            in_records = true;
            A3mRecord rec{};
            rec.hdr_off = ls.off;
            rec.hdr_len = ls.len;
            rec.hdr_eol = ls.eol;
            rec.first_seq_line_idx = p.seq_lines.size();
            rec.raw_off = ls.off;
            rec.raw_end = pos;
            p.records.push_back(rec);
            continue;
        }
        if (sv.empty()) {
            in_trailing_blanks = true;
            p.trailing_blank_eols.push_back(ls.eol);
            continue;
        }
        need(!in_trailing_blanks, kTag, "blank line mid-file in A3M");
        if (sv[0] == '>') {
            need(p.records.back().num_seq_lines > 0U, kTag, "A3M record without sequence");
            A3mRecord rec{};
            rec.hdr_off = ls.off;
            rec.hdr_len = ls.len;
            rec.hdr_eol = ls.eol;
            rec.first_seq_line_idx = p.seq_lines.size();
            rec.raw_off = ls.off;
            rec.raw_end = pos;
            p.records.push_back(rec);
            continue;
        }
        p.seq_lines.push_back({ls.off, ls.len, ls.eol});
        ++p.records.back().num_seq_lines;
        p.records.back().raw_end = pos;
    }

    need(p.records.size() >= 4U, kTag, "A3M requires at least 4 sequences");
    need(p.records.back().num_seq_lines > 0U, kTag, "last A3M record without sequence");

    bool saw_gap_or_ins = false;
    for (std::size_t i = 0; i < p.records.size(); ++i) {
        const auto& rec = p.records[i];
        std::size_t mlen = 0;
        for (std::size_t li = 0; li < rec.num_seq_lines; ++li) {
            const auto& sl = p.seq_lines[rec.first_seq_line_idx + li];
            const std::string_view sv = sv_of(raw, sl.off, sl.len);
            for (char c : sv) {
                if (is_lower_az(c)) {
                    saw_gap_or_ins = true;
                } else {
                    ++mlen;
                    if (c == '-') saw_gap_or_ins = true;
                }
            }
        }
        if (i == 0U) {
            need(mlen >= 16U && mlen <= kMaxWidth, kTag, "A3M match width out of range");
            p.match_width = mlen;
        } else {
            need(mlen == p.match_width, kTag, "inconsistent A3M match-state length");
        }
    }
    need(saw_gap_or_ins, kTag, "unaligned FASTA is not A3M");
    return p;
}

Bytes encode_a3m_header_blob(const A3mParsed& p) {
    BioWriter w;
    w.varint(p.leading_comments.size());
    Bytes comm_raw;
    for (const auto& [sv, eol] : p.leading_comments) {
        comm_raw.insert(comm_raw.end(), sv.begin(), sv.end());
        append_eol(comm_raw, eol);
    }
    compress_lane(w.buf, comm_raw, lane_opts());
    w.varint(p.trailing_blank_eols.size());
    if (!p.trailing_blank_eols.empty()) {
        compress_lane(w.buf, p.trailing_blank_eols, lane_opts());
    }
    return w.take_bytes();
}

void decode_a3m_header_blob(
    View blob,
    Bytes& out_leading,
    Bytes& out_trailing,
    std::vector<std::string>* header_lines_out
) {
    BioReader r(blob, 0U, kTag);
    const std::size_t n_comm = static_cast<std::size_t>(r.varint(kMaxOps));
    out_leading = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    if (header_lines_out && n_comm > 0U) {
        std::size_t pos = 0;
        LineSpan ls{};
        while (next_line(out_leading, pos, ls)) {
            header_lines_out->emplace_back(sv_of(out_leading, ls.off, ls.len));
        }
    }
    const std::size_t n_trail = static_cast<std::size_t>(r.varint(kMaxOps));
    if (n_trail > 0U) {
        const Bytes eols = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        need(eols.size() == n_trail, kTag, "A3M trailing EOL count mismatch");
        for (std::uint8_t e : eols) append_eol(out_trailing, e);
    }
    r.finish("trailing bytes in A3M header blob");
}

Bytes encode_a3m_block(View raw, const A3mParsed& p, std::size_t seq_start, std::size_t seq_end) {
    const std::size_t n = seq_end - seq_start;
    const std::size_t L = p.match_width;
    const LaneCompressOptions opts = lane_opts();

    bool all_simple_lf = true;
    std::size_t tab_hdr_cnt = 0;
    std::size_t max_tabs = 1U;
    std::vector<std::uint8_t> hdr_col_counts(n, 1U);

    for (std::size_t i = 0; i < n; ++i) {
        const auto& rec = p.records[seq_start + i];
        if (rec.hdr_eol != 0U || rec.num_seq_lines != 1U ||
            p.seq_lines[rec.first_seq_line_idx].eol != 0U) {
            all_simple_lf = false;
        }
        const std::string_view hdr = sv_of(raw, rec.hdr_off, rec.hdr_len);
        std::size_t cols = 1U;
        for (char c : hdr) {
            if (c == '\t') ++cols;
        }
        if (cols > 1U) ++tab_hdr_cnt;
        if (cols <= 64U) {
            hdr_col_counts[i] = static_cast<std::uint8_t>(cols);
            if (cols > max_tabs) max_tabs = cols;
        } else {
            tab_hdr_cnt = 0U;
            max_tabs = 1U;
        }
    }

    const bool use_col_hdrs = (max_tabs > 1U && tab_hdr_cnt * 2U >= n);

    Bytes row_major;
    row_major.resize(n * L);
    Bytes ins_counts;
    Bytes ins_pos_deltas;
    Bytes ins_lens;
    Bytes ins_chars;
    std::uint64_t total_ins = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const auto& rec = p.records[seq_start + i];
        std::size_t m_pos = 0;
        std::size_t cnt = 0;
        std::size_t prev_m = 0;
        std::uint8_t* dst = row_major.data() + i * L;

        std::size_t run_len = 0;
        for (std::size_t li = 0; li < rec.num_seq_lines; ++li) {
            const auto& sl = p.seq_lines[rec.first_seq_line_idx + li];
            const std::string_view sv = sv_of(raw, sl.off, sl.len);
            for (char c : sv) {
                if (is_lower_az(c)) {
                    ins_chars.push_back(static_cast<std::uint8_t>(c));
                    ++run_len;
                } else {
                    if (run_len > 0U) {
                        const std::size_t delta = (cnt == 0U) ? m_pos : (m_pos - prev_m - 1U);
                        put_varint(ins_pos_deltas, delta);
                        put_varint(ins_lens, run_len);
                        prev_m = m_pos;
                        ++cnt;
                        total_ins += run_len;
                        run_len = 0;
                    }
                    dst[m_pos++] = static_cast<std::uint8_t>(c);
                }
            }
        }
        if (run_len > 0U) {
            const std::size_t delta = (cnt == 0U) ? m_pos : (m_pos - prev_m - 1U);
            put_varint(ins_pos_deltas, delta);
            put_varint(ins_lens, run_len);
            ++cnt;
            total_ins += run_len;
        }
        put_varint(ins_counts, cnt);
    }

    BioWriter bw;
    bw.u8(all_simple_lf ? 1U : 0U);
    if (!all_simple_lf) {
        Bytes shape;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& rec = p.records[seq_start + i];
            put_u8(shape, rec.hdr_eol);
            put_varint(shape, rec.num_seq_lines);
            for (std::size_t li = 0; li < rec.num_seq_lines; ++li) {
                const auto& sl = p.seq_lines[rec.first_seq_line_idx + li];
                if (rec.num_seq_lines > 1U) put_varint(shape, sl.len);
                put_u8(shape, sl.eol);
            }
        }
        compress_lane(bw.buf, shape, opts);
    }

    if (use_col_hdrs) {
        bw.u8(1U);
        bw.u8(static_cast<std::uint8_t>(max_tabs));
        compress_lane(bw.buf, hdr_col_counts, opts);
        std::vector<Bytes> col_bufs(max_tabs);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& rec = p.records[seq_start + i];
            const std::string_view hdr = sv_of(raw, rec.hdr_off, rec.hdr_len);
            std::size_t start = 0;
            for (std::size_t c = 0; c < hdr_col_counts[i]; ++c) {
                const std::size_t tab = (c + 1U < hdr_col_counts[i])
                    ? hdr.find('\t', start)
                    : std::string_view::npos;
                const std::string_view field = (tab == std::string_view::npos)
                    ? hdr.substr(start)
                    : hdr.substr(start, tab - start);
                col_bufs[c].insert(col_bufs[c].end(), field.begin(), field.end());
                col_bufs[c].push_back('\n');
                if (tab != std::string_view::npos) start = tab + 1U;
            }
        }
        for (std::size_t c = 0; c < max_tabs; ++c) {
            compress_lane(bw.buf, col_bufs[c], opts);
        }
    } else {
        bw.u8(0U);
        Bytes hdrs;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& rec = p.records[seq_start + i];
            const std::string_view hdr = sv_of(raw, rec.hdr_off, rec.hdr_len);
            hdrs.insert(hdrs.end(), hdr.begin(), hdr.end());
            hdrs.push_back('\n');
        }
        compress_lane(bw.buf, hdrs, opts);
    }

    Bytes mat_comp;
    std::uint8_t mat_layout = 0U;
    compress_best_matrix(row_major, n, L, true, mat_comp, mat_layout);
    bw.u8(mat_layout);
    bw.bytes(mat_comp);

    if (total_ins == 0U) {
        bw.u8(0U);
    } else {
        bw.u8(1U);
        compress_lane(bw.buf, ins_counts, opts);
        compress_lane(bw.buf, ins_pos_deltas, opts);
        compress_lane(bw.buf, ins_lens, opts);
        compress_lane(bw.buf, ins_chars, opts);
    }
    return bw.take_bytes();
}

struct A3mDecodedBlock {
    std::vector<std::string> headers;
    std::vector<std::string> seqs;  // full sequence with insertions
    std::vector<std::uint8_t> hdr_eols;
    std::vector<std::vector<std::pair<std::size_t, std::uint8_t>>> line_wraps;
    bool all_simple_lf = true;
};

A3mDecodedBlock decode_a3m_block(View payload, std::size_t n, std::size_t L) {
    need(n > 0U && L > 0U, kTag, "empty A3M block");
    need(n <= kMaxBlockRawBytes / L, kTag, "A3M block matrix overflow");
    BioReader r(payload, 0U, kTag);
    A3mDecodedBlock blk;
    blk.all_simple_lf = (r.u8() != 0U);
    if (!blk.all_simple_lf) {
        const Bytes shape = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        BioReader sr(shape, 0U, kTag);
        blk.hdr_eols.resize(n);
        blk.line_wraps.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            blk.hdr_eols[i] = sr.u8();
            need(blk.hdr_eols[i] <= 2U, kTag, "invalid EOL tag");
            const std::size_t nl = static_cast<std::size_t>(sr.varint(kMaxWidth + 1U));
            need(nl >= 1U, kTag, "zero seq lines in A3M");
            blk.line_wraps[i].resize(nl);
            for (std::size_t li = 0; li < nl; ++li) {
                const std::size_t llen = (nl > 1U) ? static_cast<std::size_t>(sr.varint(kMaxLaneRawBytes)) : 0U;
                const std::uint8_t leol = sr.u8();
                need(leol <= 2U, kTag, "invalid line EOL tag");
                blk.line_wraps[i][li] = {llen, leol};
            }
        }
        sr.finish("trailing bytes in A3M shape");
    }

    const std::uint8_t hdr_mode = r.u8();
    blk.headers.resize(n);
    if (hdr_mode == 1U) {
        const std::size_t max_tabs = r.u8();
        need(max_tabs >= 2U && max_tabs <= 64U, kTag, "invalid A3M header column count");
        const Bytes col_cnts = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        need(col_cnts.size() == n, kTag, "header col_cnts mismatch");
        std::vector<Bytes> cols_raw(max_tabs);
        std::vector<std::size_t> col_pos(max_tabs, 0U);
        for (std::size_t c = 0; c < max_tabs; ++c) {
            cols_raw[c] = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t cc = col_cnts[i];
            need(cc >= 1U && cc <= max_tabs, kTag, "header col count out of range");
            std::string h;
            for (std::size_t c = 0; c < cc; ++c) {
                if (c > 0U) h.push_back('\t');
                LineSpan ls{};
                need(next_line(cols_raw[c], col_pos[c], ls) && ls.eol == 0U, kTag, "truncated header col");
                h.append(sv_of(cols_raw[c], ls.off, ls.len));
            }
            blk.headers[i] = std::move(h);
        }
        for (std::size_t c = 0; c < max_tabs; ++c) {
            need(col_pos[c] == cols_raw[c].size(), kTag, "trailing bytes in header col");
        }
    } else {
        need(hdr_mode == 0U, kTag, "unknown A3M header mode");
        const Bytes hdrs_raw = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        std::size_t pos = 0;
        for (std::size_t i = 0; i < n; ++i) {
            LineSpan ls{};
            need(next_line(hdrs_raw, pos, ls) && ls.eol == 0U, kTag, "truncated A3M header");
            blk.headers[i] = std::string(sv_of(hdrs_raw, ls.off, ls.len));
        }
        need(pos == hdrs_raw.size(), kTag, "trailing bytes in A3M headers");
    }

    const std::uint8_t mat_layout = r.u8();
    const Bytes row_major = decompress_matrix(r, mat_layout, n, L, n * L);

    const std::uint8_t has_ins = r.u8();
    need(has_ins <= 1U, kTag, "invalid has_ins flag");
    blk.seqs.resize(n);
    if (has_ins == 0U) {
        for (std::size_t i = 0; i < n; ++i) {
            blk.seqs[i].assign(reinterpret_cast<const char*>(row_major.data() + i * L), L);
        }
    } else {
        const Bytes ins_counts = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const Bytes ins_pos = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const Bytes ins_lens = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const Bytes ins_chars = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);

        BioReader rc(ins_counts, 0U, kTag);
        BioReader rp(ins_pos, 0U, kTag);
        BioReader rl(ins_lens, 0U, kTag);
        std::size_t char_pos = 0;

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t cnt = static_cast<std::size_t>(rc.varint(L + 1U));
            const std::uint8_t* mrow = row_major.data() + i * L;
            std::string& s = blk.seqs[i];
            std::size_t cur_m = 0;
            std::size_t prev_ins_m = 0;
            for (std::size_t j = 0; j < cnt; ++j) {
                const std::size_t delta = static_cast<std::size_t>(rp.varint(L));
                const std::size_t ins_m = (j == 0U) ? delta : (prev_ins_m + 1U + delta);
                need(ins_m <= L, kTag, "insertion position out of bounds");
                prev_ins_m = ins_m;
                const std::size_t ilen = static_cast<std::size_t>(rl.varint(kMaxLaneRawBytes));
                need(ilen > 0U && ilen <= ins_chars.size() - char_pos, kTag, "insertion chars out of bounds");
                while (cur_m < ins_m) {
                    s.push_back(static_cast<char>(mrow[cur_m++]));
                }
                s.append(reinterpret_cast<const char*>(ins_chars.data() + char_pos), ilen);
                char_pos += ilen;
            }
            while (cur_m < L) {
                s.push_back(static_cast<char>(mrow[cur_m++]));
            }
        }
        rc.finish("trailing bytes in ins_counts");
        rp.finish("trailing bytes in ins_pos");
        rl.finish("trailing bytes in ins_lens");
        need(char_pos == ins_chars.size(), kTag, "trailing bytes in ins_chars");
    }

    r.finish("trailing bytes in A3M block");
    return blk;
}

void append_a3m_block(Bytes& out, const A3mDecodedBlock& blk) {
    for (std::size_t i = 0; i < blk.headers.size(); ++i) {
        out.insert(out.end(), blk.headers[i].begin(), blk.headers[i].end());
        if (blk.all_simple_lf) {
            out.push_back('\n');
            out.insert(out.end(), blk.seqs[i].begin(), blk.seqs[i].end());
            out.push_back('\n');
        } else {
            append_eol(out, blk.hdr_eols[i]);
            const auto& wraps = blk.line_wraps[i];
            if (wraps.size() == 1U) {
                out.insert(out.end(), blk.seqs[i].begin(), blk.seqs[i].end());
                append_eol(out, wraps[0].second);
            } else {
                std::size_t off = 0;
                for (const auto& [llen, leol] : wraps) {
                    need(llen <= blk.seqs[i].size() - off, kTag, "wrapped A3M line length mismatch");
                    out.insert(out.end(),
                               blk.seqs[i].begin() + static_cast<std::ptrdiff_t>(off),
                               blk.seqs[i].begin() + static_cast<std::ptrdiff_t>(off + llen));
                    append_eol(out, leol);
                    off += llen;
                }
                need(off == blk.seqs[i].size(), kTag, "wrapped A3M total length mismatch");
            }
        }
    }
}

// ======================= Stockholm (subformat = 2) =======================

struct StoGsEntry {
    std::uint32_t seq_id = 0;
    std::uint32_t col_pad = 0;
    std::string_view rest;
    std::uint8_t eol = 0;
    bool odd_ws = false;
    std::string_view raw_line;
};

struct StoAlnRow {
    std::uint32_t seq_id = 0;
    std::uint32_t col_start = 0;
    std::string_view odd_ws;
    std::string_view seq;
    std::uint8_t eol = 0;
};

struct StoOp {
    std::uint8_t kind = 0;  // 0 = literal line, 1 = GS run, 2 = alignment chunk
    std::uint32_t count_or_idx = 0;
};

struct StoParsed {
    StringDict seq_dict;
    std::vector<std::pair<std::string_view, std::uint8_t>> lit_lines;
    std::vector<StoGsEntry> gs_entries;
    std::vector<StoAlnRow> aln_rows;
    std::vector<std::pair<std::size_t, std::size_t>> aln_chunks;  // [row_start, row_end)
    std::vector<std::pair<std::size_t, std::size_t>> chunk_seq_range;  // 1-based [start, end]
    std::vector<StoOp> ops;
    std::size_t num_header_lit_lines = 0;
    std::uint64_t logical_num_seqs = 0;
    std::uint64_t total_align_width = 0;
};

bool try_parse_gs_line(std::string_view sv, std::string_view& seq_name, std::uint32_t& col_pad, std::string_view& rest) noexcept {
    if (!sv.starts_with("#=GS ")) return false;
    std::size_t p = 5U;
    if (p >= sv.size() || sv[p] == ' ' || sv[p] == '\t') return false;
    const std::size_t sp = sv.find(' ', p);
    if (sp == std::string_view::npos) return false;
    seq_name = sv.substr(p, sp - p);
    if (seq_name.find('\t') != std::string_view::npos) return false;
    std::size_t q = sp;
    while (q < sv.size() && sv[q] == ' ') ++q;
    if (q >= sv.size() || sv[q] == '\t') return false;
    col_pad = static_cast<std::uint32_t>(q - p);
    rest = sv.substr(q);
    return true;
}

bool try_parse_aln_line(std::string_view sv, std::string_view& seq_name, std::uint32_t& col_start,
                        std::string_view& odd_ws, std::string_view& seq_data) noexcept {
    std::size_t p = 0;
    while (p < sv.size() && sv[p] != ' ' && sv[p] != '\t') ++p;
    if (p == 0U || p >= sv.size()) return false;
    seq_name = sv.substr(0U, p);
    std::size_t q = p;
    bool only_spaces = true;
    while (q < sv.size() && (sv[q] == ' ' || sv[q] == '\t')) {
        if (sv[q] == '\t') only_spaces = false;
        ++q;
    }
    if (q >= sv.size()) return false;
    seq_data = sv.substr(q);
    if (only_spaces) {
        col_start = static_cast<std::uint32_t>(q);
        odd_ws = {};
    } else {
        col_start = 0U;
        odd_ws = sv.substr(p, q - p);
    }
    return true;
}

StoParsed parse_sto(View raw) {
    StoParsed p;
    std::size_t pos = 0;
    LineSpan ls{};
    need(next_line(raw, pos, ls), kTag, "empty Stockholm input");
    const std::string_view first = sv_of(raw, ls.off, ls.len);
    need(is_stockholm_magic_line(first), kTag, "missing # STOCKHOLM 1.0 header");
    p.lit_lines.emplace_back(first, ls.eol);
    p.ops.push_back({0U, 1U});

    bool saw_term = false;
    bool seen_first_aln_block = false;
    std::size_t cur_block_start_row = 0;
    bool in_aln_block = false;

    auto flush_aln_block = [&]() {
        if (!in_aln_block) return;
        const std::size_t end_row = p.aln_rows.size();
        const std::size_t block_rows = end_row - cur_block_start_row;
        if (block_rows > 0U) {
            p.total_align_width += p.aln_rows[cur_block_start_row].seq.size();
            if (block_rows > p.logical_num_seqs) p.logical_num_seqs = block_rows;
            for (std::size_t off = 0; off < block_rows; off += kStoBlockSeqs) {
                const std::size_t take = std::min<std::size_t>(kStoBlockSeqs, block_rows - off);
                const std::uint32_t idx = static_cast<std::uint32_t>(p.aln_chunks.size());
                p.aln_chunks.emplace_back(cur_block_start_row + off, cur_block_start_row + off + take);
                p.chunk_seq_range.emplace_back(off + 1U, off + take);
                p.ops.push_back({2U, idx});
            }
        }
        in_aln_block = false;
    };

    while (next_line(raw, pos, ls)) {
        const std::string_view sv = sv_of(raw, ls.off, ls.len);
        need(sv.find('\0') == std::string_view::npos, kTag, "NUL byte in Stockholm");
        if (sv.empty() || sv[0] == '#') {
            if (sv == "" || !sv.starts_with("#=GS ")) {
                flush_aln_block();
                p.lit_lines.emplace_back(sv, ls.eol);
                if (!seen_first_aln_block && (sv.starts_with("#=GF") || sv.starts_with("# "))) {
                    p.num_header_lit_lines = p.lit_lines.size();
                }
                if (!p.ops.empty() && p.ops.back().kind == 0U) {
                    ++p.ops.back().count_or_idx;
                } else {
                    p.ops.push_back({0U, 1U});
                }
                continue;
            }
            // #=GS line
            flush_aln_block();
            std::string_view sname, rest;
            std::uint32_t col_pad = 0;
            if (try_parse_gs_line(sv, sname, col_pad, rest)) {
                const std::uint32_t sid = p.seq_dict.intern(sname);
                p.gs_entries.push_back({sid, col_pad, rest, ls.eol, false, sv});
                if (!p.ops.empty() && p.ops.back().kind == 1U) {
                    ++p.ops.back().count_or_idx;
                } else {
                    p.ops.push_back({1U, 1U});
                }
            } else {
                p.lit_lines.emplace_back(sv, ls.eol);
                if (!p.ops.empty() && p.ops.back().kind == 0U) {
                    ++p.ops.back().count_or_idx;
                } else {
                    p.ops.push_back({0U, 1U});
                }
            }
            continue;
        }
        if (sv == "//") {
            flush_aln_block();
            saw_term = true;
            p.lit_lines.emplace_back(sv, ls.eol);
            if (!p.ops.empty() && p.ops.back().kind == 0U) {
                ++p.ops.back().count_or_idx;
            } else {
                p.ops.push_back({0U, 1U});
            }
            continue;
        }
        // Alignment line
        if (!in_aln_block) {
            if (!seen_first_aln_block) {
                p.num_header_lit_lines = p.lit_lines.size();
                seen_first_aln_block = true;
            }
            in_aln_block = true;
            cur_block_start_row = p.aln_rows.size();
        }
        std::string_view sname, odd_ws, seq_data;
        std::uint32_t col_start = 0;
        need(try_parse_aln_line(sv, sname, col_start, odd_ws, seq_data), kTag, "invalid Stockholm alignment line");
        const std::uint32_t sid = p.seq_dict.intern(sname);
        p.aln_rows.push_back({sid, col_start, odd_ws, seq_data, ls.eol});
    }
    flush_aln_block();
    need(saw_term, kTag, "missing Stockholm '//' terminator");
    need(!p.aln_chunks.empty(), kTag, "Stockholm file has no alignment rows");
    return p;
}

Bytes encode_sto_dict(const StringDict& dict) {
    Bytes raw;
    for (const auto& s : dict.items) {
        raw.insert(raw.end(), s.begin(), s.end());
        raw.push_back('\n');
    }
    BioWriter w;
    w.varint(dict.items.size());
    compress_lane(w.buf, raw, lane_opts());
    return w.take_bytes();
}

std::vector<std::string> decode_sto_dict(View blob) {
    BioReader r(blob, 0U, kTag);
    const std::size_t n = static_cast<std::size_t>(r.varint(kMaxSeqs));
    const Bytes raw = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    r.finish("trailing bytes in STO dict");
    std::vector<std::string> items;
    items.reserve(std::min<std::size_t>(n, raw.size() / 2U + 1U));
    std::size_t pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        LineSpan ls{};
        need(next_line(raw, pos, ls) && ls.eol == 0U, kTag, "truncated STO dict item");
        items.emplace_back(sv_of(raw, ls.off, ls.len));
    }
    need(pos == raw.size(), kTag, "trailing bytes in STO dict raw");
    return items;
}

Bytes encode_sto_header_blob(const StoParsed& p) {
    const LaneCompressOptions opts = lane_opts();
    BioWriter w;
    w.varint(p.lit_lines.size());
    w.varint(p.num_header_lit_lines);
    {
        Bytes lit_raw;
        bool lit_all_lf = true;
        Bytes lit_eols;
        for (const auto& [sv, eol] : p.lit_lines) {
            lit_raw.insert(lit_raw.end(), sv.begin(), sv.end());
            lit_raw.push_back('\n');
            if (eol != 0U) lit_all_lf = false;
            lit_eols.push_back(eol);
        }
        compress_lane(w.buf, lit_raw, opts);
        w.u8(lit_all_lf ? 1U : 0U);
        if (!lit_all_lf) compress_lane(w.buf, lit_eols, opts);
    }

    w.varint(p.ops.size());
    {
        Bytes ops_bytes;
        for (const auto& op : p.ops) {
            put_u8(ops_bytes, op.kind);
            put_varint(ops_bytes, op.count_or_idx);
        }
        compress_lane(w.buf, ops_bytes, opts);
    }

    w.varint(p.gs_entries.size());
    if (!p.gs_entries.empty()) {
        // Find modal col_pad
        std::array<std::size_t, 128> hist{};
        std::uint32_t mode_pad = p.gs_entries[0].col_pad;
        std::size_t best_cnt = 0;
        for (const auto& gs : p.gs_entries) {
            if (gs.col_pad < hist.size()) {
                const std::size_t c = ++hist[gs.col_pad];
                if (c > best_cnt) {
                    best_cnt = c;
                    mode_pad = gs.col_pad;
                }
            }
        }
        w.varint(mode_pad);

        Bytes gs_ids;
        Bytes gs_pads;
        Bytes gs_rests;
        Bytes gs_eols;
        bool gs_all_lf = true;
        std::uint32_t expected_id = 0;
        for (const auto& gs : p.gs_entries) {
            const std::int64_t id_delta =
                static_cast<std::int64_t>(gs.seq_id) - static_cast<std::int64_t>(expected_id);
            put_varint(gs_ids, zigzag_enc(id_delta));
            expected_id = gs.seq_id + 1U;

            const std::int64_t pad_delta =
                static_cast<std::int64_t>(gs.col_pad) - static_cast<std::int64_t>(mode_pad);
            put_varint(gs_pads, zigzag_enc(pad_delta));

            if (gs.eol != 0U) gs_all_lf = false;
            gs_eols.push_back(gs.eol);

            const std::string& sid_str = p.seq_dict.items[gs.seq_id];
            const std::size_t us = sid_str.find('_');
            bool encoded_ac = false;
            if (us != std::string::npos && gs.rest.starts_with("AC ")) {
                const std::string_view acc = gs.rest.substr(3U);
                const std::string_view prefix(sid_str.data(), us);
                if (acc.size() > prefix.size() + 1U && acc.starts_with(prefix) && acc[prefix.size()] == '.') {
                    gs_rests.push_back('1');
                    const std::string_view suffix = acc.substr(prefix.size() + 1U);
                    gs_rests.insert(gs_rests.end(), suffix.begin(), suffix.end());
                    gs_rests.push_back('\n');
                    encoded_ac = true;
                }
            }
            if (!encoded_ac) {
                gs_rests.push_back('0');
                gs_rests.insert(gs_rests.end(), gs.rest.begin(), gs.rest.end());
                gs_rests.push_back('\n');
            }
        }
        compress_lane(w.buf, gs_ids, opts);
        compress_lane(w.buf, gs_pads, opts);
        compress_lane(w.buf, gs_rests, opts);
        w.u8(gs_all_lf ? 1U : 0U);
        if (!gs_all_lf) compress_lane(w.buf, gs_eols, opts);
    }

    return w.take_bytes();
}

struct StoHeaderDecoded {
    std::vector<std::string> lit_lines;
    std::vector<std::uint8_t> lit_eols;
    std::size_t num_header_lit_lines = 0;
    std::vector<StoOp> ops;
    struct GsLine {
        std::uint32_t seq_id = 0;
        std::uint32_t col_pad = 0;
        std::string rest;
        std::uint8_t eol = 0;
    };
    std::vector<GsLine> gs_lines;
};

StoHeaderDecoded decode_sto_header_blob(View blob, const std::vector<std::string>& dict, bool header_lines_only) {
    BioReader r(blob, 0U, kTag);
    StoHeaderDecoded out;
    const std::size_t n_lit = static_cast<std::size_t>(r.varint(kMaxOps));
    out.num_header_lit_lines = static_cast<std::size_t>(r.varint(n_lit));
    const Bytes lit_raw = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    const bool lit_all_lf = (r.u8() != 0U);
    if (!lit_all_lf) {
        out.lit_eols = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        need(out.lit_eols.size() == n_lit, kTag, "STO lit EOL count mismatch");
    } else {
        out.lit_eols.assign(n_lit, 0U);
    }
    out.lit_lines.reserve(std::min<std::size_t>(n_lit, lit_raw.size() + 1U));
    std::size_t pos = 0;
    for (std::size_t i = 0; i < n_lit; ++i) {
        LineSpan ls{};
        need(next_line(lit_raw, pos, ls) && ls.eol == 0U, kTag, "truncated STO lit line");
        out.lit_lines.emplace_back(sv_of(lit_raw, ls.off, ls.len));
    }
    need(pos == lit_raw.size(), kTag, "trailing bytes in STO lit_raw");

    if (header_lines_only) return out;

    const std::size_t n_ops = static_cast<std::size_t>(r.varint(kMaxOps));
    const Bytes ops_bytes = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    BioReader ro(ops_bytes, 0U, kTag);
    out.ops.resize(n_ops);
    for (std::size_t i = 0; i < n_ops; ++i) {
        out.ops[i].kind = ro.u8();
        need(out.ops[i].kind <= 2U, kTag, "invalid STO op kind");
        out.ops[i].count_or_idx = static_cast<std::uint32_t>(ro.varint(kMaxOps));
    }
    ro.finish("trailing bytes in STO ops");

    const std::size_t n_gs = static_cast<std::size_t>(r.varint(kMaxSeqs));
    if (n_gs > 0U) {
        const std::uint32_t mode_pad = static_cast<std::uint32_t>(r.varint(kMaxWidth));
        const Bytes gs_ids = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const Bytes gs_pads = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const Bytes gs_rests = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        const bool gs_all_lf = (r.u8() != 0U);
        Bytes gs_eols;
        if (!gs_all_lf) {
            gs_eols = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
            need(gs_eols.size() == n_gs, kTag, "STO GS EOL count mismatch");
        }
        BioReader ri(gs_ids, 0U, kTag);
        BioReader rp(gs_pads, 0U, kTag);
        std::size_t rpos = 0;
        std::uint32_t expected_id = 0;
        out.gs_lines.resize(n_gs);
        for (std::size_t i = 0; i < n_gs; ++i) {
            const std::int64_t id_delta = zigzag_dec(ri.varint());
            const std::int64_t sid_s = static_cast<std::int64_t>(expected_id) + id_delta;
            need(sid_s >= 0 && static_cast<std::size_t>(sid_s) < dict.size(), kTag, "GS seq_id out of bounds");
            const std::uint32_t sid = static_cast<std::uint32_t>(sid_s);
            expected_id = sid + 1U;

            const std::int64_t pad_delta = zigzag_dec(rp.varint());
            const std::int64_t pad_s = static_cast<std::int64_t>(mode_pad) + pad_delta;
            need(pad_s >= static_cast<std::int64_t>(dict[sid].size() + 1U), kTag, "GS col_pad out of bounds");

            LineSpan ls{};
            need(next_line(gs_rests, rpos, ls) && ls.eol == 0U && ls.len >= 1U, kTag, "truncated GS rest");
            const std::string_view line = sv_of(gs_rests, ls.off, ls.len);
            std::string rest;
            if (line[0] == '1') {
                const std::string& sid_str = dict[sid];
                const std::size_t us = sid_str.find('_');
                need(us != std::string::npos, kTag, "GS AC shortcut without underscore");
                rest.reserve(3U + us + 1U + (line.size() - 1U));
                rest.append("AC ");
                rest.append(sid_str.data(), us);
                rest.push_back('.');
                rest.append(line.data() + 1U, line.size() - 1U);
            } else {
                need(line[0] == '0', kTag, "invalid GS rest tag");
                rest.assign(line.data() + 1U, line.size() - 1U);
            }
            out.gs_lines[i] = {sid, static_cast<std::uint32_t>(pad_s), std::move(rest),
                               gs_all_lf ? std::uint8_t{0U} : gs_eols[i]};
        }
        ri.finish("trailing bytes in gs_ids");
        rp.finish("trailing bytes in gs_pads");
        need(rpos == gs_rests.size(), kTag, "trailing bytes in gs_rests");
    }

    r.finish("trailing bytes in STO header blob");
    return out;
}

Bytes encode_sto_block(const StoParsed& p, std::size_t chunk_idx) {
    const auto [r_start, r_end] = p.aln_chunks[chunk_idx];
    const std::size_t n = r_end - r_start;
    const LaneCompressOptions opts = lane_opts();

    const std::size_t w0 = p.aln_rows[r_start].seq.size();
    bool uniform_width = true;
    bool all_lf = true;
    bool has_odd_ws = false;
    std::array<std::size_t, 256> col_hist{};
    std::uint32_t mode_col_start = p.aln_rows[r_start].col_start;
    std::size_t best_col_cnt = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const auto& row = p.aln_rows[r_start + i];
        if (row.seq.size() != w0) uniform_width = false;
        if (row.eol != 0U) all_lf = false;
        if (!row.odd_ws.empty()) {
            has_odd_ws = true;
        } else if (row.col_start < col_hist.size()) {
            const std::size_t c = ++col_hist[row.col_start];
            if (c > best_col_cnt) {
                best_col_cnt = c;
                mode_col_start = row.col_start;
            }
        }
    }

    Bytes id_deltas;
    Bytes pad_bytes;
    Bytes eol_bytes;
    Bytes row_widths;
    Bytes row_major;
    std::size_t total_seq_bytes = 0;
    for (std::size_t i = 0; i < n; ++i) total_seq_bytes += p.aln_rows[r_start + i].seq.size();
    row_major.reserve(total_seq_bytes);

    std::uint32_t expected_id = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& row = p.aln_rows[r_start + i];
        const std::int64_t id_delta =
            static_cast<std::int64_t>(row.seq_id) - static_cast<std::int64_t>(expected_id);
        put_varint(id_deltas, zigzag_enc(id_delta));
        expected_id = row.seq_id + 1U;

        if (has_odd_ws) {
            if (!row.odd_ws.empty()) {
                pad_bytes.insert(pad_bytes.end(), row.odd_ws.begin(), row.odd_ws.end());
            } else {
                const std::size_t nsp = row.col_start - p.seq_dict.items[row.seq_id].size();
                pad_bytes.insert(pad_bytes.end(), nsp, static_cast<std::uint8_t>(' '));
            }
            pad_bytes.push_back('\n');
        } else {
            const std::int64_t pdelta =
                static_cast<std::int64_t>(row.col_start) - static_cast<std::int64_t>(mode_col_start);
            put_varint(pad_bytes, zigzag_enc(pdelta));
        }

        if (!all_lf) eol_bytes.push_back(row.eol);
        if (!uniform_width) put_varint(row_widths, row.seq.size());
        row_major.insert(row_major.end(), row.seq.begin(), row.seq.end());
    }

    Bytes mat_comp;
    std::uint8_t mat_layout = 0U;
    compress_best_matrix(row_major, n, w0, uniform_width, mat_comp, mat_layout);

    const std::uint8_t flags =
        (uniform_width ? 1U : 0U) |
        (all_lf ? 2U : 0U) |
        ((mat_layout & 1U) << 2U) |
        (has_odd_ws ? 8U : 0U);

    BioWriter bw;
    bw.u8(flags);
    if (uniform_width) {
        bw.varint(w0);
    } else {
        bw.varint(total_seq_bytes);
        compress_lane(bw.buf, row_widths, opts);
    }
    compress_lane(bw.buf, id_deltas, opts);
    if (!has_odd_ws) bw.varint(mode_col_start);
    compress_lane(bw.buf, pad_bytes, opts);
    if (!all_lf) compress_lane(bw.buf, eol_bytes, opts);
    bw.bytes(mat_comp);
    return bw.take_bytes();
}

struct StoDecodedRow {
    std::uint32_t seq_id = 0;
    std::string ws;
    std::string seq;
    std::uint8_t eol = 0;
};

std::vector<StoDecodedRow> decode_sto_block(
    View payload,
    std::size_t n,
    const std::vector<std::string>& dict
) {
    need(n > 0U, kTag, "empty STO block");
    BioReader r(payload, 0U, kTag);
    const std::uint8_t flags = r.u8();
    need((flags & ~0x0FU) == 0U, kTag, "reserved STO block flags");
    const bool uniform_width = (flags & 1U) != 0U;
    const bool all_lf = (flags & 2U) != 0U;
    const std::uint8_t mat_layout = (flags >> 2U) & 1U;
    const bool has_odd_ws = (flags & 8U) != 0U;

    std::size_t uniform_w = 0;
    std::size_t total_seq_bytes = 0;
    std::vector<std::size_t> row_widths;
    if (uniform_width) {
        uniform_w = static_cast<std::size_t>(r.varint(kMaxWidth));
        need(uniform_w == 0U || n <= kMaxBlockRawBytes / uniform_w, kTag, "STO block size overflow");
        total_seq_bytes = n * uniform_w;
    } else {
        total_seq_bytes = static_cast<std::size_t>(r.varint(kMaxBlockRawBytes));
        const Bytes rw = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        BioReader rr(rw, 0U, kTag);
        row_widths.resize(n);
        std::size_t sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            row_widths[i] = static_cast<std::size_t>(rr.varint(kMaxWidth));
            need(row_widths[i] <= total_seq_bytes - sum, kTag, "STO row width sum overflow");
            sum += row_widths[i];
        }
        need(sum == total_seq_bytes, kTag, "STO row width total mismatch");
        rr.finish("trailing bytes in STO row_widths");
    }

    const Bytes id_deltas = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    const std::uint32_t mode_col_start = has_odd_ws ? 0U : static_cast<std::uint32_t>(r.varint(kMaxWidth));
    const Bytes pad_bytes = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
    Bytes eol_bytes;
    if (!all_lf) {
        eol_bytes = decompress_lane(r, kMaxLaneRawBytes, kBlobStyle);
        need(eol_bytes.size() == n, kTag, "STO block EOL count mismatch");
    }

    const Bytes row_major = decompress_matrix(r, mat_layout, n, uniform_w, total_seq_bytes);
    r.finish("trailing bytes in STO block");

    std::vector<StoDecodedRow> rows(n);
    BioReader ri(id_deltas, 0U, kTag);
    BioReader rp(pad_bytes, 0U, kTag);
    std::size_t pad_pos = 0;
    std::size_t seq_off = 0;
    std::uint32_t expected_id = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t id_delta = zigzag_dec(ri.varint());
        const std::int64_t sid_s = static_cast<std::int64_t>(expected_id) + id_delta;
        need(sid_s >= 0 && static_cast<std::size_t>(sid_s) < dict.size(), kTag, "STO seq_id out of bounds");
        const std::uint32_t sid = static_cast<std::uint32_t>(sid_s);
        expected_id = sid + 1U;
        rows[i].seq_id = sid;

        if (has_odd_ws) {
            LineSpan ls{};
            need(next_line(pad_bytes, pad_pos, ls) && ls.eol == 0U, kTag, "truncated STO odd_ws");
            rows[i].ws.assign(sv_of(pad_bytes, ls.off, ls.len));
        } else {
            const std::int64_t pdelta = zigzag_dec(rp.varint());
            const std::int64_t col_s = static_cast<std::int64_t>(mode_col_start) + pdelta;
            need(col_s >= static_cast<std::int64_t>(dict[sid].size() + 1U), kTag, "STO col_start underflow");
            rows[i].ws.assign(static_cast<std::size_t>(col_s) - dict[sid].size(), ' ');
        }

        const std::size_t w = uniform_width ? uniform_w : row_widths[i];
        rows[i].seq.assign(reinterpret_cast<const char*>(row_major.data() + seq_off), w);
        seq_off += w;
        rows[i].eol = all_lf ? 0U : eol_bytes[i];
    }
    ri.finish("trailing bytes in STO id_deltas");
    if (has_odd_ws) need(pad_pos == pad_bytes.size(), kTag, "trailing bytes in STO odd_ws");
    else rp.finish("trailing bytes in STO pad_bytes");
    return rows;
}

// ======================= Container Serialize / Parse =======================

struct BlockDirEntry {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t record_count = 0;
    std::uint64_t seq_idx_start = 0;
    std::uint64_t seq_idx_end = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
};

struct ParsedMode0Header {
    std::uint8_t subformat = 0;
    std::uint64_t raw_bytes = 0;
    std::uint64_t num_seqs = 0;
    std::uint64_t align_width = 0;
    View header_blob;
    View dict_blob;
    std::vector<BlockDirEntry> blocks;
};

ParsedMode0Header parse_mode0_header(View payload) {
    need(payload.size() >= 6U && std::memcmp(payload.data(), kMagic.data(), 4U) == 0,
         kTag, "invalid HMS1 magic");
    BioReader r(payload, 4U, kTag);
    const std::uint8_t mode = r.u8();
    need(mode == kModeIndexed, kTag, "unexpected inner HMS1 mode");

    ParsedMode0Header h;
    h.subformat = r.u8();
    need(h.subformat == kSubA3m || h.subformat == kSubSto, kTag, "unknown HMS1 subformat");
    h.raw_bytes = r.varint(kMaxRawBytes);
    h.num_seqs = r.varint(kMaxSeqs);
    h.align_width = r.varint(kMaxWidth);
    h.header_blob = r.take_prefixed(kMaxLaneRawBytes);
    h.dict_blob = r.take_prefixed(kMaxLaneRawBytes);

    const std::size_t nb = static_cast<std::size_t>(r.varint(r.remaining() / 6U + 1U));
    need(nb > 0U, kTag, "HMS1 payload has zero blocks");
    h.blocks.resize(nb);
    std::uint64_t sum_payload = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        auto& b = h.blocks[i];
        b.raw_offset = r.varint(kMaxRawBytes);
        b.raw_size = r.varint(kMaxRawBytes);
        b.record_count = r.varint(kMaxSeqs);
        b.seq_idx_start = r.varint(kMaxSeqs);
        b.seq_idx_end = r.varint(kMaxSeqs);
        b.payload_size = r.varint(payload.size());
        need(b.record_count > 0U, kTag, "empty block in HMS1 directory");
        need(b.seq_idx_start >= 1U && b.seq_idx_end >= b.seq_idx_start, kTag, "invalid seq range in HMS1");
        need(b.payload_size <= r.remaining() - sum_payload, kTag, "block payload exceeds buffer");
        sum_payload += b.payload_size;
    }
    const std::size_t payloads_base = r.pos;
    need(payloads_base + sum_payload == payload.size(), kTag, "HMS1 trailing bytes or truncated block payloads");
    std::uint64_t cur_off = payloads_base;
    for (auto& b : h.blocks) {
        b.payload_offset = cur_off;
        cur_off += b.payload_size;
    }
    return h;
}

Bytes encode_plain_msa(View raw, EncodeStats* stats) {
    std::uint8_t sub = 0;
    need(detect_plain_msa(raw, false, sub), kTag, "input is not a supported A3M or Stockholm MSA");

    BioWriter w;
    w.magic4(kMagic);
    w.u8(kModeIndexed);
    w.u8(sub);
    w.varint(raw.size());

    if (sub == kSubA3m) {
        const A3mParsed p = parse_a3m(raw);
        const std::size_t n_seqs = p.records.size();
        const std::size_t blk_seqs = (n_seqs > 2048U) ? 4096U : kA3mBlockSeqs;
        const std::size_t nb = (n_seqs + blk_seqs - 1U) / blk_seqs;
        std::vector<Bytes> block_blobs(nb);
        parallel_for(nb, [&](std::size_t b) {
            const std::size_t s0 = b * blk_seqs;
            const std::size_t s1 = std::min<std::size_t>(s0 + blk_seqs, n_seqs);
            block_blobs[b] = encode_a3m_block(raw, p, s0, s1);
        });
        const Bytes hdr_blob = encode_a3m_header_blob(p);

        w.varint(n_seqs);
        w.varint(p.match_width);
        w.span_prefixed(hdr_blob);
        w.span_prefixed(View{});  // empty dict_blob
        w.varint(nb);
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t s0 = b * blk_seqs;
            const std::size_t s1 = std::min<std::size_t>(s0 + blk_seqs, n_seqs);
            const std::uint64_t r_off = p.records[s0].raw_off;
            const std::uint64_t r_sz = p.records[s1 - 1U].raw_end - r_off;
            w.varint(r_off);
            w.varint(r_sz);
            w.varint(s1 - s0);
            w.varint(s0 + 1U);
            w.varint(s1);
            w.varint(block_blobs[b].size());
        }
        for (const auto& bb : block_blobs) w.bytes(bb);

        if (stats) {
            stats->raw_bytes = raw.size();
            stats->encoded_bytes = w.buf.size();
            stats->num_seqs = n_seqs;
            stats->align_width = p.match_width;
            stats->subformat = kSubA3m;
            stats->is_gzip = false;
        }
        return w.take_bytes();
    }

    // Stockholm
    const StoParsed p = parse_sto(raw);
    const std::size_t nb = p.aln_chunks.size();
    std::vector<Bytes> block_blobs(nb);
    parallel_for(nb, [&](std::size_t b) {
        block_blobs[b] = encode_sto_block(p, b);
    });
    const Bytes hdr_blob = encode_sto_header_blob(p);
    const Bytes dict_blob = encode_sto_dict(p.seq_dict);

    w.varint(p.logical_num_seqs);
    w.varint(p.total_align_width);
    w.span_prefixed(hdr_blob);
    w.span_prefixed(dict_blob);
    w.varint(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        const auto [r0, r1] = p.aln_chunks[b];
        const auto [s0, s1] = p.chunk_seq_range[b];
        const std::uint64_t r_off = static_cast<std::uint64_t>(
            reinterpret_cast<const std::uint8_t*>(p.aln_rows[r0].seq.data()) - raw.data());
        const auto& last_row = p.aln_rows[r1 - 1U];
        const std::uint64_t r_end = static_cast<std::uint64_t>(
            reinterpret_cast<const std::uint8_t*>(last_row.seq.data() + last_row.seq.size()) - raw.data());
        w.varint(r_off);
        w.varint(r_end >= r_off ? r_end - r_off : 0U);
        w.varint(r1 - r0);
        w.varint(s0);
        w.varint(s1);
        w.varint(block_blobs[b].size());
    }
    for (const auto& bb : block_blobs) w.bytes(bb);

    if (stats) {
        stats->raw_bytes = raw.size();
        stats->encoded_bytes = w.buf.size();
        stats->num_seqs = p.logical_num_seqs;
        stats->align_width = p.total_align_width;
        stats->subformat = kSubSto;
        stats->is_gzip = false;
    }
    return w.take_bytes();
}

Bytes decode_mode0_msa(View payload) {
    const ParsedMode0Header h = parse_mode0_header(payload);
    Bytes out;
    out.reserve(std::min<std::size_t>(static_cast<std::size_t>(h.raw_bytes), payload.size() * 64U + 4096U));

    if (h.subformat == kSubA3m) {
        Bytes leading, trailing;
        decode_a3m_header_blob(h.header_blob, leading, trailing, nullptr);
        out.insert(out.end(), leading.begin(), leading.end());

        std::vector<A3mDecodedBlock> dec_blocks(h.blocks.size());
        parallel_for(h.blocks.size(), [&](std::size_t b) {
            const auto& bm = h.blocks[b];
            const View bview = payload.subspan(
                static_cast<std::size_t>(bm.payload_offset),
                static_cast<std::size_t>(bm.payload_size));
            dec_blocks[b] = decode_a3m_block(
                bview, static_cast<std::size_t>(bm.record_count), static_cast<std::size_t>(h.align_width));
        });
        for (const auto& db : dec_blocks) append_a3m_block(out, db);
        out.insert(out.end(), trailing.begin(), trailing.end());
        need(out.size() == h.raw_bytes, kTag, "decoded A3M byte count mismatch");
        return out;
    }

    // Stockholm
    const std::vector<std::string> dict = decode_sto_dict(h.dict_blob);
    const StoHeaderDecoded hdr = decode_sto_header_blob(h.header_blob, dict, false);
    std::vector<std::vector<StoDecodedRow>> dec_blocks(h.blocks.size());
    parallel_for(h.blocks.size(), [&](std::size_t b) {
        const auto& bm = h.blocks[b];
        const View bview = payload.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        dec_blocks[b] = decode_sto_block(bview, static_cast<std::size_t>(bm.record_count), dict);
    });

    std::size_t lit_i = 0;
    std::size_t gs_i = 0;
    for (const auto& op : hdr.ops) {
        if (op.kind == 0U) {
            need(op.count_or_idx <= hdr.lit_lines.size() - lit_i, kTag, "STO lit op out of bounds");
            for (std::size_t k = 0; k < op.count_or_idx; ++k) {
                const auto& line = hdr.lit_lines[lit_i];
                out.insert(out.end(), line.begin(), line.end());
                append_eol(out, hdr.lit_eols[lit_i]);
                ++lit_i;
            }
        } else if (op.kind == 1U) {
            need(op.count_or_idx <= hdr.gs_lines.size() - gs_i, kTag, "STO gs op out of bounds");
            for (std::size_t k = 0; k < op.count_or_idx; ++k) {
                const auto& gs = hdr.gs_lines[gs_i++];
                const std::string& sid_str = dict[gs.seq_id];
                out.insert(out.end(), {'#', '=', 'G', 'S', ' '});
                out.insert(out.end(), sid_str.begin(), sid_str.end());
                out.insert(out.end(), gs.col_pad - sid_str.size(), static_cast<std::uint8_t>(' '));
                out.insert(out.end(), gs.rest.begin(), gs.rest.end());
                append_eol(out, gs.eol);
            }
        } else {
            need(op.count_or_idx < dec_blocks.size(), kTag, "STO block op out of bounds");
            for (const auto& row : dec_blocks[op.count_or_idx]) {
                const std::string& sid_str = dict[row.seq_id];
                out.insert(out.end(), sid_str.begin(), sid_str.end());
                out.insert(out.end(), row.ws.begin(), row.ws.end());
                out.insert(out.end(), row.seq.begin(), row.seq.end());
                append_eol(out, row.eol);
            }
        }
    }
    need(lit_i == hdr.lit_lines.size() && gs_i == hdr.gs_lines.size(), kTag, "unused STO header ops");
    need(out.size() == h.raw_bytes, kTag, "decoded STO byte count mismatch");
    return out;
}

BioQuerySpec normalize_msa_query(const BioQuerySpec& q) {
    BioQuerySpec eff = q;
    if (!eff.key.empty() && eff.key != "seq" && eff.pos_start == 0U && eff.pos_end == 0U) {
        const std::size_t dash = eff.key.find('-');
        if (dash != std::string::npos) {
            std::uint64_t a = 0, b = 0;
            const std::string_view sv(eff.key);
            const std::string_view left = sv.substr(0U, dash);
            const std::string_view right = sv.substr(dash + 1U);
            const bool left_ok = left.empty() || parse_u64_strict(left, a);
            const bool right_ok = right.empty() || parse_u64_strict(right, b);
            if (left_ok && right_ok && (a > 0U || b > 0U) && (a == 0U || b == 0U || a <= b)) {
                eff.key = "seq";
                eff.pos_start = a;
                eff.pos_end = b;
            }
        }
    }
    return eff;
}

}  // namespace

bool is_msa_candidate(std::span<const std::uint8_t> data) noexcept {
    try {
        std::uint8_t sub = 0;
        if (is_gzip_magic(data)) {
            const Bytes prefix = peek_gzip_prefix(data, 65536U, 16U, false);
            return detect_plain_msa(prefix, true, sub);
        }
        return detect_plain_msa(data, false, sub);
    } catch (...) {
        return false;
    }
}

bool is_msa_stream(std::span<const std::uint8_t> prefix) noexcept {
    try {
        std::uint8_t sub = 0;
        if (is_gzip_magic(prefix)) {
            const Bytes inf = peek_gzip_prefix(prefix, 65536U, 16U, false);
            return detect_plain_msa(inf, true, sub);
        }
        return detect_plain_msa(prefix, true, sub);
    } catch (...) {
        return false;
    }
}

std::vector<std::uint8_t> encode_msa(std::span<const std::uint8_t> raw, EncodeStats* stats) {
    if (is_gzip_magic(raw)) {
        const GzipLimits lim = msa_gzip_limits();
        const GzipAnalyzedStream analyzed = GzipReplayEnvelope::analyze_all(raw, lim);
        EncodeStats inner_stats{};
        const Bytes inner = encode_plain_msa(analyzed.inflated, &inner_stats);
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
    return encode_plain_msa(raw, stats);
}

std::vector<std::uint8_t> decode_msa(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 6U && std::memcmp(payload.data(), kMagic.data(), 4U) == 0,
         kTag, "invalid HMS1 magic");
    const std::uint8_t mode = payload[4];
    if (mode == kModeIndexed) {
        return decode_mode0_msa(payload);
    }
    if (mode == kModeGzip) {
        BioReader r(payload, 5U, kTag);
        return GzipReplayEnvelope::decode_envelope(
            r,
            [](View inner) { return decode_mode0_msa(inner); },
            msa_gzip_limits());
    }
    fail(kTag, "unknown HMS1 mode");
}

BioIndexSummary inspect_msa_index(std::span<const std::uint8_t> payload) {
    need(payload.size() >= 6U && std::memcmp(payload.data(), kMagic.data(), 4U) == 0,
         kTag, "invalid HMS1 magic");
    const std::uint8_t mode = payload[4];
    const bool is_gz = (mode == kModeGzip);
    View inner = payload;
    if (is_gz) {
        inner = GzipReplayEnvelope::unwrap_inner(payload, kMagic, kModeGzip, msa_gzip_limits());
    } else {
        need(mode == kModeIndexed, kTag, "unknown HMS1 mode");
    }
    const std::size_t inner_offset = static_cast<std::size_t>(inner.data() - payload.data());
    const ParsedMode0Header h = parse_mode0_header(inner);

    BioIndexSummary s{};
    s.indexed = true;
    s.is_gzip_wrapped = is_gz;
    s.subformat = h.subformat;
    s.raw_bytes = h.raw_bytes;
    s.compressed_bytes = payload.size();
    s.total_records = 0;
    s.num_blocks = h.blocks.size();
    if (h.num_seqs > 0U) {
        s.key_ranges.push_back({"seq", 1U, h.num_seqs});
    }
    s.blocks.reserve(h.blocks.size());
    for (const auto& b : h.blocks) {
        s.total_records += b.record_count;
        BioBlockMeta bm{};
        bm.raw_offset = b.raw_offset;
        bm.raw_size = b.raw_size;
        bm.payload_offset = inner_offset + b.payload_offset;
        bm.payload_size = b.payload_size;
        bm.record_count = b.record_count;
        bm.ranges.push_back({"seq", b.seq_idx_start, b.seq_idx_end});
        s.blocks.push_back(std::move(bm));
    }
    return s;
}

BioQueryResult query_msa_payload(std::span<const std::uint8_t> payload, const BioQuerySpec& q) {
    BioQueryResult res{};
    res.index = inspect_msa_index(payload);
    if (q.info_only) return res;

    const View inner = res.index.is_gzip_wrapped
        ? GzipReplayEnvelope::unwrap_inner(payload, kMagic, kModeGzip, msa_gzip_limits())
        : payload;
    const ParsedMode0Header h = parse_mode0_header(inner);

    const BioQuerySpec eff = normalize_msa_query(q);
    const std::size_t eff_limit = (eff.limit == 0U) ? 100000U : std::min<std::size_t>(eff.limit, 100000U);
    const bool filter_by_key_id = (!eff.key.empty() && eff.key != "seq");
    BioQuerySpec range_q = eff;
    if (filter_by_key_id) range_q.key.clear();

    std::vector<std::string> sto_dict;
    if (h.subformat == kSubSto) {
        sto_dict = decode_sto_dict(h.dict_blob);
    }

    if (eff.include_header) {
        if (h.subformat == kSubA3m) {
            Bytes leading, trailing;
            decode_a3m_header_blob(h.header_blob, leading, trailing, &res.header_lines);
        } else {
            const StoHeaderDecoded hdr = decode_sto_header_blob(h.header_blob, sto_dict, true);
            for (std::size_t i = 0; i < hdr.num_header_lit_lines && i < hdr.lit_lines.size(); ++i) {
                if (!hdr.lit_lines[i].empty()) res.header_lines.push_back(hdr.lit_lines[i]);
            }
        }
    }

    for (std::size_t b = 0; b < res.index.blocks.size(); ++b) {
        const auto& bm = res.index.blocks[b];
        if (!block_overlaps_query(bm, range_q, false)) continue;

        const View bview = payload.subspan(
            static_cast<std::size_t>(bm.payload_offset),
            static_cast<std::size_t>(bm.payload_size));
        ++res.blocks_decoded;
        res.raw_bytes_decoded += bm.raw_size;

        const std::uint64_t seq_base = bm.ranges.empty() ? 1ULL : bm.ranges[0].pos_min;
        if (h.subformat == kSubA3m) {
            const A3mDecodedBlock dec = decode_a3m_block(
                bview, static_cast<std::size_t>(bm.record_count), static_cast<std::size_t>(h.align_width));
            for (std::size_t i = 0; i < dec.headers.size(); ++i) {
                const std::uint64_t seq_idx = seq_base + i;
                if (eff.pos_start > 0U && seq_idx < eff.pos_start) continue;
                if (eff.pos_end > 0U && seq_idx > eff.pos_end) continue;
                if (filter_by_key_id && dec.headers[i].find(eff.key) == std::string::npos) continue;
                if (!eff.filter_token.empty() && dec.headers[i].find(eff.filter_token) == std::string::npos) continue;
                if (res.records_matched >= eff_limit) {
                    res.truncated = true;
                    return res;
                }
                res.matched_lines.push_back(dec.headers[i]);
                res.matched_lines.push_back(dec.seqs[i]);
                ++res.records_matched;
            }
        } else {
            const std::vector<StoDecodedRow> rows = decode_sto_block(
                bview, static_cast<std::size_t>(bm.record_count), sto_dict);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const std::uint64_t seq_idx = seq_base + i;
                if (eff.pos_start > 0U && seq_idx < eff.pos_start) continue;
                if (eff.pos_end > 0U && seq_idx > eff.pos_end) continue;
                const std::string& sid = sto_dict[rows[i].seq_id];
                if (filter_by_key_id && sid.find(eff.key) == std::string::npos) continue;
                if (!eff.filter_token.empty() && sid.find(eff.filter_token) == std::string::npos) continue;
                if (res.records_matched >= eff_limit) {
                    res.truncated = true;
                    return res;
                }
                res.matched_lines.push_back(sid + rows[i].ws + rows[i].seq);
                ++res.records_matched;
            }
        }
    }

    return res;
}

}  // namespace halo::msa
