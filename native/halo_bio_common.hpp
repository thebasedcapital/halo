#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace halo::bio_common {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

[[noreturn]] void fail(const char* codec_tag, const char* msg);

inline void need(bool cond, const char* codec_tag, const char* msg) {
    if (!cond) fail(codec_tag, msg);
}

// Little-endian & ZigZag helpers
std::uint16_t rd_u16le(const std::uint8_t* p) noexcept;
std::uint32_t rd_u32le(const std::uint8_t* p) noexcept;
std::int32_t rd_i32le(const std::uint8_t* p) noexcept;
std::uint64_t rd_u64le(const std::uint8_t* p) noexcept;

void put_u8(Bytes& out, std::uint8_t v);
void put_u16le(Bytes& out, std::uint16_t v);
void put_u32le(Bytes& out, std::uint32_t v);
void put_u64le(Bytes& out, std::uint64_t v);
void put_varint(Bytes& out, std::uint64_t v);

inline std::uint64_t zigzag_enc(std::int64_t v) noexcept {
    return (static_cast<std::uint64_t>(v) << 1U) ^ static_cast<std::uint64_t>(v >> 63);
}

inline std::int64_t zigzag_dec(std::uint64_t v) noexcept {
    return static_cast<std::int64_t>((v >> 1U) ^ (~(v & 1U) + 1U));
}

class BioWriter {
public:
    Bytes buf;
    void reserve(std::size_t n) { buf.reserve(n); }
    void magic4(std::string_view m);
    void u8(std::uint8_t v) { put_u8(buf, v); }
    void u16le(std::uint16_t v) { put_u16le(buf, v); }
    void u32le(std::uint32_t v) { put_u32le(buf, v); }
    void u64le(std::uint64_t v) { put_u64le(buf, v); }
    void varint(std::uint64_t v) { put_varint(buf, v); }
    void svarint(std::int64_t v) { put_varint(buf, zigzag_enc(v)); }
    void bytes(View v);
    void str(std::string_view s);
    void span_prefixed(View v);
    void str_prefixed(std::string_view s);
    Bytes take_bytes() noexcept { return std::move(buf); }
};

class BioReader {
public:
    View data;
    std::size_t pos = 0;
    const char* tag = "BIO";

    BioReader() = default;
    BioReader(View d, std::size_t p = 0, const char* codec_tag = "BIO") noexcept
        : data(d), pos(p), tag(codec_tag) {}

    std::size_t remaining() const noexcept { return data.size() - pos; }
    bool eof() const noexcept { return pos == data.size(); }

    std::uint8_t u8();
    std::uint16_t u16le();
    std::uint32_t u32le();
    std::int32_t i32le();
    std::uint64_t u64le();
    std::uint64_t varint(std::uint64_t limit = std::numeric_limits<std::uint64_t>::max());
    std::int64_t svarint();
    View take(std::size_t n);
    View take_prefixed(std::size_t max_len);
    std::string take_str(std::size_t max_len);
    void skip(std::size_t n);
    void finish(const char* msg = "trailing bytes") const;
};

struct BitPacker {
    Bytes bytes;
    std::uint8_t cur = 0;
    unsigned bit = 0;
    void push(bool b);
    void flush();
};

struct BitUnpacker {
    View bytes;
    std::size_t idx = 0;
    unsigned bit = 0;
    const char* tag = "BIO";
    bool next();
};

struct StringDict {
    std::unordered_map<std::string, std::uint32_t> map;
    std::vector<std::string> items;
    std::uint32_t intern(std::string_view sv);
    Bytes serialize() const;
};

std::vector<std::string> deserialize_dict(View blob, std::size_t max_entries, const char* tag = "BIO");

// Line / EOL / ASCII / integer-decimal helpers
struct LineSpan {
    std::size_t off = 0;
    std::size_t len = 0;
    std::uint8_t eol = 0;  // 0 = LF, 1 = CRLF, 2 = NONE
    bool has_nl() const noexcept { return eol != 2U; }
    bool crlf() const noexcept { return eol == 1U; }
};

bool next_line(View data, std::size_t& pos, LineSpan& out) noexcept;
void append_eol(Bytes& out, std::uint8_t eol);
std::string_view sv_of(View data, std::size_t off, std::size_t len) noexcept;
std::vector<std::string_view> split_tabs(std::string_view line);

bool parse_u64_strict(std::string_view s, std::uint64_t& out, std::size_t max_digits = 20U) noexcept;
bool parse_i64_strict(std::string_view s, std::int64_t& out) noexcept;
void append_u64_ascii(Bytes& out, std::uint64_t v);
void append_i64_ascii(Bytes& out, std::int64_t v);

// Strict fixed-point decimal parse/format (pure integer, e.g. scale_digits=3 for 0.001 Angstrom).
// Rejects "-0.000", leading "+", leading zeros like "01.234", or mismatched decimal places so
// append_fixed_decimal(val, scale_digits) reproduces the EXACT input ASCII string!
bool parse_fixed_decimal_strict(std::string_view s, unsigned scale_digits, std::int64_t& out) noexcept;
void append_fixed_decimal(Bytes& out, std::int64_t val, unsigned scale_digits);

bool chrom_matches(std::string_view a, std::string_view b) noexcept;
bool parse_region(std::string_view spec, std::string& key, std::uint64_t& start, std::uint64_t& end);

// Strided deterministic worker pool with exception propagation
template <typename Fn>
void parallel_for(std::size_t count, Fn&& fn, std::size_t max_threads = 32U) {
    if (count == 0U) return;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t nthreads = std::min<std::size_t>(
        count, std::max<std::size_t>(1U, std::min<std::size_t>(hw ? hw : 1U, max_threads)));
    if (nthreads <= 1U) {
        for (std::size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::vector<std::exception_ptr> errs(nthreads);
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (std::size_t t = 0; t < nthreads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                for (std::size_t i = t; i < count; i += nthreads) fn(i);
            } catch (...) {
                errs[t] = std::current_exception();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (const auto& e : errs) {
        if (e) std::rethrow_exception(e);
    }
}

// 4-way interleaved 12-bit order-0 byte rANS (integer-only)
Bytes rans4_encode_bytes(View raw);
Bytes rans4_decode_bytes(View payload, std::size_t raw_len, const char* tag = "RANS4");

// Shared lane compression (raw / zstd / lzma / 4-way rANS)
enum class BlobHeaderStyle : std::uint8_t {
    OmitCompLenWhenRaw = 0,  // HFQ1, HVC1 wire compatibility
    AlwaysWriteCompLen = 1,  // HBG1, HBM1, HPD1, HSC1, HMS1
};

struct LaneCompressOptions {
    BlobHeaderStyle header_style = BlobHeaderStyle::AlwaysWriteCompLen;
    std::size_t zstd_fast_threshold = 16U * 1024U;
    std::size_t zstd_med_threshold = 2U * 1024U * 1024U;
    bool try_lzma = false;
    std::size_t lzma_min_bytes = 1024U;
    std::size_t lzma_max_bytes = 16ULL * 1024ULL * 1024ULL;
    std::size_t lzma_max_dict = 8U * 1024U * 1024U;
    unsigned lzma_search_depth = 32U;
    std::size_t lzma_min_gain = 16U;
    bool try_rans4 = false;
    bool catch_exceptions = true;
};

LaneCompressOptions vcf_lane_opts(bool try_lzma = false) noexcept;
LaneCompressOptions bed_lane_opts(bool try_lzma = false) noexcept;
LaneCompressOptions bam_lane_opts(bool try_lzma = false) noexcept;
LaneCompressOptions modern_lane_opts(bool try_lzma = false, bool try_rans4 = false) noexcept;

void compress_lane(Bytes& out, View raw, const LaneCompressOptions& opts = {});
Bytes decompress_lane(BioReader& r, std::size_t max_raw,
                      BlobHeaderStyle style = BlobHeaderStyle::AlwaysWriteCompLen);

// Transparent .gz / BGZF byte-exact replay envelope
std::optional<std::size_t> parse_gzip_header(View data, std::size_t off, bool verify_hcrc = false) noexcept;
Bytes peek_gzip_prefix(View raw, std::size_t max_bytes = 8192U, std::size_t max_members = 16U,
                       bool stop_on_empty_after_first = false) noexcept;

struct BgzfMemberSpan {
    std::size_t deflate_off = 0;
    std::size_t deflate_len = 0;
    std::size_t trailer_off = 0;
};

std::vector<BgzfMemberSpan> scan_bgzf_members(View raw, std::size_t max_members = 524288U) noexcept;

struct GzipLimits {
    std::uint64_t max_stream_raw_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    std::size_t max_members = 524288U;
    std::size_t max_recipes_bytes = 256ULL * 1024ULL * 1024ULL;
    bool verify_hcrc = false;
    bool use_bgzf_parallel = true;
    BlobHeaderStyle meta_blob_style = BlobHeaderStyle::AlwaysWriteCompLen;
    const char* tag = "GZIP";
};

struct GzipAnalyzedStream {
    struct Member {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inflated_len = 0;
        Bytes recipe;
    };
    std::size_t orig_gz_size = 0;
    Bytes inflated;
    std::vector<Member> members;
    Bytes serialize_meta(View orig_gz) const;
};

struct GzipReplayEnvelope {
    static GzipAnalyzedStream analyze_all(View raw_gz, const GzipLimits& lim = {});

    static void write_envelope(Bytes& out, std::string_view magic4, std::uint8_t mode,
                               const GzipAnalyzedStream& analyzed, View raw_gz, View inner_payload,
                               const GzipLimits& lim = {}, std::size_t* meta_comp_bytes_out = nullptr);

    static View unwrap_inner(View outer_payload, std::string_view magic4, std::uint8_t expected_mode,
                             const GzipLimits& lim = {});

    static Bytes reconstruct_from_meta(View meta, View inflated, std::size_t orig_gz_size,
                                       std::size_t inflated_total, std::size_t num_members,
                                       const GzipLimits& lim = {});

    static Bytes decode_envelope(BioReader& r_after_mode,
                                 const std::function<Bytes(View)>& decode_inner,
                                 const GzipLimits& lim = {});
};

// Line-aligned multi-block chunk planner
std::vector<std::pair<std::size_t, std::size_t>> plan_line_chunks(
    View data, std::size_t target_chunk_bytes, std::size_t max_block_bytes,
    bool keep_leading_prefix = false, char prefix_char = '#');

// Shared self-indexed bio query & inspection types (used by HPD1, HSC1, HMS1, and BioCodecRegistry)
struct BioRange {
    std::string key;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct BioBlockMeta {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::uint64_t record_count = 0;
    std::vector<BioRange> ranges;
};

struct BioIndexSummary {
    bool indexed = false;
    bool is_gzip_wrapped = false;
    std::uint8_t subformat = 0;
    std::uint64_t raw_bytes = 0;
    std::uint64_t compressed_bytes = 0;
    std::uint64_t total_records = 0;
    std::uint64_t num_blocks = 0;
    std::vector<std::string> dict_keys;
    std::vector<BioRange> key_ranges;
    std::vector<BioBlockMeta> blocks;
};

struct BioQuerySpec {
    std::string key;                 // chrom / chain / gene-or-col / seq_id
    std::uint64_t pos_start = 0;     // 1-based inclusive (0 => unbounded)
    std::uint64_t pos_end = 0;       // 1-based inclusive (0 => unbounded)
    std::string filter_token;        // rsID / feature / qname / residue / ligand / seq_id substr
    std::size_t limit = 100;         // 0 => up to 100000
    bool include_header = false;
    bool info_only = false;
};

struct BioQueryResult {
    BioIndexSummary index;
    std::uint64_t blocks_decoded = 0;
    std::uint64_t raw_bytes_decoded = 0;
    std::uint64_t records_matched = 0;
    bool truncated = false;
    std::vector<std::string> header_lines;
    std::vector<std::string> matched_lines;
};

bool block_overlaps_query(const BioBlockMeta& bm, const BioQuerySpec& q,
                          bool normalize_chr_prefix = false) noexcept;

}  // namespace halo::bio_common
