#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::bam {

// Fast content detector for plain SAM or BGZF/gzip-wrapped BAM (.bam / .sam.gz)
// bounded to single-chunk HBM1 size limit.
[[nodiscard]] bool is_bam_candidate(std::span<const std::uint8_t> data);

// Prefix-only detector with no total-file-size cap, for zero-copy mmap multi-GB streaming.
[[nodiscard]] bool is_bam_stream_candidate(std::span<const std::uint8_t> data);

// Returns true iff data begins with a gzip/BGZF member wrapping BAM\x01 or SAM content.
[[nodiscard]] bool is_gzip_bam_candidate(std::span<const std::uint8_t> data);

// Plan line-aligned (offset, length) chunk spans for large plain SAM files.
// Returns a single span for <= target_chunk_bytes or BGZF-wrapped BAM/.sam.gz files.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> plan_bam_chunks(
    std::span<const std::uint8_t> data,
    std::size_t target_chunk_bytes = 64ULL * 1024ULL * 1024ULL
);

// Pure-integer statistics breakdown for HBM1 encoding (zero floating-point types).
struct EncodeStats {
    std::uint8_t mode = 0;    // 0 = BAM block, 1 = BGZF-BAM replay, 2 = BAM indexed, 3 = SAM block, 4 = SAM indexed, 5 = SAM.gz replay
    std::uint64_t raw_bytes = 0;
    std::uint64_t total_encoded_bytes = 0;
    std::uint64_t num_reads = 0;
    std::uint64_t seq_bytes = 0;
    std::uint64_t qual_bytes = 0;
    std::uint64_t aux_bytes = 0;
    std::uint64_t qname_bytes = 0;
    std::uint64_t gzip_replay_bytes = 0;
};

struct ChromRange {
    std::string chrom;
    std::uint64_t pos_min = 0;  // 1-based inclusive
    std::uint64_t pos_max = 0;  // 1-based inclusive
};

struct BamBlockMeta {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::uint64_t read_count = 0;
    std::vector<ChromRange> ranges;
};

struct BamIndexSummary {
    bool indexed = false;
    bool is_bam = false;
    bool is_gzip_wrapped = false;
    std::uint64_t raw_bytes = 0;
    std::uint64_t compressed_bytes = 0;
    std::uint64_t total_reads = 0;
    std::uint64_t num_blocks = 0;
    std::vector<std::string> references;
    std::vector<ChromRange> chrom_ranges;
    std::vector<BamBlockMeta> blocks;
};

struct BamQuery {
    std::string chrom;            // empty => all references
    std::uint64_t pos_start = 0;  // 1-based inclusive (0 => unbounded)
    std::uint64_t pos_end = 0;    // 1-based inclusive (0 => unbounded)
    std::string qname;            // optional exact/substring QNAME or tag filter
    std::size_t limit = 100;      // max returned SAM alignment lines
    bool include_header = false;
    bool info_only = false;
};

struct BamQueryResult {
    BamIndexSummary index;
    std::uint64_t blocks_decoded = 0;
    std::uint64_t raw_bytes_decoded = 0;
    std::uint64_t reads_matched = 0;
    bool truncated = false;
    std::vector<std::string> header_lines;
    std::vector<std::string> matched_lines;  // SAM-formatted alignment lines (even when stored as binary BAM!)
};

// Zero-decode metadata & genomic interval directory inspection of an HBM1 payload (.bam or .sam).
[[nodiscard]] BamIndexSummary inspect_bam_index(std::span<const std::uint8_t> payload);

// Region / QNAME query over an HBM1 payload, decoding ONLY overlapping blocks (returns SAM lines).
[[nodiscard]] BamQueryResult query_bam_payload(
    std::span<const std::uint8_t> payload,
    const BamQuery& query
);

// Encode a plain SAM, .sam.gz, or BGZF-wrapped binary .bam into an HBM1 payload.
[[nodiscard]] std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);

[[nodiscard]] std::vector<std::uint8_t> encode_payload_with_stats(
    std::span<const std::uint8_t> data,
    EncodeStats* stats
);

// Decode an HBM1 payload back to the exact original bytes (100% SHA-256 bit-identical).
[[nodiscard]] std::vector<std::uint8_t> decode_payload(std::span<const std::uint8_t> payload);

}  // namespace halo::bam
