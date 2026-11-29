#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::bed {

// Fast content detector for plain or gzip/BGZF-wrapped BED, GFF3, GTF, or PAF
// bounded to single-chunk HBG1 size limit.
[[nodiscard]] bool is_bed_candidate(std::span<const std::uint8_t> data);

// Prefix-only detector with no total-file-size cap, for zero-copy mmap multi-GB streaming.
[[nodiscard]] bool is_bed_stream_candidate(std::span<const std::uint8_t> data);

// Returns true iff data begins with a gzip/BGZF member wrapping BED/GFF3/GTF/PAF content.
[[nodiscard]] bool is_gzip_bed_candidate(std::span<const std::uint8_t> data);

// Plan line-aligned (offset, length) chunk spans for large plain BED/GFF3/GTF/PAF files.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> plan_bed_chunks(
    std::span<const std::uint8_t> data,
    std::size_t target_chunk_bytes = 64ULL * 1024ULL * 1024ULL
);

// Pure-integer statistics breakdown for HBG1 encoding (zero floating-point types).
struct EncodeStats {
    std::uint8_t mode = 0;    // 0 = Plain block, 1 = GZIP replay, 2 = IndexedMultiBlock
    std::uint8_t format = 0;  // 1 = GFF3/GTF, 2 = BED, 3 = PAF
    std::uint64_t raw_bytes = 0;
    std::uint64_t total_encoded_bytes = 0;
    std::uint64_t num_records = 0;
    std::uint64_t coord_bytes = 0;
    std::uint64_t attr_bytes = 0;
    std::uint64_t gzip_replay_bytes = 0;
};

struct ChromRange {
    std::string chrom;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct BedBlockMeta {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::uint64_t record_count = 0;
    std::vector<ChromRange> ranges;
};

struct BedIndexSummary {
    bool indexed = false;
    bool is_gzip_wrapped = false;
    std::uint8_t format = 0;  // 1 = GFF3/GTF, 2 = BED, 3 = PAF
    std::uint64_t raw_bytes = 0;
    std::uint64_t compressed_bytes = 0;
    std::uint64_t total_records = 0;
    std::uint64_t num_blocks = 0;
    std::vector<ChromRange> chrom_ranges;
    std::vector<BedBlockMeta> blocks;
};

struct BedQuery {
    std::string chrom;            // empty => all chromosomes
    std::uint64_t pos_start = 0;  // inclusive interval start (0 => unbounded)
    std::uint64_t pos_end = 0;    // inclusive interval end (0 => unbounded)
    std::string feature;          // optional feature/type or substring filter (e.g. "gene", "exon", gene name)
    std::size_t limit = 100;      // max returned rows (0 => up to 100000)
    bool include_header = false;
    bool info_only = false;
};

struct BedQueryResult {
    BedIndexSummary index;
    std::uint64_t blocks_decoded = 0;
    std::uint64_t raw_bytes_decoded = 0;
    std::uint64_t records_matched = 0;
    bool truncated = false;
    std::vector<std::string> header_lines;
    std::vector<std::string> matched_lines;
};

// Zero-decode metadata & genomic interval directory inspection of an HBG1 payload.
[[nodiscard]] BedIndexSummary inspect_bed_index(std::span<const std::uint8_t> payload);

// Region / feature query over an HBG1 payload, decoding ONLY overlapping sub-blocks.
[[nodiscard]] BedQueryResult query_bed_payload(
    std::span<const std::uint8_t> payload,
    const BedQuery& query
);

// Encode a plain or .gz BED/GFF3/GTF/PAF into an HBG1 payload.
[[nodiscard]] std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);

[[nodiscard]] std::vector<std::uint8_t> encode_payload_with_stats(
    std::span<const std::uint8_t> data,
    EncodeStats* stats
);

// Decode an HBG1 payload back to the exact original bytes (100% SHA-256 bit-identical).
[[nodiscard]] std::vector<std::uint8_t> decode_payload(std::span<const std::uint8_t> payload);

}  // namespace halo::bed
