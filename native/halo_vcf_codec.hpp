#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::vcf {

// Fast content detector for plain VCF or gzip/BGZF-wrapped VCF (.vcf.gz)
// bounded to single-chunk HVC1 size limit.
[[nodiscard]] bool is_vcf_candidate(std::span<const std::uint8_t> data);

// Prefix-only detector with no total-file-size cap, for zero-copy mmap multi-GB streaming.
[[nodiscard]] bool is_vcf_stream_candidate(std::span<const std::uint8_t> data);

// Returns true iff data begins with a gzip/BGZF member wrapping VCF content.
[[nodiscard]] bool is_gzip_vcf_candidate(std::span<const std::uint8_t> data);

// Plan line-aligned (offset, length) chunk spans for large plain VCF files.
// Chunk 0 carries the ## / #CHROM header; chunks 1..N begin directly on variant lines.
// Returns a single span for <= target_chunk_bytes or gzip-wrapped VCFs.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> plan_vcf_chunks(
    std::span<const std::uint8_t> data,
    std::size_t target_chunk_bytes = 64ULL * 1024ULL * 1024ULL
);

// Pure-integer statistics breakdown for HVC1 encoding (zero floating-point types).
struct EncodeStats {
    std::uint8_t mode = 0;  // 0 = VCF, 1 = GZIP-VCF, 2 = MultiBlock, 3 = IndexedMultiBlock
    std::uint64_t raw_bytes = 0;
    std::uint64_t total_encoded_bytes = 0;
    std::uint64_t num_variants = 0;
    std::uint64_t num_samples = 0;
    std::uint64_t header_bytes = 0;
    std::uint64_t fixed_col_bytes = 0;
    std::uint64_t gt_pbwt_bytes = 0;
    std::uint64_t gt_exc_bytes = 0;
    std::uint64_t extra_fmt_bytes = 0;
    std::uint64_t gzip_replay_bytes = 0;
    bool used_pbwt = false;
    bool pbwt_haploid = false;
};

struct ChromRange {
    std::string chrom;
    std::uint64_t pos_min = 0;
    std::uint64_t pos_max = 0;
};

struct VcfBlockMeta {
    std::uint64_t raw_offset = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::uint64_t variant_count = 0;
    std::vector<ChromRange> ranges;
};

struct VcfIndexSummary {
    bool indexed = false;
    bool is_gzip_wrapped = false;
    std::uint64_t raw_bytes = 0;
    std::uint64_t compressed_bytes = 0;
    std::uint64_t total_variants = 0;
    std::uint64_t num_blocks = 0;
    std::vector<std::string> samples;
    std::vector<ChromRange> chrom_ranges;
    std::vector<VcfBlockMeta> blocks;
};

struct VcfQuery {
    std::string chrom;            // empty => all chromosomes
    std::uint64_t pos_start = 0;  // 1-based inclusive (0 => unbounded)
    std::uint64_t pos_end = 0;    // 1-based inclusive (0 => unbounded)
    std::string rsid;             // optional exact ID match (or ';' token in ID field)
    std::vector<std::string> samples;  // optional sample subset; empty => keep original line
    std::size_t limit = 100;      // max returned variant rows (0 => unlimited up to 100000)
    bool include_header = false;
    bool info_only = false;
};

struct VcfQueryResult {
    VcfIndexSummary index;
    std::uint64_t blocks_decoded = 0;
    std::uint64_t raw_bytes_decoded = 0;
    std::uint64_t variants_matched = 0;
    bool truncated = false;
    std::vector<std::string> header_lines;
    std::vector<std::string> matched_lines;
};

// Parse genomic region spec: "chrY", "Y:2655000", or "chrY:2655000-2656000" (commas allowed).
[[nodiscard]] bool parse_region(
    std::string_view spec,
    std::string& chrom,
    std::uint64_t& start,
    std::uint64_t& end
);

// Zero-decode metadata & genomic interval directory inspection of an HVC1 payload (.vcf or .vcf.gz).
[[nodiscard]] VcfIndexSummary inspect_vcf_index(std::span<const std::uint8_t> payload);

// Genomic region / rsID / sample-projected query over an HVC1 payload, decoding ONLY overlapping blocks.
// For continuation chunks lacking a #CHROM header line, pass fallback_samples from chunk 0.
[[nodiscard]] VcfQueryResult query_vcf_payload(
    std::span<const std::uint8_t> payload,
    const VcfQuery& query,
    const std::vector<std::string>& fallback_samples = {}
);

// Encode a plain VCF (full or headerless variant slice) or .vcf.gz / BGZF into an HVC1 payload.
// Throws std::runtime_error if input cannot be represented losslessly by HVC1.
[[nodiscard]] std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);

// Encode with optional per-stream byte breakdown.
[[nodiscard]] std::vector<std::uint8_t> encode_payload_with_stats(
    std::span<const std::uint8_t> data,
    EncodeStats* stats
);

// Decode an HVC1 payload back to the exact original bytes (100% SHA-256 bit-identical).
// All lengths, indices, and allocations are bounds-checked for hostile/fuzzed inputs.
[[nodiscard]] std::vector<std::uint8_t> decode_payload(std::span<const std::uint8_t> payload);

}  // namespace halo::vcf
