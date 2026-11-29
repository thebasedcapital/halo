#pragma once

#include <cstdint>
#include <span>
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
    std::uint8_t mode = 0;  // 0 = VCF, 1 = GZIP-VCF, 2 = MultiBlock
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
