#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace halo::bio {

// Fast content detector for plain FASTQ, plain FASTA, or gzip/BGZF-wrapped FASTQ/FASTA.
[[nodiscard]] bool is_bio_candidate(std::span<const std::uint8_t> data);

// Returns true iff data begins with a gzip member wrapping FASTQ or FASTA content.
[[nodiscard]] bool is_gzip_bio_candidate(std::span<const std::uint8_t> data);

// Pure-integer statistics breakdown for HFQ1 encoding (no floating-point types).
struct EncodeStats {
    std::uint8_t mode = 0;  // 0 = FASTQ, 1 = FASTA, 2 = GZIP-wrapped
    std::uint64_t raw_bytes = 0;
    std::uint64_t total_encoded_bytes = 0;
    std::uint64_t num_records = 0;
    std::uint64_t total_bases = 0;
    std::uint64_t header_bytes = 0;
    std::uint64_t dna_bytes = 0;
    std::uint64_t perm_bytes = 0;
    std::uint64_t plus_bytes = 0;
    std::uint64_t qual_bytes = 0;
    std::uint64_t gzip_replay_bytes = 0;
    std::uint64_t matched_reads = 0;
    bool reordered = false;
};

// Encode FASTQ, FASTA, or gzip-wrapped FASTQ/FASTA into an HFQ1 payload.
// Throws std::runtime_error if input cannot be represented losslessly by HFQ1.
[[nodiscard]] std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);

// Encode with optional per-stream byte statistics.
[[nodiscard]] std::vector<std::uint8_t> encode_payload_with_stats(
    std::span<const std::uint8_t> data,
    EncodeStats* stats
);

// Decode an HFQ1 payload back to the exact original bytes (100% SHA-256 bit-identical).
// All lengths, indices, and allocations are bounds-checked for hostile/fuzzed inputs.
[[nodiscard]] std::vector<std::uint8_t> decode_payload(std::span<const std::uint8_t> payload);

}  // namespace halo::bio
