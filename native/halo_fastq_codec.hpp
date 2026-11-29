#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace halo::bio {

// Fast content detector for plain FASTQ, plain FASTA, or gzip/BGZF-wrapped FASTQ/FASTA
// (bounded to single-chunk HFQ1 size limit).
[[nodiscard]] bool is_bio_candidate(std::span<const std::uint8_t> data);

// Prefix-only detector with no total-file-size cap, for zero-copy mmap multi-GB streaming.
[[nodiscard]] bool is_bio_stream_candidate(std::span<const std::uint8_t> data);

// Returns true iff data begins with a gzip member wrapping FASTQ or FASTA content.
[[nodiscard]] bool is_gzip_bio_candidate(std::span<const std::uint8_t> data);

// Plan record-aligned (offset, length) chunk spans for large plain FASTQ/FASTA streams.
// Returns a single full-file span when data.size() <= target_chunk_bytes or when input is gzip-wrapped.
// Returns empty vector if plain FASTQ/FASTA structure is violated mid-file.
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> plan_bio_chunks(
    std::span<const std::uint8_t> data,
    std::size_t target_chunk_bytes = 64ULL * 1024ULL * 1024ULL
);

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

// Paired-end R1 -> R2 cross-mate delta codec (HFQ1 Mode 4):
// Delta-codes R2 headers against R1 and inherits R1's locus-sorted read permutation
// (0 permutation bytes stored for R2), restoring R2 100% SHA-256 bit-identically.
[[nodiscard]] std::vector<std::uint8_t> encode_paired_payload(
    std::span<const std::uint8_t> r2_data,
    std::span<const std::uint8_t> r1_data
);

[[nodiscard]] std::vector<std::uint8_t> decode_paired_payload(
    std::span<const std::uint8_t> payload,
    std::span<const std::uint8_t> r1_data
);

// Reusable pure-integer Order-2 context-adaptive 4-way rANS Phred quality block codec
// (expects ASCII Phred+33 bytes in [33..126], length == sum(read_lens)).
[[nodiscard]] std::vector<std::uint8_t> encode_phred_block(
    std::span<const std::uint8_t> quals,
    const std::vector<std::uint32_t>& read_lens
);

[[nodiscard]] std::vector<std::uint8_t> decode_phred_block(
    std::span<const std::uint8_t> payload,
    const std::vector<std::uint32_t>& read_lens
);

}  // namespace halo::bio
