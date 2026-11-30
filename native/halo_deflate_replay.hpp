#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace halo::deflate_replay {
struct Analysis {
    std::vector<std::uint8_t> inflated;
    std::vector<std::uint8_t> recipe;
    std::size_t consumed = 0;
};

struct Inflated {
    std::vector<std::uint8_t> bytes;
    std::size_t consumed = 0;
};
// Caller-bounded generic inflater; buffers grow only as bytes are decoded.
// Preset history uses the last 32768 bytes and is excluded from the result.
std::optional<Inflated> inflate(std::span<const std::uint8_t> data,
                                std::size_t max_inflated,
                                std::span<const std::uint8_t> dictionary = {});

// Fast prefix-only inflater: stops as soon as `max_bytes` are decoded (even mid-block),
// enabling sub-millisecond format sniffing on arbitrarily large single-member .gz files.
std::optional<Inflated> inflate_prefix(std::span<const std::uint8_t> data,
                                       std::size_t max_bytes);

// Native raw RFC 1951 encoder; strategy values are 0 default, 1 filtered,
// 2 Huffman-only, 3 RLE, 4 fixed. Output grows incrementally.
std::vector<std::uint8_t> compress(std::span<const std::uint8_t> data,
                                 unsigned level = 6, unsigned window_bits = 15,
                                 unsigned mem_level = 8, unsigned strategy = 0,
                                 std::span<const std::uint8_t> dictionary = {});

// Optional cross-member hint for multi-member BGZF streams (.bam, .vcf.gz, .gtf.gz, .fastq.gz).
// Preserves 100% identical recipe wire formats (modes 1/2/3).
struct AnalyzeHint {
    bool has_mode1 = false;
    std::uint8_t mode1_a = 0;
    std::uint8_t mode1_b = 0;
    bool skip_mode1_grid = false;
    bool fast_predictive = false;
};

// Raw RFC 1951 stream, ending at its final block (trailing bytes are ignored).
// Both sizes and all internal allocations are capped at 256 MiB. Parameter
// search has a deterministic work budget; unsupported streams return nullopt.
std::optional<Analysis> analyze(std::span<const std::uint8_t> data,
                              std::size_t max_inflated, std::size_t max_recipe,
                              const AnalyzeHint* hint = nullptr);

// Recipes are versioned: mode 1 records native encoder parameters, mode 2
// replays structure, and mode 3 entropy-codes corrections to native token/tree
// predictions. Existing modes remain readable; no system libraries are used.
// Malformed recipes throw
// std::runtime_error. A container can pass its recorded compressed extent to
// reject inconsistent output budgets before allocating any replay buffers.
std::vector<std::uint8_t> reconstruct(std::span<const std::uint8_t> inflated,
                                    std::span<const std::uint8_t> recipe,
                                    std::size_t max_compressed = 256u * 1024u * 1024u);
} // namespace halo::deflate_replay
