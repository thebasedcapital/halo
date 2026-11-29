#pragma once

#include <cstddef>
#include <memory>
#include <cstdint>
#include <span>
#include <vector>

// HCM1: integer-only context-mixing compressor (bitwise logistic mixing of
// hashed order-N, word, column and match models, refined by SSE). Every
// operation is integer arithmetic, so encode and decode are bit-identical on
// any conforming C++20 compiler and CPU.
namespace halo::cm {

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload);

// HCP1: HCM1 conditioned on `prime`. The predictor first learns `prime` (no bits are
// emitted), then codes `raw`; match models can copy from the prime. Decoding needs the
// identical prime bytes (checked by size and FNV-1a-64). Prime + raw must stay < 2 GiB.
std::vector<std::uint8_t> encode_primed(std::span<const std::uint8_t> raw, std::span<const std::uint8_t> prime);
std::vector<std::uint8_t> decode_primed(std::span<const std::uint8_t> payload, std::span<const std::uint8_t> prime);

// HCP2: immutable, reusable primed predictor. Construction replays the prime
// once; concurrent encode/decode calls deep-clone its state, never replaying it.
// Tables use table_bits_for(prime.size() + 8 MiB), independent of target size:
// 8 MiB covers the largest archive solid group. Larger standalone targets are
// also supported (prime + target < 2 GiB), with the same capped table size.
// The stream stores target size, prime size, little-endian FNV-1a-64 and table
// bits, followed by the HCM1 arithmetic body. HCM1/HCP1 remain unchanged.
class PrimedModel {
public:
    explicit PrimedModel(std::span<const std::uint8_t> prime);
    std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw) const;
    std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload) const;
    // Resident predictor + prime bytes, excluding allocator bookkeeping.
    std::size_t snapshot_bytes() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace halo::cm
