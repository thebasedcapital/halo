#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// HCM2: frozen integer-only context mixing, independent of the HCM1 format.
// Predictor changes require a new stream magic and archive codec identifier.
namespace halo::cm2 {

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload);

// HPM2: immutable primed HCM2 snapshot. Construction learns the prime once;
// concurrent encode/decode calls deep-clone its state, never replaying it.
// Tables depend only on prime.size() + 8 MiB, not target size. The stream stores
// target size, prime size, little-endian FNV-1a-64 and table bits, followed by
// the arithmetic body. The identical prime is required; prime + target < 2 GiB.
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

}  // namespace halo::cm2
