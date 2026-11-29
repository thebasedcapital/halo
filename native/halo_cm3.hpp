#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// HCM3: frozen integer-only context mixing, independent of the HCM1 format.
// Predictor changes require a new stream magic and archive codec identifier.
namespace halo::cm3 {

struct Cm3Options {
    bool use_cocob = false;
    bool use_cba = false;
};

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw, Cm3Options options);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload, Cm3Options options);

// HCM4: Parameter-free Coin-Betting Online Mixer (COCOB-Backprop, Orabona & Pál
// NeurIPS 2016 / Orabona & Tommasi NeurIPS 2017) + Fixed-Share Regime Combiner
// (Herbster & Warmuth 1998) in pure fixed-point integer arithmetic exploiting
// cm3's static Lipschitz bound L = 3071 (zero floats, zero sqrt()).
std::vector<std::uint8_t> encode_cocob(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode_cocob(std::span<const std::uint8_t> payload);
std::vector<std::uint8_t> compress_cm3_cocob(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decompress_cm3_cocob(std::span<const std::uint8_t> payload);

// HCM5: Conic-Lifting Parameter-Free OCO Mixer (CBA+, Grand-Clément, Kwon &
// Orabona arXiv:2610.39531 Oct 2026) + Multi-Rate Fixed-Share Meta-Combiner
// (Wang et al. arXiv:2609.20968 Sep 2026) with exact integer 1-exp-concave
// Vovk/Bayes log-loss aggregation (zero floats, zero log()/sqrt()).
std::vector<std::uint8_t> encode_cba(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode_cba(std::span<const std::uint8_t> payload);

// HPM3: immutable primed HCM3 snapshot. Construction learns the prime once;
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
    friend std::vector<std::uint8_t> encode_prior(std::span<const std::uint8_t>);
    friend std::vector<std::uint8_t> decode_prior(std::span<const std::uint8_t>);
    std::vector<std::uint8_t> encode_impl(std::span<const std::uint8_t> raw, bool builtin) const;
    std::vector<std::uint8_t> decode_impl(std::span<const std::uint8_t> payload, bool builtin) const;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

// HBP3 binds the built-in 1 MiB prior by size and the first eight SHA-256 bytes.
// Its thread-safe process-wide snapshot is trained once, then cloned per stream.
std::vector<std::uint8_t> encode_prior(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode_prior(std::span<const std::uint8_t> payload);

// Single-stream HBP3 encode/decode: trains one local Predictor directly without
// allocating a second process-wide snapshot clone (cuts peak RSS in half while
// producing bit-identical HBP3 output).
std::vector<std::uint8_t> encode_prior_once(std::span<const std::uint8_t> raw);
std::vector<std::uint8_t> decode_prior_once(std::span<const std::uint8_t> payload);

}  // namespace halo::cm3
