#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace halo::container_lane {
constexpr std::size_t kDefaultInflatedBudget = 64U * 1024U * 1024U;
struct Stats {
    std::size_t parameter = 0;
    std::size_t structural = 0;
    std::size_t opaque = 0;
};
// Content recognition only; never recursively expands nested member data.
bool candidate(std::span<const std::uint8_t> raw);
// HCT1 skeleton + concatenated member contents; all unselected bytes are literal.
std::optional<std::vector<std::uint8_t>> factor(std::span<const std::uint8_t> raw,
    std::size_t max_inflated = kDefaultInflatedBudget, Stats* stats = nullptr);
std::vector<std::uint8_t> replay(std::span<const std::uint8_t> transformed);
// HCL1 contains independently bounded <=8 MiB blocks of HCT1.
// Tags 0/1 remain literal/HCM2; tags 2/3 are HCM3/HBP3 (archive codec 24).
std::optional<std::vector<std::uint8_t>> encode(std::span<const std::uint8_t> raw,
    std::size_t max_inflated = kDefaultInflatedBudget, Stats* stats = nullptr, bool try_prior = false);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload);
} // namespace halo::container_lane
