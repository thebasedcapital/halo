#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
namespace halo {
// Conservative DEFLATE expansion ceiling for legacy sections without a size.
constexpr std::size_t zlib_decode_limit(std::size_t compressed_size) noexcept {
    constexpr std::uint64_t cap = std::uint64_t{4} * 1024 * 1024 * 1024;
    const auto limit = cap < std::numeric_limits<std::size_t>::max() ? cap : std::numeric_limits<std::size_t>::max();
    return compressed_size > limit / 1032 ? static_cast<std::size_t>(limit) : compressed_size * 1032;
}
std::vector<std::uint8_t> zlib_encode(std::span<const std::uint8_t> raw, unsigned level = 9,
                                     std::span<const std::uint8_t> dictionary = {});
std::vector<std::uint8_t> zlib_decode(std::span<const std::uint8_t> encoded,
                                     std::size_t max_output = std::numeric_limits<std::size_t>::max(),
                                     std::span<const std::uint8_t> dictionary = {}, bool require_dictionary = false);
}
