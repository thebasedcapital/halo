#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace halo::zstd {
// RFC 8878 frames. All failures throw std::runtime_error except the two
// inspection functions, which return invalid_size on malformed input.
inline constexpr std::uint64_t unknown_size = UINT64_MAX;
inline constexpr std::uint64_t invalid_size = UINT64_MAX - 1;
inline constexpr unsigned encoder_version = 1;
struct DecodeOptions {
    std::size_t max_output = std::numeric_limits<std::size_t>::digits > 32
        ? static_cast<std::size_t>(std::uint64_t{1} << 32)
        : std::numeric_limits<std::size_t>::max();
    std::size_t max_window = std::size_t{1} << 30;
    std::span<const std::uint8_t> dictionary{};
    // Prefixes are always raw, even when their bytes start with dictionary magic.
    bool raw_prefix = false;
};
struct EncodeOptions {
    // 1-3: single-pass hash matchers (1: one table; 2: long+short tables; 3: adds per-block text/binary
    // tuning); >=4: binary-tree optimal parsing, whose output bytes are pinned by sync patches.
    int level = 19;
    bool checksum = false;
    std::span<const std::uint8_t> dictionary{};
    bool raw_prefix = false;
};
std::uint64_t frame_content_size(std::span<const std::uint8_t>) noexcept;
std::uint64_t frame_compressed_size(std::span<const std::uint8_t>) noexcept;
std::size_t compress_bound(std::size_t);
std::uint64_t xxh64(std::span<const std::uint8_t>, std::uint64_t seed = 0) noexcept;
std::vector<std::uint8_t> compress(std::span<const std::uint8_t>, EncodeOptions = {});
std::vector<std::uint8_t> decompress(std::span<const std::uint8_t>, DecodeOptions = {});
} // namespace halo::zstd
