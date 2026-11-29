#pragma once
#include <cstddef>
#include <cstdint>

namespace halo {
// IEEE CRC-32 and Adler-32. Seeds are finalized prior results, permitting
// incremental updates with the same semantics as RFC 1950 / PNG checksums.
std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t seed = 0) noexcept;
std::uint32_t adler32(const void* data, std::size_t size, std::uint32_t seed = 1) noexcept;
}
