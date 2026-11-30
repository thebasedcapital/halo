#include "halo_checksum.hpp"
#include <array>
#include <cstring>

namespace halo {
namespace {
constexpr auto crc_tables = [] {
    std::array<std::array<std::uint32_t, 256>, 8> tables{};
    for (std::uint32_t n = 0; n < 256; ++n) {
        auto c = n;
        for (int bit = 0; bit < 8; ++bit) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        tables[0][n] = c;
    }
    for (std::size_t t = 1; t < 8; ++t) {
        for (std::uint32_t n = 0; n < 256; ++n) {
            const auto prev = tables[t - 1][n];
            tables[t][n] = tables[0][prev & 255u] ^ (prev >> 8);
        }
    }
    return tables;
}();
}
std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t seed) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    auto crc = seed ^ 0xffffffffu;
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        std::uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, bytes + i, 4);
        std::memcpy(&hi, bytes + i + 4, 4);
        lo ^= crc;
        crc = crc_tables[7][lo & 255u]
            ^ crc_tables[6][(lo >> 8) & 255u]
            ^ crc_tables[5][(lo >> 16) & 255u]
            ^ crc_tables[4][(lo >> 24) & 255u]
            ^ crc_tables[3][hi & 255u]
            ^ crc_tables[2][(hi >> 8) & 255u]
            ^ crc_tables[1][(hi >> 16) & 255u]
            ^ crc_tables[0][(hi >> 24) & 255u];
    }
    for (; i < size; ++i) crc = crc_tables[0][(crc ^ bytes[i]) & 255u] ^ (crc >> 8);
    return crc ^ 0xffffffffu;
}
std::uint32_t adler32(const void* data, std::size_t size, std::uint32_t seed) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::uint32_t a = seed & 65535u, b = seed >> 16;
    while (size) {
        const auto count = size < 5552 ? size : 5552;
        for (std::size_t i = 0; i < count; ++i) { a += bytes[i]; b += a; }
        a %= 65521u;
        b %= 65521u;
        bytes += count;
        size -= count;
    }
    return (b << 16) | a;
}
}
