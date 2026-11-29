#include "halo_checksum.hpp"
#include <array>

namespace halo {
namespace {
constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t n = 0; n < table.size(); ++n) {
        auto c = n;
        for (int bit = 0; bit < 8; ++bit) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
        table[n] = c;
    }
    return table;
}();
}
std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t seed) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    auto crc = seed ^ 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) crc = crc_table[(crc ^ bytes[i]) & 255u] ^ (crc >> 8);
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
