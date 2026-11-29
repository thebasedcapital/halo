#pragma once
#include <array>
#include <cstdint>

namespace halo::cm3 {
extern const std::uint8_t kStaticPrior[1048576];
inline constexpr std::array<std::uint8_t, 8> kStaticPriorSha256 = {0x5e, 0xdf, 0x92, 0x39, 0x33, 0x2c, 0xce, 0x41};
} // namespace halo::cm3
