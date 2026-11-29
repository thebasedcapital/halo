#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace halo::lzma {

// XZ/LZMA2 codec; no external process or library is used. Output and block
// limits are cumulative across concatenated streams; dictionary_bytes is the
// maximum declared dictionary per block. CRC32/CRC64/SHA-256 checks and delta
// prefilters are accepted. Unsupported filters (including BCJ) are rejected.
struct Limits {
    std::size_t output_bytes = 1024u * 1024u * 1024u;
    std::size_t dictionary_bytes = 256u * 1024u * 1024u;
    std::size_t blocks = 1048576;
};

// Hash-chain search with probability-priced dynamic-programming parsing and
// a 273-byte nice length. LZMA2 requires lc + lp <= 4; pb is in [0, 4].
struct Options {
    unsigned lc = 3;
    unsigned lp = 0;
    unsigned pb = 0;
    std::size_t dictionary_bytes = 64u * 1024u * 1024u;
    unsigned search_depth = 256;
};

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> input,
                               const Options& options = {});
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> input,
                               const Limits& limits = {});

} // namespace halo::lzma
