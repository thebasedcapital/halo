#include "halo_zlib.hpp"
#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"
#include <stdexcept>
namespace halo {
namespace {
void append32(std::vector<std::uint8_t>& out, std::uint32_t n) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>(n >> shift));
}
std::uint32_t read32(std::span<const std::uint8_t> s) {
    return (std::uint32_t(s[0]) << 24) | (std::uint32_t(s[1]) << 16) | (std::uint32_t(s[2]) << 8) | s[3];
}
}
std::vector<std::uint8_t> zlib_encode(std::span<const std::uint8_t> raw, unsigned level,
                                    std::span<const std::uint8_t> dictionary) {
    auto body = deflate_replay::compress(raw, level, 15, 8, 0, dictionary);
    const unsigned flags = (level <= 1 ? 0 : level <= 5 ? 1 : level <= 6 ? 2 : 3) << 6;
    unsigned header = 0x7800u | flags | (dictionary.empty() ? 0u : 32u);
    header += (31 - header % 31) % 31;
    std::vector<std::uint8_t> out;
    out.reserve(body.size() + (dictionary.empty() ? 6 : 10));
    out.push_back(static_cast<std::uint8_t>(header >> 8));
    out.push_back(static_cast<std::uint8_t>(header));
    if (!dictionary.empty()) append32(out, adler32(dictionary.data(), dictionary.size()));
    out.insert(out.end(), body.begin(), body.end());
    append32(out, adler32(raw.data(), raw.size()));
    return out;
}
std::vector<std::uint8_t> zlib_decode(std::span<const std::uint8_t> encoded, std::size_t max_output,
                                    std::span<const std::uint8_t> dictionary, bool require_dictionary) {
    if (max_output == std::numeric_limits<std::size_t>::max()) max_output = zlib_decode_limit(encoded.size());
    if (encoded.size() < 6 || (encoded[0] & 15) != 8 || (encoded[0] >> 4) > 7 ||
        ((unsigned(encoded[0]) << 8) | encoded[1]) % 31 != 0)
        throw std::runtime_error("invalid RFC1950 header");
    const bool preset = (encoded[1] & 32) != 0;
    std::size_t offset = 2;
    if (require_dictionary && !preset) throw std::runtime_error("missing RFC1950 dictionary");
    if (preset) {
        if (encoded.size() < 10 || dictionary.empty() || read32(encoded.subspan(2, 4)) != adler32(dictionary.data(), dictionary.size()))
            throw std::runtime_error("invalid RFC1950 dictionary");
        offset += 4;
    }
    auto result = deflate_replay::inflate(encoded.subspan(offset, encoded.size() - offset - 4), max_output,
                                        preset ? dictionary : std::span<const std::uint8_t>{});
    if (!result || result->consumed != encoded.size() - offset - 4 ||
        read32(encoded.last(4)) != adler32(result->bytes.data(), result->bytes.size()))
        throw std::runtime_error("invalid RFC1950 payload or checksum");
    return std::move(result->bytes);
}
}
