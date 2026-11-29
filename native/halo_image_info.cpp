// HALO native image header probe.
//
// Usage:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic native/halo_image_info.cpp -o build/halo_image_info
//   ./build/halo_image_info path/to/image
//
// Prints a compact JSON-like object with media_type, format, width, height,
// and format-specific attributes when they can be read from leading bytes.
// This is a header detector only; it does not decode or transform pixels.

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct ImageInfo {
    std::string media_type;
    std::string format;
    std::optional<std::uint32_t> width;
    std::optional<std::uint32_t> height;
    std::vector<std::pair<std::string, std::string>> attributes;
};

bool starts_with(const std::vector<std::uint8_t>& data, std::string_view magic) {
    if (data.size() < magic.size()) {
        return false;
    }
    for (std::size_t i = 0; i < magic.size(); ++i) {
        if (data[i] != static_cast<std::uint8_t>(magic[i])) {
            return false;
        }
    }
    return true;
}

std::uint16_t be16(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint16_t>((data[pos] << 8U) | data[pos + 1]);
}

std::uint32_t be32(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return (static_cast<std::uint32_t>(data[pos]) << 24U) |
           (static_cast<std::uint32_t>(data[pos + 1]) << 16U) |
           (static_cast<std::uint32_t>(data[pos + 2]) << 8U) |
           static_cast<std::uint32_t>(data[pos + 3]);
}

std::uint16_t le16(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint16_t>(data[pos] | (data[pos + 1] << 8U));
}

std::uint32_t le24(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint32_t>(data[pos]) |
           (static_cast<std::uint32_t>(data[pos + 1]) << 8U) |
           (static_cast<std::uint32_t>(data[pos + 2]) << 16U);
}

bool is_ws(std::uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f';
}

std::size_t skip_ws_and_comments(const std::vector<std::uint8_t>& data, std::size_t pos) {
    while (pos < data.size()) {
        if (is_ws(data[pos])) {
            ++pos;
            continue;
        }
        if (data[pos] == '#') {
            while (pos < data.size() && data[pos] != '\n') {
                ++pos;
            }
            continue;
        }
        break;
    }
    return pos;
}

std::optional<std::string> read_token(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    pos = skip_ws_and_comments(data, pos);
    const std::size_t start = pos;
    while (pos < data.size() && !is_ws(data[pos]) && data[pos] != '#') {
        ++pos;
    }
    if (pos == start) {
        return std::nullopt;
    }
    return std::string(reinterpret_cast<const char*>(data.data() + start), pos - start);
}

std::optional<std::uint32_t> parse_u32(const std::string& value) {
    if (value.empty()) {
        return std::nullopt;
    }
    std::uint64_t out = 0;
    for (const char c : value) {
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        out = out * 10 + static_cast<unsigned>(c - '0');
        if (out > UINT32_MAX) {
            return std::nullopt;
        }
    }
    return static_cast<std::uint32_t>(out);
}

std::optional<ImageInfo> detect_png(const std::vector<std::uint8_t>& data) {
    if (!starts_with(data, "\x89PNG\r\n\x1a\n")) {
        return std::nullopt;
    }
    ImageInfo info{"image/png", "png", std::nullopt, std::nullopt, {}};
    if (data.size() >= 26 && std::string_view(reinterpret_cast<const char*>(data.data() + 12), 4) == "IHDR") {
        info.width = be32(data, 16);
        info.height = be32(data, 20);
        info.attributes.emplace_back("bit_depth", std::to_string(data[24]));
        info.attributes.emplace_back("color_type", std::to_string(data[25]));
    }
    return info;
}

std::optional<ImageInfo> detect_jpeg(const std::vector<std::uint8_t>& data) {
    if (data.size() < 2 || data[0] != 0xFF || data[1] != 0xD8) {
        return std::nullopt;
    }
    std::size_t i = 2;
    while (i + 1 < data.size()) {
        if (data[i] != 0xFF) {
            ++i;
            continue;
        }
        while (i < data.size() && data[i] == 0xFF) {
            ++i;
        }
        if (i >= data.size()) {
            break;
        }
        const std::uint8_t marker = data[i++];
        if (marker == 0xD9 || marker == 0xDA) {
            break;
        }
        if (marker >= 0xD0 && marker <= 0xD7) {
            continue;
        }
        if (i + 1 >= data.size()) {
            break;
        }
        const std::uint16_t length = be16(data, i);
        const std::size_t segment_end = i + length;
        i += 2;
        const bool is_sof = marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (is_sof && segment_end >= i + 5 && i + 5 <= data.size()) {
            ImageInfo info{"image/jpeg", "jpeg", be16(data, i + 3), be16(data, i + 1), {}};
            info.attributes.emplace_back("precision", std::to_string(data[i]));
            info.attributes.emplace_back("sof_marker", std::to_string(marker));
            return info;
        }
        if (segment_end <= i) {
            break;
        }
        i = segment_end;
    }
    return ImageInfo{"image/jpeg", "jpeg", std::nullopt, std::nullopt, {}};
}

std::optional<ImageInfo> detect_gif(const std::vector<std::uint8_t>& data) {
    if (data.size() < 10 || !(starts_with(data, "GIF87a") || starts_with(data, "GIF89a"))) {
        return std::nullopt;
    }
    ImageInfo info{"image/gif", "gif", le16(data, 6), le16(data, 8), {}};
    info.attributes.emplace_back("version", std::string(reinterpret_cast<const char*>(data.data()), 6));
    return info;
}

std::optional<ImageInfo> detect_webp(const std::vector<std::uint8_t>& data) {
    if (data.size() < 12 || !starts_with(data, "RIFF") ||
        std::string_view(reinterpret_cast<const char*>(data.data() + 8), 4) != "WEBP") {
        return std::nullopt;
    }
    ImageInfo info{"image/webp", "webp", std::nullopt, std::nullopt, {}};
    if (data.size() < 16) {
        return info;
    }
    const std::string_view chunk(reinterpret_cast<const char*>(data.data() + 12), 4);
    if (chunk == "VP8X" && data.size() >= 30) {
        info.width = 1 + le24(data, 24);
        info.height = 1 + le24(data, 27);
        info.attributes.emplace_back("variant", "vp8x");
    } else if (chunk == "VP8 " && data.size() >= 30) {
        info.width = le16(data, 26) & 0x3FFF;
        info.height = le16(data, 28) & 0x3FFF;
        info.attributes.emplace_back("variant", "vp8");
    } else if (chunk == "VP8L" && data.size() >= 25 && data[20] == 0x2F) {
        const std::uint32_t width_minus_one = le16(data, 21) & 0x3FFF;
        const std::uint32_t height_minus_one = ((data[22] >> 6U) & 0x3U) |
                                               ((le16(data, 23) & 0x3FFU) << 2U) |
                                               ((data[24] & 0x0FU) << 10U);
        info.width = 1 + width_minus_one;
        info.height = 1 + height_minus_one;
        info.attributes.emplace_back("variant", "vp8l");
    }
    return info;
}

std::optional<ImageInfo> detect_pnm(const std::vector<std::uint8_t>& data) {
    std::size_t pos = 0;
    const auto magic = read_token(data, pos);
    if (!magic || (*magic != "P5" && *magic != "P6")) {
        return std::nullopt;
    }
    const auto width_raw = read_token(data, pos);
    const auto height_raw = read_token(data, pos);
    const auto maxval_raw = read_token(data, pos);
    if (!width_raw || !height_raw || !maxval_raw) {
        return std::nullopt;
    }
    const auto width = parse_u32(*width_raw);
    const auto height = parse_u32(*height_raw);
    const auto maxval = parse_u32(*maxval_raw);
    if (!width || !height || !maxval || *width == 0 || *height == 0 || *maxval == 0 || *maxval > 255) {
        return std::nullopt;
    }
    ImageInfo info{*magic == "P6" ? "image/x-portable-pixmap" : "image/x-portable-graymap",
                   "pnm",
                   *width,
                   *height,
                   {}};
    info.attributes.emplace_back("magic", *magic);
    info.attributes.emplace_back("maxval", std::to_string(*maxval));
    info.attributes.emplace_back("channels", *magic == "P6" ? "3" : "1");
    return info;
}

std::optional<ImageInfo> detect_image(const std::vector<std::uint8_t>& data) {
    for (const auto& detector : {detect_png, detect_jpeg, detect_gif, detect_webp, detect_pnm}) {
        if (auto info = detector(data)) {
            return info;
        }
    }
    return std::nullopt;
}

std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : value) {
        switch (c) {
            case '\\':
                out << "\\\\";
                break;
            case '"':
                out << "\\\"";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                } else {
                    out << static_cast<char>(c);
                }
        }
    }
    out << '"';
    return out.str();
}

void print_optional_number(const std::optional<std::uint32_t>& value) {
    if (value) {
        std::cout << *value;
    } else {
        std::cout << "null";
    }
}

void print_info(const ImageInfo& info) {
    std::cout << "{";
    std::cout << "\"media_type\":" << json_string(info.media_type);
    std::cout << ",\"format\":" << json_string(info.format);
    std::cout << ",\"width\":";
    print_optional_number(info.width);
    std::cout << ",\"height\":";
    print_optional_number(info.height);
    std::cout << ",\"attributes\":{";
    for (std::size_t i = 0; i < info.attributes.size(); ++i) {
        if (i != 0) {
            std::cout << ",";
        }
        std::cout << json_string(info.attributes[i].first) << ":" << json_string(info.attributes[i].second);
    }
    std::cout << "}}\n";
}

std::optional<std::vector<std::uint8_t>> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return std::nullopt;
    }
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    if (!data.empty()) {
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!in) {
            return std::nullopt;
        }
    }
    return data;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " IMAGE_FILE\n";
        return 2;
    }
    const auto data = read_file(argv[1]);
    if (!data) {
        std::cerr << "error: failed to read " << argv[1] << "\n";
        return 1;
    }
    const auto info = detect_image(*data);
    if (!info) {
        std::cout << "{\"media_type\":null,\"format\":null,\"width\":null,\"height\":null,\"attributes\":{}}\n";
        return 3;
    }
    print_info(*info);
    return 0;
}
