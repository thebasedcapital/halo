#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace halo::prime {
inline constexpr std::size_t max_bytes = 64U * 1024 * 1024;

// Directory knowledge packs have a stable, bytewise path order and explicit separators.
inline std::vector<std::uint8_t> read(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::vector<std::uint8_t> bytes;
    const auto check = [&](std::uintmax_t count) {
        if (count > max_bytes - bytes.size()) throw std::runtime_error("prime exceeds 64 MiB canonical byte limit");
    };
    const auto append_file = [&](const fs::path& file) {
        const auto size = fs::file_size(file);
        check(size);
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open prime file: " + file.string());
        const auto start = bytes.size();
        bytes.resize(start + static_cast<std::size_t>(size));
        if (size && !in.read(reinterpret_cast<char*>(bytes.data() + start), static_cast<std::streamsize>(size)))
            throw std::runtime_error("cannot read prime file: " + file.string());
        if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("prime file changed while reading: " + file.string());
    };
    if (fs::is_regular_file(path)) {
        append_file(path);
    } else if (fs::is_directory(path)) {
        std::vector<std::string> paths;
        for (const auto& entry : fs::recursive_directory_iterator(path)) {
            if (entry.is_regular_file()) paths.push_back(entry.path().lexically_relative(path).generic_string());
        }
        std::sort(paths.begin(), paths.end(), [](const auto& a, const auto& b) {
            return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), [](unsigned char x, unsigned char y) { return x < y; });
        });
        for (const auto& relative : paths) {
            check(relative.size() + 2);
            bytes.insert(bytes.end(), relative.begin(), relative.end());
            bytes.push_back(0);
            append_file(path / fs::path(relative));
            check(1);
            bytes.push_back('\n');
        }
    } else {
        throw std::runtime_error("prime must be a regular file or directory: " + path.string());
    }
    return bytes;
}
}  // namespace halo::prime
