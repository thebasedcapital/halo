#include "halo_container.hpp"
#include "halo_zstd.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using Bytes = std::vector<std::uint8_t>;
namespace fs = std::filesystem;

static std::uint64_t varint(const Bytes& raw, std::size_t& pos) {
    std::uint64_t result = 0;
    unsigned shift = 0;
    for (;;) {
        const auto byte = raw.at(pos++);
        result |= std::uint64_t(byte & 127) << shift;
        if (!(byte & 128)) return result;
        shift += 7;
    }
}
static void skip_term(const Bytes& raw, std::size_t& pos) {
    const auto size = varint(raw, pos);
    pos += static_cast<std::size_t>(size);
    if (pos > raw.size()) throw std::runtime_error("invalid test term");
}
static void put_u64(Bytes& raw, std::size_t pos, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) raw.at(pos + i) = static_cast<std::uint8_t>(value >> (56 - i * 8));
}
static halo::json write_archive(const fs::path& path, const Bytes& section) {
    halo::HaloHeader header;
    header.block_map_offset = halo::kHaloHeaderSize + section.size();
    const auto hdr = halo::encode_header(header);
    const auto metadata = halo::encode_metadata(halo::json::object());
    const auto footer = halo::encode_footer(metadata.size());
    std::ofstream out(path, std::ios::binary);
    for (const auto* part : {&hdr, &section, &metadata, &footer})
        out.write(reinterpret_cast<const char*>(part->data()), static_cast<std::streamsize>(part->size()));
    if (!out) throw std::runtime_error("cannot write test archive");
    return {{"codec", "halo-manifest4"}, {"offset", halo::kHaloHeaderSize}, {"stored_size", section.size()}};
}
static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
int main() {
    fs::path temp;
    try {
        temp = fs::temp_directory_path() / ("halo-index-bounds-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!fs::create_directory(temp)) throw std::runtime_error("test directory already exists");
        const auto path = temp / "index.halo";
        const std::string file_hash(64, '1'), chunk_hash(64, '2');
        const halo::json files = halo::json::array({{
            {"path", "nested/example.txt"}, {"size", 7}, {"sha256", file_hash},
            {"codec_layer", "native-solid-cm3-v1"}, {"modality", "text"},
            {"chunks", halo::json::array({{{"hash", chunk_hash}, {"size", 7},
                {"solid_offset", 42}, {"solid_size", 7}, {"solid_format", "solid-cm3-v1"}, {"sha256", file_hash}}})}
        }});
        const auto encoded = halo::encode_manifest4_section(files, true);
        auto ref = write_archive(path, encoded);
        const auto decoded = halo::manifest1_read_all(path, ref);
        require(decoded[0].at("path") == files[0].at("path"), "path roundtrip");
        require(decoded[0].at("sha256").get<std::string>() == file_hash, "file digest roundtrip");
        require(decoded[0].at("chunks")[0].at("sha256").get<std::string>() == file_hash, "slice digest roundtrip");
        require(decoded[0].at("chunks")[0].at("solid_offset").get<std::uint64_t>() == 42, "offset roundtrip");
        require(decoded[0].at("codec_layer").get<std::string>() == "native-solid-cm3-v1", "codec dictionary roundtrip");
        const auto minimal = halo::encode_manifest4_section(files);
        ref = write_archive(path, minimal);
        const auto omitted = halo::manifest1_read_all(path, ref);
        require(!omitted[0].contains("sha256") && !omitted[0].at("chunks")[0].contains("sha256"), "default digests omitted");
        const auto raw = halo::zstd::decompress(std::span(encoded.data() + 40, encoded.size() - 40));
        std::size_t pos = 0;
        const auto directories_pos = pos;
        auto count = varint(raw, pos);
        for (std::uint64_t i = 0; i < count; ++i) skip_term(raw, pos);
        const auto hashes_pos = pos;
        count = varint(raw, pos);
        pos += static_cast<std::size_t>(count) * 32;
        const auto strings_pos = pos;
        count = varint(raw, pos);
        for (std::uint64_t i = 0; i < count; ++i) skip_term(raw, pos);
        const auto directory_pos = pos;
        (void)varint(raw, pos);
        const auto prefix_pos = pos;
        (void)varint(raw, pos);
        skip_term(raw, pos);
        (void)varint(raw, pos); // file size
        const auto flags_pos = pos;
        const auto flags = varint(raw, pos);
        if (flags & 1) pos += 32;
        const auto codec_pos = pos;
        if (flags & 2) (void)varint(raw, pos);
        const auto chunk_count_pos = pos;
        (void)varint(raw, pos);
        const auto chunk_id_pos = pos;
        (void)varint(raw, pos);
        const auto chunk_flags_pos = pos;
        const std::pair<std::size_t, std::uint8_t> cases[] = {
            {directories_pos, 127}, {hashes_pos, 127}, {strings_pos, 127},
            {directory_pos, 127}, {prefix_pos, 1}, {flags_pos, 4},
            {codec_pos, 127}, {chunk_count_pos, 127}, {chunk_id_pos, 127}, {chunk_flags_pos, 64},
        };
        for (const auto& [offset, value] : cases) {
            auto changed = raw;
            changed.at(offset) = value;
            const auto frame = halo::zstd::compress(changed, {.level = 19, .checksum = true});
            Bytes section(40 + frame.size());
            std::copy_n(encoded.begin(), 40, section.begin());
            put_u64(section, 32, frame.size());
            std::copy(frame.begin(), frame.end(), section.begin() + 40);
            ref = write_archive(path, section);
            bool rejected = false;
            try { (void)halo::manifest1_read_all(path, ref); }
            catch (const std::exception&) { rejected = true; }
            require(rejected, "MAN4 malformed field accepted");
        }
        fs::remove_all(temp);
        std::cout << "ok: MAN4 dictionaries, paths, flags, chunks, optional digests and inner bounds\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "index bounds: " << error.what() << " (artifacts " << temp << ")\n";
        return 1;
    }
}
