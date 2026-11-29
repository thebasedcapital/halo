#include "halo_container.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void append_u32_be(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}


void append_varint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(value) | 0x80);
        value >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create " + path.string());
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void write_archive(const fs::path& path, const std::vector<std::uint8_t>& payload, halo::json metadata) {
    halo::HaloHeader header;
    header.block_map_offset = halo::kHaloHeaderSize + payload.size();
    auto bytes = halo::encode_header(header);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    metadata["layout"]["format"] = "v0.2";
    const auto raw_metadata = halo::encode_metadata(metadata);
    bytes.insert(bytes.end(), raw_metadata.begin(), raw_metadata.end());
    const auto footer = halo::encode_footer(raw_metadata.size());
    bytes.insert(bytes.end(), footer.begin(), footer.end());
    write_bytes(path, bytes);
}

std::vector<std::uint8_t> hidx1_section(const std::vector<std::uint8_t>& index, const std::vector<std::uint8_t>& blocks, std::uint32_t block_count) {
    std::vector<std::uint8_t> out;
    out.insert(out.end(), {'H', 'A', 'L', 'O', 'I', 'D', 'X', '1'});
    append_u32_be(out, 1);
    append_u32_be(out, 1);
    append_u32_be(out, block_count);
    append_u32_be(out, static_cast<std::uint32_t>(index.size()));
    out.insert(out.end(), index.begin(), index.end());
    out.insert(out.end(), blocks.begin(), blocks.end());
    return out;
}

halo::json section_ref(std::uint64_t offset, std::uint64_t size, const std::string& codec) {
    return {{"offset", offset}, {"stored_size", size}, {"codec", codec}};
}

void expect_fail(const std::string& label, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& exc) {
        std::cout << "ok fail " << label << ": " << exc.what() << "\n";
        return;
    }
    throw std::runtime_error("expected failure for " + label);
}

void expect_true(bool condition, const std::string& label) {
    if (!condition) throw std::runtime_error("check failed: " + label);
    std::cout << "ok " << label << "\n";
}

}  // namespace

int main() {
    try {
        const auto root = fs::temp_directory_path() / "halo-container-malformed-smoke";
        fs::create_directories(root);

        const auto valid = root / "valid.halo";
        write_archive(valid, {}, {{"manifest", {{"files", halo::json::array()}}}});
        const auto [valid_metadata, valid_metadata_offset] = halo::read_footer_metadata(valid);
        expect_true(valid_metadata_offset == halo::kHaloHeaderSize, "legacy metadata-only archive reads");
        expect_true(valid_metadata.contains("manifest"), "legacy metadata root decoded");

        const auto bad_footer = root / "bad-footer.halo";
        auto bad_footer_bytes = halo::encode_header({});
        const auto impossible_footer = halo::encode_footer(UINT64_MAX);
        bad_footer_bytes.insert(bad_footer_bytes.end(), impossible_footer.begin(), impossible_footer.end());
        write_bytes(bad_footer, bad_footer_bytes);
        expect_fail("footer metadata size overflow", [&]() { (void)halo::read_footer_metadata(bad_footer); });

        const auto section_overlap = root / "section-overlap.halo";
        write_archive(section_overlap, {}, {{"trailing_index", {{"section", section_ref(halo::kHaloHeaderSize, 1, "halo-json-zlib")}}}});
        const auto [overlap_metadata, overlap_offset] = halo::read_footer_metadata(section_overlap);
        expect_fail("section overlaps metadata", [&]() {
            auto section = overlap_metadata["trailing_index"]["section"];
            section["offset"] = overlap_offset;
            halo::read_section_json(section_overlap, section);
        });

        std::vector<std::uint8_t> legacy_index;
        append_varint(legacy_index, 5);
        legacy_index.insert(legacy_index.end(), {'a', 'l', 'p', 'h', 'a'});
        append_varint(legacy_index, 0);
        std::vector<std::uint8_t> legacy_block;
        append_varint(legacy_block, 5);
        legacy_block.insert(legacy_block.end(), {'a', 'l', 'p', 'h', 'a'});
        append_varint(legacy_block, 1);
        append_varint(legacy_block, 0);
        append_varint(legacy_block, 2);
        append_varint(legacy_index, legacy_block.size());
        const auto legacy_hidx = root / "legacy-hidx.halo";
        auto legacy_section = hidx1_section(legacy_index, legacy_block, 1);
        write_archive(legacy_hidx, legacy_section, {{"trailing_index", {{"postings_section", section_ref(halo::kHaloHeaderSize, legacy_section.size(), "halo-hidx1")}}}});
        const auto legacy_postings = halo::hidx_lookup(legacy_hidx, section_ref(halo::kHaloHeaderSize, legacy_section.size(), "halo-hidx1"), {"alpha"});
        expect_true(legacy_postings.at("alpha").at(0) == 2, "legacy HIDX1 section reads");

        const auto bad_varint = root / "bad-varint.halo";
        const auto bad_varint_section = hidx1_section({0x80}, {}, 1);
        write_archive(bad_varint, bad_varint_section, {});
        expect_fail("truncated HIDX varint", [&]() {
            (void)halo::hidx_lookup(bad_varint, section_ref(halo::kHaloHeaderSize, bad_varint_section.size(), "halo-hidx1"), {"alpha"});
        });

        std::vector<std::uint8_t> overlap_index;
        append_varint(overlap_index, 1);
        overlap_index.push_back('a');
        append_varint(overlap_index, 0);
        append_varint(overlap_index, 1);
        append_varint(overlap_index, 1);
        overlap_index.push_back('b');
        append_varint(overlap_index, 0);
        append_varint(overlap_index, 1);
        const auto overlap_hidx = root / "overlap-hidx.halo";
        const auto overlap_hidx_section = hidx1_section(overlap_index, {0}, 2);
        write_archive(overlap_hidx, overlap_hidx_section, {});
        expect_fail("overlapping HIDX block extents", [&]() {
            (void)halo::hidx_lookup(overlap_hidx, section_ref(halo::kHaloHeaderSize, overlap_hidx_section.size(), "halo-hidx1"), {"b"});
        });

        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_container_malformed_smoke: " << exc.what() << "\n";
        return 1;
    }
}
