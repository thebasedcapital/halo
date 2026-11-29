#include "halo_container.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

halo::json section_ref(std::uint64_t offset, std::uint64_t size, const std::string& codec) {
    return {{"offset", offset}, {"stored_size", size}, {"codec", codec}};
}

std::vector<std::uint8_t> seed_archive() {
    halo::json files = halo::json::array({
        {
            {"path", "labels/train.jsonl"},
            {"size", 128},
            {"sha256", "0000000000000000000000000000000000000000000000000000000000000001"},
            {"chunks", halo::json::array({{{"hash", "0000000000000000000000000000000000000000000000000000000000000001"}, {"size", 128}}})},
            {"fidelity", "L4"},
            {"modality", "text"},
        },
        {
            {"path", "metadata/manifest.csv"},
            {"size", 96},
            {"sha256", "0000000000000000000000000000000000000000000000000000000000000002"},
            {"chunks", halo::json::array({{{"hash", "0000000000000000000000000000000000000000000000000000000000000002"}, {"size", 96}}})},
            {"fidelity", "L4"},
            {"modality", "text"},
        },
    });
    const auto manifest = halo::encode_manifest1_section(files);
    halo::HidxPostings postings;
    postings["hemorrhage"][0] = 3;
    postings["label"][0] = 1;
    postings["manifest"][1] = 2;
    postings["retinal"][0] = 4;
    const auto hidx = halo::encode_hidx_section(postings, 2);
    const std::vector<halo::HrrEntry> hrr_chunks = {
        {0, std::vector<std::uint8_t>(128, 0xaa)},
        {1, std::vector<std::uint8_t>(128, 0x55)},
    };
    const auto hrr = halo::encode_hrr1_section(1024, hrr_chunks, {});

    std::vector<std::uint8_t> payload;
    const auto manifest_offset = halo::kHaloHeaderSize + payload.size();
    payload.insert(payload.end(), manifest.begin(), manifest.end());
    const auto hidx_offset = halo::kHaloHeaderSize + payload.size();
    payload.insert(payload.end(), hidx.begin(), hidx.end());
    const auto hrr_offset = halo::kHaloHeaderSize + payload.size();
    payload.insert(payload.end(), hrr.begin(), hrr.end());

    halo::HaloHeader header;
    header.block_map_offset = halo::kHaloHeaderSize + payload.size();
    header.profile_flags = halo::profile_flags({"archive", "dataset"});
    auto bytes = halo::encode_header(header);
    bytes.insert(bytes.end(), payload.begin(), payload.end());
    halo::json metadata = {
        {"format", "HALO"},
        {"format_version", "0.2"},
        {"profiles", halo::json::array({"archive", "dataset"})},
        {"layout", {
            {"sectioned_trailer", true},
            {"sections", {
                {"manifest", section_ref(manifest_offset, manifest.size(), "halo-manifest1")},
                {"postings", section_ref(hidx_offset, hidx.size(), "halo-hidx1")},
                {"hrr", section_ref(hrr_offset, hrr.size(), "halo-hrr1")},
            }},
        }},
        {"manifest", {{"file_count", files.size()}, {"files_section", section_ref(manifest_offset, manifest.size(), "halo-manifest1")}}},
        {"trailing_index", {
            {"enabled", true},
            {"kind", "hidx1+hrr1"},
            {"postings_section", section_ref(hidx_offset, hidx.size(), "halo-hidx1")},
            {"hrr_section", section_ref(hrr_offset, hrr.size(), "halo-hrr1")},
        }},
    };
    const auto encoded_metadata = halo::encode_metadata(metadata);
    bytes.insert(bytes.end(), encoded_metadata.begin(), encoded_metadata.end());
    const auto footer = halo::encode_footer(encoded_metadata.size());
    bytes.insert(bytes.end(), footer.begin(), footer.end());
    return bytes;
}

void exercise_readers(const fs::path& archive) {
    const auto [metadata, _offset] = halo::read_footer_metadata(archive);
    (void)_offset;
    const auto layout = metadata.value("layout", halo::json::object());
    const auto sections = layout.value("sections", halo::json::object());
    if (sections.contains("manifest")) (void)halo::manifest1_read_all(archive, sections["manifest"]);
    const auto trailing = metadata.value("trailing_index", halo::json::object());
    if (trailing.contains("postings_section")) (void)halo::hidx_lookup(archive, trailing["postings_section"], {"retinal", "hemorrhage", "label"});
    if (trailing.contains("hrr_section")) (void)halo::read_hrr1_section(archive, trailing["hrr_section"]);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::size_t iterations = 1000;
        std::uint32_t seed = 0x48414c4f;
        if (argc > 1) iterations = static_cast<std::size_t>(std::stoull(argv[1]));
        if (argc > 2) seed = static_cast<std::uint32_t>(std::stoul(argv[2]));

        const auto root = fs::temp_directory_path() / "halo-container-mutation-fuzz";
        fs::create_directories(root);
        const auto seed_path = root / "seed.halo";
        write_bytes(seed_path, seed_archive());
        exercise_readers(seed_path);
        const auto seed_bytes = read_bytes(seed_path);

        std::mt19937 rng(seed);
        std::size_t rejected = 0;
        std::size_t survived = 0;
        for (std::size_t i = 0; i < iterations; ++i) {
            auto mutated = seed_bytes;
            const auto flips = 1 + (rng() % 8);
            for (std::uint32_t j = 0; j < flips; ++j) {
                const auto pos = static_cast<std::size_t>(rng() % mutated.size());
                mutated[pos] ^= static_cast<std::uint8_t>(1U << (rng() % 8));
            }
            const auto path = root / ("mut-" + std::to_string(i) + ".halo");
            write_bytes(path, mutated);
            try {
                exercise_readers(path);
                ++survived;
            } catch (const std::exception&) {
                ++rejected;
            }
        }
        std::cout << halo::json({
            {"seed", seed},
            {"iterations", iterations},
            {"valid_after_mutation", survived},
            {"rejected", rejected},
            {"readers", halo::json::array({"footer", "metadata", "MAN1", "HIDX2", "HRR1/HRR2"})},
            {"status", "ok"},
        }).dump(2) << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_container_mutation_fuzz: " << exc.what() << "\n";
        return 1;
    }
}
