#include "halo_vm.hpp"
#include "halo_cm.hpp"
#include "halo_container.hpp"

#include "halo_crypto.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using Bytes = std::vector<std::uint8_t>;
namespace fs = std::filesystem;
void require(bool ok, const std::string& text) {
    if (!ok) throw std::runtime_error(text);
    std::printf("ok %s\n", text.c_str());
}
template<class F> void rejects(const std::string& text, F&& f) {
    try { f(); } catch (const std::runtime_error& e) {
        require(std::string(e.what()).find(text) != std::string::npos, "error identifies " + text);
        return;
    }
    throw std::runtime_error("accepted " + text);
}
std::string hex(std::span<const std::uint8_t> data) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (auto b : data) { out += digits[b >> 4]; out += digits[b & 15]; }
    return out;
}
std::string sha(const Bytes& bytes) {
    return hex(halo::crypto::sha256(bytes));
}
Bytes read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void write(const fs::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write " + path.string());
}
std::string quote(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) out += c == '\'' ? "'\\''" : std::string(1, c);
    return out + "'";
}
void run(const std::string& command) {
    if (std::system(command.c_str()) != 0) throw std::runtime_error("command failed: " + command);
}
struct Workspace {
    fs::path path;
    Workspace() {
        std::string pattern = (fs::temp_directory_path() / "halo-hvm-test-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) throw std::runtime_error("mkdtemp failed");
        path = pattern;
    }
    ~Workspace() { std::error_code e; fs::remove_all(path, e); }
};
// Repack a one-file CLI-produced archive with a different real model reference.
// Inline manifest metadata avoids any fixture dependence on physical offsets.
void replace_payload(const fs::path& target, halo::json metadata, const Bytes& payload) {
    require(metadata.at("chunks").size() == 1, "one fixture chunk");
    auto& chunk = metadata["chunks"].begin().value();
    chunk["offset"] = halo::kHaloHeaderSize;
    chunk["stored_size"] = payload.size();
    chunk["payload_sha256"] = sha(payload);
    const auto start = halo::kHaloHeaderSize + payload.size();
    metadata["layout"]["block_map_offset"] = start;
    metadata["layout"]["trailing_index_offset"] = start;
    metadata["layout"]["sections"] = halo::json::object();
    halo::HaloHeader header;
    header.format_minor = 3;
    header.block_map_offset = start;
    auto out = halo::encode_header(header);
    out.insert(out.end(), payload.begin(), payload.end());
    const auto raw_metadata = halo::encode_metadata(metadata, "json");
    out.insert(out.end(), raw_metadata.begin(), raw_metadata.end());
    const auto footer = halo::encode_footer(raw_metadata.size());
    out.insert(out.end(), footer.begin(), footer.end());
    write(target, out);
}
// A one-parameter PATCH of the builtin HCM1 program (faster SSE adaptation).
halo::vm::Program apm_fast_patch() {
    auto program = halo::vm::hcm1_program();
    program.apm_rate = 4;
    return program;
}
}

int main(int argc, char** argv) {
    try {
        const auto builtin = halo::vm::hcm1_program();
        std::printf("HCM1_PROGRAM_SHA256 %s\n", hex(halo::vm::hcm1_hash()).c_str());
        std::printf("REFERENCE_BYTES builtin=%zu patch=%zu embedded=%zu\n",
            halo::vm::model_reference(builtin, halo::vm::ReferenceKind::builtin).size(),
            halo::vm::model_reference(apm_fast_patch(), halo::vm::ReferenceKind::patch).size(),
            halo::vm::model_reference(builtin, halo::vm::ReferenceKind::embedded).size());
        if (argc == 2 && std::string(argv[1]) == "--hash") return 0;
        if (argc != 2) throw std::runtime_error("expected archive CLI path");
        Workspace workspace;
        const fs::path cli = argv[1];
        const auto source = workspace.path / "fixture.txt";
        std::string text;
        for (int i = 0; i < 48; ++i) text += "{\"id\":" + std::to_string(i) + ",\"value\":\"repeatable integer VM archive\"}\n";
        const Bytes raw(text.begin(), text.end());
        write(source, raw);
        const auto packed = workspace.path / "builtin.halo";
        run(quote(cli) + " pack " + quote(source) + " " + quote(packed) + " --codec hvm --no-index --no-context --parity off --no-solid");
        auto [metadata, offset] = halo::read_footer_metadata(packed);
        (void)offset;
        require(metadata.at("chunks").begin().value().at("codec") == 17, "pack selects codec 17");
        const auto stream = halo::cm::encode(raw);
        const auto encoded = halo::vm::encode_archive(builtin, halo::vm::ReferenceKind::builtin, raw);
        require(Bytes(encoded.begin() + 37, encoded.end()) == stream, "builtin native HCM1 body byte identity");
        require(halo::vm::decode_archive(encoded) == raw, "builtin decode");
        auto patched = apm_fast_patch();
        auto expression = builtin;
        expression.code[3][0].argument = static_cast<std::uint64_t>(halo::vm::Feature::hist2);
        const std::array<std::pair<halo::vm::Program, halo::vm::ReferenceKind>, 5> cases{{
            {builtin, halo::vm::ReferenceKind::builtin},
            {patched, halo::vm::ReferenceKind::patch},
            {expression, halo::vm::ReferenceKind::patch},
            {patched, halo::vm::ReferenceKind::embedded},
            {builtin, halo::vm::ReferenceKind::embedded}
        }};
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto& [program, kind] = cases[i];
            const auto payload = halo::vm::encode_archive(program, kind, raw);
            require(halo::vm::decode_archive(payload) == raw, "carried model roundtrip " + std::to_string(i));
            const auto target = workspace.path / ("reference-" + std::to_string(i) + ".halo");
            replace_payload(target, metadata, payload);
            run(quote(cli) + " verify " + quote(target));
            const auto restored = workspace.path / ("restored-" + std::to_string(i));
            run(quote(cli) + " unpack " + quote(target) + " " + quote(restored));
            require(read(restored / source.filename()) == raw, "CLI verify/unpack exact model " + std::to_string(i));
            halo::vm::Budgets tiny;
            tiny.memory_bytes = 1;
            rejects("memory budget", [&] { halo::vm::decode_archive(payload, tiny); });
            tiny = {}; tiny.work_per_byte = 1;
            rejects("work budget", [&] { halo::vm::decode_archive(payload, tiny); });
            tiny = {}; tiny.output_bytes = 0;
            rejects("output budget", [&] { halo::vm::decode_archive(payload, tiny); });
            tiny = {}; tiny.program_bytes = 1;
            rejects("program budget", [&] { halo::vm::decode_archive(payload, tiny); });
        }
        const auto unchanged_patch = halo::vm::encode_archive(builtin, halo::vm::ReferenceKind::patch, raw);
        require(halo::vm::decode_archive(unchanged_patch) == raw, "unchanged patch native-equivalent roundtrip");
        for (auto kind : {halo::vm::ReferenceKind::builtin, halo::vm::ReferenceKind::patch, halo::vm::ReferenceKind::embedded})
            require(halo::vm::decode_archive(halo::vm::encode_archive(builtin, kind, Bytes{})).empty(), "empty model-reference roundtrip");
        auto unknown = encoded; unknown[5] ^= 1;
        rejects("unknown builtin hash", [&] { halo::vm::decode_archive(unknown); });
        const auto invalid = workspace.path / "unknown.halo";
        replace_payload(invalid, metadata, unknown);
        require(std::system((quote(cli) + " verify " + quote(invalid)).c_str()) != 0, "CLI rejects unknown builtin");
        auto invalid_patch = halo::vm::encode_archive(patched, halo::vm::ReferenceKind::patch, raw);
        // HVC1 + kind + hash + length + count + parameter key, then apm_rate:u32.
        invalid_patch[40] = 0;
        rejects("learning parameters", [&] { halo::vm::decode_archive(invalid_patch); });
        auto over_budget = halo::vm::encode_archive(patched, halo::vm::ReferenceKind::embedded, raw);
        // First table F = UINT64_MAX; rejected before allocating any predictor.
        const auto ref = halo::vm::model_reference(patched, halo::vm::ReferenceKind::embedded);
        const auto program_start = ref.size() - halo::vm::serialize(patched).size();
        for (std::size_t i = 0; i < 8; ++i) over_budget[program_start + 8 + i] = 255;
        rejects("overflow", [&] { halo::vm::decode_archive(over_budget); });
        const auto over_archive = workspace.path / "over-budget.halo";
        replace_payload(over_archive, metadata, over_budget);
        require(std::system((quote(cli) + " verify " + quote(over_archive)).c_str()) != 0, "CLI rejects over-budget embedded program");
        const auto old_archive = workspace.path / "old.halo";
        run(quote(cli) + " pack " + quote(source) + " " + quote(old_archive) + " --codec cm --no-index --no-context --parity off --no-solid");
        run(quote(cli) + " verify " + quote(old_archive));
        run(quote(cli) + " unpack " + quote(old_archive) + " " + quote(workspace.path / "old-restored"));
        require(read(workspace.path / "old-restored" / source.filename()) == raw, "old codec-15 archive unaffected");
        const auto automatic = workspace.path / "auto.halo";
        run(quote(cli) + " pack " + quote(source) + " " + quote(automatic) + " --codec auto --no-index --no-context --parity off --no-solid");
        const auto auto_metadata = halo::read_footer_metadata(automatic).first;
        require(auto_metadata.at("chunks").begin().value().at("codec") == 21 &&
                auto_metadata.at("chunks").begin().value().at("codec_name") == "cm3",
                "auto selects native HCM3 rather than HVM or old context mixers");
        run(quote(cli) + " verify " + quote(automatic));
        // Explicit hvm exercises solid-format metadata as well as dispatch.
        const auto tree = workspace.path / "tree";
        fs::create_directory(tree);
        for (int i = 0; i < 4; ++i) { auto file = raw; file.push_back(static_cast<std::uint8_t>('0' + i)); write(tree / (std::to_string(i) + ".txt"), file); }
        const auto solid = workspace.path / "solid.halo";
        run(quote(cli) + " pack " + quote(tree) + " " + quote(solid) + " --codec hvm --no-index --no-context --parity off --solid");
        const auto solid_metadata = halo::read_footer_metadata(solid).first;
        require(solid_metadata.at("chunks").size() == 1 && solid_metadata.at("chunks").begin().value().at("solid").at("format") == "solid-hvm-v1", "solid-hvm-v1 selected");
        run(quote(cli) + " verify " + quote(solid));
        run(quote(cli) + " unpack " + quote(solid) + " " + quote(workspace.path / "solid-restored"));
        for (int i = 0; i < 4; ++i) require(read(tree / (std::to_string(i) + ".txt")) == read(workspace.path / "solid-restored" / (std::to_string(i) + ".txt")), "solid file exact " + std::to_string(i));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
