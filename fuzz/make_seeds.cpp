// Writes small valid inputs for every halo_fuzz target: `halo_fuzz_seeds OUT_DIR`.
// Seeds are produced by HALO's own encoders, so they are reproducible and license-clean.
#include "halo_checksum.hpp"
#include "halo_cm.hpp"
#include "halo_cm2.hpp"
#include "halo_cm3.hpp"
#include "halo_container_lane.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_lzma.hpp"
#include "halo_vm.hpp"
#include "halo_zlib.hpp"
#include "halo_zstd.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using Bytes = std::vector<std::uint8_t>;

namespace {

Bytes bytes(std::string_view text) { return {text.begin(), text.end()}; }

const std::vector<Bytes>& samples() {
    static const std::vector<Bytes> s = {
        bytes(""),
        bytes("a"),
        bytes("The quick brown fox jumps over the lazy dog.\nThe quick brown fox jumps again.\n"),
        bytes("{\"id\": 1, \"name\": \"halo\", \"tags\": [\"a\", \"b\"], \"nested\": {\"x\": [1, 2.5, -3e7]}}\n"
              "{\"id\": 2, \"name\": \"halo\", \"tags\": [\"c\"], \"nested\": {\"x\": []}}\n"),
        [] {
            Bytes b;
            for (int i = 0; i < 4096; ++i) b.push_back(static_cast<std::uint8_t>((i * 37) ^ (i >> 3)));
            return b;
        }(),
    };
    return s;
}

constexpr std::string_view kPrime =
    "The quick brown fox jumps over the lazy dog.\n{\"id\": 1, \"name\": \"halo\", \"tags\": [\"a\", \"b\"]}\n";

void put(const fs::path& dir, const std::string& name, const Bytes& data) {
    fs::create_directories(dir);
    std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

Bytes gzip_of(const Bytes& raw) {
    Bytes out = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff};
    const auto body = halo::deflate_replay::compress(raw, 9);
    out.insert(out.end(), body.begin(), body.end());
    const std::uint32_t crc = halo::crc32(raw.data(), raw.size());
    const auto size = static_cast<std::uint32_t>(raw.size());
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(crc >> (8 * i)));
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(size >> (8 * i)));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s OUT_DIR\n", argv[0]);
        return 2;
    }
    const fs::path root = argv[1];
    const Bytes prime = bytes(kPrime);
    int n = 0;
    for (const auto& raw : samples()) {
        const std::string id = std::to_string(n++);
        put(root / "cm", id, halo::cm::encode(raw));
        put(root / "cm-primed", id, halo::cm::encode_primed(raw, prime));
        put(root / "cm2", id, halo::cm2::encode(raw));
        put(root / "cm3", id, halo::cm3::encode(raw));
        put(root / "cm3-prior", id, halo::cm3::encode_prior(raw));
        put(root / "zstd", id + "-3", halo::zstd::compress(raw, {.level = 3, .checksum = true}));
        put(root / "zstd", id + "-19", halo::zstd::compress(raw, {.level = 19}));
        put(root / "lzma", id, halo::lzma::encode(raw));
        const auto deflated = halo::deflate_replay::compress(raw, 6);
        put(root / "inflate", id, deflated);
        put(root / "zlib", id, halo::zlib_encode(raw));
        if (const auto analysis = halo::deflate_replay::analyze(deflated, 1 << 20, 1 << 20); analysis && analysis->inflated.size() < 65536) {
            Bytes seed = {static_cast<std::uint8_t>(analysis->inflated.size()), static_cast<std::uint8_t>(analysis->inflated.size() >> 8)};
            seed.insert(seed.end(), analysis->inflated.begin(), analysis->inflated.end());
            seed.insert(seed.end(), analysis->recipe.begin(), analysis->recipe.end());
            put(root / "replay", id, seed);
        }
        const auto gz = gzip_of(raw);
        if (const auto lane = halo::container_lane::encode(gz)) put(root / "container", id, *lane);
        if (const auto hct = halo::container_lane::factor(gz)) put(root / "container-hct1", id, *hct);
        const auto program = halo::vm::hcm1_program();
        put(root / "vm", id + "-builtin", halo::vm::encode_archive(program, halo::vm::ReferenceKind::builtin, raw));
        if (raw.size() < 128) put(root / "vm", id + "-embedded", halo::vm::encode_archive(program, halo::vm::ReferenceKind::embedded, raw));
        put(root / "json", id, raw);
    }
    const char* requests[] = {
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}})",
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"a/readme.md","start_line":2,"max_lines":1}}})",
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"grep","arguments":{"pattern":"zeph\\w+","glob":"**/*.md"}}})",
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"search","arguments":{"query":"zephyrine halo"}}})",
        R"({"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"halo:///a/readme.md#L1-L2"}})",
        R"([{"jsonrpc":"2.0","id":6,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"}])",
    };
    std::string all;
    int r = 0;
    for (const char* request : requests) {
        put(root / "mcp", std::to_string(r++), bytes(std::string(request) + "\n"));
        all += std::string(request) + "\n";
    }
    put(root / "mcp", "all", bytes(all));
    std::printf("seeds written to %s\n", root.c_str());
    return 0;
}
