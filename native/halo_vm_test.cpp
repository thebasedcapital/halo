#include "halo_vm.hpp"
#include "halo_cm.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
using Clock = std::chrono::steady_clock;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
    std::printf("ok %s\n", message.c_str());
    std::fflush(stdout);
}
template<class F> void rejects(const char* name, F&& f) {
    try { f(); } catch (const std::runtime_error&) { require(true, name); return; }
    throw std::runtime_error(std::string("accepted invalid input: ") + name);
}
std::uint64_t fnv1a(const Bytes& bytes) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (auto b : bytes) h = (h ^ b) * 0x100000001b3ULL;
    return h;
}
Bytes versioned_fixture() {
    std::string v1;
    for (int i = 0; i < 400; ++i) {
        v1 += "{\"id\": " + std::to_string(i) + ", \"name\": \"item-" + std::to_string(i * 7 % 101) +
              "\", \"tags\": [\"a\", \"b\"], \"score\": " + std::to_string((i * 37) % 1000) + "}\n";
    }
    std::string v2 = v1;
    v2.replace(1000, 12, "\"edited\": 1, ");
    v2.insert(5000, "{\"id\": -1, \"note\": \"inserted line\"}\n");
    const auto both = v1 + v2;
    return {both.begin(), both.end()};
}
Bytes read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read B4 tar: " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
std::string quote(const std::string& s) {
    std::string result = "'";
    for (char c : s) result += c == '\'' ? "'\\''" : std::string(1, c);
    return result + "'";
}
struct TemporaryTar {
    std::filesystem::path directory;
    ~TemporaryTar() { if (!directory.empty()) { std::error_code e; std::filesystem::remove_all(directory, e); } }
    // Empty path: the B4 corpus is not generated (fresh clone without scripts/autoresearch_setup.sh).
    std::filesystem::path make() {
        const std::filesystem::path inputs = std::filesystem::path(HALO_VM_SOURCE_DIR) / "build/autoresearch-inputs";
        if (!std::filesystem::is_directory(inputs / "b4_docs_json_corpus")) return {};
        directory = std::filesystem::temp_directory_path() / ("halo-vm-b4-" + std::to_string(Clock::now().time_since_epoch().count()));
        if (!std::filesystem::create_directory(directory)) throw std::runtime_error("cannot create B4 tar workspace");
        const auto path = directory / "b4.tar";
        // Normalize all tar metadata, including directory/file modes, without
        // modifying the input tree. No wall clock, uid, gid or host names leak.
        const std::string command = "env -u TAR_OPTIONS -u POSIXLY_CORRECT LC_ALL=C TZ=UTC tar --format=ustar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode=0755 -C " +
            quote(inputs.string()) + " -cf " + quote(path.string()) + " b4_docs_json_corpus";
        std::printf("B4_TAR_COMMAND %s\n", command.c_str());
        if (std::system(command.c_str()) != 0) throw std::runtime_error("deterministic B4 tar creation failed");
        return path;
    }
};

void compare(const halo::vm::Program& program, const std::string& name, const Bytes& raw, bool benchmark = false) {
    const auto start = Clock::now();
    const auto native = halo::cm::encode(raw);
    const auto native_end = Clock::now();
    const auto interpreted = halo::vm::encode(program, raw);
    const auto encode_end = Clock::now();
    require(native == interpreted, name + ": HCM1 byte identity (" + std::to_string(raw.size()) + " -> " + std::to_string(interpreted.size()) + ")");
    const auto decoded = halo::vm::decode(program, interpreted);
    const auto decode_end = Clock::now();
    require(decoded == raw, name + ": VM roundtrip");
    if (name == "versioned JSON") require(interpreted.size() == 639 && fnv1a(interpreted) == 0x85a2abdadc204208ULL, "frozen HCM1 golden size/hash");
    if (benchmark) {
        const auto native_decoded = halo::cm::decode(native);
        const auto native_decode_end = Clock::now();
        require(native_decoded == raw, "B4 native roundtrip");
        const auto rate = [&](auto a, auto b) { return raw.size() / 1000000.0 / std::chrono::duration<double>(b - a).count(); };
        std::printf("B4_BYTES %zu B4_FNV1A %016llx\n", raw.size(), static_cast<unsigned long long>(fnv1a(raw)));
        std::printf("MB_PER_SECOND native_encode=%.6f vm_encode=%.6f native_decode=%.6f vm_decode=%.6f\n",
            rate(start, native_end), rate(native_end, encode_end), rate(decode_end, native_decode_end), rate(encode_end, decode_end));
        const auto bounds = halo::vm::verify(program, raw.size());
        std::printf("B4_BOUNDS memory_bytes=%llu work_per_byte=%llu initialization_work=%llu\n",
            static_cast<unsigned long long>(bounds.memory_bytes), static_cast<unsigned long long>(bounds.work_per_byte),
            static_cast<unsigned long long>(bounds.initialization_work));
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto original = halo::vm::hcm1_program();
        const auto bytes = halo::vm::serialize(original);
        const auto program = halo::vm::deserialize(bytes);
        require(program == original, "program serialization roundtrip");
        require(halo::vm::serialize(program) == bytes, "canonical program serialization");
        std::printf("PROGRAM_BYTES %zu PROGRAM_FNV1A %016llx\n", bytes.size(), static_cast<unsigned long long>(fnv1a(bytes)));
        halo::vm::Budgets tiny;
        tiny.memory_bytes = 1024;
        rejects("rejects memory budget before model allocation", [&] { halo::vm::encode(program, Bytes{0}, tiny); });
        rejects("rejects serialized memory budget before model allocation", [&] { halo::vm::deserialize(bytes, tiny); });
        auto bad = program;
        bad.code[3][0].op = static_cast<halo::vm::Op>(255);
        rejects("rejects malformed opcode", [&] { halo::vm::verify(bad, 0); });
        bad = program; bad.code[1].insert(bad.code[1].begin(), {halo::vm::Op::add, 0});
        rejects("rejects stack underflow", [&] { halo::vm::verify(bad, 0); });
        bad = program; bad.code[0].clear();
        rejects("rejects missing initialized hashes", [&] { halo::vm::verify(bad, 0); });
        bad = program; bad.tables[0].fixed_bytes = UINT64_MAX;
        rejects("rejects overflowing state declaration", [&] { halo::vm::verify(bad, 0); });
        auto truncated = bytes; truncated.pop_back();
        rejects("rejects truncated program", [&] { halo::vm::deserialize(truncated); });
        auto trailing = bytes; trailing.push_back(0);
        rejects("rejects trailing program bytes", [&] { halo::vm::deserialize(trailing); });
        tiny = {}; tiny.work_per_byte = 1;
        rejects("rejects work budget", [&] { halo::vm::verify(program, 0, tiny); });
        tiny = {}; tiny.initialization_work = 1;
        rejects("rejects initialization budget", [&] { halo::vm::verify(program, 0, tiny); });
        tiny = {}; tiny.program_bytes = 1;
        rejects("rejects serialized program budget", [&] { halo::vm::deserialize(bytes, tiny); });
        tiny = {}; tiny.output_bytes = 0;
        rejects("rejects output budget", [&] { halo::vm::encode(program, Bytes{0}, tiny); });
        compare(program, "empty", {});
        compare(program, "single zero", {0});
        compare(program, "single ff", {255});
        Bytes every;
        for (int r = 0; r < 16; ++r) for (int b = 0; b < 256; ++b) every.push_back(static_cast<std::uint8_t>(b));
        compare(program, "every byte x16", every);
        compare(program, "100000 zeros", Bytes(100000, 0));
        Bytes noise(65536); std::uint32_t x = 2463534242U;
        for (auto& b : noise) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; b = static_cast<std::uint8_t>(x); }
        compare(program, "64KiB xorshift", noise);
        compare(program, "versioned JSON", versioned_fixture());
        auto custom = program;
        // This is a different serialized model, not an alias to the native model:
        // change an actual context expression while retaining frozen VM semantics.
        custom.code[3][0].argument = static_cast<std::uint64_t>(halo::vm::Feature::hist2);
        const auto fixture = versioned_fixture();
        const auto custom_stream = halo::vm::encode(custom, fixture);
        require(custom_stream != halo::cm::encode(fixture), "program bytecode changes compression model");
        require(halo::vm::decode(halo::vm::deserialize(halo::vm::serialize(custom)), custom_stream) == fixture, "different carried model roundtrip");
        TemporaryTar temporary;
        const auto tar_path = argc > 1 ? std::filesystem::path(argv[1]) : temporary.make();
        if (tar_path.empty()) {
            // Every check above ran and passed; only the B4 identity needs the generated corpus.
            std::printf("SKIP B4 tar: corpus absent; run scripts/autoresearch_setup.sh or pass a B4 tar path\n");
            return 77;
        }
        compare(program, "B4 tar", read_file(tar_path), true);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
