// Robustness harness for every HALO decoder that reads untrusted bytes.
//
// One binary, many targets: set HALO_FUZZ_TARGET=<name> (see kTargets below).
// Built with -fsanitize=fuzzer it is a libFuzzer target; built with
// -DHALO_FUZZ_STANDALONE it replays files: `halo_fuzz_replay <target> FILE...`
// (used by CTest for regression inputs). Decoders are expected to reject bad
// input with an exception; memory exhaustion, sanitizer reports, aborts and
// timeouts are findings.

#include "halo_cm.hpp"
#include "halo_cm2.hpp"
#include "halo_cm3.hpp"
#include "halo_container_lane.hpp"
#include "halo_core.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_fastq_codec.hpp"
#include "halo_vcf_codec.hpp"
#include "halo_bed_codec.hpp"
#include "halo_bam_codec.hpp"
#include "halo_json.hpp"
#include "halo_lzma.hpp"
#include "halo_mcp.hpp"
#include "halo_mover.hpp"
#include "halo_pgm.hpp"
#include "halo_png_structure.hpp"
#include "halo_vm.hpp"
#include "halo_zlib.hpp"
#include "halo_zstd.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Bytes = std::span<const std::uint8_t>;

// Decoder output budget for every target: big enough for any real HALO unit (solid groups are
// <= 8 MiB), small enough that a declared-size lie shows up as a finding instead of an OOM kill.
constexpr std::size_t kMaxOutput = std::size_t{64} << 20;

constexpr std::string_view kPrime =
    "The quick brown fox jumps over the lazy dog.\n{\"id\": 1, \"name\": \"halo\", \"tags\": [\"a\", \"b\"]}\n";

Bytes prime_bytes() { return {reinterpret_cast<const std::uint8_t*>(kPrime.data()), kPrime.size()}; }

void fuzz_mcp(Bytes data) {
    // A three-file in-memory archive; the fuzzer drives the JSON-RPC stream.
    halo::json metadata = halo::json::object();
    metadata["manifest"]["files"] = halo::json::array({
        {{"path", "a/readme.md"}, {"size", 24}},
        {{"path", "src/main.py"}, {"size", 32}},
        {{"path", "data/blob.bin"}, {"size", 8}},
    });
    const std::vector<std::vector<std::uint8_t>> contents = {
        {'#', ' ', 'H', 'A', 'L', 'O', '\n', 'l', 'i', 'n', 'e', ' ', '2', '\n', 'z', 'e', 'p', 'h', 'y', 'r', 'i', 'n', 'e', '\n'},
        std::vector<std::uint8_t>(32, 'x'),
        {0, 1, 2, 3, 0xff, 0xfe, 0, 7},
    };
    halo::mcp::ArchiveBackend backend;
    backend.path = "/dev/null";
    backend.metadata = metadata;
    backend.read_file = [&](std::size_t index, std::optional<std::uint64_t>) { return contents.at(index); };
    backend.decode_unit = [](std::size_t) { return halo::json{{"codec", "raw"}, {"unit_raw_bytes", 32}, {"shared_with_files", 0}}; };
    backend.bytes_decoded = [] { return std::uint64_t{0}; };
    backend.verify = [](std::optional<std::uint64_t>) { return halo::json{{"ok", true}, {"errors", halo::json::array()}}; };
    backend.codec_name = [](int) { return std::string("raw"); };
    std::istringstream in(std::string(reinterpret_cast<const char*>(data.data()), data.size()));
    halo::mcp::serve(in, [](const std::string&) {}, backend);
}

void fuzz_replay(Bytes data) {
    // Layout: u16 little-endian inflated length, inflated bytes, recipe bytes.
    if (data.size() < 2) return;
    const std::size_t n = std::min<std::size_t>(data.size() - 2, data[0] | (std::size_t{data[1]} << 8));
    halo::deflate_replay::reconstruct(data.subspan(2, n), data.subspan(2 + n), kMaxOutput);
}

void fuzz_vm(Bytes data) {
    halo::vm::Budgets budgets;
    budgets.memory_bytes = std::uint64_t{512} << 20;
    budgets.output_bytes = kMaxOutput;
    try {
        const auto program = halo::vm::deserialize(data, budgets);
        halo::vm::verify(program, 1 << 16, budgets);
    } catch (const std::runtime_error&) {
    }
    halo::vm::decode_archive(data, budgets);
}

void fuzz_json(Bytes data) {
    const std::string_view text(reinterpret_cast<const char*>(data.data()), data.size());
    const auto value = halo::json::parse(text, nullptr, false);
    if (value.is_discarded()) return;
    // Anything that parses must serialize and re-parse to the same value.
    const auto again = halo::json::parse(value.dump(), nullptr, false);
    if (again != value) std::abort();
}

struct Target {
    std::string_view name;
    void (*run)(Bytes);
};

const Target kTargets[] = {
    {"cm", [](Bytes d) { halo::cm::decode(d); }},
    {"cm-primed", [](Bytes d) { halo::cm::decode_primed(d, prime_bytes()); }},
    {"cm2", [](Bytes d) { halo::cm2::decode(d); }},
    {"cm3", [](Bytes d) { halo::cm3::decode(d); }},
    {"cm3-prior", [](Bytes d) { halo::cm3::decode_prior(d); }},
    {"cm4", [](Bytes d) { halo::cm3::decode_cocob(d); }},
    {"zstd", [](Bytes d) {
         halo::zstd::DecodeOptions options;
         options.max_output = kMaxOutput;
         options.max_window = kMaxOutput;
         halo::zstd::decompress(d, options);
     }},
    {"lzma", [](Bytes d) {
         halo::lzma::Limits limits;
         limits.output_bytes = kMaxOutput;
         limits.dictionary_bytes = kMaxOutput;
         limits.blocks = 4096;
         halo::lzma::decode(d, limits);
     }},
    {"inflate", [](Bytes d) { halo::deflate_replay::inflate(d, kMaxOutput); }},
    {"replay", fuzz_replay},
    {"zlib", [](Bytes d) { halo::zlib_decode(d, kMaxOutput); }},
    {"container", [](Bytes d) { halo::container_lane::decode(d); }},
    {"container-hct1", [](Bytes d) { halo::container_lane::replay(d); }},
    {"png", [](Bytes d) { halo::png_structure::decode(d); }},
    {"vm", fuzz_vm},
    {"json", fuzz_json},
    {"mcp", fuzz_mcp},
    {"mover", [](Bytes d) { (void)halo::mover::decode_section(d); }},
    {"hfq1", [](Bytes d) { (void)halo::bio::decode_payload(d); }},
    {"hvc1", [](Bytes d) { (void)halo::vcf::decode_payload(d); }},
    {"hbg1", [](Bytes d) { (void)halo::bed::decode_payload(d); }},
    {"hbm1", [](Bytes d) { (void)halo::bam::decode_payload(d); }},
    {"lavector", [](Bytes d) { (void)halo::pgm::LaVector::deserialize(d); }},
    {"binary-fuse", [](Bytes d) { (void)halo::BinaryFuse8::deserialize(d); }},
};

const Target& selected_target(const char* name) {
    for (const auto& target : kTargets) {
        if (name != nullptr && target.name == name) return target;
    }
    std::fprintf(stderr, "set HALO_FUZZ_TARGET to one of:");
    for (const auto& target : kTargets) std::fprintf(stderr, " %.*s", static_cast<int>(target.name.size()), target.name.data());
    std::fprintf(stderr, "\n");
    std::exit(2);
}

void run_one(const Target& target, Bytes data) {
    try {
        target.run(data);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "FINDING: allocation failure (unbounded size from input)\n");
        std::abort();
    } catch (const std::length_error&) {
        std::fprintf(stderr, "FINDING: length_error (unbounded size from input)\n");
        std::abort();
    } catch (const std::exception&) {
        // Rejecting malformed input is the expected outcome.
    }
}

}  // namespace

#ifdef HALO_FUZZ_STANDALONE
int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s TARGET FILE...\n", argv[0]);
        return 2;
    }
    const auto& target = selected_target(argv[1]);
    for (int i = 2; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "cannot open %s\n", argv[i]);
            return 2;
        }
        const std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        run_one(target, data);
        std::printf("ok %s %s\n", argv[1], argv[i]);
    }
    return 0;
}
#else
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    static const Target& target = selected_target(std::getenv("HALO_FUZZ_TARGET"));
    run_one(target, Bytes(data, size));
    return 0;
}
#endif
