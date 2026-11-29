// Native smoke runner for build/halo_weight.
//
// Build:
//   g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic native/halo_weight_smoke_runner.cpp -o build/halo_weight_smoke_runner
//
// Example:
//   build/halo_weight_smoke_runner --format json

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct CaseSpec {
    std::string name;
    fs::path source;
    std::string codec;
    fs::path archive_name;
    bool optional_if_missing = false;
    bool is_df11_bench = false;
    bool require_bf16_shrink25 = false;
    std::uint64_t param_count = 0;
};

struct CommandResult {
    int exit_code = -1;
    double elapsed_ms = 0.0;
};

struct CaseResult {
    CaseSpec spec;
    std::uintmax_t raw_bytes = 0;
    std::uintmax_t archive_bytes = 0;
    std::uintmax_t hsn2_payload_bytes = 0;
    std::uintmax_t zstd19_bytes = 0;
    double ratio_vs_raw = 0.0;
    double bits_per_param = 0.0;
    double shrinkage_pct = 0.0;
    std::string payload_magic;
    CommandResult pack;
    CommandResult verify;
    CommandResult unpack;
    bool exact_cmp = false;
    bool df11_checks_ok = true;
    fs::path archive;
    fs::path unpacked;
};

std::string json_escape(std::string_view value) {
    std::ostringstream out;
    for (const char ch : value) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(static_cast<unsigned char>(ch))
                        << std::dec << std::setfill(' ');
                } else {
                    out << ch;
                }
        }
    }
    return out.str();
}

[[noreturn]] void die_errno(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

CommandResult run_child(const std::vector<std::string>& args, bool use_path = false) {
    if (args.empty()) throw std::runtime_error("empty child command");

    const auto start = std::chrono::steady_clock::now();
    const pid_t pid = fork();
    if (pid < 0) die_errno("fork failed");

    if (pid == 0) {
        const int dev_null = open("/dev/null", O_WRONLY);
        if (dev_null >= 0) {
            dup2(dev_null, STDOUT_FILENO);
            dup2(dev_null, STDERR_FILENO);
            close(dev_null);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        if (use_path) {
            execvp(argv[0], argv.data());
        } else {
            execv(argv[0], argv.data());
        }
        std::cerr << "exec failed for " << args[0] << ": " << std::strerror(errno) << "\n";
        _exit(127);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        die_errno("waitpid failed");
    }
    const auto end = std::chrono::steady_clock::now();

    CommandResult result;
    result.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    } else {
        result.exit_code = 1;
    }
    return result;
}

bool files_equal(const fs::path& left_path, const fs::path& right_path) {
    if (fs::file_size(left_path) != fs::file_size(right_path)) return false;

    std::ifstream left(left_path, std::ios::binary);
    std::ifstream right(right_path, std::ios::binary);
    if (!left || !right) throw std::runtime_error("could not open files for byte compare");

    constexpr std::size_t kBufferSize = 1024 * 1024;
    std::vector<char> left_buf(kBufferSize);
    std::vector<char> right_buf(kBufferSize);
    while (left && right) {
        left.read(left_buf.data(), static_cast<std::streamsize>(left_buf.size()));
        right.read(right_buf.data(), static_cast<std::streamsize>(right_buf.size()));
        if (left.gcount() != right.gcount()) return false;
        if (!std::equal(left_buf.begin(), left_buf.begin() + left.gcount(), right_buf.begin())) return false;
    }
    return left.eof() && right.eof();
}

void inspect_halo_weight_archive(const fs::path& archive, std::string& payload_magic, std::uintmax_t& payload_bytes) {
    std::ifstream in(archive, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive for header inspection: " + archive.string());
    auto read_exact = [&](void* dst, std::size_t n) {
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (in.gcount() != static_cast<std::streamsize>(n)) throw std::runtime_error("truncated HALOWGT1 header");
    };
    auto read_u16 = [&]() {
        std::array<std::uint8_t, 2> b{};
        read_exact(b.data(), b.size());
        return static_cast<std::uint16_t>(b[0] | (static_cast<std::uint16_t>(b[1]) << 8));
    };
    auto read_u64 = [&]() {
        std::array<std::uint8_t, 8> b{};
        read_exact(b.data(), b.size());
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(b[static_cast<std::size_t>(i)]) << (8 * i);
        return v;
    };
    std::array<char, 8> magic{};
    read_exact(magic.data(), magic.size());
    if (std::string_view(magic.data(), magic.size()) != "HALOWGT1") return;
    const std::uint16_t codec_len = read_u16();
    in.seekg(codec_len, std::ios::cur);
    const std::uint16_t name_len = read_u16();
    in.seekg(name_len, std::ios::cur);
    (void)read_u64();  // raw_size
    payload_bytes = read_u64();
    in.seekg(32, std::ios::cur);  // sha256
    if (payload_bytes >= 4u) {
        std::array<char, 4> pm{};
        read_exact(pm.data(), pm.size());
        payload_magic.assign(pm.data(), pm.size());
    }
}

// ---------------------------------------------------------------------------
// Deterministic synthetic DFloat11 BF16 / F16 / F32 safetensors generator
// (100% pure integer bit synthesis, zero floating-point math)
// ---------------------------------------------------------------------------

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};

// Realistic trained-LLM half-normal exponent distribution (~2.7 bits entropy).
std::uint8_t sample_llm_exp_u8(std::uint64_t r, std::uint8_t mode_exp) {
    const std::uint32_t p = static_cast<std::uint32_t>(r & 0x3ffu);  // 0..1023
    if (p < 287u) return mode_exp;                                    // ~28.0%
    if (p < 533u) return static_cast<std::uint8_t>(mode_exp - 1u);    // ~24.0%
    if (p < 717u) return static_cast<std::uint8_t>(mode_exp + 1u);    // ~18.0%
    if (p < 840u) return static_cast<std::uint8_t>(mode_exp - 2u);    // ~12.0%
    if (p < 901u) return static_cast<std::uint8_t>(mode_exp - 3u);    //  ~6.0%
    if (p < 952u) return static_cast<std::uint8_t>(mode_exp + 2u);    //  ~5.0%
    if (p < 983u) return static_cast<std::uint8_t>(mode_exp - 4u);    //  ~3.0%
    if (p < 998u) return static_cast<std::uint8_t>(mode_exp - 5u);    //  ~1.5%
    if (p < 1007u) return static_cast<std::uint8_t>(mode_exp - 6u);   //  ~0.9%
    if (p < 1013u) return static_cast<std::uint8_t>(mode_exp + 3u);   //  ~0.6%
    if (p < 1018u) return static_cast<std::uint8_t>(mode_exp - 7u);   //  ~0.5%
    if (p < 1022u) return static_cast<std::uint8_t>(mode_exp - 8u);   //  ~0.4%
    return 0u;                                                        //  ~0.2% zero/subnormal
}

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffu));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors(const fs::path& path, const std::vector<SynthTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\",\"generator\":\"halo_df11_smoke\"}";
    std::uint64_t offset = 0;
    for (const auto& t : tensors) {
        const std::uint64_t end = offset + t.bytes.size();
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            if (i != 0) hdr << ',';
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << offset << ',' << end << "]}";
        offset = end;
    }
    hdr << "}";
    const std::string header_str = hdr.str();

    std::vector<std::uint8_t> file_bytes;
    file_bytes.reserve(8u + header_str.size() + static_cast<std::size_t>(offset));
    append_u64_le(file_bytes, header_str.size());
    file_bytes.insert(file_bytes.end(), header_str.begin(), header_str.end());
    for (const auto& t : tensors) file_bytes.insert(file_bytes.end(), t.bytes.begin(), t.bytes.end());

    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write synthetic safetensors: " + path.string());
    out.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
}

std::vector<std::uint8_t> make_bf16_weights(std::size_t count, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(count * 2u);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t r = rng.next();
        const std::uint16_t sign = static_cast<std::uint16_t>((r >> 63) & 1u);
        const std::uint16_t exp = sample_llm_exp_u8(r, 121u);
        const std::uint16_t mant = static_cast<std::uint16_t>((r >> 16) & 0x7fu);
        const std::uint16_t bits = static_cast<std::uint16_t>((sign << 15) | (exp << 7) | mant);
        append_u16_le(out, bits);
    }
    return out;
}

std::vector<std::uint8_t> make_bf16_edge_cases() {
    const std::array<std::uint16_t, 16> patterns = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // min +subnormal
        0x007fu,  // max +subnormal
        0x8001u,  // min -subnormal
        0x807fu,  // max -subnormal
        0x0080u,  // min +normal
        0x3f80u,  // +1.0
        0xbf80u,  // -1.0
        0x7f7fu,  // max finite
        0x7f80u,  // +Inf
        0xff80u,  // -Inf
        0x7f81u,  // +sNaN
        0x7fc0u,  // +qNaN
        0x7fffu,  // +NaN custom payload
        0xffffu,  // -NaN custom payload
    };
    std::vector<std::uint8_t> out;
    out.reserve(patterns.size() * 2u);
    for (const std::uint16_t bits : patterns) append_u16_le(out, bits);
    return out;
}

std::vector<std::uint8_t> make_f16_weights(std::size_t count, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(count * 2u);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t r = rng.next();
        const std::uint16_t sign = static_cast<std::uint16_t>((r >> 63) & 1u);
        const std::uint16_t exp = static_cast<std::uint16_t>(sample_llm_exp_u8(r, 9u) & 0x1fu);
        const std::uint16_t mant = static_cast<std::uint16_t>((r >> 16) & 0x3ffu);
        const std::uint16_t bits = static_cast<std::uint16_t>((sign << 15) | (exp << 10) | mant);
        append_u16_le(out, bits);
    }
    return out;
}

std::vector<std::uint8_t> make_f16_edge_cases() {
    const std::array<std::uint16_t, 17> patterns = {
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // min +subnormal
        0x03ffu,  // max +subnormal
        0x8001u,  // min -subnormal
        0x83ffu,  // max -subnormal
        0x0400u,  // min +normal
        0x3c00u,  // +1.0
        0xbc00u,  // -1.0
        0x7bffu,  // max finite
        0x7c00u,  // +Inf
        0xfc00u,  // -Inf
        0x7c01u,  // +sNaN
        0x7e00u,  // +qNaN
        0x7fffu,  // +NaN custom payload
        0xfc01u,  // -sNaN
        0xffffu,  // -NaN custom payload (odd count 17 stresses 3-bit packing remainder!)
    };
    std::vector<std::uint8_t> out;
    out.reserve(patterns.size() * 2u);
    for (const std::uint16_t bits : patterns) append_u16_le(out, bits);
    return out;
}

std::vector<std::uint8_t> make_f32_weights(std::size_t count, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(count * 4u);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t r = rng.next();
        const std::uint32_t sign = static_cast<std::uint32_t>((r >> 63) & 1u);
        const std::uint32_t exp = sample_llm_exp_u8(r, 121u);
        const std::uint32_t mant = static_cast<std::uint32_t>((r >> 16) & 0x7fffffu);
        const std::uint32_t bits = (sign << 31) | (exp << 23) | mant;
        append_u32_le(out, bits);
    }
    return out;
}

std::vector<std::uint8_t> make_f32_edge_cases() {
    const std::array<std::uint32_t, 16> patterns = {
        0x00000000u,  // +0.0
        0x80000000u,  // -0.0
        0x00000001u,  // min +subnormal
        0x007fffffu,  // max +subnormal
        0x80000001u,  // min -subnormal
        0x807fffffu,  // max -subnormal
        0x00800000u,  // min +normal
        0x3f800000u,  // +1.0
        0xbf800000u,  // -1.0
        0x7f7fffffu,  // max finite
        0x7f800000u,  // +Inf
        0xff800000u,  // -Inf
        0x7f800001u,  // +sNaN
        0x7fc01234u,  // +qNaN custom payload
        0x7fffffffu,  // +NaN all-ones payload
        0xffffffffu,  // -NaN all-ones payload
    };
    std::vector<std::uint8_t> out;
    out.reserve(patterns.size() * 4u);
    for (const std::uint32_t bits : patterns) append_u32_le(out, bits);
    return out;
}

std::vector<CaseSpec> build_cases(const fs::path& out_root) {
    const fs::path synth_dir = out_root / "synthetic";
    const fs::path bf16_path = synth_dir / "df11_bf16_llm.safetensors";
    const fs::path mixed_path = synth_dir / "df11_mixed_bf16_f16_f32.safetensors";

    // Case 1: Realistic BF16 trained-LLM weights + edge-case NaN/Inf/subnormal/-0 bit patterns.
    {
        constexpr std::size_t kBf16Count = 262144u;  // 512 KiB of BF16 weights
        std::vector<SynthTensor> tensors;
        tensors.push_back({"model.layers.0.mlp.gate_proj.weight", "BF16", {256u, 1024u}, make_bf16_weights(kBf16Count, 0xDF11BF160001ull)});
        tensors.push_back({"edge.bf16_special", "BF16", {16u}, make_bf16_edge_cases()});
        write_safetensors(bf16_path, tensors);
    }

    // Case 2: Mixed BF16 + FP16 (including odd-length 3-bit packing) + FP32 + all special patterns.
    {
        constexpr std::size_t kBf16Count = 65536u;
        constexpr std::size_t kF16Count = 65665u;  // odd element count to exercise 3-bit packing remainder
        constexpr std::size_t kF32Count = 32768u;
        std::vector<SynthTensor> tensors;
        tensors.push_back({"layer0.bf16.weight", "BF16", {128u, 512u}, make_bf16_weights(kBf16Count, 0xDF110002ull)});
        tensors.push_back({"layer0.bf16.edge", "BF16", {16u}, make_bf16_edge_cases()});
        tensors.push_back({"layer1.f16.weight", "F16", {kF16Count}, make_f16_weights(kF16Count, 0xDF110003ull)});
        tensors.push_back({"layer1.f16.edge", "F16", {17u}, make_f16_edge_cases()});
        tensors.push_back({"layer2.f32.weight", "F32", {64u, 512u}, make_f32_weights(kF32Count, 0xDF110004ull)});
        tensors.push_back({"layer2.f32.edge", "F32", {16u}, make_f32_edge_cases()});
        write_safetensors(mixed_path, tensors);
    }

    return {
        {
            "safetensors_lora",
            "benchmarks/corpora/real-safetensors-lora/whisper-tiny-lora-1110-adapter_model.safetensors",
            "safetensors-weight",
            "adapter.halo",
            false,
            false,
            false,
            0u,
        },
        {
            "gguf_smollm2",
            "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "gguf-weight",
            "model.halo",
            true,
            false,
            false,
            0u,
        },
        {
            "df11_bf16_llm",
            bf16_path,
            "safetensors-weight",
            "df11_bf16.halo",
            false,
            true,
            true,
            262144u + 16u,
        },
        {
            "df11_mixed_bf16_f16_f32",
            mixed_path,
            "safetensors-weight",
            "df11_mixed.halo",
            false,
            true,
            false,
            65536u + 16u + 65665u + 17u + 32768u + 16u,
        },
    };
}

std::uintmax_t measure_raw_zstd19(const fs::path& source, const fs::path& zst_out) {
    const std::string zstd_bin = fs::exists("/usr/bin/zstd") ? "/usr/bin/zstd" : "zstd";
    const bool use_path = !fs::exists("/usr/bin/zstd");
    const auto res = run_child({zstd_bin, "-19", "-f", "-q", source.string(), "-o", zst_out.string()}, use_path);
    if (res.exit_code != 0 || !fs::exists(zst_out)) {
        throw std::runtime_error("zstd -19 baseline failed with exit " + std::to_string(res.exit_code));
    }
    return fs::file_size(zst_out);
}

CaseResult run_case(const CaseSpec& spec, const fs::path& binary, const fs::path& out_root) {
    if (!fs::exists(spec.source)) throw std::runtime_error("missing source: " + spec.source.string());
    if (!fs::exists(binary)) throw std::runtime_error("missing halo_weight binary: " + binary.string());

    const fs::path case_dir = out_root / spec.name;
    const fs::path archive = case_dir / spec.archive_name;
    const fs::path unpack_dir = case_dir / "out";
    fs::remove_all(case_dir);
    fs::create_directories(unpack_dir);

    CaseResult result;
    result.spec = spec;
    result.raw_bytes = fs::file_size(spec.source);
    result.archive = archive;

    result.pack = run_child({binary.string(), "pack", spec.source.string(), archive.string(), "--codec", spec.codec});
    if (result.pack.exit_code != 0) {
        result.df11_checks_ok = !spec.is_df11_bench;
        return result;
    }

    result.archive_bytes = fs::file_size(archive);
    if (result.raw_bytes != 0) {
        result.ratio_vs_raw = static_cast<double>(result.raw_bytes) / static_cast<double>(result.archive_bytes);
        result.shrinkage_pct = 100.0 * (1.0 - static_cast<double>(result.archive_bytes) / static_cast<double>(result.raw_bytes));
    }
    inspect_halo_weight_archive(archive, result.payload_magic, result.hsn2_payload_bytes);
    if (spec.param_count != 0) {
        const std::uintmax_t coded = (result.hsn2_payload_bytes != 0) ? result.hsn2_payload_bytes : result.archive_bytes;
        result.bits_per_param = (static_cast<double>(coded) * 8.0) / static_cast<double>(spec.param_count);
    }

    result.verify = run_child({binary.string(), "verify", archive.string()});
    if (result.verify.exit_code != 0) {
        result.df11_checks_ok = !spec.is_df11_bench;
        return result;
    }

    result.unpack = run_child({binary.string(), "unpack", archive.string(), unpack_dir.string()});
    if (result.unpack.exit_code != 0) {
        result.df11_checks_ok = !spec.is_df11_bench;
        return result;
    }

    result.unpacked = unpack_dir / spec.source.filename();
    result.exact_cmp = files_equal(spec.source, result.unpacked);

    if (spec.is_df11_bench) {
        result.zstd19_bytes = measure_raw_zstd19(spec.source, case_dir / "baseline.zst");
        const bool is_hsn2 = (result.payload_magic == "HSN2");
        const bool beats_zstd19 = (result.archive_bytes < result.zstd19_bytes);
        const bool meets_shrink25 = (!spec.require_bf16_shrink25) || (result.archive_bytes * 4u <= result.raw_bytes * 3u);
        result.df11_checks_ok = is_hsn2 && beats_zstd19 && meets_shrink25;
    }

    return result;
}

bool case_passed(const CaseResult& result) {
    return result.pack.exit_code == 0
           && result.verify.exit_code == 0
           && result.unpack.exit_code == 0
           && result.exact_cmp
           && result.df11_checks_ok;
}

void print_json(const std::vector<CaseResult>& results, const fs::path& binary, const fs::path& out_root) {
    const bool all_ok = std::all_of(results.begin(), results.end(), case_passed);

    std::cout << "{\n";
    std::cout << "  \"runner\": \"native/halo_weight_smoke_runner.cpp\",\n";
    std::cout << "  \"binary\": \"" << json_escape(binary.string()) << "\",\n";
    std::cout << "  \"out_dir\": \"" << json_escape(out_root.string()) << "\",\n";
    std::cout << "  \"python_used\": false,\n";
    std::cout << "  \"shell_used\": false,\n";
    std::cout << "  \"all_ok\": " << (all_ok ? "true" : "false") << ",\n";
    std::cout << "  \"results\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        std::cout << "    {\n";
        std::cout << "      \"name\": \"" << json_escape(result.spec.name) << "\",\n";
        std::cout << "      \"file\": \"" << json_escape(result.spec.source.filename().string()) << "\",\n";
        std::cout << "      \"source\": \"" << json_escape(result.spec.source.string()) << "\",\n";
        std::cout << "      \"codec\": \"" << json_escape(result.spec.codec) << "\",\n";
        std::cout << "      \"payload_magic\": \"" << json_escape(result.payload_magic) << "\",\n";
        std::cout << "      \"raw_bytes\": " << result.raw_bytes << ",\n";
        std::cout << "      \"archive_bytes\": " << result.archive_bytes << ",\n";
        std::cout << "      \"hsn2_payload_bytes\": " << result.hsn2_payload_bytes << ",\n";
        if (result.spec.is_df11_bench) {
            std::cout << "      \"zstd19_bytes\": " << result.zstd19_bytes << ",\n";
            std::cout << "      \"bits_per_param\": " << std::fixed << std::setprecision(4) << result.bits_per_param << ",\n";
            std::cout << "      \"shrinkage_pct\": " << std::fixed << std::setprecision(2) << result.shrinkage_pct << ",\n";
            std::cout << "      \"df11_checks_ok\": " << (result.df11_checks_ok ? "true" : "false") << ",\n";
        }
        std::cout << "      \"ratio_vs_raw\": " << std::fixed << std::setprecision(6) << result.ratio_vs_raw << ",\n";
        std::cout << "      \"pack_ms\": " << std::fixed << std::setprecision(3) << result.pack.elapsed_ms << ",\n";
        std::cout << "      \"verify_ms\": " << std::fixed << std::setprecision(3) << result.verify.elapsed_ms << ",\n";
        std::cout << "      \"unpack_ms\": " << std::fixed << std::setprecision(3) << result.unpack.elapsed_ms << ",\n";
        std::cout << "      \"pack_exit\": " << result.pack.exit_code << ",\n";
        std::cout << "      \"verify_exit\": " << result.verify.exit_code << ",\n";
        std::cout << "      \"unpack_exit\": " << result.unpack.exit_code << ",\n";
        std::cout << "      \"exact_cmp\": " << (result.exact_cmp ? "true" : "false") << "\n";
        std::cout << "    }" << (i + 1 == results.size() ? "\n" : ",\n");
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
}

void print_table(const std::vector<CaseResult>& results) {
    std::cout << "file\tcodec\tmagic\traw_bytes\tzstd19_bytes\tarchive_bytes\tbits/param\tshrink%\tratio_vs_raw\tpack_ms\tverify_ms\tunpack_ms\tverify\texact\tdf11\n";
    for (const auto& result : results) {
        std::cout << result.spec.source.filename().string() << '\t'
                  << result.spec.codec << '\t'
                  << result.payload_magic << '\t'
                  << result.raw_bytes << '\t'
                  << result.zstd19_bytes << '\t'
                  << result.archive_bytes << '\t'
                  << std::fixed << std::setprecision(3) << result.bits_per_param << '\t'
                  << std::fixed << std::setprecision(2) << result.shrinkage_pct << '\t'
                  << std::fixed << std::setprecision(6) << result.ratio_vs_raw << '\t'
                  << std::fixed << std::setprecision(3) << result.pack.elapsed_ms << '\t'
                  << std::fixed << std::setprecision(3) << result.verify.elapsed_ms << '\t'
                  << std::fixed << std::setprecision(3) << result.unpack.elapsed_ms << '\t'
                  << (result.verify.exit_code == 0 ? "OK" : "FAIL") << '\t'
                  << (result.exact_cmp ? "cmp OK" : "cmp FAIL") << '\t'
                  << (result.df11_checks_ok ? "OK" : "FAIL") << '\n';
    }
}

void usage() {
    std::cerr << "usage: halo_weight_smoke_runner [--binary build/halo_weight]"
              << " [--out-dir build/native-weight-cli-smoke-runner]"
              << " [--format json|table]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        fs::path binary = "build/halo_weight";
        fs::path out_root = "build/native-weight-cli-smoke-runner";
        std::string format = "json";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto need_value = [&](std::string_view flag) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + std::string(flag));
                return argv[++i];
            };
            if (arg == "--binary") {
                binary = need_value("--binary");
            } else if (arg == "--out-dir") {
                out_root = need_value("--out-dir");
            } else if (arg == "--format") {
                format = need_value("--format");
                if (format != "json" && format != "table") throw std::runtime_error("format must be json or table");
            } else if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        std::vector<CaseResult> results;
        for (const auto& spec : build_cases(out_root)) {
            if (spec.optional_if_missing && !fs::exists(spec.source)) continue;
            results.push_back(run_case(spec, binary, out_root));
        }

        if (format == "json") {
            print_json(results, binary, out_root);
        } else {
            print_table(results);
        }

        return std::all_of(results.begin(), results.end(), case_passed) ? 0 : 1;
    } catch (const std::exception& exc) {
        std::cerr << "halo_weight_smoke_runner: " << exc.what() << "\n";
        return 1;
    }
}
