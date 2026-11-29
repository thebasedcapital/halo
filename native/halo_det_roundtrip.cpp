#include "halo_det_codec.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    if (size < 0) throw std::runtime_error("cannot size input: " + path.string());
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!in) throw std::runtime_error("cannot read input: " + path.string());
    return out;
}

void write_file(const fs::path& path, const std::vector<std::uint8_t>& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("cannot write output: " + path.string());
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open text: " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open text output: " + path.string());
    out << text;
    if (!out) throw std::runtime_error("cannot write text output: " + path.string());
}

std::string json_escape(const std::string& s) {
    std::ostringstream out;
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec << std::setfill(' ');
                else out << static_cast<char>(c);
        }
    }
    return out.str();
}

struct Args {
    bool golden = false;
    bool golden_emit = false;
    bool golden_check = false;
    fs::path gguf;
    fs::path input;
    int block = 1024;
};

Args parse_args(int argc, char** argv) {
    Args args;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--golden") {
            args.golden = true;
            args.golden_check = true;
        } else if (a == "--golden=emit") {
            args.golden = true;
            args.golden_emit = true;
        } else if (a == "--golden=check") {
            args.golden = true;
            args.golden_check = true;
        } else {
            positional.push_back(a);
        }
    }
    if (positional.size() != 3) {
        throw std::runtime_error("usage: halo_det_roundtrip [--golden[=emit|check]] <gguf> <input-file> <block-size>");
    }
    args.gguf = positional[0];
    args.input = positional[1];
    args.block = std::stoi(positional[2]);
    if (args.block <= 0) throw std::runtime_error("block size must be positive");
    return args;
}

}  // namespace

int main(int argc, char** argv) try {
    const Args args = parse_args(argc, argv);
    auto raw = read_file(args.input);

    halo::hdet1::DetSession session;
    session.load(args.gguf.string());

    const auto enc0 = std::chrono::steady_clock::now();
    auto blob = halo::hdet1::hln6_encode_bytes(session, raw, args.block);
    const auto enc1 = std::chrono::steady_clock::now();
    auto decoded = halo::hdet1::hln6_decode_bytes(session, blob, args.block);
    const auto dec1 = std::chrono::steady_clock::now();
    if (decoded != raw) throw std::runtime_error("HLN6 roundtrip mismatch");

    const double enc_s = std::chrono::duration<double>(enc1 - enc0).count();
    const double dec_s = std::chrono::duration<double>(dec1 - enc1).count();
    const auto tokens = session.tokenize(std::string(reinterpret_cast<const char*>(raw.data()), raw.size()));
    const double enc_tps = enc_s > 0.0 ? static_cast<double>(tokens.size()) / enc_s : 0.0;
    const double dec_tps = dec_s > 0.0 ? static_cast<double>(tokens.size()) / dec_s : 0.0;
    const std::string blob_sha = halo::hdet1::hln6_blob_sha256(blob);

    bool golden_ok = true;
    const fs::path golden_dir = fs::path("tests") / "hdet1-golden";
    const fs::path golden_blob = golden_dir / "g2-hln6.blob";
    const fs::path golden_sha = golden_dir / "g2-hln6.sha256";
    if (args.golden_emit) {
        write_file(golden_blob, blob);
        write_text(golden_sha, blob_sha + "\n");
    } else if (args.golden_check) {
        const auto expected_blob = read_file(golden_blob);
        const std::string expected_sha = read_text(golden_sha).substr(0, 64);
        golden_ok = expected_blob == blob && expected_sha == blob_sha && decoded == raw;
        if (!golden_ok) throw std::runtime_error("HLN6 G2/G3 golden check failed");
    }

    std::cout << "{"
              << "\"tool\":\"halo_det_roundtrip\"," 
              << "\"codec\":\"HLN6\"," 
              << "\"det_spec_version\":" << static_cast<int>(halo::hdet1::kHln6DetSpecVersion) << ','
              << "\"model_sha256\":\"" << json_escape(session.model_sha256()) << "\"," 
              << "\"raw_bytes\":" << raw.size() << ','
              << "\"blob_bytes\":" << blob.size() << ','
              << "\"token_count\":" << tokens.size() << ','
              << "\"block_size\":" << args.block << ','
              << "\"encode_seconds\":" << std::setprecision(9) << enc_s << ','
              << "\"decode_seconds\":" << std::setprecision(9) << dec_s << ','
              << "\"encode_tokens_per_second\":" << std::setprecision(9) << enc_tps << ','
              << "\"decode_tokens_per_second\":" << std::setprecision(9) << dec_tps << ','
              << "\"blob_sha256\":\"" << blob_sha << "\"," 
              << "\"roundtrip_ok\":true";
    if (args.golden) std::cout << ",\"golden_ok\":" << (golden_ok ? "true" : "false");
    std::cout << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "halo_det_roundtrip: " << e.what() << "\n";
    return 1;
}
