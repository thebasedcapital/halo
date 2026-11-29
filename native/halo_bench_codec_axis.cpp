#include "halo_container.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include "halo_crypto.hpp"
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "halo_zlib.hpp"

namespace fs = std::filesystem;

namespace {

struct Entry {
    std::string codec;
    std::uint64_t compressed_bytes = 0;
    double bits_per_byte = 0.0;
    double ratio = 0.0;
    double enc_s = 0.0;
    double dec_s = 0.0;
    bool roundtrip_ok = false;
    std::string note;
};

std::string shell_quote(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) out += (c == '\'') ? "'\\''" : std::string(1, c);
    out += "'";
    return out;
}

bool on_path(const std::string& exe) {
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (fs::exists(fs::path(dir) / exe)) return true;
    }
    return false;
}

void run_shell(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
}

std::vector<unsigned char> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& path, const std::vector<unsigned char>& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
}

std::string sha256_hex(const std::vector<unsigned char>& data) {
    const auto digest = halo::crypto::sha256(data);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

Entry make_entry(const std::string& codec, std::size_t raw_size, std::uint64_t comp_size, double enc_s, double dec_s, bool ok, const std::string& note) {
    return {codec, comp_size, 8.0 * static_cast<double>(comp_size) / static_cast<double>(raw_size), static_cast<double>(raw_size) / static_cast<double>(comp_size), enc_s, dec_s, ok, note};
}

Entry bench_deflate(const std::vector<unsigned char>& raw) {
    const auto start = std::chrono::steady_clock::now();
    const auto comp = halo::zlib_encode(raw, 9);
    const auto mid = std::chrono::steady_clock::now();
    const auto back = halo::zlib_decode(comp, raw.size());
    const auto end = std::chrono::steady_clock::now();
    return make_entry("deflate", raw.size(), comp.size(), std::chrono::duration<double>(mid - start).count(), std::chrono::duration<double>(end - mid).count(), back == raw, "HALO native deflate level 9");
}

Entry bench_pipe(const std::vector<unsigned char>& raw, const std::string& name, const std::string& comp_cmd, const std::string& dec_cmd, const std::string& suffix, const std::string& note) {
    const fs::path temp = fs::temp_directory_path() / ("halo-codec-axis-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    const fs::path in = temp / "in";
    const fs::path comp = temp / ("in" + suffix);
    const fs::path back = temp / "back";
    write_bytes(in, raw);
    const auto start = std::chrono::steady_clock::now();
    run_shell(comp_cmd + " < " + shell_quote(in) + " > " + shell_quote(comp));
    const auto mid = std::chrono::steady_clock::now();
    run_shell(dec_cmd + " < " + shell_quote(comp) + " > " + shell_quote(back));
    const auto end = std::chrono::steady_clock::now();
    const auto compressed_size = fs::file_size(comp);
    const bool ok = read_bytes(back) == raw;
    fs::remove_all(temp);
    return make_entry(name, raw.size(), compressed_size, std::chrono::duration<double>(mid - start).count(), std::chrono::duration<double>(end - mid).count(), ok, note);
}

std::string markdown(const halo::json& report) {
    std::ostringstream out;
    out << "# Native HALO Codec-Axis Benchmark\n\n";
    out << "- Date: " << report["date"].get<std::string>() << "\n";
    out << "- Tool: `native/halo_bench_codec_axis.cpp`; Python not imported.\n";
    out << "- Metric of record: **bits/byte**.\n";
    out << "- Scope: classical baselines only. Neural evidence belongs to `halo_det_roundtrip` / HDET1 HLN6 runs.\n\n";
    for (const auto& corpus : report["corpora"]) {
        const auto raw = corpus["raw_bytes"].get<std::uint64_t>();
        out << "## " << corpus["corpus"].get<std::string>() << " - " << raw << " bytes\n\n";
        out << "sha256 `" << corpus["sha256"].get<std::string>() << "`\n\n";
        out << "| codec | compressed B | bits/byte | ratio | enc s | dec s | roundtrip |\n";
        out << "|---|---:|---:|---:|---:|---:|:---:|\n";
        for (const auto& entry : corpus["entries"]) {
            out << "| " << entry["codec"].get<std::string>() << " | " << entry["compressed_bytes"].get<std::uint64_t>() << " | "
                << std::fixed << std::setprecision(4) << entry["bits_per_byte"].get<double>() << " | "
                << std::setprecision(2) << entry["ratio"].get<double>() << "x | "
                << std::setprecision(3) << entry["enc_s"].get<double>() << " | " << entry["dec_s"].get<double>() << " | "
                << (entry["roundtrip_ok"].get<bool>() ? "OK" : "FAILED") << " |\n";
        }
        out << "\n";
    }
    return out.str();
}

std::string today() {
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_r(&now, &tm);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%d");
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        fs::path repo = fs::current_path();
        fs::path out_json = repo / "benchmarks" / "codec-axis.json";
        fs::path out_md = repo / "benchmarks" / "codec-axis.md";
        std::vector<std::string> corpora;
        bool no_llm = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else if (arg == "--no-llm") no_llm = true;
            else if (!arg.empty() && arg[0] == '-') throw std::runtime_error("usage: halo_bench_codec_axis [--repo REPO] [--json OUT.json] [--md OUT.md] [--no-llm] [CORPUS...]");
            else corpora.push_back(arg);
        }
        if (!no_llm) {
            std::cerr << "[bench] native codec-axis is classical-only; use `halo_det_roundtrip` HDET1 HLN6 for neural size-first runs.\n";
        }
        if (corpora.empty()) corpora = {"benchmarks/enwik8_1mb", "v1.md"};

        halo::json corpus_rows = halo::json::array();
        bool failed = false;
        for (const auto& rel : corpora) {
            const auto raw = read_bytes(repo / rel);
            std::cout << "== " << rel << " (" << raw.size() << " bytes)\n";
            std::vector<Entry> entries;
            entries.push_back(bench_deflate(raw));
            if (on_path("zstd")) entries.push_back(bench_pipe(raw, "zstd-19", "zstd -19 -q -c", "zstd -d -q -c", ".zst", "zstd CLI -19"));
            entries.push_back(bench_pipe(raw, "xz", "xz -9 -e -c", "xz -d -c", ".xz", "xz -9 -e"));
            halo::json json_entries = halo::json::array();
            for (const auto& entry : entries) {
                failed = failed || !entry.roundtrip_ok;
                std::cout << "  [" << entry.codec << "] " << entry.compressed_bytes << " B  " << std::fixed << std::setprecision(4) << entry.bits_per_byte << " b/B\n";
                json_entries.push_back({{"codec", entry.codec}, {"compressed_bytes", entry.compressed_bytes}, {"bits_per_byte", std::round(entry.bits_per_byte * 10000.0) / 10000.0}, {"ratio", std::round(entry.ratio * 1000.0) / 1000.0}, {"enc_s", std::round(entry.enc_s * 1000.0) / 1000.0}, {"dec_s", std::round(entry.dec_s * 1000.0) / 1000.0}, {"roundtrip_ok", entry.roundtrip_ok}, {"note", entry.note}});
            }
            corpus_rows.push_back({{"corpus", rel}, {"raw_bytes", raw.size()}, {"sha256", sha256_hex(raw)}, {"entries", json_entries}});
        }

        halo::json report = {{"spec", "HALO_SPEC.md §11.1 codec axis"}, {"date", today()}, {"metric_of_record", "bits_per_byte"}, {"python_used", false}, {"llm", {{"status", "not run by this native classical harness"}, {"native_size_first_tool", "halo_det_roundtrip HDET1 HLN6"}}}, {"corpora", corpus_rows}};
        write_text(out_json, report.dump(2) + "\n");
        write_text(out_md, markdown(report));
        std::cout << "wrote " << out_json << "\n";
        std::cout << "wrote " << out_md << "\n";
        return failed ? 1 : 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_codec_axis: " << exc.what() << "\n";
        return 1;
    }
}
