#include "halo_container.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <ctime>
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

struct Result {
    std::string method;
    std::uint64_t bytes = 0;
    double encode_s = 0.0;
    double decode_s = 0.0;
    bool verify = false;
    std::string skipped;
};

std::string shell_quote(const fs::path& path) {
    std::string out = "'";
    for (const char c : path.string()) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string shell_quote_text(const std::string& text) {
    std::string out = "'";
    for (const char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

void run_shell(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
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

std::string find_7z() {
    for (const std::string exe : {"7z", "7zz", "7za"}) {
        if (on_path(exe)) return exe;
    }
    return {};
}

bool same_file(const fs::path& a, const fs::path& b) {
    if (!fs::exists(a) || !fs::exists(b) || fs::file_size(a) != fs::file_size(b)) return false;
    std::ifstream ia(a, std::ios::binary);
    std::ifstream ib(b, std::ios::binary);
    std::array<char, 65536> ba{};
    std::array<char, 65536> bb{};
    while (ia && ib) {
        ia.read(ba.data(), static_cast<std::streamsize>(ba.size()));
        ib.read(bb.data(), static_cast<std::streamsize>(bb.size()));
        if (ia.gcount() != ib.gcount()) return false;
        if (!std::equal(ba.begin(), ba.begin() + ia.gcount(), bb.begin())) return false;
    }
    return true;
}

template <typename Fn>
Result timed(const std::string& method, Fn&& fn) {
    const auto start = std::chrono::steady_clock::now();
    Result result = fn();
    result.method = method;
    result.encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

Result raw_result(const fs::path& input) {
    return {"raw", fs::file_size(input), 0.0, 0.0, true, ""};
}

Result bench_copy_compressor(const fs::path& input, const fs::path& work, const std::string& method, const std::string& suffix, const std::string& comp, const std::string& decomp) {
    return timed(method, [&] {
        Result result;
        const fs::path archive = work / ("weight" + suffix);
        run_shell(comp + " < " + shell_quote(input) + " > " + shell_quote(archive));
        const auto enc_done = std::chrono::steady_clock::now();
        const fs::path out = work / ("weight" + suffix + ".out");
        run_shell(decomp + " < " + shell_quote(archive) + " > " + shell_quote(out));
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_file(input, out);
        return result;
    });
}

Result bench_zip(const fs::path& input, const fs::path& work) {
    return timed("zip -9", [&] {
        Result result;
        const fs::path archive = work / "weight.zip";
        run_shell("cd " + shell_quote(input.parent_path()) + " && zip -9 -q -X " + shell_quote(archive) + " " + shell_quote_text(input.filename().string()));
        const auto enc_done = std::chrono::steady_clock::now();
        const fs::path out_dir = work / "zip-out";
        fs::create_directories(out_dir);
        run_shell("unzip -q " + shell_quote(archive) + " -d " + shell_quote(out_dir));
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_file(input, out_dir / input.filename());
        return result;
    });
}

Result bench_7z(const fs::path& input, const fs::path& work) {
    const auto exe = find_7z();
    if (exe.empty()) return {"7z a", 0, 0.0, 0.0, false, "no 7z/7zz/7za binary on PATH"};
    return timed(exe + " a", [&] {
        Result result;
        const fs::path archive = work / "weight.7z";
        run_shell("cd " + shell_quote(input.parent_path()) + " && " + exe + " a " + shell_quote(archive) + " " + shell_quote_text(input.filename().string()) + " >/dev/null");
        const auto enc_done = std::chrono::steady_clock::now();
        const fs::path out_dir = work / "7z-out";
        fs::create_directories(out_dir);
        run_shell(exe + " x " + shell_quote(archive) + " -o" + shell_quote(out_dir) + " >/dev/null");
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_file(input, out_dir / input.filename());
        return result;
    });
}

Result bench_halo(const fs::path& self, const fs::path& input, const fs::path& work, const std::string& codec) {
    return timed("halo_cli pack --codec " + codec, [&] {
        Result result;
        const fs::path halo_cli = fs::absolute(self).parent_path() / "halo_cli";
        const fs::path archive = work / "weight.halo";
        run_shell(shell_quote(halo_cli) + " pack " + shell_quote(input) + " " + shell_quote(archive) + " --codec " + codec + " >/dev/null");
        const auto enc_done = std::chrono::steady_clock::now();
        run_shell(shell_quote(halo_cli) + " verify " + shell_quote(archive) + " >/dev/null");
        const fs::path out_dir = work / "halo-out";
        run_shell(shell_quote(halo_cli) + " unpack " + shell_quote(archive) + " " + shell_quote(out_dir) + " --overwrite >/dev/null");
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_file(input, out_dir / input.filename());
        return result;
    });
}

halo::json result_json(const Result& result, std::uint64_t raw) {
    halo::json out = {
        {"method", result.method},
        {"size", result.skipped.empty() ? halo::json(result.bytes) : halo::json(nullptr)},
        {"ratio", result.skipped.empty() && result.bytes != 0 ? halo::json(static_cast<double>(raw) / static_cast<double>(result.bytes)) : halo::json(nullptr)},
        {"encode_s", result.skipped.empty() ? halo::json(result.encode_s) : halo::json(nullptr)},
        {"decode_s", result.skipped.empty() ? halo::json(result.decode_s) : halo::json(nullptr)},
        {"verify", result.skipped.empty() ? halo::json(result.verify) : halo::json(nullptr)},
    };
    if (!result.skipped.empty()) out["skipped"] = result.skipped;
    return out;
}

std::string markdown_cell(std::string text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        if (c == '|') out += "\\|";
        else out += c;
    }
    return out;
}

std::string render_markdown(const halo::json& report) {
    std::ostringstream out;
    out << "# Native Weight Container Benchmark\n\n";
    out << "Date: " << report["date"].get<std::string>() << ". Built and run by `halo_bench_weight`; Python not imported.\n\n";
    out << "Input: `" << report["input"].get<std::string>() << "` (" << report["raw_bytes"].get<std::uint64_t>() << " bytes), codec `" << report["codec"].get<std::string>() << "`.\n\n";
    out << "| method | bytes | ratio | encode s | decode+verify s | verify |\n";
    out << "|---|---:|---:|---:|---:|:---:|\n";
    for (const auto& row : report["methods"]) {
        if (row.contains("skipped")) {
            out << "| " << markdown_cell(row["method"].get<std::string>()) << " | - | - | - | - | skipped |\n";
            continue;
        }
        out << "| " << markdown_cell(row["method"].get<std::string>()) << " | "
            << row["size"].get<std::uint64_t>() << " | "
            << std::fixed << std::setprecision(2) << row["ratio"].get<double>() << "x | "
            << std::setprecision(4) << row["encode_s"].get<double>() << " | "
            << row["decode_s"].get<double>() << " | "
            << (row["verify"].get<bool>() ? "OK" : "FAIL") << " |\n";
    }
    out << "\nThis benchmark validates byte-exact native weight archival against daily-use baselines. It is one input, not a universal weight-compression claim.\n";
    return out.str();
}

void write_text(const fs::path& path, const std::string& text) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path self = argc > 0 ? fs::path(argv[0]) : fs::path("halo_bench_weight");
        fs::path repo = fs::current_path();
        fs::path input = repo / "benchmarks" / "safetensors-float-split-fixture.safetensors";
        std::string codec = "safetensors-weight";
        fs::path out_json = repo / "benchmarks" / "native-weight-container.json";
        fs::path out_md = repo / "benchmarks" / "native-weight-container.md";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--input" && i + 1 < argc) input = argv[++i];
            else if (arg == "--codec" && i + 1 < argc) codec = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else throw std::runtime_error("usage: halo_bench_weight [--repo REPO] [--input FILE] [--codec safetensors-weight|gguf-weight] [--json OUT.json] [--md OUT.md]");
        }
        if (!fs::is_regular_file(input)) throw std::runtime_error("input not found: " + input.string());
        if (codec != "safetensors-weight" && codec != "gguf-weight") throw std::runtime_error("--codec must be safetensors-weight or gguf-weight");

        const fs::path work = fs::temp_directory_path() / ("halo-native-weight-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(work);
        const auto raw = fs::file_size(input);
        std::vector<Result> results;
        results.push_back(raw_result(input));
        results.push_back(bench_copy_compressor(input, work, "zstd -19", ".zst", "zstd -19 -q -c", "zstd -d -q -c"));
        results.push_back(bench_copy_compressor(input, work, "xz -9", ".xz", "xz -9 -c", "xz -d -c"));
        results.push_back(bench_zip(input, work));
        results.push_back(bench_7z(input, work));
        results.push_back(bench_halo(self, input, work, codec));

        halo::json rows = halo::json::array();
        bool all_ok = true;
        for (const auto& result : results) {
            rows.push_back(result_json(result, raw));
            if (result.skipped.empty()) all_ok = all_ok && result.verify;
        }
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
        localtime_r(&now, &tm);
        std::ostringstream date;
        date << std::put_time(&tm, "%Y-%m-%d");
        halo::json report = {
            {"date", date.str()},
            {"tool", "native/halo_bench_weight.cpp"},
            {"python_used", false},
            {"input", fs::relative(input, repo).generic_string()},
            {"codec", codec},
            {"raw_bytes", raw},
            {"methods", rows},
            {"all_verify_ok", all_ok},
        };
        write_text(out_json, report.dump(2) + "\n");
        write_text(out_md, render_markdown(report));
        fs::remove_all(work);
        std::cout << "wrote " << out_json << "\n";
        std::cout << "wrote " << out_md << "\n";
        return all_ok ? 0 : 1;
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_weight: " << exc.what() << "\n";
        return 1;
    }
}
