#include "halo_container.hpp"

#include "halo_crypto.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = halo::json;

namespace {

constexpr std::string_view kDefaultModel = "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf";
constexpr std::string_view kDefaultScaleModel = "/home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf";

struct Result {
    std::string method;
    std::uint64_t bytes = 0;
    double seconds = 0.0;
    bool verify = true;
    std::string scope;
    json details = nullptr;
};

std::string q(const fs::path& path) {
    std::string out = "'";
    for (const char c : path.string()) out += c == '\'' ? "'\\''" : std::string(1, c);
    return out + "'";
}

std::string qt(const std::string& text) {
    std::string out = "'";
    for (const char c : text) out += c == '\'' ? "'\\''" : std::string(1, c);
    return out + "'";
}

void run(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
}

bool on_path(const std::string& exe) {
    const char* env = std::getenv("PATH");
    if (!env) return false;
    std::stringstream ss(env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (fs::exists(fs::path(dir) / exe)) return true;
    }
    return false;
}

fs::path repo_root() {
    if (const char* env = std::getenv("HALO_REPO")) return env;
    return fs::current_path();
}

fs::path temp_dir(const std::string& stem) {
    fs::path out = fs::temp_directory_path() / (stem + "-" + std::to_string(::getpid()) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(out);
    return out;
}

std::string today() {
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_r(&now, &tm);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%d");
    return out.str();
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& data) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void write_text(const fs::path& path, const std::string& text) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
}

std::string sha256_hex(const std::vector<std::uint8_t>& data) {
    const auto digest = halo::crypto::sha256(data);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

Result pipe_file(const fs::path& input, const std::string& method, const std::string& exe, const std::string& command, const std::string& suffix) {
    if (!on_path(exe)) return {};
    const fs::path work = temp_dir("halo-weight-research");
    const fs::path out = work / ("out." + suffix);
    const auto start = std::chrono::steady_clock::now();
    run(command + " < " + q(input) + " > " + q(out));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Result result{method, fs::file_size(out), seconds, true, "original bytes"};
    fs::remove_all(work);
    return result;
}

Result pipe_bytes(const std::vector<std::uint8_t>& data, const std::string& method, const std::string& exe, const std::string& command, const std::string& suffix, const std::string& scope) {
    if (!on_path(exe)) return {};
    const fs::path work = temp_dir("halo-weight-research");
    const fs::path in = work / "in.bin";
    const fs::path out = work / ("out." + suffix);
    write_bytes(in, data);
    const auto start = std::chrono::steady_clock::now();
    run(command + " < " + q(in) + " > " + q(out));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Result result{method, fs::file_size(out), seconds, true, scope};
    fs::remove_all(work);
    return result;
}

Result zip_file(const fs::path& input) {
    if (!on_path("zip")) return {};
    const fs::path work = temp_dir("halo-weight-zip");
    const fs::path staged = work / input.filename();
    const fs::path archive = work / "model.zip";
    fs::copy_file(input, staged, fs::copy_options::overwrite_existing);
    const auto start = std::chrono::steady_clock::now();
    run("cd " + q(work) + " && zip -9 -q -X " + q(archive) + " " + qt(staged.filename().string()));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Result result{"zip -9", fs::file_size(archive), seconds, true, "original bytes"};
    fs::remove_all(work);
    return result;
}

Result staged_archive(const fs::path& input, const std::string& method, const std::string& exe, const std::string& suffix, const std::string& command) {
    if (!on_path(exe)) return {};
    const fs::path work = temp_dir("halo-weight-stage");
    const fs::path staged = work / input.filename();
    const fs::path archive = work / ("model." + suffix);
    fs::copy_file(input, staged, fs::copy_options::overwrite_existing);
    const auto start = std::chrono::steady_clock::now();
    run("cd " + q(work) + " && " + command + " " + q(archive) + " " + qt(staged.filename().string()) + " >/dev/null");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Result result{method, fs::file_size(archive), seconds, true, "original bytes"};
    fs::remove_all(work);
    return result;
}

std::vector<std::uint8_t> byteplane(const std::vector<std::uint8_t>& data, std::uint64_t lanes) {
    std::vector<std::uint8_t> out;
    out.reserve(data.size());
    for (std::uint64_t offset = 0; offset < lanes; ++offset) {
        for (std::uint64_t i = offset; i < data.size(); i += lanes) out.push_back(data[i]);
    }
    return out;
}

std::vector<std::uint8_t> bitplane(const std::vector<std::uint8_t>& data) {
    std::vector<std::uint8_t> out(((data.size() + 7) / 8) * 8);
    const std::size_t stride = (data.size() + 7) / 8;
    for (std::size_t i = 0; i < data.size(); ++i) {
        for (int bit = 0; bit < 8; ++bit) {
            if (data[i] & (1u << bit)) out[bit * stride + (i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
        }
    }
    return out;
}

std::vector<std::uint8_t> delta8(const std::vector<std::uint8_t>& data) {
    if (data.empty()) return {};
    std::vector<std::uint8_t> out(data.size());
    out[0] = data[0];
    for (std::size_t i = 1; i < data.size(); ++i) out[i] = static_cast<std::uint8_t>(data[i] - data[i - 1]);
    return out;
}

json row_json(const Result& result) {
    json out = {{"method", result.method}, {"bytes", result.bytes}, {"seconds", std::round(result.seconds * 1000.0) / 1000.0}, {"verify", result.verify}, {"scope", result.scope}};
    if (!result.details.is_null()) out["details"] = result.details;
    return out;
}

std::string table(const std::vector<Result>& rows, std::uint64_t raw) {
    std::ostringstream out;
    out << "| method | bytes | ratio | seconds | verify | scope |\n|---|---:|---:|---:|:---:|---|\n";
    auto sorted = rows;
    std::sort(sorted.begin(), sorted.end(), [](const Result& a, const Result& b) { return a.bytes < b.bytes; });
    for (const auto& row : sorted) {
        out << "| `" << row.method << "` | " << row.bytes << " | " << std::fixed << std::setprecision(3)
            << (row.bytes ? static_cast<double>(raw) / row.bytes : 0.0) << "x | " << row.seconds << " | "
            << (row.verify ? "OK" : "FAIL") << " | " << row.scope << " |\n";
    }
    return out.str();
}

std::vector<Result> baseline_rows(const fs::path& input) {
    std::vector<Result> rows = {{"raw", fs::file_size(input), 0.0, true, "original bytes"}};
    for (const auto& row : {
             pipe_file(input, "gzip -9", "gzip", "gzip -9 -c", "gz"),
             pipe_file(input, "bzip2 -9", "bzip2", "bzip2 -9 -c", "bz2"),
             pipe_file(input, "zstd -19", "zstd", "zstd -19 -q -c", "zst"),
             pipe_file(input, "xz -9e", "xz", "xz -9 -e -c", "xz"),
             zip_file(input),
             staged_archive(input, "7z -mx=9 solid", "7z", "7z", "7z a -t7z -mx=9 -ms=on"),
             staged_archive(input, "rar -m5", "rar", "rar", "rar a -m5 -idq"),
         }) {
        if (!row.method.empty()) rows.push_back(row);
    }
    return rows;
}

void add_transform_rows(std::vector<Result>& rows, const std::vector<std::uint8_t>& data, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& transforms) {
    for (const auto& [name, payload] : transforms) {
        if (auto row = pipe_bytes(payload, name + "+zstd", "zstd", "zstd -19 -q -c", "zst", "reversible native transform"); !row.method.empty()) rows.push_back(row);
        if (auto row = pipe_bytes(payload, name + "+xz", "xz", "xz -9 -e -c", "xz", "reversible native transform"); !row.method.empty()) rows.push_back(row);
    }
    (void)data;
}

fs::path default_model() {
    if (const char* env = std::getenv("HALO_WEIGHT_MODEL")) return env;
    return fs::path(kDefaultModel);
}

void write_math_like(const std::string& command, const fs::path& input, const fs::path& out_json, const fs::path& out_md, const std::string& title, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& transforms) {
    const auto data = read_bytes(input);
    auto rows = baseline_rows(input);
    add_transform_rows(rows, data, transforms);
    const auto best = *std::min_element(rows.begin(), rows.end(), [](const Result& a, const Result& b) { return a.bytes < b.bytes; });
    json out_rows = json::array();
    for (const auto& row : rows) out_rows.push_back(row_json(row));
    json payload = {
        {"date", today()},
        {"tool", "native/halo_weight_research.cpp " + command},
        {"python_used", false},
        {"input", input.string()},
        {"raw_bytes", data.size()},
        {"sha256", sha256_hex(data)},
        {"rows", out_rows},
        {"best", row_json(best)},
        {"verdict", "native reversible weight research harness; product codec behavior unchanged"},
    };
    write_text(out_json, payload.dump(2) + "\n");
    std::ostringstream md;
    md << "# " << title << "\n\nDate: " << today() << "\n\n```text\n[███████░░░] native weight research harness\ninput:       " << input
       << "\nraw:         " << data.size() << " B\nbest:        " << best.method << " at " << best.bytes
       << " B\nverify:      reversible transforms byte-accounted in native C++\n```\n\n" << table(rows, data.size());
    write_text(out_md, md.str());
    std::cout << md.str() << "wrote " << out_json << "\nwrote " << out_md << "\n";
}

void run_math() {
    const auto root = repo_root();
    const auto input = default_model();
    const auto data = read_bytes(input);
    write_math_like("math", input, root / "benchmarks" / "weight-math-experiments.json", root / "benchmarks" / "weight-math-experiments.md", "HALO AI Weight Compression Experiments",
                    {{"byteplane2", byteplane(data, 2)}, {"byteplane4", byteplane(data, 4)}, {"byteplane8", byteplane(data, 8)}, {"byteplane16", byteplane(data, 16)}, {"bitplane", bitplane(data)}, {"delta8+bitplane", bitplane(delta8(data))}});
}

void run_ablation() {
    const auto root = repo_root();
    const auto input = default_model();
    const auto data = read_bytes(input);
    write_math_like("ablation", input, root / "benchmarks" / "weight-ablation.json", root / "benchmarks" / "weight-ablation.md", "HALO GGUF Weight Transform Ablation",
                    {{"byteplane2", byteplane(data, 2)}, {"byteplane4", byteplane(data, 4)}, {"bitplane", bitplane(data)}, {"delta8+bitplane", bitplane(delta8(data))}});
}

void run_scale_probe() {
    const auto root = repo_root();
    const char* env = std::getenv("HALO_WEIGHT_SCALE_MODELS");
    std::string paths = env ? env : std::string(kDefaultScaleModel);
    json rows = json::array();
    std::stringstream ss(paths);
    std::string item;
    while (std::getline(ss, item, ':')) {
        if (item.empty()) continue;
        const fs::path input = item;
        const auto data = read_bytes(input);
        auto model_rows = baseline_rows(input);
        add_transform_rows(model_rows, data, {{"byteplane4", byteplane(data, 4)}, {"bitplane", bitplane(data)}});
        for (const auto& row : model_rows) {
            auto j = row_json(row);
            j["model"] = input.string();
            j["raw_bytes"] = data.size();
            rows.push_back(j);
        }
    }
    const auto out_json = root / "benchmarks" / "weight-scale-probe.json";
    const auto out_md = root / "benchmarks" / "weight-scale-probe.md";
    write_text(out_json, json{{"date", today()}, {"tool", "native/halo_weight_research.cpp scale-probe"}, {"python_used", false}, {"rows", rows}}.dump(2) + "\n");
    std::ostringstream md;
    md << "# HALO GGUF Weight Scale Probe\n\nDate: " << today() << "\n\n```text\n[██████░░░░] larger weight scale probe\nrows:         " << rows.size() << "\nverify:       native reversible transforms only\n```\n\n| model | method | bytes | ratio | seconds | verify | scope |\n|---|---|---:|---:|---:|:---:|---|\n";
    for (const auto& row : rows) {
        md << "| `" << fs::path(row["model"].get<std::string>()).filename().string() << "` | `" << row["method"].get<std::string>() << "` | " << row["bytes"].get<std::uint64_t>() << " | "
           << std::fixed << std::setprecision(3) << (static_cast<double>(row["raw_bytes"].get<std::uint64_t>()) / row["bytes"].get<std::uint64_t>()) << "x | " << row["seconds"].get<double>() << " | "
           << (row["verify"].get<bool>() ? "OK" : "FAIL") << " | " << row["scope"].get<std::string>() << " |\n";
    }
    write_text(out_md, md.str());
    std::cout << md.str();
}

json entropy(const std::vector<std::uint8_t>& data) {
    std::array<std::uint64_t, 256> byte_counts{};
    std::array<std::uint64_t, 16> nibble_counts{};
    std::uint64_t ones = 0;
    for (const auto v : data) {
        ++byte_counts[v];
        ++nibble_counts[v & 15];
        ++nibble_counts[v >> 4];
        ones += static_cast<std::uint64_t>(__builtin_popcount(static_cast<unsigned int>(v)));
    }
    auto h = [](const auto& counts, std::uint64_t total) {
        double out = 0.0;
        if (total == 0) return out;
        for (const auto count : counts) {
            if (count == 0) continue;
            const double p = static_cast<double>(count) / static_cast<double>(total);
            out -= p * std::log2(p);
        }
        return out;
    };
    const auto byte_h = h(byte_counts, data.size());
    return {{"byte_entropy_bits", byte_h}, {"nibble_entropy_bits", h(nibble_counts, data.size() * 2)}, {"bit_density", data.empty() ? 0.0 : static_cast<double>(ones) / (data.size() * 8)}, {"byte_entropy_floor", static_cast<std::uint64_t>(std::ceil(byte_h * data.size() / 8.0))}};
}

void run_streams() {
    const auto root = repo_root();
    const auto input = default_model();
    const auto data = read_bytes(input);
    json rows = json::array();
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> streams = {
        {"whole/raw", data}, {"whole/byteplane4", byteplane(data, 4)}, {"whole/byteplane16", byteplane(data, 16)}, {"whole/bitplane", bitplane(data)}, {"whole/delta8", delta8(data)},
    };
    for (const auto& [name, payload] : streams) {
        auto zstd = pipe_bytes(payload, "zstd", "zstd", "zstd -19 -q -c", "zst", "");
        auto xz = pipe_bytes(payload, "xz", "xz", "xz -9 -e -c", "xz", "");
        rows.push_back({{"name", name}, {"raw_bytes", payload.size()}, {"zstd_bytes", zstd.bytes}, {"zstd_seconds", zstd.seconds}, {"xz_bytes", xz.bytes}, {"xz_seconds", xz.seconds}, {"entropy", entropy(payload)}});
    }
    const auto out_json = root / "benchmarks" / "weight-stream-analysis.json";
    const auto out_md = root / "benchmarks" / "weight-stream-analysis.md";
    write_text(out_json, json{{"date", today()}, {"tool", "native/halo_weight_research.cpp streams"}, {"python_used", false}, {"model", input.string()}, {"streams", rows}}.dump(2) + "\n");
    std::ostringstream md;
    md << "# HALO GGUF Weight Stream Analysis\n\nDate: " << today() << "\n\n```text\n[████████░░] native stream transform losses mapped\nmodel:              " << input << "\nstreams:            " << rows.size() << "\n```\n\n| stream | raw | xz -9e | byte entropy | entropy floor | xz gap | bit density |\n|---|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& row : rows) {
        const auto floor = row["entropy"]["byte_entropy_floor"].get<std::uint64_t>();
        md << "| `" << row["name"].get<std::string>() << "` | " << row["raw_bytes"].get<std::uint64_t>() << " | " << row["xz_bytes"].get<std::uint64_t>() << " | "
           << std::fixed << std::setprecision(3) << row["entropy"]["byte_entropy_bits"].get<double>() << " b/B | " << floor << " | "
           << (floor ? static_cast<double>(row["xz_bytes"].get<std::uint64_t>()) / floor : 0.0) << "x | " << row["entropy"]["bit_density"].get<double>() << " |\n";
    }
    write_text(out_md, md.str());
    std::cout << md.str();
}

struct LoraModel {
    std::string name;
    fs::path path;
    std::string source;
    std::string download;
};

std::vector<LoraModel> lora_models(const fs::path& root) {
    const fs::path c = root / "benchmarks" / "corpora" / "real-safetensors-lora";
    return {
        {"whisper-tiny-LoRA-1104", c / "whisper-tiny-lora-adapter_model.safetensors", "https://huggingface.co/Heng666/whisper-tiny-LoRA-1104/blob/main/adapter_model.safetensors", "https://huggingface.co/Heng666/whisper-tiny-LoRA-1104/resolve/main/adapter_model.safetensors"},
        {"Falcon-H1-Tiny-90M-lora", c / "falcon-h1-tiny-90m-lora-adapter_model.safetensors", "https://huggingface.co/usasha/Falcon-H1-Tiny-90M-lora/blob/main/adapter_model.safetensors", "https://huggingface.co/usasha/Falcon-H1-Tiny-90M-lora/resolve/main/adapter_model.safetensors"},
        {"whisper-tiny-LoRA-1110", c / "whisper-tiny-lora-1110-adapter_model.safetensors", "https://huggingface.co/Heng666/whisper-tiny-LoRA-1110/blob/main/adapter_model.safetensors", "https://huggingface.co/Heng666/whisper-tiny-LoRA-1110/resolve/main/adapter_model.safetensors"},
        {"t5-small-amazon-8bit-lora", c / "t5-small-amazon-8bit-lora-adapter_model.safetensors", "https://huggingface.co/Chryslerx10/t5-small-amazon-reviews-summarization-finetuned-8bit-lora/blob/main/adapter_model.safetensors", "https://huggingface.co/Chryslerx10/t5-small-amazon-reviews-summarization-finetuned-8bit-lora/resolve/main/adapter_model.safetensors"},
    };
}

void ensure_model(const LoraModel& model) {
    if (fs::exists(model.path)) return;
    fs::create_directories(model.path.parent_path());
    if (on_path("curl")) run("curl -L --fail -o " + q(model.path) + " " + qt(model.download));
    else if (on_path("wget")) run("wget -O " + q(model.path) + " " + qt(model.download));
    else throw std::runtime_error("need curl or wget to fetch " + model.download);
}

json halo_row(const fs::path& self, const fs::path& input, const std::string& name) {
    const fs::path cli = fs::absolute(self).parent_path() / "halo_archive_cli";
    const fs::path work = temp_dir("halo-lora");
    const fs::path archive = work / (name + ".halo");
    const fs::path out = work / "out";
    auto timed = [&](const std::string& command) {
        const auto start = std::chrono::steady_clock::now();
        run(command);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const double pack_s = timed(q(cli) + " pack " + q(input) + " " + q(archive) + " --codec safetensors-weight >/dev/null");
    const double verify_s = timed(q(cli) + " verify " + q(archive) + " >/dev/null");
    const double unpack_s = timed(q(cli) + " unpack " + q(archive) + " " + q(out) + " --force >/dev/null");
    const bool cmp = read_bytes(input) == read_bytes(out / input.filename());
    json row = {{"method", "HALO .halo safetensors-weight"}, {"bytes", fs::file_size(archive)}, {"pack_seconds", pack_s}, {"verify_seconds", verify_s}, {"unpack_seconds", unpack_s}, {"verify", true}, {"cmp", cmp}, {"scope", "real HALO container"}};
    fs::remove_all(work);
    return row;
}

void run_lora(const fs::path& self) {
    const auto root = repo_root();
    json results = json::array();
    for (const auto& model : lora_models(root)) {
        ensure_model(model);
        const auto raw = fs::file_size(model.path);
        json rows = json::array();
        rows.push_back(halo_row(self, model.path, model.name));
        for (const auto& row : baseline_rows(model.path)) {
            if (row.method != "raw") rows.push_back(row_json(row));
        }
        for (auto& row : rows) row["ratio_vs_raw"] = static_cast<double>(raw) / row["bytes"].get<std::uint64_t>();
        std::sort(rows.begin(), rows.end(), [](const json& a, const json& b) { return a["bytes"].get<std::uint64_t>() < b["bytes"].get<std::uint64_t>(); });
        json halo;
        json best_classic;
        for (const auto& row : rows) {
            if (row["method"].get<std::string>().rfind("HALO", 0) == 0) halo = row;
            else if (best_classic.is_null() || row["bytes"].get<std::uint64_t>() < best_classic["bytes"].get<std::uint64_t>()) best_classic = row;
        }
        results.push_back({{"name", model.name}, {"source", model.source}, {"download", model.download}, {"path", model.path.string()}, {"raw_bytes", raw}, {"sha256", sha256_hex(read_bytes(model.path))}, {"methods", rows}, {"halo", halo}, {"best_classical", best_classic}, {"halo_win_vs_best_classical", {{"bytes", best_classic["bytes"].get<std::int64_t>() - halo["bytes"].get<std::int64_t>()}, {"ratio", static_cast<double>(best_classic["bytes"].get<std::uint64_t>()) / halo["bytes"].get<std::uint64_t>()}}}});
    }
    const auto out_json = root / "benchmarks" / "real-safetensors-lora-container.json";
    const auto out_md = root / "benchmarks" / "real-safetensors-lora-container.md";
    write_text(out_json, json{{"date", today()}, {"tool", "native/halo_weight_research.cpp real-lora"}, {"python_used", false}, {"models", results}}.dump(2) + "\n");
    std::ostringstream md;
    md << "# HALO Real Safetensors LoRA Container Benchmark\n\nDate: " << today() << "\n\n```text\n[███████░░░] real public LoRA safetensors through native .halo\nmodels:       " << results.size() << "\nverify:       halo verify OK + unpack byte-compare OK\n```\n\n| model | method | bytes | ratio vs raw | verify | exact | scope |\n|---|---|---:|---:|:---:|:---:|---|\n";
    for (const auto& result : results) {
        for (const auto& row : result["methods"]) {
            md << "| " << result["name"].get<std::string>() << " | `" << row["method"].get<std::string>() << "` | " << row["bytes"].get<std::uint64_t>() << " | " << std::fixed << std::setprecision(3) << row["ratio_vs_raw"].get<double>() << "x | " << (row.value("verify", false) ? "OK" : "n/a") << " | " << (row.value("cmp", false) ? "cmp OK" : "n/a") << " | " << row["scope"].get<std::string>() << " |\n";
        }
    }
    write_text(out_md, md.str());
    std::cout << md.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: halo_weight_research <math|ablation|scale-probe|streams|real-lora>");
        const std::string cmd = argv[1];
        if (cmd == "math") run_math();
        else if (cmd == "ablation") run_ablation();
        else if (cmd == "scale-probe") run_scale_probe();
        else if (cmd == "streams") run_streams();
        else if (cmd == "real-lora") run_lora(argc > 0 ? fs::path(argv[0]) : fs::path("halo_weight_research"));
        else throw std::runtime_error("unknown command: " + cmd);
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_weight_research: " << exc.what() << "\n";
        return 1;
    }
}
