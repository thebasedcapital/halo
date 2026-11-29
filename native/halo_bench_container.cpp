#include "halo_container.hpp"

#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Result {
    std::string tool;
    std::uint64_t bytes = 0;
    bool verify_ok = false;
    double seconds = 0.0;
    std::string skipped;
    halo::json extra = halo::json::object();
};

struct Entry {
    std::string name;
    std::string description;
    std::uint64_t raw_bytes = 0;
    std::size_t file_count = 0;
    std::vector<Result> results;
};

std::string shell_quote(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string shell_quote_text(const std::string& text) {
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string markdown_cell(std::string text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        if (c == '|') out += "\\|";
        else out += c;
    }
    return out;
}

void run_shell(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
}

std::string capture_shell(const std::string& command) {
    FILE* pipe = popen(command.c_str(), "r");
    if (!pipe) throw std::runtime_error("popen failed: " + command);
    std::string output;
    char buffer[4096];
    while (true) {
        const std::size_t n = fread(buffer, 1, sizeof(buffer), pipe);
        if (n > 0) output.append(buffer, n);
        if (n < sizeof(buffer)) {
            if (feof(pipe)) break;
            if (ferror(pipe)) {
                pclose(pipe);
                throw std::runtime_error("read failed: " + command);
            }
        }
    }
    const int rc = pclose(pipe);
    if (rc != 0) throw std::runtime_error("command failed: " + command);
    return output;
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

std::uint64_t json_uint(const halo::json& object, const char* key, std::uint64_t fallback = 0) {
    if (!object.is_object()) return fallback;
    const auto it = object.find(key);
    if (it == object.end() || !it->is_number_unsigned()) return fallback;
    return it->get<std::uint64_t>();
}

std::string find_7z() {
    for (const std::string exe : {"7z", "7zz", "7za"}) {
        if (on_path(exe)) return exe;
    }
    return {};
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
}

bool same_file(const fs::path& a, const fs::path& b) {
    if (fs::file_size(a) != fs::file_size(b)) return false;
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

bool same_tree(const fs::path& a, const fs::path& b) {
    std::map<std::string, fs::path> left;
    std::map<std::string, fs::path> right;
    for (const auto& item : fs::recursive_directory_iterator(a)) {
        if (item.is_regular_file()) left[item.path().lexically_relative(a).generic_string()] = item.path();
    }
    for (const auto& item : fs::recursive_directory_iterator(b)) {
        if (item.is_regular_file()) right[item.path().lexically_relative(b).generic_string()] = item.path();
    }
    if (left.size() != right.size()) return false;
    for (const auto& [rel, path] : left) {
        auto found = right.find(rel);
        if (found == right.end() || !same_file(path, found->second)) return false;
    }
    return true;
}

std::uint64_t tree_raw_bytes(const fs::path& root) {
    std::uint64_t total = 0;
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        if (item.is_regular_file()) total += item.file_size();
    }
    return total;
}

std::size_t tree_file_count(const fs::path& root) {
    std::size_t total = 0;
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        if (item.is_regular_file()) ++total;
    }
    return total;
}

template <typename Fn>
Result timed_result(const std::string& tool, Fn&& fn) {
    const auto start = std::chrono::steady_clock::now();
    Result result = fn();
    result.tool = tool;
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

void copy_repo_tree(const fs::path& repo, const fs::path& dest) {
    const std::string cmd = "git -C " + shell_quote(repo) + " ls-files -z -- src tests '*.md'";
    const std::string listed = capture_shell(cmd);
    std::size_t start = 0;
    while (start < listed.size()) {
        const std::size_t end = listed.find('\0', start);
        if (end == std::string::npos) break;
        const std::string rel = listed.substr(start, end - start);
        start = end + 1;
        if (rel.empty()) continue;
        fs::create_directories((dest / rel).parent_path());
        fs::copy_file(repo / rel, dest / rel, fs::copy_options::overwrite_existing);
    }
}

void copy_native_sources_twice(const fs::path& repo, const fs::path& dest) {
    for (const std::string name : {"dep-a", "dep-b"}) {
        const fs::path target = dest / "vendor" / name;
        fs::create_directories(target);
        for (const auto& item : fs::directory_iterator(repo / "native")) {
            if (item.path().extension() == ".cpp" || item.path().extension() == ".hpp") {
                fs::copy_file(item.path(), target / item.path().filename(), fs::copy_options::overwrite_existing);
            }
        }
    }
}

void build_synthetic_tree(const fs::path& repo, const fs::path& dest) {
    copy_native_sources_twice(repo, dest);
    const std::string base = read_text(repo / "v1.md");
    std::string body;
    for (int i = 0; i < 12; ++i) body += "\n\n<!-- revision block " + std::to_string(i) + " -->\n\n" + base;
    write_text(dest / "docs" / "report_v1.md", body);
    std::string v2 = body;
    const std::string needle3 = "revision block 3";
    v2.replace(v2.find(needle3), needle3.size(), "revision block 3 (edited)");
    write_text(dest / "docs" / "report_v2.md", v2 + "\n\nAppendix A: minor addendum in v2.\n");
    std::string v3 = body;
    const std::string needle9 = "revision block 9";
    v3.replace(v3.find(needle9), needle9.size(), "revision block 9 (reviewed)");
    write_text(dest / "docs" / "report_v3.md", "Front-matter: draft 3.\n\n" + v3);
    write_text(dest / "README.md", base);
    write_text(dest / "assets" / "README-copy.md", base);

    std::mt19937 rng(0x48414C4F);
    std::vector<unsigned char> blob(256 * 1024);
    for (auto& byte : blob) byte = static_cast<unsigned char>(rng() & 0xff);
    fs::create_directories(dest / "assets");
    std::ofstream(dest / "assets" / "blob-a.bin", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    std::ofstream(dest / "assets" / "blob-a-copy.bin", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    blob.resize(96 * 1024);
    for (auto& byte : blob) byte = static_cast<unsigned char>(rng() & 0xff);
    std::ofstream(dest / "assets" / "blob-b.bin", std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
}

Result bench_zip(const fs::path& tree, const fs::path& out_dir) {
    return timed_result("zip -9 -r", [&] {
        Result result;
        const fs::path archive = out_dir / (tree.filename().string() + ".zip");
        run_shell("cd " + shell_quote(tree.parent_path()) + " && zip -9 -r -q " + shell_quote(archive) + " " + shell_quote_text(tree.filename().string()));
        const fs::path extract = out_dir / (tree.filename().string() + "-zip-extract");
        run_shell("unzip -q " + shell_quote(archive) + " -d " + shell_quote(extract));
        result.bytes = fs::file_size(archive);
        result.verify_ok = same_tree(tree, extract / tree.filename());
        fs::remove_all(extract);
        return result;
    });
}

Result bench_tar_pipe(const fs::path& tree, const fs::path& out_dir, const std::string& tool, const std::string& suffix, const std::string& comp, const std::string& decomp) {
    return timed_result(tool, [&] {
        Result result;
        const fs::path archive = out_dir / (tree.filename().string() + suffix);
        run_shell("tar -C " + shell_quote(tree.parent_path()) + " -cf - " + shell_quote_text(tree.filename().string()) + " | " + comp + " > " + shell_quote(archive));
        const fs::path extract = out_dir / (tree.filename().string() + suffix + "-extract");
        fs::create_directories(extract);
        run_shell(decomp + " < " + shell_quote(archive) + " | tar -C " + shell_quote(extract) + " -xf -");
        result.bytes = fs::file_size(archive);
        result.verify_ok = same_tree(tree, extract / tree.filename());
        fs::remove_all(extract);
        return result;
    });
}

Result bench_7z(const fs::path& tree, const fs::path& out_dir) {
    const std::string exe = find_7z();
    if (exe.empty()) return {"7z a (solid)", 0, false, 0.0, "no 7z/7zz/7za binary on PATH", halo::json::object()};
    return timed_result(exe + " a (solid)", [&] {
        Result result;
        const fs::path archive = out_dir / (tree.filename().string() + ".7z");
        run_shell("cd " + shell_quote(tree.parent_path()) + " && " + exe + " a " + shell_quote(archive) + " " + shell_quote_text(tree.filename().string()) + " >/dev/null");
        const fs::path extract = out_dir / (tree.filename().string() + "-7z-extract");
        fs::create_directories(extract);
        run_shell(exe + " x " + shell_quote(archive) + " -o" + shell_quote(extract) + " >/dev/null");
        result.bytes = fs::file_size(archive);
        result.verify_ok = same_tree(tree, extract / tree.filename());
        fs::remove_all(extract);
        return result;
    });
}

Result bench_halo(const fs::path& self, const fs::path& tree, const fs::path& out_dir) {
    return timed_result("halo_cli pack --codec auto", [&] {
        Result result;
        const fs::path halo_cli = fs::absolute(self).parent_path() / "halo_cli";
        const fs::path archive = out_dir / (tree.filename().string() + ".halo");
        run_shell(shell_quote(halo_cli) + " pack " + shell_quote(tree) + " " + shell_quote(archive) + " --codec auto");
        run_shell(shell_quote(halo_cli) + " verify " + shell_quote(archive) + " >/dev/null");
        const fs::path extract = out_dir / (tree.filename().string() + "-halo-extract");
        run_shell(shell_quote(halo_cli) + " unpack " + shell_quote(archive) + " " + shell_quote(extract) + " --overwrite >/dev/null");
        result.bytes = fs::file_size(archive);
        result.verify_ok = same_tree(tree, extract);
        fs::remove_all(extract);

        const auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
        std::uint64_t chunk_store = 0;
        std::map<std::string, int> codec_hist;
        const auto chunks_it = metadata.find("chunks");
        if (chunks_it != metadata.end() && chunks_it->is_object()) {
            for (const auto& [_, chunk] : chunks_it->items()) {
                if (!chunk.is_object()) continue;
                chunk_store += json_uint(chunk, "stored_size");
                const auto codec_it = chunk.find("codec_name");
                codec_hist[(codec_it != chunk.end() && codec_it->is_string()) ? codec_it->get<std::string>() : std::string("unknown")] += 1;
            }
        }
        std::uint64_t parity = 0;
        const auto integrity_it = metadata.find("integrity");
        if (integrity_it != metadata.end() && integrity_it->is_object()) {
            const auto recovery_it = integrity_it->find("recovery");
            if (recovery_it != integrity_it->end() && recovery_it->is_object()) {
                const auto groups_it = recovery_it->find("groups");
                if (groups_it != recovery_it->end() && groups_it->is_array()) {
                    for (const auto& group : *groups_it) {
                        if (!group.is_object()) continue;
                        const auto parity_it = group.find("parity");
                        if (parity_it != group.end() && parity_it->is_object()) parity += json_uint(*parity_it, "stored_size");
                        const auto parity_q_it = group.find("parity_q");
                        if (parity_q_it != group.end() && parity_q_it->is_object()) parity += json_uint(*parity_q_it, "stored_size");
                    }
                }
            }
        }
        result.extra = {
            {"sections", {
                {"header", halo::kHaloHeaderSize},
                {"chunk_store", chunk_store},
                {"recovery_parity", parity},
                {"metadata_index_contract_footer", result.bytes - metadata_offset},
            }},
            {"chunk_count", (chunks_it != metadata.end() && chunks_it->is_object()) ? chunks_it->size() : 0},
            {"codec_histogram", codec_hist},
        };
        return result;
    });
}

Entry bench_tree(const fs::path& self, const fs::path& tree, const fs::path& out_dir) {
    Entry entry;
    entry.name = tree.filename().string();
    entry.raw_bytes = tree_raw_bytes(tree);
    entry.file_count = tree_file_count(tree);
    entry.results.push_back(bench_zip(tree, out_dir));
    entry.results.push_back(bench_tar_pipe(tree, out_dir, "tar | zstd -19", ".tar.zst", "zstd -19 -q -c", "zstd -d -q -c"));
    entry.results.push_back(bench_tar_pipe(tree, out_dir, "tar | xz -9", ".tar.xz", "xz -9 -c", "xz -d -c"));
    entry.results.push_back(bench_7z(tree, out_dir));
    entry.results.push_back(bench_halo(self, tree, out_dir));
    return entry;
}

halo::json result_json(const Result& result) {
    halo::json j = {
        {"tool", result.tool},
        {"bytes", result.skipped.empty() ? halo::json(result.bytes) : halo::json(nullptr)},
        {"verify_ok", result.skipped.empty() ? halo::json(result.verify_ok) : halo::json(nullptr)},
        {"pack_seconds", result.skipped.empty() ? halo::json(std::round(result.seconds * 1000.0) / 1000.0) : halo::json(nullptr)},
    };
    if (!result.skipped.empty()) j["skipped"] = result.skipped;
    for (const auto& [key, value] : result.extra.items()) j[key] = value;
    return j;
}

std::string render_markdown(const halo::json& report) {
    std::ostringstream out;
    out << "# Native Container-Axis Benchmark\n\n";
    out << "Date: " << report["date"].get<std::string>() << ". Built and run by `halo_bench_container`; Python not imported.\n\n";
    for (const auto& entry : report["inputs"]) {
        const auto raw = entry["raw_bytes"].get<std::uint64_t>();
        out << "## " << entry["input"].get<std::string>() << " - " << raw << " raw bytes, " << entry["file_count"].get<std::uint64_t>() << " files\n\n";
        out << entry["description"].get<std::string>() << "\n\n";
        out << "| tool | archive bytes | ratio | verify ok | pack s |\n";
        out << "|---|---:|---:|:---:|---:|\n";
        for (const auto& result : entry["results"]) {
            if (result.contains("skipped")) {
                out << "| " << markdown_cell(result["tool"].get<std::string>()) << " | - | - | skipped: " << markdown_cell(result["skipped"].get<std::string>()) << " | - |\n";
                continue;
            }
            const auto bytes = result["bytes"].get<std::uint64_t>();
            out << "| " << markdown_cell(result["tool"].get<std::string>()) << " | " << bytes << " | " << std::fixed << std::setprecision(2)
                << (static_cast<double>(raw) / static_cast<double>(bytes)) << "x | " << (result["verify_ok"].get<bool>() ? "OK" : "FAILED")
                << " | " << std::setprecision(3) << result["pack_seconds"].get<double>() << " |\n";
        }
        out << "\n";
        for (const auto& result : entry["results"]) {
            if (result["tool"].get<std::string>().rfind("halo_cli", 0) == 0 && result.contains("sections")) {
                const auto& sec = result["sections"];
                out << "HALO section breakout (bytes): header " << sec["header"].get<std::uint64_t>()
                    << ", chunk store " << sec["chunk_store"].get<std::uint64_t>()
                    << ", RS parity " << sec["recovery_parity"].get<std::uint64_t>()
                    << ", metadata+index+contract+footer " << sec["metadata_index_contract_footer"].get<std::uint64_t>() << ".\n\n";
                out << "Codec selection: " << result["codec_histogram"].dump() << "\n\n";
            }
        }
    }
    out << "## Notes\n\n";
    out << "- This native harness replaces the Python container-axis harness for raw native CLI archive measurements.\n";
    out << "- It does not prove the final holy-shit headline; llm-ac/Qwen full-container native integration remains a separate axis.\n";
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path self = argc > 0 ? fs::path(argv[0]) : fs::path("halo_bench_container");
        fs::path repo = fs::current_path();
        fs::path out_json = repo / "benchmarks" / "native-container-axis.json";
        fs::path out_md = repo / "benchmarks" / "native-container-axis.md";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else throw std::runtime_error("usage: halo_bench_container [--repo REPO] [--json OUT.json] [--md OUT.md]");
        }

        const fs::path work = fs::temp_directory_path() / ("halo-native-container-axis-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(work);
        const fs::path repo_tree = work / "halo-repo";
        const fs::path synth_tree = work / "synthetic-project";
        const fs::path archives = work / "archives";
        fs::create_directories(repo_tree);
        fs::create_directories(synth_tree);
        fs::create_directories(archives);

        copy_repo_tree(repo, repo_tree);
        build_synthetic_tree(repo, synth_tree);

        std::vector<Entry> entries;
        entries.push_back(bench_tree(self, repo_tree, archives));
        entries.back().description = "The HALO repo itself: `src/` + `tests/` + top-level `*.md`, with file list from `git ls-files`.";
        entries.push_back(bench_tree(self, synth_tree, archives));
        entries.back().description = "Synthetic project with duplicated vendored Python files, near-identical markdown reports, duplicate binary blobs, and repeated README assets.";

        halo::json inputs = halo::json::array();
        for (const auto& entry : entries) {
            halo::json results = halo::json::array();
            for (const auto& result : entry.results) results.push_back(result_json(result));
            inputs.push_back({
                {"input", entry.name},
                {"description", entry.description},
                {"raw_bytes", entry.raw_bytes},
                {"file_count", entry.file_count},
                {"results", results},
            });
        }
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
        localtime_r(&now, &tm);
        std::ostringstream date;
        date << std::put_time(&tm, "%Y-%m-%d");
        halo::json report = {
            {"date", date.str()},
            {"tool", "native/halo_bench_container.cpp"},
            {"python_used", false},
            {"inputs", inputs},
        };

        write_text(out_json, report.dump(2) + "\n");
        write_text(out_md, render_markdown(report));
        fs::remove_all(work);
        std::cout << "wrote " << out_json << "\n";
        std::cout << "wrote " << out_md << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_container: " << exc.what() << "\n";
        return 1;
    }
}
