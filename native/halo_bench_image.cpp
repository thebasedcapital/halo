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
#include <map>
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
    halo::json extra = halo::json::object();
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

std::string markdown_cell(std::string text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        if (c == '|') out += "\\|";
        else out += c;
    }
    return out;
}

void run_shell(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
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

std::map<std::string, fs::path> files_by_rel(const fs::path& root) {
    std::map<std::string, fs::path> out;
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        if (item.is_regular_file()) out[item.path().lexically_relative(root).generic_string()] = item.path();
    }
    return out;
}

bool same_tree(const fs::path& a, const fs::path& b) {
    const auto left = files_by_rel(a);
    const auto right = files_by_rel(b);
    if (left.size() != right.size()) return false;
    for (const auto& [rel, path] : left) {
        const auto found = right.find(rel);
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
Result timed(const std::string& method, Fn&& fn) {
    const auto start = std::chrono::steady_clock::now();
    Result result = fn();
    result.method = method;
    result.encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

Result bench_raw(const fs::path& corpus) {
    return {"raw", tree_raw_bytes(corpus), 0.0, 0.0, true, "", halo::json::object()};
}

Result bench_zip(const fs::path& corpus, const fs::path& work) {
    return timed("zip -9", [&] {
        Result result;
        const fs::path archive = work / "images.zip";
        run_shell("cd " + shell_quote(corpus) + " && zip -9 -q -X -r " + shell_quote(archive) + " .");
        const auto enc_done = std::chrono::steady_clock::now();
        const fs::path out = work / "zip-out";
        fs::create_directories(out);
        run_shell("unzip -q " + shell_quote(archive) + " -d " + shell_quote(out));
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_tree(corpus, out);
        return result;
    });
}

Result bench_tar_pipe(const fs::path& corpus, const fs::path& work, const std::string& method, const std::string& suffix, const std::string& comp, const std::string& decomp) {
    return timed(method, [&] {
        Result result;
        const fs::path archive = work / ("images" + suffix);
        run_shell("tar -C " + shell_quote(corpus) + " -cf - . | " + comp + " > " + shell_quote(archive));
        const auto enc_done = std::chrono::steady_clock::now();
        const fs::path out = work / (method + "-out");
        fs::create_directories(out);
        run_shell(decomp + " < " + shell_quote(archive) + " | tar -C " + shell_quote(out) + " -xf -");
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_tree(corpus, out);
        return result;
    });
}

Result bench_halo(const fs::path& self, const fs::path& corpus, const fs::path& work) {
    return timed("halo_cli pack --codec raw", [&] {
        Result result;
        const fs::path halo_cli = fs::absolute(self).parent_path() / "halo_cli";
        const fs::path archive = work / "images.halo";
        run_shell(shell_quote(halo_cli) + " pack " + shell_quote(corpus) + " " + shell_quote(archive) + " --codec raw >/dev/null");
        const auto enc_done = std::chrono::steady_clock::now();
        run_shell(shell_quote(halo_cli) + " verify " + shell_quote(archive) + " >/dev/null");
        const fs::path out = work / "halo-out";
        run_shell(shell_quote(halo_cli) + " unpack " + shell_quote(archive) + " " + shell_quote(out) + " --overwrite >/dev/null");
        result.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - enc_done).count();
        result.bytes = fs::file_size(archive);
        result.verify = same_tree(corpus, out);
        const auto [metadata, _offset] = halo::read_footer_metadata(archive);
        std::size_t image_files = 0;
        std::size_t ladders = 0;
        for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
            if (file.contains("modality") && file["modality"] == "image") ++image_files;
            if (file.contains("media_ladder") && file["media_ladder"].is_object()) ++ladders;
        }
        result.extra = {{"image_files", image_files}, {"media_ladders", ladders}};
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
    for (const auto& [key, value] : result.extra.items()) out[key] = value;
    return out;
}

std::string render_markdown(const halo::json& report) {
    std::ostringstream out;
    const auto raw = report["raw_bytes"].get<std::uint64_t>();
    out << "# Native Image Codec Verdict\n\n";
    out << "Date: " << report["date"].get<std::string>() << ". Built and run by `halo_bench_image`; Python not imported.\n\n";
    out << "| method | bytes | ratio | encode s | decode+verify s | verify |\n";
    out << "|---|---:|---:|---:|---:|:---:|\n";
    for (const auto& row : report["methods"]) {
        if (row.contains("skipped")) {
            out << "| " << markdown_cell(row["method"].get<std::string>()) << " | - | - | - | - | skipped |\n";
            continue;
        }
        const auto size = row["size"].get<std::uint64_t>();
        out << "| " << markdown_cell(row["method"].get<std::string>()) << " | " << size << " | "
            << std::fixed << std::setprecision(2) << (static_cast<double>(raw) / static_cast<double>(size)) << "x | "
            << std::setprecision(4) << row["encode_s"].get<double>() << " | "
            << row["decode_s"].get<double>() << " | " << (row["verify"].get<bool>() ? "OK" : "FAIL") << " |\n";
    }
    out << "\n## Verdict\n\n";
    for (const auto& row : report["methods"]) {
        if (row.contains("image_files")) {
            out << "Native HALO image metadata: " << row["image_files"].get<std::uint64_t>()
                << " files marked `image`, " << row["media_ladders"].get<std::uint64_t>()
                << " media ladders recorded.\n\n";
        }
    }
    out << "- Exact native image archival and metadata verification are covered by this harness.\n";
    out << "- Already-encoded PNG/JPEG/GIF/WebP inputs are not expected to compress better in HALO; this benchmark must not be used as an image-compression win unless the measured HALO row is actually smallest.\n";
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
        const fs::path self = argc > 0 ? fs::path(argv[0]) : fs::path("halo_bench_image");
        fs::path repo = fs::current_path();
        fs::path corpus = repo / "benchmarks" / "corpora" / "images";
        fs::path out_json = repo / "benchmarks" / "native-image-codec-verdict.json";
        fs::path out_md = repo / "benchmarks" / "native-image-codec-verdict.md";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--corpus" && i + 1 < argc) corpus = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else throw std::runtime_error("usage: halo_bench_image [--repo REPO] [--corpus DIR] [--json OUT.json] [--md OUT.md]");
        }
        if (!fs::is_directory(corpus)) throw std::runtime_error("corpus not found: " + corpus.string());
        const fs::path work = fs::temp_directory_path() / ("halo-native-image-codec-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(work);
        const auto raw = tree_raw_bytes(corpus);
        std::vector<Result> results;
        results.push_back(bench_raw(corpus));
        results.push_back(bench_zip(corpus, work));
        results.push_back(bench_tar_pipe(corpus, work, "tar | zstd -19", ".tar.zst", "zstd -19 -q -c", "zstd -d -q -c"));
        results.push_back(bench_tar_pipe(corpus, work, "tar | xz -9", ".tar.xz", "xz -9 -c", "xz -d -c"));
        results.push_back(bench_halo(self, corpus, work));

        halo::json rows = halo::json::array();
        bool all_ok = true;
        for (const auto& result : results) {
            rows.push_back(result_json(result, raw));
            all_ok = all_ok && result.verify;
        }
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
        localtime_r(&now, &tm);
        std::ostringstream date;
        date << std::put_time(&tm, "%Y-%m-%d");
        halo::json report = {
            {"date", date.str()},
            {"tool", "native/halo_bench_image.cpp"},
            {"python_used", false},
            {"corpus", fs::relative(corpus, repo).generic_string()},
            {"file_count", tree_file_count(corpus)},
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
        std::cerr << "halo_bench_image: " << exc.what() << "\n";
        return 1;
    }
}
