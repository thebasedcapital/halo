#include "halo_container.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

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

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string lower_ascii(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

std::vector<std::string> query_terms(const std::string& query) {
    std::vector<std::string> terms;
    std::string current;
    for (const char raw : lower_ascii(query)) {
        if (std::isalnum(static_cast<unsigned char>(raw)) || raw == '_') current.push_back(raw);
        else if (!current.empty()) {
            terms.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) terms.push_back(current);
    return terms;
}

bool file_matches_all_terms(const fs::path& path, const std::vector<std::string>& terms) {
    const auto haystack = lower_ascii(read_text(path));
    for (const auto& term : terms) {
        if (haystack.find(term) == std::string::npos) return false;
    }
    return true;
}

std::set<std::string> scan_corpus(const fs::path& corpus, const std::string& query) {
    const auto terms = query_terms(query);
    std::set<std::string> out;
    for (const auto& item : fs::recursive_directory_iterator(corpus)) {
        if (!item.is_regular_file()) continue;
        if (file_matches_all_terms(item.path(), terms)) out.insert(item.path().lexically_relative(corpus).generic_string());
    }
    return out;
}

std::uint64_t tree_raw_bytes(const fs::path& root) {
    std::uint64_t total = 0;
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        if (item.is_regular_file()) total += item.file_size();
    }
    return total;
}

void build_demo_corpus(const fs::path& corpus) {
    write_text(corpus / "README.md",
               "HALO native search demo.\nThis archive proves query over trailing metadata without extraction.\n");
    write_text(corpus / "docs" / "checkpoint.md",
               "Checkpoint recovery validates model hash mismatch reports and exact chunk repair.\n"
               "Agents can query model hash mismatch without extracting payload bytes.\n");
    write_text(corpus / "docs" / "crypto.md",
               "Encrypted archives must report password status, signature status, and recovery status.\n");
    write_text(corpus / "src" / "model.cpp",
               "#include <stdexcept>\n\n"
               "void check_model_hash(bool metadata_matches) {\n"
               "    if (!metadata_matches) throw std::runtime_error(\"model hash mismatch\");\n"
               "}\n");
}

std::string render_markdown(const halo::json& report) {
    std::ostringstream out;
    out << "# Native Search Without Extraction\n\n";
    out << "Date: " << report["date"].get<std::string>() << ". Built and run by `halo_bench_search`; Python not imported.\n\n";
    out << "Pack flags: `" << report["pack_flags"].get<std::string>() << "`. Bytes consulted include rereads.\n\n";
    out << "| query | archive bytes | bytes consulted | ratio | extraction required | verified |\n";
    out << "|---|---:|---:|---:|:---:|:---:|\n";
    out << "| " << report["query"].get<std::string>() << " | "
        << report["archive_size"].get<std::uint64_t>() << " | "
        << report["bytes_consulted"].get<std::uint64_t>() << " | "
        << std::fixed << std::setprecision(2) << (report["bytes_ratio"].get<double>() * 100.0) << "% | "
        << (report["extraction_required"].get<bool>() ? "yes" : "no") << " | "
        << (report["verified"].get<bool>() ? "OK" : "FAIL") << " |\n\n";
    out << "Native result paths: `" << report["native_paths"].dump() << "`\n\n";
    out << "Scan baseline paths: `" << report["scan_paths"].dump() << "`\n\n";
    out << (report["verified"].get<bool>() ? "Functional search matched the scan baseline. " : "Functional search failed to match the scan baseline. ");
    out << "This tiny demo does not prove a `<1% bytes read` headline.\n";
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path self = argc > 0 ? fs::path(argv[0]) : fs::path("halo_bench_search");
        fs::path repo = fs::current_path();
        fs::path out_json = repo / "benchmarks" / "native-search-without-extract.json";
        fs::path out_md = repo / "benchmarks" / "native-search-without-extract.md";
        std::string query = "model hash mismatch";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else if (arg == "--query" && i + 1 < argc) query = argv[++i];
            else throw std::runtime_error("usage: halo_bench_search [--repo REPO] [--query TEXT] [--json OUT.json] [--md OUT.md]");
        }

        const fs::path work = fs::temp_directory_path() / ("halo-native-search-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const fs::path corpus = work / "search-demo";
        fs::create_directories(corpus);
        build_demo_corpus(corpus);

        const fs::path halo_cli = fs::absolute(self).parent_path() / "halo_cli";
        const fs::path archive = work / "search-demo.halo";
        const std::string pack_flags = "--codec raw --index --index-budget-floor 4096";
        const auto t0 = std::chrono::steady_clock::now();
        run_shell(shell_quote(halo_cli) + " pack " + shell_quote(corpus) + " " + shell_quote(archive) + " " + pack_flags + " >/dev/null");
        const auto pack_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto query_raw = capture_shell(shell_quote(halo_cli) + " query " + shell_quote(archive) + " " + shell_quote_text(query) + " --limit 10");
        const auto query_json = halo::json::parse(query_raw);

        std::set<std::string> native_paths;
        for (const auto& row : query_json.value("results", halo::json::array())) {
            native_paths.insert(row.value("path", std::string()));
        }
        const auto scan_paths = scan_corpus(corpus, query);
        halo::json native_json = halo::json::array();
        for (const auto& path : native_paths) native_json.push_back(path);
        halo::json scan_json = halo::json::array();
        for (const auto& path : scan_paths) scan_json.push_back(path);

        const auto bytes = query_json["bytes_consulted"];
        const auto archive_size = bytes.value("archive_size", fs::file_size(archive));
        const auto consulted = bytes.at("total").get<std::uint64_t>();
        const bool extraction_required = query_json.value("extraction_required", true);
        const bool verified = !extraction_required && native_paths == scan_paths && !native_paths.empty();

        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
        localtime_r(&now, &tm);
        std::ostringstream date;
        date << std::put_time(&tm, "%Y-%m-%d");
        halo::json report = {
            {"date", date.str()},
            {"tool", "native/halo_bench_search.cpp"},
            {"python_used", false},
            {"query", query},
            {"pack_flags", pack_flags},
            {"raw_bytes", tree_raw_bytes(corpus)},
            {"archive_size", archive_size},
            {"pack_s", pack_s},
            {"bytes_consulted", consulted},
            {"bytes_ratio", archive_size == 0 ? 0.0 : static_cast<double>(consulted) / static_cast<double>(archive_size)},
            {"extraction_required", extraction_required},
            {"native_paths", native_json},
            {"scan_paths", scan_json},
            {"verified", verified},
        };
        write_text(out_json, report.dump(2) + "\n");
        write_text(out_md, render_markdown(report));
        fs::remove_all(work);
        std::cout << "wrote " << out_json << "\n";
        std::cout << "wrote " << out_md << "\n";
        return verified ? 0 : 1;
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_search: " << exc.what() << "\n";
        return 1;
    }
}
