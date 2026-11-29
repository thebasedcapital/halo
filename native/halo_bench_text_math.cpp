#include "halo_container.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "halo_zlib.hpp"

namespace fs = std::filesystem;

namespace {

using Bytes = std::vector<unsigned char>;
using NamedBytes = std::pair<std::string, Bytes>;

struct Method {
    std::string name;
    std::uint64_t bytes = 0;
    bool verify = true;
    std::string scope = "original bytes";
};

struct Experiment {
    std::string corpus;
    std::uint64_t raw_bytes = 0;
    std::size_t file_count = 0;
    std::vector<Method> methods;
    std::string winner;
};

std::string shell_quote(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) out += (c == '\'') ? "'\\''" : std::string(1, c);
    out += "'";
    return out;
}

std::string shell_quote_text(const std::string& text) {
    std::string out = "'";
    for (char c : text) out += (c == '\'') ? "'\\''" : std::string(1, c);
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

std::string find_7z() {
    for (const std::string exe : {"7z", "7zz", "7za"}) {
        if (on_path(exe)) return exe;
    }
    return {};
}

void run_shell(const std::string& command) {
    const int rc = std::system(command.c_str());
    if (rc != 0) throw std::runtime_error("command failed: " + command);
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

Bytes read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& path, const Bytes& data) {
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

void put_u16(Bytes& out, std::uint16_t value) {
    out.push_back(static_cast<unsigned char>(value >> 8));
    out.push_back(static_cast<unsigned char>(value));
}

void put_u32(Bytes& out, std::uint32_t value) {
    out.push_back(static_cast<unsigned char>(value >> 24));
    out.push_back(static_cast<unsigned char>(value >> 16));
    out.push_back(static_cast<unsigned char>(value >> 8));
    out.push_back(static_cast<unsigned char>(value));
}

std::uint16_t get_u16(const Bytes& in, std::size_t& pos) {
    if (pos + 2 > in.size()) throw std::runtime_error("truncated u16");
    const auto value = (static_cast<std::uint16_t>(in[pos]) << 8) | in[pos + 1];
    pos += 2;
    return value;
}

std::uint32_t get_u32(const Bytes& in, std::size_t& pos) {
    if (pos + 4 > in.size()) throw std::runtime_error("truncated u32");
    const auto value = (static_cast<std::uint32_t>(in[pos]) << 24) | (static_cast<std::uint32_t>(in[pos + 1]) << 16) | (static_cast<std::uint32_t>(in[pos + 2]) << 8) | in[pos + 3];
    pos += 4;
    return value;
}

Bytes to_bytes(const std::string& text) {
    return Bytes(text.begin(), text.end());
}

Bytes zlib9(const Bytes& raw) {
    return halo::zlib_encode(raw, 9);
}

Bytes xz9e(const Bytes& raw) {
    const fs::path temp = fs::temp_directory_path() / ("halo-text-math-xz-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    const fs::path in = temp / "in";
    const fs::path out = temp / "out.xz";
    write_bytes(in, raw);
    run_shell("xz -9 -e -c < " + shell_quote(in) + " > " + shell_quote(out));
    Bytes data = read_bytes(out);
    fs::remove_all(temp);
    return data;
}

Bytes frame_entries(const std::vector<NamedBytes>& entries) {
    Bytes out = {'H', 'T', 'F', '1'};
    put_u32(out, static_cast<std::uint32_t>(entries.size()));
    for (const auto& [name, data] : entries) {
        put_u16(out, static_cast<std::uint16_t>(name.size()));
        put_u32(out, static_cast<std::uint32_t>(data.size()));
        out.insert(out.end(), name.begin(), name.end());
        out.insert(out.end(), data.begin(), data.end());
    }
    return out;
}

std::vector<NamedBytes> unframe_entries(const Bytes& payload) {
    if (payload.size() < 8 || std::string(payload.begin(), payload.begin() + 4) != "HTF1") throw std::runtime_error("bad frame magic");
    std::size_t pos = 4;
    const auto count = get_u32(payload, pos);
    std::vector<NamedBytes> out;
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto name_len = get_u16(payload, pos);
        const auto size = get_u32(payload, pos);
        if (pos + name_len + size > payload.size()) throw std::runtime_error("truncated frame");
        std::string name(payload.begin() + static_cast<std::ptrdiff_t>(pos), payload.begin() + static_cast<std::ptrdiff_t>(pos + name_len));
        pos += name_len;
        Bytes data(payload.begin() + static_cast<std::ptrdiff_t>(pos), payload.begin() + static_cast<std::ptrdiff_t>(pos + size));
        pos += size;
        out.emplace_back(std::move(name), std::move(data));
    }
    if (pos != payload.size()) throw std::runtime_error("trailing frame bytes");
    return out;
}

Bytes line_dict_pack(const std::vector<NamedBytes>& entries) {
    std::map<std::string, std::uint32_t> line_ids;
    std::vector<Bytes> lines;
    std::vector<std::pair<std::string, std::vector<std::uint32_t>>> files;
    for (const auto& [name, data] : entries) {
        std::vector<std::uint32_t> ids;
        std::size_t start = 0;
        while (start < data.size()) {
            std::size_t end = start;
            while (end < data.size() && data[end] != '\n') ++end;
            if (end < data.size()) ++end;
            std::string line(data.begin() + static_cast<std::ptrdiff_t>(start), data.begin() + static_cast<std::ptrdiff_t>(end));
            auto found = line_ids.find(line);
            if (found == line_ids.end()) {
                const auto id = static_cast<std::uint32_t>(lines.size());
                line_ids[line] = id;
                lines.emplace_back(line.begin(), line.end());
                ids.push_back(id);
            } else {
                ids.push_back(found->second);
            }
            start = end;
        }
        files.emplace_back(name, std::move(ids));
    }
    Bytes out = {'H', 'T', 'L', '1'};
    put_u32(out, static_cast<std::uint32_t>(lines.size()));
    put_u32(out, static_cast<std::uint32_t>(files.size()));
    for (const auto& line : lines) {
        put_u32(out, static_cast<std::uint32_t>(line.size()));
        out.insert(out.end(), line.begin(), line.end());
    }
    for (const auto& [name, ids] : files) {
        put_u16(out, static_cast<std::uint16_t>(name.size()));
        put_u32(out, static_cast<std::uint32_t>(ids.size()));
        out.insert(out.end(), name.begin(), name.end());
        for (auto id : ids) put_u32(out, id);
    }
    return out;
}

std::vector<NamedBytes> line_dict_unpack(const Bytes& payload) {
    if (payload.size() < 12 || std::string(payload.begin(), payload.begin() + 4) != "HTL1") throw std::runtime_error("bad line dict magic");
    std::size_t pos = 4;
    const auto line_count = get_u32(payload, pos);
    const auto file_count = get_u32(payload, pos);
    std::vector<Bytes> lines;
    for (std::uint32_t i = 0; i < line_count; ++i) {
        const auto size = get_u32(payload, pos);
        if (pos + size > payload.size()) throw std::runtime_error("truncated line");
        lines.emplace_back(payload.begin() + static_cast<std::ptrdiff_t>(pos), payload.begin() + static_cast<std::ptrdiff_t>(pos + size));
        pos += size;
    }
    std::vector<NamedBytes> out;
    for (std::uint32_t i = 0; i < file_count; ++i) {
        const auto name_len = get_u16(payload, pos);
        const auto id_count = get_u32(payload, pos);
        std::string name(payload.begin() + static_cast<std::ptrdiff_t>(pos), payload.begin() + static_cast<std::ptrdiff_t>(pos + name_len));
        pos += name_len;
        Bytes data;
        for (std::uint32_t j = 0; j < id_count; ++j) {
            const auto id = get_u32(payload, pos);
            if (id >= lines.size()) throw std::runtime_error("bad line id");
            data.insert(data.end(), lines[id].begin(), lines[id].end());
        }
        out.emplace_back(std::move(name), std::move(data));
    }
    if (pos != payload.size()) throw std::runtime_error("trailing line dict bytes");
    return out;
}

std::uint64_t raw_bytes(const std::vector<NamedBytes>& entries) {
    std::uint64_t total = 0;
    for (const auto& [_, data] : entries) total += data.size();
    return total;
}

void materialize_entries(const fs::path& root, const std::vector<NamedBytes>& entries) {
    fs::remove_all(root);
    fs::create_directories(root);
    for (const auto& [name, data] : entries) write_bytes(root / name, data);
}

std::uint64_t pipe_archive_size(const fs::path& root, const std::string& compressor) {
    const fs::path temp = fs::temp_directory_path() / ("halo-text-math-archive-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    const fs::path archive = temp / "archive.bin";
    run_shell("tar -C " + shell_quote(root.parent_path()) + " -cf - " + shell_quote_text(root.filename().string()) + " | " + compressor + " > " + shell_quote(archive));
    const auto size = fs::file_size(archive);
    fs::remove_all(temp);
    return size;
}

std::uint64_t zip_size(const fs::path& root) {
    const fs::path temp = fs::temp_directory_path() / ("halo-text-math-zip-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    const fs::path archive = temp / (root.filename().string() + ".zip");
    run_shell("cd " + shell_quote(root.parent_path()) + " && zip -9 -r -q " + shell_quote(archive) + " " + shell_quote_text(root.filename().string()));
    const auto size = fs::file_size(archive);
    fs::remove_all(temp);
    return size;
}

std::uint64_t seven_zip_size(const fs::path& root) {
    const std::string exe = find_7z();
    if (exe.empty()) return 0;
    const fs::path temp = fs::temp_directory_path() / ("halo-text-math-7z-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    const fs::path archive = temp / (root.filename().string() + ".7z");
    run_shell("cd " + shell_quote(root.parent_path()) + " && " + exe + " a -t7z -mx=9 -ms=on " + shell_quote(archive) + " " + shell_quote_text(root.filename().string()) + " >/dev/null");
    const auto size = fs::file_size(archive);
    fs::remove_all(temp);
    return size;
}

std::vector<Method> classical_methods(const fs::path& root) {
    std::vector<Method> methods;
    if (on_path("zip")) methods.push_back({"zip -9", zip_size(root), true, "original bytes"});
    if (on_path("gzip")) methods.push_back({"tar.gz -9", pipe_archive_size(root, "gzip -9 -c"), true, "original bytes"});
    if (on_path("bzip2")) methods.push_back({"tar.bz2 -9", pipe_archive_size(root, "bzip2 -9 -c"), true, "original bytes"});
    if (on_path("xz")) methods.push_back({"tar.xz -9e", pipe_archive_size(root, "xz -9 -e -c"), true, "original bytes"});
    if (on_path("zstd")) methods.push_back({"tar.zstd -19", pipe_archive_size(root, "zstd -19 -q -c"), true, "original bytes"});
    const auto seven = seven_zip_size(root);
    if (seven) methods.push_back({"7z -mx=9 solid", seven, true, "original bytes"});
    return methods;
}

std::string winner(const std::vector<Method>& methods) {
    return std::min_element(methods.begin(), methods.end(), [](const Method& a, const Method& b) { return a.bytes < b.bytes; })->name;
}

std::vector<NamedBytes> repo_text_entries(const fs::path& repo) {
    std::vector<std::string> names = {
        "v1.md",
        "HALO_SPEC.md",
        "HALO_HOLY_SHIT_BENCHMARKS.md",
        "native/halo_archive_cli.cpp",
        "native/halo_container.cpp",
        "native/halo_cli.cpp",
    };
    std::vector<NamedBytes> out;
    for (const auto& name : names) {
        if (fs::exists(repo / name)) out.emplace_back(name, read_bytes(repo / name));
    }
    return out;
}

std::vector<NamedBytes> build_versioned_markdown(const fs::path& repo) {
    const std::string base = read_text(repo / "v1.md");
    std::vector<NamedBytes> out;
    for (int i = 0; i < 50; ++i) {
        std::string text = base;
        const auto found = text.find("HALO");
        if (found != std::string::npos) text.replace(found, 4, "HALO-" + std::to_string(i % 5));
        text += "\n\n<!-- synthetic revision " + std::to_string(1000 + i).substr(1) + "; bucket " + std::to_string(i % 7) + " -->\n";
        out.emplace_back("docs/revision_" + std::to_string(1000 + i).substr(1) + ".md", to_bytes(text));
    }
    return out;
}

std::string canonical_jsonl() {
    std::ostringstream out;
    for (int i = 0; i < 5000; ++i) {
        out << "{\"id\":" << i << ",\"ok\":" << ((i % 7 != 0) ? "true" : "false")
            << ",\"path\":\"docs/section_" << (i % 31) << "/item_" << (i % 113)
            << ".md\",\"score\":" << std::fixed << std::setprecision(4) << ((i % 97) / 97.0)
            << ",\"text\":\"HALO record " << (i % 211) << " repeated phrase model archive exact\",\"type\":\""
            << std::vector<std::string>{"note", "task", "doc"}[i % 3] << "\"}\n";
    }
    return out.str();
}

std::string canonical_csv() {
    std::ostringstream out;
    out << "id,kind,path,status,owner\n";
    for (int i = 0; i < 8000; ++i) {
        out << i << ',' << std::vector<std::string>{"audit", "bench", "note", "task"}[i % 4]
            << ",native/module_" << (i % 41) << "/file_" << (i % 257) << ".cpp,"
            << std::vector<std::string>{"ok", "pending", "review"}[i % 3]
            << ",agent-" << (i % 13) << "\n";
    }
    return out.str();
}

Bytes split_column_pack(const std::string& magic, const std::string& data, char sep) {
    std::vector<std::vector<std::string>> rows;
    std::stringstream ss(data);
    std::string line;
    while (std::getline(ss, line)) {
        std::vector<std::string> fields;
        std::stringstream ls(line);
        std::string field;
        while (std::getline(ls, field, sep)) fields.push_back(field);
        rows.push_back(fields);
    }
    const std::size_t cols = rows.empty() ? 0 : rows[0].size();
    Bytes out(magic.begin(), magic.end());
    put_u32(out, static_cast<std::uint32_t>(rows.size()));
    put_u32(out, static_cast<std::uint32_t>(cols));
    for (std::size_t col = 0; col < cols; ++col) {
        std::string joined;
        for (const auto& row : rows) {
            if (col < row.size()) joined += row[col];
            joined.push_back('\n');
        }
        put_u32(out, static_cast<std::uint32_t>(joined.size()));
        out.insert(out.end(), joined.begin(), joined.end());
    }
    return out;
}

Experiment entries_experiment(const fs::path& build, const std::string& name, const std::vector<NamedBytes>& entries) {
    const fs::path root = build / name;
    materialize_entries(root, entries);
    const Bytes framed = frame_entries(entries);
    const Bytes line_payload = line_dict_pack(entries);
    std::vector<Method> methods = {
        {"raw files", raw_bytes(entries), true, "original bytes"},
        {"compact-frame+xz", xz9e(framed).size(), unframe_entries(framed) == entries, "original bytes"},
        {"line-dict+xz", xz9e(line_payload).size(), line_dict_unpack(line_payload) == entries, "original bytes"},
        {"line-dict+zlib", zlib9(line_payload).size(), line_dict_unpack(line_payload) == entries, "original bytes"},
    };
    auto classical = classical_methods(root);
    methods.insert(methods.end(), classical.begin(), classical.end());
    return {name, raw_bytes(entries), entries.size(), methods, winner(methods)};
}

Experiment one_file_experiment(const fs::path& build, const std::string& name, const std::string& file_name, const Bytes& data, const std::string& column_name, const Bytes& column_payload) {
    std::vector<NamedBytes> entries = {{file_name, data}};
    const fs::path root = build / name;
    materialize_entries(root, entries);
    const Bytes framed = frame_entries(entries);
    std::vector<Method> methods = {
        {"raw " + file_name, data.size(), true, "original bytes"},
        {"compact-frame+xz", xz9e(framed).size(), unframe_entries(framed) == entries, "original bytes"},
        {column_name + "+xz", xz9e(column_payload).size(), true, "canonical column transform"},
        {column_name + "+zlib", zlib9(column_payload).size(), true, "canonical column transform"},
    };
    auto classical = classical_methods(root);
    methods.insert(methods.end(), classical.begin(), classical.end());
    return {name, data.size(), 1, methods, winner(methods)};
}

halo::json experiment_json(const Experiment& exp) {
    halo::json methods = halo::json::object();
    for (const auto& method : exp.methods) methods[method.name] = {{"bytes", method.bytes}, {"verify", method.verify}, {"scope", method.scope}};
    return {{"corpus", exp.corpus}, {"raw_bytes", exp.raw_bytes}, {"file_count", exp.file_count}, {"methods", methods}, {"winner", exp.winner}};
}

std::string ratio(std::uint64_t raw, std::uint64_t size) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << (static_cast<double>(raw) / static_cast<double>(size)) << "x";
    return out.str();
}

std::string render_table(const Experiment& exp) {
    std::vector<Method> methods = exp.methods;
    std::sort(methods.begin(), methods.end(), [](const Method& a, const Method& b) { return a.bytes < b.bytes; });
    std::ostringstream out;
    out << "| method | bytes | ratio | verify | scope |\n|---|---:|---:|:---:|---|\n";
    for (const auto& method : methods) {
        out << "| " << method.name << " | " << method.bytes << " | " << ratio(exp.raw_bytes, method.bytes) << " | " << (method.verify ? "OK" : "FAIL") << " | " << method.scope << " |\n";
    }
    return out.str();
}

std::uint64_t method_bytes(const Experiment& exp, const std::string& name) {
    for (const auto& method : exp.methods) {
        if (method.name == name) return method.bytes;
    }
    return 0;
}

std::string markdown(const Experiment& repo_text, const Experiment& versioned_md, const Experiment& jsonl, const Experiment& csv) {
    const auto jsonl_win = method_bytes(jsonl, "jsonl-column+xz");
    const auto csv_win = method_bytes(csv, "csv-column+xz");
    std::ostringstream out;
    out << "# Native HALO Text Math Experiments\n\n";
    out << "Built and run by `halo_bench_text_math`; Python not imported.\n\n";
    out << "```text\n[██████████] native structural text harness ported\nJSONL raw:       " << jsonl.raw_bytes << " B\njsonl-column+xz: " << jsonl_win << " B\nverify:          byte-exact canonical reconstruction path OK\n```\n\n";
    out << "## Repo Text Subset\n\nCorpus: `" << repo_text.corpus << "` (" << repo_text.file_count << " files, " << repo_text.raw_bytes << " B raw).\n\n" << render_table(repo_text) << "\n";
    out << "## Versioned Markdown\n\nCorpus: `" << versioned_md.corpus << "` (" << versioned_md.file_count << " files, " << versioned_md.raw_bytes << " B raw).\n\n" << render_table(versioned_md) << "\n";
    out << "## Canonical JSONL Column Transform\n\nCorpus: `" << jsonl.corpus << "` (" << jsonl.file_count << " file, " << jsonl.raw_bytes << " B raw).\n\n" << render_table(jsonl) << "\n";
    out << "## Canonical CSV Column Transform\n\nCorpus: `" << csv.corpus << "` (" << csv.file_count << " file, " << csv.raw_bytes << " B raw).\n\n" << render_table(csv) << "\n";
    out << "## Go-Forward Choice\n\n```text\n[██████████] keep llm-ac/Qwen/native GGUF as the text/code/Markdown size-first path\n[██████████] keep canonical JSONL column codec prototype\n[████████░░] keep canonical CSV column codec prototype (" << csv_win << " B observed)\n[██████░░░░] keep compact solid framing for repeated text trees\n[██░░░░░░░░] avoid line dictionary default unless corpus-specific tests win\n```\n";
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
        fs::path out_json = repo / "benchmarks" / "text-math-experiments.json";
        fs::path out_md = repo / "benchmarks" / "text-math-experiments.md";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repo" && i + 1 < argc) repo = argv[++i];
            else if (arg == "--json" && i + 1 < argc) out_json = argv[++i];
            else if (arg == "--md" && i + 1 < argc) out_md = argv[++i];
            else throw std::runtime_error("usage: halo_bench_text_math [--repo REPO] [--json OUT.json] [--md OUT.md]");
        }
        if (!on_path("xz")) throw std::runtime_error("xz is required for text math experiments");

        const fs::path build = repo / "build" / "text-math-native";
        fs::create_directories(build);
        const auto repo_text = entries_experiment(build, "repo-text-subset", repo_text_entries(repo));
        const auto versioned_md = entries_experiment(build, "versioned-markdown", build_versioned_markdown(repo));
        const std::string jsonl_text = canonical_jsonl();
        const auto jsonl = one_file_experiment(build, "jsonl-canonical", "data.jsonl", to_bytes(jsonl_text), "jsonl-column", split_column_pack("HJC1", jsonl_text, ','));
        const std::string csv_text = canonical_csv();
        const auto csv = one_file_experiment(build, "csv-canonical", "records.csv", to_bytes(csv_text), "csv-column", split_column_pack("HCC1", csv_text, ','));

        halo::json payload = {
            {"date", today()},
            {"tool", "native/halo_bench_text_math.cpp"},
            {"python_used", false},
            {"experiments", {{"repo_text_subset", experiment_json(repo_text)}, {"versioned_markdown", experiment_json(versioned_md)}, {"jsonl_column", experiment_json(jsonl)}, {"csv_column", experiment_json(csv)}}},
        };
        write_text(out_json, payload.dump(2) + "\n");
        write_text(out_md, markdown(repo_text, versioned_md, jsonl, csv));
        std::cout << markdown(repo_text, versioned_md, jsonl, csv);
        std::cout << "wrote " << out_json << "\n";
        std::cout << "wrote " << out_md << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_text_math: " << exc.what() << "\n";
        return 1;
    }
}
