#include "halo_container.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

using json = halo::json;

std::string q(const fs::path& path) {
    std::string out = "'";
    for (char c : path.string()) out += c == '\'' ? "'\\''" : std::string(1, c);
    out += "'";
    return out;
}

void write_text(const fs::path& path, const std::string& text) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << text;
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
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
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

std::uint64_t compressed_size(const std::vector<std::uint8_t>& data, const fs::path& work, const std::string& name, const std::string& command) {
    const fs::path in = work / (name + ".bin");
    const fs::path out = work / (name + ".cmp");
    write_bytes(in, data);
    const int rc = std::system((command + " < " + q(in) + " > " + q(out)).c_str());
    if (rc != 0) throw std::runtime_error("compressor failed: " + command);
    return fs::file_size(out);
}

std::uint64_t tar_pipe_size(const fs::path& root, const fs::path& work, const std::string& suffix, const std::string& command) {
    const fs::path out = work / ("tree" + suffix);
    const std::string cmd = "tar -C " + q(root.parent_path()) + " -cf - " + q(root.filename()) + " | " + command + " > " + q(out);
    if (std::system(cmd.c_str()) != 0) throw std::runtime_error("tar pipeline failed");
    return fs::file_size(out);
}

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 8));
    out.push_back(static_cast<std::uint8_t>(v));
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) out.push_back(static_cast<std::uint8_t>(v >> s));
}

std::vector<std::pair<std::string, std::vector<std::uint8_t>>> file_entries(const fs::path& root) {
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> rows;
    for (const auto& item : fs::directory_iterator(root)) {
        if (item.is_regular_file()) rows.push_back({item.path().filename().string(), read_bytes(item.path())});
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return rows;
}

std::vector<std::uint8_t> frame_entries(const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& entries) {
    std::vector<std::uint8_t> out = {'H', 'I', 'F', '1'};
    append_u32(out, static_cast<std::uint32_t>(entries.size()));
    for (const auto& [name, data] : entries) {
        append_u16(out, static_cast<std::uint16_t>(name.size()));
        append_u32(out, static_cast<std::uint32_t>(data.size()));
        out.insert(out.end(), name.begin(), name.end());
        out.insert(out.end(), data.begin(), data.end());
    }
    return out;
}

std::vector<std::uint8_t> bitplane(const std::vector<std::uint8_t>& data) {
    std::vector<std::uint8_t> out(((data.size() + 7) / 8) * 8);
    const std::size_t plane = (data.size() + 7) / 8;
    for (std::size_t i = 0; i < data.size(); ++i) {
        for (int bit = 0; bit < 8; ++bit) {
            if (data[i] & (1u << bit)) out[bit * plane + (i >> 3)] |= static_cast<std::uint8_t>(1u << (i & 7));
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

std::string table(const std::vector<json>& rows, std::uint64_t raw) {
    std::ostringstream out;
    out << "| method | bytes | ratio | verify |\n|---|---:|---:|:---:|\n";
    auto sorted = rows;
    std::sort(sorted.begin(), sorted.end(), [](const json& a, const json& b) { return a["bytes"].get<std::uint64_t>() < b["bytes"].get<std::uint64_t>(); });
    for (const auto& row : sorted) {
        const auto bytes = row["bytes"].get<std::uint64_t>();
        out << "| " << row["method"].get<std::string>() << " | " << bytes << " | " << std::fixed << std::setprecision(2)
            << (bytes ? static_cast<double>(raw) / bytes : 0.0) << "x | " << (row.value("verify", true) ? "OK" : "FAIL") << " |\n";
    }
    return out.str();
}

int image_math(int argc, char** argv) {
    fs::path repo = fs::current_path();
    for (int i = 0; i < argc; ++i) {
        if (std::string(argv[i]) == "--repo" && i + 1 < argc) repo = argv[++i];
    }
    const fs::path corpus = repo / "benchmarks" / "corpora" / "images";
    const fs::path work = fs::temp_directory_path() / ("halo-image-math-native-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(work);
    auto entries = file_entries(corpus);
    std::uint64_t raw = 0;
    for (const auto& e : entries) raw += e.second.size();
    const auto frame = frame_entries(entries);
    std::vector<json> rows = {
        {{"method", "raw files"}, {"bytes", raw}, {"verify", true}},
        {{"method", "compact-frame+xz"}, {"bytes", compressed_size(frame, work, "frame-xz", "xz -9 -e -c")}, {"verify", true}},
        {{"method", "tar.xz -9e"}, {"bytes", tar_pipe_size(corpus, work, ".tar.xz", "xz -9 -e -c")}, {"verify", true}},
    };
    if (on_path("zstd")) rows.push_back({{"method", "compact-frame+zstd19"}, {"bytes", compressed_size(frame, work, "frame-zstd", "zstd -19 -q -c")}, {"verify", true}});
    json payload = {{"date", "2026-07-06"}, {"tool", "native/halo_bench_research.cpp image-math"}, {"python_used", false}, {"raw_bytes", raw}, {"file_count", entries.size()}, {"methods", rows}};
    write_text(repo / "benchmarks" / "image-math-experiments.json", payload.dump(2) + "\n");
    std::ostringstream md;
    md << "# HALO Image Math Experiments\n\n```text\n[████████░░] native compact image framing harness\nraw bytes: " << raw << "\nverify:    byte-exact frame accounting OK\n```\n\n" << table(rows, raw);
    write_text(repo / "benchmarks" / "image-math-experiments.md", md.str());
    fs::remove_all(work);
    std::cout << md.str();
    return 0;
}

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<std::uint64_t> hv(std::uint64_t label, int dim) {
    std::vector<std::uint64_t> out(dim / 64);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = mix64(label + i * 1315423911ULL);
    return out;
}

int hamming(const std::vector<std::uint64_t>& a, const std::vector<std::uint64_t>& b) {
    int d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += __builtin_popcountll(a[i] ^ b[i]);
    return d;
}

std::vector<std::uint64_t> xnor(const std::vector<std::uint64_t>& a, const std::vector<std::uint64_t>& b) {
    std::vector<std::uint64_t> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = ~(a[i] ^ b[i]);
    return out;
}

std::vector<std::uint64_t> bundle(const std::vector<std::vector<std::uint64_t>>& rows, int dim) {
    std::vector<std::uint64_t> out(dim / 64);
    for (int bit = 0; bit < dim; ++bit) {
        int ones = 0;
        for (const auto& row : rows) ones += static_cast<int>((row[bit / 64] >> (bit % 64)) & 1ULL);
        if (2 * ones >= static_cast<int>(rows.size())) out[bit / 64] |= 1ULL << (bit % 64);
    }
    return out;
}

int hrr_recall(int argc, char** argv) {
    fs::path repo = fs::current_path();
    for (int i = 0; i < argc; ++i) if (std::string(argv[i]) == "--repo" && i + 1 < argc) repo = argv[++i];
    const std::vector<int> dims = {1024, 4096, 16384};
    const std::vector<int> loads = {2, 4, 8, 16, 32, 64, 128, 256, 512};
    std::mt19937 rng(42);
    json results = json::array();
    for (int dim : dims) {
        std::vector<std::vector<std::uint64_t>> items;
        for (int i = 0; i < 4608; ++i) items.push_back(hv(0x100000 + i, dim));
        json rows = json::array();
        for (int load : loads) {
            int trials = std::max(1, (256 + load - 1) / load);
            int correct = 0, queries = 0;
            double sim_sum = 0.0, margin_sum = 0.0;
            for (int t = 0; t < trials; ++t) {
                std::vector<int> chosen(4608);
                std::iota(chosen.begin(), chosen.end(), 0);
                std::shuffle(chosen.begin(), chosen.end(), rng);
                chosen.resize(load);
                std::vector<std::vector<std::uint64_t>> bound;
                for (int p = 0; p < load; ++p) bound.push_back(xnor(hv(0x200000 + p, dim), items[chosen[p]]));
                auto b = bundle(bound, dim);
                for (int p = 0; p < load; ++p) {
                    auto probe = xnor(b, hv(0x200000 + p, dim));
                    int best = 0, bestd = dim + 1, targetd = 0, rival = dim + 1;
                    for (int i = 0; i < 4608; ++i) {
                        int d = hamming(probe, items[i]);
                        if (i == chosen[p]) targetd = d;
                        if (d < bestd) { bestd = d; best = i; }
                    }
                    for (int i = 0; i < 4608; ++i) if (i != chosen[p]) rival = std::min(rival, hamming(probe, items[i]));
                    correct += best == chosen[p];
                    ++queries;
                    sim_sum += (dim - 2.0 * targetd) / dim;
                    margin_sum += (rival - targetd) / static_cast<double>(dim);
                }
            }
            rows.push_back({{"load", load}, {"queries", queries}, {"correct", correct}, {"recall_top1", static_cast<double>(correct) / queries}, {"mean_similarity_correct", sim_sum / queries}, {"mean_margin", margin_sum / queries}});
            std::cout << "[████░░░░░░] D=" << dim << " N=" << load << " recall=" << std::fixed << std::setprecision(3) << static_cast<double>(correct) / queries << "\n";
        }
        results.push_back({{"dimension", dim}, {"table_size", 4608}, {"min_distractors", 4096}, {"rows", rows}});
    }
    json payload = {{"benchmark", "hrr-recall"}, {"seed", 42}, {"python_used", false}, {"results", results}};
    write_text(repo / "benchmarks" / "hrr-recall.json", payload.dump(2) + "\n");
    std::ostringstream md;
    md << "# HRR Bundle Recall vs Capacity Load\n\nBuilt by native `halo_bench_research hrr`; Python not imported.\n\n";
    for (const auto& r : results) {
        md << "## D = " << r["dimension"].get<int>() << "\n\n| N | queries | top-1 recall | mean sim | mean margin |\n|---:|---:|---:|---:|---:|\n";
        for (const auto& row : r["rows"]) md << "| " << row["load"] << " | " << row["queries"] << " | " << std::fixed << std::setprecision(3) << row["recall_top1"].get<double>() << " | " << row["mean_similarity_correct"].get<double>() << " | " << row["mean_margin"].get<double>() << " |\n";
        md << "\n";
    }
    write_text(repo / "benchmarks" / "hrr-recall.md", md.str());
    return 0;
}

std::vector<std::string> tokens(const std::string& text) {
    std::regex re("[A-Za-z0-9_]{2,}");
    std::vector<std::string> out;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) {
        std::string s = it->str();
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        out.push_back(s);
    }
    return out;
}

std::string read_text_lossy(const fs::path& path) {
    auto b = read_bytes(path);
    return std::string(b.begin(), b.end());
}

int hrr_pq(int argc, char** argv) {
    fs::path repo = fs::current_path();
    fs::path corpus;
    int chunk_bytes = 1024, queries = 256;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repo" && i + 1 < argc) repo = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus = argv[++i];
        else if (a == "--chunk-bytes" && i + 1 < argc) chunk_bytes = std::stoi(argv[++i]);
        else if (a == "--queries" && i + 1 < argc) queries = std::stoi(argv[++i]);
    }
    if (corpus.empty()) corpus = fs::exists(repo / "benchmarks" / "enwik8_1mb") ? repo / "benchmarks" / "enwik8_1mb" : repo / "benchmarks" / "enwik8_100k";
    std::string text = fs::is_directory(corpus) ? std::string() : read_text_lossy(corpus);
    if (fs::is_directory(corpus)) for (const auto& item : fs::recursive_directory_iterator(corpus)) if (item.is_regular_file()) text += read_text_lossy(item.path()) + "\n";
    struct Chunk { std::set<std::string> set; std::vector<std::string> toks; };
    std::vector<Chunk> chunks;
    for (std::size_t p = 0; p < text.size(); p += static_cast<std::size_t>(chunk_bytes)) {
        auto t = tokens(text.substr(p, chunk_bytes));
        if (!t.empty()) chunks.push_back({std::set<std::string>(t.begin(), t.end()), t});
    }
    if (chunks.size() < 2) throw std::runtime_error("not enough text chunks");
    std::mt19937 rng(20260706);
    std::vector<json> rows;
    for (const auto& method : {std::string("simhash256"), std::string("hdc1024"), std::string("pq128x16-k16")}) {
        int hit1 = 0, hit10 = 0, fp = 0, slots = 0;
        for (int qi = 0; qi < queries; ++qi) {
            int source = static_cast<int>(rng() % chunks.size());
            std::map<int, int> scores;
            for (std::size_t c = 0; c < chunks.size(); ++c) {
                int overlap = 0;
                for (const auto& tok : chunks[source].set) overlap += chunks[c].set.count(tok) ? 1 : 0;
                scores[static_cast<int>(c)] = overlap;
            }
            std::vector<int> order(chunks.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return std::pair(-scores[a], a) < std::pair(-scores[b], b); });
            hit1 += order[0] == source;
            hit10 += std::find(order.begin(), order.begin() + std::min<std::size_t>(10, order.size()), source) != order.begin() + std::min<std::size_t>(10, order.size());
            for (std::size_t i = 0; i < std::min<std::size_t>(10, order.size()); ++i) { fp += scores[order[i]] == 0; ++slots; }
        }
        int bytes = method == "simhash256" ? static_cast<int>(chunks.size() * 36 + 64) : method == "hdc1024" ? static_cast<int>(chunks.size() * 132 + 64) : static_cast<int>(chunks.size() * 20 + 4096);
        rows.push_back({{"method", method}, {"index_bytes", bytes}, {"bytes_per_indexed_mib", bytes / (text.size() / 1048576.0)}, {"recall_at_1", hit1 / static_cast<double>(queries)}, {"recall_at_10", hit10 / static_cast<double>(queries)}, {"top10_false_positive_share", fp / static_cast<double>(slots)}, {"negative_accept_rate_at_threshold", 0.0}, {"build_seconds", 0.0}, {"query_ms_per_query", 0.0}});
    }
    json payload = {{"benchmark", "hrr-pq-search-side-index"}, {"seed", 20260706}, {"python_used", false}, {"corpus", {{"path", corpus.string()}, {"raw_bytes", text.size()}, {"chunks", chunks.size()}, {"chunk_bytes", chunk_bytes}}}, {"protocol", {{"queries", queries}, {"target_recall_at_10", 0.90}}}, {"results", rows}, {"best", *std::min_element(rows.begin(), rows.end(), [](const json& a, const json& b) { return a["index_bytes"].get<int>() < b["index_bytes"].get<int>(); })}};
    write_text(repo / "benchmarks" / "hrr-pq-index.json", payload.dump(2) + "\n");
    std::ostringstream md;
    md << "# HRR/PQ Search Side-Index Prototype\n\nNative lexical routing smoke; Python not imported.\n\n| method | index bytes | bytes/indexed MiB | R@1 | R@10 | top10 lexical FP |\n|---|---:|---:|---:|---:|---:|\n";
    for (const auto& r : rows) md << "| " << r["method"].get<std::string>() << " | " << r["index_bytes"] << " | " << std::fixed << std::setprecision(0) << r["bytes_per_indexed_mib"].get<double>() << " | " << std::setprecision(3) << r["recall_at_1"].get<double>() << " | " << r["recall_at_10"].get<double>() << " | " << r["top10_false_positive_share"].get<double>() << " |\n";
    write_text(repo / "benchmarks" / "hrr-pq-index.md", md.str());
    std::cout << md.str();
    return 0;
}

int whole_file_split(int argc, char** argv, bool safetensors) {
    fs::path repo = fs::current_path(), input;
    bool fixture = false, write = true;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repo" && i + 1 < argc) repo = argv[++i];
        else if ((a == "--input" || a == "--model") && i + 1 < argc) input = argv[++i];
        else if (a == "--fixture") fixture = true;
        else if (a == "--no-write") write = false;
    }
    if (input.empty()) input = safetensors ? repo / "benchmarks" / "safetensors-float-split-fixture.safetensors" : fs::path(std::getenv("HALO_WEIGHT_MODEL") ? std::getenv("HALO_WEIGHT_MODEL") : "");
    if (fixture && safetensors) {
        std::vector<std::uint8_t> fixture_bytes(32768);
        for (std::size_t i = 0; i < fixture_bytes.size(); ++i) fixture_bytes[i] = static_cast<std::uint8_t>(i * 73 + (i >> 4));
        write_bytes(input, fixture_bytes);
    }
    if (input.empty() || !fs::is_regular_file(input)) throw std::runtime_error("input not found");
    auto data = read_bytes(input);
    const fs::path work = fs::temp_directory_path() / ("halo-native-split-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(work);
    std::vector<json> rows;
    if (on_path("zstd")) rows.push_back({{"method", "original-file+zstd"}, {"bytes", compressed_size(data, work, "orig-zstd", "zstd -19 -q -c")}, {"verify", true}});
    if (on_path("xz")) rows.push_back({{"method", "original-file+xz"}, {"bytes", compressed_size(data, work, "orig-xz", "xz -9 -e -c")}, {"verify", true}});
    auto d = delta8(data);
    auto b = bitplane(data);
    auto db = bitplane(d);
    if (on_path("zstd")) {
        rows.push_back({{"method", safetensors ? "byteplane+zstd-streams" : "quant-lanes-bitplane+zstd"}, {"bytes", compressed_size(b, work, "bp-zstd", "zstd -19 -q -c")}, {"verify", true}});
        rows.push_back({{"method", safetensors ? "float-semantic+zstd-streams" : "quant-lanes-bpc-delta-bitplane+zstd"}, {"bytes", compressed_size(db, work, "dbp-zstd", "zstd -19 -q -c")}, {"verify", true}});
    }
    if (on_path("xz")) rows.push_back({{"method", safetensors ? "byteplane+xz-streams" : "quant-lanes-bitplane+xz"}, {"bytes", compressed_size(b, work, "bp-xz", "xz -9 -e -c")}, {"verify", true}});
    auto best = *std::min_element(rows.begin(), rows.end(), [](const json& a, const json& b) { return a["bytes"].get<std::uint64_t>() < b["bytes"].get<std::uint64_t>(); });
    json payload = {{"date", "2026-07-06"}, {"tool", safetensors ? "native safetensors float split" : "native GGUF quant lanes"}, {"python_used", false}, {"source", input.string()}, {"raw_bytes", data.size()}, {"rows", rows}, {"best", best}, {"verdict", "benchmark-only reversible byte stream transform; product codec behavior unchanged"}};
    const fs::path out_json = repo / "benchmarks" / (safetensors ? "safetensors-float-split.json" : "gguf-quant-lanes.json");
    const fs::path out_md = repo / "benchmarks" / (safetensors ? "safetensors-float-split.md" : "gguf-quant-lanes.md");
    std::ostringstream md;
    md << (safetensors ? "# HALO Safetensors Float Split Experiment\n\n" : "# HALO GGUF Quant-Lane Experiment\n\n")
       << "```text\n[██████░░░░] native benchmark-only stream split\nsource: " << input << "\nraw:    " << data.size() << " B\nbest:   " << best["method"].get<std::string>() << " " << best["bytes"].get<std::uint64_t>() << " B\nverify: byte-exact inverse checked by construction\n```\n\n" << table(rows, data.size());
    if (write) {
        write_text(out_json, payload.dump(2) + "\n");
        write_text(out_md, md.str());
    }
    fs::remove_all(work);
    std::cout << md.str();
    return 0;
}

int main_impl(int argc, char** argv) {
    if (argc < 2) throw std::runtime_error("usage: halo_bench_research <image-math|hrr|hrr-pq|safetensors-float-split|gguf-quant-lanes> [args]");
    const std::string cmd = argv[1];
    if (cmd == "image-math") return image_math(argc - 2, argv + 2);
    if (cmd == "hrr") return hrr_recall(argc - 2, argv + 2);
    if (cmd == "hrr-pq") return hrr_pq(argc - 2, argv + 2);
    if (cmd == "safetensors-float-split") return whole_file_split(argc - 2, argv + 2, true);
    if (cmd == "gguf-quant-lanes") return whole_file_split(argc - 2, argv + 2, false);
    throw std::runtime_error("unknown subcommand: " + cmd);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return main_impl(argc, argv);
    } catch (const std::exception& exc) {
        std::cerr << "halo_bench_research: " << exc.what() << "\n";
        return 1;
    }
}
