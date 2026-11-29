#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "halo_zlib.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kMaxTotalBytes = 50ull * 1024ull * 1024ull;

struct FileEntry {
    std::string name;
    std::vector<unsigned char> data;
};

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
                if (c < 0x20) {
                    out << "\\u";
                    constexpr char hex[] = "0123456789abcdef";
                    out << "00" << hex[(c >> 4) & 0xf] << hex[c & 0xf];
                } else {
                    out << c;
                }
        }
    }
    return out.str();
}

std::vector<unsigned char> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), {});
}

void write_file(const fs::path& path, const std::vector<unsigned char>& data) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

std::string safe_name(const std::string& raw) {
    std::string base = fs::path(raw).filename().string();
    auto first = base.find_first_not_of(" \t\r\n.");
    base = first == std::string::npos ? "" : base.substr(first);
    static const std::regex unsafe("[^A-Za-z0-9._-]+");
    base = std::regex_replace(base, unsafe, "_");
    while (!base.empty() && (base.back() == '.' || base.back() == ' ')) base.pop_back();
    if (base.empty() || base == "." || base == "..") base = "upload.bin";
    if (base.size() > 200) base.resize(200);
    return base.empty() ? "upload.bin" : base;
}

std::vector<FileEntry> unique_safe_files(const std::vector<FileEntry>& files) {
    std::vector<FileEntry> out;
    std::vector<std::string> used;
    for (const auto& file : files) {
        const std::string base = safe_name(file.name);
        std::string cand = base;
        int i = 1;
        while (std::find(used.begin(), used.end(), cand) != used.end()) {
            ++i;
            const auto dot = base.rfind('.');
            cand = dot == std::string::npos ? base + "-" + std::to_string(i)
                                            : base.substr(0, dot) + "-" + std::to_string(i) + base.substr(dot);
        }
        used.push_back(cand);
        out.push_back({cand, file.data});
    }
    return out;
}

struct TempDir {
    fs::path path;
    TempDir() {
        std::string templ = (fs::temp_directory_path() / "halo-demo-XXXXXX").string();
        std::vector<char> buf(templ.begin(), templ.end());
        buf.push_back('\0');
        char* made = mkdtemp(buf.data());
        if (!made) throw std::runtime_error(std::string("mkdtemp failed: ") + std::strerror(errno));
        path = made;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

int run_command(const std::vector<std::string>& args, const fs::path& cwd = {}) {
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    if (pid == 0) {
        if (!cwd.empty() && chdir(cwd.c_str()) != 0) _exit(127);
        std::vector<char*> argv;
        for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("waitpid failed: ") + std::strerror(errno));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

std::optional<std::uint64_t> zip_size(const std::vector<FileEntry>& files) {
    TempDir tmp;
    for (const auto& file : files) write_file(tmp.path / "in" / file.name, file.data);
    std::vector<std::string> args = {"zip", "-9", "-q", "-r", (tmp.path / "out.zip").string(), "."};
    if (run_command(args, tmp.path / "in") != 0) return std::nullopt;
    return fs::file_size(tmp.path / "out.zip");
}

std::optional<std::uint64_t> tar_xz_size(const std::vector<FileEntry>& files) {
    TempDir tmp;
    for (const auto& file : files) write_file(tmp.path / "in" / file.name, file.data);
    const fs::path out = tmp.path / "out.tar.xz";
    std::string cmd = "tar -cf - -C '" + (tmp.path / "in").string() + "' . | xz -9 -e -c > '" + out.string() + "'";
    if (std::system(cmd.c_str()) != 0) return std::nullopt;
    return fs::file_size(out);
}

void put_u32(std::vector<unsigned char>& out, std::uint32_t value) {
    out.push_back(static_cast<unsigned char>((value >> 24) & 0xff));
    out.push_back(static_cast<unsigned char>((value >> 16) & 0xff));
    out.push_back(static_cast<unsigned char>((value >> 8) & 0xff));
    out.push_back(static_cast<unsigned char>(value & 0xff));
}

std::vector<unsigned char> frame_payload(const std::vector<FileEntry>& files) {
    std::vector<unsigned char> out;
    for (const auto& file : files) {
        put_u32(out, static_cast<std::uint32_t>(file.name.size()));
        out.insert(out.end(), file.name.begin(), file.name.end());
        put_u32(out, static_cast<std::uint32_t>(file.data.size()));
        out.insert(out.end(), file.data.begin(), file.data.end());
    }
    return out;
}

std::vector<unsigned char> lzma2_raw_compress(const std::vector<unsigned char>& data) {
    TempDir tmp;
    const fs::path input = tmp.path / "payload.bin";
    const fs::path output = tmp.path / "payload.lzma2";
    write_file(input, data);
    std::vector<std::string> args = {
        "xz",
        "--format=raw",
        "--lzma2=preset=9e,pb=0,lc=4,lp=0",
        "-c",
        input.string(),
    };
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    if (pid == 0) {
        FILE* out = std::freopen(output.c_str(), "wb", stdout);
        if (!out) _exit(127);
        std::vector<char*> argv;
        for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("waitpid failed: ") + std::strerror(errno));
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) throw std::runtime_error("xz raw compression failed");
    return read_file(output);
}

std::size_t zlib_size(const std::string& raw) {
    return halo::zlib_encode({reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()}, 9).size();
}

std::optional<fs::path> find_halo_cli() {
    if (const char* env = std::getenv("HALO_CLI"); env && fs::exists(env)) return fs::absolute(env);
    const fs::path local = "build/cmake-native/halo_archive_cli";
    if (fs::exists(local)) return fs::absolute(local);
    return std::nullopt;
}

std::pair<std::uint64_t, bool> halo_size(const std::vector<FileEntry>& files) {
    // Prefer the real HALO engine for an honest, byte-exact number.
    if (auto cli = find_halo_cli()) {
        try {
            TempDir tmp;
            for (const auto& file : files) write_file(tmp.path / "in" / file.name, file.data);
            const fs::path out = tmp.path / "out.halo";
            const int rc = run_command({cli->string(), "pack", (tmp.path / "in").string(),
                                        out.string(), "--profile", "hot", "--no-index"});
            if (rc == 0 && fs::exists(out)) {
                const bool verified = run_command({cli->string(), "verify", out.string()}) == 0;
                return {fs::file_size(out), verified};
            }
        } catch (...) {
            // fall through to the transparent approximation below
        }
    }
    // Fallback: no engine binary available -> transparent size approximation.
    const auto framed = frame_payload(files);
    const auto compressed = lzma2_raw_compress(framed);
    std::ostringstream meta;
    meta << "{\"format\":\"HALO\",\"format_version\":\"0.1\",\"integrity\":{\"hash\":\"sha256\",\"scope\":\"framed-payload\"},"
         << "\"manifest\":{\"file_count\":" << files.size() << ",\"root\":\"in\"},"
         << "\"payload\":{\"compressed_size\":" << compressed.size()
         << ",\"framed_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\","
         << "\"offset\":14,\"uncompressed_size\":" << framed.size() << "},\"profile\":\"solid-v1\"}";
    const std::uint64_t header = 14;
    const std::uint64_t metadata_magic = 4;
    const std::uint64_t footer = 16;
    return {header + compressed.size() + metadata_magic + zlib_size(meta.str()) + footer, false};
}

std::string nullable_u64(std::optional<std::uint64_t> v) {
    return v ? std::to_string(*v) : "null";
}

std::string nullable_ratio(std::uint64_t raw, std::optional<std::uint64_t> v) {
    if (!v || *v == 0) return "null";
    std::ostringstream out;
    out.precision(12);
    out << (static_cast<double>(raw) / static_cast<double>(*v));
    return out.str();
}

std::string compare_json(const std::vector<FileEntry>& input_files) {
    if (input_files.empty()) throw std::runtime_error("no files");
    std::uint64_t raw = 0;
    for (const auto& file : input_files) raw += file.data.size();
    if (raw > kMaxTotalBytes) throw std::runtime_error("uploads exceed 52428800 byte cap");
    const auto files = unique_safe_files(input_files);
    const auto zip = zip_size(files);
    const auto xz = tar_xz_size(files);
    const auto [halo, halo_verify] = halo_size(files);

    std::vector<std::pair<std::string, std::optional<std::uint64_t>>> archive = {
        {"zip", zip}, {"xz", xz}, {"halo", halo},
    };
    std::string winner = "null";
    std::uint64_t best = UINT64_MAX;
    for (const auto& [name, size] : archive) {
        if (size && *size < best) {
            best = *size;
            winner = "\"" + name + "\"";
        }
    }

    std::ostringstream out;
    out << "{\"file_count\":" << files.size() << ",\"raw\":" << raw
        << ",\"sizes\":{\"raw\":" << raw << ",\"zip\":" << nullable_u64(zip)
        << ",\"xz\":" << nullable_u64(xz) << ",\"halo\":" << halo << "}"
        << ",\"ratios\":{\"raw\":1,\"zip\":" << nullable_ratio(raw, zip)
        << ",\"xz\":" << nullable_ratio(raw, xz) << ",\"halo\":" << nullable_ratio(raw, halo) << "}"
        << ",\"winner\":" << winner
        << ",\"halo_is_smallest\":" << (winner == "\"halo\"" ? "true" : "false")
        << ",\"halo_byte_exact\":" << (halo_verify ? "true" : "false")
        << ",\"files\":[";
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (i) out << ",";
        out << "{\"name\":\"" << json_escape(files[i].name) << "\",\"size\":" << files[i].data.size() << "}";
    }
    out << "]}";
    return out.str();
}

}  // namespace

std::string halo_demo_compare_json(const std::vector<std::pair<std::string, std::vector<unsigned char>>>& files) {
    std::vector<FileEntry> entries;
    entries.reserve(files.size());
    for (const auto& [name, data] : files) entries.push_back({name, data});
    return compare_json(entries);
}

#ifndef HALO_DEMO_COMPARE_LIBRARY
int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: demo_compare FILE...\n";
            return 2;
        }
        std::vector<FileEntry> files;
        for (int i = 1; i < argc; ++i) {
            fs::path path(argv[i]);
            files.push_back({path.filename().string(), read_file(path)});
        }
        std::cout << compare_json(files) << "\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "demo_compare: " << exc.what() << "\n";
        return 1;
    }
}
#endif
