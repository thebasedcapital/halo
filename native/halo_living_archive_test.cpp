#include "halo_container.hpp"

#include <array>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include "halo_crypto.hpp"
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using halo::json;

namespace {
void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
std::vector<std::uint8_t> read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void write(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    require(bool(out), "cannot write fixture");
}
struct Result { int status; std::string output; };
Result run(const std::string& binary, std::vector<std::string> args) {
    args.insert(args.begin(), binary);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    int fd[2];
    require(pipe(fd) == 0, "pipe failed");
    const auto pid = fork();
    require(pid >= 0, "fork failed");
    if (pid == 0) {
        close(fd[0]);
        if (dup2(fd[1], STDOUT_FILENO) < 0) _exit(126);
        close(fd[1]);
        execv(binary.c_str(), argv.data());
        _exit(127);
    }
    close(fd[1]);
    std::string output;
    std::array<char, 4096> buffer;
    for (;;) {
        const auto n = ::read(fd[0], buffer.data(), buffer.size());
        if (n < 0 && errno == EINTR) continue;
        require(n >= 0, "child output read failed");
        if (n == 0) break;
        output.append(buffer.data(), static_cast<std::size_t>(n));
    }
    close(fd[0]);
    int status;
    while (waitpid(pid, &status, 0) < 0) require(errno == EINTR, "waitpid failed");
    return {WIFEXITED(status) ? WEXITSTATUS(status) : 128, output};
}
json command(const std::string& cli, const std::vector<std::string>& args) {
    const auto result = run(cli, args);
    require(result.status == 0, "command failed: " + args.front() + " " + result.output);
    return json::parse(result.output);
}
void rewrite_metadata(const fs::path& archive, const json& metadata) {
    auto data = read(archive);
    const auto [old_metadata, offset] = halo::read_footer_metadata(archive);
    (void)old_metadata;
    data.resize(static_cast<std::size_t>(offset));
    const auto encoded = halo::encode_metadata(metadata);
    data.insert(data.end(), encoded.begin(), encoded.end());
    const auto footer = halo::encode_footer(encoded.size());
    data.insert(data.end(), footer.begin(), footer.end());
    std::ofstream out(archive, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    require(bool(out), "metadata rewrite failed");
}
std::string hex(const std::array<unsigned char, 32>& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (const auto byte : digest) { result += digits[byte >> 4]; result += digits[byte & 15]; }
    return result;
}
std::array<unsigned char, 32> hash(const std::string& bytes) {
    return halo::crypto::sha256({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
}
std::string expected_root(const fs::path& source) {
    std::map<std::string, std::array<unsigned char, 32>> rows;
    for (const auto& entry : fs::recursive_directory_iterator(source)) {
        const auto path = fs::relative(entry.path(), source).generic_string();
        std::string size = "dir", digest;
        if (entry.is_regular_file()) {
            const auto data = read(entry.path());
            size = std::to_string(data.size());
            digest = hex(hash(std::string(data.begin(), data.end())));
        }
        std::string row = "halo-logical-v1";
        row.push_back('\0'); row += path; row.push_back('\0'); row += size; row.push_back('\0'); row += digest;
        rows.emplace(path, hash(row));
    }
    std::vector<std::array<unsigned char, 32>> level;
    for (const auto& [path, digest] : rows) { (void)path; level.push_back(digest); }
    if (level.empty()) return hex(hash("halo-empty-merkle-v1"));
    while (level.size() > 1) {
        if (level.size() % 2) level.push_back(level.back());
        std::vector<std::array<unsigned char, 32>> next;
        for (std::size_t i = 0; i < level.size(); i += 2) {
            std::string pair(1, '\1');
            pair.append(reinterpret_cast<const char*>(level[i].data()), 32);
            pair.append(reinterpret_cast<const char*>(level[i + 1].data()), 32);
            next.push_back(hash(pair));
        }
        level = std::move(next);
    }
    return hex(level.front());
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: halo_living_archive_test ARCHIVE_CLI HALO_CLI");
        const std::string cli = argv[1], front = argv[2];
        auto pattern = (fs::temp_directory_path() / "halo-living-test-XXXXXX").string();
        require(mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
        struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{pattern};
        const fs::path root = pattern, source = root / "fixture", archive = root / "fixture.halo";
        fs::create_directories(source / "empty-directory");
        std::string common;
        for (int i = 0; i < 80; ++i) common += "int stable_function_" + std::to_string(i) + "() { return 42; }\n";
        for (int version = 0; version < 3; ++version) {
            for (int file = 0; file < 3; ++file) {
                write(source / ("v" + std::to_string(version)) / ("file" + std::to_string(file) + ".cpp"),
                      common + "// version " + std::to_string(version) + " file " + std::to_string(file) + "\n");
            }
        }
        fs::copy_file(source / "v0" / "file0.cpp", source / "duplicate.cpp");
        write(source / "empty", "");
        write(source / "binary", std::string("\0\xff\x80\1", 4));
        auto result = run(cli, {"pack", source.string(), archive.string(), "--codec", "raw", "--no-solid"});
        require(result.status == 0, "fixture pack failed");
        const auto original = command(cli, {"verify", archive.string()});
        require(original.at("logical_root_ok") == true, "new archive lacks verified logical_root");
        require(original.at("logical_root") == expected_root(source), "canonical logical root differs from independent implementation");
        const auto optimized = command(front, {"optimize", archive.string()});
        require(optimized.at("replaced") == true, "raw fixture should shrink");
        require(optimized.at("logical_root") == original.at("logical_root"), "optimize changed logical root");
        require(optimized.at("after_bytes").get<std::uint64_t>() < optimized.at("before_bytes").get<std::uint64_t>(), "replacement did not shrink");
        const auto verified = command(cli, {"verify", archive.string()});
        require(verified.at("logical_root_ok") == true && verified.at("logical_root") == original.at("logical_root"), "optimized identity mismatch");
        const auto output = root / "output";
        command(cli, {"unpack", archive.string(), output.string()});
        for (const auto& entry : fs::recursive_directory_iterator(source)) {
            const auto target = output / fs::relative(entry.path(), source);
            require(entry.is_directory() ? fs::is_directory(target) : read(entry.path()) == read(target), "unpack mismatch");
        }
        // A legacy slim archive is exactly 32 bytes smaller without logical_root.
        // Repacking must add that digest, and must NOT swap the larger candidate.
        const auto legacy = root / "legacy.halo";
        const auto solid_source = root / "solid-fixture";
        fs::copy(source, solid_source, fs::copy_options::recursive);
        fs::remove(solid_source / "empty");
        fs::remove(solid_source / "binary");
        require(run(cli, {"pack", solid_source.string(), legacy.string()}).status == 0, "solid fixture pack failed");
        auto metadata = halo::read_footer_metadata(legacy).first;
        require(metadata.at("layout").at("metadata_codec") == "slim-v3", "fixture must exercise slim logical-root persistence");
        require(command(cli, {"verify", legacy.string()}).at("logical_root_ok") == true, "slim logical root was lost");
        metadata["integrity"].erase("logical_root");
        rewrite_metadata(legacy, metadata);
        const auto legacy_report = command(cli, {"verify", legacy.string()});
        require(legacy_report.at("logical_root_ok").is_null(), "legacy logical_root_ok must be null");
        const auto before = read(legacy);
        const auto no_swap = command(cli, {"optimize", legacy.string()});
        require(no_swap.at("replaced") == false, "larger candidate was swapped");
        require(no_swap.at("after_bytes").get<std::uint64_t>() > no_swap.at("before_bytes").get<std::uint64_t>(), "fixture did not produce a deliberately larger candidate");
        require(read(legacy) == before, "rejected candidate changed original bytes");
        require(no_swap.at("logical_root") == expected_root(solid_source), "legacy computed identity mismatch");
        // Tampering must be detected, and optimize must preserve the original on failure.
        metadata = halo::read_footer_metadata(archive).first;
        metadata["integrity"]["logical_root"] = std::string(64, '0');
        rewrite_metadata(archive, metadata);
        const auto corrupt = read(archive);
        const auto bad = run(cli, {"verify", archive.string()});
        require(bad.status != 0 && json::parse(bad.output).at("logical_root_ok") == false, "logical-root tampering accepted");
        require(run(cli, {"optimize", archive.string()}).status != 0, "optimize accepted invalid original");
        require(read(archive) == corrupt, "failed optimize changed original");
        // Password failures must likewise be non-destructive.
        const auto encrypted = root / "encrypted.halo";
        require(run(cli, {"pack", source.string(), encrypted.string(), "--password", "secret"}).status == 0, "encrypted pack failed");
        const auto encrypted_before = read(encrypted);
        require(run(cli, {"optimize", encrypted.string(), "--password", "wrong"}).status != 0, "wrong password accepted");
        require(read(encrypted) == encrypted_before, "password failure changed original");
        const auto encrypted_report = command(cli, {"optimize", encrypted.string(), "--password", "secret"});
        require(encrypted_report.at("logical_root") == original.at("logical_root"), "encrypted optimize changed logical identity");
        require(command(cli, {"verify", encrypted.string(), "--password", "secret"}).at("logical_root_ok") == true, "encrypted optimized archive failed verification");

        // Wave 17: incremental "Git for Model Weights" append + zero-decode lineage + dedup + encrypted/parity append.
        auto make_bf16_st = [&](const fs::path& p, const std::vector<std::uint16_t>& vals) {
            std::string raw(vals.size() * 2u, '\0');
            for (std::size_t i = 0; i < vals.size(); ++i) {
                raw[2u * i] = static_cast<char>(vals[i] & 0xffu);
                raw[2u * i + 1u] = static_cast<char>((vals[i] >> 8u) & 0xffu);
            }
            const std::string hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(vals.size()) +
                                    "],\"data_offsets\":[0," + std::to_string(raw.size()) + "]}}";
            std::string file;
            file.resize(8u);
            std::uint64_t hlen = hdr.size();
            for (int b = 0; b < 8; ++b) file[static_cast<std::size_t>(b)] = static_cast<char>((hlen >> (8 * b)) & 0xffu);
            file += hdr;
            file += raw;
            write(p, file);
        };
        std::vector<std::uint16_t> w_base(8192), w_sft(8192), w_dpo(8192);
        for (std::size_t i = 0; i < w_base.size(); ++i) {
            w_base[i] = static_cast<std::uint16_t>(0x3f80u + ((i * 7u) % 15u) - 7u);
            w_sft[i] = static_cast<std::uint16_t>(w_base[i] + ((i % 5u == 0u) ? 1u : 0u));
            w_dpo[i] = static_cast<std::uint16_t>(w_sft[i] + ((i % 64u == 0u) ? 1u : 0u));
        }
        const auto st_dir = root / "weights";
        const auto p_base = st_dir / "base.safetensors";
        const auto p_sft = st_dir / "sft.safetensors";
        const auto p_dpo = st_dir / "dpo.safetensors";
        make_bf16_st(p_base, w_base);
        make_bf16_st(p_sft, w_sft);
        make_bf16_st(p_dpo, w_dpo);

        const auto vault = root / "weights.halo";
        require(run(front, {"pack", p_base.string(), vault.string(), "--profile", "checkpoint", "--password", "vpass", "--parity", "on"}).status == 0, "weight vault pack failed");
        require(run(front, {"append", vault.string(), p_sft.string(), "--password", "vpass"}).status == 0, "weight vault append sft failed");
        require(run(front, {"append", vault.string(), p_dpo.string(), "--password", "vpass"}).status == 0, "weight vault append dpo failed");
        require(run(front, {"append", vault.string(), p_dpo.string(), "--password", "vpass"}).status != 0, "duplicate path append must fail");
        require(run(front, {"append", vault.string(), p_dpo.string(), "--prefix", "copy", "--password", "vpass"}).status == 0, "dedup append with --prefix failed");

        const auto lin_json = command(front, {"lineage", vault.string(), "--json"});
        require(lin_json.at("file_count").get<std::size_t>() == 4u, "lineage file_count mismatch");
        require(lin_json.at("edges").size() == 2u, "lineage delta edge count mismatch");
        require(lin_json.at("parity").at("enabled") == true, "lineage parity flag mismatch");
        require(lin_json.at("encryption").at("enabled") == true, "lineage encryption flag mismatch");
        require(run(front, {"lineage", vault.string()}).status == 0, "human-readable lineage failed");
        require(command(cli, {"verify", vault.string(), "--password", "vpass"}).at("logical_root_ok") == true, "appended vault verify failed");

        const auto w_out = root / "weights_out";
        require(run(front, {"unpack", vault.string(), w_out.string(), "--password", "vpass"}).status == 0, "appended vault unpack failed");
        require(read(w_out / "base.safetensors") == read(p_base), "restored base mismatch");
        require(read(w_out / "sft.safetensors") == read(p_sft), "restored sft mismatch");
        require(read(w_out / "dpo.safetensors") == read(p_dpo), "restored dpo mismatch");
        require(read(w_out / "copy" / "dpo.safetensors") == read(p_dpo), "restored dedup copy mismatch");

        std::cout << "living archive tests passed; raw_before=" << optimized.at("before_bytes")
                  << " optimized_after=" << optimized.at("after_bytes") << " rejected_before=" << no_swap.at("before_bytes")
                  << " rejected_candidate=" << no_swap.at("after_bytes") << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "living archive test: " << error.what() << "\n";
        return 1;
    }
}
