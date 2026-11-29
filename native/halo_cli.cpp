#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;

namespace {

void usage() {
    std::cerr << "usage:\n"
              << "  halo_cli pack SOURCE OUT.halo [--profile hot|agent|archival|archive|max|dataset|checkpoint] [--codec auto|raw|cm|cm2|cm3|cm4|bcj-cm3|bcj-cm4|llm-ac-det|llm-ac-det2|llm-ac-det2-adapt|gguf-weight|safetensors-weight|bio-fastq|bio-vcf|bio-bed|bio-bam] [--kv-quarot] [--model MODEL.gguf] [--device cpu|cuda] [--password PASS] [--parity on|off] [--index] [--substr-index] [--hsem [--hsem-mode rabitq2|rabitq1|blockquant2|flyhash|int8]]\n"
              << "  halo_cli append ARCHIVE.halo SOURCE [--prefix DIR] [--parity on|off] [--password PASS] [--delta-depth N]\n"
              << "  halo_cli lineage ARCHIVE.halo [--json] [--password PASS]\n"
              << "  halo_cli bio-query ARCHIVE.halo [--path FILE] [--region CHR:START-END] [--rsid ID] [--feature TYPE] [--samples A,B] [--limit N] [--header] [--info] [--json] [--password PASS]\n"
              << "  halo_cli unpack ARCHIVE.halo OUT_DIR [--overwrite] [--device cpu|cuda] [--password PASS]\n"
              << "  halo_cli extract ARCHIVE.halo ARCHIVE_PATH OUT_PATH_OR_DIR [--overwrite] [--preserve-path] [--device cpu|cuda] [--password PASS]\n"
              << "  halo_cli preview ARCHIVE.halo ARCHIVE_PATH OUT_PATH_OR_DIR [--level L0|L1|L2|L3|L4] [--overwrite] [--password PASS]\n"
              << "  halo_cli sign ARCHIVE.halo SIGNED.halo --private-key KEY.pem [--force]\n"
              << "  halo_cli verify ARCHIVE.halo [--device cpu|cuda] [--password PASS]\n"
              << "  halo_cli optimize ARCHIVE.halo [--password PASS]\n"
              << "  halo_cli recover ARCHIVE.halo OUT.halo [--password PASS]\n"
              << "  halo_cli metadata|info|list ARCHIVE.halo\n"
              << "  halo_cli context ARCHIVE.halo\n"
              << "  halo_cli cat ARCHIVE.halo ARCHIVE_PATH [--password PASS]\n"
              << "  halo_cli mcp ARCHIVE.halo [--password PASS]\n"
              << "  halo_cli grep ARCHIVE.halo PATTERN [--limit N] [--json]\n"
              << "  halo_cli semantic ARCHIVE.halo (--query TEXT | --queries FILE) [--limit N]\n"
              << "  halo_cli search|query ARCHIVE.halo QUERY [--limit N]\n"
              << "  halo_cli models [ARCHIVE.halo]\n"
              << "  halo_cli determinism\n"
              << "  halo_cli bench-container [--repo REPO] [--json OUT.json] [--md OUT.md]\n"
              << "  halo_cli bench-codec-axis [--repo REPO] [--json OUT.json] [--md OUT.md] [--no-llm] [CORPUS...]\n"
              << "  halo_cli bench-text-math [--repo REPO] [--json OUT.json] [--md OUT.md]\n"
              << "  halo_cli bench-image [--corpus DIR] [--json OUT.json] [--md OUT.md]\n"
              << "  halo_cli bench-search [--query TEXT] [--json OUT.json] [--md OUT.md]\n"
              << "  halo_cli bench-weight [--input FILE] [--codec safetensors-weight|gguf-weight] [--json OUT.json] [--md OUT.md]\n";
}

fs::path sibling_binary(const char* self, const std::string& name) {
    std::error_code ec;
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string buf(size, '\0');
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            fs::path exe = fs::canonical(fs::path(buf.c_str()), ec);
            if (!ec && exe.has_parent_path()) return exe.parent_path() / name;
        }
    }
#else
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && exe.has_parent_path()) return exe.parent_path() / name;
#endif
    fs::path path(self);
    if (path.has_parent_path()) {
        fs::path resolved = fs::canonical(path, ec);
        if (!ec && resolved.has_parent_path()) return resolved.parent_path() / name;
        return path.parent_path() / name;
    }
    return fs::current_path() / name;
}

int run_child(const fs::path& binary, const std::vector<std::string>& args) {
    std::vector<std::string> owned;
    owned.reserve(args.size() + 1);
    owned.push_back(binary.string());
    owned.insert(owned.end(), args.begin(), args.end());

    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    if (pid == 0) {
        std::vector<char*> argv;
        argv.reserve(owned.size() + 1);
        for (auto& arg : owned) argv.push_back(arg.data());
        argv.push_back(nullptr);
        execv(argv[0], argv.data());
        std::cerr << "execv failed for " << argv[0] << ": " << std::strerror(errno) << "\n";
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("waitpid failed: ") + std::strerror(errno));
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage();
            return 2;
        }
        const std::string command = argv[1];
        if (command == "-h" || command == "--help" || command == "help") {
            usage();
            return 0;
        }
        if (command == "-V" || command == "--version" || command == "version") {
            std::cout << "halo 1.0.0 (HALO format v0.3, zero-dep C++20)\n";
            return 0;
        }
        std::vector<std::string> rest;
        for (int i = 2; i < argc; ++i) rest.emplace_back(argv[i]);

        if (command == "pack" || command == "append" || command == "lineage" || command == "bio-query" || command == "unpack" || command == "extract" || command == "preview" || command == "sign" || command == "verify" || command == "optimize" || command == "recover" || command == "repair" || command == "context" || command == "cat" || command == "mcp" || command == "check" || command == "grep" || command == "semantic") {
            std::vector<std::string> args;
            args.push_back(command == "repair" ? "recover" : command);
            args.insert(args.end(), rest.begin(), rest.end());
            return run_child(sibling_binary(argv[0], "halo_archive_cli"), args);
        }
        if (command == "contract") {
            std::vector<std::string> args;
            args.push_back("contract");
            args.insert(args.end(), rest.begin(), rest.end());
            return run_child(sibling_binary(argv[0], "halo_container_cli"), args);
        }
        if (command == "metadata" || command == "info" || command == "inspect" || command == "list" || command == "search" || command == "query") {
            std::vector<std::string> args;
            if (command == "inspect" && rest.size() == 2 && rest[1] == "--contract") {
                args.push_back("contract");
                args.push_back(rest[0]);
            } else {
                args.push_back((command == "inspect" || command == "info") ? "metadata" : command);
                args.insert(args.end(), rest.begin(), rest.end());
            }
            return run_child(sibling_binary(argv[0], "halo_container_cli"), args);
        }
        if (command == "models" || command == "registry") {
            if (command == "models" && !rest.empty()) {
                std::vector<std::string> args;
                args.push_back("models");
                args.insert(args.end(), rest.begin(), rest.end());
                return run_child(sibling_binary(argv[0], "halo_container_cli"), args);
            }
            std::vector<std::string> args;
            args.push_back("registry");
            args.insert(args.end(), rest.begin(), rest.end());
            return run_child(sibling_binary(argv[0], "halo_core_cli"), args);
        }
        if (command == "determinism") {
            std::vector<std::string> args;
            args.push_back("determinism");
            args.insert(args.end(), rest.begin(), rest.end());
            return run_child(sibling_binary(argv[0], "halo_core_cli"), args);
        }
        if (command == "bench-container") {
            return run_child(sibling_binary(argv[0], "halo_bench_container"), rest);
        }
        if (command == "bench-codec-axis") {
            return run_child(sibling_binary(argv[0], "halo_bench_codec_axis"), rest);
        }
        if (command == "bench-text-math") {
            return run_child(sibling_binary(argv[0], "halo_bench_text_math"), rest);
        }
        if (command == "bench-image") {
            return run_child(sibling_binary(argv[0], "halo_bench_image"), rest);
        }
        if (command == "bench-search") {
            return run_child(sibling_binary(argv[0], "halo_bench_search"), rest);
        }
        if (command == "bench-weight") {
            return run_child(sibling_binary(argv[0], "halo_bench_weight"), rest);
        }

        usage();
        return 2;
    } catch (const std::exception& exc) {
        std::cerr << "halo_cli: " << exc.what() << "\n";
        return 1;
    }
}
