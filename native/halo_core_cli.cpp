#include "halo_core.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr << "usage:\n"
              << "  halo_core_cli tokenize TEXT\n"
              << "  halo_core_cli contract FILES CHUNKS MERKLE_ROOT\n"
              << "  halo_core_cli registry\n"
              << "  halo_core_cli determinism\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage();
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "tokenize") {
            if (argc != 3) {
                usage();
                return 2;
            }
            const auto tokens = halo::tokenize_text(argv[2]);
            halo::json out = tokens;
            std::cout << out.dump() << "\n";
        } else if (mode == "contract") {
            if (argc != 5) {
                usage();
                return 2;
            }
            std::cout << halo::exact_archive_contract(std::stoi(argv[2]), std::stoi(argv[3]), argv[4]).dump(2) << "\n";
        } else if (mode == "registry") {
            if (argc != 2) {
                usage();
                return 2;
            }
            std::cout << halo::builtin_registry().dump(2) << "\n";
        } else if (mode == "determinism") {
            if (argc != 2) {
                usage();
                return 2;
            }
            std::cout << halo::json({
                {"implementation", "halo-native-cpp"},
                {"wire_format", "HALO"},
                {"metadata_codec", "zlib-or-legacy-json"},
                {"hash", "sha256"},
                {"entropy_core", "integer-rans"},
                {"recovery", "gf256-two-symbol-parity"},
                {"build", {
                    {"cplusplus", __cplusplus},
                    {"compiler",
#if defined(__clang__)
                        "clang"
#elif defined(__GNUC__)
                        "gcc"
#else
                        "unknown"
#endif
                    },
                }},
            }).dump(2) << "\n";
        } else {
            usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_core_cli: " << exc.what() << "\n";
        return 1;
    }
}
