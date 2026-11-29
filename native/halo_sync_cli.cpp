#include "halo_sync.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace {

void usage() {
    std::cerr << "usage:\n"
              << "  halo_sync_cli estimate OLD.halo OLD.hsy1sum\n"
              << "  halo_sync_cli diff NEW.halo OLD.hsy1sum PATCH.hsy1 [--force-cells N]\n"
              << "  halo_sync_cli apply OLD.halo PATCH.hsy1 OUT.halo\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            usage();
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "estimate") {
            if (argc != 4) {
                usage();
                return 2;
            }
            halo::sync::write_summary(fs::path(argv[2]), fs::path(argv[3]));
        } else if (mode == "diff") {
            if (argc != 5 && argc != 7) {
                usage();
                return 2;
            }
            std::size_t force_cells = 0;
            if (argc == 7) {
                if (std::string(argv[5]) != "--force-cells") throw std::runtime_error("unknown diff option: " + std::string(argv[5]));
                force_cells = static_cast<std::size_t>(std::stoull(argv[6]));
            }
            halo::sync::write_patch(fs::path(argv[2]), fs::path(argv[3]), fs::path(argv[4]), force_cells);
        } else if (mode == "apply") {
            if (argc != 5) {
                usage();
                return 2;
            }
            halo::sync::apply_patch(fs::path(argv[2]), fs::path(argv[3]), fs::path(argv[4]));
        } else {
            usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_sync_cli: " << exc.what() << "\n";
        return 1;
    }
}
