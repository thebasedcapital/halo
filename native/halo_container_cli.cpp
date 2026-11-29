#include "halo_query.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace halo::query;

namespace {

void usage() {
    std::cerr << "usage:\n"
              << "  halo_container_cli metadata ARCHIVE.halo\n"
              << "  halo_container_cli contract ARCHIVE.halo\n"
              << "  halo_container_cli context ARCHIVE.halo\n"
              << "  halo_container_cli models ARCHIVE.halo\n"
              << "  halo_container_cli list ARCHIVE.halo\n"
              << "  halo_container_cli search ARCHIVE.halo QUERY [--limit N] [--hrr]\n"
              << "  halo_container_cli query ARCHIVE.halo QUERY [--limit N] [--no-hrr]\n";
}

QueryOptions parse_query_options(int argc, char** argv, int start) {
    QueryOptions options;
    for (int i = start; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--limit") {
            if (i + 1 >= argc) throw std::runtime_error("missing --limit value");
            options.limit = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--hrr") {
            options.hrr_requested = true;
            options.include_hrr = true;
        } else if (arg == "--no-hrr") {
            options.include_hrr = false;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            usage();
            return 2;
        }
        const std::string mode = argv[1];
        const fs::path archive = argv[2];
        const auto metadata = read_metadata(archive);
        if (mode == "metadata") {
            if (argc != 3) {
                usage();
                return 2;
            }
            std::cout << metadata.dump(2) << "\n";
        } else if (mode == "contract") {
            if (argc != 3) {
                usage();
                return 2;
            }
            std::cout << contract_archive(archive, metadata).dump(2) << "\n";
        } else if (mode == "context") {
            if (argc != 3) {
                usage();
                return 2;
            }
            std::cout << context_archive(archive, metadata).dump(2) << "\n";
        } else if (mode == "models") {
            if (argc != 3) {
                usage();
                return 2;
            }
            std::cout << models_archive(metadata).dump(2) << "\n";
        } else if (mode == "list") {
            if (argc != 3) {
                usage();
                return 2;
            }
            std::cout << list_archive(metadata_with_manifest_files(archive, metadata)).dump(2) << "\n";
        } else if (mode == "search") {
            if (argc < 4) {
                usage();
                return 2;
            }
            std::cout << search_archive(archive, metadata, argv[3], parse_query_options(argc, argv, 4)).dump(2) << "\n";
        } else if (mode == "query") {
            if (argc < 4) {
                usage();
                return 2;
            }
            std::cout << query_archive(archive, metadata, argv[3], parse_query_options(argc, argv, 4)).dump(2) << "\n";
        } else {
            usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_container_cli: " << exc.what() << "\n";
        return 1;
    }
}
