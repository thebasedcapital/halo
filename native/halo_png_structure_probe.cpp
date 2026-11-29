#include "halo_png_structure.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

// Native boundary driver for scripts/hillclimb_png.py; never used as a codec
// fallback. Exit 2 means encode declined, 1 means a malformed frame/error.
int main(int argc, char** argv) {
    try {
        if (argc < 4) return 64;
        if (std::filesystem::file_size(argv[2]) > 256u * 1024u * 1024u) return 65;
        std::ifstream input(argv[2], std::ios::binary);
        if (!input) return 66;
        std::vector<std::uint8_t> raw{std::istreambuf_iterator<char>(input), {}};
        std::vector<std::uint8_t> result;
        if (std::string(argv[1]) == "encode") {
            if ((argc - 4) % 2) return 64;
            std::vector<halo::png_structure::Range> ranges;
            for (int i = 4; i < argc; i += 2)
                ranges.push_back({std::stoull(argv[i]), std::stoull(argv[i + 1])});
            auto encoded = halo::png_structure::encode(raw, ranges);
            if (!encoded) { std::cout << "{\"candidate\":false}\n"; return 2; }
            result = std::move(*encoded);
        } else if (std::string(argv[1]) == "decode" && argc == 4) {
            result = halo::png_structure::decode(raw);
        } else return 64;
        std::ofstream output(argv[3], std::ios::binary);
        output.write(reinterpret_cast<const char*>(result.data()), static_cast<std::streamsize>(result.size()));
        if (!output) return 74;
        std::cout << "{\"input_bytes\":" << raw.size() << ",\"output_bytes\":" << result.size() << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
