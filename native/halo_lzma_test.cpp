#include "halo_lzma.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using Bytes = std::vector<std::uint8_t>;
Bytes read(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return Bytes(std::istreambuf_iterator<char>(in), {});
}
void write(const std::filesystem::path& p, const Bytes& data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    if (!out) throw std::runtime_error("cannot write " + p.string());
}
void require(bool condition, const char* text) { if (!condition) throw std::runtime_error(text); }
void rejected(const Bytes& data, const halo::lzma::Limits& limits = {}) {
    try { (void)halo::lzma::decode(data, limits); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("malformed stream accepted");
}
}
int main(int argc, char** argv) {
    try {
        if (argc == 4 && (std::string(argv[1]) == "encode" || std::string(argv[1]) == "decode")) {
            const auto input = read(argv[2]); const auto start = std::chrono::steady_clock::now();
            const auto output = std::string(argv[1]) == "encode" ? halo::lzma::encode(input) : halo::lzma::decode(input);
            const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            write(argv[3], output);
            std::cout << "input=" << input.size() << " output=" << output.size() << " seconds=" << seconds << '\n';
            return 0;
        }
        const auto fixtures = argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path("tests/fixtures/lzma");
        const auto expected = read(fixtures / "source.bin");
        std::vector<Bytes> seeds;
        unsigned fixture_count = 0;
        for (const auto& file : std::filesystem::directory_iterator(fixtures)) {
            if (file.path().extension() != ".xz") continue;
            auto packed = read(file.path());
            require(halo::lzma::decode(packed) == expected, "legacy fixture mismatch");
            seeds.push_back(std::move(packed)); ++fixture_count;
        }
        require(fixture_count != 0, "fixtures missing");
        unsigned payload_count = 0;
        for (const auto& file : std::filesystem::directory_iterator(fixtures / "payloads")) {
            if (file.path().extension() != ".xz") continue;
            auto expected_path = file.path(); expected_path.replace_extension(".raw");
            require(halo::lzma::decode(read(file.path())) == read(expected_path), "legacy HALO payload mismatch");
            ++payload_count;
        }
        const auto packed = halo::lzma::encode(expected);
        require(halo::lzma::decode(packed) == expected, "encoder roundtrip mismatch");
        const auto empty = halo::lzma::encode({});
        require(halo::lzma::decode(empty).empty(), "empty stream mismatch");
        auto concatenated = packed;
        concatenated.insert(concatenated.end(), 4, 0);
        concatenated.insert(concatenated.end(), packed.begin(), packed.end());
        auto twice = expected; twice.insert(twice.end(), expected.begin(), expected.end());
        require(halo::lzma::decode(concatenated) == twice, "concatenated stream mismatch");
        halo::lzma::Limits small;
        small.output_bytes = expected.size() - 1; rejected(packed, small);
        small = {}; small.dictionary_bytes = 4095; rejected(packed, small);
        small = {}; small.blocks = 0; rejected(packed, small);
        for (std::size_t n = 0; n < packed.size(); ++n) rejected(Bytes(packed.begin(), packed.begin() + n));
        std::mt19937 rng(0x48585a32);
        Bytes random(180000);
        for (auto& b : random) b = static_cast<std::uint8_t>(rng());
        std::fill(random.begin() + 60000, random.begin() + 120000, 0);
        require(halo::lzma::decode(halo::lzma::encode(random)) == random, "raw/compressed transitions mismatch");
        for (unsigned lc = 0; lc <= 4; ++lc) {
            halo::lzma::Options options; options.lc = lc; options.lp = 4 - lc; options.pb = lc;
            require(halo::lzma::decode(halo::lzma::encode(expected, options)) == expected, "property roundtrip mismatch");
        }
        std::size_t accepted = 0;
        for (unsigned trial = 0; trial < 5000; ++trial) {
            auto mutated = seeds[rng() % seeds.size()];
            switch (trial % 4) {
                case 0: mutated.resize(rng() % mutated.size()); break;
                case 1: mutated[rng() % mutated.size()] ^= 1u << (rng() % 8); break;
                case 2: {
                    const auto pos = rng() % mutated.size();
                    mutated.erase(mutated.begin() + pos, mutated.begin() + pos + std::min<std::size_t>(1 + rng() % 8, mutated.size() - pos)); break;
                }
                default: for (unsigned j = 0; j < 1 + trial % 9; ++j) mutated[rng() % mutated.size()] = static_cast<std::uint8_t>(rng()); break;
            }
            halo::lzma::Limits bounds; bounds.output_bytes = 2u * 1024u * 1024u; bounds.dictionary_bytes = 64u * 1024u * 1024u; bounds.blocks = 1024;
            Bytes actual;
            try { actual = halo::lzma::decode(mutated, bounds); }
            catch (const std::runtime_error&) { continue; }
            // Fixtures with a disabled check can legitimately accept mutations.
            // All checked streams must retain the fixture's exact bytes.
            if (mutated.size() > 7 && mutated[7] != 0) require(actual == expected, "mutation changed checked output");
            ++accepted;
        }
        std::cout << "fixtures=" << fixture_count << " archive_payloads=" << payload_count << " mutations=5000 accepted=" << accepted << " roundtrip=ok\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
