#include "halo_container_lane.hpp"
#include "halo_cm2.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<std::uint8_t>;
static void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static Bytes read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open fixture");
    return Bytes(std::istreambuf_iterator<char>(in), {});
}
int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: halo_container_lane_test FILE [opaque|codec|stats]");
        const auto raw = read(argv[1]);
        const std::string mode = argc > 2 ? argv[2] : "factor";
        halo::container_lane::Stats stats;
        auto transformed = halo::container_lane::factor(raw, halo::container_lane::kDefaultInflatedBudget, &stats);
        std::cout << "parameter=" << stats.parameter << " structural=" << stats.structural << " opaque=" << stats.opaque;
        if (mode == "stats") { std::cout << '\n'; return 0; }
        if (mode == "opaque") { require(!transformed, "expected opaque fallback"); std::cout << '\n'; return 0; }
        require(transformed.has_value(), "expected container transform");
        if (mode == "structural") require(stats.structural != 0, "expected structural replay stream");
        require(halo::container_lane::replay(*transformed) == raw, "factor/replay mismatch");
        require(!halo::container_lane::factor(raw, 0), "zero budget must fall back");
        if (mode == "codec") {
            auto encoded = halo::container_lane::encode(raw);
            require(encoded.has_value(), "expected encoded container");
            require(halo::container_lane::decode(*encoded) == raw, "codec mismatch");
            require(std::search(encoded->begin(), encoded->end(), "HCM3", "HCM3" + 4) != encoded->end(),
                    "new container blocks must use HCM3");
            // Preserve decode coverage for the original HCL1 tag-1/HCM2 blocks.
            auto put = [](Bytes& out, std::size_t n) {
                do {
                    const auto b = static_cast<std::uint8_t>(n & 127);
                    n >>= 7;
                    out.push_back(b | (n ? 128 : 0));
                } while (n);
            };
            constexpr std::size_t block = 8U * 1024U * 1024U;
            Bytes legacy{'H', 'C', 'L', '1'};
            put(legacy, transformed->size());
            put(legacy, (transformed->size() + block - 1) / block);
            for (std::size_t p = 0; p < transformed->size(); p += block) {
                const auto bytes = std::span(*transformed).subspan(p, std::min(block, transformed->size() - p));
                const auto coded = halo::cm2::encode(bytes);
                legacy.push_back(1);
                put(legacy, bytes.size()); put(legacy, coded.size());
                legacy.insert(legacy.end(), coded.begin(), coded.end());
            }
            require(halo::container_lane::decode(legacy) == raw, "legacy HCM2 container decode");
            std::cout << " original=" << raw.size() << " encoded=" << encoded->size();
            for (std::size_t n = 0; n < std::min<std::size_t>(encoded->size(), 64); ++n) {
                bool rejected = false;
                try { (void)halo::container_lane::decode(std::span(*encoded).first(n)); }
                catch (const std::runtime_error&) { rejected = true; }
                require(rejected, "truncated HCL1 accepted");
            }
        }
        std::mt19937 rng(0x48434c31);
        for (unsigned i = 0; i < 100; ++i) {
            auto mutated = raw;
            if (!mutated.empty()) mutated[rng() % mutated.size()] ^= static_cast<std::uint8_t>(1 + rng() % 255);
            if (auto t = halo::container_lane::factor(mutated))
                require(halo::container_lane::replay(*t) == mutated, "mutated container mismatch");
        }
        for (unsigned i = 0; i < 200; ++i) {
            Bytes junk(rng() % 512);
            for (auto& c : junk) c = static_cast<std::uint8_t>(rng());
            if (auto t = halo::container_lane::factor(junk))
                require(halo::container_lane::replay(*t) == junk, "random input mismatch");
            try { (void)halo::container_lane::replay(junk); } catch (const std::runtime_error&) {}
        }
        std::cout << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
