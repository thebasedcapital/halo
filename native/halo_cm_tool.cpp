#include "halo_cm.hpp"
#include "halo_prime.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// Round-trips both unconditional HCM1 and optional knowledge-conditioned HCP1.
int main(int argc, char** argv) {
    try {
        int first = 1;
        std::optional<std::vector<std::uint8_t>> prime;
        if (argc > 1 && std::string(argv[1]) == "--prime") {
            if (argc < 4) throw std::runtime_error("--prime requires PRIME and FILE...");
            prime = halo::prime::read(argv[2]);
            first = 3;
        }
        if (first >= argc) {
            std::cerr << "usage: halo_cm_tool [--prime PRIME] FILE...\n";
            return 2;
        }
        int status = 0;
        for (int i = first; i < argc; ++i) {
            std::ifstream in(argv[i], std::ios::binary);
            if (!in) throw std::runtime_error("cannot open " + std::string(argv[i]));
            const std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto t0 = std::chrono::steady_clock::now();
            const auto packed = halo::cm::encode(raw);
            const auto t1 = std::chrono::steady_clock::now();
            const bool exact = halo::cm::decode(packed) == raw;
            const auto t2 = std::chrono::steady_clock::now();
            if (!exact) status = 1;
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::cout << argv[i] << " raw=" << raw.size() << " hcm1=" << packed.size()
                      << " encode_ms=" << ms(t0, t1) << " decode_ms=" << ms(t1, t2)
                      << " exact=" << (exact ? "yes" : "NO");
            if (prime) {
                const auto p0 = std::chrono::steady_clock::now();
                const auto conditioned = halo::cm::encode_primed(raw, *prime);
                const auto p1 = std::chrono::steady_clock::now();
                const bool primed_exact = halo::cm::decode_primed(conditioned, *prime) == raw;
                const auto p2 = std::chrono::steady_clock::now();
                if (!primed_exact) status = 1;
                std::cout << " prime_bytes=" << prime->size() << " primed=" << conditioned.size()
                          << " conditional_bits_per_byte=" << (raw.empty() ? 0.0 : 8.0 * conditioned.size() / raw.size())
                          << " primed_encode_ms=" << ms(p0, p1) << " primed_decode_ms=" << ms(p1, p2)
                          << " primed_exact=" << (primed_exact ? "yes" : "NO");
            }
            std::cout << "\n";
        }
        return status;
    } catch (const std::exception& exc) {
        std::cerr << "halo_cm_tool: " << exc.what() << "\n";
        return 2;
    }
}
