#include "halo_hdet1_engine.hpp"

#include "halo_crypto.hpp"

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string sha_logits(const std::int32_t* logits, std::uint32_t n) {
    const auto digest = halo::crypto::sha256({reinterpret_cast<const std::uint8_t*>(logits), static_cast<std::size_t>(n) * sizeof(std::int32_t)});
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

std::uint32_t top1(const std::int32_t* logits, std::uint32_t n) {
    std::uint32_t best = 0;
    for (std::uint32_t i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string path = argc > 1 ? argv[1] : "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf";
    halo::hdet1::standalone::Engine engine;
    engine.load(path);
    const auto* logits0 = engine.logits_i32();
    if (logits0 == nullptr || engine.vocab_n() != 49152) throw std::runtime_error("bad standalone engine init");
    const auto first = top1(logits0, engine.vocab_n());
    const auto hash0 = sha_logits(logits0, engine.vocab_n());
    const auto* logits1 = engine.step(static_cast<std::int32_t>(first));
    const auto hash1 = sha_logits(logits1, engine.vocab_n());
    std::cout << "{"
              << "\"ok\":true,"
              << "\"target\":\"hdet1-standalone-engine-smoke\","
              << "\"vocab\":" << engine.vocab_n() << ','
              << "\"pos\":" << engine.position() << ','
              << "\"top1_after_bos\":" << first << ','
              << "\"logits0_sha256\":\"" << hash0 << "\","
              << "\"logits1_sha256\":\"" << hash1 << "\","
              << "\"debug\":" << engine.debug_summary()
              << "}\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << "halo_hdet1_engine_smoke: " << exc.what() << "\n";
    return 1;
}
