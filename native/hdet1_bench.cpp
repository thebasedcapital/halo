// Dev-only phase/throughput bench for HDET1 integer kernels. Not a gate.
#include "halo_det_infer.hpp"
#include "halo_hdet1_int.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::vector<halo::hdet1::intk::Q8_0_Block> synth_weights(std::size_t rows, std::size_t cols) {
    std::vector<halo::hdet1::intk::Q8_0_Block> w(rows * cols / 32);
    std::uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (auto& b : w) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        b.scale_q8_24 = static_cast<std::int32_t>((s >> 40) & 0xfffff) + 4096;
        for (auto& q : b.qs) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            q = static_cast<std::int8_t>(s >> 56);
        }
    }
    return w;
}

std::vector<std::int32_t> synth_x(std::size_t n) {
    std::vector<std::int32_t> x(n);
    std::uint64_t s = 0x243f6a8885a308d3ULL;
    for (auto& v : x) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<std::int32_t>(static_cast<std::int64_t>(s >> 46) - (1 << 17));
    }
    return x;
}

void bench_matvec(const char* name, std::size_t rows, std::size_t cols, int iters) {
    const auto w = synth_weights(rows, cols);
    const auto x = synth_x(cols);
    std::vector<std::int32_t> y(rows);
    // warmup
    halo::hdet1::intk::matvec_q8_0_q16_15_wide(w.data(), rows, cols, x.data(), y.data());
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        halo::hdet1::intk::matvec_q8_0_q16_15_wide(w.data(), rows, cols, x.data(), y.data());
    }
    const double s = seconds_since(t0);
    std::int64_t sink = 0;
    for (auto v : y) sink += v;
    const double blocks = static_cast<double>(rows) * static_cast<double>(cols) / 32.0 * iters;
    std::cout << "matvec " << name << " " << rows << "x" << cols << ": " << (s * 1e3 / iters)
              << " ms/call, " << (s * 1e9 / blocks) << " ns/block (sink=" << sink % 997 << ")\n";
}

}  // namespace


void bench_primitives() {
    using namespace halo::hdet1::intk;
    const auto x = synth_x(1536);
    std::vector<std::int16_t> w16(1536);
    for (std::size_t i = 0; i < w16.size(); ++i) w16[i] = static_cast<std::int16_t>(2048 + (i % 4096));
    std::vector<std::int32_t> out(1536);

    auto t0 = Clock::now();
    for (int i = 0; i < 61 * 32; ++i) rmsnorm_q16_15_to_q16_15(x.data(), w16.data(), 576, 1, out.data());
    std::cout << "rmsnorm576 x61: " << seconds_since(t0) * 1e3 / 32 << " ms/token-equiv\n";

    t0 = Clock::now();
    std::int64_t sink = 0;
    for (int i = 0; i < 30 * 32; ++i) {
        for (std::size_t j = 0; j < 1536; ++j) {
            const auto s = silu_q16_15(x[j]);
            sink += sat_q16_15(round_shift_even(static_cast<std::int64_t>(s) * x[(j + 7) % 1536], 15));
        }
    }
    std::cout << "silu/act1536 x30: " << seconds_since(t0) * 1e3 / 32 << " ms/token-equiv (sink=" << sink % 997 << ")\n";

    // attention shape at pos ~ 500: per layer 9 heads x 501 scores (64-dim) +
    // 576 weighted avgs over 501 entries; x30 layers
    const std::size_t pos_n = 501;
    std::vector<std::int32_t> kcache(pos_n * 192);
    for (std::size_t i = 0; i < kcache.size(); ++i) kcache[i] = x[i % 1536] / 16;
    std::vector<std::uint32_t> wts(pos_n);
    std::uint64_t wsum = 0;
    for (std::size_t i = 0; i < pos_n; ++i) {
        wts[i] = 1u + static_cast<std::uint32_t>((i * 2654435761u) >> 12);
        wsum += wts[i];
    }
    t0 = Clock::now();
    for (int iter = 0; iter < 30 * 4; ++iter) {
        for (std::size_t h = 0; h < 9; ++h) {
            for (std::size_t t = 0; t < pos_n; ++t) sink += attn_score_q3_12(x.data() + h * 64, kcache.data() + t * 192, 64);
        }
        for (std::size_t i = 0; i < 576; ++i) sink += attn_weighted_avg_q16_15(wts.data(), kcache.data() + i * 96, pos_n, wsum);
    }
    std::cout << "attention@pos500 x30: " << seconds_since(t0) * 1e3 / 4 << " ms/token-equiv (sink=" << sink % 997 << ")\n";
}
int main(int argc, char** argv) try {
    const std::string path = argc > 1 ? argv[1] : "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf";
    const int steps = argc > 2 ? std::atoi(argv[2]) : 32;
    const int kernel_iters = argc > 3 ? std::atoi(argv[3]) : 8;

    bench_matvec("qo", 576, 576, kernel_iters * 16);
    bench_matvec("kv", 192, 576, kernel_iters * 32);
    bench_matvec("gate", 1536, 576, kernel_iters * 8);
    bench_matvec("down", 576, 1536, kernel_iters * 8);
    bench_matvec("lm_head", 49152, 576, kernel_iters);
    bench_primitives();

    halo::hdet1::DetSession session;
    session.load(path);

    // per-step forward timing (position grows, attention cost grows)
    const std::int32_t* logits = session.logits_i32();
    auto t0 = Clock::now();
    for (int i = 0; i < steps; ++i) {
        logits = session.step(static_cast<std::int32_t>((i * 2654435761u) % session.vocab_n()));
    }
    const double step_s = seconds_since(t0) / steps;
    std::cout << "engine step: " << step_s * 1e3 << " ms/token (" << 1.0 / step_s << " tok/s)\n";

    // cumulative table timing on a real logits row
    t0 = Clock::now();
    const int cdf_iters = std::min(steps, 16);
    std::uint64_t sink = 0;
    for (int i = 0; i < cdf_iters; ++i) {
        const auto& cum = session.cumulative_table(logits);
        sink += cum[sink % cum.size()];
    }
    const double cdf_s = seconds_since(t0) / cdf_iters;
    std::cout << "cumulative_table: " << cdf_s * 1e3 << " ms/call (sink=" << sink % 997 << ")\n";
    std::cout << "per-token total (step+cdf): " << (step_s + cdf_s) * 1e3 << " ms => "
              << 1.0 / (step_s + cdf_s) << " tok/s\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << "hdet1_bench: " << exc.what() << "\n";
    return 1;
}
