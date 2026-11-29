#include "halo_hdet1_int.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// FNV-1a over matvec outputs for synthetic weights/activations including the
// integer edge values (INT32_MIN/MAX activations, -128/127 weights, huge
// scales that force the int128 scale-multiply fallback, odd block counts for
// the tail path). Run this smoke with HDET1_KERNEL=scalar|avx2|vnni and
// HDET1_THREADS variations: the fingerprint must be identical everywhere.
std::uint64_t matvec_fingerprint() {
    using namespace halo::hdet1::intk;
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::int32_t v) {
        hash ^= static_cast<std::uint32_t>(v);
        hash *= 1099511628211ULL;
    };
    std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
    const auto next = [&seed] {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return seed;
    };
    const std::int32_t x_edges[] = {0, 1, -1, 32768, -32768, kQ16_15Max, kQ16_15Min, kQ16_15Max - 1};
    const std::int8_t q_edges[] = {0, 1, -1, 127, -128};
    const std::int32_t scale_edges[] = {1, -1, 16777216, kQ16_15Max, kQ16_15Min, 715827882};
    const std::size_t shapes[][2] = {{7, 96}, {9, 32}, {64, 576}, {33, 1600}};
    for (const auto& shape : shapes) {
        const std::size_t rows = shape[0];
        const std::size_t cols = shape[1];
        std::vector<Q8_0_Block> w(rows * cols / 32);
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i].scale_q8_24 = (i % 5 == 0) ? scale_edges[next() % 6] : static_cast<std::int32_t>(next() & 0x3ffffff) - 0x2000000;
            for (auto& q : w[i].qs) {
                q = (next() % 7 == 0) ? q_edges[next() % 5] : static_cast<std::int8_t>(next() >> 56);
            }
        }
        std::vector<std::int32_t> x(cols);
        for (auto& v : x) {
            v = (next() % 5 == 0) ? x_edges[next() % 8] : static_cast<std::int32_t>(next() >> 32);
        }
        std::vector<std::int32_t> y(rows);
        matvec_q8_0_q16_15_wide(w.data(), rows, cols, x.data(), y.data());
        for (const auto v : y) mix(v);
    }
    return hash;
}

}  // namespace

int main() try {
    using namespace halo::hdet1::intk;

    require(fp16_to_q8_24(0x0000) == 0, "fp16 zero");
    require(fp16_to_q8_24(0x3c00) == 16777216, "fp16 one");
    require(fp16_to_q8_24(0x3800) == 8388608, "fp16 half");
    require(fp16_to_q8_24(0xbc00) == -16777216, "fp16 negative one");
    require(fp16_to_q8_24(0x0001) == 1, "fp16 smallest subnormal");

    Q8_0_Block block;
    block.scale_q8_24 = fp16_to_q8_24(0x3c00);
    block.qs.fill(1);
    std::array<std::int16_t, 32> x{};
    x.fill(128);
    require(q8_0_dot_q3_12(block, x.data()) == 4096, "q8_0 dot");

    std::array<Q8_0_Block, 2> weights{block, block};
    std::array<std::int16_t, 2> y{};
    matvec_q8_0_q3_12(weights.data(), 2, 32, x.data(), y.data());
    require(y[0] == 4096 && y[1] == 4096, "q8_0 matvec");
    std::array<std::int32_t, 2> yw{};
    matvec_q8_0_q3_12_wide(weights.data(), 2, 32, x.data(), yw.data());
    require(yw[0] == 32768 && yw[1] == 32768, "q8_0 wide matvec");
    std::array<std::int32_t, 32> xw{};
    xw.fill(32768);
    matvec_q8_0_q16_15_wide(weights.data(), 2, 32, xw.data(), yw.data());
    require(yw[0] == 1048576 && yw[1] == 1048576, "q8_0 q16 wide matvec");

    std::array<std::int32_t, 32> deq_wide{};
    dequantize_q8_0_row_q16_15(&block, 1, deq_wide.data());
    require(deq_wide[0] == 32768, "q8_0 wide dequant");
    require(add_sat_q16_15(kQ16_15Max, 1) == kQ16_15Max, "q16 saturating add high");
    require(add_sat_q16_15(kQ16_15Min, -1) == kQ16_15Min, "q16 saturating add low");

    std::array<std::int16_t, 4> norm_in{4096, -4096, 4096, -4096};
    std::array<std::int16_t, 4> norm_w{4096, 4096, 4096, 4096};
    std::array<std::int16_t, 4> norm_out{};
    rmsnorm_q3_12(norm_in.data(), norm_w.data(), norm_in.size(), 0, norm_out.data());
    require(norm_out[0] == 4096 && norm_out[1] == -4096, "rmsnorm unit");

    std::array<std::int32_t, 4> norm_wide_in{32768, -32768, 32768, -32768};
    rmsnorm_q16_15_to_q3_12(norm_wide_in.data(), norm_w.data(), norm_wide_in.size(), 0, norm_out.data());
    require(norm_out[0] == 4096 && norm_out[1] == -4096, "wide rmsnorm unit");

    require(silu_q3_12(0) == 0, "silu zero");
    const auto silu_one = silu_q3_12(4096);
    require(silu_one > 2500 && silu_one < 3300, "silu one range");
    const auto silu_wide_one = silu_q16_15(32768);
    require(silu_wide_one > 20000 && silu_wide_one < 27000, "wide silu one range");
    require(silu_q16_15(8 * 32768) == 8 * 32768, "wide silu high identity");

    std::int16_t r0 = 0;
    std::int16_t r1 = 0;
    rope_pair_q3_12(1234, -567, 0, 31, r0, r1);
    require(r0 == 1234 && r1 == -567, "rope identity");
    std::uint32_t seed = 0x51f15eedu;
    double rope_sq_err = 0.0;
    std::size_t rope_n = 0;
    for (std::uint32_t pos = 0; pos < 512; pos += 7) {
        for (std::uint32_t pair = 0; pair < 32; ++pair) {
            seed = seed * 1664525u + 1013904223u;
            const auto x0 = static_cast<std::int16_t>(static_cast<std::int32_t>(seed >> 20) - 2048);
            seed = seed * 1664525u + 1013904223u;
            const auto x1 = static_cast<std::int16_t>(static_cast<std::int32_t>(seed >> 20) - 2048);
            rope_pair_q3_12(x0, x1, pos, pair, r0, r1);
            const double angle = static_cast<double>(pos) * std::pow(100000.0, -2.0 * static_cast<double>(pair) / 64.0);
            const double f0 = static_cast<double>(x0) / 4096.0;
            const double f1 = static_cast<double>(x1) / 4096.0;
            const double ref0 = (f0 * std::cos(angle) - f1 * std::sin(angle)) * 4096.0;
            const double ref1 = (f0 * std::sin(angle) + f1 * std::cos(angle)) * 4096.0;
            const double e0 = static_cast<double>(r0) - std::llround(ref0);
            const double e1 = static_cast<double>(r1) - std::llround(ref1);
            rope_sq_err += e0 * e0 + e1 * e1;
            rope_n += 2;
        }
    }
    const double rope_rms_lsb = std::sqrt(rope_sq_err / static_cast<double>(rope_n));
    require(rope_rms_lsb < 1.0, "rope pos-pair parity");

    std::array<std::int32_t, 3> logits{0, 0, 0};
    std::array<std::uint32_t, 3> freqs{};
    logits_to_freqs_q16_15(logits.data(), logits.size(), freqs.data());
    require(freqs[0] == 87382 && freqs[1] == 87381 && freqs[2] == 87381, "freq tie remainder");
    require(freqs[0] + freqs[1] + freqs[2] == kFreqTotal, "freq total");
    std::array<std::uint32_t, 4> cdf{};
    logits_to_cdf_q16_15(logits.data(), logits.size(), cdf.data());
    require(cdf[0] == 0 && cdf[3] == kFreqTotal, "cdf total");

    // Verify batched Q8_0 x Q16.15 GEMM is bit-identical to B=1 across edge cases
    // and batch sizes (1, 3, 8, 16, 25).
    {
        std::uint64_t bseed = 0x123456789abcdef0ULL;
        const auto bnext = [&bseed] {
            bseed = bseed * 6364136223846793005ULL + 1442695040888963407ULL;
            return bseed;
        };
        const std::size_t rows = 37;
        const std::size_t cols = 96;  // odd block count (3 blocks) to exercise tail
        std::vector<Q8_0_Block> w(rows * cols / 32);
        for (auto& blk : w) {
            blk.scale_q8_24 = static_cast<std::int32_t>(bnext() & 0x3ffffff) - 0x2000000;
            for (auto& q : blk.qs) q = static_cast<std::int8_t>(bnext() >> 56);
        }
        for (const std::size_t B : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5}, std::size_t{8}, std::size_t{17}}) {
            for (const int range_mode : {0, 1, 2}) {  // 0=i16, 1=i24 (real transformer range), 2=full i32 extremes
                std::vector<std::vector<std::int32_t>> xs(B, std::vector<std::int32_t>(cols));
                std::vector<std::vector<std::int32_t>> ys_batch(B, std::vector<std::int32_t>(rows, 0));
                std::vector<std::vector<std::int32_t>> ys_ref(B, std::vector<std::int32_t>(rows, 0));
                std::vector<const std::int32_t*> x_ptrs(B);
                std::vector<std::int32_t*> y_ptrs(B);
                for (std::size_t t = 0; t < B; ++t) {
                    for (auto& v : xs[t]) {
                        const std::int32_t r = static_cast<std::int32_t>(bnext() >> 32);
                        if (range_mode == 0) v = (r % 65536) - 32768;
                        else if (range_mode == 1) v = (r % 16777216) - 8388608;
                        else v = r;
                    }
                    if (range_mode == 0) {
                        xs[t][0] = 32767;
                        xs[t][1] = -32768;
                    } else if (range_mode == 1) {
                        xs[t][0] = 8388607;
                        xs[t][1] = -8388608;
                        xs[t][2] = 32768;
                        xs[t][3] = -32769;
                    } else {
                        xs[t][0] = kQ16_15Max;
                        xs[t][1] = kQ16_15Min;
                        xs[t][2] = 8388608;
                        xs[t][3] = -8388609;
                    }
                    x_ptrs[t] = xs[t].data();
                    y_ptrs[t] = ys_batch[t].data();
                    matvec_q8_0_q16_15_wide(w.data(), rows, cols, xs[t].data(), ys_ref[t].data());
                }
                matvec_batch_q8_0_q16_15_wide(w.data(), rows, cols, x_ptrs.data(), y_ptrs.data(), B);
                for (std::size_t t = 0; t < B; ++t) {
                    require(ys_batch[t] == ys_ref[t], "batched matvec bit-identical to B=1");
                }
            }
        }
    }

    // Verify HDET2 v3 log2(e)-scaled 2^22 softmax sharpness & exact sum.
    {
        std::array<std::int32_t, 3> sharp{32768 * 4, 32768 * 2, 0};  // deltas: 0, 2.0, 4.0
        std::array<std::uint32_t, 3> fv2{};
        std::array<std::uint32_t, 3> fv3{};
        logits_to_freqs_q16_15(sharp.data(), sharp.size(), fv2.data());
        logits_to_freqs_q16_15_v3(sharp.data(), sharp.size(), fv3.data(), kFreqTotalV3);
        require(fv3[0] + fv3[1] + fv3[2] == kFreqTotalV3, "v3 freq total");
        // True softmax p0 = 1 / (1 + e^-2 + e^-4) ≈ 0.8668; v2 (T=1.4427) gives 1/(1+0.25+0.0625)=0.7619.
        const double p0_v2 = static_cast<double>(fv2[0]) / static_cast<double>(kFreqTotal);
        const double p0_v3 = static_cast<double>(fv3[0]) / static_cast<double>(kFreqTotalV3);
        require(p0_v3 > 0.865 && p0_v3 < 0.869 && p0_v3 > p0_v2 + 0.10, "v3 fixes T=1.4427 softmax flattening");
    }

    std::cout << "{\"ok\":true,\"target\":\"hdet1-intkernels-smoke\",\"rope_rms_lsb\":" << rope_rms_lsb
              << ",\"matvec_fingerprint\":\"" << std::hex << matvec_fingerprint() << std::dec << "\"}\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << "halo_hdet1_int_smoke: " << exc.what() << "\n";
    return 1;
}
