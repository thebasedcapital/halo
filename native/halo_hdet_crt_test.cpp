#include "halo_hdet_crt.hpp"
#include "halo_hdet1_cuda.hpp"
#include "halo_hdet1_gguf.hpp"
#include "halo_hdet1_int.hpp"
#include "halo_crypto.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace halo::hdet1;
using namespace halo::hdet1::crt;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("HDET-CRT test failed: ") + msg);
}

std::string sha256_i32_vec(const std::vector<std::int32_t>& v) {
    const auto d = halo::crypto::sha256(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(v.data()), v.size() * sizeof(std::int32_t)));
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[d[i] >> 4];
        out[i * 2 + 1] = kHex[d[i] & 15];
    }
    return out;
}

std::int64_t exact_dot_backend(const std::int32_t* a, const std::int32_t* b, std::size_t n, void*) {
    std::int64_t s = 0;
    for (std::size_t i = 0; i < n; ++i) s += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
    return s;
}

// Simulates an undocumented Tensor Core accumulator that silently drops bit 0 once |acc| >= 2^23
// (mimicking FP32/truncated-BF16 intermediate rounding warnings from arXiv:2609.37693).
std::int64_t buggy_23bit_trunc_backend(const std::int32_t* a, const std::int32_t* b, std::size_t n, void*) {
    std::int64_t s = 0;
    constexpr std::int64_t kThresh = std::int64_t{1} << 23;
    for (std::size_t i = 0; i < n; ++i) {
        s += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        if (s >= kThresh || s <= -kThresh) {
            s &= ~std::int64_t{1};  // silent 1-ULP truncation at 2^23
        }
    }
    return s;
}

void print_scheme(const char* label, const CrtScheme& s) {
    const double bits = static_cast<double>(s.achieved_bits_q8) / 256.0;
    const double save_pct = s.naive_radix_gemms > 0
        ? (100.0 * (1.0 - static_cast<double>(s.total_gemms) / static_cast<double>(s.naive_radix_gemms)))
        : 0.0;
    std::cout << "  " << std::left << std::setw(26) << label
              << " fmt=" << std::setw(9) << format_name(s.format)
              << " K=" << std::setw(5) << s.inner_dim
              << " target=" << std::setw(2) << s.target_bits << "b"
              << " -> " << std::setw(2) << s.total_gemms << " GEMMs"
              << " (1L=" << s.single_limb_count << ",2L=" << s.two_limb_count << ")"
              << " vs naive=" << std::setw(2) << s.naive_radix_gemms
              << " (" << std::fixed << std::setprecision(1) << (save_pct >= 0 ? "-" : "+") << std::abs(save_pct) << "%)"
              << " M=2^" << std::setprecision(2) << bits << " [";
    for (std::size_t i = 0; i < s.channels.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << s.channels[i].modulus;
        if (s.channels[i].method == LimbMethod::TwoLimbKaratsuba) std::cout << "(K3)";
        else if (s.channels[i].method == LimbMethod::TwoLimbSchoolbook) std::cout << "(S4)";
    }
    std::cout << "]\n";
}

void test_format_bit_roundtrips() {
    std::cout << "[1] Pure-integer OCP FP8/FP6/FP4/INT8 exact bit-encoding verification...\n";
    for (std::int32_t v = -128; v <= 127; ++v) {
        check(format_represents_exact_int(Format::INT8, v), "INT8 contiguous range");
        check(decode_exact_int_bits(Format::INT8, encode_exact_int_bits(Format::INT8, v)) == v, "INT8 roundtrip");
    }
    for (std::int32_t v = -16; v <= 16; ++v) {
        check(format_represents_exact_int(Format::FP8_E4M3, v), "FP8 contiguous [-16,16]");
        check(decode_exact_int_bits(Format::FP8_E4M3, encode_exact_int_bits(Format::FP8_E4M3, v)) == v, "FP8 roundtrip");
    }
    check(!format_represents_exact_int(Format::FP8_E4M3, 17), "FP8 must reject 17");
    check(format_represents_exact_int(Format::FP8_E4M3, 18), "FP8 must accept 18");
    for (std::int32_t v = -8; v <= 8; ++v) {
        check(format_represents_exact_int(Format::FP6_E3M2, v), "FP6 contiguous [-8,8]");
        check(decode_exact_int_bits(Format::FP6_E3M2, encode_exact_int_bits(Format::FP6_E3M2, v)) == v, "FP6 roundtrip");
    }
    check(!format_represents_exact_int(Format::FP6_E3M2, 9), "FP6 must reject 9");
    for (std::int32_t v = -4; v <= 4; ++v) {
        check(format_represents_exact_int(Format::FP4_E2M1, v), "FP4 contiguous [-4,4]");
        check(decode_exact_int_bits(Format::FP4_E2M1, encode_exact_int_bits(Format::FP4_E2M1, v)) == v, "FP4 roundtrip");
    }
    check(format_represents_exact_int(Format::FP4_E2M1, 6), "FP4 must accept 6");
    check(!format_represents_exact_int(Format::FP4_E2M1, 5), "FP4 must reject 5");
    std::cout << "  PASS: all OCP INT8/FP8_E4M3/FP6_E3M2/FP4_E2M1 bit encodings verified exact.\n";
}

void test_combinatorial_planner() {
    std::cout << "[2] Combinatorial Mixed-Limb CRT Scheme Optimizer (arXiv:2609.37693):\n";
    for (Format fmt : {Format::INT8, Format::FP8_E4M3, Format::FP6_E3M2, Format::FP4_E2M1}) {
        const unsigned acc = (fmt == Format::INT8) ? 31u : 24u;
        print_scheme("HDET1 Q8_0 fits_i16", solve_crt_scheme(fmt, 28u, 32u, acc, 8u, 16u));
        print_scheme("HDET1 Q8_0 fits_i24", solve_crt_scheme(fmt, 36u, 32u, acc, 8u, 24u));
        print_scheme("HDET1 Q8_0 fits_i32", solve_crt_scheme(fmt, 44u, 32u, acc, 8u, 32u));
    }
    // Also check large-K dense integer GEMMs (K=4096 & K=16384 with 24-bit FP32 Tensor Core accumulator!)
    print_scheme("Dense INT16xINT8 K=4096",  solve_crt_scheme(Format::FP8_E4M3, 36u, 4096u,  24u, 8u, 16u));
    print_scheme("Dense INT16xINT8 K=16384", solve_crt_scheme(Format::FP8_E4M3, 38u, 16384u, 24u, 8u, 16u));
    print_scheme("Dense INT16xINT8 K=16384", solve_crt_scheme(Format::FP4_E2M1, 38u, 16384u, 24u, 8u, 16u));
    print_scheme("Dense FP64-eqv  K=16384",  solve_crt_scheme(Format::FP8_E4M3, 56u, 16384u, 24u, 53u, 53u));
}

std::int64_t cuda_gpu_dot_backend(const std::int32_t* a, const std::int32_t* b, std::size_t n, void*) {
    const std::size_t blocks = (n + 31u) / 32u;
    const std::size_t padded = blocks * 32u;
    std::vector<intk::Q8_0_Block> w(blocks);
    std::vector<std::int32_t> x(padded, 0);
    for (std::size_t bi = 0; bi < blocks; ++bi) {
        w[bi].scale_q8_24 = (std::int32_t{1} << 24);  // exact 1.0 in Q8.24
        for (std::size_t i = 0; i < 32u; ++i) {
            const std::size_t idx = bi * 32u + i;
            w[bi].qs[i] = (idx < n) ? static_cast<std::int8_t>(a[idx]) : 0;
            if (idx < n) x[idx] = b[idx];
        }
    }
    std::int32_t y = 0;
    const std::int32_t* xp = x.data();
    std::int32_t* yp = &y;
    const bool ok = intk::cuda_matvec_batch_q8_0_q16_15_wide(w.data(), 1u, padded, &xp, &yp, 1u);
    intk::cuda_evict_weights(w.data());
    check(ok, "CUDA GPU probe backend execution failed");
    return static_cast<std::int64_t>(y);
}

void test_startup_exactness_probe() {
    std::cout << "[3] Startup 2^24 Hardware Accumulator Exactness Probe:\n";
    const auto t0 = std::chrono::steady_clock::now();
    const auto ok_res = probe_accumulator_exactness(24u, exact_dot_backend);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(ok_res.exact && ok_res.vectors_tested == 4u, "exact backend must pass 2^24 probe");
    std::cout << "  PASS exact CPU backend: " << ok_res.vectors_tested << " adversarial vectors @ 2^24-1 in "
              << std::fixed << std::setprecision(2) << ms << " ms\n";

    if (intk::cuda_available()) {
        intk::set_cuda_enabled(true);
        const auto tg0 = std::chrono::steady_clock::now();
        const auto gpu_res = probe_accumulator_exactness(24u, cuda_gpu_dot_backend);
        const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        check(gpu_res.exact && gpu_res.vectors_tested == 4u, "CUDA GPU backend must pass 2^24 probe");
        std::cout << "  PASS live CUDA GPU (" << intk::cuda_device_name() << "): "
                  << gpu_res.vectors_tested << " adversarial vectors @ 2^24-1 in "
                  << std::fixed << std::setprecision(2) << gms << " ms (0-ULP exact)\n";
    }

    const auto bad_res = probe_accumulator_exactness(24u, buggy_23bit_trunc_backend);
    check(!bad_res.exact, "truncated 23-bit accumulator must be caught by startup probe");
    std::cout << "  PASS fault injection: buggy 23-bit truncated accumulator caught on vec #"
              << bad_res.first_failed_vector << " (expected=" << bad_res.expected_sum
              << " observed=" << bad_res.observed_sum << ", " << bad_res.detail << ")\n";
}

void test_adversarial_q8_matvec() {
    std::cout << "[4] Adversarial Q8_0 x Q16.15 Matvec Bit-Identity (CPU vs CUDA vs INT8/FP8/FP6/FP4 CRT):\n";
    std::mt19937 rng(0x43525431u);
    constexpr std::size_t kRows = 64;
    constexpr std::size_t kCols = 192;  // 6 Q8_0 blocks: 2 i16, 2 i24, 2 full i32!
    const std::size_t blocks = kCols / 32;
    std::vector<intk::Q8_0_Block> w(kRows * blocks);
    for (auto& blk : w) {
        blk.scale_q8_24 = static_cast<std::int32_t>((rng() % 200000u) - 100000);
        for (auto& q : blk.qs) q = static_cast<std::int8_t>(static_cast<int>(rng() % 256u) - 128);
    }
    std::vector<std::int32_t> x(kCols);
    for (std::size_t i = 0; i < 64; ++i) x[i] = static_cast<std::int32_t>(static_cast<int>(rng() % 65536u) - 32768);
    for (std::size_t i = 64; i < 128; ++i) x[i] = static_cast<std::int32_t>(static_cast<int>(rng() % 16777216u) - 8388608);
    for (std::size_t i = 128; i < 192; ++i) x[i] = static_cast<std::int32_t>(rng());
    // Inject extreme boundaries
    x[0] = -32768; x[1] = 32767; x[64] = -8388608; x[65] = 8388607;
    x[128] = std::numeric_limits<std::int32_t>::min();
    x[129] = std::numeric_limits<std::int32_t>::max();

    // CPU reference (disable CUDA temporarily to guarantee CPU path)
    intk::set_cuda_enabled(false);
    std::vector<std::int32_t> y_cpu(kRows);
    intk::matvec_q8_0_q16_15_wide(w.data(), kRows, kCols, x.data(), y_cpu.data());
    const std::string h_cpu = sha256_i32_vec(y_cpu);

    for (Format fmt : {Format::INT8, Format::FP8_E4M3, Format::FP6_E3M2, Format::FP4_E2M1}) {
        std::vector<std::int32_t> y_crt(kRows);
        CrtMatvecStats st{};
        const unsigned acc = (fmt == Format::INT8) ? 31u : 24u;
        matvec_q8_0_q16_15_crt(w.data(), kRows, kCols, x.data(), y_crt.data(), fmt, acc, true, &st);
        check(y_crt == y_cpu, "CRT matvec mismatch vs CPU reference");
        std::cout << "  PASS " << std::setw(8) << format_name(fmt)
                  << " sha256=" << sha256_i32_vec(y_crt).substr(0, 16)
                  << " (0 LSB diff; gemms=" << st.total_lowp_gemms << " vs naive=" << st.naive_radix_gemms << ")\n";
    }

    if (intk::cuda_available()) {
        intk::set_cuda_enabled(true);
        std::vector<std::int32_t> y_gpu(kRows);
        const std::int32_t* xp = x.data();
        std::int32_t* yp = y_gpu.data();
        const bool ran = intk::cuda_matvec_batch_q8_0_q16_15_wide(w.data(), kRows, kCols, &xp, &yp, 1u);
        check(ran && y_gpu == y_cpu, "CUDA GPU matvec mismatch vs CPU/CRT");
        std::cout << "  PASS CUDA GPU (" << intk::cuda_device_name()
                  << ") sha256=" << sha256_i32_vec(y_gpu).substr(0, 16) << " (0 LSB diff!)\n";
        intk::cuda_evict_weights(w.data());
    }
}

void test_real_llm_weights(const std::string& gguf_path) {
    if (!std::filesystem::exists(gguf_path)) {
        std::cout << "[5] Skipping real LLM test (not found: " << gguf_path << ")\n";
        return;
    }
    std::cout << "[5] Real LLM Weight Verification on " << gguf_path << ":\n";
    const auto model = gguf::read_model_file(gguf_path);
    const std::size_t dim = static_cast<std::size_t>(model.config.embedding_length);
    const auto emb_q3_12 = gguf::token_embedding_q3_12(model, 42u);
    const auto norm_w = gguf::read_f32_tensor_q19_12(model, gguf::require_tensor(model, "blk.0.attn_norm.weight"));
    std::vector<std::int32_t> x_q16_15(dim);
    for (std::size_t i = 0; i < dim; ++i) x_q16_15[i] = static_cast<std::int32_t>(emb_q3_12[i]) << 3;
    std::vector<std::int32_t> x_norm(dim);
    intk::rmsnorm_q16_15_to_q16_15(x_q16_15.data(), norm_w.data(), dim, 168, x_norm.data());

    const std::string q_name = "blk.0.attn_q.weight";
    const auto& t_q = gguf::require_tensor(model, q_name);
    const auto w_q = gguf::read_q8_0_tensor(model, t_q);
    const std::size_t rows = static_cast<std::size_t>(t_q.dims[1]);
    const std::size_t cols = static_cast<std::size_t>(t_q.dims[0]);
    check(cols == dim, "blk.0.attn_q cols == embedding_length");

    intk::set_cuda_enabled(false);
    std::vector<std::int32_t> y_cpu(rows);
    intk::matvec_q8_0_q16_15_wide(w_q.data(), rows, cols, x_norm.data(), y_cpu.data());
    const std::string h_cpu = sha256_i32_vec(y_cpu);
    std::cout << "  blk.0.attn_q.weight (" << rows << "x" << cols << ") CPU sha256=" << h_cpu.substr(0, 16) << "\n";

    for (Format fmt : {Format::INT8, Format::FP8_E4M3, Format::FP6_E3M2, Format::FP4_E2M1}) {
        std::vector<std::int32_t> y_crt(rows);
        CrtMatvecStats st{};
        const unsigned acc = (fmt == Format::INT8) ? 31u : 24u;
        matvec_q8_0_q16_15_crt(w_q.data(), rows, cols, x_norm.data(), y_crt.data(), fmt, acc, true, &st);
        check(y_crt == y_cpu, "Real LLM blk.0.attn_q CRT mismatch vs CPU");
        const double save = 100.0 * (1.0 - static_cast<double>(st.total_lowp_gemms) / static_cast<double>(st.naive_radix_gemms));
        std::cout << "  PASS " << std::setw(8) << format_name(fmt)
                  << " sha256=" << sha256_i32_vec(y_crt).substr(0, 16)
                  << " (0 LSB diff; blocks i16=" << st.blocks_i16 << " i24=" << st.blocks_i24 << " i32=" << st.blocks_i32
                  << "; GEMMs " << st.total_lowp_gemms << " vs naive " << st.naive_radix_gemms
                  << ", " << std::fixed << std::setprecision(1) << -save << "%)\n";
    }

    if (intk::cuda_available()) {
        intk::set_cuda_enabled(true);
        std::vector<std::int32_t> y_gpu(rows);
        const std::int32_t* xp = x_norm.data();
        std::int32_t* yp = y_gpu.data();
        const bool ran = intk::cuda_matvec_batch_q8_0_q16_15_wide(w_q.data(), rows, cols, &xp, &yp, 1u);
        check(ran && y_gpu == y_cpu, "Real LLM CUDA GPU mismatch vs CPU/CRT");
        std::cout << "  PASS CUDA GPU (" << intk::cuda_device_name()
                  << ") sha256=" << sha256_i32_vec(y_gpu).substr(0, 16) << " (100% 6-WAY BIT-IDENTICAL!)\n";
        intk::cuda_evict_weights(w_q.data());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        test_format_bit_roundtrips();
        test_combinatorial_planner();
        test_startup_exactness_probe();
        test_adversarial_q8_matvec();
        const std::string model_path = (argc > 1) ? std::string(argv[1])
            : "/home/dell/data/models/SmolLM2-360M-Instruct-Q8_0.gguf";
        test_real_llm_weights(model_path);
        std::cout << "\nALL HDET-CRT TESTS PASSED (100% BIT-EXACT, ZERO FLOATS)!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
