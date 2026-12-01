#pragma once

#include "halo_hdet1_int.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace halo::hdet1::crt {

// Low-precision hardware Tensor Core formats supported by the combinatorial
// mixed-limb Chinese Remainder Theorem (CRT) exact integer GEMM planner
// (inspired by Mazumder, Calotoiu & Hoefler, arXiv:2609.37693).
enum class Format : std::uint8_t {
    INT8 = 0,      // Exact contiguous integers in [-128, 127] (INT32 or FP32 acc)
    FP8_E4M3 = 1,  // OCP E4M3FN: exact contiguous integers in [-16, 16] (FP32 acc)
    FP6_E3M2 = 2,  // OCP E3M2:   exact contiguous integers in [-8, 8]   (FP32 acc)
    FP4_E2M1 = 3,  // OCP E2M1:   exact contiguous integers in [-4, 4]   (FP32 acc)
};

enum class LimbMethod : std::uint8_t {
    SingleLimb = 1,       // 1 low-precision GEMM:  a * b
    TwoLimbKaratsuba = 3, // 3 low-precision GEMMs: a0*b0, a1*b1, (a0+a1)*(b0+b1)
    TwoLimbSchoolbook = 4 // 4 low-precision GEMMs: a0*b0, a0*b1, a1*b0, a1*b1
};

struct CrtChannel {
    std::uint32_t modulus = 0;      // Prime power p^e; pairwise coprime across scheme
    std::uint32_t prime_base = 0;   // Underlying prime p
    LimbMethod method = LimbMethod::SingleLimb;
    std::uint32_t gemm_cost = 1;    // 1, 3, or 4 low-precision GEMMs
    std::uint8_t scale_shift = 0;   // Exact power-of-2 operand scale 2^scale_shift (0 for INT8; 1/4/9 for FP4/FP6/FP8)
    std::int32_t limb_max = 0;      // Max |limb| (exact in scaled Format)
    std::int32_t sum_limb_max = 0;  // Max |a0+a1| for Karatsuba (also exact in scaled Format)
    std::int32_t radix_b = 1;       // Radix B for 2-limb channels: lut_d0[r] + B * lut_d1[r] == r (mod modulus)
    // Precomputed O(1) modular residue lookup tables (size == modulus for lut_d0; also for lut_d1 when 2-limb).
    std::vector<std::int32_t> lut_d0;
    std::vector<std::int32_t> lut_d1;
};

struct CrtScheme {
    Format format = Format::FP8_E4M3;
    unsigned target_bits = 0;           // Guaranteed exact signed range (-2^(target_bits-1), 2^(target_bits-1))
    std::size_t inner_dim = 0;          // Inner dimension K
    unsigned acc_exact_bits = 24;       // Hardware accumulator exact integer bits (24 for FP32, 31 for INT32)
    std::uint32_t total_gemms = 0;      // Total low-precision GEMMs (minimized)
    std::uint32_t single_limb_count = 0;
    std::uint32_t two_limb_count = 0;
    std::uint32_t naive_radix_gemms = 0; // Baseline naive radix-splitting GEMM count for comparison
    unsigned achieved_bits_q8 = 0;      // log2(prod m_i) * 256 (pure integer)
    std::vector<CrtChannel> channels;
    // Precomputed Garner mixed-radix inverses: garner_inv[i][j] = m_j^{-1} mod m_i for j < i.
    std::vector<std::vector<std::uint32_t>> garner_inv;
};

[[nodiscard]] const char* format_name(Format fmt) noexcept;

// Pure-integer bit-exact OCP format representability checks (zero floats).
// When scale_shift > 0, checks whether v * 2^-scale_shift has an exact zero-rounding
// hardware encoding in `fmt` (e.g. scale_shift=1 maps FP4 E2M1 to exact integers in [-12,12]).
[[nodiscard]] bool format_represents_exact_scaled_int(Format fmt, std::uint8_t scale_shift, std::int32_t v) noexcept;
[[nodiscard]] bool format_represents_exact_int(Format fmt, std::int32_t v) noexcept;

// Pure-integer OCP FP8 E4M3FN / FP6 E3M2 / FP4 E2M1 exact integer encode & decode.
// Throws std::runtime_error if `v` is not exactly representable at 2^-scale_shift.
[[nodiscard]] std::uint8_t encode_exact_scaled_int_bits(Format fmt, std::uint8_t scale_shift, std::int32_t v);
[[nodiscard]] std::int32_t decode_exact_scaled_int_bits(Format fmt, std::uint8_t scale_shift, std::uint8_t bits) noexcept;
[[nodiscard]] std::uint8_t encode_exact_int_bits(Format fmt, std::int32_t v);
[[nodiscard]] std::int32_t decode_exact_int_bits(Format fmt, std::uint8_t bits) noexcept;

// Exact combinatorial optimizer (0/1 grouped knapsack over pairwise-coprime prime-power
// moduli) finding the minimum-GEMM mixed-limb CRT schedule whose modulus product M
// strictly exceeds 2^target_bits and whose per-GEMM worst-case inner product
// K * sum_limb_max^2 < 2^acc_exact_bits.
[[nodiscard]] CrtScheme solve_crt_scheme(
    Format fmt,
    unsigned target_bits,
    std::size_t inner_dim,
    unsigned acc_exact_bits = 24,
    unsigned naive_weight_bits = 8,
    unsigned naive_act_bits = 24
);

// Evaluate one exact integer dot product sum_{k=0}^{n-1} a[k]*b[k] through a
// solved CrtScheme, optionally bit-verifying every single low-precision operand
// through encode_exact_int_bits/decode_exact_int_bits and checking every partial
// accumulator stays strictly below 2^acc_exact_bits.
[[nodiscard]] std::int64_t crt_dot_exact(
    const CrtScheme& scheme,
    const std::int32_t* a,
    const std::int32_t* b,
    std::size_t n,
    bool verify_format_bits = true
);

// Exact Garner mixed-radix CRT reconstruction of a signed integer in (-M/2, M/2]
// from canonical residues r[i] in [0, m_i - 1]. Pure integer (__int128, zero floats).
[[nodiscard]] std::int64_t garner_reconstruct_signed(
    const CrtScheme& scheme,
    const std::uint32_t* residues
);

// Drop-in integer-only HDET1 Q8_0 x Q16.15 matvec executed via adaptive mixed-limb CRT
// (automatically selecting 28-bit i16, 36-bit i24, or 44-bit i32 schemes per block).
// Guaranteed 100% bit-identical to halo::hdet1::intk::matvec_q8_0_q16_15_wide.
struct CrtMatvecStats {
    std::uint64_t blocks_i16 = 0;
    std::uint64_t blocks_i24 = 0;
    std::uint64_t blocks_i32 = 0;
    std::uint64_t total_lowp_gemms = 0;
    std::uint64_t naive_radix_gemms = 0;
};

void matvec_q8_0_q16_15_crt(
    const intk::Q8_0_Block* weights,
    std::size_t rows,
    std::size_t cols,
    const std::int32_t* x,
    std::int32_t* y,
    Format fmt,
    unsigned acc_exact_bits = 24,
    bool verify_format_bits = true,
    CrtMatvecStats* stats = nullptr
);

// Startup hardware accumulator exactness self-test (directly addressing the
// undocumented Blackwell B200/B300 accumulator truncation caveat in arXiv:2609.37693).
// Callback `dot_backend(a, b, n)` computes a candidate hardware/simulated dot product.
struct ProbeResult {
    bool exact = false;
    std::uint32_t vectors_tested = 0;
    std::uint32_t first_failed_vector = 0;
    std::int64_t expected_sum = 0;
    std::int64_t observed_sum = 0;
    std::string detail;
};

using DotBackendFn = std::int64_t (*)(const std::int32_t* a, const std::int32_t* b, std::size_t n, void* ctx);

[[nodiscard]] ProbeResult probe_accumulator_exactness(
    unsigned acc_exact_bits,
    DotBackendFn backend,
    void* ctx = nullptr
);

}  // namespace halo::hdet1::crt
