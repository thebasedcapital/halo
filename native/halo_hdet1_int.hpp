#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace halo::hdet1::intk {

constexpr std::int16_t kQ3_12Min = -32768;
constexpr std::int16_t kQ3_12Max = 32767;
constexpr std::uint32_t kFreqTotal = 1u << 18;
constexpr std::uint32_t kFreqBitsV3 = 22;
constexpr std::uint32_t kFreqTotalV3 = 1u << kFreqBitsV3;
constexpr std::uint32_t kFreqBitsV4 = 24;
constexpr std::uint32_t kFreqTotalV4 = 1u << kFreqBitsV4;
constexpr std::int32_t kQ16_15Min = -2147483648;
constexpr std::int32_t kQ16_15Max = 2147483647;

struct Q8_0_Block {
    std::int32_t scale_q8_24 = 0;
    std::array<std::int8_t, 32> qs{};
};

[[nodiscard]] std::int64_t round_shift_even(std::int64_t value, unsigned shift);
[[nodiscard]] std::int16_t sat_q3_12(std::int64_t value);
[[nodiscard]] std::int32_t sat_q16_15(std::int64_t value);
[[nodiscard]] std::int32_t add_sat_q16_15(std::int32_t a, std::int32_t b);
[[nodiscard]] std::int32_t fp16_to_q8_24(std::uint16_t bits);

[[nodiscard]] std::int32_t q8_0_dot_q3_12(const Q8_0_Block& block, const std::int16_t* x);
void matvec_q8_0_q3_12(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int16_t* x, std::int16_t* y);
void matvec_q8_0_q3_12_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int16_t* x, std::int32_t* y);
void matvec_q8_0_q16_15_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int32_t* x, std::int32_t* y);
// Batched deterministic Q8_0 x Q16.15 matrix-matrix multiply: produces outputs
// bit-identical to calling matvec_q8_0_q16_15_wide independently for each lane
// b in [0, batch), while loading every Q8_0 weight block once per batch tile.
void matvec_batch_q8_0_q16_15_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols,
                                   const std::int32_t* const* xs, std::int32_t* const* ys, std::size_t batch);
[[nodiscard]] bool matvec_fast_path_enabled();
// Deterministic worker parallelism. `parallel_for` splits [0, n) into
// contiguous per-worker slices (disjoint writes only; slice boundaries never
// change computed values) over a persistent per-thread pool. Runs inline when
// the effective worker count is 1. `fn` must not throw for numeric work; a
// throwing slice is rethrown on the calling thread.
void parallel_for(std::size_t n, void (*fn)(std::size_t begin, std::size_t end, void* ctx), void* ctx);
[[nodiscard]] unsigned worker_threads();
// Thread-local override of HDET1_THREADS for nested parallel sections (e.g.
// HLN6 encode block workers each get HDET1_THREADS / block_workers).
class ScopedWorkerThreads {
public:
    explicit ScopedWorkerThreads(unsigned n);
    ~ScopedWorkerThreads();
    ScopedWorkerThreads(const ScopedWorkerThreads&) = delete;
    ScopedWorkerThreads& operator=(const ScopedWorkerThreads&) = delete;

private:
    unsigned prev_;
};
void dequantize_q8_0_row_q16_15(const Q8_0_Block* row, std::size_t blocks, std::int32_t* y);
void dequantize_q8_0_row_q3_12(const Q8_0_Block* row, std::size_t blocks, std::int16_t* y);

void rmsnorm_q3_12(const std::int16_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int16_t* y);
// RMSNorm Q16.15 mean-square uses __int128: 576 * int32^2 exceeds int64.
void rmsnorm_q16_15_to_q3_12(const std::int32_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int16_t* y);
void rmsnorm_q16_15_to_q16_15(const std::int32_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y);
void rmsnorm_q16_15_to_q16_15(const std::int32_t* x, const std::int32_t* weight_q19_12, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y);
void add_sat_q16_15_vec(std::int32_t* dst, const std::int32_t* src, std::size_t n);
void silu_mul_q16_15(const std::int32_t* gate, const std::int32_t* up, std::size_t n, std::int32_t* out);
void rope_heads_q16_15(std::int32_t* x, std::size_t heads, std::size_t head_dim, std::uint32_t pos);
[[nodiscard]] std::int16_t silu_q3_12(std::int16_t x);
[[nodiscard]] std::int32_t silu_q16_15(std::int32_t x);
void rope_pair_q16_15(std::int32_t x0, std::int32_t x1, std::uint32_t pos, std::uint32_t pair, std::int32_t& y0, std::int32_t& y1);
// Attention helpers over Q16.15 vectors; __int128 accumulation keeps worst-case inputs UB-free.
[[nodiscard]] std::int32_t attn_score_q3_12(const std::int32_t* q, const std::int32_t* k, std::size_t n);
void attn_score_q3_12_3x(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                         const std::int32_t* k, std::size_t n,
                         std::int32_t& s0, std::int32_t& s1, std::int32_t& s2);
void attn_scores_gqa3_q3_12(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                            const std::int32_t* k_base, std::size_t seq_len, std::size_t head_dim,
                            bool k_fits_28,
                            std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
                            std::int32_t& max0, std::int32_t& max1, std::int32_t& max2);
void attn_score_weights_q0_30(const std::int32_t* scores, std::size_t n, std::int32_t max_score,
                              std::uint32_t* weights, std::uint64_t& weight_sum,
                              std::int32_t scale_log2e_q16 = 94548);
[[nodiscard]] std::int32_t attn_weighted_avg_q16_15(const std::uint32_t* w, const std::int32_t* v, std::size_t n, std::uint64_t w_sum);
void attn_weighted_avg_q16_15_3x(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                 const std::int32_t* v, std::size_t n,
                                 std::uint64_t w_sum0, std::uint64_t w_sum1, std::uint64_t w_sum2,
                                 std::int32_t& o0, std::int32_t& o1, std::int32_t& o2);
void attn_weighted_avg_gqa3_rows(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                 const std::int32_t* v_base, std::size_t v_stride, std::size_t head_dim,
                                 std::size_t seq_len,
                                 std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
                                 const std::uint32_t* v_max_abs,
                                 std::int32_t* o0, std::int32_t* o1, std::int32_t* o2);
// QuaRot exact rational Hadamard H_64/8 (>> 3, round half-to-even) and compressed int16 KV-cache kernels.
void fwht64_q16_15(const std::int32_t* src, std::int32_t* dst);
void quantize_quarot_head_i16(const std::int32_t* src_q16_15, std::int16_t* dst_i16,
                              std::uint8_t& shift_out, std::uint32_t* head_max_abs_out = nullptr);
void attn_scores_gqa3_quarot_i16_q3_12(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                                       const std::int16_t* k_rot_i16_base, const std::uint8_t* k_shifts,
                                       std::size_t seq_len,
                                       std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
                                       std::int32_t& max0, std::int32_t& max1, std::int32_t& max2);
void attn_weighted_avg_gqa3_quarot_i16_rows(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                            const std::int16_t* v_rot_i16_base, const std::uint8_t* v_shifts,
                                            std::size_t seq_len,
                                            std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
                                            std::uint32_t v_head_max_abs,
                                            std::int32_t* o0, std::int32_t* o1, std::int32_t* o2);
void rope_pair_q3_12(std::int16_t x0, std::int16_t x1, std::uint32_t pos, std::uint32_t pair, std::int16_t& y0, std::int16_t& y1);

constexpr std::uint32_t kCdfLutBits = 10;
constexpr std::uint32_t kCdfLutSize = 1u << kCdfLutBits;

void logits_to_freqs_q16_15(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs);
void logits_to_cdf_q16_15(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf);
// HDET2 (det_spec_version=3) frequency shaping: applies the exact log2(e)
// logit scale with linear exp2 LUT interpolation and configurable total
// frequency precision (default 2^22, eliminating the accidental T=1.4427
// softmax flattening and 18.75% vocab floor overhead of HLN6 v2).
void logits_to_freqs_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs,
                               std::uint32_t freq_total = kFreqTotalV3);
void logits_to_cdf_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                             std::uint32_t freq_total = kFreqTotalV3);
void logits_to_cdf_lut_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                                 std::uint32_t* lut, std::uint32_t freq_total = kFreqTotalV3);
// HDET2 v4 frequency shaping: exact integer exp2 range reduction down to 2^-30
// (eliminating the v3 2^-16 dead-token weight clamp that leaked mass onto
// low-probability tail tokens) with 2^24 default rANS precision.
void logits_to_freqs_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs,
                               std::uint32_t freq_total = kFreqTotalV4);
void logits_to_freqs_q16_15_v4_masked(const std::int32_t* logits, const std::uint8_t* banned,
                                      std::size_t n, std::size_t valid_n, std::uint32_t* freqs,
                                      std::uint32_t freq_total = kFreqTotalV4);
void logits_to_cdf_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                             std::uint32_t freq_total = kFreqTotalV4);
void logits_to_cdf_lut_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                                 std::uint32_t* lut, std::uint32_t freq_total = kFreqTotalV4,
                                 std::uint32_t* top1_out = nullptr);

}  // namespace halo::hdet1::intk
