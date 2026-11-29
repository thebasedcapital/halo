#include "halo_hdet1_int.hpp"
#include "halo_hdet1_cuda.hpp"
#include "hdet1_tables/hdet1_tables.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>

#include <cstdlib>
#include <thread>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
namespace halo::hdet1::intk {
namespace {

constexpr std::int32_t kI32Max = std::numeric_limits<std::int32_t>::max();
constexpr std::int32_t kI32Min = std::numeric_limits<std::int32_t>::min();
__extension__ using int128_t = __int128;
__extension__ using uint128_t = unsigned __int128;


[[nodiscard]] bool force_scalar() {
    const char* v = std::getenv("HDET1_FORCE_SCALAR");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

constexpr unsigned kMaxWorkers = 64;

[[nodiscard]] unsigned worker_threads_env() {
    const char* v = std::getenv("HDET1_THREADS");
    if (v == nullptr || v[0] == '\0') {
        const unsigned hw = std::thread::hardware_concurrency();
        return hw == 0 ? 1u : std::min(hw, 8u);
    }
    char* end = nullptr;
    const auto n = std::strtoul(v, &end, 10);
    return (end == v || n == 0) ? 1u : static_cast<unsigned>(std::min<unsigned long>(n, kMaxWorkers));
}

[[nodiscard]] unsigned worker_threads_cached() {
    static const unsigned env = worker_threads_env();
    return env;
}

thread_local unsigned tls_worker_override = 0;

// Persistent helper-thread pool. Numeric results never depend on the slicing:
// jobs write disjoint output ranges and every per-item value is a pure
// function of the inputs. Job payloads are published before the release
// epoch increment and read after the acquire epoch load.
class WorkerPool {
public:
    using Fn = void (*)(std::size_t, std::size_t, void*);

    explicit WorkerPool(unsigned helpers) {
        helpers_.reserve(helpers);
        for (unsigned w = 0; w < helpers; ++w) {
            helpers_.emplace_back([this, w] { helper_loop(w + 1u); });
        }
    }

    ~WorkerPool() {
        quit_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        wake_sleepers();
        for (auto& t : helpers_) t.join();
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void run(std::size_t n, Fn fn, void* ctx) {
        if (n == 0) return;
        if (helpers_.empty()) {
            fn(0, n, ctx);
            return;
        }
        fn_ = fn;
        ctx_ = ctx;
        n_ = n;
        remaining_.store(static_cast<unsigned>(helpers_.size()), std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        wake_sleepers();
        run_slice(0);
        // Bounded spin, then yield: with more workers than free hardware
        // threads (SMT or a loaded host), pure spinning starves the very
        // helpers this loop waits for.
        unsigned spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) {
            if (++spins < 4096u) {
                pause_spin();
            } else {
                std::this_thread::yield();
            }
        }
        if (error_ != nullptr) {
            const auto err = error_;
            error_ = nullptr;
            std::rethrow_exception(err);
        }
    }

private:
    static void pause_spin() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    void wake_sleepers() {
        if (sleepers_.load(std::memory_order_acquire) > 0) {
            const std::lock_guard<std::mutex> lock(mu_);
            cv_.notify_all();
        }
    }

    void run_slice(unsigned w) {
        const auto workers = static_cast<unsigned>(helpers_.size()) + 1u;
        const std::size_t begin = n_ * w / workers;
        const std::size_t end = n_ * (w + 1u) / workers;
        if (begin < end) fn_(begin, end, ctx_);
    }

    void helper_loop(unsigned w) {
        std::uint64_t seen = 0;
        for (;;) {
            unsigned spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen) {
                if (++spins < 4096u) {
                    pause_spin();
                    continue;
                }
                std::unique_lock<std::mutex> lock(mu_);
                sleepers_.fetch_add(1, std::memory_order_release);
                cv_.wait(lock, [&] { return epoch_.load(std::memory_order_acquire) != seen; });
                sleepers_.fetch_sub(1, std::memory_order_release);
            }
            seen = epoch_.load(std::memory_order_acquire);
            if (quit_.load(std::memory_order_acquire)) return;
            try {
                run_slice(w);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(mu_);
                if (error_ == nullptr) error_ = std::current_exception();
            }
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> helpers_;
    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    Fn fn_ = nullptr;
    void* ctx_ = nullptr;
    std::size_t n_ = 0;
    alignas(64) std::atomic<unsigned> remaining_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> quit_{false};
    std::exception_ptr error_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
};

// One pool per (calling thread, worker count): nested sections (HLN6 encode
// block workers) each keep their own helpers and never share job state.
WorkerPool& pool_for(unsigned workers) {
    thread_local std::array<std::unique_ptr<WorkerPool>, kMaxWorkers + 1> pools;
    auto& slot = pools[workers];
    if (slot == nullptr) slot = std::make_unique<WorkerPool>(workers - 1u);
    return *slot;
}

[[nodiscard]] std::uint64_t abs_i64(std::int64_t v) {
    return v < 0 ? static_cast<std::uint64_t>(-(v + 1)) + 1u : static_cast<std::uint64_t>(v);
}

[[nodiscard]] std::int32_t sat_i32_signed_mag(bool neg, std::uint64_t mag) {
    if (neg) {
        if (mag >= 0x80000000ULL) return kI32Min;
        return -static_cast<std::int32_t>(mag);
    }
    if (mag > static_cast<std::uint64_t>(kI32Max)) return kI32Max;
    return static_cast<std::int32_t>(mag);
}

[[nodiscard]] std::uint64_t round_shift_even_u64(std::uint64_t value, unsigned shift) {
    if (shift == 0) return value;
    if (shift >= 64) return 0;
    const std::uint64_t mask = (std::uint64_t{1} << shift) - 1u;
    const std::uint64_t half = std::uint64_t{1} << (shift - 1u);
    std::uint64_t q = value >> shift;
    const std::uint64_t r = value & mask;
    if (r > half || (r == half && (q & 1u) != 0)) ++q;
    return q;
}
[[nodiscard]] uint128_t round_shift_even_u128(uint128_t value, unsigned shift) {
    if (shift == 0) return value;
    const uint128_t mask = (static_cast<uint128_t>(1) << shift) - 1u;
    const uint128_t half = static_cast<uint128_t>(1) << (shift - 1u);
    uint128_t q = value >> shift;
    const uint128_t r = value & mask;
    if (r > half || (r == half && (q & 1u) != 0)) ++q;
    return q;
}

[[nodiscard]] std::int64_t round_shift_even_i128(int128_t value, unsigned shift) {
    const bool neg = value < 0;
    const auto mag = static_cast<uint128_t>(neg ? -value : value);
    const auto rounded = round_shift_even_u128(mag, shift);
    const auto i64_max_u = static_cast<uint128_t>(std::numeric_limits<std::int64_t>::max());
    if (!neg) return rounded > i64_max_u ? std::numeric_limits<std::int64_t>::max() : static_cast<std::int64_t>(rounded);
    if (rounded > i64_max_u + 1u) return std::numeric_limits<std::int64_t>::min();
    if (rounded == i64_max_u + 1u) return std::numeric_limits<std::int64_t>::min();
    return -static_cast<std::int64_t>(rounded);
}

[[nodiscard]] std::uint64_t isqrt_u64(std::uint64_t x) {
    if (x == 0) return 0;
    std::uint64_t out = 0;
    const unsigned shift = static_cast<unsigned>((63 - __builtin_clzll(x)) & ~1);
    std::uint64_t bit = std::uint64_t{1} << shift;
    while (bit != 0) {
        if (x >= out + bit) {
            x -= out + bit;
            out = (out >> 1) + bit;
        } else {
            out >>= 1;
        }
        bit >>= 2;
    }
    return out;
}

[[nodiscard]] std::uint64_t isqrt_u128(uint128_t x) {
    if (x == 0) return 0;
    const auto hi = static_cast<std::uint64_t>(x >> 64);
    if (hi == 0) return isqrt_u64(static_cast<std::uint64_t>(x));
    uint128_t out = 0;
    const unsigned shift = static_cast<unsigned>((127 - __builtin_clzll(hi)) & ~1);
    uint128_t bit = static_cast<uint128_t>(1) << shift;
    while (bit != 0) {
        if (x >= out + bit) {
            x -= out + bit;
            out = (out >> 1) + bit;
        } else {
            out >>= 1;
        }
        bit >>= 2;
    }
    return out > static_cast<uint128_t>(std::numeric_limits<std::uint64_t>::max()) ? std::numeric_limits<std::uint64_t>::max()
                                                                                   : static_cast<std::uint64_t>(out);
}

// Exact 128-bit Barrett reciprocal for unsigned 63-bit division by d in [1, 2^62]:
// For 0 <= mag < 2^63 and 1 <= d <= 2^62, let inv = floor((2^64 - 1) / d).
// Then q = (mag * inv) >> 64 satisfies floor(mag/d) - 1 <= q <= floor(mag/d),
// so a single correction step (if rem >= d) yields exact mag / d and mag % d.
[[nodiscard]] inline std::uint64_t barrett_inv_u64(std::uint64_t d) {
    return static_cast<std::uint64_t>(((static_cast<uint128_t>(1) << 64) - 1u) / d);
}

inline void barrett_divmod_u63(std::uint64_t mag, std::uint64_t d, std::uint64_t inv,
                               std::uint64_t& q_out, std::uint64_t& r_out) {
    std::uint64_t q = static_cast<std::uint64_t>((static_cast<uint128_t>(mag) * inv) >> 64);
    std::uint64_t r = mag - q * d;
    if (r >= d) {
        ++q;
        r -= d;
    }
    q_out = q;
    r_out = r;
}

[[nodiscard]] std::int64_t floor_div_pow2(std::int64_t value, unsigned shift) {
    if (shift == 0) return value;
    if (value >= 0) return value >> shift;
    const std::uint64_t mag = abs_i64(value);
    return -static_cast<std::int64_t>((mag + ((std::uint64_t{1} << shift) - 1u)) >> shift);
}

enum class Kernel : int { scalar = 0, avx2 = 1, vnni = 2 };

#if defined(__x86_64__) || defined(__i386__)
[[nodiscard]] bool cpu_has_avx2() {
    return __builtin_cpu_supports("avx2");
}

[[nodiscard]] bool cpu_has_avx512_vnni() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni");
}

[[nodiscard]] __attribute__((target("avx2"))) std::int64_t dot_q8_i32_32_avx2(const std::int8_t* q, const std::int32_t* x) {
    __m256i sum_even = _mm256_setzero_si256();
    __m256i sum_odd = _mm256_setzero_si256();
    for (int i = 0; i < 32; i += 8) {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
        const __m256i qi = _mm256_cvtepi8_epi32(q8);
        const __m256i xi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        sum_even = _mm256_add_epi64(sum_even, _mm256_mul_epi32(qi, xi));
        const __m256i qi_odd = _mm256_srli_si256(qi, 4);
        const __m256i xi_odd = _mm256_srli_si256(xi, 4);
        sum_odd = _mm256_add_epi64(sum_odd, _mm256_mul_epi32(qi_odd, xi_odd));
    }
    alignas(32) std::int64_t lanes[4];
    const __m256i total = _mm256_add_epi64(sum_even, sum_odd);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), total);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}
#else
[[nodiscard]] bool cpu_has_avx2() {
    return false;
}

[[nodiscard]] bool cpu_has_avx512_vnni() {
    return false;
}
#endif

[[nodiscard]] Kernel detect_kernel() {
    if (force_scalar()) return Kernel::scalar;
    const char* v = std::getenv("HALO_HDET1_KERNEL");
    if (v == nullptr || v[0] == '\0') v = std::getenv("HDET1_KERNEL");
    if (v != nullptr && v[0] != '\0') {
        const std::string_view name(v);
        if (name == "scalar") return Kernel::scalar;
        if (name == "avx2") {
            if (!cpu_has_avx2()) throw std::runtime_error("HDET1_KERNEL=avx2 requested but CPU lacks AVX2");
            return Kernel::avx2;
        }
        if (name == "vnni") {
            if (!cpu_has_avx512_vnni()) throw std::runtime_error("HDET1_KERNEL=vnni requested but CPU lacks AVX-512 VNNI");
            return Kernel::vnni;
        }
        if (name == "cuda" || name == "gpu") {
            // GPU dispatch runs in matvec_* via cuda_enabled(); keep best CPU fallback here.
            if (cpu_has_avx512_vnni()) return Kernel::vnni;
            if (cpu_has_avx2()) return Kernel::avx2;
            return Kernel::scalar;
        }
        throw std::runtime_error("unknown HDET1_KERNEL value (want scalar|avx2|vnni|cuda)");
    }
    if (cpu_has_avx512_vnni()) return Kernel::vnni;
    if (cpu_has_avx2()) return Kernel::avx2;
    return Kernel::scalar;
}

[[nodiscard]] Kernel selected_kernel() {
    static const Kernel kernel = detect_kernel();
    return kernel;
}

[[nodiscard]] std::int64_t round_scaled_q8_24(std::int64_t acc, std::int32_t scale_q8_24) {
    std::int64_t product = 0;
    if (!__builtin_mul_overflow(acc, static_cast<std::int64_t>(scale_q8_24), &product)) {
        // Branchless round-half-even, bit-identical to round_shift_even: with
        // floor shift f and remainder r in [0, 2^24), the rounded value is
        // f + 1 exactly when r > half or (r == half and f odd), i.e. when
        // r + (f & 1) > half. Data-dependent branches here mispredict once
        // per Q8_0 block and dominate the SIMD MAC otherwise. The result
        // cannot overflow: |product| < 2^63 implies |f| <= 2^39.
        const std::int64_t f = product >> 24;
        const std::int64_t r = product & 0xffffff;
        return f + ((r + (f & 1)) > 0x800000 ? 1 : 0);
    }
    return round_shift_even_i128(static_cast<int128_t>(acc) * static_cast<int128_t>(scale_q8_24), 24);
}

void matvec_rows_scalar(const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end, std::size_t cols, const std::int32_t* x, std::int32_t* y) {
    const std::size_t blocks = cols / 32;
    for (std::size_t row = row_begin; row < row_end; ++row) {
        std::int64_t sum = 0;
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t block = 0; block < blocks; ++block) {
            // int8 x int32 products: |acc| <= 32 * 127 * 2^31 < 2^43, so int64
            // is exact; only the Q8.24 scale multiply needs 128-bit headroom.
            std::int64_t acc = 0;
            for (std::size_t i = 0; i < row_blocks[block].qs.size(); ++i) {
                acc += static_cast<std::int64_t>(row_blocks[block].qs[i]) * static_cast<std::int64_t>(x[block * 32 + i]);
            }
            sum += round_scaled_q8_24(acc, row_blocks[block].scale_q8_24);
        }
        y[row] = sat_q16_15(sum);
    }
}

// Byte planes of the Q16.15 activation vector, shared across all rows of a
// matvec: x[i] = p0[i] + 2^8 p1[i] + 2^16 p2[i] + 2^24 (int8)p3[i] exactly
// (two's complement).
//  - When all 32 entries fit in int16 (-32768..32767, fits_i16[b] == 1):
//      x[i] = p0[i] + 2^8 (int8)p1[i] (2 VNNI ops instead of 4).
//  - When all 32 entries fit in int24 (-8388608..8388607 = [-256, +256) in Q16.15,
//    fits_i24[b] == 1, true for >99% of real transformer blocks):
//      x[i] = p0[i] + 2^8 p1[i] + 2^16 (int8)p2[i] (3 VNNI ops instead of 4,
//      and |acc| <= 2^35 < 2^38 guarantees exact 64-bit SIMD scaling).
// s1/s2/s3 carry per-block signed sums for the VNNI zero-point bias correction.
struct XPlanes {
    std::vector<std::uint8_t> planes;
    std::vector<std::int32_t> s1;
    std::vector<std::int32_t> s2;
    std::vector<std::int32_t> s3;
    std::vector<std::uint8_t> fits_i16;
    std::vector<std::uint8_t> fits_i24;
};

#if defined(__x86_64__) || defined(__i386__)
[[nodiscard]] __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) std::int32_t hsum8_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void build_x_planes(const std::int32_t* x, std::size_t cols, XPlanes& out) {
    const std::size_t blocks = cols / 32;
    out.planes.resize(cols * 4);
    out.s1.resize(blocks);
    out.s2.resize(blocks);
    out.s3.resize(blocks);
    out.fits_i16.resize(blocks);
    out.fits_i24.resize(blocks);
    std::uint8_t* p0 = out.planes.data();
    std::uint8_t* p1 = p0 + cols;
    std::uint8_t* p2 = p1 + cols;
    std::uint8_t* p3 = p2 + cols;
    const __m512i off16 = _mm512_set1_epi32(32768);
    const __m512i mask16 = _mm512_set1_epi32(static_cast<int>(0xffff0000u));
    const __m512i off24 = _mm512_set1_epi32(8388608);
    const __m512i mask24 = _mm512_set1_epi32(static_cast<int>(0xff000000u));
    const __m256i ones256 = _mm256_set1_epi8(1);
    const __m256i zero256 = _mm256_setzero_si256();
    for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t off = block * 32;
        const __m512i va = _mm512_loadu_si512(x + off);
        const __m512i vb = _mm512_loadu_si512(x + off + 16);
        const __m512i o16 = _mm512_or_si512(_mm512_add_epi32(va, off16), _mm512_add_epi32(vb, off16));
        const __m512i o24 = _mm512_or_si512(_mm512_add_epi32(va, off24), _mm512_add_epi32(vb, off24));
        out.fits_i16[block] = _mm512_test_epi32_mask(o16, mask16) == 0 ? 1u : 0u;
        out.fits_i24[block] = _mm512_test_epi32_mask(o24, mask24) == 0 ? 1u : 0u;

        const __m128i a0 = _mm512_cvtepi32_epi8(va);
        const __m128i b0 = _mm512_cvtepi32_epi8(vb);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off + 16), b0);

        const __m128i a1 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(va, 8));
        const __m128i b1 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(vb, 8));
        const __m256i ab1 = _mm256_inserti128_si256(_mm256_castsi128_si256(a1), b1, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), ab1);
        out.s1[block] = hsum8_i32(_mm256_dpbusd_epi32(zero256, ones256, ab1));

        const __m128i a2 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(va, 16));
        const __m128i b2 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(vb, 16));
        const __m256i ab2 = _mm256_inserti128_si256(_mm256_castsi128_si256(a2), b2, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), ab2);
        out.s2[block] = hsum8_i32(_mm256_dpbusd_epi32(zero256, ones256, ab2));

        const __m128i a3 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(va, 24));
        const __m128i b3 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(vb, 24));
        const __m256i ab3 = _mm256_inserti128_si256(_mm256_castsi128_si256(a3), b3, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), ab3);
        out.s3[block] = hsum8_i32(_mm256_dpbusd_epi32(zero256, ones256, ab3));
    }
}

// Extract exact pair of 32-element block sums [acc_lo, acc_hi] from two
// 2-plane (fits_i16) VNNI accumulators without stack store-forwarding stalls.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_pair_i16(
    __m512i q, __m512i qu, const std::uint8_t* p0, const std::uint8_t* p1,
    std::int32_t s1_lo, std::int32_t s1_hi, std::int64_t& acc_lo, std::int64_t& acc_hi) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i d0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0), q);
    const __m512i d1 = _mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p1));
    const __m512i c = _mm512_add_epi32(d0, _mm512_slli_epi32(d1, 8));
    const __m256i lo256 = _mm512_castsi512_si256(c);
    const __m256i hi256 = _mm512_extracti64x4_epi64(c, 1);
    const __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
    const __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
    __m128i p = _mm_hadd_epi32(lo128, hi128);
    p = _mm_hadd_epi32(p, p);
    acc_lo = static_cast<std::int64_t>(_mm_cvtsi128_si32(p)) - static_cast<std::int64_t>(s1_lo) * 32768;
    acc_hi = static_cast<std::int64_t>(_mm_extract_epi32(p, 1)) - static_cast<std::int64_t>(s1_hi) * 32768;
}

// Extract exact pair of 32-element block sums [acc_lo, acc_hi] from 3-plane
// (fits_i24) VNNI accumulators using pure register extracts (25% fewer VNNI ops).
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_pair_i24(
    __m512i q, __m512i qu, const std::uint8_t* p0, const std::uint8_t* p1, const std::uint8_t* p2,
    std::int32_t s2_lo, std::int32_t s2_hi, std::int64_t& acc_lo, std::int64_t& acc_hi) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i s0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0), q);
    const __m512i s1 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p1), q);
    const __m512i s2 = _mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p2));
    const __m512i c01 = _mm512_add_epi32(s0, _mm512_slli_epi32(s1, 8));
    const __m512i even = _mm512_shuffle_i32x4(c01, s2, 0x88);
    const __m512i odd = _mm512_shuffle_i32x4(c01, s2, 0xdd);
    __m512i fold = _mm512_add_epi32(even, odd);
    fold = _mm512_add_epi32(fold, _mm512_shuffle_epi32(fold, static_cast<_MM_PERM_ENUM>(0x4e)));
    fold = _mm512_add_epi32(fold, _mm512_shuffle_epi32(fold, static_cast<_MM_PERM_ENUM>(0xb1)));
    const std::int32_t l0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(fold));
    const std::int32_t l4 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 1));
    const std::int32_t l8 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 2));
    const std::int32_t l12 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 3));
    acc_lo = static_cast<std::int64_t>(l0) + (static_cast<std::int64_t>(l8) - static_cast<std::int64_t>(s2_lo) * 128) * 65536;
    acc_hi = static_cast<std::int64_t>(l4) + (static_cast<std::int64_t>(l12) - static_cast<std::int64_t>(s2_hi) * 128) * 65536;
}

// Extract exact pair of 32-element block sums [acc_lo, acc_hi] from full
// 4-plane VNNI accumulators using pure register extracts (no store stall).
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_pair_i32(
    __m512i q, __m512i qu, const std::uint8_t* p0, const std::uint8_t* p1,
    const std::uint8_t* p2, const std::uint8_t* p3,
    std::int32_t s3_lo, std::int32_t s3_hi, std::int64_t& acc_lo, std::int64_t& acc_hi) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i s0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0), q);
    const __m512i s1 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p1), q);
    const __m512i s2 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p2), q);
    const __m512i s3 = _mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p3));
    const __m512i c01 = _mm512_add_epi32(s0, _mm512_slli_epi32(s1, 8));
    const __m512i c23 = _mm512_add_epi32(s2, _mm512_slli_epi32(s3, 8));
    const __m512i even = _mm512_shuffle_i32x4(c01, c23, 0x88);
    const __m512i odd = _mm512_shuffle_i32x4(c01, c23, 0xdd);
    __m512i fold = _mm512_add_epi32(even, odd);
    fold = _mm512_add_epi32(fold, _mm512_shuffle_epi32(fold, static_cast<_MM_PERM_ENUM>(0x4e)));
    fold = _mm512_add_epi32(fold, _mm512_shuffle_epi32(fold, static_cast<_MM_PERM_ENUM>(0xb1)));
    const std::int32_t l0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(fold));
    const std::int32_t l4 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 1));
    const std::int32_t l8 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 2));
    const std::int32_t l12 = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(fold, 3));
    acc_lo = static_cast<std::int64_t>(l0) + (static_cast<std::int64_t>(l8) - static_cast<std::int64_t>(s3_lo) * 32768) * 65536;
    acc_hi = static_cast<std::int64_t>(l4) + (static_cast<std::int64_t>(l12) - static_cast<std::int64_t>(s3_hi) * 32768) * 65536;
}

// Vectorized 8-lane round_scaled_q8_24 using AVX-512DQ vpmullq. Precondition:
// |acc[i]| < 2^38 and |scale| < 2^24, so |acc * scale| < 2^62 (zero overflow).
// Bit-identical to scalar round_scaled_q8_24 on every lane.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i add_round_scaled_8x(
    __m512i v_sums, __m512i v_acc, std::int32_t scale_q8_24) {
    const __m512i v_scale = _mm512_set1_epi64(static_cast<std::int64_t>(scale_q8_24));
    const __m512i prod = _mm512_mullo_epi64(v_acc, v_scale);
    const __m512i f = _mm512_srai_epi64(prod, 24);
    const __m512i r = _mm512_and_si512(prod, _mm512_set1_epi64(0xffffff));
    const __m512i one = _mm512_set1_epi64(1);
    const __mmask8 inc = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(r, _mm512_and_si512(f, one)), _mm512_set1_epi64(0x800000));
    return _mm512_add_epi64(v_sums, _mm512_mask_add_epi64(f, inc, f, one));
}

// Vectorized 4-lane round_scaled_q8_24 using AVX-512VL+DQ vpmullq (for tile <= 4).
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m256i add_round_scaled_4x(
    __m256i v_sums, __m256i v_acc, std::int32_t scale_q8_24) {
    const __m256i v_scale = _mm256_set1_epi64x(static_cast<std::int64_t>(scale_q8_24));
    const __m256i prod = _mm256_mullo_epi64(v_acc, v_scale);
    const __m256i f = _mm256_srai_epi64(prod, 24);
    const __m256i r = _mm256_and_si256(prod, _mm256_set1_epi64x(0xffffff));
    const __m256i one = _mm256_set1_epi64x(1);
    const __mmask8 inc = _mm256_cmpgt_epi64_mask(_mm256_add_epi64(r, _mm256_and_si256(f, one)), _mm256_set1_epi64x(0x800000));
    return _mm256_add_epi64(v_sums, _mm256_mask_add_epi64(f, inc, f, one));
}

// AVX-512 VNNI Q8_0 x Q16.15 block MAC. Exactness proof: hdet1-dev-note.md
// Step 8. Uses exact 2-plane (i16) / 3-plane (i24) / 4-plane (i32) paths;
// bit-identical to scalar on every input.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void matvec_rows_vnni(const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end,
                                                                                      std::size_t cols, const XPlanes& xp, std::int32_t* y) {
    const std::size_t blocks = cols / 32;
    const std::uint8_t* p0 = xp.planes.data();
    const std::uint8_t* p1 = p0 + cols;
    const std::uint8_t* p2 = p1 + cols;
    const std::uint8_t* p3 = p2 + cols;
    const __m512i flip512 = _mm512_set1_epi8(-128);
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto* row_blocks = weights + row * blocks;
        std::int64_t sum = 0;
        std::size_t b = 0;
        for (; b + 2 <= blocks; b += 2) {
            const __m256i qa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b].qs.data()));
            const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b + 1].qs.data()));
            const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
            const __m512i qu = _mm512_xor_si512(q, flip512);
            const std::size_t off = b * 32;
            std::int64_t acc_lo = 0, acc_hi = 0;
            if (xp.fits_i16[b] && xp.fits_i16[b + 1]) {
                vnni_pair_i16(q, qu, p0 + off, p1 + off, xp.s1[b], xp.s1[b + 1], acc_lo, acc_hi);
            } else if (xp.fits_i24[b] && xp.fits_i24[b + 1]) {
                vnni_pair_i24(q, qu, p0 + off, p1 + off, p2 + off, xp.s2[b], xp.s2[b + 1], acc_lo, acc_hi);
            } else {
                vnni_pair_i32(q, qu, p0 + off, p1 + off, p2 + off, p3 + off, xp.s3[b], xp.s3[b + 1], acc_lo, acc_hi);
            }
            sum += round_scaled_q8_24(acc_lo, row_blocks[b].scale_q8_24);
            sum += round_scaled_q8_24(acc_hi, row_blocks[b + 1].scale_q8_24);
        }
        if (b < blocks) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b].qs.data()));
            const __m256i qu = _mm256_xor_si256(q, _mm256_set1_epi8(-128));
            const std::size_t off = b * 32;
            const __m256i zero = _mm256_setzero_si256();
            std::int64_t acc = 0;
            if (xp.fits_i16[b]) {
                const __m256i s0 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), q);
                const __m256i s1 = _mm256_dpbusd_epi32(zero, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)));
                const __m256i c = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                acc = static_cast<std::int64_t>(hsum8_i32(c)) - static_cast<std::int64_t>(xp.s1[b]) * 32768;
            } else if (xp.fits_i24[b]) {
                const __m256i s0 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), q);
                const __m256i s1 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)), q);
                const __m256i s2 = _mm256_dpbusd_epi32(zero, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)));
                const __m256i c01 = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                acc = static_cast<std::int64_t>(hsum8_i32(c01)) +
                      (static_cast<std::int64_t>(hsum8_i32(s2)) - static_cast<std::int64_t>(xp.s2[b]) * 128) * 65536;
            } else {
                const __m256i s0 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), q);
                const __m256i s1 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)), q);
                const __m256i s2 = _mm256_dpbusd_epi32(zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)), q);
                const __m256i s3 = _mm256_dpbusd_epi32(zero, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off)));
                const __m256i c01 = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                const __m256i c23 = _mm256_add_epi32(s2, _mm256_slli_epi32(s3, 8));
                acc = static_cast<std::int64_t>(hsum8_i32(c01)) +
                      (static_cast<std::int64_t>(hsum8_i32(c23)) - static_cast<std::int64_t>(xp.s3[b]) * 32768) * 65536;
            }
            sum += round_scaled_q8_24(acc, row_blocks[b].scale_q8_24);
        }
        y[row] = sat_q16_15(sum);
    }
}

void matvec_rows_avx2(const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end, std::size_t cols, const std::int32_t* x, std::int32_t* y) {
    const std::size_t blocks = cols / 32;
    for (std::size_t row = row_begin; row < row_end; ++row) {
        std::int64_t sum = 0;
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::int64_t acc = dot_q8_i32_32_avx2(row_blocks[block].qs.data(), x + block * 32);
            sum += round_scaled_q8_24(acc, row_blocks[block].scale_q8_24);
        }
        y[row] = sat_q16_15(sum);
    }
}
#endif

struct MatvecJob {
    const Q8_0_Block* weights;
    std::size_t cols;
    const std::int32_t* x;
    std::int32_t* y;
    const XPlanes* planes;
    Kernel kernel;
};

void matvec_job_range(std::size_t begin, std::size_t end, void* ctx) {
    const auto& job = *static_cast<const MatvecJob*>(ctx);
#if defined(__x86_64__) || defined(__i386__)
    if (job.kernel == Kernel::vnni) {
        matvec_rows_vnni(job.weights, begin, end, job.cols, *job.planes, job.y);
        return;
    }
    if (job.kernel == Kernel::avx2) {
        matvec_rows_avx2(job.weights, begin, end, job.cols, job.x, job.y);
        return;
    }
#endif
    matvec_rows_scalar(job.weights, begin, end, job.cols, job.x, job.y);
}

void matvec_batch_rows_scalar(const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end,
                              std::size_t cols, const std::int32_t* const* xs, std::int32_t* const* ys, std::size_t batch) {
    const std::size_t blocks = cols / 32;
    for (std::size_t row = row_begin; row < row_end; ++row) {
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t t = 0; t < batch; ++t) {
            const std::int32_t* x = xs[t];
            std::int64_t sum = 0;
            for (std::size_t block = 0; block < blocks; ++block) {
                std::int64_t acc = 0;
                for (std::size_t i = 0; i < row_blocks[block].qs.size(); ++i) {
                    acc += static_cast<std::int64_t>(row_blocks[block].qs[i]) * static_cast<std::int64_t>(x[block * 32 + i]);
                }
                sum += round_scaled_q8_24(acc, row_blocks[block].scale_q8_24);
            }
            ys[t][row] = sat_q16_15(sum);
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
void matvec_batch_rows_avx2(const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end,
                            std::size_t cols, const std::int32_t* const* xs, std::int32_t* const* ys, std::size_t batch) {
    const std::size_t blocks = cols / 32;
    constexpr std::size_t kTile = 8;
    std::int64_t sums[kTile];
    for (std::size_t b0 = 0; b0 < batch; b0 += kTile) {
        const std::size_t tile = std::min(kTile, batch - b0);
        for (std::size_t row = row_begin; row < row_end; ++row) {
            const auto* row_blocks = weights + row * blocks;
            for (std::size_t t = 0; t < tile; ++t) sums[t] = 0;
            for (std::size_t block = 0; block < blocks; ++block) {
                const std::int8_t* qs = row_blocks[block].qs.data();
                const std::int32_t scale = row_blocks[block].scale_q8_24;
                const std::size_t off = block * 32;
                for (std::size_t t = 0; t < tile; ++t) {
                    const std::int64_t acc = dot_q8_i32_32_avx2(qs, xs[b0 + t] + off);
                    sums[t] += round_scaled_q8_24(acc, scale);
                }
            }
            for (std::size_t t = 0; t < tile; ++t) ys[b0 + t][row] = sat_q16_15(sums[t]);
        }
    }
}

// 4-vector pure-SIMD horizontal fold: reduces 4 ZMM vectors [v0, v1, v2, v3]
// within each 128-bit lane so lane L of result holds [sum_L(v0), sum_L(v1),
// sum_L(v2), sum_L(v3)]. Uses only 1-cycle port-5 unpacks + adds (zero vpermd,
// zero multi-uop phaddd).
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i reduce_4x_zmm_128lanes(
    __m512i v0, __m512i v1, __m512i v2, __m512i v3) {
    const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(v0, v1), _mm512_unpackhi_epi32(v0, v1));
    const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(v2, v3), _mm512_unpackhi_epi32(v2, v3));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void combine_4x_pair_i32(
    __m512i q, __m128i& out_lo4, __m128i& out_hi4) {
    const __m256i lo256 = _mm512_castsi512_si256(q);
    const __m256i hi256 = _mm512_extracti64x4_epi64(q, 1);
    out_lo4 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
    out_hi4 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void combine_8x_pair_i32(
    __m512i qA, __m512i qB, __m256i& out_lo8, __m256i& out_hi8) {
    const __m512i even = _mm512_shuffle_i32x4(qA, qB, 0x88);
    const __m512i odd = _mm512_shuffle_i32x4(qA, qB, 0xdd);
    const __m512i s = _mm512_add_epi32(even, odd);
    const __m512i p = _mm512_shuffle_i32x4(s, s, 0xd8);
    out_lo8 = _mm512_castsi512_si256(p);
    out_hi8 = _mm512_extracti64x4_epi64(p, 1);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i vnni_i16_4x_fold(
    __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, std::size_t off) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c0 = _mm512_add_epi32(
        _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0s[0] + off), q),
        _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p1s[0] + off)), 8));
    const __m512i c1 = _mm512_add_epi32(
        _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0s[1] + off), q),
        _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p1s[1] + off)), 8));
    const __m512i c2 = _mm512_add_epi32(
        _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0s[2] + off), q),
        _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p1s[2] + off)), 8));
    const __m512i c3 = _mm512_add_epi32(
        _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0s[3] + off), q),
        _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p1s[3] + off)), 8));
    return reduce_4x_zmm_128lanes(c0, c1, c2, c3);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i run_8_i16_step(
    __m512i v_sums, __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s,
    std::size_t off,
    const std::int64_t* bias_a, const std::int64_t* bias_b,
    std::int32_t scale_lo, std::int32_t scale_hi) {
    const __m512i qA = vnni_i16_4x_fold(q, qu, p0s, p1s, off);
    const __m512i qB = vnni_i16_4x_fold(q, qu, p0s + 4, p1s + 4, off);
    __m256i lo8_32, hi8_32;
    combine_8x_pair_i32(qA, qB, lo8_32, hi8_32);
    const __m512i acc_lo = _mm512_sub_epi64(_mm512_cvtepi32_epi64(lo8_32), _mm512_load_si512(bias_a));
    const __m512i acc_hi = _mm512_sub_epi64(_mm512_cvtepi32_epi64(hi8_32), _mm512_load_si512(bias_b));
    v_sums = add_round_scaled_8x(v_sums, acc_lo, scale_lo);
    v_sums = add_round_scaled_8x(v_sums, acc_hi, scale_hi);
    return v_sums;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_i16_4x_fold_2row(
    __m512i q0, __m512i qu0, __m512i q1, __m512i qu1,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s,
    std::size_t off, __m512i& f0, __m512i& f1) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i a[4], b[4];
    for (int k = 0; k < 4; ++k) {
        const __m512i x0 = _mm512_loadu_si512(p0s[k] + off);
        const __m512i x1 = _mm512_loadu_si512(p1s[k] + off);
        a[k] = _mm512_add_epi32(_mm512_dpbusd_epi32(zero, x0, q0),
                                _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu0, x1), 8));
        b[k] = _mm512_add_epi32(_mm512_dpbusd_epi32(zero, x0, q1),
                                _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, qu1, x1), 8));
    }
    f0 = reduce_4x_zmm_128lanes(a[0], a[1], a[2], a[3]);
    f1 = reduce_4x_zmm_128lanes(b[0], b[1], b[2], b[3]);
}

// 2-row fused 8-lane i16 step: loads p0/p1 activation planes ONCE for 2 rows,
// cutting activation load traffic in half and raising VNNI ILP.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void run_8_i16_step_2row(
    __m512i& v_sums0, __m512i& v_sums1,
    __m512i q0, __m512i qu0, __m512i q1, __m512i qu1,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s,
    std::size_t off,
    const std::int64_t* bias_a, const std::int64_t* bias_b,
    std::int32_t s0_lo, std::int32_t s0_hi, std::int32_t s1_lo, std::int32_t s1_hi) {
    __m512i qA0, qA1, qB0, qB1;
    vnni_i16_4x_fold_2row(q0, qu0, q1, qu1, p0s, p1s, off, qA0, qA1);
    vnni_i16_4x_fold_2row(q0, qu0, q1, qu1, p0s + 4, p1s + 4, off, qB0, qB1);
    __m256i lo0, hi0, lo1, hi1;
    combine_8x_pair_i32(qA0, qB0, lo0, hi0);
    combine_8x_pair_i32(qA1, qB1, lo1, hi1);
    const __m512i ba = _mm512_load_si512(bias_a);
    const __m512i bb = _mm512_load_si512(bias_b);
    v_sums0 = add_round_scaled_8x(v_sums0, _mm512_sub_epi64(_mm512_cvtepi32_epi64(lo0), ba), s0_lo);
    v_sums0 = add_round_scaled_8x(v_sums0, _mm512_sub_epi64(_mm512_cvtepi32_epi64(hi0), bb), s0_hi);
    v_sums1 = add_round_scaled_8x(v_sums1, _mm512_sub_epi64(_mm512_cvtepi32_epi64(lo1), ba), s1_lo);
    v_sums1 = add_round_scaled_8x(v_sums1, _mm512_sub_epi64(_mm512_cvtepi32_epi64(hi1), bb), s1_hi);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m256i run_4_i16_step(
    __m256i v_sums, __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s,
    std::size_t off,
    const std::int64_t* bias_a, const std::int64_t* bias_b,
    std::int32_t scale_lo, std::int32_t scale_hi) {
    __m128i lo0, hi0;
    combine_4x_pair_i32(vnni_i16_4x_fold(q, qu, p0s, p1s, off), lo0, hi0);
    const __m256i acc_lo = _mm256_sub_epi64(_mm256_cvtepi32_epi64(lo0), _mm256_load_si256(reinterpret_cast<const __m256i*>(bias_a)));
    const __m256i acc_hi = _mm256_sub_epi64(_mm256_cvtepi32_epi64(hi0), _mm256_load_si256(reinterpret_cast<const __m256i*>(bias_b)));
    v_sums = add_round_scaled_4x(v_sums, acc_lo, scale_lo);
    v_sums = add_round_scaled_4x(v_sums, acc_hi, scale_hi);
    return v_sums;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_i24_4x_fold(
    __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, const std::uint8_t* const* p2s,
    std::size_t off, __m512i& q_c01, __m512i& q_d2) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i c01[4], d2[4];
    for (int k = 0; k < 4; ++k) {
        const __m512i d0 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p0s[k] + off), q);
        const __m512i d1 = _mm512_dpbusd_epi32(zero, _mm512_loadu_si512(p1s[k] + off), q);
        d2[k] = _mm512_dpbusd_epi32(zero, qu, _mm512_loadu_si512(p2s[k] + off));
        c01[k] = _mm512_add_epi32(d0, _mm512_slli_epi32(d1, 8));
    }
    q_c01 = reduce_4x_zmm_128lanes(c01[0], c01[1], c01[2], c01[3]);
    q_d2 = reduce_4x_zmm_128lanes(d2[0], d2[1], d2[2], d2[3]);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i run_8_i24_step(
    __m512i v_sums, __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, const std::uint8_t* const* p2s,
    std::size_t off,
    const std::int64_t* bias2_a, const std::int64_t* bias2_b,
    std::int32_t scale_lo, std::int32_t scale_hi) {
    __m512i qA_c01, qA_d2, qB_c01, qB_d2;
    vnni_i24_4x_fold(q, qu, p0s, p1s, p2s, off, qA_c01, qA_d2);
    vnni_i24_4x_fold(q, qu, p0s + 4, p1s + 4, p2s + 4, off, qB_c01, qB_d2);
    __m256i c01_lo8, c01_hi8, d2_lo8, d2_hi8;
    combine_8x_pair_i32(qA_c01, qB_c01, c01_lo8, c01_hi8);
    combine_8x_pair_i32(qA_d2, qB_d2, d2_lo8, d2_hi8);
    const __m512i acc_lo = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_cvtepi32_epi64(c01_lo8), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d2_lo8), 16)),
        _mm512_load_si512(bias2_a));
    const __m512i acc_hi = _mm512_sub_epi64(
        _mm512_add_epi64(_mm512_cvtepi32_epi64(c01_hi8), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d2_hi8), 16)),
        _mm512_load_si512(bias2_b));
    v_sums = add_round_scaled_8x(v_sums, acc_lo, scale_lo);
    v_sums = add_round_scaled_8x(v_sums, acc_hi, scale_hi);
    return v_sums;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void vnni_i24_4x_fold_2row(
    __m512i q0, __m512i qu0, __m512i q1, __m512i qu1,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, const std::uint8_t* const* p2s,
    std::size_t off, __m512i& qc0, __m512i& qd0, __m512i& qc1, __m512i& qd1) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i c0[4], d0[4], c1[4], d1[4];
    for (int k = 0; k < 4; ++k) {
        const __m512i x0 = _mm512_loadu_si512(p0s[k] + off);
        const __m512i x1 = _mm512_loadu_si512(p1s[k] + off);
        const __m512i x2 = _mm512_loadu_si512(p2s[k] + off);
        c0[k] = _mm512_add_epi32(_mm512_dpbusd_epi32(zero, x0, q0),
                                 _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, x1, q0), 8));
        d0[k] = _mm512_dpbusd_epi32(zero, qu0, x2);
        c1[k] = _mm512_add_epi32(_mm512_dpbusd_epi32(zero, x0, q1),
                                 _mm512_slli_epi32(_mm512_dpbusd_epi32(zero, x1, q1), 8));
        d1[k] = _mm512_dpbusd_epi32(zero, qu1, x2);
    }
    qc0 = reduce_4x_zmm_128lanes(c0[0], c0[1], c0[2], c0[3]);
    qd0 = reduce_4x_zmm_128lanes(d0[0], d0[1], d0[2], d0[3]);
    qc1 = reduce_4x_zmm_128lanes(c1[0], c1[1], c1[2], c1[3]);
    qd1 = reduce_4x_zmm_128lanes(d1[0], d1[1], d1[2], d1[3]);
}

// 2-row fused 8-lane i24 step: loads p0/p1/p2 activation planes ONCE for 2 rows
// and reuses per-pair bias vectors, slashing activation bandwidth & Port-5 shuffles.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline void run_8_i24_step_2row(
    __m512i& v_sums0, __m512i& v_sums1,
    __m512i q0, __m512i qu0, __m512i q1, __m512i qu1,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, const std::uint8_t* const* p2s,
    std::size_t off,
    const std::int64_t* bias2_a, const std::int64_t* bias2_b,
    std::int32_t s0_lo, std::int32_t s0_hi, std::int32_t s1_lo, std::int32_t s1_hi) {
    __m512i qA_c0, qA_d0, qA_c1, qA_d1;
    __m512i qB_c0, qB_d0, qB_c1, qB_d1;
    vnni_i24_4x_fold_2row(q0, qu0, q1, qu1, p0s, p1s, p2s, off, qA_c0, qA_d0, qA_c1, qA_d1);
    vnni_i24_4x_fold_2row(q0, qu0, q1, qu1, p0s + 4, p1s + 4, p2s + 4, off, qB_c0, qB_d0, qB_c1, qB_d1);
    __m256i c0_lo, c0_hi, d0_lo, d0_hi, c1_lo, c1_hi, d1_lo, d1_hi;
    combine_8x_pair_i32(qA_c0, qB_c0, c0_lo, c0_hi);
    combine_8x_pair_i32(qA_d0, qB_d0, d0_lo, d0_hi);
    combine_8x_pair_i32(qA_c1, qB_c1, c1_lo, c1_hi);
    combine_8x_pair_i32(qA_d1, qB_d1, d1_lo, d1_hi);
    const __m512i ba = _mm512_load_si512(bias2_a);
    const __m512i bb = _mm512_load_si512(bias2_b);
    v_sums0 = add_round_scaled_8x(
        v_sums0,
        _mm512_sub_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(c0_lo), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d0_lo), 16)), ba),
        s0_lo);
    v_sums0 = add_round_scaled_8x(
        v_sums0,
        _mm512_sub_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(c0_hi), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d0_hi), 16)), bb),
        s0_hi);
    v_sums1 = add_round_scaled_8x(
        v_sums1,
        _mm512_sub_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(c1_lo), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d1_lo), 16)), ba),
        s1_lo);
    v_sums1 = add_round_scaled_8x(
        v_sums1,
        _mm512_sub_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(c1_hi), _mm512_slli_epi64(_mm512_cvtepi32_epi64(d1_hi), 16)), bb),
        s1_hi);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m256i run_4_i24_step(
    __m256i v_sums, __m512i q, __m512i qu,
    const std::uint8_t* const* p0s, const std::uint8_t* const* p1s, const std::uint8_t* const* p2s,
    std::size_t off,
    const std::int64_t* bias2_a, const std::int64_t* bias2_b,
    std::int32_t scale_lo, std::int32_t scale_hi) {
    __m512i q_c01, q_d2;
    vnni_i24_4x_fold(q, qu, p0s, p1s, p2s, off, q_c01, q_d2);
    __m128i c01_lo0, c01_hi0, d2_lo0, d2_hi0;
    combine_4x_pair_i32(q_c01, c01_lo0, c01_hi0);
    combine_4x_pair_i32(q_d2, d2_lo0, d2_hi0);
    const __m256i acc_lo = _mm256_sub_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(c01_lo0), _mm256_slli_epi64(_mm256_cvtepi32_epi64(d2_lo0), 16)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(bias2_a)));
    const __m256i acc_hi = _mm256_sub_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(c01_hi0), _mm256_slli_epi64(_mm256_cvtepi32_epi64(d2_hi0), 16)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(bias2_b)));
    v_sums = add_round_scaled_4x(v_sums, acc_lo, scale_lo);
    v_sums = add_round_scaled_4x(v_sums, acc_hi, scale_hi);
    return v_sums;
}

// Batched AVX-512 VNNI+DQ Q8_0 x Q16.15 GEMM kernel with row-blocked L1/L2
// weight cache reuse. Processes kRowBlock=32 rows on the outer loop across all
// kTile=8 lane tiles so every Q8_0 weight block is loaded from DRAM ONCE per
// batch (even at B=16 or B=32) while keeping per-tile scratch hot in L1d.
// Uses exact 2-plane (i16) and 3-plane (i24, >99% of real transformer blocks)
// pure-register SIMD steps + AVX-512DQ vectorized round_scaled_q8_24, falling
// back to exact 4-plane on >256 outliers. Bit-identical to scalar on every input.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void matvec_batch_rows_vnni(
    const Q8_0_Block* weights, std::size_t row_begin, std::size_t row_end,
    std::size_t cols, const XPlanes* batch_planes, std::int32_t* const* ys, std::size_t batch) {
    if (batch == 1) {
        matvec_rows_vnni(weights, row_begin, row_end, cols, batch_planes[0], ys[0]);
        return;
    }
    const std::size_t blocks = cols / 32;
    const __m512i flip512 = _mm512_set1_epi8(-128);
    const __m256i flip256 = _mm256_set1_epi8(-128);
    const __m256i zero256 = _mm256_setzero_si256();
    constexpr std::size_t kTile = 8;
    constexpr std::size_t kMaxStackPairs = 64;  // covers cols <= 4096 in L1d
    constexpr std::size_t kMaxTiles = 4;        // covers batch <= 32 in one row-blocked pass
    constexpr std::size_t kRowBlock = 32;       // 32 rows * 18 blocks * 36B = 20.7 KiB (L1d-resident)
    const std::size_t num_pairs = blocks / 2;
    const bool use_stack_masks = num_pairs <= kMaxStackPairs;

    struct TileMeta {
        std::size_t b0 = 0;
        std::size_t tile = 0;
        bool use4 = false;
        const std::uint8_t* p0s[kTile];
        const std::uint8_t* p1s[kTile];
        const std::uint8_t* p2s[kTile];
        const std::uint8_t* p3s[kTile];
        const std::int32_t* s1s[kTile];
        const std::int32_t* s2s[kTile];
        const std::int32_t* s3s[kTile];
        const std::uint8_t* i16s[kTile];
        const std::uint8_t* i24s[kTile];
        std::uint8_t pair_mode[kMaxStackPairs];  // 2 = i16, 1 = i24, 0 = i32 fallback
        alignas(64) std::int64_t bias_a[kMaxStackPairs][kTile];
        alignas(64) std::int64_t bias_b[kMaxStackPairs][kTile];
    };

    alignas(64) std::int64_t sums[kTile];
    for (std::size_t group_b0 = 0; group_b0 < batch; group_b0 += kTile * kMaxTiles) {
        const std::size_t group_end = std::min(batch, group_b0 + kTile * kMaxTiles);
        TileMeta metas[kMaxTiles];
        std::size_t num_tiles = 0;
        for (std::size_t b0 = group_b0; b0 < group_end; b0 += kTile) {
            auto& m = metas[num_tiles++];
            m.b0 = b0;
            m.tile = std::min(kTile, group_end - b0);
            m.use4 = (m.tile <= 4);
            const std::size_t pad = m.tile == 1 ? 1 : (m.use4 ? 4 : kTile);
            for (std::size_t t = 0; t < pad; ++t) {
                const auto& xp = batch_planes[b0 + (t < m.tile ? t : 0)];
                m.p0s[t] = xp.planes.data();
                m.p1s[t] = m.p0s[t] + cols;
                m.p2s[t] = m.p1s[t] + cols;
                m.p3s[t] = m.p2s[t] + cols;
                m.s1s[t] = xp.s1.data();
                m.s2s[t] = xp.s2.data();
                m.s3s[t] = xp.s3.data();
                m.i16s[t] = xp.fits_i16.data();
                m.i24s[t] = xp.fits_i24.data();
            }
            if (use_stack_masks && m.tile > 1) {
                for (std::size_t bp = 0; bp < num_pairs; ++bp) {
                    std::uint8_t ok16 = 1;
                    std::uint8_t ok24 = 1;
                    for (std::size_t t = 0; t < m.tile; ++t) {
                        ok16 &= static_cast<std::uint8_t>(m.i16s[t][bp * 2] & m.i16s[t][bp * 2 + 1]);
                        ok24 &= static_cast<std::uint8_t>(m.i24s[t][bp * 2] & m.i24s[t][bp * 2 + 1]);
                    }
                    if (ok16) {
                        m.pair_mode[bp] = 2;
                        for (std::size_t t = 0; t < pad; ++t) {
                            m.bias_a[bp][t] = static_cast<std::int64_t>(m.s1s[t][bp * 2]) * 32768;
                            m.bias_b[bp][t] = static_cast<std::int64_t>(m.s1s[t][bp * 2 + 1]) * 32768;
                        }
                    } else if (ok24) {
                        m.pair_mode[bp] = 1;
                        for (std::size_t t = 0; t < pad; ++t) {
                            m.bias_a[bp][t] = static_cast<std::int64_t>(m.s2s[t][bp * 2]) * 8388608;
                            m.bias_b[bp][t] = static_cast<std::int64_t>(m.s2s[t][bp * 2 + 1]) * 8388608;
                        }
                    } else {
                        m.pair_mode[bp] = 0;
                    }
                }
            }
        }

        // Row-blocked outer loop: keep kRowBlock weight rows hot in L1d/L2
        // across all tiles in the group (single DRAM pass for B <= 32).
        for (std::size_t r0 = row_begin; r0 < row_end; r0 += kRowBlock) {
            const std::size_t r1 = std::min(row_end, r0 + kRowBlock);
            for (std::size_t ti = 0; ti < num_tiles; ++ti) {
                const auto& m = metas[ti];
                if (m.tile == 1) {
                    matvec_rows_vnni(weights, r0, r1, cols, batch_planes[m.b0], ys[m.b0]);
                    continue;
                }
                const bool use4 = m.use4;
                const std::size_t tile = m.tile;
                const std::size_t b0 = m.b0;
                std::size_t row = r0;
                if (!use4 && use_stack_masks && (blocks & 1u) == 0) {
                    alignas(64) std::int64_t sums0[kTile];
                    alignas(64) std::int64_t sums1[kTile];
                    for (; row + 2 <= r1; row += 2) {
                        const auto* rb0 = weights + row * blocks;
                        const auto* rb1 = rb0 + blocks;
                        if (row + 4 < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(weights + (row + 4) * blocks), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(weights + (row + 5) * blocks), _MM_HINT_T0);
                        }
                        __m512i v_sums0 = _mm512_setzero_si512();
                        __m512i v_sums1 = _mm512_setzero_si512();
                        for (std::size_t b = 0; b < blocks; b += 2) {
                            const __m256i qa0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb0[b].qs.data()));
                            const __m256i qb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb0[b + 1].qs.data()));
                            const __m512i q0 = _mm512_inserti64x4(_mm512_castsi256_si512(qa0), qb0, 1);
                            const __m512i qu0 = _mm512_xor_si512(q0, flip512);
                            const __m256i qa1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb1[b].qs.data()));
                            const __m256i qb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb1[b + 1].qs.data()));
                            const __m512i q1 = _mm512_inserti64x4(_mm512_castsi256_si512(qa1), qb1, 1);
                            const __m512i qu1 = _mm512_xor_si512(q1, flip512);
                            const std::int32_t s0_lo = rb0[b].scale_q8_24;
                            const std::int32_t s0_hi = rb0[b + 1].scale_q8_24;
                            const std::int32_t s1_lo = rb1[b].scale_q8_24;
                            const std::int32_t s1_hi = rb1[b + 1].scale_q8_24;
                            const std::size_t off = b * 32;
                            const std::size_t bp = b / 2;
                            const bool scale_ok =
                                s0_lo > -(1 << 24) && s0_lo < (1 << 24) && s0_hi > -(1 << 24) && s0_hi < (1 << 24) &&
                                s1_lo > -(1 << 24) && s1_lo < (1 << 24) && s1_hi > -(1 << 24) && s1_hi < (1 << 24);
                            const std::uint8_t mode = scale_ok ? m.pair_mode[bp] : 0;
                            if (mode == 2) {
                                run_8_i16_step_2row(v_sums0, v_sums1, q0, qu0, q1, qu1,
                                                    m.p0s, m.p1s, off, m.bias_a[bp], m.bias_b[bp],
                                                    s0_lo, s0_hi, s1_lo, s1_hi);
                            } else if (mode == 1) {
                                run_8_i24_step_2row(v_sums0, v_sums1, q0, qu0, q1, qu1,
                                                    m.p0s, m.p1s, m.p2s, off, m.bias_a[bp], m.bias_b[bp],
                                                    s0_lo, s0_hi, s1_lo, s1_hi);
                            } else {
                                _mm512_store_si512(sums0, v_sums0);
                                _mm512_store_si512(sums1, v_sums1);
                                for (std::size_t t = 0; t < tile; ++t) {
                                    std::int64_t a0 = 0, a1 = 0, b0v = 0, b1v = 0;
                                    if (m.i16s[t][b] && m.i16s[t][b + 1]) {
                                        vnni_pair_i16(q0, qu0, m.p0s[t] + off, m.p1s[t] + off, m.s1s[t][b], m.s1s[t][b + 1], a0, a1);
                                        vnni_pair_i16(q1, qu1, m.p0s[t] + off, m.p1s[t] + off, m.s1s[t][b], m.s1s[t][b + 1], b0v, b1v);
                                    } else if (m.i24s[t][b] && m.i24s[t][b + 1]) {
                                        vnni_pair_i24(q0, qu0, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.s2s[t][b], m.s2s[t][b + 1], a0, a1);
                                        vnni_pair_i24(q1, qu1, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.s2s[t][b], m.s2s[t][b + 1], b0v, b1v);
                                    } else {
                                        vnni_pair_i32(q0, qu0, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.p3s[t] + off, m.s3s[t][b], m.s3s[t][b + 1], a0, a1);
                                        vnni_pair_i32(q1, qu1, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.p3s[t] + off, m.s3s[t][b], m.s3s[t][b + 1], b0v, b1v);
                                    }
                                    sums0[t] += round_scaled_q8_24(a0, s0_lo) + round_scaled_q8_24(a1, s0_hi);
                                    sums1[t] += round_scaled_q8_24(b0v, s1_lo) + round_scaled_q8_24(b1v, s1_hi);
                                }
                                v_sums0 = _mm512_load_si512(sums0);
                                v_sums1 = _mm512_load_si512(sums1);
                            }
                        }
                        _mm512_store_si512(sums0, v_sums0);
                        _mm512_store_si512(sums1, v_sums1);
                        for (std::size_t t = 0; t < tile; ++t) {
                            ys[b0 + t][row] = sat_q16_15(sums0[t]);
                            ys[b0 + t][row + 1] = sat_q16_15(sums1[t]);
                        }
                    }
                }
                for (; row < r1; ++row) {
                    const auto* row_blocks = weights + row * blocks;
                    __m512i v_sums8 = _mm512_setzero_si512();
                    __m256i v_sums4 = _mm256_setzero_si256();
                    std::size_t b = 0;
                    for (; b + 2 <= blocks; b += 2) {
                        const __m256i qa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b].qs.data()));
                        const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b + 1].qs.data()));
                        const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
                        const __m512i qu = _mm512_xor_si512(q, flip512);
                        const std::int32_t scale_lo = row_blocks[b].scale_q8_24;
                        const std::int32_t scale_hi = row_blocks[b + 1].scale_q8_24;
                        const std::size_t off = b * 32;
                        const std::size_t bp = b / 2;
                        const bool scale_ok = scale_lo > -(1 << 24) && scale_lo < (1 << 24) && scale_hi > -(1 << 24) && scale_hi < (1 << 24);
                        const std::uint8_t mode = (use_stack_masks && scale_ok) ? m.pair_mode[bp] : 0;
                        if (mode == 2) {
                            if (use4) v_sums4 = run_4_i16_step(v_sums4, q, qu, m.p0s, m.p1s, off, m.bias_a[bp], m.bias_b[bp], scale_lo, scale_hi);
                            else v_sums8 = run_8_i16_step(v_sums8, q, qu, m.p0s, m.p1s, off, m.bias_a[bp], m.bias_b[bp], scale_lo, scale_hi);
                        } else if (mode == 1) {
                            if (use4) v_sums4 = run_4_i24_step(v_sums4, q, qu, m.p0s, m.p1s, m.p2s, off, m.bias_a[bp], m.bias_b[bp], scale_lo, scale_hi);
                            else v_sums8 = run_8_i24_step(v_sums8, q, qu, m.p0s, m.p1s, m.p2s, off, m.bias_a[bp], m.bias_b[bp], scale_lo, scale_hi);
                        } else {
                            if (use4) _mm256_store_si256(reinterpret_cast<__m256i*>(sums), v_sums4);
                            else _mm512_store_si512(sums, v_sums8);
                            for (std::size_t t = 0; t < tile; ++t) {
                                std::int64_t acc_lo = 0, acc_hi = 0;
                                if (m.i16s[t][b] && m.i16s[t][b + 1]) {
                                    vnni_pair_i16(q, qu, m.p0s[t] + off, m.p1s[t] + off, m.s1s[t][b], m.s1s[t][b + 1], acc_lo, acc_hi);
                                } else if (m.i24s[t][b] && m.i24s[t][b + 1]) {
                                    vnni_pair_i24(q, qu, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.s2s[t][b], m.s2s[t][b + 1], acc_lo, acc_hi);
                                } else {
                                    vnni_pair_i32(q, qu, m.p0s[t] + off, m.p1s[t] + off, m.p2s[t] + off, m.p3s[t] + off, m.s3s[t][b], m.s3s[t][b + 1], acc_lo, acc_hi);
                                }
                                sums[t] += round_scaled_q8_24(acc_lo, scale_lo);
                                sums[t] += round_scaled_q8_24(acc_hi, scale_hi);
                            }
                            if (use4) v_sums4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sums));
                            else v_sums8 = _mm512_load_si512(sums);
                        }
                    }
                    if (use4) _mm256_store_si256(reinterpret_cast<__m256i*>(sums), v_sums4);
                    else _mm512_store_si512(sums, v_sums8);
                    if (b < blocks) {
                        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_blocks[b].qs.data()));
                        const __m256i qu = _mm256_xor_si256(q, flip256);
                        const std::int32_t scale = row_blocks[b].scale_q8_24;
                        const std::size_t off = b * 32;
                        for (std::size_t t = 0; t < tile; ++t) {
                            std::int64_t acc = 0;
                            if (m.i16s[t][b]) {
                                const __m256i s0 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p0s[t] + off)), q);
                                const __m256i s1 = _mm256_dpbusd_epi32(zero256, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p1s[t] + off)));
                                const __m256i c = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                                acc = static_cast<std::int64_t>(hsum8_i32(c)) - static_cast<std::int64_t>(m.s1s[t][b]) * 32768;
                            } else if (m.i24s[t][b]) {
                                const __m256i s0 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p0s[t] + off)), q);
                                const __m256i s1 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p1s[t] + off)), q);
                                const __m256i s2 = _mm256_dpbusd_epi32(zero256, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p2s[t] + off)));
                                const __m256i c01 = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                                acc = static_cast<std::int64_t>(hsum8_i32(c01)) +
                                      (static_cast<std::int64_t>(hsum8_i32(s2)) - static_cast<std::int64_t>(m.s2s[t][b]) * 128) * 65536;
                            } else {
                                const __m256i s0 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p0s[t] + off)), q);
                                const __m256i s1 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p1s[t] + off)), q);
                                const __m256i s2 = _mm256_dpbusd_epi32(zero256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p2s[t] + off)), q);
                                const __m256i s3 = _mm256_dpbusd_epi32(zero256, qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.p3s[t] + off)));
                                const __m256i c01 = _mm256_add_epi32(s0, _mm256_slli_epi32(s1, 8));
                                const __m256i c23 = _mm256_add_epi32(s2, _mm256_slli_epi32(s3, 8));
                                acc = static_cast<std::int64_t>(hsum8_i32(c01)) +
                                      (static_cast<std::int64_t>(hsum8_i32(c23)) - static_cast<std::int64_t>(m.s3s[t][b]) * 32768) * 65536;
                            }
                            sums[t] += round_scaled_q8_24(acc, scale);
                        }
                    }
                    for (std::size_t t = 0; t < tile; ++t) ys[b0 + t][row] = sat_q16_15(sums[t]);
                }
            }
        }
    }
}
#endif

struct MatvecBatchJob {
    const Q8_0_Block* weights;
    std::size_t cols;
    const std::int32_t* const* xs;
    std::int32_t* const* ys;
    std::size_t batch;
    const XPlanes* planes;
    Kernel kernel;
};

void matvec_batch_job_range(std::size_t begin, std::size_t end, void* ctx) {
    const auto& job = *static_cast<const MatvecBatchJob*>(ctx);
#if defined(__x86_64__) || defined(__i386__)
    if (job.kernel == Kernel::vnni) {
        matvec_batch_rows_vnni(job.weights, begin, end, job.cols, job.planes, job.ys, job.batch);
        return;
    }
    if (job.kernel == Kernel::avx2) {
        matvec_batch_rows_avx2(job.weights, begin, end, job.cols, job.xs, job.ys, job.batch);
        return;
    }
#endif
    matvec_batch_rows_scalar(job.weights, begin, end, job.cols, job.xs, job.ys, job.batch);
}

}  // namespace

std::int64_t round_shift_even(std::int64_t value, unsigned shift) {
    const bool neg = value < 0;
    const auto rounded = round_shift_even_u64(abs_i64(value), shift);
    if (!neg) {
        if (rounded > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return std::numeric_limits<std::int64_t>::max();
        return static_cast<std::int64_t>(rounded);
    }
    if (rounded >= (std::uint64_t{1} << 63)) return std::numeric_limits<std::int64_t>::min();
    return -static_cast<std::int64_t>(rounded);
}

std::int16_t sat_q3_12(std::int64_t value) {
    if (value > kQ3_12Max) return kQ3_12Max;
    if (value < kQ3_12Min) return kQ3_12Min;
    return static_cast<std::int16_t>(value);
}

std::int32_t sat_q16_15(std::int64_t value) {
    if (value > kQ16_15Max) return kQ16_15Max;
    if (value < kQ16_15Min) return kQ16_15Min;
    return static_cast<std::int32_t>(value);
}

std::int32_t add_sat_q16_15(std::int32_t a, std::int32_t b) {
    return sat_q16_15(static_cast<std::int64_t>(a) + static_cast<std::int64_t>(b));
}

std::int32_t fp16_to_q8_24(std::uint16_t bits) {
    const bool neg = (bits & 0x8000u) != 0;
    const std::uint32_t exp = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x03ffu;
    if (exp == 0x1fu) return neg ? kI32Min : kI32Max;
    if (exp == 0 && mant == 0) return 0;

    std::uint64_t mag = 0;
    if (exp == 0) {
        mag = mant;
    } else {
        mag = std::uint64_t{1024u + mant};
        const unsigned shift = exp - 1u;
        if (shift >= 63 || mag > (std::numeric_limits<std::uint64_t>::max() >> shift)) {
            return neg ? kI32Min : kI32Max;
        }
        mag <<= shift;
    }
    return sat_i32_signed_mag(neg, mag);
}

bool matvec_fast_path_enabled() {
    return selected_kernel() != Kernel::scalar || cuda_enabled();
}

unsigned worker_threads() {
    return tls_worker_override != 0 ? tls_worker_override : worker_threads_cached();
}

ScopedWorkerThreads::ScopedWorkerThreads(unsigned n) : prev_(tls_worker_override) {
    tls_worker_override = n == 0 ? 1u : std::min(n, kMaxWorkers);
}

ScopedWorkerThreads::~ScopedWorkerThreads() {
    tls_worker_override = prev_;
}

void parallel_for(std::size_t n, void (*fn)(std::size_t begin, std::size_t end, void* ctx), void* ctx) {
    if (n == 0) return;
    const auto workers = static_cast<unsigned>(std::min<std::size_t>(worker_threads(), n));
    if (workers <= 1) {
        fn(0, n, ctx);
        return;
    }
    pool_for(workers).run(n, fn, ctx);
}

std::int32_t q8_0_dot_q3_12(const Q8_0_Block& block, const std::int16_t* x) {
    std::int32_t acc = 0;
    for (std::size_t i = 0; i < block.qs.size(); ++i) {
        acc += static_cast<std::int32_t>(block.qs[i]) * static_cast<std::int32_t>(x[i]);
    }
    return static_cast<std::int32_t>(round_shift_even(static_cast<std::int64_t>(acc) * block.scale_q8_24, 24));
}

void matvec_q8_0_q3_12(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int16_t* x, std::int16_t* y) {
    if (cols == 0 || cols % 32 != 0) throw std::runtime_error("HDET1 Q8_0 matvec cols must be a nonzero multiple of 32");
    const std::size_t blocks = cols / 32;
    for (std::size_t row = 0; row < rows; ++row) {
        std::int64_t sum = 0;
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t block = 0; block < blocks; ++block) {
            sum += q8_0_dot_q3_12(row_blocks[block], x + block * 32);
        }
        y[row] = sat_q3_12(sum);
    }
}

void matvec_q8_0_q3_12_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int16_t* x, std::int32_t* y) {
    if (cols == 0 || cols % 32 != 0) throw std::runtime_error("HDET1 Q8_0 matvec cols must be a nonzero multiple of 32");
    const std::size_t blocks = cols / 32;
    for (std::size_t row = 0; row < rows; ++row) {
        std::int64_t sum = 0;
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t block = 0; block < blocks; ++block) {
            std::int32_t acc = 0;
            for (std::size_t i = 0; i < row_blocks[block].qs.size(); ++i) {
                acc += static_cast<std::int32_t>(row_blocks[block].qs[i]) * static_cast<std::int32_t>(x[block * 32 + i]);
            }
            sum += round_shift_even(static_cast<std::int64_t>(acc) * row_blocks[block].scale_q8_24, 21);
        }
        y[row] = sat_q16_15(sum);
    }
}

void matvec_q8_0_q16_15_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols, const std::int32_t* x, std::int32_t* y) {
    if (cols == 0 || cols % 32 != 0) throw std::runtime_error("HDET1 Q8_0 matvec cols must be a nonzero multiple of 32");
    if (cuda_enabled()) {
        const std::int32_t* x_ptr = x;
        std::int32_t* y_ptr = y;
        if (cuda_matvec_batch_q8_0_q16_15_wide(weights, rows, cols, &x_ptr, &y_ptr, 1u)) return;
    }
    MatvecJob job{weights, cols, x, y, nullptr, selected_kernel()};
#if defined(__x86_64__) || defined(__i386__)
    // Planes are built once per activation vector on the calling thread and
    // read-shared by all row-range workers.
    thread_local XPlanes planes;
    if (job.kernel == Kernel::vnni) {
        build_x_planes(x, cols, planes);
        job.planes = &planes;
    }
#endif
    parallel_for(rows, matvec_job_range, &job);
}

void matvec_batch_q8_0_q16_15_wide(const Q8_0_Block* weights, std::size_t rows, std::size_t cols,
                                   const std::int32_t* const* xs, std::int32_t* const* ys, std::size_t batch) {
    if (batch == 0) return;
    if (batch == 1) {
        matvec_q8_0_q16_15_wide(weights, rows, cols, xs[0], ys[0]);
        return;
    }
    if (cols == 0 || cols % 32 != 0) throw std::runtime_error("HDET1 Q8_0 matvec cols must be a nonzero multiple of 32");
    if (cuda_enabled() && cuda_matvec_batch_q8_0_q16_15_wide(weights, rows, cols, xs, ys, batch)) {
        return;
    }
    MatvecBatchJob job{weights, cols, xs, ys, batch, nullptr, selected_kernel()};
#if defined(__x86_64__) || defined(__i386__)
    thread_local std::vector<XPlanes> batch_planes;
    if (job.kernel == Kernel::vnni) {
        if (batch_planes.size() < batch) batch_planes.resize(batch);
        for (std::size_t t = 0; t < batch; ++t) build_x_planes(xs[t], cols, batch_planes[t]);
        job.planes = batch_planes.data();
    }
#endif
    parallel_for(rows, matvec_batch_job_range, &job);
}

void dequantize_q8_0_row_q16_15(const Q8_0_Block* row, std::size_t blocks, std::int32_t* y) {
    for (std::size_t block = 0; block < blocks; ++block) {
        for (std::size_t i = 0; i < row[block].qs.size(); ++i) {
            const auto v = static_cast<std::int64_t>(row[block].qs[i]) * row[block].scale_q8_24;
            y[block * 32 + i] = sat_q16_15(round_shift_even(v, 9));
        }
    }
}

void dequantize_q8_0_row_q3_12(const Q8_0_Block* row, std::size_t blocks, std::int16_t* y) {
    for (std::size_t block = 0; block < blocks; ++block) {
        for (std::size_t i = 0; i < row[block].qs.size(); ++i) {
            const auto v = static_cast<std::int64_t>(row[block].qs[i]) * row[block].scale_q8_24;
            y[block * 32 + i] = sat_q3_12(round_shift_even(v, 12));
        }
    }
}

void rmsnorm_q3_12(const std::int16_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int16_t* y) {
    if (n == 0) throw std::runtime_error("HDET1 RMSNorm dimension is zero");
    std::uint64_t sum_sq = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t v = x[i];
        sum_sq += static_cast<std::uint64_t>(v * v);
    }
    std::uint64_t mean_q6_24 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q6_24 += static_cast<std::uint32_t>(eps_q6_24);
    if (mean_q6_24 == 0) mean_q6_24 = 1;

    const std::uint64_t rms_q12 = std::max<std::uint64_t>(1, isqrt_u64(mean_q6_24));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 42) / rms_q12;
    for (std::size_t i = 0; i < n; ++i) {
        const auto normalized = round_shift_even(static_cast<std::int64_t>(x[i]) * static_cast<std::int64_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even(normalized * static_cast<std::int64_t>(weight[i]), 12);
        y[i] = sat_q3_12(scaled);
    }
}

void rmsnorm_q16_15_to_q3_12(const std::int32_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int16_t* y) {
    if (n == 0) throw std::runtime_error("HDET1 RMSNorm dimension is zero");
    uint128_t sum_sq = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int128_t v = x[i];
        sum_sq += static_cast<uint128_t>(v * v);
    }
    uint128_t mean_q32_30 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q32_30 += static_cast<std::uint32_t>(eps_q6_24) << 6u;
    if (mean_q32_30 == 0) mean_q32_30 = 1;

    const std::uint64_t rms_q16_15 = std::max<std::uint64_t>(1, isqrt_u128(mean_q32_30));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 45) / rms_q16_15;
    for (std::size_t i = 0; i < n; ++i) {
        const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[i]) * static_cast<int128_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[i]), 15);
        y[i] = sat_q3_12(scaled);
    }
}

#if defined(__x86_64__) || defined(__i386__)
// Vectorized 8-lane exact round-half-even right shift on int64_t:
// Bit-identical to round_shift_even(v, shift) for all int64_t values when
// shift in [1, 62].
template <unsigned Shift>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i round_shift_even_8x(__m512i v) {
    const __m512i f = _mm512_srai_epi64(v, Shift);
    const __m512i r = _mm512_and_si512(v, _mm512_set1_epi64((std::int64_t{1} << Shift) - 1));
    const __m512i one = _mm512_set1_epi64(1);
    const __mmask8 inc = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(r, _mm512_and_si512(f, one)),
                                                 _mm512_set1_epi64(std::int64_t{1} << (Shift - 1)));
    return _mm512_mask_add_epi64(f, inc, f, one);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m256i sat_i64_to_i32_8x(__m512i v) {
    const __m512i lo = _mm512_set1_epi64(kQ16_15Min);
    const __m512i hi = _mm512_set1_epi64(kQ16_15Max);
    return _mm512_cvtepi64_epi32(_mm512_min_epi64(hi, _mm512_max_epi64(lo, v)));
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void rmsnorm_q16_15_avx512(
    const std::int32_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y) {
    __m512i or_abs = _mm512_setzero_si512();
    __m512i sq_e = _mm512_setzero_si512();
    __m512i sq_o = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i xv = _mm512_loadu_si512(x + i);
        or_abs = _mm512_or_si512(or_abs, _mm512_abs_epi32(xv));
        const __m512i xv_odd = _mm512_srli_epi64(xv, 32);
        sq_e = _mm512_add_epi64(sq_e, _mm512_mul_epi32(xv, xv));
        sq_o = _mm512_add_epi64(sq_o, _mm512_mul_epi32(xv_odd, xv_odd));
    }
    const std::uint32_t or_scalar = static_cast<std::uint32_t>(_mm512_reduce_or_epi32(or_abs));
    uint128_t sum_sq = 0;
    bool fast_range = (n <= 2048u) && ((or_scalar & 0xfc000000u) == 0);
    std::uint32_t max_abs_tail = 0;
    if (fast_range) {
        std::uint64_t s64 = static_cast<std::uint64_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(sq_e, sq_o)));
        for (std::size_t j = i; j < n; ++j) {
            const std::int64_t v = x[j];
            const std::uint32_t a = v < 0 ? static_cast<std::uint32_t>(-v) : static_cast<std::uint32_t>(v);
            if (a > max_abs_tail) max_abs_tail = a;
            if ((a & 0xfc000000u) != 0) {
                fast_range = false;
                break;
            }
            s64 += static_cast<std::uint64_t>(v * v);
        }
        sum_sq = s64;
    }
    if (!fast_range) {
        sum_sq = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const int128_t v = x[j];
            sum_sq += static_cast<uint128_t>(v * v);
        }
    }
    uint128_t mean_q32_30 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q32_30 += static_cast<std::uint32_t>(eps_q6_24) << 6u;
    if (mean_q32_30 == 0) mean_q32_30 = 1;

    const std::uint64_t rms_q16_15 = std::max<std::uint64_t>(1, isqrt_u128(mean_q32_30));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 45) / rms_q16_15;
    const std::uint64_t upper_abs = fast_range ? static_cast<std::uint64_t>(std::max<std::uint32_t>(or_scalar, max_abs_tail)) : (std::uint64_t{1} << 31);
    if (static_cast<uint128_t>(upper_abs) * static_cast<uint128_t>(inv_q2_30) < (static_cast<uint128_t>(1) << 62)) {
        const __m512i v_inv = _mm512_set1_epi64(static_cast<std::int64_t>(inv_q2_30));
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m512i xv = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j)));
            const __m512i wv = _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + j)));
            const __m512i norm = round_shift_even_8x<30>(_mm512_mullo_epi64(xv, v_inv));
            const __m512i scaled = round_shift_even_8x<12>(_mm512_mullo_epi64(norm, wv));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + j), sat_i64_to_i32_8x(scaled));
        }
        for (; j < n; ++j) {
            const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[j]) * static_cast<int128_t>(inv_q2_30), 30);
            const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[j]), 12);
            y[j] = sat_q16_15(scaled);
        }
        return;
    }
    for (std::size_t j = 0; j < n; ++j) {
        const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[j]) * static_cast<int128_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[j]), 12);
        y[j] = sat_q16_15(scaled);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void rmsnorm_q16_15_w32_avx512(
    const std::int32_t* x, const std::int32_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y) {
    __m512i or_abs = _mm512_setzero_si512();
    __m512i or_w = _mm512_setzero_si512();
    __m512i sq_e = _mm512_setzero_si512();
    __m512i sq_o = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i xv = _mm512_loadu_si512(x + i);
        const __m512i wv = _mm512_loadu_si512(weight + i);
        or_abs = _mm512_or_si512(or_abs, _mm512_abs_epi32(xv));
        or_w = _mm512_or_si512(or_w, _mm512_abs_epi32(wv));
        const __m512i xv_odd = _mm512_srli_epi64(xv, 32);
        sq_e = _mm512_add_epi64(sq_e, _mm512_mul_epi32(xv, xv));
        sq_o = _mm512_add_epi64(sq_o, _mm512_mul_epi32(xv_odd, xv_odd));
    }
    const std::uint32_t or_scalar = static_cast<std::uint32_t>(_mm512_reduce_or_epi32(or_abs));
    std::uint32_t or_w_scalar = static_cast<std::uint32_t>(_mm512_reduce_or_epi32(or_w));
    uint128_t sum_sq = 0;
    bool fast_range = (n <= 2048u) && ((or_scalar & 0xfc000000u) == 0);
    std::uint32_t max_abs_tail = 0;
    if (fast_range) {
        std::uint64_t s64 = static_cast<std::uint64_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(sq_e, sq_o)));
        for (std::size_t j = i; j < n; ++j) {
            const std::int64_t v = x[j];
            const std::uint32_t a = v < 0 ? static_cast<std::uint32_t>(-v) : static_cast<std::uint32_t>(v);
            const std::int64_t wj = weight[j];
            or_w_scalar |= wj < 0 ? static_cast<std::uint32_t>(-wj) : static_cast<std::uint32_t>(wj);
            if (a > max_abs_tail) max_abs_tail = a;
            if ((a & 0xfc000000u) != 0) {
                fast_range = false;
                break;
            }
            s64 += static_cast<std::uint64_t>(v * v);
        }
        sum_sq = s64;
    }
    if (!fast_range) {
        sum_sq = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const int128_t v = x[j];
            sum_sq += static_cast<uint128_t>(v * v);
        }
    }
    uint128_t mean_q32_30 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q32_30 += static_cast<std::uint32_t>(eps_q6_24) << 6u;
    if (mean_q32_30 == 0) mean_q32_30 = 1;

    const std::uint64_t rms_q16_15 = std::max<std::uint64_t>(1, isqrt_u128(mean_q32_30));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 45) / rms_q16_15;
    const std::uint64_t upper_abs = fast_range ? static_cast<std::uint64_t>(std::max<std::uint32_t>(or_scalar, max_abs_tail)) : (std::uint64_t{1} << 31);
    const uint128_t max_prod1 = static_cast<uint128_t>(upper_abs) * static_cast<uint128_t>(inv_q2_30);
    const uint128_t upper_norm = (max_prod1 >> 30u) + 1u;
    const uint128_t max_prod2 = upper_norm * static_cast<uint128_t>(or_w_scalar);
    if (fast_range && max_prod1 < (static_cast<uint128_t>(1) << 62) && max_prod2 < (static_cast<uint128_t>(1) << 62)) {
        const __m512i v_inv = _mm512_set1_epi64(static_cast<std::int64_t>(inv_q2_30));
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m512i xv = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j)));
            const __m512i wv = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight + j)));
            const __m512i norm = round_shift_even_8x<30>(_mm512_mullo_epi64(xv, v_inv));
            const __m512i scaled = round_shift_even_8x<12>(_mm512_mullo_epi64(norm, wv));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + j), sat_i64_to_i32_8x(scaled));
        }
        for (; j < n; ++j) {
            const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[j]) * static_cast<int128_t>(inv_q2_30), 30);
            const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[j]), 12);
            y[j] = sat_q16_15(scaled);
        }
        return;
    }
    for (std::size_t j = 0; j < n; ++j) {
        const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[j]) * static_cast<int128_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[j]), 12);
        y[j] = sat_q16_15(scaled);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void add_sat_q16_15_avx512(
    std::int32_t* dst, const std::int32_t* src, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512i a = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
        const __m512i b = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), sat_i64_to_i32_8x(_mm512_add_epi64(a, b)));
    }
    for (; i < n; ++i) dst[i] = add_sat_q16_15(dst[i], src[i]);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void silu_mul_q16_15_avx512(
    const std::int32_t* gate, const std::int32_t* up, std::size_t n, std::int32_t* out) {
    constexpr std::int32_t kEightQ16_15 = 8 * 32768;
    const std::int64_t kMinOut = round_shift_even(tables::kSiluQ4_27.front(), 12);
    const __m512i v_min_x = _mm512_set1_epi64(-kEightQ16_15);
    const __m512i v_max_x = _mm512_set1_epi64(kEightQ16_15);
    const __m512i v_min_out = _mm512_set1_epi64(kMinOut);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_2048 = _mm512_set1_epi64(2048);
    const __m512i v_4095 = _mm512_set1_epi64(4095);
    const __m512i v_one = _mm512_set1_epi64(1);
    const __m512i v_127 = _mm512_set1_epi64(127);
    const __m512i v_top_hi = _mm512_set1_epi64(std::int64_t{8} << 27);
    const std::int32_t* tbl = tables::kSiluQ4_27.data();

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512i xv = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + i)));
        const __m512i uv = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up + i)));
        const __mmask8 m_le = _mm512_cmple_epi64_mask(xv, v_min_x);
        const __mmask8 m_ge = _mm512_cmpge_epi64_mask(xv, v_max_x);
        const __m512i base = _mm512_srai_epi64(xv, 7);
        const __m512i idx_raw = _mm512_add_epi64(base, v_2048);
        const __m512i idx = _mm512_min_epi64(v_4095, _mm512_max_epi64(v_zero, idx_raw));
        const __m512i idx_hi = _mm512_min_epi64(v_4095, _mm512_add_epi64(idx, v_one));
        const __m512i rem = _mm512_and_si512(xv, v_127);
        const __m512i lo = _mm512_cvtepi32_epi64(_mm512_i64gather_epi32(idx, tbl, 4));
        const __m512i hi_g = _mm512_cvtepi32_epi64(_mm512_i64gather_epi32(idx_hi, tbl, 4));
        const __mmask8 m_last = _mm512_cmpeq_epi64_mask(idx, v_4095);
        const __m512i hi = _mm512_mask_mov_epi64(hi_g, m_last, v_top_hi);
        const __m512i diff_rem = _mm512_mullo_epi64(_mm512_sub_epi64(hi, lo), rem);
        const __m512i interp = _mm512_add_epi64(lo, round_shift_even_8x<7>(diff_rem));
        __m512i silu = round_shift_even_8x<12>(interp);
        silu = _mm512_mask_mov_epi64(silu, m_le, v_min_out);
        silu = _mm512_mask_mov_epi64(silu, m_ge, xv);
        const __m512i prod = _mm512_mullo_epi64(silu, uv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), sat_i64_to_i32_8x(round_shift_even_8x<15>(prod)));
    }
    for (; i < n; ++i) {
        const auto s = silu_q16_15(gate[i]);
        out[i] = sat_q16_15(round_shift_even(static_cast<std::int64_t>(s) * up[i], 15));
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void rope_heads_q16_15_avx512(
    std::int32_t* x, std::size_t heads, std::size_t head_dim, std::uint32_t pos) {
    const std::size_t half = head_dim / 2;
    const std::int16_t* sin_row = tables::kRopeSinQ1_14.data() + static_cast<std::size_t>(pos) * tables::kRopePairs;
    const std::int16_t* cos_row = tables::kRopeCosQ1_14.data() + static_cast<std::size_t>(pos) * tables::kRopePairs;
    const __m512i perm_deint = _mm512_set_epi32(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i perm_inter = _mm512_set_epi32(15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0);
    for (std::size_t h = 0; h < heads; ++h) {
        std::int32_t* base = x + h * head_dim;
        std::size_t pair = 0;
        for (; pair + 8 <= half; pair += 8) {
            const __m512i v = _mm512_loadu_si512(base + pair * 2);
            const __m512i de = _mm512_permutexvar_epi32(perm_deint, v);
            const __m512i x0 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(de));
            const __m512i x1 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(de, 1));
            const __m512i s = _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sin_row + pair)));
            const __m512i c = _mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cos_row + pair)));
            const __m512i r0 = _mm512_sub_epi64(_mm512_mullo_epi64(x0, c), _mm512_mullo_epi64(x1, s));
            const __m512i r1 = _mm512_add_epi64(_mm512_mullo_epi64(x0, s), _mm512_mullo_epi64(x1, c));
            const __m256i y0 = sat_i64_to_i32_8x(round_shift_even_8x<14>(r0));
            const __m256i y1 = sat_i64_to_i32_8x(round_shift_even_8x<14>(r1));
            const __m512i comb = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            _mm512_storeu_si512(base + pair * 2, _mm512_permutexvar_epi32(perm_inter, comb));
        }
        for (; pair < half; ++pair) {
            std::int32_t y0 = 0, y1 = 0;
            rope_pair_q16_15(base[pair * 2], base[pair * 2 + 1], pos, static_cast<std::uint32_t>(pair), y0, y1);
            base[pair * 2] = y0;
            base[pair * 2 + 1] = y1;
        }
    }
}
#endif

void rmsnorm_q16_15_to_q16_15(const std::int32_t* x, const std::int16_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y) {
    if (n == 0) throw std::runtime_error("HDET1 RMSNorm dimension is zero");
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        rmsnorm_q16_15_avx512(x, weight, n, eps_q6_24, y);
        return;
    }
#endif
    uint128_t sum_sq = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int128_t v = x[i];
        sum_sq += static_cast<uint128_t>(v * v);
    }
    uint128_t mean_q32_30 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q32_30 += static_cast<std::uint32_t>(eps_q6_24) << 6u;
    if (mean_q32_30 == 0) mean_q32_30 = 1;

    const std::uint64_t rms_q16_15 = std::max<std::uint64_t>(1, isqrt_u128(mean_q32_30));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 45) / rms_q16_15;
    for (std::size_t i = 0; i < n; ++i) {
        const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[i]) * static_cast<int128_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[i]), 12);
        y[i] = sat_q16_15(scaled);
    }
}

void rmsnorm_q16_15_to_q16_15(const std::int32_t* x, const std::int32_t* weight, std::size_t n, std::int32_t eps_q6_24, std::int32_t* y) {
    if (n == 0) throw std::runtime_error("HDET1 RMSNorm dimension is zero");
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        rmsnorm_q16_15_w32_avx512(x, weight, n, eps_q6_24, y);
        return;
    }
#endif
    uint128_t sum_sq = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int128_t v = x[i];
        sum_sq += static_cast<uint128_t>(v * v);
    }
    uint128_t mean_q32_30 = sum_sq / n;
    if (eps_q6_24 > 0) mean_q32_30 += static_cast<std::uint32_t>(eps_q6_24) << 6u;
    if (mean_q32_30 == 0) mean_q32_30 = 1;

    const std::uint64_t rms_q16_15 = std::max<std::uint64_t>(1, isqrt_u128(mean_q32_30));
    const std::uint64_t inv_q2_30 = (std::uint64_t{1} << 45) / rms_q16_15;
    for (std::size_t i = 0; i < n; ++i) {
        const auto normalized = round_shift_even_i128(static_cast<int128_t>(x[i]) * static_cast<int128_t>(inv_q2_30), 30);
        const auto scaled = round_shift_even_i128(static_cast<int128_t>(normalized) * static_cast<int128_t>(weight[i]), 12);
        y[i] = sat_q16_15(scaled);
    }
}

void add_sat_q16_15_vec(std::int32_t* dst, const std::int32_t* src, std::size_t n) {
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        add_sat_q16_15_avx512(dst, src, n);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) dst[i] = add_sat_q16_15(dst[i], src[i]);
}

void silu_mul_q16_15(const std::int32_t* gate, const std::int32_t* up, std::size_t n, std::int32_t* out) {
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        silu_mul_q16_15_avx512(gate, up, n, out);
        return;
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        const auto s = silu_q16_15(gate[i]);
        out[i] = sat_q16_15(round_shift_even(static_cast<std::int64_t>(s) * up[i], 15));
    }
}

void rope_heads_q16_15(std::int32_t* x, std::size_t heads, std::size_t head_dim, std::uint32_t pos) {
    if (pos >= tables::kRopeContext || head_dim / 2 > tables::kRopePairs) {
        throw std::runtime_error("HDET1 RoPE angle out of range");
    }
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        rope_heads_q16_15_avx512(x, heads, head_dim, pos);
        return;
    }
#endif
    const std::size_t half = head_dim / 2;
    for (std::size_t h = 0; h < heads; ++h) {
        auto* base = x + h * head_dim;
        for (std::size_t pair = 0; pair < half; ++pair) {
            std::int32_t y0 = 0, y1 = 0;
            rope_pair_q16_15(base[pair * 2], base[pair * 2 + 1], pos, static_cast<std::uint32_t>(pair), y0, y1);
            base[pair * 2] = y0;
            base[pair * 2 + 1] = y1;
        }
    }
}

std::int16_t silu_q3_12(std::int16_t x) {
    const std::int64_t base = floor_div_pow2(x, 4);
    if (base <= -2048) return tables::kSiluQ3_12.front();
    if (base >= 2047) return tables::kSiluQ3_12.back();
    const std::size_t idx = static_cast<std::size_t>(base + 2048);
    const std::int64_t lo_x = base << 4;
    const std::int64_t rem = static_cast<std::int64_t>(x) - lo_x;
    const std::int64_t lo = tables::kSiluQ3_12[idx];
    const std::int64_t hi = tables::kSiluQ3_12[idx + 1];
    return sat_q3_12(lo + round_shift_even((hi - lo) * rem, 4));
}

std::int32_t silu_q16_15(std::int32_t x) {
    constexpr std::int32_t kEightQ16_15 = 8 * 32768;
    if (x <= -kEightQ16_15) return static_cast<std::int32_t>(round_shift_even(tables::kSiluQ4_27.front(), 12));
    if (x >= kEightQ16_15) return x;
    const std::int64_t base = floor_div_pow2(x, 7);
    const std::size_t idx = static_cast<std::size_t>(base + 2048);
    const std::int64_t lo_x = base << 7;
    const std::int64_t rem = static_cast<std::int64_t>(x) - lo_x;
    const std::int64_t lo = tables::kSiluQ4_27[idx];
    // Last cell has no table[idx + 1]; its right endpoint is the x >= 8.0 identity value (8.0 in Q4.27).
    const std::int64_t hi = idx + 1 < tables::kSiluQ4_27.size() ? static_cast<std::int64_t>(tables::kSiluQ4_27[idx + 1])
                                                                : (std::int64_t{8} << 27);
    const std::int64_t interp_q4_27 = lo + round_shift_even((hi - lo) * rem, 7);
    return sat_q16_15(round_shift_even(interp_q4_27, 12));
}

void rope_pair_q3_12(std::int16_t x0, std::int16_t x1, std::uint32_t pos, std::uint32_t pair, std::int16_t& y0, std::int16_t& y1) {
    if (pos >= tables::kRopeContext || pair >= tables::kRopePairs) throw std::runtime_error("HDET1 RoPE angle out of range");
    const auto idx = static_cast<std::size_t>(pos) * tables::kRopePairs + pair;
    const std::int64_t s = tables::kRopeSinQ1_14[idx];
    const std::int64_t c = tables::kRopeCosQ1_14[idx];
    y0 = sat_q3_12(round_shift_even(static_cast<std::int64_t>(x0) * c - static_cast<std::int64_t>(x1) * s, 14));
    y1 = sat_q3_12(round_shift_even(static_cast<std::int64_t>(x0) * s + static_cast<std::int64_t>(x1) * c, 14));
}

void rope_pair_q16_15(std::int32_t x0, std::int32_t x1, std::uint32_t pos, std::uint32_t pair, std::int32_t& y0, std::int32_t& y1) {
    if (pos >= tables::kRopeContext || pair >= tables::kRopePairs) throw std::runtime_error("HDET1 RoPE angle out of range");
    const auto idx = static_cast<std::size_t>(pos) * tables::kRopePairs + pair;
    const std::int64_t s = tables::kRopeSinQ1_14[idx];
    const std::int64_t c = tables::kRopeCosQ1_14[idx];
    y0 = sat_q16_15(round_shift_even(static_cast<std::int64_t>(x0) * c - static_cast<std::int64_t>(x1) * s, 14));
    y1 = sat_q16_15(round_shift_even(static_cast<std::int64_t>(x0) * s + static_cast<std::int64_t>(x1) * c, 14));
}

// Q16.15 x Q16.15 dot (scale 2^-30) rounded to a Q3.12-scale score: shift 18.
// The AVX-512 variant computes the same exact integer dot via the hi/lo split
// q[i] = (q[i] >> 16) * 2^16 + (q[i] & 0xffff): both partial dots A and B are
// exact in int64 (|A term| <= 2^46, |B term| < 2^47, at most 2^12 terms), and
// 2^16 A + B is reassembled in int128 exactly like the scalar accumulation.
#if defined(__x86_64__) || defined(__i386__)
[[nodiscard]] __attribute__((target("avx512f"))) int128_t dot_i32_split_avx512(const std::int32_t* q, const std::int32_t* k, std::size_t n) {
    const __m512i lowmask = _mm512_set1_epi32(0xffff);
    __m512i acc_a_even = _mm512_setzero_si512();
    __m512i acc_a_odd = _mm512_setzero_si512();
    __m512i acc_b_even = _mm512_setzero_si512();
    __m512i acc_b_odd = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i qv = _mm512_loadu_si512(q + i);
        const __m512i kv = _mm512_loadu_si512(k + i);
        const __m512i qh = _mm512_srai_epi32(qv, 16);
        const __m512i ql = _mm512_and_si512(qv, lowmask);
        const __m512i kv_odd = _mm512_srli_epi64(kv, 32);
        acc_a_even = _mm512_add_epi64(acc_a_even, _mm512_mul_epi32(qh, kv));
        acc_a_odd = _mm512_add_epi64(acc_a_odd, _mm512_mul_epi32(_mm512_srli_epi64(qh, 32), kv_odd));
        acc_b_even = _mm512_add_epi64(acc_b_even, _mm512_mul_epi32(ql, kv));
        acc_b_odd = _mm512_add_epi64(acc_b_odd, _mm512_mul_epi32(_mm512_srli_epi64(ql, 32), kv_odd));
    }
    std::int64_t a = _mm512_reduce_add_epi64(_mm512_add_epi64(acc_a_even, acc_a_odd));
    std::int64_t b = _mm512_reduce_add_epi64(_mm512_add_epi64(acc_b_even, acc_b_odd));
    for (; i < n; ++i) {
        a += static_cast<std::int64_t>(q[i] >> 16) * k[i];
        b += static_cast<std::int64_t>(q[i] & 0xffff) * k[i];
    }
    return static_cast<int128_t>(a) * 65536 + b;
}

// Same exact split for unsigned Q0.30 weights (w < 2^31, so the signed 32x32
// multiply is exact) against Q16.15 values.
[[nodiscard]] __attribute__((target("avx512f"))) int128_t dot_u32_i32_split_avx512(const std::uint32_t* w, const std::int32_t* v, std::size_t n) {
    const __m512i lowmask = _mm512_set1_epi32(0xffff);
    __m512i acc_a_even = _mm512_setzero_si512();
    __m512i acc_a_odd = _mm512_setzero_si512();
    __m512i acc_b_even = _mm512_setzero_si512();
    __m512i acc_b_odd = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i wv = _mm512_loadu_si512(w + i);
        const __m512i vv = _mm512_loadu_si512(v + i);
        const __m512i vh = _mm512_srai_epi32(vv, 16);
        const __m512i vl = _mm512_and_si512(vv, lowmask);
        const __m512i wv_odd = _mm512_srli_epi64(wv, 32);
        acc_a_even = _mm512_add_epi64(acc_a_even, _mm512_mul_epi32(vh, wv));
        acc_a_odd = _mm512_add_epi64(acc_a_odd, _mm512_mul_epi32(_mm512_srli_epi64(vh, 32), wv_odd));
        acc_b_even = _mm512_add_epi64(acc_b_even, _mm512_mul_epi32(vl, wv));
        acc_b_odd = _mm512_add_epi64(acc_b_odd, _mm512_mul_epi32(_mm512_srli_epi64(vl, 32), wv_odd));
    }
    std::int64_t a = _mm512_reduce_add_epi64(_mm512_add_epi64(acc_a_even, acc_a_odd));
    std::int64_t b = _mm512_reduce_add_epi64(_mm512_add_epi64(acc_b_even, acc_b_odd));
    for (; i < n; ++i) {
        a += static_cast<std::int64_t>(v[i] >> 16) * w[i];
        b += static_cast<std::int64_t>(v[i] & 0xffff) * w[i];
    }
    return static_cast<int128_t>(a) * 65536 + b;
}

// Fused 3-head GQA exact dot: loads K once for 3 query heads sharing the same
// KV head, cutting K-cache DRAM traffic by 3x. Bit-identical to 3 calls to
// dot_i32_split_avx512.
__attribute__((target("avx512f"))) void dot_i32_split_3x_avx512(
    const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
    const std::int32_t* k, std::size_t n,
    int128_t& out0, int128_t& out1, int128_t& out2) {
    const __m512i lowmask = _mm512_set1_epi32(0xffff);
    __m512i a0e = _mm512_setzero_si512(), a0o = _mm512_setzero_si512(), b0e = _mm512_setzero_si512(), b0o = _mm512_setzero_si512();
    __m512i a1e = _mm512_setzero_si512(), a1o = _mm512_setzero_si512(), b1e = _mm512_setzero_si512(), b1o = _mm512_setzero_si512();
    __m512i a2e = _mm512_setzero_si512(), a2o = _mm512_setzero_si512(), b2e = _mm512_setzero_si512(), b2o = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i kv = _mm512_loadu_si512(k + i);
        const __m512i kv_odd = _mm512_srli_epi64(kv, 32);
        {
            const __m512i qv = _mm512_loadu_si512(q0 + i);
            const __m512i qh = _mm512_srai_epi32(qv, 16);
            const __m512i ql = _mm512_and_si512(qv, lowmask);
            a0e = _mm512_add_epi64(a0e, _mm512_mul_epi32(qh, kv));
            a0o = _mm512_add_epi64(a0o, _mm512_mul_epi32(_mm512_srli_epi64(qh, 32), kv_odd));
            b0e = _mm512_add_epi64(b0e, _mm512_mul_epi32(ql, kv));
            b0o = _mm512_add_epi64(b0o, _mm512_mul_epi32(_mm512_srli_epi64(ql, 32), kv_odd));
        }
        {
            const __m512i qv = _mm512_loadu_si512(q1 + i);
            const __m512i qh = _mm512_srai_epi32(qv, 16);
            const __m512i ql = _mm512_and_si512(qv, lowmask);
            a1e = _mm512_add_epi64(a1e, _mm512_mul_epi32(qh, kv));
            a1o = _mm512_add_epi64(a1o, _mm512_mul_epi32(_mm512_srli_epi64(qh, 32), kv_odd));
            b1e = _mm512_add_epi64(b1e, _mm512_mul_epi32(ql, kv));
            b1o = _mm512_add_epi64(b1o, _mm512_mul_epi32(_mm512_srli_epi64(ql, 32), kv_odd));
        }
        {
            const __m512i qv = _mm512_loadu_si512(q2 + i);
            const __m512i qh = _mm512_srai_epi32(qv, 16);
            const __m512i ql = _mm512_and_si512(qv, lowmask);
            a2e = _mm512_add_epi64(a2e, _mm512_mul_epi32(qh, kv));
            a2o = _mm512_add_epi64(a2o, _mm512_mul_epi32(_mm512_srli_epi64(qh, 32), kv_odd));
            b2e = _mm512_add_epi64(b2e, _mm512_mul_epi32(ql, kv));
            b2o = _mm512_add_epi64(b2o, _mm512_mul_epi32(_mm512_srli_epi64(ql, 32), kv_odd));
        }
    }
    std::int64_t a0 = _mm512_reduce_add_epi64(_mm512_add_epi64(a0e, a0o));
    std::int64_t b0 = _mm512_reduce_add_epi64(_mm512_add_epi64(b0e, b0o));
    std::int64_t a1 = _mm512_reduce_add_epi64(_mm512_add_epi64(a1e, a1o));
    std::int64_t b1 = _mm512_reduce_add_epi64(_mm512_add_epi64(b1e, b1o));
    std::int64_t a2 = _mm512_reduce_add_epi64(_mm512_add_epi64(a2e, a2o));
    std::int64_t b2 = _mm512_reduce_add_epi64(_mm512_add_epi64(b2e, b2o));
    for (; i < n; ++i) {
        const std::int64_t ki = k[i];
        a0 += static_cast<std::int64_t>(q0[i] >> 16) * ki; b0 += static_cast<std::int64_t>(q0[i] & 0xffff) * ki;
        a1 += static_cast<std::int64_t>(q1[i] >> 16) * ki; b1 += static_cast<std::int64_t>(q1[i] & 0xffff) * ki;
        a2 += static_cast<std::int64_t>(q2[i] >> 16) * ki; b2 += static_cast<std::int64_t>(q2[i] & 0xffff) * ki;
    }
    out0 = static_cast<int128_t>(a0) * 65536 + b0;
    out1 = static_cast<int128_t>(a1) * 65536 + b1;
    out2 = static_cast<int128_t>(a2) * 65536 + b2;
}

// Fused 3-head GQA exact weighted-value dot: loads V once for 3 query heads,
// cutting V-cache DRAM traffic by 3x. Bit-identical to 3 calls to dot_u32_i32_split_avx512.
__attribute__((target("avx512f"))) void dot_u32_i32_split_3x_avx512(
    const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
    const std::int32_t* v, std::size_t n,
    int128_t& out0, int128_t& out1, int128_t& out2) {
    const __m512i lowmask = _mm512_set1_epi32(0xffff);
    __m512i a0e = _mm512_setzero_si512(), a0o = _mm512_setzero_si512(), b0e = _mm512_setzero_si512(), b0o = _mm512_setzero_si512();
    __m512i a1e = _mm512_setzero_si512(), a1o = _mm512_setzero_si512(), b1e = _mm512_setzero_si512(), b1o = _mm512_setzero_si512();
    __m512i a2e = _mm512_setzero_si512(), a2o = _mm512_setzero_si512(), b2e = _mm512_setzero_si512(), b2o = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i vv = _mm512_loadu_si512(v + i);
        const __m512i vh = _mm512_srai_epi32(vv, 16);
        const __m512i vh_odd = _mm512_srli_epi64(vh, 32);
        const __m512i vl = _mm512_and_si512(vv, lowmask);
        const __m512i vl_odd = _mm512_srli_epi64(vl, 32);
        {
            const __m512i wv = _mm512_loadu_si512(w0 + i);
            const __m512i wv_odd = _mm512_srli_epi64(wv, 32);
            a0e = _mm512_add_epi64(a0e, _mm512_mul_epi32(vh, wv));
            a0o = _mm512_add_epi64(a0o, _mm512_mul_epi32(vh_odd, wv_odd));
            b0e = _mm512_add_epi64(b0e, _mm512_mul_epi32(vl, wv));
            b0o = _mm512_add_epi64(b0o, _mm512_mul_epi32(vl_odd, wv_odd));
        }
        {
            const __m512i wv = _mm512_loadu_si512(w1 + i);
            const __m512i wv_odd = _mm512_srli_epi64(wv, 32);
            a1e = _mm512_add_epi64(a1e, _mm512_mul_epi32(vh, wv));
            a1o = _mm512_add_epi64(a1o, _mm512_mul_epi32(vh_odd, wv_odd));
            b1e = _mm512_add_epi64(b1e, _mm512_mul_epi32(vl, wv));
            b1o = _mm512_add_epi64(b1o, _mm512_mul_epi32(vl_odd, wv_odd));
        }
        {
            const __m512i wv = _mm512_loadu_si512(w2 + i);
            const __m512i wv_odd = _mm512_srli_epi64(wv, 32);
            a2e = _mm512_add_epi64(a2e, _mm512_mul_epi32(vh, wv));
            a2o = _mm512_add_epi64(a2o, _mm512_mul_epi32(vh_odd, wv_odd));
            b2e = _mm512_add_epi64(b2e, _mm512_mul_epi32(vl, wv));
            b2o = _mm512_add_epi64(b2o, _mm512_mul_epi32(vl_odd, wv_odd));
        }
    }
    std::int64_t a0 = _mm512_reduce_add_epi64(_mm512_add_epi64(a0e, a0o));
    std::int64_t b0 = _mm512_reduce_add_epi64(_mm512_add_epi64(b0e, b0o));
    std::int64_t a1 = _mm512_reduce_add_epi64(_mm512_add_epi64(a1e, a1o));
    std::int64_t b1 = _mm512_reduce_add_epi64(_mm512_add_epi64(b1e, b1o));
    std::int64_t a2 = _mm512_reduce_add_epi64(_mm512_add_epi64(a2e, a2o));
    std::int64_t b2 = _mm512_reduce_add_epi64(_mm512_add_epi64(b2e, b2o));
    for (; i < n; ++i) {
        const std::int64_t vhi = v[i] >> 16;
        const std::int64_t vlo = v[i] & 0xffff;
        a0 += vhi * w0[i]; b0 += vlo * w0[i];
        a1 += vhi * w1[i]; b1 += vlo * w1[i];
        a2 += vhi * w2[i]; b2 += vlo * w2[i];
    }
    out0 = static_cast<int128_t>(a0) * 65536 + b0;
    out1 = static_cast<int128_t>(a1) * 65536 + b1;
    out2 = static_cast<int128_t>(a2) * 65536 + b2;
}
#endif

std::int32_t attn_score_q3_12(const std::int32_t* q, const std::int32_t* k, std::size_t n) {
    int128_t acc = 0;
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        acc = dot_i32_split_avx512(q, k, n);
        return sat_q16_15(round_shift_even_i128(acc, 18));
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        acc += static_cast<int128_t>(q[i]) * static_cast<int128_t>(k[i]);
    }
    return sat_q16_15(round_shift_even_i128(acc, 18));
}

void attn_score_q3_12_3x(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                         const std::int32_t* k, std::size_t n,
                         std::int32_t& s0, std::int32_t& s1, std::int32_t& s2) {
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        int128_t a0 = 0, a1 = 0, a2 = 0;
        dot_i32_split_3x_avx512(q0, q1, q2, k, n, a0, a1, a2);
        s0 = sat_q16_15(round_shift_even_i128(a0, 18));
        s1 = sat_q16_15(round_shift_even_i128(a1, 18));
        s2 = sat_q16_15(round_shift_even_i128(a2, 18));
        return;
    }
#endif
    s0 = attn_score_q3_12(q0, k, n);
    s1 = attn_score_q3_12(q1, k, n);
    s2 = attn_score_q3_12(q2, k, n);
}

// Softmax-weighted average of Q16.15 values with Q0.30 weights: the quotient
// (sum w*v) / (sum w) stays Q16.15. Half-sum bias keeps the legacy round-half
// behavior; division truncates toward zero deterministically.
std::int32_t attn_weighted_avg_q16_15(const std::uint32_t* w, const std::int32_t* v, std::size_t n, std::uint64_t w_sum) {
    if (w_sum == 0) throw std::runtime_error("HDET1 attention weight sum is zero");
    int128_t acc = 0;
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        acc = dot_u32_i32_split_avx512(w, v, n);
    } else
#endif
    {
        for (std::size_t i = 0; i < n; ++i) {
            acc += static_cast<int128_t>(w[i]) * static_cast<int128_t>(v[i]);
        }
    }
    acc += static_cast<int128_t>(w_sum / 2u);
    const int128_t out = acc / static_cast<int128_t>(w_sum);
    if (out > kQ16_15Max) return kQ16_15Max;
    if (out < kQ16_15Min) return kQ16_15Min;
    return static_cast<std::int32_t>(out);
}

void attn_weighted_avg_q16_15_3x(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                 const std::int32_t* v, std::size_t n,
                                 std::uint64_t w_sum0, std::uint64_t w_sum1, std::uint64_t w_sum2,
                                 std::int32_t& o0, std::int32_t& o1, std::int32_t& o2) {
    if (w_sum0 == 0 || w_sum1 == 0 || w_sum2 == 0) throw std::runtime_error("HDET1 attention weight sum is zero");
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        int128_t a0 = 0, a1 = 0, a2 = 0;
        dot_u32_i32_split_3x_avx512(w0, w1, w2, v, n, a0, a1, a2);
        const auto finish = [](int128_t acc, std::uint64_t ws) -> std::int32_t {
            acc += static_cast<int128_t>(ws / 2u);
            const int128_t out = acc / static_cast<int128_t>(ws);
            if (out > kQ16_15Max) return kQ16_15Max;
            if (out < kQ16_15Min) return kQ16_15Min;
            return static_cast<std::int32_t>(out);
        };
        o0 = finish(a0, w_sum0);
        o1 = finish(a1, w_sum1);
        o2 = finish(a2, w_sum2);
        return;
    }
#endif
    o0 = attn_weighted_avg_q16_15(w0, v, n, w_sum0);
    o1 = attn_weighted_avg_q16_15(w1, v, n, w_sum1);
    o2 = attn_weighted_avg_q16_15(w2, v, n, w_sum2);
}

#if defined(__x86_64__) || defined(__i386__)
// Horizontal sum of 4 ZMM vectors of 8 int64 lanes -> __m256i [sum(a0), sum(a1), sum(a2), sum(a3)].
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m256i hsum_4x_i64_zmm(
    __m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    const __m512i s01 = _mm512_add_epi64(_mm512_unpacklo_epi64(a0, a1), _mm512_unpackhi_epi64(a0, a1));
    const __m512i s23 = _mm512_add_epi64(_mm512_unpacklo_epi64(a2, a3), _mm512_unpackhi_epi64(a2, a3));
    const __m512i e = _mm512_shuffle_i64x2(s01, s23, 0x88);
    const __m512i o = _mm512_shuffle_i64x2(s01, s23, 0xdd);
    const __m512i q = _mm512_add_epi64(e, o);
    const __m256i lo256 = _mm512_castsi512_si256(q);
    const __m256i hi256 = _mm512_extracti64x4_epi64(q, 1);
    const __m128i r01 = _mm_add_epi64(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
    const __m128i r23 = _mm_add_epi64(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r01), r23, 1);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline bool vec64_fits_28_avx512(const std::int32_t* p) {
    const __m512i off = _mm512_set1_epi32(1 << 28);
    const __m512i mask = _mm512_set1_epi32(static_cast<int>(0xe0000000u));
    __m512i acc = _mm512_add_epi32(_mm512_loadu_si512(p), off);
    acc = _mm512_or_si512(acc, _mm512_add_epi32(_mm512_loadu_si512(p + 16), off));
    acc = _mm512_or_si512(acc, _mm512_add_epi32(_mm512_loadu_si512(p + 32), off));
    acc = _mm512_or_si512(acc, _mm512_add_epi32(_mm512_loadu_si512(p + 48), off));
    return _mm512_test_epi32_mask(acc, mask) == 0;
}

// Fast exact Q-pinned GQA-3 attention scores for head_dim=64 when |q|,|k| < 2^28:
// |sum_{i=0..63} q[i]*k[i]| < 64 * 2^56 = 2^62 < 2^63, so direct 32x32->64 vpmuldq
// without hi/lo split is 100% overflow-free and bit-identical to int128_t.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void attn_scores_gqa3_64_fast_avx512(
    const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
    const std::int32_t* k_base, std::size_t seq_len,
    std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
    std::int32_t& max0, std::int32_t& max1, std::int32_t& max2) {
    const __m512i q0_0 = _mm512_loadu_si512(q0 + 0), q0_1 = _mm512_loadu_si512(q0 + 16);
    const __m512i q0_2 = _mm512_loadu_si512(q0 + 32), q0_3 = _mm512_loadu_si512(q0 + 48);
    const __m512i q0_0o = _mm512_srli_epi64(q0_0, 32), q0_1o = _mm512_srli_epi64(q0_1, 32);
    const __m512i q0_2o = _mm512_srli_epi64(q0_2, 32), q0_3o = _mm512_srli_epi64(q0_3, 32);

    const __m512i q1_0 = _mm512_loadu_si512(q1 + 0), q1_1 = _mm512_loadu_si512(q1 + 16);
    const __m512i q1_2 = _mm512_loadu_si512(q1 + 32), q1_3 = _mm512_loadu_si512(q1 + 48);
    const __m512i q1_0o = _mm512_srli_epi64(q1_0, 32), q1_1o = _mm512_srli_epi64(q1_1, 32);
    const __m512i q1_2o = _mm512_srli_epi64(q1_2, 32), q1_3o = _mm512_srli_epi64(q1_3, 32);

    const __m512i q2_0 = _mm512_loadu_si512(q2 + 0), q2_1 = _mm512_loadu_si512(q2 + 16);
    const __m512i q2_2 = _mm512_loadu_si512(q2 + 32), q2_3 = _mm512_loadu_si512(q2 + 48);
    const __m512i q2_0o = _mm512_srli_epi64(q2_0, 32), q2_1o = _mm512_srli_epi64(q2_1, 32);
    const __m512i q2_2o = _mm512_srli_epi64(q2_2, 32), q2_3o = _mm512_srli_epi64(q2_3, 32);

    const __m256i v_mask18 = _mm256_set1_epi64x(0x3ffff);
    const __m256i v_half18 = _mm256_set1_epi64x(0x20000);
    const __m256i v_one = _mm256_set1_epi64x(1);
    const __m256i v_lo32 = _mm256_set1_epi64x(kQ16_15Min);
    const __m256i v_hi32 = _mm256_set1_epi64x(kQ16_15Max);
    const __m512i zero512 = _mm512_setzero_si512();

    std::int32_t m0 = std::numeric_limits<std::int32_t>::min();
    std::int32_t m1 = m0;
    std::int32_t m2 = m0;

    for (std::size_t t = 0; t < seq_len; ++t) {
        const std::int32_t* kp = k_base + t * 64;
        if (t + 4 < seq_len) {
            const char* pf = reinterpret_cast<const char*>(k_base + (t + 4) * 64);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
        const __m512i k0 = _mm512_loadu_si512(kp + 0);
        const __m512i k0o = _mm512_srli_epi64(k0, 32);
        __m512i a0 = _mm512_add_epi64(_mm512_mul_epi32(q0_0, k0), _mm512_mul_epi32(q0_0o, k0o));
        __m512i a1 = _mm512_add_epi64(_mm512_mul_epi32(q1_0, k0), _mm512_mul_epi32(q1_0o, k0o));
        __m512i a2 = _mm512_add_epi64(_mm512_mul_epi32(q2_0, k0), _mm512_mul_epi32(q2_0o, k0o));

        const __m512i k1 = _mm512_loadu_si512(kp + 16);
        const __m512i k1o = _mm512_srli_epi64(k1, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_1, k1), _mm512_mul_epi32(q0_1o, k1o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_1, k1), _mm512_mul_epi32(q1_1o, k1o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_1, k1), _mm512_mul_epi32(q2_1o, k1o)));

        const __m512i k2 = _mm512_loadu_si512(kp + 32);
        const __m512i k2o = _mm512_srli_epi64(k2, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_2, k2), _mm512_mul_epi32(q0_2o, k2o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_2, k2), _mm512_mul_epi32(q1_2o, k2o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_2, k2), _mm512_mul_epi32(q2_2o, k2o)));

        const __m512i k3 = _mm512_loadu_si512(kp + 48);
        const __m512i k3o = _mm512_srli_epi64(k3, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_3, k3), _mm512_mul_epi32(q0_3o, k3o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_3, k3), _mm512_mul_epi32(q1_3o, k3o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_3, k3), _mm512_mul_epi32(q2_3o, k3o)));

        const __m256i dots = hsum_4x_i64_zmm(a0, a1, a2, zero512);
        const __m256i f = _mm256_srai_epi64(dots, 18);
        const __m256i r = _mm256_and_si256(dots, v_mask18);
        const __mmask8 inc = _mm256_cmpgt_epi64_mask(_mm256_add_epi64(r, _mm256_and_si256(f, v_one)), v_half18);
        const __m256i rnd = _mm256_mask_add_epi64(f, inc, f, v_one);
        const __m128i sat = _mm256_cvtepi64_epi32(_mm256_min_epi64(v_hi32, _mm256_max_epi64(v_lo32, rnd)));
        const std::int32_t s0 = _mm_cvtsi128_si32(sat);
        const std::int32_t s1 = _mm_extract_epi32(sat, 1);
        const std::int32_t s2 = _mm_extract_epi32(sat, 2);
        scores0[t] = s0; if (s0 > m0) m0 = s0;
        scores1[t] = s1; if (s1 > m1) m1 = s1;
        scores2[t] = s2; if (s2 > m2) m2 = s2;
    }
    max0 = m0;
    max1 = m1;
    max2 = m2;
}

// Shared AVX-512DQ 8-wide exact exp2 interpolation kernel for both attention
// score_weight and HDET2 v3 logits_to_freqs_q16_15_v3 (bit-identical to scalar).
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) std::uint64_t exp2_interp_weights_avx512(
    const std::int32_t* vals, std::size_t n, std::int32_t max_val, std::uint32_t* weights,
    std::int32_t scale_log2e_q16 = 94548) {
    const std::int64_t kLog2EQ16 = static_cast<std::int64_t>(scale_log2e_q16);
    const std::int32_t* tbl = tables::kExp2Q0_30.data();
    const std::uint32_t tail_raw = static_cast<std::uint32_t>(tbl[4095]);
    const std::int64_t tail_w = tail_raw == 0 ? 1 : static_cast<std::int64_t>(tail_raw);

    const __m512i v_max = _mm512_set1_epi64(static_cast<std::int64_t>(max_val));
    const __m512i v_log2e = _mm512_set1_epi64(kLog2EQ16);
    const __m512i v_4095 = _mm512_set1_epi64(4095);
    const __m512i v_4094 = _mm512_set1_epi64(4094);
    const __m512i v_one = _mm512_set1_epi64(1);
    const __m512i v_mask23 = _mm512_set1_epi64((std::int64_t{1} << 23) - 1);
    const __m512i v_half23 = _mm512_set1_epi64(std::int64_t{1} << 22);
    const __m512i v_tail = _mm512_set1_epi64(tail_w);
    __m512i v_sum = _mm512_setzero_si512();

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512i v = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + i)));
        const __m512i delta = _mm512_sub_epi64(v_max, v);
        const __m512i fine = _mm512_mullo_epi64(delta, v_log2e);
        const __m512i idx = _mm512_srli_epi64(fine, 23);
        const __mmask8 m_ge = _mm512_cmpge_epu64_mask(idx, v_4095);
        __m512i w;
        if (m_ge == 0xffu) {
            w = v_tail;
        } else {
            const __m512i idx_safe = _mm512_mask_mov_epi64(idx, m_ge, v_4094);
            const __m512i w0 = _mm512_cvtepu32_epi64(_mm512_i64gather_epi32(idx_safe, tbl, 4));
            const __m512i w1 = _mm512_cvtepu32_epi64(_mm512_i64gather_epi32(_mm512_add_epi64(idx_safe, v_one), tbl, 4));
            const __m512i frac = _mm512_and_si512(fine, v_mask23);
            const __m512i prod = _mm512_mullo_epi64(_mm512_sub_epi64(w0, w1), frac);
            const __m512i q = _mm512_srli_epi64(prod, 23);
            const __m512i r = _mm512_and_si512(prod, v_mask23);
            const __mmask8 inc = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(r, _mm512_and_si512(q, v_one)), v_half23);
            const __m512i step = _mm512_mask_add_epi64(q, inc, q, v_one);
            const __m512i interp = _mm512_sub_epi64(w0, step);
            w = _mm512_max_epi64(v_one, _mm512_mask_mov_epi64(interp, m_ge, v_tail));
        }
        v_sum = _mm512_add_epi64(v_sum, w);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(weights + i), _mm512_cvtepi64_epi32(w));
    }
    std::uint64_t sum = static_cast<std::uint64_t>(_mm512_reduce_add_epi64(v_sum));
    for (; i < n; ++i) {
        const auto delta = static_cast<std::uint64_t>(static_cast<std::int64_t>(max_val) - static_cast<std::int64_t>(vals[i]));
        const auto fine = delta * static_cast<std::uint64_t>(kLog2EQ16);
        const auto idx = fine >> 23;
        std::uint32_t w = 1u;
        if (idx >= 4095ull) {
            w = static_cast<std::uint32_t>(tail_w);
        } else {
            const std::int64_t w0 = tbl[static_cast<std::size_t>(idx)];
            const std::int64_t w1 = tbl[static_cast<std::size_t>(idx) + 1];
            const std::int64_t frac = static_cast<std::int64_t>(fine & ((std::uint64_t{1} << 23) - 1ull));
            const std::int64_t interp = w0 - round_shift_even((w0 - w1) * frac, 23);
            w = interp <= 0 ? 1u : static_cast<std::uint32_t>(interp);
        }
        weights[i] = w;
        sum += w;
    }
    return sum;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) std::uint64_t exp2_interp_weights_v4_avx512(
    const std::int32_t* logits, const std::uint8_t* banned, std::size_t n, std::int32_t max_val, std::uint32_t* weights) {
    constexpr std::int64_t kLog2EQ16 = 94548LL;
    const std::int32_t* tbl = tables::kExp2Q0_30.data();

    const __m512i v_max = _mm512_set1_epi64(static_cast<std::int64_t>(max_val));
    const __m512i v_log2e = _mm512_set1_epi64(kLog2EQ16);
    const __m512i v_30 = _mm512_set1_epi64(30);
    const __m512i v_255 = _mm512_set1_epi64(255);
    const __m512i v_one = _mm512_set1_epi64(1);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_mask23 = _mm512_set1_epi64((std::int64_t{1} << 23) - 1);
    const __m512i v_half23 = _mm512_set1_epi64(std::int64_t{1} << 22);
    const __m256i v_zero256 = _mm256_setzero_si256();
    __m512i v_sum = _mm512_setzero_si512();

    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __mmask8 m_unbanned = 0xffu;
        if (banned != nullptr) {
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(banned + i));
            m_unbanned = _mm512_cmpeq_epi64_mask(_mm512_cvtepu8_epi64(b8), v_zero);
            if (m_unbanned == 0u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(weights + i), v_zero256);
                continue;
            }
        }
        const __m512i v = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(logits + i)));
        const __m512i delta = _mm512_sub_epi64(v_max, v);
        const __m512i fine = _mm512_mullo_epi64(delta, v_log2e);
        const __m512i idx = _mm512_srli_epi64(fine, 23);
        const __m512i int_bits = _mm512_srli_epi64(idx, 8);
        const __mmask8 m_live = static_cast<__mmask8>(m_unbanned & _mm512_cmplt_epu64_mask(int_bits, v_30));
        if (m_live == 0u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(weights + i), v_zero256);
            continue;
        }
        const __m512i sub_idx = _mm512_and_si512(idx, v_255);
        const __m512i sub_safe = _mm512_maskz_mov_epi64(m_live, sub_idx);
        const __m512i w0 = _mm512_cvtepu32_epi64(_mm512_i64gather_epi32(sub_safe, tbl, 4));
        const __m512i w1 = _mm512_cvtepu32_epi64(_mm512_i64gather_epi32(_mm512_add_epi64(sub_safe, v_one), tbl, 4));
        const __m512i frac = _mm512_and_si512(fine, v_mask23);
        const __m512i prod = _mm512_mullo_epi64(_mm512_sub_epi64(w0, w1), frac);
        const __m512i q = _mm512_srli_epi64(prod, 23);
        const __m512i r = _mm512_and_si512(prod, v_mask23);
        const __mmask8 inc = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(r, _mm512_and_si512(q, v_one)), v_half23);
        const __m512i step = _mm512_mask_add_epi64(q, inc, q, v_one);
        const __m512i interp = _mm512_sub_epi64(w0, step);
        const __mmask8 m_pos = static_cast<__mmask8>(m_live & _mm512_cmpgt_epi64_mask(interp, v_zero));
        const __m512i w = _mm512_maskz_srlv_epi64(m_pos, interp, int_bits);
        v_sum = _mm512_add_epi64(v_sum, w);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(weights + i), _mm512_cvtepi64_epi32(w));
    }
    std::uint64_t sum = static_cast<std::uint64_t>(_mm512_reduce_add_epi64(v_sum));
    for (; i < n; ++i) {
        if (banned != nullptr && banned[i] != 0u) {
            weights[i] = 0u;
            continue;
        }
        const auto delta = static_cast<std::uint64_t>(static_cast<std::int64_t>(max_val) - static_cast<std::int64_t>(logits[i]));
        const auto fine = delta * static_cast<std::uint64_t>(kLog2EQ16);
        const auto idx = fine >> 23;
        const auto int_bits = idx >> 8;
        std::uint32_t w = 0u;
        if (int_bits < 30ull) {
            const std::size_t sub_idx = static_cast<std::size_t>(idx & 255ull);
            const std::int64_t w0 = tbl[sub_idx];
            const std::int64_t w1 = tbl[sub_idx + 1];
            const std::int64_t frac = static_cast<std::int64_t>(fine & ((std::uint64_t{1} << 23) - 1ull));
            const std::int64_t interp = w0 - round_shift_even((w0 - w1) * frac, 23);
            if (interp > 0) w = static_cast<std::uint32_t>(static_cast<std::uint64_t>(interp) >> int_bits);
        }
        weights[i] = w;
        sum += w;
    }
    return sum;
}

// Fast exact no-split weighted V accumulation for 2 rows (i, i+1) simultaneously:
// loads w0/w1/w2 ONCE for both V rows and uses direct 32x32->64 vpmuldq +
// 128-bit Barrett reciprocal (zero __divti3!). Precondition:
// v_max_abs * max(ws0, ws1, ws2) < 2^62 guarantees every partial sum fits in int64_t.
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void attn_weighted_avg_gqa3_rows_avx512(
    const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
    const std::int32_t* v_base, std::size_t v_stride, std::size_t head_dim, std::size_t seq_len,
    std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
    const std::uint32_t* v_max_abs,
    std::int32_t* o0, std::int32_t* o1, std::int32_t* o2) {
    const std::uint64_t ws_max = std::max(ws0, std::max(ws1, ws2));
    const bool ws_barrett_ok = ws_max <= (std::uint64_t{1} << 62);
    const std::uint64_t inv0 = ws_barrett_ok ? barrett_inv_u64(ws0) : 0;
    const std::uint64_t inv1 = ws_barrett_ok ? barrett_inv_u64(ws1) : 0;
    const std::uint64_t inv2 = ws_barrett_ok ? barrett_inv_u64(ws2) : 0;
    const std::int64_t half0 = static_cast<std::int64_t>(ws0 >> 1);
    const std::int64_t half1 = static_cast<std::int64_t>(ws1 >> 1);
    const std::int64_t half2 = static_cast<std::int64_t>(ws2 >> 1);
    const auto finish_i64 = [](std::int64_t acc, std::int64_t half, std::uint64_t ws, std::uint64_t inv) -> std::int32_t {
        const std::int64_t num = acc + half;
        const bool neg = num < 0;
        const std::uint64_t mag = neg ? static_cast<std::uint64_t>(-num) : static_cast<std::uint64_t>(num);
        std::uint64_t q = 0, r = 0;
        barrett_divmod_u63(mag, ws, inv, q, r);
        return sat_i32_signed_mag(neg, q);
    };
    const auto row_fast_ok = [&](std::size_t idx) -> bool {
        return ws_barrett_ok &&
               (static_cast<uint128_t>(v_max_abs[idx]) * static_cast<uint128_t>(ws_max) < (static_cast<uint128_t>(1) << 61));
    };

    const __m512i zero512 = _mm512_setzero_si512();
    std::size_t i = 0;
    for (; i + 2 <= head_dim; i += 2) {
        if (row_fast_ok(i) && row_fast_ok(i + 1)) {
            const std::int32_t* va = v_base + i * v_stride;
            const std::int32_t* vb = va + v_stride;
            if (i + 2 < head_dim) {
                _mm_prefetch(reinterpret_cast<const char*>(v_base + (i + 2) * v_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(v_base + (i + 3) * v_stride), _MM_HINT_T0);
            }
            __m512i a0 = zero512, a1 = zero512, a2 = zero512;
            __m512i b0 = zero512, b1 = zero512, b2 = zero512;
            std::size_t t = 0;
            for (; t + 16 <= seq_len; t += 16) {
                const __m512i vva = _mm512_loadu_si512(va + t);
                const __m512i vva_o = _mm512_srli_epi64(vva, 32);
                const __m512i vvb = _mm512_loadu_si512(vb + t);
                const __m512i vvb_o = _mm512_srli_epi64(vvb, 32);

                const __m512i wv0 = _mm512_loadu_si512(w0 + t);
                const __m512i wv0_o = _mm512_srli_epi64(wv0, 32);
                a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(vva, wv0), _mm512_mul_epi32(vva_o, wv0_o)));
                b0 = _mm512_add_epi64(b0, _mm512_add_epi64(_mm512_mul_epi32(vvb, wv0), _mm512_mul_epi32(vvb_o, wv0_o)));

                const __m512i wv1 = _mm512_loadu_si512(w1 + t);
                const __m512i wv1_o = _mm512_srli_epi64(wv1, 32);
                a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(vva, wv1), _mm512_mul_epi32(vva_o, wv1_o)));
                b1 = _mm512_add_epi64(b1, _mm512_add_epi64(_mm512_mul_epi32(vvb, wv1), _mm512_mul_epi32(vvb_o, wv1_o)));

                const __m512i wv2 = _mm512_loadu_si512(w2 + t);
                const __m512i wv2_o = _mm512_srli_epi64(wv2, 32);
                a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(vva, wv2), _mm512_mul_epi32(vva_o, wv2_o)));
                b2 = _mm512_add_epi64(b2, _mm512_add_epi64(_mm512_mul_epi32(vvb, wv2), _mm512_mul_epi32(vvb_o, wv2_o)));
            }
            alignas(32) std::int64_t sa[4], sb[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sa), hsum_4x_i64_zmm(a0, a1, a2, zero512));
            _mm256_store_si256(reinterpret_cast<__m256i*>(sb), hsum_4x_i64_zmm(b0, b1, b2, zero512));
            for (; t < seq_len; ++t) {
                const std::int64_t x0 = va[t];
                const std::int64_t x1 = vb[t];
                const std::int64_t ww0 = static_cast<std::int64_t>(w0[t]);
                const std::int64_t ww1 = static_cast<std::int64_t>(w1[t]);
                const std::int64_t ww2 = static_cast<std::int64_t>(w2[t]);
                sa[0] += x0 * ww0; sa[1] += x0 * ww1; sa[2] += x0 * ww2;
                sb[0] += x1 * ww0; sb[1] += x1 * ww1; sb[2] += x1 * ww2;
            }
            o0[i] = finish_i64(sa[0], half0, ws0, inv0);
            o1[i] = finish_i64(sa[1], half1, ws1, inv1);
            o2[i] = finish_i64(sa[2], half2, ws2, inv2);
            o0[i + 1] = finish_i64(sb[0], half0, ws0, inv0);
            o1[i + 1] = finish_i64(sb[1], half1, ws1, inv1);
            o2[i + 1] = finish_i64(sb[2], half2, ws2, inv2);
        } else {
            attn_weighted_avg_q16_15_3x(w0, w1, w2, v_base + i * v_stride, seq_len, ws0, ws1, ws2, o0[i], o1[i], o2[i]);
            attn_weighted_avg_q16_15_3x(w0, w1, w2, v_base + (i + 1) * v_stride, seq_len, ws0, ws1, ws2, o0[i + 1], o1[i + 1], o2[i + 1]);
        }
    }
    for (; i < head_dim; ++i) {
        attn_weighted_avg_q16_15_3x(w0, w1, w2, v_base + i * v_stride, seq_len, ws0, ws1, ws2, o0[i], o1[i], o2[i]);
    }
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline bool vec64_fits_i16_sym_avx512(const std::int32_t* p) {
    const __m512i lim = _mm512_set1_epi32(32767);
    __mmask16 bad = _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(_mm512_load_si512(p)), lim);
    bad |= _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(_mm512_load_si512(p + 16)), lim);
    bad |= _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(_mm512_load_si512(p + 32)), lim);
    bad |= _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(_mm512_load_si512(p + 48)), lim);
    return bad == 0;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i pack_q64_lo_i16_avx512(const std::int32_t* q) {
    const __m256i a = _mm512_cvtepi32_epi16(_mm512_load_si512(q));
    const __m256i b = _mm512_cvtepi32_epi16(_mm512_load_si512(q + 16));
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i pack_q64_hi_i16_avx512(const std::int32_t* q) {
    const __m256i a = _mm512_cvtepi32_epi16(_mm512_load_si512(q + 32));
    const __m256i b = _mm512_cvtepi32_epi16(_mm512_load_si512(q + 48));
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) inline __m512i widen_sum2_i32_to_i64_avx512(__m512i ma, __m512i mb) {
    const __m512i a_sum = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(ma)),
        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(ma, 1)));
    const __m512i b_sum = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(mb)),
        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(mb, 1)));
    return _mm512_add_epi64(a_sum, b_sum);
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void attn_scores_gqa3_quarot_i16_64_fast_avx512(
    const std::int32_t* qr0, const std::int32_t* qr1, const std::int32_t* qr2,
    const std::int16_t* k_rot_i16_base, const std::uint8_t* k_shifts, std::size_t seq_len,
    std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
    std::int32_t& max0, std::int32_t& max1, std::int32_t& max2) {
    const __m512i q0_lo = pack_q64_lo_i16_avx512(qr0), q0_hi = pack_q64_hi_i16_avx512(qr0);
    const __m512i q1_lo = pack_q64_lo_i16_avx512(qr1), q1_hi = pack_q64_hi_i16_avx512(qr1);
    const __m512i q2_lo = pack_q64_lo_i16_avx512(qr2), q2_hi = pack_q64_hi_i16_avx512(qr2);
    const __m512i zero512 = _mm512_setzero_si512();
    std::int32_t m0 = std::numeric_limits<std::int32_t>::min();
    std::int32_t m1 = m0;
    std::int32_t m2 = m0;
    for (std::size_t t = 0; t < seq_len; ++t) {
        const unsigned sh = k_shifts[t];
        if (sh > 16u) throw std::runtime_error("HDET1 QuaRot K shift out of range");
        const std::int16_t* kp = k_rot_i16_base + t * 64u;
        if (t + 4 < seq_len) {
            const char* pf = reinterpret_cast<const char*>(k_rot_i16_base + (t + 4) * 64u);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
        }
        const __m512i k_lo = _mm512_loadu_si512(kp);
        const __m512i k_hi = _mm512_loadu_si512(kp + 32);
        const __m512i a0 = widen_sum2_i32_to_i64_avx512(_mm512_madd_epi16(q0_lo, k_lo), _mm512_madd_epi16(q0_hi, k_hi));
        const __m512i a1 = widen_sum2_i32_to_i64_avx512(_mm512_madd_epi16(q1_lo, k_lo), _mm512_madd_epi16(q1_hi, k_hi));
        const __m512i a2 = widen_sum2_i32_to_i64_avx512(_mm512_madd_epi16(q2_lo, k_lo), _mm512_madd_epi16(q2_hi, k_hi));
        alignas(32) std::int64_t dots[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(dots), hsum_4x_i64_zmm(a0, a1, a2, zero512));
        const unsigned eff = 18u - sh;
        const std::int32_t s0 = sat_q16_15(round_shift_even(dots[0], eff));
        const std::int32_t s1 = sat_q16_15(round_shift_even(dots[1], eff));
        const std::int32_t s2 = sat_q16_15(round_shift_even(dots[2], eff));
        scores0[t] = s0; if (s0 > m0) m0 = s0;
        scores1[t] = s1; if (s1 > m1) m1 = s1;
        scores2[t] = s2; if (s2 > m2) m2 = s2;
    }
    max0 = m0;
    max1 = m1;
    max2 = m2;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void attn_scores_gqa3_quarot_i16_64_wide_avx512(
    const std::int32_t* qr0, const std::int32_t* qr1, const std::int32_t* qr2,
    const std::int16_t* k_rot_i16_base, const std::uint8_t* k_shifts, std::size_t seq_len,
    std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
    std::int32_t& max0, std::int32_t& max1, std::int32_t& max2) {
    const __m512i q0_0 = _mm512_load_si512(qr0 + 0), q0_1 = _mm512_load_si512(qr0 + 16);
    const __m512i q0_2 = _mm512_load_si512(qr0 + 32), q0_3 = _mm512_load_si512(qr0 + 48);
    const __m512i q0_0o = _mm512_srli_epi64(q0_0, 32), q0_1o = _mm512_srli_epi64(q0_1, 32);
    const __m512i q0_2o = _mm512_srli_epi64(q0_2, 32), q0_3o = _mm512_srli_epi64(q0_3, 32);

    const __m512i q1_0 = _mm512_load_si512(qr1 + 0), q1_1 = _mm512_load_si512(qr1 + 16);
    const __m512i q1_2 = _mm512_load_si512(qr1 + 32), q1_3 = _mm512_load_si512(qr1 + 48);
    const __m512i q1_0o = _mm512_srli_epi64(q1_0, 32), q1_1o = _mm512_srli_epi64(q1_1, 32);
    const __m512i q1_2o = _mm512_srli_epi64(q1_2, 32), q1_3o = _mm512_srli_epi64(q1_3, 32);

    const __m512i q2_0 = _mm512_load_si512(qr2 + 0), q2_1 = _mm512_load_si512(qr2 + 16);
    const __m512i q2_2 = _mm512_load_si512(qr2 + 32), q2_3 = _mm512_load_si512(qr2 + 48);
    const __m512i q2_0o = _mm512_srli_epi64(q2_0, 32), q2_1o = _mm512_srli_epi64(q2_1, 32);
    const __m512i q2_2o = _mm512_srli_epi64(q2_2, 32), q2_3o = _mm512_srli_epi64(q2_3, 32);

    const __m512i zero512 = _mm512_setzero_si512();
    std::int32_t m0 = std::numeric_limits<std::int32_t>::min();
    std::int32_t m1 = m0;
    std::int32_t m2 = m0;
    for (std::size_t t = 0; t < seq_len; ++t) {
        const unsigned sh = k_shifts[t];
        if (sh > 16u) throw std::runtime_error("HDET1 QuaRot K shift out of range");
        const std::int16_t* kp = k_rot_i16_base + t * 64u;
        const __m512i k0 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 0)));
        const __m512i k0o = _mm512_srli_epi64(k0, 32);
        __m512i a0 = _mm512_add_epi64(_mm512_mul_epi32(q0_0, k0), _mm512_mul_epi32(q0_0o, k0o));
        __m512i a1 = _mm512_add_epi64(_mm512_mul_epi32(q1_0, k0), _mm512_mul_epi32(q1_0o, k0o));
        __m512i a2 = _mm512_add_epi64(_mm512_mul_epi32(q2_0, k0), _mm512_mul_epi32(q2_0o, k0o));

        const __m512i k1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 16)));
        const __m512i k1o = _mm512_srli_epi64(k1, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_1, k1), _mm512_mul_epi32(q0_1o, k1o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_1, k1), _mm512_mul_epi32(q1_1o, k1o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_1, k1), _mm512_mul_epi32(q2_1o, k1o)));

        const __m512i k2 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 32)));
        const __m512i k2o = _mm512_srli_epi64(k2, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_2, k2), _mm512_mul_epi32(q0_2o, k2o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_2, k2), _mm512_mul_epi32(q1_2o, k2o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_2, k2), _mm512_mul_epi32(q2_2o, k2o)));

        const __m512i k3 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 48)));
        const __m512i k3o = _mm512_srli_epi64(k3, 32);
        a0 = _mm512_add_epi64(a0, _mm512_add_epi64(_mm512_mul_epi32(q0_3, k3), _mm512_mul_epi32(q0_3o, k3o)));
        a1 = _mm512_add_epi64(a1, _mm512_add_epi64(_mm512_mul_epi32(q1_3, k3), _mm512_mul_epi32(q1_3o, k3o)));
        a2 = _mm512_add_epi64(a2, _mm512_add_epi64(_mm512_mul_epi32(q2_3, k3), _mm512_mul_epi32(q2_3o, k3o)));

        alignas(32) std::int64_t dots[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(dots), hsum_4x_i64_zmm(a0, a1, a2, zero512));
        const unsigned eff = 18u - sh;
        const std::int32_t s0 = sat_q16_15(round_shift_even(dots[0], eff));
        const std::int32_t s1 = sat_q16_15(round_shift_even(dots[1], eff));
        const std::int32_t s2 = sat_q16_15(round_shift_even(dots[2], eff));
        scores0[t] = s0; if (s0 > m0) m0 = s0;
        scores1[t] = s1; if (s1 > m1) m1 = s1;
        scores2[t] = s2; if (s2 > m2) m2 = s2;
    }
    max0 = m0;
    max1 = m1;
    max2 = m2;
}

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni"))) void attn_weighted_avg_gqa3_quarot_i16_avx512(
    const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
    const std::int16_t* v_rot_i16_base, const std::uint8_t* v_shifts, std::size_t seq_len,
    std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
    std::int32_t* o0, std::int32_t* o1, std::int32_t* o2) {
    __m512i a0[8], a1[8], a2[8];
    for (int c = 0; c < 8; ++c) {
        a0[c] = _mm512_setzero_si512();
        a1[c] = _mm512_setzero_si512();
        a2[c] = _mm512_setzero_si512();
    }
    for (std::size_t t = 0; t < seq_len; ++t) {
        const unsigned sh = v_shifts[t];
        if (sh > 16u) throw std::runtime_error("HDET1 QuaRot V shift out of range");
        const std::int16_t* vp = v_rot_i16_base + t * 64u;
        if (t + 4 < seq_len) {
            const char* pf = reinterpret_cast<const char*>(v_rot_i16_base + (t + 4) * 64u);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
        }
        const __m128i v_sh = _mm_cvtsi32_si128(static_cast<int>(sh));
        const __m512i vw0 = _mm512_set1_epi64(static_cast<std::int64_t>(w0[t]));
        const __m512i vw1 = _mm512_set1_epi64(static_cast<std::int64_t>(w1[t]));
        const __m512i vw2 = _mm512_set1_epi64(static_cast<std::int64_t>(w2[t]));
        for (int c = 0; c < 8; ++c) {
            const __m128i v8_i16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vp + c * 8));
            const __m512i v8 = _mm512_sll_epi64(_mm512_cvtepi16_epi64(v8_i16), v_sh);
            a0[c] = _mm512_add_epi64(a0[c], _mm512_mullo_epi64(vw0, v8));
            a1[c] = _mm512_add_epi64(a1[c], _mm512_mullo_epi64(vw1, v8));
            a2[c] = _mm512_add_epi64(a2[c], _mm512_mullo_epi64(vw2, v8));
        }
    }
    alignas(64) std::int64_t sum0[64], sum1[64], sum2[64];
    for (int c = 0; c < 8; ++c) {
        _mm512_store_si512(sum0 + c * 8, a0[c]);
        _mm512_store_si512(sum1 + c * 8, a1[c]);
        _mm512_store_si512(sum2 + c * 8, a2[c]);
    }
    const std::uint64_t inv0 = barrett_inv_u64(ws0);
    const std::uint64_t inv1 = barrett_inv_u64(ws1);
    const std::uint64_t inv2 = barrett_inv_u64(ws2);
    const std::int64_t half0 = static_cast<std::int64_t>(ws0 >> 1);
    const std::int64_t half1 = static_cast<std::int64_t>(ws1 >> 1);
    const std::int64_t half2 = static_cast<std::int64_t>(ws2 >> 1);
    const auto finish_i64 = [](std::int64_t acc, std::int64_t half, std::uint64_t ws, std::uint64_t inv) -> std::int32_t {
        const std::int64_t num = acc + half;
        const bool neg = num < 0;
        const std::uint64_t mag = neg ? static_cast<std::uint64_t>(-num) : static_cast<std::uint64_t>(num);
        std::uint64_t q = 0, r = 0;
        barrett_divmod_u63(mag, ws, inv, q, r);
        return sat_i32_signed_mag(neg, q);
    };
    alignas(64) std::int32_t rot_o0[64], rot_o1[64], rot_o2[64];
    for (std::size_t i = 0; i < 64; ++i) {
        rot_o0[i] = finish_i64(sum0[i], half0, ws0, inv0);
        rot_o1[i] = finish_i64(sum1[i], half1, ws1, inv1);
        rot_o2[i] = finish_i64(sum2[i], half2, ws2, inv2);
    }
    fwht64_q16_15(rot_o0, o0);
    fwht64_q16_15(rot_o1, o1);
    fwht64_q16_15(rot_o2, o2);
}
#endif

void attn_scores_gqa3_q3_12(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                            const std::int32_t* k_base, std::size_t seq_len, std::size_t head_dim,
                            bool k_fits_28,
                            std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
                            std::int32_t& max0, std::int32_t& max1, std::int32_t& max2) {
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni && head_dim == 64 && k_fits_28 &&
        vec64_fits_28_avx512(q0) && vec64_fits_28_avx512(q1) && vec64_fits_28_avx512(q2)) {
        attn_scores_gqa3_64_fast_avx512(q0, q1, q2, k_base, seq_len, scores0, scores1, scores2, max0, max1, max2);
        return;
    }
#endif
    (void)k_fits_28;
    std::int32_t m0 = std::numeric_limits<std::int32_t>::min();
    std::int32_t m1 = m0;
    std::int32_t m2 = m0;
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t s0 = 0, s1 = 0, s2 = 0;
        attn_score_q3_12_3x(q0, q1, q2, k_base + t * head_dim, head_dim, s0, s1, s2);
        scores0[t] = s0; if (s0 > m0) m0 = s0;
        scores1[t] = s1; if (s1 > m1) m1 = s1;
        scores2[t] = s2; if (s2 > m2) m2 = s2;
    }
    max0 = m0;
    max1 = m1;
    max2 = m2;
}

void attn_score_weights_q0_30(const std::int32_t* scores, std::size_t n, std::int32_t max_score,
                              std::uint32_t* weights, std::uint64_t& weight_sum,
                              std::int32_t scale_log2e_q16) {
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        weight_sum = exp2_interp_weights_avx512(scores, n, max_score, weights, scale_log2e_q16);
        return;
    }
#endif
    const std::int64_t kLog2EQ16 = static_cast<std::int64_t>(scale_log2e_q16);
    std::uint64_t sum = 0;
    for (std::size_t t = 0; t < n; ++t) {
        const auto delta = static_cast<std::int64_t>(max_score) - static_cast<std::int64_t>(scores[t]);
        const auto fine = delta * kLog2EQ16;
        const auto idx = fine >> 23;
        std::uint32_t w = 1u;
        if (idx >= 4095) {
            const auto raw = static_cast<std::uint32_t>(tables::kExp2Q0_30[4095]);
            w = raw == 0 ? 1u : raw;
        } else {
            const std::int64_t w0 = tables::kExp2Q0_30[static_cast<std::size_t>(idx)];
            const std::int64_t w1 = tables::kExp2Q0_30[static_cast<std::size_t>(idx) + 1];
            const std::int64_t frac = fine & ((std::int64_t{1} << 23) - 1);
            const auto raw = static_cast<std::uint32_t>(w0 - round_shift_even((w0 - w1) * frac, 23));
            w = raw == 0 ? 1u : raw;
        }
        weights[t] = w;
        sum += w;
    }
    weight_sum = sum;
}

void attn_weighted_avg_gqa3_rows(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                 const std::int32_t* v_base, std::size_t v_stride, std::size_t head_dim,
                                 std::size_t seq_len,
                                 std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
                                 const std::uint32_t* v_max_abs,
                                 std::int32_t* o0, std::int32_t* o1, std::int32_t* o2) {
    if (ws0 == 0 || ws1 == 0 || ws2 == 0) throw std::runtime_error("HDET1 attention weight sum is zero");
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni && v_max_abs != nullptr) {
        attn_weighted_avg_gqa3_rows_avx512(w0, w1, w2, v_base, v_stride, head_dim, seq_len, ws0, ws1, ws2, v_max_abs, o0, o1, o2);
        return;
    }
#endif
    (void)v_max_abs;
    for (std::size_t i = 0; i < head_dim; ++i) {
        attn_weighted_avg_q16_15_3x(w0, w1, w2, v_base + i * v_stride, seq_len, ws0, ws1, ws2, o0[i], o1[i], o2[i]);
    }
}

void fwht64_q16_15(const std::int32_t* src, std::int32_t* dst) {
    std::int64_t v[64];
    for (std::size_t i = 0; i < 64; ++i) v[i] = static_cast<std::int64_t>(src[i]);
    for (std::size_t len = 1; len < 64; len <<= 1u) {
        for (std::size_t i = 0; i < 64; i += (len << 1u)) {
            for (std::size_t j = 0; j < len; ++j) {
                const std::int64_t a = v[i + j];
                const std::int64_t b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (std::size_t i = 0; i < 64; ++i) {
        dst[i] = sat_q16_15(round_shift_even(v[i], 3u));
    }
}

void quantize_quarot_head_i16(const std::int32_t* src_q16_15, std::int16_t* dst_i16,
                              std::uint8_t& shift_out, std::uint32_t* head_max_abs_out) {
    std::int32_t rot[64];
    fwht64_q16_15(src_q16_15, rot);
    std::uint64_t max_abs = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint64_t mag = abs_i64(rot[i]);
        if (mag > max_abs) max_abs = mag;
    }
    std::uint8_t s = 0;
    while (s < 16u && round_shift_even_u64(max_abs, s) > 32767u) {
        ++s;
    }
    std::uint32_t max_q = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        const std::int64_t q = std::clamp<std::int64_t>(round_shift_even(rot[i], s), -32767, 32767);
        dst_i16[i] = static_cast<std::int16_t>(q);
        const auto qm = static_cast<std::uint32_t>(q < 0 ? -q : q);
        if (qm > max_q) max_q = qm;
    }
    shift_out = s;
    if (head_max_abs_out != nullptr) {
        *head_max_abs_out = static_cast<std::uint32_t>(static_cast<std::uint64_t>(max_q) << s);
    }
}

void attn_scores_gqa3_quarot_i16_q3_12(const std::int32_t* q0, const std::int32_t* q1, const std::int32_t* q2,
                                       const std::int16_t* k_rot_i16_base, const std::uint8_t* k_shifts,
                                       std::size_t seq_len,
                                       std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
                                       std::int32_t& max0, std::int32_t& max1, std::int32_t& max2) {
    alignas(64) std::int32_t qr0[64], qr1[64], qr2[64];
    fwht64_q16_15(q0, qr0);
    fwht64_q16_15(q1, qr1);
    fwht64_q16_15(q2, qr2);
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        if (vec64_fits_i16_sym_avx512(qr0) && vec64_fits_i16_sym_avx512(qr1) && vec64_fits_i16_sym_avx512(qr2)) {
            attn_scores_gqa3_quarot_i16_64_fast_avx512(qr0, qr1, qr2, k_rot_i16_base, k_shifts, seq_len,
                                                       scores0, scores1, scores2, max0, max1, max2);
        } else {
            attn_scores_gqa3_quarot_i16_64_wide_avx512(qr0, qr1, qr2, k_rot_i16_base, k_shifts, seq_len,
                                                       scores0, scores1, scores2, max0, max1, max2);
        }
        return;
    }
#endif
    std::int32_t m0 = std::numeric_limits<std::int32_t>::min();
    std::int32_t m1 = m0;
    std::int32_t m2 = m0;
    for (std::size_t t = 0; t < seq_len; ++t) {
        const unsigned sh = k_shifts[t];
        if (sh > 16u) throw std::runtime_error("HDET1 QuaRot K shift out of range");
        const std::int16_t* kp = k_rot_i16_base + t * 64u;
        std::int64_t d0 = 0, d1 = 0, d2 = 0;
        for (std::size_t i = 0; i < 64; ++i) {
            const std::int64_t kv = kp[i];
            d0 += static_cast<std::int64_t>(qr0[i]) * kv;
            d1 += static_cast<std::int64_t>(qr1[i]) * kv;
            d2 += static_cast<std::int64_t>(qr2[i]) * kv;
        }
        const unsigned eff = 18u - sh;
        const std::int32_t s0 = sat_q16_15(round_shift_even(d0, eff));
        const std::int32_t s1 = sat_q16_15(round_shift_even(d1, eff));
        const std::int32_t s2 = sat_q16_15(round_shift_even(d2, eff));
        scores0[t] = s0; if (s0 > m0) m0 = s0;
        scores1[t] = s1; if (s1 > m1) m1 = s1;
        scores2[t] = s2; if (s2 > m2) m2 = s2;
    }
    max0 = m0;
    max1 = m1;
    max2 = m2;
}

void attn_weighted_avg_gqa3_quarot_i16_rows(const std::uint32_t* w0, const std::uint32_t* w1, const std::uint32_t* w2,
                                            const std::int16_t* v_rot_i16_base, const std::uint8_t* v_shifts,
                                            std::size_t seq_len,
                                            std::uint64_t ws0, std::uint64_t ws1, std::uint64_t ws2,
                                            std::uint32_t v_head_max_abs,
                                            std::int32_t* o0, std::int32_t* o1, std::int32_t* o2) {
    if (ws0 == 0 || ws1 == 0 || ws2 == 0) throw std::runtime_error("HDET1 attention weight sum is zero");
#if defined(__x86_64__) || defined(__i386__)
    const std::uint64_t ws_max = std::max(ws0, std::max(ws1, ws2));
    if (selected_kernel() == Kernel::vnni && ws_max <= (std::uint64_t{1} << 62) &&
        static_cast<uint128_t>(v_head_max_abs) * static_cast<uint128_t>(ws_max) < (static_cast<uint128_t>(1) << 61)) {
        attn_weighted_avg_gqa3_quarot_i16_avx512(w0, w1, w2, v_rot_i16_base, v_shifts, seq_len, ws0, ws1, ws2, o0, o1, o2);
        return;
    }
#endif
    (void)v_head_max_abs;
    std::array<int128_t, 64> acc0{};
    std::array<int128_t, 64> acc1{};
    std::array<int128_t, 64> acc2{};
    for (std::size_t t = 0; t < seq_len; ++t) {
        const unsigned sh = v_shifts[t];
        if (sh > 16u) throw std::runtime_error("HDET1 QuaRot V shift out of range");
        const std::int16_t* vp = v_rot_i16_base + t * 64u;
        const int128_t scale = static_cast<int128_t>(1) << sh;
        const int128_t ww0 = static_cast<int128_t>(w0[t]);
        const int128_t ww1 = static_cast<int128_t>(w1[t]);
        const int128_t ww2 = static_cast<int128_t>(w2[t]);
        for (std::size_t i = 0; i < 64; ++i) {
            const int128_t vd = static_cast<int128_t>(vp[i]) * scale;
            acc0[i] += ww0 * vd;
            acc1[i] += ww1 * vd;
            acc2[i] += ww2 * vd;
        }
    }
    const auto finish = [](int128_t acc, std::uint64_t ws) -> std::int32_t {
        acc += static_cast<int128_t>(ws >> 1);
        const int128_t out = acc / static_cast<int128_t>(ws);
        if (out > kQ16_15Max) return kQ16_15Max;
        if (out < kQ16_15Min) return kQ16_15Min;
        return static_cast<std::int32_t>(out);
    };
    alignas(64) std::int32_t rot_o0[64], rot_o1[64], rot_o2[64];
    for (std::size_t i = 0; i < 64; ++i) {
        rot_o0[i] = finish(acc0[i], ws0);
        rot_o1[i] = finish(acc1[i], ws1);
        rot_o2[i] = finish(acc2[i], ws2);
    }
    fwht64_q16_15(rot_o0, o0);
    fwht64_q16_15(rot_o1, o1);
    fwht64_q16_15(rot_o2, o2);
}

namespace {

struct FreqRem {
    std::uint32_t idx;
    std::uint64_t rem;
};

struct FreqJob {
    const std::int32_t* logits;
    std::uint32_t* freqs;
    std::uint32_t* weights;
    std::uint64_t* rems_u64;
    std::int32_t maxv;
    std::uint32_t pool;
    std::uint64_t weight_sum;
    std::uint64_t weight_inv;
    std::atomic<std::uint64_t>* sum_out;
    std::atomic<std::uint64_t>* used_out;
};

#if defined(__x86_64__) || defined(__i386__)
[[nodiscard]] __attribute__((target("avx512f"))) std::int32_t max_i32_avx512(const std::int32_t* x, std::size_t n) {
    std::size_t i = 0;
    std::int32_t m = x[0];
    if (n >= 16) {
        __m512i vm = _mm512_loadu_si512(x);
        for (i = 16; i + 16 <= n; i += 16) {
            vm = _mm512_max_epi32(vm, _mm512_loadu_si512(x + i));
        }
        m = _mm512_reduce_max_epi32(vm);
    }
    for (; i < n; ++i) {
        if (x[i] > m) m = x[i];
    }
    return m;
}

[[nodiscard]] __attribute__((target("avx512f,avx512bw,avx512vl"))) std::int32_t max_i32_masked_avx512(
    const std::int32_t* x, const std::uint8_t* banned, std::size_t n) {
    const __m512i v_min = _mm512_set1_epi32(std::numeric_limits<std::int32_t>::min());
    const __m128i v_zero128 = _mm_setzero_si128();
    __m512i vm = v_min;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(banned + i));
        const __mmask16 m_ok = _mm_cmpeq_epi8_mask(b16, v_zero128);
        if (m_ok != 0u) {
            const __m512i vx = _mm512_mask_loadu_epi32(v_min, m_ok, x + i);
            vm = _mm512_max_epi32(vm, vx);
        }
    }
    std::int32_t m = _mm512_reduce_max_epi32(vm);
    for (; i < n; ++i) {
        if (banned[i] == 0u && x[i] > m) m = x[i];
    }
    return m;
}
#endif

// Both passes write disjoint index ranges; the shared sums are exact integer
// additions (no wrap: weight_sum < 2^47, used < 2^19), so the combined values
// never depend on slice boundaries or completion order.
void freq_weights_range(std::size_t begin, std::size_t end, void* ctx) {
    const auto& job = *static_cast<const FreqJob*>(ctx);
    std::uint64_t local_sum = 0;
    for (std::size_t i = begin; i < end; ++i) {
        const std::uint32_t delta = static_cast<std::uint32_t>(job.maxv - job.logits[i]);
        const std::uint32_t idx = std::min<std::uint32_t>(4095u, delta >> 7);
        std::uint32_t w = static_cast<std::uint32_t>(tables::kExp2Q0_30[idx]);
        if (w == 0) w = 1;
        job.weights[i] = w;
        local_sum += w;
    }
    job.sum_out->fetch_add(local_sum, std::memory_order_relaxed);
}

void freq_weights_range_v3(std::size_t begin, std::size_t end, void* ctx) {
    const auto& job = *static_cast<const FreqJob*>(ctx);
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        const std::uint64_t local_sum = exp2_interp_weights_avx512(job.logits + begin, end - begin, job.maxv, job.weights + begin);
        job.sum_out->fetch_add(local_sum, std::memory_order_relaxed);
        return;
    }
#endif
    constexpr std::uint64_t kLog2EQ16 = 94548ull;
    std::uint64_t local_sum = 0;
    for (std::size_t i = begin; i < end; ++i) {
        const std::uint64_t delta = static_cast<std::uint64_t>(static_cast<std::int64_t>(job.maxv) - static_cast<std::int64_t>(job.logits[i]));
        // delta is Q16.15; * kLog2EQ16 (Q16) -> Q31; >> 23 yields 1/256 log2 steps
        // with 23 fractional bits for exact integer linear interpolation.
        const std::uint64_t fine = delta * kLog2EQ16;
        const std::uint64_t idx = fine >> 23;
        std::uint32_t w = 1u;
        if (idx >= 4095ull) {
            w = static_cast<std::uint32_t>(tables::kExp2Q0_30[4095]);
            if (w == 0) w = 1u;
        } else {
            const std::int64_t w0 = tables::kExp2Q0_30[static_cast<std::size_t>(idx)];
            const std::int64_t w1 = tables::kExp2Q0_30[static_cast<std::size_t>(idx) + 1];
            const std::int64_t frac = static_cast<std::int64_t>(fine & ((std::uint64_t{1} << 23) - 1ull));
            const std::int64_t interp = w0 - round_shift_even((w0 - w1) * frac, 23);
            w = interp <= 0 ? 1u : static_cast<std::uint32_t>(interp);
        }
        job.weights[i] = w;
        local_sum += w;
    }
    job.sum_out->fetch_add(local_sum, std::memory_order_relaxed);
}

// Replaces 49,152 slow 64-bit DIVs with exact 128-bit Barrett reciprocal
// multiply + 1 correction step (100% bit-identical to prod / weight_sum and
// prod % weight_sum because prod < 2^52 < 2^63 and 1 <= weight_sum < 2^47).
void freq_divide_range(std::size_t begin, std::size_t end, void* ctx) {
    const auto& job = *static_cast<const FreqJob*>(ctx);
    const std::uint64_t ws = job.weight_sum;
    const std::uint64_t inv = job.weight_inv;
    const std::uint64_t pool = job.pool;
    std::uint64_t local_used = 0;
    for (std::size_t i = begin; i < end; ++i) {
        const std::uint64_t prod = static_cast<std::uint64_t>(job.weights[i]) * pool;
        std::uint64_t add = 0, rem = 0;
        barrett_divmod_u63(prod, ws, inv, add, rem);
        job.freqs[i] = 1u + static_cast<std::uint32_t>(add);
        local_used += add;
        job.rems_u64[i] = rem;
    }
    job.used_out->fetch_add(local_used, std::memory_order_relaxed);
}

// Exact largest-remainder top-k increment under (rem desc, idx asc) using a
// 256-bucket radix histogram over top 8 bits of rem. Bit-identical to
// std::nth_element over all n entries while avoiding O(n) struct swaps and
// resolving tied cold-tail buckets in a single linear pass.
void distribute_largest_remainders(std::uint32_t* freqs, const std::uint64_t* rems_u64, std::size_t n,
                                   std::uint64_t weight_sum, std::size_t k) {
    if (k == 0) return;
    if (k >= n) {
        for (std::size_t i = 0; i < n; ++i) ++freqs[i];
        return;
    }
    unsigned shift = 0;
    if (weight_sum > 256u) {
        const unsigned bits = static_cast<unsigned>(64 - __builtin_clzll(weight_sum - 1u));
        shift = bits > 8u ? (bits - 8u) : 0u;
    }
    std::array<std::uint32_t, 256> hist{};
    std::array<std::uint64_t, 256> bmin;
    std::array<std::uint64_t, 256> bmax{};
    bmin.fill(std::numeric_limits<std::uint64_t>::max());
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = rems_u64[i];
        const std::size_t b = static_cast<std::size_t>(r >> shift);
        ++hist[b];
        if (r < bmin[b]) bmin[b] = r;
        if (r > bmax[b]) bmax[b] = r;
    }
    std::size_t above = 0;
    std::size_t pivot_b = 255;
    for (int b = 255; b >= 0; --b) {
        const std::size_t cnt = hist[static_cast<std::size_t>(b)];
        if (above + cnt >= k) {
            pivot_b = static_cast<std::size_t>(b);
            break;
        }
        above += cnt;
    }
    std::size_t need = k - above;
    if (bmin[pivot_b] == bmax[pivot_b]) {
        // All entries in pivot_b share the exact same remainder -> tie-break by idx asc.
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t b = static_cast<std::size_t>(rems_u64[i] >> shift);
            if (b > pivot_b) {
                ++freqs[i];
            } else if (b == pivot_b && need > 0) {
                ++freqs[i];
                --need;
            }
        }
        return;
    }
    thread_local std::vector<FreqRem> pivot_items;
    pivot_items.clear();
    pivot_items.reserve(hist[pivot_b]);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = rems_u64[i];
        const std::size_t b = static_cast<std::size_t>(r >> shift);
        if (b > pivot_b) {
            ++freqs[i];
        } else if (b == pivot_b) {
            pivot_items.push_back({static_cast<std::uint32_t>(i), r});
        }
    }
    const auto before = [](const FreqRem& a, const FreqRem& b) {
        if (a.rem != b.rem) return a.rem > b.rem;
        return a.idx < b.idx;
    };
    if (need < pivot_items.size()) {
        std::nth_element(pivot_items.begin(), pivot_items.begin() + static_cast<std::ptrdiff_t>(need), pivot_items.end(), before);
    }
    for (std::size_t i = 0; i < need; ++i) ++freqs[pivot_items[i].idx];
}

}  // namespace

void logits_to_freqs_q16_15(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs) {
    if (n == 0 || n > kFreqTotal) throw std::runtime_error("HDET1 frequency table has invalid vocabulary size");
    std::int32_t maxv = logits[0];
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        maxv = max_i32_avx512(logits, n);
    } else
#endif
    {
        for (std::size_t i = 1; i < n; ++i) {
            if (logits[i] > maxv) maxv = logits[i];
        }
    }

    thread_local std::vector<std::uint32_t> weights;
    thread_local std::vector<std::uint64_t> rems_u64;
    weights.resize(n);
    rems_u64.resize(n);

    std::atomic<std::uint64_t> weight_sum{0};
    std::atomic<std::uint64_t> used{static_cast<std::uint64_t>(n)};
    FreqJob job{logits, freqs, weights.data(), rems_u64.data(), maxv, kFreqTotal - static_cast<std::uint32_t>(n), 0, 0, &weight_sum, &used};
    parallel_for(n, freq_weights_range, &job);
    job.weight_sum = weight_sum.load(std::memory_order_relaxed);
    job.weight_inv = barrett_inv_u64(job.weight_sum);
    parallel_for(n, freq_divide_range, &job);

    const std::size_t k = kFreqTotal - static_cast<std::size_t>(used.load(std::memory_order_relaxed));
    distribute_largest_remainders(freqs, rems_u64.data(), n, job.weight_sum, k);
}

void logits_to_cdf_q16_15(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    logits_to_freqs_q16_15(logits, n, freqs.data());
    cdf[0] = 0;
    for (std::size_t i = 0; i < n; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

void logits_to_freqs_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs, std::uint32_t freq_total) {
    if (n == 0 || n > freq_total) throw std::runtime_error("HDET2 frequency table has invalid vocabulary size");
    std::int32_t maxv = logits[0];
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        maxv = max_i32_avx512(logits, n);
    } else
#endif
    {
        for (std::size_t i = 1; i < n; ++i) {
            if (logits[i] > maxv) maxv = logits[i];
        }
    }

    thread_local std::vector<std::uint32_t> weights;
    thread_local std::vector<std::uint64_t> rems_u64;
    weights.resize(n);
    rems_u64.resize(n);

    const std::uint32_t pool = freq_total - static_cast<std::uint32_t>(n);
    if (worker_threads() <= 1) {
        std::atomic<std::uint64_t> weight_sum_a{0};
        std::atomic<std::uint64_t> used_a{static_cast<std::uint64_t>(n)};
        FreqJob job{logits, freqs, weights.data(), rems_u64.data(), maxv, pool, 0, 0, &weight_sum_a, &used_a};
        freq_weights_range_v3(0, n, &job);
        const std::uint64_t ws = weight_sum_a.load(std::memory_order_relaxed);
        const std::uint64_t inv = barrett_inv_u64(ws);
        // Fused Barrett divide + 256-bucket histogram in one pass over weights[0..n).
        unsigned shift = 0;
        if (ws > 256u) {
            const unsigned bits = static_cast<unsigned>(64 - __builtin_clzll(ws - 1u));
            shift = bits > 8u ? (bits - 8u) : 0u;
        }
        std::array<std::uint32_t, 256> hist{};
        std::array<std::uint64_t, 256> bmin;
        std::array<std::uint64_t, 256> bmax{};
        bmin.fill(std::numeric_limits<std::uint64_t>::max());
        std::uint64_t used = n;
        const std::uint64_t pool64 = pool;
        const std::uint32_t tail_raw = static_cast<std::uint32_t>(tables::kExp2Q0_30[4095]);
        const std::uint32_t tail_w = tail_raw == 0 ? 1u : tail_raw;
        std::uint64_t tail_add = 0, tail_rem = 0;
        barrett_divmod_u63(static_cast<std::uint64_t>(tail_w) * pool64, ws, inv, tail_add, tail_rem);
        const std::uint32_t tail_freq = 1u + static_cast<std::uint32_t>(tail_add);
        std::uint64_t tail_cnt = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t w = weights[i];
            if (w == tail_w) {
                freqs[i] = tail_freq;
                rems_u64[i] = tail_rem;
                ++tail_cnt;
                continue;
            }
            const std::uint64_t prod = static_cast<std::uint64_t>(w) * pool64;
            std::uint64_t add = 0, rem = 0;
            barrett_divmod_u63(prod, ws, inv, add, rem);
            freqs[i] = 1u + static_cast<std::uint32_t>(add);
            used += add;
            rems_u64[i] = rem;
            const std::size_t b = static_cast<std::size_t>(rem >> shift);
            ++hist[b];
            if (rem < bmin[b]) bmin[b] = rem;
            if (rem > bmax[b]) bmax[b] = rem;
        }
        if (tail_cnt > 0) {
            used += tail_cnt * tail_add;
            const std::size_t tb = static_cast<std::size_t>(tail_rem >> shift);
            hist[tb] += static_cast<std::uint32_t>(tail_cnt);
            if (tail_rem < bmin[tb]) bmin[tb] = tail_rem;
            if (tail_rem > bmax[tb]) bmax[tb] = tail_rem;
        }
        const std::size_t k = static_cast<std::size_t>(freq_total) - static_cast<std::size_t>(used);
        if (k == 0) return;
        if (k >= n) {
            for (std::size_t i = 0; i < n; ++i) ++freqs[i];
            return;
        }
        std::size_t above = 0;
        std::size_t pivot_b = 255;
        for (int b = 255; b >= 0; --b) {
            const std::size_t cnt = hist[static_cast<std::size_t>(b)];
            if (above + cnt >= k) {
                pivot_b = static_cast<std::size_t>(b);
                break;
            }
            above += cnt;
        }
        std::size_t need = k - above;
        if (bmin[pivot_b] == bmax[pivot_b]) {
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t b = static_cast<std::size_t>(rems_u64[i] >> shift);
                if (b > pivot_b) {
                    ++freqs[i];
                } else if (b == pivot_b && need > 0) {
                    ++freqs[i];
                    --need;
                }
            }
            return;
        }
        thread_local std::vector<FreqRem> pivot_items;
        pivot_items.clear();
        pivot_items.reserve(hist[pivot_b]);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t r = rems_u64[i];
            const std::size_t b = static_cast<std::size_t>(r >> shift);
            if (b > pivot_b) {
                ++freqs[i];
            } else if (b == pivot_b) {
                pivot_items.push_back({static_cast<std::uint32_t>(i), r});
            }
        }
        const auto before = [](const FreqRem& a, const FreqRem& b) {
            if (a.rem != b.rem) return a.rem > b.rem;
            return a.idx < b.idx;
        };
        if (need < pivot_items.size()) {
            std::nth_element(pivot_items.begin(), pivot_items.begin() + static_cast<std::ptrdiff_t>(need), pivot_items.end(), before);
        }
        for (std::size_t i = 0; i < need; ++i) ++freqs[pivot_items[i].idx];
        return;
    }

    std::atomic<std::uint64_t> weight_sum{0};
    std::atomic<std::uint64_t> used{static_cast<std::uint64_t>(n)};
    FreqJob job{logits, freqs, weights.data(), rems_u64.data(), maxv, pool, 0, 0, &weight_sum, &used};
    parallel_for(n, freq_weights_range_v3, &job);
    job.weight_sum = weight_sum.load(std::memory_order_relaxed);
    job.weight_inv = barrett_inv_u64(job.weight_sum);
    parallel_for(n, freq_divide_range, &job);

    const std::size_t k = static_cast<std::size_t>(freq_total) - static_cast<std::size_t>(used.load(std::memory_order_relaxed));
    distribute_largest_remainders(freqs, rems_u64.data(), n, job.weight_sum, k);
}

void logits_to_cdf_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf, std::uint32_t freq_total) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    logits_to_freqs_q16_15_v3(logits, n, freqs.data(), freq_total);
    cdf[0] = 0;
    for (std::size_t i = 0; i < n; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

void logits_to_cdf_lut_q16_15_v3(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                                 std::uint32_t* lut, std::uint32_t freq_total) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    logits_to_freqs_q16_15_v3(logits, n, freqs.data(), freq_total);
    const unsigned prec_bits = static_cast<unsigned>(__builtin_ctz(freq_total));
    const unsigned shift = prec_bits > kCdfLutBits ? (prec_bits - kCdfLutBits) : 0u;
    cdf[0] = 0;
    lut[0] = 0;
    std::uint32_t cur_bucket = 0;
    std::uint32_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += freqs[i];
        cdf[i + 1] = acc;
        const std::uint32_t b_end = acc >> shift;
        while (cur_bucket < b_end) {
            ++cur_bucket;
            lut[cur_bucket] = static_cast<std::uint32_t>(i);
        }
    }
    while (cur_bucket < kCdfLutSize) {
        ++cur_bucket;
        lut[cur_bucket] = static_cast<std::uint32_t>(n);
    }
}

void logits_to_freqs_q16_15_v4_masked(const std::int32_t* logits, const std::uint8_t* banned,
                                      std::size_t n, std::size_t valid_n, std::uint32_t* freqs,
                                      std::uint32_t freq_total) {
    if (n == 0u || valid_n == 0u || valid_n > freq_total) {
        throw std::runtime_error("HDET2 v4 frequency table has invalid vocabulary size");
    }
    std::int32_t maxv = std::numeric_limits<std::int32_t>::min();
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        maxv = (banned != nullptr) ? max_i32_masked_avx512(logits, banned, n) : max_i32_avx512(logits, n);
    } else
#endif
    {
        if (banned != nullptr) {
            for (std::size_t i = 0; i < n; ++i) {
                if (banned[i] == 0u && logits[i] > maxv) maxv = logits[i];
            }
        } else {
            maxv = logits[0];
            for (std::size_t i = 1; i < n; ++i) {
                if (logits[i] > maxv) maxv = logits[i];
            }
        }
    }

    thread_local std::vector<std::uint32_t> weights;
    thread_local std::vector<std::uint64_t> rems_u64;
    weights.resize(n);
    rems_u64.resize(n);

    std::uint64_t weight_sum = 0;
#if defined(__x86_64__) || defined(__i386__)
    if (selected_kernel() == Kernel::vnni) {
        weight_sum = exp2_interp_weights_v4_avx512(logits, banned, n, maxv, weights.data());
    } else
#endif
    {
        constexpr std::uint64_t kLog2EQ16 = 94548ull;
        for (std::size_t i = 0; i < n; ++i) {
            if (banned != nullptr && banned[i] != 0u) {
                weights[i] = 0u;
                continue;
            }
            const std::uint64_t delta = static_cast<std::uint64_t>(static_cast<std::int64_t>(maxv) - static_cast<std::int64_t>(logits[i]));
            const std::uint64_t fine = delta * kLog2EQ16;
            const std::uint64_t idx = fine >> 23;
            const std::uint64_t int_bits = idx >> 8;
            std::uint32_t w = 0u;
            if (int_bits < 30ull) {
                const std::size_t sub_idx = static_cast<std::size_t>(idx & 255ull);
                const std::int64_t w0 = tables::kExp2Q0_30[sub_idx];
                const std::int64_t w1 = tables::kExp2Q0_30[sub_idx + 1];
                const std::int64_t frac = static_cast<std::int64_t>(fine & ((std::uint64_t{1} << 23) - 1ull));
                const std::int64_t interp = w0 - round_shift_even((w0 - w1) * frac, 23);
                if (interp > 0) w = static_cast<std::uint32_t>(static_cast<std::uint64_t>(interp) >> int_bits);
            }
            weights[i] = w;
            weight_sum += w;
        }
    }
    if (weight_sum == 0u) weight_sum = 1u;

    const std::uint64_t pool = static_cast<std::uint64_t>(freq_total) - static_cast<std::uint64_t>(valid_n);
    const std::uint64_t inv = barrett_inv_u64(weight_sum);
    unsigned shift = 0;
    if (weight_sum > 256u) {
        const unsigned bits = static_cast<unsigned>(64 - __builtin_clzll(weight_sum - 1u));
        shift = bits > 8u ? (bits - 8u) : 0u;
    }
    std::array<std::uint32_t, 256> hist{};
    std::array<std::uint64_t, 256> bmin;
    std::array<std::uint64_t, 256> bmax{};
    bmin.fill(std::numeric_limits<std::uint64_t>::max());

    std::uint64_t used = valid_n;
    std::uint32_t zero_w_unbanned = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (banned != nullptr && banned[i] != 0u) {
            freqs[i] = 0u;
            rems_u64[i] = 0u;
            continue;
        }
        const std::uint32_t w = weights[i];
        if (w == 0u) {
            freqs[i] = 1u;
            rems_u64[i] = 0u;
            ++zero_w_unbanned;
            continue;
        }
        const std::uint64_t prod = static_cast<std::uint64_t>(w) * pool;
        std::uint64_t add = 0, rem = 0;
        barrett_divmod_u63(prod, weight_sum, inv, add, rem);
        freqs[i] = 1u + static_cast<std::uint32_t>(add);
        used += add;
        rems_u64[i] = rem;
        const std::size_t b = static_cast<std::size_t>(rem >> shift);
        ++hist[b];
        if (rem < bmin[b]) bmin[b] = rem;
        if (rem > bmax[b]) bmax[b] = rem;
    }
    if (zero_w_unbanned > 0u) {
        hist[0] += zero_w_unbanned;
        bmin[0] = 0u;
    }

    const std::size_t k = static_cast<std::size_t>(freq_total) - static_cast<std::size_t>(used);
    if (k == 0u) return;
    if (k >= valid_n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (banned == nullptr || banned[i] == 0u) ++freqs[i];
        }
        return;
    }
    std::size_t above = 0;
    std::size_t pivot_b = 255;
    for (int b = 255; b >= 0; --b) {
        const std::size_t cnt = hist[static_cast<std::size_t>(b)];
        if (above + cnt >= k) {
            pivot_b = static_cast<std::size_t>(b);
            break;
        }
        above += cnt;
    }
    std::size_t need = k - above;
    if (bmin[pivot_b] == bmax[pivot_b]) {
        for (std::size_t i = 0; i < n; ++i) {
            if (banned != nullptr && banned[i] != 0u) continue;
            const std::size_t b = static_cast<std::size_t>(rems_u64[i] >> shift);
            if (b > pivot_b) {
                ++freqs[i];
            } else if (b == pivot_b && need > 0u) {
                ++freqs[i];
                --need;
            }
        }
        return;
    }
    thread_local std::vector<FreqRem> pivot_items;
    pivot_items.clear();
    pivot_items.reserve(hist[pivot_b]);
    for (std::size_t i = 0; i < n; ++i) {
        if (banned != nullptr && banned[i] != 0u) continue;
        const std::uint64_t r = rems_u64[i];
        const std::size_t b = static_cast<std::size_t>(r >> shift);
        if (b > pivot_b) {
            ++freqs[i];
        } else if (b == pivot_b) {
            pivot_items.push_back({static_cast<std::uint32_t>(i), r});
        }
    }
    const auto before = [](const FreqRem& a, const FreqRem& b) {
        if (a.rem != b.rem) return a.rem > b.rem;
        return a.idx < b.idx;
    };
    if (need < pivot_items.size()) {
        std::nth_element(pivot_items.begin(), pivot_items.begin() + static_cast<std::ptrdiff_t>(need), pivot_items.end(), before);
    }
    for (std::size_t i = 0; i < need; ++i) ++freqs[pivot_items[i].idx];
}

void logits_to_freqs_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* freqs, std::uint32_t freq_total) {
    logits_to_freqs_q16_15_v4_masked(logits, nullptr, n, n, freqs, freq_total);
}

void logits_to_cdf_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf, std::uint32_t freq_total) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    logits_to_freqs_q16_15_v4_masked(logits, nullptr, n, n, freqs.data(), freq_total);
    cdf[0] = 0;
    for (std::size_t i = 0; i < n; ++i) cdf[i + 1] = cdf[i] + freqs[i];
}

void logits_to_cdf_lut_q16_15_v4(const std::int32_t* logits, std::size_t n, std::uint32_t* cdf,
                                 std::uint32_t* lut, std::uint32_t freq_total, std::uint32_t* top1_out) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    logits_to_freqs_q16_15_v4_masked(logits, nullptr, n, n, freqs.data(), freq_total);
    const unsigned prec_bits = static_cast<unsigned>(__builtin_ctz(freq_total));
    const unsigned shift = prec_bits > kCdfLutBits ? (prec_bits - kCdfLutBits) : 0u;
    cdf[0] = 0;
    lut[0] = 0;
    std::uint32_t cur_bucket = 0;
    std::uint32_t acc = 0;
    std::uint32_t best_f = 0;
    std::uint32_t best_sym = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t f = freqs[i];
        if (f > best_f) {
            best_f = f;
            best_sym = static_cast<std::uint32_t>(i);
        }
        acc += f;
        cdf[i + 1] = acc;
        const std::uint32_t b_end = acc >> shift;
        while (cur_bucket < b_end) {
            ++cur_bucket;
            lut[cur_bucket] = static_cast<std::uint32_t>(i);
        }
    }
    while (cur_bucket < kCdfLutSize) {
        ++cur_bucket;
        lut[cur_bucket] = static_cast<std::uint32_t>(n);
    }
    if (top1_out != nullptr) *top1_out = best_sym;
}

}  // namespace halo::hdet1::intk
