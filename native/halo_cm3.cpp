#include "halo_cm3.hpp"
#include "halo_cm3_prior.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace halo::cm3 {
namespace {

template <typename T, std::size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Align}));
    }
    void deallocate(T* p, std::size_t n) noexcept {
        ::operator delete(p, n * sizeof(T), std::align_val_t{Align});
    }
    template <typename U>
    struct rebind { using other = AlignedAllocator<U, Align>; };
    bool operator==(const AlignedAllocator&) const noexcept { return true; }
    bool operator!=(const AlignedAllocator&) const noexcept { return false; }
};

// ---------------------------------------------------------------------------
// Logistic domain. Probabilities are 16-bit (P(bit=1) * 65536, in [1, 65535]);
// the stretch domain is ln(p / (1 - p)) * 256, clamped to +-kStretchMax.
// Both tables are built with integer arithmetic only.

constexpr int kStretchMax = 3071;

constexpr std::array<int, 49> kSquashKnots = {
    1, 1, 1, 2, 3, 5, 8, 13, 22, 36, 60, 98, 162, 267, 439, 720, 1179,
    1921, 3108, 4971, 7812, 11955, 17625, 24743, 32768, 40793, 47911, 53581, 57724, 60565, 62428, 63615, 64357,
    64816, 65097, 65269, 65374, 65438, 65476, 65500, 65514, 65523, 65528, 65531, 65533, 65534, 65535, 65535, 65535,
};

constexpr int squash_slow(int d) {
    d = std::clamp(d, -kStretchMax, kStretchMax);
    const int shifted = d + 3072;
    const int k = shifted >> 7;
    const int frac = shifted & 127;
    const int v = kSquashKnots[k] + (((kSquashKnots[k + 1] - kSquashKnots[k]) * frac) >> 7);
    return std::clamp(v, 1, 65535);
}

struct Tables {
    std::array<std::uint16_t, 2 * kStretchMax + 1> squash{};
    std::array<std::int16_t, 65538> stretch{};
    std::array<std::uint32_t, 1024> reciprocal{};
    std::array<std::uint32_t, 256> apm_reciprocal{};
    std::array<std::uint64_t, 32> post_recip{};

    constexpr Tables() {
        auto* squash_data = squash.data();
        auto* stretch_data = stretch.data();
        for (int d = -kStretchMax; d <= kStretchMax; ++d) squash_data[d + kStretchMax] = static_cast<std::uint16_t>(squash_slow(d));
        int next = 0;
        for (int d = -kStretchMax; d <= kStretchMax; ++d) {
            const int bucket = squash_data[d + kStretchMax];
            for (int j = next; j <= bucket; ++j) stretch_data[j] = static_cast<std::int16_t>(d);
            next = std::max(next, bucket + 1);
        }
        for (int j = next; j < 65536; ++j) stretch_data[j] = kStretchMax;
        for (int n = 0; n < 1024; ++n) reciprocal[n] = static_cast<std::uint32_t>(131072 / (2 * n + 3));
        for (int n = 0; n < 256; ++n) apm_reciprocal[n] = (1U << 30) / (n + 2);
        for (std::uint64_t d = 32768; d < 32800; ++d) post_recip[d - 32768] = ((std::uint64_t{1} << 62) / d) + 1;
    }
};

const Tables& tables() {
    static constexpr Tables t;
    return t;
}

inline int squash(int d) {
    d = std::clamp(d, -kStretchMax, kStretchMax);
    return tables().squash[d + kStretchMax];
}

inline int stretch(int p16) { return tables().stretch[p16]; }

inline bool have_avx2() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

inline bool have_avx512() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("bmi") &&
           __builtin_cpu_supports("bmi2") &&
           __builtin_cpu_supports("abm") &&
           __builtin_cpu_supports("popcnt");
#else
    return false;
#endif
}

constexpr std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}

// 256-entry character class table (matches Predictor::char_class bit-for-bit).
constexpr auto kCharClass = [] {
    std::array<std::uint8_t, 256> t{};
    for (int c = 0; c < 256; ++c) {
        if (c == ' ' || c == '\t') t[c] = 0;
        else if (c == '\n' || c == '\r') t[c] = 1;
        else if (c >= '0' && c <= '9') t[c] = 2;
        else if (c >= 'A' && c <= 'Z') t[c] = 3;
        else if (c >= 'a' && c <= 'z') t[c] = 4;
        else if (c == '"' || c == '\'' || c == '`') t[c] = 5;
        else if (c >= 128) t[c] = 6;
        else t[c] = 7;
    }
    return t;
}();

// Bit 0: alnum, Bit 1: upper, Bit 2: digit, Bits 4..7: number_format code (0..6).
constexpr auto kByteFlags = [] {
    std::array<std::uint8_t, 256> t{};
    for (int c = 0; c < 256; ++c) {
        std::uint8_t f = 0;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128 || c == '_') f |= 1;
        if (c >= 'A' && c <= 'Z') f |= 2;
        if (c >= '0' && c <= '9') f |= 4;
        std::uint8_t nf = 0;
        if (c >= '0' && c <= '9') nf = 1;
        else if (c == '.') nf = 2;
        else if (c == '-') nf = 3;
        else if (c == '+') nf = 4;
        else if (c == 'x') nf = 5;
        else if (c == 'e' || c == 'E') nf = 6;
        f |= static_cast<std::uint8_t>(nf << 4);
        t[c] = f;
    }
    return t;
}();

constexpr auto kToLower = [] {
    std::array<std::uint8_t, 256> t{};
    for (int c = 0; c < 256; ++c) {
        t[c] = static_cast<std::uint8_t>((c >= 'A' && c <= 'Z') ? (c + 32) : c);
    }
    return t;
}();

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
struct Avx512Engine;
#endif

// ---------------------------------------------------------------------------
// Adaptive probability per context: 22-bit probability + 10-bit hit count.
// The update rate is 1/(n+1.5) until the count reaches `limit`.
// Hashed bit-history maps optionally halve mature confidence after a confidently
// wrong observation. Other models retain the original stationary update.
class StateMap {
public:
    StateMap(std::size_t contexts, std::uint32_t limit) : t_(contexts, (1U << 31)), limit_(limit) {}

    int p(std::size_t cx) {
        cx_ = cx;
        return static_cast<int>(t_[cx] >> 16);
    }

    void update(int y, bool adaptive = false) {
        std::uint32_t& e = t_[cx_];
        std::uint32_t n = e & 1023;
        if (adaptive && n > 31 &&
            ((y && e < (1U << 30)) || (!y && e > (3U << 30)))) n >>= 1;
        const std::int64_t p22 = e >> 10;
        const std::int64_t target = y ? (1 << 22) - 1 : 0;
        const std::int64_t next = p22 + (((target - p22) * tables().reciprocal[n]) >> 16);
        e = (static_cast<std::uint32_t>(next) << 10) | (n < limit_ ? n + 1 : n);
    }

    std::size_t allocation_bytes() const { return t_.capacity() * sizeof(t_[0]); }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    std::vector<std::uint32_t> t_;
    std::uint32_t limit_;
    std::size_t cx_ = 0;
};

// Bit history: a nonstationary (n0, n1) pair in one byte. Each count is a
// 4-bit bucket; buckets 0-8 are exact and higher buckets are log-spaced
// (10, 12, 16, 24, 32, 48, 64) and advanced with probability 1/width from a
// deterministic generator, so long-deterministic contexts stay separable from
// merely frequent ones. Observing a bit roughly halves the opposite count.
constexpr std::array<std::uint8_t, 16> kHalvedBucket = {0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 11, 12, 13};
constexpr std::array<std::uint8_t, 16> kBucketStepMask = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 3, 7, 7, 15, 15, 0};

// Low byte: state after a successful grow. High byte: RNG mask, zero
// when growth is unconditional (or the selected bucket is saturated).
constexpr auto kStateTransitions = [] {
    std::array<std::uint16_t, 512> result{};
    for (int y = 0; y < 2; ++y) {
        for (int s = 0; s < 256; ++s) {
            const int bucket = y ? s & 15 : s >> 4;
            const int grown = std::min(bucket + 1, 15);
            const int next = y ? (kHalvedBucket[s >> 4] << 4) | grown : (grown << 4) | kHalvedBucket[s & 15];
            result[y * 256 + s] = static_cast<std::uint16_t>(next | (kBucketStepMask[bucket] << 8));
        }
    }
    return result;
}();

inline std::uint8_t next_state(std::uint8_t s, int y, std::uint32_t& rng) {
    const auto transition = kStateTransitions[y * 256 + s];
    const std::uint32_t mask = transition >> 8;
    int next = transition & 255;
    if (mask != 0) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        if ((rng & mask) != 0) next -= y ? 1 : 16;
    }
    return static_cast<std::uint8_t>(next);
}

// ---------------------------------------------------------------------------
// Gated linear mixer in the stretch domain with selectable weight sets.
// Weights are 16.16 fixed point; `rate` scales the error step, and updates are
// skipped when |error| < `gate` so the flood of near-certain bits on redundant
// data does not drag well-trained weights around.
class Mixer {
public:
    Mixer(int inputs, int sets, int rate, int gate, int init_weight, bool use_i16 = false)
        : n_(inputs), rate_(rate), gate_(gate), wide_(!use_i16) {
        if (use_i16) {
            w16_.assign(static_cast<std::size_t>(inputs) * sets, static_cast<std::int16_t>(init_weight));
        } else {
            w_.assign(static_cast<std::size_t>(inputs) * sets, init_weight);
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
        avx2_ = inputs >= 8 && __builtin_cpu_supports("avx2");
#endif
    }

    __attribute__((noinline))
    void promote_to_i32() {
        if (wide_) return;
        w_.resize(w16_.size());
        for (std::size_t i = 0; i < w16_.size(); ++i) w_[i] = w16_[i];
        std::vector<std::int16_t, AlignedAllocator<std::int16_t, 64>>().swap(w16_);
        wide_ = true;
    }

    int mix(const int* x, int set) {
        std::int64_t dot = 0;
        const std::size_t base = static_cast<std::size_t>(set) * n_;
        if (!wide_) {
            const std::int16_t* wp = w16_.data() + base;
            for (int i = 0; i < n_; ++i) dot += static_cast<std::int64_t>(x[i]) * wp[i];
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (avx2_) dot = dot_avx2(x, w_.data() + base, n_);
            else
#endif
            for (int i = 0; i < n_; ++i) dot += static_cast<std::int64_t>(x[i]) * w_[base + i];
        }
        return finish(x, set, dot);
    }

    // Completes mix() from a precomputed dot product.
    int finish(const int* x, int set, std::int64_t dot) {
        x_ = x;
        base_ = static_cast<std::size_t>(set) * n_;
        const int out = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
        pr_ = squash(out);
        return out;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    bool avx2() const { return avx2_; }

    // Five equally wide mixers dotted against one input vector in a single pass
    // over x. Requires avx2() on every mixer and width % 8 == 0.
    __attribute__((target("avx2")))
    static void mix5(Mixer* const* m, const int* x, const int* sets, int* out) {
        const int n = m[0]->n_;
        if (!m[0]->wide_ && !m[1]->wide_ && !m[2]->wide_ && !m[3]->wide_ && !m[4]->wide_) {
            const std::int16_t* w[5];
            for (int k = 0; k < 5; ++k) w[k] = m[k]->w16_.data() + static_cast<std::size_t>(sets[k]) * n;
            __m256i sum[5];
            for (int k = 0; k < 5; ++k) sum[k] = _mm256_setzero_si256();
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 8));
                const __m256i a16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0xd8);
                for (int k = 0; k < 5; ++k) {
                    const __m256i b16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[k] + i));
                    sum[k] = _mm256_add_epi32(sum[k], _mm256_madd_epi16(a16, b16));
                }
            }
            for (int k = 0; k < 5; ++k) {
                const __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum[k]));
                const __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum[k], 1));
                const __m256i s = _mm256_add_epi64(lo, hi);
                __m128i halves = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                halves = _mm_add_epi64(halves, _mm_srli_si128(halves, 8));
                std::int64_t dot = _mm_cvtsi128_si64(halves);
                for (int j = i; j < n; ++j) dot += static_cast<std::int64_t>(x[j]) * w[k][j];
                out[k] = m[k]->finish(x, sets[k], dot);
            }
            return;
        }
        for (int k = 0; k < 5; ++k) out[k] = m[k]->mix(x, sets[k]);
    }
#endif

    void update(int y) {
        if (x_ == nullptr) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - pr_;
        if (err < gate_ && err > -gate_) return;
        update_with_err(static_cast<std::int32_t>(err));
    }

    void update_with_err(std::int32_t err) {
        if (x_ == nullptr) return;
        const std::int64_t step = static_cast<std::int64_t>(err) * rate_;
        if (!wide_) {
            std::int16_t* wp = w16_.data() + base_;
            for (int i = 0; i < n_; ++i) {
                const std::int32_t nw = static_cast<std::int32_t>(wp[i]) +
                    static_cast<std::int32_t>((static_cast<std::int64_t>(x_[i]) * step) >> 22);
                if (nw < -32768 || nw > 32767) [[unlikely]] {
                    promote_to_i32();
                    for (int j = i; j < n_; ++j) {
                        w_[base_ + j] += static_cast<std::int32_t>((static_cast<std::int64_t>(x_[j]) * step) >> 22);
                    }
                    return;
                }
                wp[i] = static_cast<std::int16_t>(nw);
            }
            return;
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2_) {
            update_avx2(x_, w_.data() + base_, n_, static_cast<std::int32_t>(step));
            return;
        }
#endif
        for (int i = 0; i < n_; ++i) {
            w_[base_ + i] += static_cast<std::int32_t>((static_cast<std::int64_t>(x_[i]) * step) >> 22);
        }
    }

    // Sets input `i`'s weight in every weight set (non-uniform initialization).
    void set_input_weight(int i, int weight) {
        if (!wide_) {
            for (std::size_t base = 0; base < w16_.size(); base += static_cast<std::size_t>(n_))
                w16_[base + static_cast<std::size_t>(i)] = static_cast<std::int16_t>(weight);
        } else {
            for (std::size_t base = 0; base < w_.size(); base += static_cast<std::size_t>(n_))
                w_[base + static_cast<std::size_t>(i)] = weight;
        }
    }

    void rebind(const int* x) { x_ = x; }
    int pr() const { return pr_; }
    void prefetch(int set) const {
        if (!wide_) {
            const char* p = reinterpret_cast<const char*>(w16_.data() + static_cast<std::size_t>(set) * n_);
            for (int off = 0; off < n_ * 2; off += 64) __builtin_prefetch(p + off, 1, 3);
        } else {
            const char* p = reinterpret_cast<const char*>(w_.data() + static_cast<std::size_t>(set) * n_);
            for (int off = 0; off < n_ * 4; off += 64) __builtin_prefetch(p + off, 1, 3);
        }
    }
    std::size_t allocation_bytes() const {
        return w16_.capacity() * sizeof(w16_[0]) + w_.capacity() * sizeof(w_[0]);
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    bool avx2_ = false;

    __attribute__((target("avx2")))
    static std::int64_t dot_avx2(const int* x, const std::int32_t* w, int n) {
        __m256i sum = _mm256_setzero_si256();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            sum = _mm256_add_epi64(sum, _mm256_mul_epi32(a, b));
            sum = _mm256_add_epi64(sum, _mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)));
        }
        __m128i halves = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        halves = _mm_add_epi64(halves, _mm_srli_si128(halves, 8));
        std::int64_t dot = _mm_cvtsi128_si64(halves);
        for (; i < n; ++i) dot += static_cast<std::int64_t>(x[i]) * w[i];
        return dot;
    }

    __attribute__((target("avx2")))
    static void update_avx2(const int* x, std::int32_t* w, int n, std::int32_t step) {
        const __m256i scale = _mm256_set1_epi32(step);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i even = _mm256_srli_epi64(_mm256_mul_epi32(a, scale), 22);
            const __m256i odd = _mm256_srli_epi64(_mm256_mul_epi32(_mm256_srli_epi64(a, 32), scale), 22);
            const __m256i delta = _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xaa);
            const __m256i old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(w + i), _mm256_add_epi32(old, delta));
        }
        for (; i < n; ++i) w[i] += static_cast<std::int32_t>((static_cast<std::int64_t>(x[i]) * step) >> 22);
    }
#endif
    int n_;
    std::int64_t rate_;
    std::int64_t gate_;
    bool wide_ = true;
    std::vector<std::int16_t, AlignedAllocator<std::int16_t, 64>> w16_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> w_;
    const int* x_ = nullptr;
    std::size_t base_ = 0;
    int pr_ = 32768;
};

// Count-adaptive secondary estimation. Each knot packs a 22-bit probability
// and a 10-bit count, starting at six observations and saturating at 255.
// Interpolate two knots, but train only the nearer one.
class Apm {
public:
    explicit Apm(std::size_t contexts) : t_(contexts * 33) {
        if (contexts == 0) return;
        for (int j = 0; j < 33; ++j) t_[j] = (static_cast<std::uint32_t>(squash(j * 192 - 3072)) << 16) | 6;
        std::size_t filled = 1;
        while (filled < contexts) {
            const std::size_t chunk = std::min(filled, contexts - filled);
            std::memcpy(t_.data() + filled * 33, t_.data(), chunk * 33 * sizeof(std::uint32_t));
            filled += chunk;
        }
    }

    int p(int lo, int w, std::size_t cx) {
        const std::size_t base = cx * 33 + lo;
        idx_ = base + (w >= 96);
        // Each 22-bit knot is at most 2^22-1, so their weighted sum is
        // below 192 * 2^22 < 2^30. Keep interpolation/division 32-bit;
        // floor(floor(mixed / 192) / 64) is exactly floor(mixed / 12288).
        const std::uint32_t mixed = (t_[base] >> 10) * (192 - w) +
            (t_[base + 1] >> 10) * w;
        return std::clamp(static_cast<int>(mixed / 12288U), 1, 65535);
    }

    void update(int y) {
        std::uint32_t& cell = t_[idx_];
        const std::uint32_t count = cell & 1023;
        const std::int64_t probability = cell >> 10;
        const std::int64_t target = y ? (1 << 22) - 1 : 0;
        const std::int64_t next = probability +
            (((target - probability) * tables().apm_reciprocal[count]) >> 30);
        cell = (static_cast<std::uint32_t>(next) << 10) | std::min(count + 1, 255U);
    }

    std::size_t allocation_bytes() const { return t_.capacity() * sizeof(t_[0]); }

    void prefetch(std::size_t cx) const {
        const char* p = reinterpret_cast<const char*>(t_.data() + cx * 33);
        __builtin_prefetch(p, 1, 3);
        __builtin_prefetch(p + 64, 1, 3);
        __builtin_prefetch(p + 128, 1, 3);
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    std::vector<std::uint32_t> t_;
    std::size_t idx_ = 0;
};

// Refine every 16-bit probability bin separately for each bit position.
// Retain two 32-bit counts per bin and export a smoothed 31-bit probability,
// allowing repeated near-certain predictions to cross the 16-bit floor.
// Compact delta representation: 1 byte per bin (512 KiB total = 64 KiB/bitpos)
// stores (d_zeros << 4) | d_ones relative to ((65536 - p) >> 1, p >> 1) for
// d_zeros, d_ones in [0, 14]. Sentinel 0xff spills individual hot bins to a
// flat open-addressed 64-bit overflow table with exact 32-bit count semantics.
class PostRefiner {
public:
    PostRefiner() : pack_(8 * 65536, 0) {}

    void set_index(int probability16, int bit_position) {
        idx_ = static_cast<std::size_t>(bit_position) * 65536 + static_cast<std::size_t>(probability16);
    }

    static inline int compute_p31(std::uint64_t zeros, std::uint64_t ones) {
        const std::uint64_t num = (2 * ones + 1) << 30;
        const std::uint64_t den = zeros + ones + 1;
        std::uint64_t probability31;
#if !defined(__FAST_MATH__)
        if (den <= 0xffffffffULL) [[likely]] {
            std::uint64_t q = static_cast<std::uint64_t>(static_cast<double>(num) / static_cast<double>(den));
            q -= (q * den > num);
            probability31 = q;
        } else {
            probability31 = num / den;
        }
#else
        probability31 = num / den;
#endif
        return static_cast<int>(std::clamp<std::uint64_t>(probability31, 1, 0x7fffffffU));
    }

    static inline int compute_untouched_p31(std::uint32_t p16) {
        // zeros = (65536 - p16) >> 1, ones = p16 >> 1.
        // Odd p16:  num = p16 << 30, den = 32768 -> q = p16 << 15 (exact in [32768, 0x7fff8000]).
        // Even p16: num = (p16 + 1) << 30, den = 32769 -> constant-divisor multiply-shift.
        if (p16 & 1U) return static_cast<int>(p16 << 15);
        return static_cast<int>((static_cast<std::uint64_t>(p16 + 1U) << 30) / 32769ULL);
    }

    __attribute__((noinline))
    std::uint64_t ov_get(std::uint32_t key) const {
        std::size_t h = (static_cast<std::size_t>(key) * 2654435761U) & ov_mask_;
        for (;;) {
            if (ov_keys_[h] == key) return ov_vals_[h];
            h = (h + 1) & ov_mask_;
        }
    }

    __attribute__((noinline))
    void ov_insert(std::uint32_t key, std::uint64_t val) {
        if (ov_keys_.empty()) {
            ov_keys_.assign(2048, 0xffffffffU);
            ov_vals_.assign(2048, 0);
            ov_mask_ = 2047;
        } else if ((ov_count_ + 1) * 2 > ov_keys_.size()) {
            const std::size_t new_cap = ov_keys_.size() * 2;
            const std::size_t new_mask = new_cap - 1;
            std::vector<std::uint32_t> nk(new_cap, 0xffffffffU);
            std::vector<std::uint64_t> nv(new_cap, 0);
            for (std::size_t i = 0; i < ov_keys_.size(); ++i) {
                if (ov_keys_[i] != 0xffffffffU) {
                    std::size_t h = (static_cast<std::size_t>(ov_keys_[i]) * 2654435761U) & new_mask;
                    while (nk[h] != 0xffffffffU) h = (h + 1) & new_mask;
                    nk[h] = ov_keys_[i];
                    nv[h] = ov_vals_[i];
                }
            }
            ov_keys_.swap(nk);
            ov_vals_.swap(nv);
            ov_mask_ = new_mask;
        }
        std::size_t h = (static_cast<std::size_t>(key) * 2654435761U) & ov_mask_;
        while (ov_keys_[h] != 0xffffffffU) h = (h + 1) & ov_mask_;
        ov_keys_[h] = key;
        ov_vals_[h] = val;
        ++ov_count_;
    }

    __attribute__((noinline))
    void ov_update_existing(std::uint32_t key, int y) {
        std::size_t h = (static_cast<std::size_t>(key) * 2654435761U) & ov_mask_;
        while (ov_keys_[h] != key) h = (h + 1) & ov_mask_;
        std::uint64_t zeros = ov_vals_[h] >> 32;
        std::uint64_t ones = ov_vals_[h] & 0xffffffffU;
        if (y) ++ones;
        else ++zeros;
        if (zeros > 0xffffffffU || ones > 0xffffffffU) [[unlikely]] {
            zeros >>= 1;
            ones >>= 1;
        }
        ov_vals_[h] = (zeros << 32) | ones;
    }

    __attribute__((noinline))
    void promote_bin(std::size_t idx, std::uint8_t v, int y) {
        const std::uint32_t p16 = static_cast<std::uint32_t>(idx & 0xffffU);
        const std::uint64_t zeros = ((65536U - p16) >> 1) + (v >> 4) + (y ? 0U : 1U);
        const std::uint64_t ones = (p16 >> 1) + (v & 15U) + (y ? 1U : 0U);
        ov_insert(static_cast<std::uint32_t>(idx), (zeros << 32) | ones);
        pack_[idx] = 0xffU;
    }

    int p_current() const {
        const std::uint8_t v = pack_[idx_];
        const std::uint32_t p16 = static_cast<std::uint32_t>(idx_ & 0xffffU);
        if (v != 0xffU) [[likely]] {
            const std::uint32_t ones = (p16 >> 1) + (v & 15U);
            const std::uint32_t d_idx = 1U - (p16 & 1U) + (v >> 4) + (v & 15U);
            return static_cast<int>((static_cast<std::uint64_t>(2U * ones + 1U) * tables().post_recip[d_idx]) >> 32);
        }
        const std::uint64_t cell = ov_get(static_cast<std::uint32_t>(idx_));
        return compute_p31(cell >> 32, cell & 0xffffffffU);
    }

    int p(int probability16, int bit_position) {
        set_index(probability16, bit_position);
        return p_current();
    }

    void update(int y) {
        const std::uint8_t v = pack_[idx_];
        if (v != 0xffU) [[likely]] {
            if (y) {
                if ((v & 15U) < 14U) [[likely]] {
                    pack_[idx_] = static_cast<std::uint8_t>(v + 1U);
                    return;
                }
            } else {
                if (v < 0xe0U) [[likely]] {
                    pack_[idx_] = static_cast<std::uint8_t>(v + 16U);
                    return;
                }
            }
            promote_bin(idx_, v, y);
            return;
        }
        ov_update_existing(static_cast<std::uint32_t>(idx_), y);
    }

    std::size_t allocation_bytes() const {
        return pack_.capacity() * sizeof(pack_[0]) +
               ov_keys_.capacity() * sizeof(ov_keys_[0]) +
               ov_vals_.capacity() * sizeof(ov_vals_[0]);
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    std::vector<std::uint8_t> pack_;
    std::vector<std::uint32_t> ov_keys_;
    std::vector<std::uint64_t> ov_vals_;
    std::size_t ov_mask_ = 0;
    std::size_t ov_count_ = 0;
    std::size_t idx_ = 0;
};

// ---------------------------------------------------------------------------
// Hashed nibble-bucket table: each slot holds a check byte and 15 bit histories
// (one per node of a nibble's binary tree). Two-way set associative.
// Pairs are 32-byte aligned so ways i and (i^1) ALWAYS share one 64-byte cache line.
class HashTable {
public:
    struct alignas(32) SlotPair {
        std::array<std::uint8_t, 16> ways[2]{};
    };

    explicit HashTable(int bits) : bits_(bits), pairs_(std::size_t{1} << (bits - 1)) {}

    void prefetch(std::uint64_t hash) const {
        const std::size_t i = static_cast<std::size_t>(hash >> (64 - bits_));
        __builtin_prefetch(&pairs_[i >> 1], 1, 1);
    }

    std::uint8_t* lookup(std::uint64_t hash) {
        const std::size_t i0 = static_cast<std::size_t>(hash >> (64 - bits_));
        auto& pair = pairs_[i0 >> 1];
        auto& s0 = pair.ways[i0 & 1];
        auto& s1 = pair.ways[(i0 & 1) ^ 1];
        const auto check = static_cast<std::uint8_t>((hash >> 8) | 1);
        if (s0[0] == check) return s0.data();
        if (s1[0] == check) return s1.data();
        const int p0 = (s0[1] >> 4) + (s0[1] & 15);
        const int p1 = (s1[1] >> 4) + (s1[1] & 15);
        auto& victim = p0 <= p1 ? s0 : s1;
        victim.fill(0);
        victim[0] = check;
        return victim.data();
    }

    std::uint8_t* relocate(const HashTable& source, const std::uint8_t* ptr) {
        const auto offset = reinterpret_cast<std::uintptr_t>(ptr) -
                            reinterpret_cast<std::uintptr_t>(source.pairs_.data());
        return reinterpret_cast<std::uint8_t*>(pairs_.data()) + offset;
    }
    std::size_t allocation_bytes() const { return pairs_.capacity() * sizeof(pairs_[0]); }
    const void* base_address() const { return pairs_.data(); }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    int bits_;
    std::vector<SlotPair> pairs_;
};

// ---------------------------------------------------------------------------
// Match model: predicts the byte following the most recent occurrence of the
// current context; `min_len` selects how much context a candidate needs.
// A mismatch does not drop the candidate: both sides advance (a substitution),
// confidence decays, and the candidate is dropped only after repeated misses
// or when the hash finds a longer verified match. Versioned data is mostly
// small substitutions, so this resumes prediction right after an edit.
class MatchModel {
public:
    MatchModel(int bits, int min_len, int max_misses)
        : bits_(bits), min_len_(min_len), max_misses_(max_misses),
          table_((std::size_t{1} << bits) * kWays, 0), sm_(4 * 32 * 8 * 2, 1023) {}

    std::size_t bucket_for_hash(std::uint64_t h) const {
        return static_cast<std::size_t>(mix64(h) >> (64 - bits_)) * kWays;
    }

    void prefetch_bucket(std::size_t bucket) const {
        __builtin_prefetch(table_.data() + bucket, 1, 1);
    }

    // Called at each byte boundary with the history so far (pos = bytes known)
    // and precomputed bucket (when pos >= min_len_).
    void update_byte_with_bucket(const std::uint8_t* buf, std::size_t pos, std::size_t bucket) {
        if (ptr_ != 0) {
            if (!miss_in_byte_ && buf[ptr_] == buf[pos - 1]) {
                if (len_ < 65535) ++len_;
                if (miss_distance_ < 127) ++miss_distance_;
                if (misses_ > 0 && len_ >= 16) misses_ = 0;
            } else {
                ++misses_;
                miss_distance_ = 0;
                len_ >>= 2;
            }
            if (misses_ > max_misses_) {
                ptr_ = 0;
                len_ = 0;
                misses_ = 0;
            } else {
                ++ptr_;
            }
        }
        miss_in_byte_ = false;
        if (pos >= static_cast<std::size_t>(min_len_)) {
            std::uint32_t* bptr = table_.data() + bucket;
            if (ptr_ == 0 || misses_ > 0 || len_ < static_cast<std::uint32_t>(min_len_)) {
                // Take the longest verified candidate; ties go to the most recent.
                std::uint32_t best_ptr = 0;
                std::uint32_t best_len = std::max<std::uint32_t>(
                    static_cast<std::uint32_t>(min_len_) - 1, ptr_ != 0 ? len_ : 0);
                for (int way = 0; way < kWays; ++way) {
                    const std::uint32_t candidate = bptr[way];
                    if (candidate == 0 || candidate >= pos || candidate == ptr_) continue;
                    const std::uint32_t limit = std::min(kMaxVerify, candidate);
                    if (limit <= best_len) continue;
                    if (buf[candidate - 1 - best_len] != buf[pos - 1 - best_len]) continue;
                    if (buf[candidate - 1] != buf[pos - 1]) continue;
                    std::uint32_t n = 0;
                    bool mismatched = false;
                    while (limit - n >= sizeof(std::uint64_t)) {
                        std::uint64_t a, b;
                        std::memcpy(&a, buf + candidate - n - sizeof(a), sizeof(a));
                        std::memcpy(&b, buf + pos - n - sizeof(b), sizeof(b));
                        if (a != b) {
                            if constexpr (std::endian::native == std::endian::little) {
                                n += static_cast<std::uint32_t>(std::countl_zero(a ^ b) >> 3);
                                mismatched = true;
                            }
                            break;
                        }
                        n += sizeof(a);
                    }
                    if (!mismatched) {
                        while (n < limit && buf[candidate - 1 - n] == buf[pos - 1 - n]) ++n;
                    }
                    if (n > best_len) {
                        best_len = n;
                        best_ptr = candidate;
                    }
                }
                if (best_ptr != 0) {
                    ptr_ = best_ptr;
                    len_ = best_len;
                    misses_ = 0;
                }
            }
            if (bptr[0] != pos) {
                bptr[3] = bptr[2];
                bptr[2] = bptr[1];
                bptr[1] = bptr[0];
                bptr[0] = static_cast<std::uint32_t>(pos);
            }
        }
        predicted_ = ptr_ != 0 ? buf[ptr_] : 0;
        length_bucket_ = length_bucket(len_);
        active_ = (ptr_ != 0);
        const int lbucket = length_bucket_;
        const int misses = std::min<int>(misses_, 3);
        active_set_ = misses ? 1 + std::min(lbucket, 14) : 16 + std::min(lbucket, 15);
        const int distance = std::min(7, static_cast<int>(std::bit_width(miss_distance_)));
        sm_base_ = static_cast<std::uint32_t>(((misses * 32 + lbucket) * 8 + distance) * 2);
        const int raw_mag = std::min(lbucket * 96, kStretchMax);
        stretch_pos_ = static_cast<std::int16_t>(raw_mag >> misses);
        stretch_neg_ = static_cast<std::int16_t>((-raw_mag) >> misses);
    }

    static int length_bucket(std::uint32_t len) {
        if (len < 16) return static_cast<int>(len);
        return std::min(31, 11 + static_cast<int>(std::bit_width(len)));
    }

    // Appends inputs; returns the expected bit (or -1 when no prediction).
    int predict(int c0, int bitpos, int* inputs, int& n) {
        expected_ = -1;
        if (ptr_ != 0 && !miss_in_byte_ && ((predicted_ + 256) >> (8 - bitpos)) == c0) expected_ = (predicted_ >> (7 - bitpos)) & 1;
        if (expected_ < 0) {
            inputs[n++] = 0;
            inputs[n++] = 0;
            set_ = 0;
            return -1;
        }
        const int bucket = length_bucket_;
        const int misses = std::min<int>(misses_, 3);
        set_ = misses ? 1 + std::min(bucket, 14) : 16 + std::min(bucket, 15);
        const int distance = std::min(7, static_cast<int>(std::bit_width(miss_distance_)));
        const int p = sm_.p(static_cast<std::size_t>(((misses * 32 + bucket) * 8 + distance) * 2 + expected_));
        inputs[n++] = stretch(p);
        inputs[n++] = ((expected_ ? 1 : -1) * std::min(bucket * 96, kStretchMax)) >> misses;
        return expected_;
    }

    void update_bit(int y) {
        if (expected_ >= 0) {
            sm_.update(y);
            if (y != expected_) miss_in_byte_ = true;
        }
    }

    // Mixer weight-set selector in [0, 32).
    int set() const { return set_; }
    int expected() const { return expected_; }
    int predicted() const { return predicted_; }
    // Only read already-decoded bytes; 65536 marks an unavailable two-byte forecast.
    int predicted_sequence(const std::uint8_t* buf, std::size_t pos) const {
        return ptr_ != 0 && static_cast<std::size_t>(ptr_) + 1 < pos ? (buf[ptr_] << 8) | buf[ptr_ + 1] : 65536;
    }

    std::size_t allocation_bytes() const {
        return table_.capacity() * sizeof(table_[0]) + sm_.allocation_bytes();
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    int bits_;
    int min_len_;
    std::uint32_t max_misses_;
    static constexpr int kWays = 4;
    static constexpr std::uint32_t kMaxVerify = 65535;
    std::vector<std::uint32_t> table_;
    StateMap sm_;
    std::uint32_t len_ = 0;
    std::uint32_t ptr_ = 0;
    std::uint32_t misses_ = 0;
    std::uint32_t miss_distance_ = 127;
    bool miss_in_byte_ = false;
    bool active_ = false;
    int predicted_ = 0;
    int length_bucket_ = 0;
    int expected_ = -1;
    int set_ = 0;
    int active_set_ = 0;
    std::uint32_t sm_base_ = 0;
    std::int16_t stretch_pos_ = 0;
    std::int16_t stretch_neg_ = 0;
};

// ---------------------------------------------------------------------------

// Clean-room run-collapsed category contexts. This experimental stream is not
// compatible with shipped HCM3; the existing byte histories remain unchanged.
constexpr int kCategoryContexts = 7;
constexpr int kOrders[] = {1, 2, 3, 4, 5, 6, 7, 8};
constexpr int kNumOrders = sizeof(kOrders) / sizeof(kOrders[0]);
// + word x2, column x2, indirect x2, sparse x2, nesting, indentation,
//   word trigram, case-folded order 4, line-leading token, char-class pattern, indirect order 3, number,
//   line token+word, indent+line token, JSON key+value prefix, expected sequence x2
//   order-0 bit history
// + seven automatically discovered contexts (slots 30-36, greedy selection order)
// + seven run-collapsed character-category contexts (slots 37-43)
// + word gap and previous-line token x word position (slots 44-45)
constexpr int kBaseHashed = kNumOrders + 29 + kCategoryContexts;
constexpr int kNumHashed = kBaseHashed + 2;
constexpr int kLanes = 48;
constexpr int kFirstDiscovered = kNumOrders + 22;
constexpr std::array<int, 7> kDiscoveredSeeds = {38, 43, 49, 67, 69, 34, 55};
constexpr int kPlanes = 3;  // linear p, deterministic stretch, run stretch
constexpr int kNumInputs = (kNumHashed * kPlanes + 1 + 4 * 2 + 2 + 1 + 15) / 16 * 16;  // zero-padded to 64B cache lines (160 int16)

// Experimental HCM3 refinement retains HCM3's tuned context/mixer parameters.
// This isolated predictor/coder is not compatible with shipped HCM3 streams.
constexpr int kMixRate = 32;         // first-layer step scale
constexpr int kMixGate = 896;        // first/middle-layer error gate (16-bit units)
constexpr int kMixInit = 4096;       // first-layer initial weight (16.16)
constexpr int kMiddleRate = 128;
constexpr int kMiddleInit = 8192;
constexpr int kTopRate = 64;
constexpr int kTopGate = 96;
constexpr int kLongMatchMin = 32;
constexpr int kShortMatchMin = 4;
constexpr int kMatchMaxMisses = 16;
// Final blend weights: mixer, SSE(c0), SSE(c1,c0), SSE(match), SSE(c2,c1,c0), SSE(expected byte).
constexpr std::array<int, 6> kBlend = {2, 1, 2, 3, 2, 2};
// The shared context table holds 2^(table_bits + 4) slots; match tables 2^table_bits buckets.
constexpr int kSharedTableExtraBits = 4;

// Precomputed order-hash constants for kOrders = {1..8} (mid=0, high=0).
constexpr auto kOrderConstXor = [] {
    std::array<std::uint64_t, kNumOrders> a{};
    for (int i = 0; i < kNumOrders; ++i) {
        const int order = kOrders[i];
        a[i] = mix64(static_cast<std::uint64_t>(order)) ^ mix64(0xA5A5A5A5ULL) ^ (static_cast<std::uint64_t>(order) << 58);
    }
    return a;
}();

constexpr std::uint64_t kDiscSeed0 = mix64(106);
constexpr std::uint64_t kDiscSeed1 = mix64(111);
constexpr std::uint64_t kDiscSeed2 = mix64(117);
constexpr std::uint64_t kDiscSeed3 = mix64(135);
constexpr std::uint64_t kDiscSeed4 = mix64(137);
constexpr std::uint64_t kDiscSeed5 = mix64(102);
constexpr std::uint64_t kDiscSeed6 = mix64(123);
constexpr std::array<std::uint64_t, kCategoryContexts> kCatSeeds = {
    mix64(200), mix64(201), mix64(202), mix64(203), mix64(204), mix64(205), mix64(206)
};
constexpr std::uint64_t kGapSeed = mix64(201);
constexpr std::uint64_t kLineWordSeed = mix64(207);
constexpr std::uint64_t kOrder0Hash = mix64(44ULL << 58);

// ---------------------------------------------------------------------------
// Gem #15: Pure-integer Parameter-Free Coin-Betting Online Mixer (COCOB-Backprop,
// Orabona & Pál NeurIPS 2016 / Orabona & Tommasi NeurIPS 2017) + Gem #9 Fixed-Share
// non-stationary horizon decay (Herbster & Warmuth 1998).
// Exploits cm3's static Lipschitz bound L = kStretchMax = 3071 in the stretch domain:
//   g_i     = (err * x_i) >> 16 in [-3071, 3071]
//   G_i     = cumulative |g_i|
//   Theta_i = cumulative g_i
//   R_i     = max(0, R_i + ((w_i - w0_i) * g_i >> r_shift))
//   w_i     = w0_i + (Theta_i * (W0 + R_i)) / (alpha_L + G_i)
// Zero floats, zero sqrt(), 100% deterministic across scalar and AVX-512.
class CocobMixer {
public:
    CocobMixer(int inputs, int sets, int init_weight, int w0_scale, int alpha_L, int decay_shift = 9, int r_shift = 12)
        : n_(inputs), stride_((inputs + 15) / 16 * 16), sets_(sets),
          w0_scale_(w0_scale), alpha_L_(alpha_L),
          decay_shift_(decay_shift), r_shift_(r_shift),
          w0_vec_(static_cast<std::size_t>(stride_), init_weight),
          w_(static_cast<std::size_t>(stride_) * sets, init_weight),
          theta_(static_cast<std::size_t>(stride_) * sets, 0),
          g_sum_(static_cast<std::size_t>(stride_) * sets, 0),
          reward_(static_cast<std::size_t>(stride_) * sets, 0) {}

    void set_prior_weight(int i, int weight) {
        w0_vec_[static_cast<std::size_t>(i)] = weight;
        for (int s = 0; s < sets_; ++s) {
            w_[static_cast<std::size_t>(s) * stride_ + static_cast<std::size_t>(i)] = weight;
        }
    }

    int mix(const std::int16_t* x16, int set) {
        x16_ = x16;
        base_ = static_cast<std::size_t>(set) * stride_;
        std::int64_t dot = 0;
        const std::int32_t* wp = w_.data() + base_;
        for (int i = 0; i < n_; ++i) {
            dot += static_cast<std::int64_t>(x16[i]) * wp[i];
        }
        return finish_dot(dot);
    }

    int mix_i32(const int* x, int set) {
        x32_ = x;
        base_ = static_cast<std::size_t>(set) * stride_;
        std::int64_t dot = 0;
        const std::int32_t* wp = w_.data() + base_;
        for (int i = 0; i < n_; ++i) {
            dot += static_cast<std::int64_t>(x[i]) * wp[i];
        }
        return finish_dot(dot);
    }

    int finish_dot(std::int64_t dot) {
        out_ = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
        pr_ = squash(out_);
        return out_;
    }

    void update_coord(int i, std::int32_t xi, std::int64_t err,
                      std::int32_t* __restrict__ wp, std::int32_t* __restrict__ tp,
                      std::uint32_t* __restrict__ gp, std::int32_t* __restrict__ rp,
                      const std::int32_t* __restrict__ w0p) {
        const std::int32_t gi = static_cast<std::int32_t>((err * xi) >> 16);
        if (gi == 0) return;
        const std::int32_t w0 = w0p[i];
        const std::int32_t dw = wp[i] - w0;
        std::int64_t r_new = static_cast<std::int64_t>(rp[i]) + ((static_cast<std::int64_t>(dw) * gi) >> r_shift_);
        if (r_new < 0) r_new = 0;
        if (r_new > (1 << 20)) r_new = (1 << 20);

        std::int32_t th = tp[i] + gi;
        std::uint32_t gs = gp[i] + static_cast<std::uint32_t>(gi < 0 ? -gi : gi);

        if (gs > 32768U) {
            th -= th >> decay_shift_;
            gs -= gs >> decay_shift_;
            r_new -= r_new >> (decay_shift_ + 1);
        }
        tp[i] = th;
        gp[i] = gs;
        rp[i] = static_cast<std::int32_t>(r_new);

        const std::int64_t wealth = static_cast<std::int64_t>(w0_scale_) + r_new;
        const std::int64_t denom = static_cast<std::int64_t>(alpha_L_) + gs;
        wp[i] = static_cast<std::int32_t>(w0 + (static_cast<std::int64_t>(th) * wealth) / denom);
    }

    void update(int y, int gate) {
        if (!x16_ && !x32_) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - pr_;
        if (err < gate && err > -gate) return;
        std::int32_t* __restrict__ wp = w_.data() + base_;
        std::int32_t* __restrict__ tp = theta_.data() + base_;
        std::uint32_t* __restrict__ gp = g_sum_.data() + base_;
        std::int32_t* __restrict__ rp = reward_.data() + base_;
        const std::int32_t* __restrict__ w0p = w0_vec_.data();
        if (x16_) {
            for (int i = 0; i < n_; ++i) {
                const std::int32_t xi = x16_[i];
                if (xi != 0) update_coord(i, xi, err, wp, tp, gp, rp, w0p);
            }
        } else {
            for (int i = 0; i < n_; ++i) {
                const std::int32_t xi = x32_[i];
                if (xi != 0) update_coord(i, xi, err, wp, tp, gp, rp, w0p);
            }
        }
    }

    void rebind16(const std::int16_t* x16) { if (x16_) x16_ = x16; }
    void rebind32(const int* x32) { if (x32_) x32_ = x32; }
    int pr() const { return pr_; }
    int out() const { return out_; }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    int n_;
    int stride_;
    int sets_;
    int w0_scale_;
    int alpha_L_;
    int decay_shift_;
    int r_shift_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> w0_vec_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> w_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> theta_;
    std::vector<std::uint32_t, AlignedAllocator<std::uint32_t, 64>> g_sum_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> reward_;
    const std::int16_t* x16_ = nullptr;
    const int* x32_ = nullptr;
    std::size_t base_ = 0;
    int pr_ = 32768;
    int out_ = 0;
};

// Gem #9: Fixed-Share (Herbster & Warmuth 1998) + COCOB Online Regime Combiner.
// Dynamically pools and redistributes expert weights across the mixer and APM stages
// so sudden regime switches recover immediately without waiting for cumulative G_i.
class FixedShareCombiner {
public:
    static constexpr int kExperts = 7;
    static constexpr int kSets = 64;

    FixedShareCombiner() {
        constexpr std::array<int, kExperts> kPrior = {9362, 4681, 9362, 14043, 9362, 9362, 9364};
        p0_ = kPrior;
        for (int s = 0; s < kSets; ++s) {
            for (int k = 0; k < kExperts; ++k) {
                w_[static_cast<std::size_t>(s * kExperts + k)] = kPrior[static_cast<std::size_t>(k)];
                theta_[static_cast<std::size_t>(s * kExperts + k)] = 0;
                g_sum_[static_cast<std::size_t>(s * kExperts + k)] = 0;
                reward_[static_cast<std::size_t>(s * kExperts + k)] = 0;
            }
        }
    }

    int combine(int set, const int* p16_experts) {
        set_ = set & (kSets - 1);
        const std::size_t base = static_cast<std::size_t>(set_) * kExperts;
        std::int64_t num = 0;
        std::int64_t den = 0;
        for (int k = 0; k < kExperts; ++k) {
            ex_[static_cast<std::size_t>(k)] = p16_experts[k];
            const std::int64_t wk = std::max<std::int32_t>(512, w_[base + static_cast<std::size_t>(k)]);
            num += wk * p16_experts[k];
            den += wk;
        }
        pr16_ = std::clamp(static_cast<int>((num + (den >> 1)) / den), 1, 65535);
        return pr16_;
    }

    void update(int y) {
        const std::size_t base = static_cast<std::size_t>(set_) * kExperts;
        const std::int64_t y16 = static_cast<std::int64_t>(y) << 16;
        const std::int64_t err = y16 - pr16_;
        if (err < 64 && err > -64) return;
        std::int64_t w_sum = 0;
        for (int k = 0; k < kExperts; ++k) {
            const auto ku = static_cast<std::size_t>(k);
            const std::int32_t diff = ex_[ku] - pr16_;
            const std::int32_t gk = static_cast<std::int32_t>((err * diff) >> 18);
            const std::int32_t dw = w_[base + ku] - p0_[ku];
            std::int64_t r_new = static_cast<std::int64_t>(reward_[base + ku]) + ((static_cast<std::int64_t>(dw) * gk) >> 11);
            if (r_new < 0) r_new = 0;
            if (r_new > (1 << 18)) r_new = (1 << 18);
            std::int32_t th = theta_[base + ku] + gk;
            std::uint32_t gs = g_sum_[base + ku] + static_cast<std::uint32_t>(gk < 0 ? -gk : gk);
            th -= th >> 8;
            gs -= gs >> 8;
            r_new -= r_new >> 9;
            theta_[base + ku] = th;
            g_sum_[base + ku] = gs;
            reward_[base + ku] = static_cast<std::int32_t>(r_new);

            const std::int64_t wealth = 6144 + r_new;
            const std::int64_t denom = 3071 + gs;
            std::int32_t nw = static_cast<std::int32_t>(p0_[ku] + (static_cast<std::int64_t>(th) * wealth) / denom);
            nw = std::clamp(nw, 512, 65536);
            w_[base + ku] = nw;
            w_sum += nw;
        }
        // Fixed-Share pool mixing across experts: w_k <- (1 - alpha) w_k + alpha * (w_sum / K)
        const std::int32_t pool = static_cast<std::int32_t>(w_sum / kExperts);
        for (int k = 0; k < kExperts; ++k) {
            const auto ku = static_cast<std::size_t>(k);
            w_[base + ku] += (pool - w_[base + ku]) >> 6;
        }
    }

private:
    std::array<int, kExperts> p0_{};
    std::array<int, kExperts> ex_{};
    std::array<std::int32_t, kSets * kExperts> w_{};
    std::array<std::int32_t, kSets * kExperts> theta_{};
    std::array<std::uint32_t, kSets * kExperts> g_sum_{};
    std::array<std::int32_t, kSets * kExperts> reward_{};
    int set_ = 0;
    int pr16_ = 32768;
};

struct CocobState {
    // 16-input specialist feature vector:
    //   [0..4]  = first_outputs_[0..4] (the 5 first-layer context mixer logits)
    //   [5]     = inputs16_[138] (order0 stretch)
    //   [6..13] = inputs16_[139..146] (long, short, medium, small match models)
    //   [14..15]= inputs16_[147..148] (emap stretch and linear)
    CocobMixer first_fast{16, 64, 0, 8192, 4 * kStretchMax, 9, 11};
    CocobMixer first_regime{16, 16, 0, 8192, 4 * kStretchMax, 8, 11};
    CocobMixer top_cocob{13, 16, 0, 8192, 4 * kStretchMax, 9, 11};
    FixedShareCombiner fs{};
    alignas(64) std::array<std::int16_t, 16> spec_in{};
    alignas(64) std::array<int, 16> top_in{};
    std::array<std::vector<std::uint16_t>, 5> row_visits{};
    std::array<int, 5> last_sets{};

    CocobState() {
        for (int i = 0; i < 5; ++i) {
            first_fast.set_prior_weight(i, 65536 / 6);
            first_regime.set_prior_weight(i, 65536 / 6);
            top_cocob.set_prior_weight(i, 65536 / 7);
        }
        first_fast.set_prior_weight(6, 4096);
        first_fast.set_prior_weight(8, 4096);
        first_regime.set_prior_weight(6, 6144);
        first_regime.set_prior_weight(8, 6144);
        top_cocob.set_prior_weight(10, 65536 / 7);
        top_cocob.set_prior_weight(11, 65536 / 7);
        row_visits[0].assign(64 * 3, 0);
        row_visits[1].assign(256, 0);
        row_visits[2].assign(256 * 8, 0);
        row_visits[3].assign(64 * 8, 0);
        row_visits[4].assign(16384, 0);
    }

    void fill_spec_in(const int* first_out, const std::int16_t* in16) {
        for (int k = 0; k < 5; ++k) spec_in[static_cast<std::size_t>(k)] = static_cast<std::int16_t>(first_out[k]);
        for (int k = 0; k < 11; ++k) spec_in[static_cast<std::size_t>(5 + k)] = in16[138 + k];
    }
};

// ---------------------------------------------------------------------------
// HCM5: Conic-Lifting Parameter-Free OCO Mixer (CBA+, Grand-Clément, Kwon &
// Orabona arXiv:2610.39531 Oct 2026) on the bounded weight box [-B, +B] around
// prior w0_i, lifted to R_+^2 via two non-negative regret accumulators (rp, rm):
//   gi     = (err * x_i) >> 16
//   dp     =  gi * (B - dw) / B,   dm = -gi * (B + dw) / B
//   rp     = max(0, rp + dp),      rm = max(0, rm + dm)
//   w_i    = w0_i + B * (rp - rm) / (rp + rm + C0)
// Naturally bounded in [w0_i - B, w0_i + B] by convexity of the lifted cone
// (zero L/G/wealth tracking, fast sign reversal on regime switches, pure int).
class CbaPlusMixer {
public:
    static constexpr std::int64_t kBound = 65536;
    static constexpr std::int64_t kMaxRegret = 1 << 24;

    CbaPlusMixer(int inputs, int sets, int init_weight, std::int64_t c0,
                 std::int64_t decay_thresh, int decay_shift = 9)
        : n_(inputs), stride_((inputs + 15) / 16 * 16), sets_(sets),
          c0_(c0), decay_thresh_(decay_thresh), decay_shift_(decay_shift),
          w0_vec_(static_cast<std::size_t>(stride_), init_weight),
          w_(static_cast<std::size_t>(stride_) * static_cast<std::size_t>(sets), init_weight),
          rp_(static_cast<std::size_t>(stride_) * static_cast<std::size_t>(sets), 0),
          rm_(static_cast<std::size_t>(stride_) * static_cast<std::size_t>(sets), 0) {}

    void set_prior_weight(int i, int weight) {
        w0_vec_[static_cast<std::size_t>(i)] = weight;
        for (int s = 0; s < sets_; ++s) {
            w_[static_cast<std::size_t>(s) * static_cast<std::size_t>(stride_) + static_cast<std::size_t>(i)] = weight;
        }
    }

    int mix(const std::int16_t* x16, int set) {
        x16_ = x16;
        x32_ = nullptr;
        base_ = static_cast<std::size_t>(set) * static_cast<std::size_t>(stride_);
        std::int64_t dot = 0;
        const std::int32_t* wp = w_.data() + base_;
        for (int i = 0; i < n_; ++i) {
            dot += static_cast<std::int64_t>(x16[i]) * wp[i];
        }
        return finish_dot(dot);
    }

    int mix_i32(const int* x, int set) {
        x32_ = x;
        x16_ = nullptr;
        base_ = static_cast<std::size_t>(set) * static_cast<std::size_t>(stride_);
        std::int64_t dot = 0;
        const std::int32_t* wp = w_.data() + base_;
        for (int i = 0; i < n_; ++i) {
            dot += static_cast<std::int64_t>(x[i]) * wp[i];
        }
        return finish_dot(dot);
    }

    int finish_dot(std::int64_t dot) {
        out_ = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
        pr_ = squash(out_);
        return out_;
    }

    void update_coord(int i, std::int32_t xi, std::int64_t err,
                      std::int32_t* __restrict__ wp, std::int32_t* __restrict__ rpp,
                      std::int32_t* __restrict__ rmp, const std::int32_t* __restrict__ w0p) {
        const std::int32_t gi = static_cast<std::int32_t>((err * xi) >> 16);
        if (gi == 0) return;
        const std::int32_t w0 = w0p[i];
        const std::int64_t dw = static_cast<std::int64_t>(wp[i]) - w0;
        const std::int64_t dp = (static_cast<std::int64_t>(gi) * (kBound - dw)) / kBound;
        const std::int64_t dm = (-static_cast<std::int64_t>(gi) * (kBound + dw)) / kBound;

        std::int64_t rp = static_cast<std::int64_t>(rpp[i]) + dp;
        std::int64_t rm = static_cast<std::int64_t>(rmp[i]) + dm;
        if (rp < 0) rp = 0;
        if (rm < 0) rm = 0;

        if (rp + rm > decay_thresh_) {
            rp -= rp >> decay_shift_;
            rm -= rm >> decay_shift_;
        }
        if (rp > kMaxRegret) rp = kMaxRegret;
        if (rm > kMaxRegret) rm = kMaxRegret;

        rpp[i] = static_cast<std::int32_t>(rp);
        rmp[i] = static_cast<std::int32_t>(rm);

        const std::int64_t num = (rp - rm) * kBound;
        const std::int64_t den = rp + rm + c0_;
        wp[i] = w0 + static_cast<std::int32_t>(num / den);
    }

    void update(int y, int gate) {
        if (!x16_ && !x32_) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - pr_;
        if (err < gate && err > -gate) return;
        std::int32_t* __restrict__ wp = w_.data() + base_;
        std::int32_t* __restrict__ rpp = rp_.data() + base_;
        std::int32_t* __restrict__ rmp = rm_.data() + base_;
        const std::int32_t* __restrict__ w0p = w0_vec_.data();
        if (x16_) {
            for (int i = 0; i < n_; ++i) {
                const std::int32_t xi = x16_[i];
                if (xi != 0) update_coord(i, xi, err, wp, rpp, rmp, w0p);
            }
        } else {
            for (int i = 0; i < n_; ++i) {
                const std::int32_t xi = x32_[i];
                if (xi != 0) update_coord(i, xi, err, wp, rpp, rmp, w0p);
            }
        }
    }

    void rebind16(const std::int16_t* x16) { if (x16_) x16_ = x16; }
    void rebind32(const int* x32) { if (x32_) x32_ = x32; }
    int pr() const { return pr_; }
    int out() const { return out_; }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    int n_;
    int stride_;
    int sets_;
    std::int64_t c0_;
    std::int64_t decay_thresh_;
    int decay_shift_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> w0_vec_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> w_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> rp_;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> rm_;
    const std::int16_t* x16_ = nullptr;
    const int* x32_ = nullptr;
    std::size_t base_ = 0;
    int pr_ = 32768;
    int out_ = 0;
};

// Multi-Rate Fixed-Share Meta-Combiner (Wang et al. arXiv:2609.20968 Sep 2026).
// Runs a 3-rate geometric bank of Fixed-Share expert combiners (alpha in
// {2^-4, 2^-7, 2^-10}) over the 7 probability experts and meta-combines the 3
// rate-specialists with exact integer 1-exp-concave Vovk/Bayes log-loss
// exponential weights (meta_w[m] <- meta_w[m] * p_m(y), normalized with floor).
class MultiRateFixedShareCombiner {
public:
    static constexpr int kExperts = 7;
    static constexpr int kRates = 3;
    static constexpr int kSets = 64;
    static constexpr std::int32_t kWeightScale = 65536;
    static constexpr std::int32_t kWeightFloor = 256;
    static constexpr std::array<int, kRates> kRateShifts = {4, 7, 10};
    static constexpr std::array<int, kRates> kEtaShifts = {2, 3, 4};
    static constexpr std::array<std::int32_t, kExperts> kPrior = {
        9362, 4681, 9362, 14043, 9362, 9362, 9364
    };

    MultiRateFixedShareCombiner() {
        for (int s = 0; s < kSets; ++s) {
            for (int m = 0; m < kRates; ++m) {
                const std::size_t base = (static_cast<std::size_t>(s) * kRates + static_cast<std::size_t>(m)) * kExperts;
                for (int k = 0; k < kExperts; ++k) {
                    w_[base + static_cast<std::size_t>(k)] = kPrior[static_cast<std::size_t>(k)];
                }
            }
        }
        meta_w_ = {21845, 21846, 21845};
    }

    int combine(int set, const int* p16_experts) {
        set_ = set & (kSets - 1);
        for (int k = 0; k < kExperts; ++k) {
            ex_[static_cast<std::size_t>(k)] = p16_experts[k];
        }
        std::int64_t meta_num = 0;
        std::int64_t meta_den = 0;
        for (int m = 0; m < kRates; ++m) {
            const auto mu = static_cast<std::size_t>(m);
            const std::size_t base = (static_cast<std::size_t>(set_) * kRates + mu) * kExperts;
            std::int64_t num = 0;
            std::int64_t den = 0;
            for (int k = 0; k < kExperts; ++k) {
                const std::int64_t wk = w_[base + static_cast<std::size_t>(k)];
                num += wk * p16_experts[k];
                den += wk;
            }
            const int pm = std::clamp(static_cast<int>((num + (den >> 1)) / den), 1, 65535);
            bank_pr_[mu] = pm;
            const std::int64_t mw = meta_w_[mu];
            meta_num += mw * pm;
            meta_den += mw;
        }
        pr16_ = std::clamp(static_cast<int>((meta_num + (meta_den >> 1)) / meta_den), 1, 65535);
        return pr16_;
    }

    void update(int y) {
        // 1. Exact integer 1-exp-concave Vovk/Bayes log-loss meta-update over the 3 rate banks:
        //    meta_w[m] <- meta_w[m] * p_m(y) / Z, with small fixed-share mix and floor >= 256.
        {
            std::array<std::uint64_t, kRates> unnorm{};
            std::uint64_t sum = 0;
            for (int m = 0; m < kRates; ++m) {
                const auto mu = static_cast<std::size_t>(m);
                const std::uint64_t pm_y = static_cast<std::uint64_t>(y ? bank_pr_[mu] : (65536 - bank_pr_[mu]));
                const std::uint64_t prod = static_cast<std::uint64_t>(meta_w_[mu]) * pm_y;
                unnorm[mu] = prod;
                sum += prod;
            }
            if (sum > 0) {
                constexpr std::int32_t kMetaUniform = kWeightScale / kRates;
                std::int32_t new_sum = 0;
                for (int m = 0; m < kRates; ++m) {
                    const auto mu = static_cast<std::size_t>(m);
                    std::int32_t nw = static_cast<std::int32_t>(
                        (unnorm[mu] * static_cast<std::uint64_t>(kWeightScale) + (sum >> 1)) / sum);
                    nw += (kMetaUniform - nw) >> 7;
                    if (nw < kWeightFloor) nw = kWeightFloor;
                    meta_w_[mu] = nw;
                    new_sum += nw;
                }
                if (new_sum > 0 && new_sum != kWeightScale) {
                    for (int m = 0; m < kRates; ++m) {
                        const auto mu = static_cast<std::size_t>(m);
                        meta_w_[mu] = std::max<std::int32_t>(
                            kWeightFloor,
                            static_cast<std::int32_t>(
                                (static_cast<std::int64_t>(meta_w_[mu]) * kWeightScale + (new_sum >> 1)) / new_sum));
                    }
                }
            }
        }

        // 2. Per-rate-bank online log-loss exponentiated-gradient update + Fixed-Share pooling:
        for (int m = 0; m < kRates; ++m) {
            const auto mu = static_cast<std::size_t>(m);
            const std::size_t base = (static_cast<std::size_t>(set_) * kRates + mu) * kExperts;
            const int rate_shift = kRateShifts[mu];
            const std::uint64_t eta_keep = (std::uint64_t{1} << kEtaShifts[mu]) - 1U;
            const std::uint64_t pm_y = static_cast<std::uint64_t>(y ? bank_pr_[mu] : (65536 - bank_pr_[mu]));
            std::array<std::uint64_t, kExperts> unnorm{};
            std::uint64_t sum = 0;
            for (int k = 0; k < kExperts; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                const std::uint64_t pk_y = static_cast<std::uint64_t>(y ? ex_[ku] : (65536 - ex_[ku]));
                const std::uint64_t prod = static_cast<std::uint64_t>(w_[base + ku]) * (eta_keep * pm_y + pk_y);
                unnorm[ku] = prod;
                sum += prod;
            }
            if (sum == 0) continue;
            for (int k = 0; k < kExperts; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                std::int32_t nw = static_cast<std::int32_t>(
                    (unnorm[ku] * static_cast<std::uint64_t>(kWeightScale) + (sum >> 1)) / sum);
                nw += (kPrior[ku] - nw) >> rate_shift;
                if (nw < kWeightFloor) nw = kWeightFloor;
                w_[base + ku] = nw;
            }
        }
    }

private:
    std::array<int, kExperts> ex_{};
    std::array<int, kRates> bank_pr_{};
    std::array<std::int32_t, kRates> meta_w_{};
    std::array<std::int32_t, kSets * kRates * kExperts> w_{};
    int set_ = 0;
    int pr16_ = 32768;
};

struct CbaState {
    CbaPlusMixer first_fast{16, 64, 0, 65536, 131072, 9};
    CbaPlusMixer first_regime{16, 16, 0, 49152, 98304, 8};
    CbaPlusMixer top_cba{13, 16, 0, 65536, 131072, 9};
    MultiRateFixedShareCombiner fs{};
    alignas(64) std::array<std::int16_t, 16> spec_in{};
    alignas(64) std::array<int, 16> top_in{};
    std::array<std::vector<std::uint16_t>, 5> row_visits{};
    std::array<int, 5> last_sets{};

    CbaState() {
        for (int i = 0; i < 5; ++i) {
            first_fast.set_prior_weight(i, 65536 / 6);
            first_regime.set_prior_weight(i, 65536 / 6);
            top_cba.set_prior_weight(i, 65536 / 7);
        }
        first_fast.set_prior_weight(6, 4096);
        first_fast.set_prior_weight(8, 4096);
        first_regime.set_prior_weight(6, 6144);
        first_regime.set_prior_weight(8, 6144);
        top_cba.set_prior_weight(10, 65536 / 7);
        top_cba.set_prior_weight(11, 65536 / 7);
        row_visits[0].assign(64 * 3, 0);
        row_visits[1].assign(256, 0);
        row_visits[2].assign(256 * 8, 0);
        row_visits[3].assign(64 * 8, 0);
        row_visits[4].assign(16384, 0);
    }

    void fill_spec_in(const int* first_out, const std::int16_t* in16) {
        for (int k = 0; k < 5; ++k) spec_in[static_cast<std::size_t>(k)] = static_cast<std::int16_t>(first_out[k]);
        for (int k = 0; k < 11; ++k) spec_in[static_cast<std::size_t>(5 + k)] = in16[138 + k];
    }
};

enum class MixerMode : std::uint8_t {
    Standard = 0,
    Cocob = 1,
    Cba = 2,
};

class Predictor {
public:
    explicit Predictor(int table_bits, MixerMode mode = MixerMode::Standard)
        : table_(table_bits + kSharedTableExtraBits),
          order0_(256 * 256, 1023),
          long_match_(table_bits, kLongMatchMin, kMatchMaxMisses),
          short_match_(table_bits, kShortMatchMin, kMatchMaxMisses),
          medium_match_(table_bits, 16, kMatchMaxMisses),
          small_match_(table_bits, 8, kMatchMaxMisses),
          mix_match_(kNumInputs, 64 * 3, kMixRate, kMixGate, kMixInit, true),
          mix_c0_(kNumInputs, 256, kMixRate, kMixGate, kMixInit, true),
          mix_c1_(kNumInputs, 256 * 8, kMixRate, kMixGate, kMixInit, true),
          mix_class_(kNumInputs, 64 * 8, kMixRate, kMixGate, kMixInit, true),
          mix_extra_(kNumInputs, 16384, kMixRate, kMixGate, kMixInit, true),
          middle_{
              Mixer(8, 64 * 3, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(8, 256, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(8, 256 * 8, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(8, 64 * 8, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(8, 16384, kMiddleRate, kTopGate, kMiddleInit),
          },
          top_(16, 1, kTopRate, kTopGate, 0),
          emap_(256 * 8 * 256, 1023),
          apm_c0_(256),
          apm_c1_(65536),
          apm_match_(64 * 3 * 256),
          apm_c2_(65536),
          apm_byte_(257 * 256) {
        for (int i = 0; i < kNumHashed; ++i) {
            slots_[i] = nullptr;
        }
        run_bits_ = table_bits + kSharedTableExtraBits;
        runs_.assign(std::size_t{1} << run_bits_, 0);
        // The top layer starts by passing middle outputs through; skip terms start at zero.
        for (int i = 0; i < 5; ++i) top_.set_input_weight(i, 65536 / 5);
        c1_c2_class_ = (kCharClass[0] * 8 + kCharClass[0]) * 8;
        c1_c2_hash_ = 0;
        if (mode == MixerMode::Cocob) {
            cocob_.emplace();
            mix_match_.set_input_weight(149, 0);
            mix_c0_.set_input_weight(149, 0);
            mix_c1_.set_input_weight(149, 0);
            mix_class_.set_input_weight(149, 0);
            mix_extra_.set_input_weight(149, 0);
        } else if (mode == MixerMode::Cba) {
            cba_.emplace();
            mix_match_.set_input_weight(149, 0);
            mix_c0_.set_input_weight(149, 0);
            mix_c1_.set_input_weight(149, 0);
            mix_class_.set_input_weight(149, 0);
            mix_extra_.set_input_weight(149, 0);
        }
    }

    int p() const { return pr_; }

    void finish_prime() {
        pr_ = post_.p_current();
    }

    template <bool EmitPr = true>
    void update(int y, const std::uint8_t* buf, std::size_t pos) {
        // Learn from the bit just coded.
        if (cocob_) [[unlikely]] {
            cocob_->first_fast.update(y, kMixGate);
            cocob_->first_regime.update(y, kMixGate);
            cocob_->top_cocob.update(y, kTopGate);
            cocob_->fs.update(y);
        } else if (cba_) [[unlikely]] {
            cba_->first_fast.update(y, kMixGate);
            cba_->first_regime.update(y, kMixGate);
            cba_->top_cba.update(y, kTopGate);
            cba_->fs.update(y);
        }
        if (y) update_contexts<1>();
        else update_contexts<0>();
        order0_.update(y);
        long_match_.update_bit(y);
        short_match_.update_bit(y);
        medium_match_.update_bit(y);
        small_match_.update_bit(y);
        if (emap_active_) emap_.update(y);
        if (!cocob_ && !cba_) [[likely]] {
            mix_match_.update(y);
            mix_c0_.update(y);
            mix_c1_.update(y);
            mix_class_.update(y);
            mix_extra_.update(y);
            for (auto& middle : middle_) middle.update(y);
        } else {
            auto& row_visits = cocob_ ? cocob_->row_visits : cba_->row_visits;
            const auto& last_sets = cocob_ ? cocob_->last_sets : cba_->last_sets;
            const std::int32_t y16 = static_cast<std::int32_t>(y) << 16;
            Mixer* const first[5] = {&mix_match_, &mix_c0_, &mix_c1_, &mix_class_, &mix_extra_};
            for (int k = 0; k < 5; ++k) {
                const std::int32_t err = y16 - first[k]->pr();
                if (err >= kMixGate || err <= -kMixGate) {
                    const auto ku = static_cast<std::size_t>(k);
                    const auto s = static_cast<std::size_t>(last_sets[ku]);
                    const std::uint16_t v = row_visits[ku][s];
                    if (v < 65535U) row_visits[ku][s] = static_cast<std::uint16_t>(v + 1U);
                    const std::int32_t scaled_err = (v < 4U) ? (err * 3) : (v < 12U) ? (err * 2) : (v < 32U) ? ((err * 3) >> 1) : err;
                    first[k]->update_with_err(scaled_err);
                }
            }
            for (int k = 0; k < 5; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                Mixer& mid = middle_[ku];
                const std::int32_t err = y16 - mid.pr();
                if (err >= kTopGate || err <= -kTopGate) {
                    const auto s = static_cast<std::size_t>(last_sets[ku]);
                    const std::uint16_t v = row_visits[ku][s];
                    const std::int32_t m_err = (v < 8U) ? (err * 2) : (v < 24U) ? ((err * 3) >> 1) : err;
                    mid.update_with_err(m_err);
                }
            }
        }
        top_.update(y);
        apm_c0_.update(y);
        apm_c1_.update(y);
        apm_match_.update(y);
        apm_c2_.update(y);
        apm_byte_.update(y);
        post_.update(y);

        c0_ = (c0_ << 1) | y;
        ++bitpos_;
        if (bitpos_ == 8) {
            byte_update(buf, pos);
            c0_ = 1;
            bitpos_ = 0;
        }
        if (bitpos_ == 0 || bitpos_ == 4) {
            lookup_nibbles_scalar();
        }
        node_ = bitpos_ < 4 ? c0_ : ((1 << (bitpos_ - 4)) | (c0_ & ((1 << (bitpos_ - 4)) - 1)));
        predict<EmitPr>();
    }

    void start() {
        for (int i = 0; i < kNumHashed; ++i) {
            const int seed = i >= kBaseHashed ? 200 + i : i < kNumOrders ? i : (i < kFirstDiscovered ? i + 4 :
                (i < kFirstDiscovered + 7 ? kDiscoveredSeeds[i - kFirstDiscovered] : 160 + i));
            hashes_[i] = mix64(static_cast<std::uint64_t>(seed + 1));
            slots_[i] = table_.lookup(mix64(hashes_[i] + 0x9E3779B97F4A7C15ULL));
        }
        slots_unique_ = check_slots_unique();
        lookup_runs();
        node_ = 1;
        predict<true>();
        for (int i = 0; i < kNumInputs; ++i) inputs16_[i] = static_cast<std::int16_t>(inputs_[i]);
    }

    // Default member copying duplicates every owning vector. Rebase every
    // non-owning pointer before the clone can learn a bit; none may refer back
    // to the immutable snapshot (including mixers' saved input arrays).
    std::unique_ptr<Predictor> clone() const {
        auto copy = std::make_unique<Predictor>(*this);
        for (int i = 0; i < kNumHashed; ++i) {
            copy->slots_[i] = copy->table_.relocate(table_, slots_[i]);
            copy->run_entries_[i] = copy->runs_.data() + (run_entries_[i] - runs_.data());
        }
        for (int i = kNumHashed; i < 64; ++i) {
            copy->run_entries_[i] = copy->runs_.data();
        }
        copy->mix_match_.rebind(copy->inputs_.data());
        copy->mix_c0_.rebind(copy->inputs_.data());
        copy->mix_c1_.rebind(copy->inputs_.data());
        copy->mix_class_.rebind(copy->inputs_.data());
        copy->mix_extra_.rebind(copy->inputs_.data());
        for (auto& middle : copy->middle_) middle.rebind(copy->first_outputs_.data());
        copy->top_.rebind(copy->top_inputs_.data());
        if (copy->cocob_) {
            copy->cocob_->first_fast.rebind16(copy->cocob_->spec_in.data());
            copy->cocob_->first_regime.rebind16(copy->cocob_->spec_in.data());
            copy->cocob_->top_cocob.rebind32(copy->cocob_->top_in.data());
        }
        if (copy->cba_) {
            copy->cba_->first_fast.rebind16(copy->cba_->spec_in.data());
            copy->cba_->first_regime.rebind16(copy->cba_->spec_in.data());
            copy->cba_->top_cba.rebind32(copy->cba_->top_in.data());
        }
        return copy;
    }

    std::size_t memory_bytes() const {
        std::size_t bytes = sizeof(*this) + table_.allocation_bytes() +
            sm_.capacity() * sizeof(sm_[0]) + rsm_.capacity() * sizeof(rsm_[0]) +
            runs_.capacity() * sizeof(runs_[0]) + order0_.allocation_bytes() +
            long_match_.allocation_bytes() + short_match_.allocation_bytes() +
            medium_match_.allocation_bytes() + small_match_.allocation_bytes() +
            mix_match_.allocation_bytes() + mix_c0_.allocation_bytes() +
            mix_c1_.allocation_bytes() + mix_class_.allocation_bytes() + top_.allocation_bytes() +
            emap_.allocation_bytes() + apm_c0_.allocation_bytes() + apm_c1_.allocation_bytes() +
            apm_match_.allocation_bytes() + apm_c2_.allocation_bytes() + apm_byte_.allocation_bytes() +
            indirect2_.capacity() * sizeof(indirect2_[0]) + indirect3_.capacity() * sizeof(indirect3_[0]) +
            post_.allocation_bytes();
        for (const auto& middle : middle_) bytes += middle.allocation_bytes();
        bytes += mix_extra_.allocation_bytes();
        return bytes;
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif

    bool check_slots_unique() {
        ++seen_gen_;
        if (seen_gen_ == 0) {
            seen_gen_tbl_.fill(0);
            seen_gen_ = 1;
        }
        const std::uint16_t g = seen_gen_;
        const auto base = reinterpret_cast<std::uintptr_t>(table_.base_address());
        for (int i = 0; i < kNumHashed; ++i) {
            const auto idx = static_cast<std::uint32_t>((reinterpret_cast<std::uintptr_t>(slots_[i]) - base) >> 4);
            std::uint32_t h = (idx * 2654435761U) >> 22;
            for (;;) {
                if (seen_gen_tbl_[h] != g) {
                    seen_gen_tbl_[h] = g;
                    seen_idx_tbl_[h] = idx;
                    break;
                }
                if (seen_idx_tbl_[h] == idx) return false;
                h = (h + 1) & 1023U;
            }
        }
        return true;
    }

    void lookup_nibbles_scalar() {
        const std::uint64_t salt = static_cast<std::uint64_t>(c0_) * 0x9E3779B97F4A7C15ULL;
        std::array<std::uint64_t, kNumHashed> lookup_hashes;
        for (int i = 0; i < kNumHashed; ++i) {
            lookup_hashes[i] = mix64(hashes_[i] + salt);
        }
        constexpr int kPrefetchDist = 16;
        for (int i = 0; i < kPrefetchDist; ++i) table_.prefetch(lookup_hashes[i]);
        for (int i = 0; i < kNumHashed; ++i) {
            if (i + kPrefetchDist < kNumHashed) table_.prefetch(lookup_hashes[i + kPrefetchDist]);
            slots_[i] = table_.lookup(lookup_hashes[i]);
        }
        slots_unique_ = check_slots_unique();
    }

    // Count-adaptive probability step shared by the per-state and run maps.
    template<int Y, bool Adaptive>
    static inline void sm_step(std::uint32_t& e) {
        std::uint32_t n = e & 1023;
        if (Adaptive && n > 31 && (Y ? e < (1U << 30) : e > (3U << 30))) n >>= 1;
        const std::int64_t p22 = e >> 10;
        const std::int64_t target = Y ? (1 << 22) - 1 : 0;
        const std::int64_t next = p22 + (((target - p22) * tables().reciprocal[n]) >> 16);
        e = (static_cast<std::uint32_t>(next) << 10) | (n < 1023 ? n + 1 : n);
    }

    // Contexts are processed as 48 lanes (46 real + 2 inert pads). Inputs are
    // stored as three planes (linear p, deterministic stretch, run stretch);
    // mixers are permutation-invariant over inputs, so the layout is free.
    template<int Y>
    void update_contexts() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2_) update_sm_avx2<Y>();
        else
#endif
        for (int i = 0; i < kNumHashed; ++i) sm_step<Y, true>(sm_[sm_idx_[i]]);
        // Sequential: contexts may share a slot byte and the RNG order is part of the stream.
        const int node = node_;
        std::uint32_t rng = rng_;
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint8_t& state = slots_[i][node];
            state = next_state(state, Y, rng);
        }
        rng_ = rng;
        for (std::uint64_t m = run_mask_; m != 0; m &= m - 1) {
            const int i = std::countr_zero(m);
            sm_step<Y, false>(rsm_[rsm_idx_[i]]);
        }
    }

    void predict_contexts_scalar(int* in) {
        std::uint64_t active = 0;
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint8_t state = st_[i];
            const std::uint32_t smi = static_cast<std::uint32_t>(state * 64 + i);
            sm_idx_[i] = smi;
            const std::uint32_t e = sm_[smi];
            sm_e_[i] = e;
            const int p = static_cast<int>(e >> 16);
            const int n0 = state >> 4;
            const int n1 = state & 15;
            const bool deterministic = state != 0 && (n0 == 0 || n1 == 0);
            in[i] = (p - 32768) >> 4;
            in[kNumHashed + i] = deterministic ? stretch(p) : 0;
            const std::uint32_t run = run_values_[i];
            const auto run_byte = static_cast<int>((run >> 8) & 255);
            int value = 0;
            if ((run >> 16) == run_checks_[i] && (run & 255) != 0 && ((run_byte + 256) >> (8 - bitpos_)) == c0_) {
                active |= std::uint64_t{1} << i;
                const int expected = (run_byte >> (7 - bitpos_)) & 1;
                const std::uint32_t rsi = static_cast<std::uint32_t>((std::min<std::uint32_t>(run & 255, 31) * 2 + expected) * 64 + i);
                rsm_idx_[i] = rsi;
                const std::uint32_t re = rsm_[rsi];
                rsm_e_[i] = re;
                value = stretch(static_cast<int>(re >> 16));
            }
            in[2 * kNumHashed + i] = value;
        }
        run_mask_ = active;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2")))
    void predict_contexts_avx2(int* in) {
        const int* stretch_tab = reinterpret_cast<const int*>(tables().stretch.data());
        const int* smp = reinterpret_cast<const int*>(sm_.data());
        const int* rsp = reinterpret_cast<const int*>(rsm_.data());
        const __m256i zero = _mm256_setzero_si256();
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m128i sh_pre = _mm_cvtsi32_si128(8 - bitpos_);
        const __m128i sh_exp = _mm_cvtsi32_si128(7 - bitpos_);
        const __m256i c0v = _mm256_set1_epi32(c0_);
        const __m256i c255 = _mm256_set1_epi32(255);
        const __m256i c256 = _mm256_set1_epi32(256);
        const __m256i c31 = _mm256_set1_epi32(31);
        const __m256i c15 = _mm256_set1_epi32(15);
        const __m256i one = _mm256_set1_epi32(1);
        __m256i plane_a[6], plane_b[6], plane_c[6];
        std::uint64_t active = 0;
        __m256i s_v[6], e_v[6], re_v[6], act_v[6];
        int am_v[6];
        for (int v = 0; v < 6; ++v) {
            const __m256i lane = _mm256_add_epi32(iota, _mm256_set1_epi32(8 * v));
            s_v[v] = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(st_.data() + 8 * v)));
            const __m256i idx = _mm256_add_epi32(lane, _mm256_slli_epi32(s_v[v], 6));
            _mm256_store_si256(reinterpret_cast<__m256i*>(sm_idx_.data() + 8 * v), idx);
            e_v[v] = _mm256_i32gather_epi32(smp, idx, 4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(sm_e_.data() + 8 * v), e_v[v]);
        }
        for (int v = 0; v < 6; ++v) {
            const __m256i lane = _mm256_add_epi32(iota, _mm256_set1_epi32(8 * v));
            const __m256i rv = _mm256_load_si256(reinterpret_cast<const __m256i*>(run_values_.data() + 8 * v));
            const __m256i chk = _mm256_load_si256(reinterpret_cast<const __m256i*>(run_checks_.data() + 8 * v));
            const __m256i cnt = _mm256_and_si256(rv, c255);
            const __m256i rb = _mm256_and_si256(_mm256_srli_epi32(rv, 8), c255);
            const __m256i pre = _mm256_srl_epi32(_mm256_add_epi32(rb, c256), sh_pre);
            act_v[v] = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32(rv, 16), chk),
                                        _mm256_andnot_si256(_mm256_cmpeq_epi32(cnt, zero), _mm256_cmpeq_epi32(pre, c0v)));
            am_v[v] = _mm256_movemask_ps(_mm256_castsi256_ps(act_v[v]));
            if (am_v[v] != 0) {
                active |= static_cast<std::uint64_t>(am_v[v]) << (8 * v);
                const __m256i expected = _mm256_and_si256(_mm256_srl_epi32(rb, sh_exp), one);
                const __m256i ridx = _mm256_add_epi32(lane,
                    _mm256_slli_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_min_epu32(cnt, c31), 1), expected), 6));
                _mm256_store_si256(reinterpret_cast<__m256i*>(rsm_idx_.data() + 8 * v), ridx);
                re_v[v] = _mm256_mask_i32gather_epi32(zero, rsp, ridx, act_v[v], 4);
                _mm256_store_si256(reinterpret_cast<__m256i*>(rsm_e_.data() + 8 * v), re_v[v]);
            }
            const __m256i p = _mm256_srli_epi32(e_v[v], 16);
            const __m256i s = s_v[v];
            plane_a[v] = _mm256_srai_epi32(_mm256_sub_epi32(p, _mm256_set1_epi32(32768)), 4);
            const __m256i either_zero = _mm256_or_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32(s, 4), zero),
                                                         _mm256_cmpeq_epi32(_mm256_and_si256(s, c15), zero));
            const __m256i det = _mm256_andnot_si256(_mm256_cmpeq_epi32(s, zero), either_zero);
            if (_mm256_movemask_ps(_mm256_castsi256_ps(det)) != 0) {
                const __m256i sg = _mm256_mask_i32gather_epi32(zero, stretch_tab, p, det, 2);
                plane_b[v] = _mm256_srai_epi32(_mm256_slli_epi32(sg, 16), 16);
            } else {
                plane_b[v] = zero;
            }
        }
        for (int v = 0; v < 6; ++v) {
            if (am_v[v] != 0) {
                const __m256i rq = _mm256_srli_epi32(re_v[v], 16);
                const __m256i rg = _mm256_mask_i32gather_epi32(zero, stretch_tab, rq, act_v[v], 2);
                plane_c[v] = _mm256_srai_epi32(_mm256_slli_epi32(rg, 16), 16);
            } else {
                plane_c[v] = zero;
            }
        }
        for (int v = 0; v < 6; ++v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in + 8 * v), plane_a[v]);
        for (int v = 0; v < 6; ++v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in + kNumHashed + 8 * v), plane_b[v]);
        for (int v = 0; v < 5; ++v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in + 2 * kNumHashed + 8 * v), plane_c[v]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(in + 2 * kNumHashed + 40), _mm256_castsi256_si128(plane_c[5]));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(in + 2 * kNumHashed + 44), _mm256_extracti128_si256(plane_c[5], 1));
        run_mask_ = active & ((std::uint64_t{1} << kNumHashed) - 1);
    }

    template<int Y>
    __attribute__((target("avx2")))
    void update_sm_avx2() {
        const int* recip = reinterpret_cast<const int*>(tables().reciprocal.data());
        const __m256i zero = _mm256_setzero_si256();
        const __m256i target = _mm256_set1_epi32(Y ? (1 << 22) - 1 : 0);
        const __m256i c31 = _mm256_set1_epi32(31);
        const __m256i c1023 = _mm256_set1_epi32(1023);
        const __m256i one = _mm256_set1_epi32(1);
        const __m256i bias = _mm256_set1_epi32(static_cast<int>(0x80000000U));
        const __m256i high_limit = _mm256_set1_epi32(0x40000000);
        alignas(32) std::uint32_t out[kLanes];
        for (int v = 0; v < 6; ++v) {
            const __m256i e = _mm256_load_si256(reinterpret_cast<const __m256i*>(sm_e_.data() + 8 * v));
            __m256i n = _mm256_and_si256(e, c1023);
            __m256i cond = Y ? _mm256_cmpeq_epi32(_mm256_srli_epi32(e, 30), zero)
                             : _mm256_cmpgt_epi32(_mm256_xor_si256(e, bias), high_limit);
            cond = _mm256_and_si256(cond, _mm256_cmpgt_epi32(n, c31));
            n = _mm256_blendv_epi8(n, _mm256_srli_epi32(n, 1), cond);
            const __m256i p22 = _mm256_srli_epi32(e, 10);
            const __m256i diff = _mm256_sub_epi32(target, p22);
            const __m256i r = _mm256_i32gather_epi32(recip, n, 4);
            const __m256i pe = _mm256_mul_epi32(diff, r);
            const __m256i po = _mm256_mul_epi32(_mm256_srli_epi64(diff, 32), _mm256_srli_epi64(r, 32));
            const __m256i delta = _mm256_blend_epi32(_mm256_srli_epi64(pe, 16), _mm256_slli_epi64(_mm256_srli_epi64(po, 16), 32), 0xaa);
            const __m256i next = _mm256_add_epi32(p22, delta);
            const __m256i count = _mm256_min_epu32(_mm256_add_epi32(n, one), c1023);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out + 8 * v), _mm256_or_si256(_mm256_slli_epi32(next, 10), count));
        }
        for (int i = 0; i < kNumHashed; ++i) sm_[sm_idx_[i]] = out[i];
    }
#endif

    // One table shared by every hashed context (the context id is part of each
    // hash), so dense contexts get room that sparse ones would waste.
    HashTable table_;
    std::array<std::uint8_t*, kNumHashed> slots_{};
    // Run model: per context, the last byte seen there and its repeat count.
    std::vector<std::uint32_t> runs_;
    std::array<std::uint32_t*, 64> run_entries_{};
    alignas(64) std::array<std::uint32_t, kLanes> run_checks_{};
    alignas(64) std::array<std::uint32_t, kLanes> run_values_{};
    std::vector<std::uint32_t> sm_ = std::vector<std::uint32_t>(256 * 64, 1U << 31);
    std::vector<std::uint32_t> rsm_ = std::vector<std::uint32_t>(64 * 64, 1U << 31);
    alignas(64) std::array<std::uint32_t, kLanes> sm_idx_{};
    alignas(64) std::array<std::uint32_t, kLanes> sm_e_{};
    alignas(64) std::array<std::uint32_t, kLanes> rsm_idx_{};
    alignas(64) std::array<std::uint32_t, kLanes> rsm_e_{};
    alignas(64) std::array<std::uint32_t, kLanes> rsm_base_{};
    alignas(64) std::array<std::uint8_t, 64> st_{};
    std::uint64_t run_mask_ = 0;
    bool avx2_ = have_avx2();
    bool slots_unique_ = false;
    bool runs_unique_ = false;
    std::uint16_t seen_gen_ = 0;
    alignas(64) std::array<std::uint16_t, 1024> seen_gen_tbl_{};
    alignas(64) std::array<std::uint32_t, 1024> seen_idx_tbl_{};
    int run_bits_ = 12;
    std::uint32_t rng_ = 0x9E3779B9U;

    void lookup_runs() {
        constexpr int kPrefetchDist = 8;
        std::array<std::uint32_t*, kNumHashed> entries;
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint64_t h = mix64(hashes_[i] ^ 0x5bd1e9955bd1e995ULL);
            entries[i] = &runs_[static_cast<std::size_t>(h >> (64 - run_bits_))];
            run_entries_[i] = entries[i];
            run_checks_[i] = static_cast<std::uint32_t>(h & 0xffff);
        }
        for (int i = kNumHashed; i < 64; ++i) run_entries_[i] = runs_.data();
        for (int i = 0; i < kPrefetchDist; ++i) __builtin_prefetch(entries[i], 0, 1);
        std::uint64_t active = 0;
        for (int i = 0; i < kNumHashed; ++i) {
            if (i + kPrefetchDist < kNumHashed) __builtin_prefetch(entries[i + kPrefetchDist], 0, 1);
            const std::uint32_t rv = *entries[i];
            run_values_[i] = rv;
            rsm_base_[i] = static_cast<std::uint32_t>((std::min<std::uint32_t>(rv & 255U, 31U) << 7) | static_cast<std::uint32_t>(i));
            if ((rv >> 16) == run_checks_[i] && (rv & 255U) != 0) {
                active |= (std::uint64_t{1} << i);
            }
        }
        run_mask_ = active;
        runs_unique_ = false;
    }

    void update_runs(std::uint8_t c) {
        constexpr int kPrefetchDist = 12;
        for (int i = 0; i < kPrefetchDist; ++i) __builtin_prefetch(run_entries_[i], 1, 1);
        for (int i = 0; i < kNumHashed; ++i) {
            if (i + kPrefetchDist < kNumHashed) __builtin_prefetch(run_entries_[i + kPrefetchDist], 1, 1);
            std::uint32_t& ref = *run_entries_[i];
            const std::uint32_t e = ref;
            const std::uint32_t count = e & 255U;
            const std::uint32_t expect_hi = (run_checks_[i] << 8) | c;
            const bool same = ((e >> 8) == expect_hi) & (count != 0);
            const std::uint32_t inc = e + static_cast<std::uint32_t>(count < 255U);
            const std::uint32_t fresh = (expect_hi << 8) | 1U;
            ref = same ? inc : fresh;
        }
    }
    alignas(64) std::array<std::uint64_t, kLanes> hashes_{};
    StateMap order0_;
    MatchModel long_match_;
    MatchModel short_match_;
    MatchModel medium_match_;
    MatchModel small_match_;
    Mixer mix_match_;
    Mixer mix_c0_;
    Mixer mix_c1_;
    Mixer mix_class_;
    Mixer mix_extra_;
    // Middle layer: each first-layer selector also picks a weight set over all
    // first-layer outputs; the top layer combines middle outputs and skip terms.
    std::array<Mixer, 5> middle_;
    Mixer top_;
    StateMap emap_;
    bool emap_active_ = false;
    Apm apm_c0_;
    Apm apm_c1_;
    Apm apm_match_;
    Apm apm_c2_;
    Apm apm_byte_;
    PostRefiner post_;
    alignas(64) std::array<int, kNumInputs> inputs_{};
    alignas(64) std::array<std::int16_t, 160> inputs16_{};
    alignas(64) std::array<int, 8> first_outputs_{};
    alignas(64) std::array<int, 16> top_inputs_{};
    std::optional<CocobState> cocob_;
    std::optional<CbaState> cba_;

    static inline int char_class(int c) { return kCharClass[static_cast<std::uint8_t>(c)]; }

    int c0_ = 1;
    int bitpos_ = 0;
    int node_ = 1;
    int pr_ = 32768;
    int c1_c2_class_ = 0;
    unsigned c1_c2_hash_ = 0;
    std::uint64_t last8_ = 0;
    std::uint64_t word_ = 0;
    std::uint64_t prev_word_ = 0;
    std::size_t line_start_ = 0;
    std::size_t prev_line_start_ = 0;
    std::size_t prev_line_len_ = 0;
    std::array<std::uint16_t, 256> indirect1_{};
    std::vector<std::uint16_t> indirect2_ = std::vector<std::uint16_t>(65536, 0);
    std::array<std::uint8_t, 32> openers_{};
    int depth_ = 0;
    bool in_string_ = false;
    bool escape_ = false;
    int indent_ = 0;
    bool counting_indent_ = true;
    std::uint64_t hist2_ = 0;  // bytes 9..16 back
    std::uint64_t prev_word2_ = 0;
    std::uint32_t lower4_ = 0;
    std::uint64_t line_token_ = 0;  // first word of the current line
    bool line_token_done_ = false;
    std::uint32_t class_hist_ = 0;
    std::uint64_t category_lo_ = 0;
    std::uint64_t category_hi_ = 0;
    int previous_category_ = -1;
    bool category_collapsed_ = false;

    std::uint64_t category_history(int count) const {
        const int bits = count * 8;
        if (bits < 64) return category_lo_ & ((1ULL << bits) - 1);
        if (bits == 64) return category_lo_;
        return category_lo_ ^ mix64(category_hi_ & ((1ULL << (bits - 64)) - 1));
    }

    void update_categories(std::uint8_t c) {
        const int cls = char_class(c);
        // Preserve punctuation literally; only letter/digit runs collapse.
        const int category = cls == 2 ? '0' : cls == 3 ? 'A' : cls == 4 ? 'a' : c >= 128 ? 128 : c;
        const bool collapsible = cls == 2 || cls == 3 || cls == 4;
        category_collapsed_ = collapsible && category == previous_category_;
        if (!category_collapsed_) {
            category_hi_ = (category_hi_ << 8) | (category_lo_ >> 56);
            category_lo_ = (category_lo_ << 8) | static_cast<unsigned>(category);
        }
        previous_category_ = category;
    }
    std::vector<std::uint16_t> indirect3_ = std::vector<std::uint16_t>(65536, 0);
    int number_len_ = 0;
    std::uint8_t before_number_ = 0;
    std::uint64_t hist3_ = 0;  // bytes 17..24 back
    std::uint64_t string_hash_ = 0;
    std::uint64_t last_string_ = 0;
    std::uint64_t json_key_ = 0;
    std::uint64_t value_hash_ = 0;
    std::uint64_t segment_ = 0;
    std::uint64_t line_prefix_ = 0;
    std::uint8_t last_token_ = 0;
    unsigned word_len_ = 0;
    unsigned number_format_ = 0;

    // Punctuation-preserving gaps survive across folded word prefixes.
    std::uint64_t gap_ = 0, word_gap_ = 0, previous_gap_ = 0;
    unsigned line_words_ = 0;
    std::uint64_t previous_line_token_ = 0;

    void update_matches_fused(const std::uint8_t* buf, std::size_t pos) {
        std::size_t b_short = 0, b_small = 0, b_med = 0, b_long = 0;
        if (pos >= 4) {
            std::uint64_t h = 0;
            const std::size_t max_i = std::min<std::size_t>(pos, 32);
            for (std::size_t i = 1; i <= max_i; ++i) {
                h = (h + buf[pos - i] + 1) * 0x9E3779B97F4A7C15ULL;
                if (i == 4) { b_short = short_match_.bucket_for_hash(h); short_match_.prefetch_bucket(b_short); }
                else if (i == 8) { b_small = small_match_.bucket_for_hash(h); small_match_.prefetch_bucket(b_small); }
                else if (i == 16) { b_med = medium_match_.bucket_for_hash(h); medium_match_.prefetch_bucket(b_med); }
                else if (i == 32) { b_long = long_match_.bucket_for_hash(h); long_match_.prefetch_bucket(b_long); }
            }
        }
        long_match_.update_byte_with_bucket(buf, pos, b_long);
        short_match_.update_byte_with_bucket(buf, pos, b_short);
        medium_match_.update_byte_with_bucket(buf, pos, b_med);
        small_match_.update_byte_with_bucket(buf, pos, b_small);
    }

    // Prepares the 46 unmixed hash inputs into hashes_[0..45] (for SIMD or scalar mix64).
    void byte_update_prepare(const std::uint8_t* buf, std::size_t pos) {
        const std::uint8_t c = buf[pos - 1];
        const auto prev1 = static_cast<std::uint8_t>(last8_);
        const auto prev2 = static_cast<std::uint16_t>(last8_);
        const auto last2_new = static_cast<std::uint16_t>((last8_ << 8) | c);
        const auto key_prev3 = static_cast<std::size_t>(mix64(last8_ & 0xffffff) >> 48);
        const auto last3_new = ((last8_ << 8) | c) & 0xffffff;
        const auto key_cur3 = static_cast<std::size_t>(mix64(last3_new) >> 48);
        __builtin_prefetch(&indirect2_[prev2], 1, 1);
        __builtin_prefetch(&indirect2_[last2_new], 0, 1);
        __builtin_prefetch(&indirect3_[key_prev3], 1, 1);
        __builtin_prefetch(&indirect3_[key_cur3], 0, 1);

        update_runs(c);
        hist3_ = (hist3_ << 8) | (hist2_ >> 56);
        hist2_ = (hist2_ << 8) | (last8_ >> 56);
        last8_ = (last8_ << 8) | c;
        c1_c2_class_ = (kCharClass[c] * 8 + kCharClass[prev1]) * 8;
        c1_c2_hash_ = static_cast<unsigned>((static_cast<unsigned>(prev1) << 8) | c) * 0x9E3779B1U;

        const std::size_t pos_clamped = std::min<std::size_t>(pos, 32);
        const std::uint64_t pos_tag = static_cast<std::uint64_t>(pos) << 40;
        for (int i = 0; i < kNumOrders; ++i) {
            const int order = kOrders[i];
            const std::uint64_t low = order >= 8 ? last8_ : (last8_ & ((1ULL << (8 * order)) - 1));
            hashes_[i] = low ^ kOrderConstXor[i] ^ (pos_clamped < static_cast<std::size_t>(order) ? pos_tag : 0);
        }
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128 || c == '_';
        const bool upper = c >= 'A' && c <= 'Z';
        const bool camel_boundary = upper && prev1 >= 'a' && prev1 <= 'z';
        if (c == '_' || camel_boundary || !alnum) segment_ = 0;
        if (alnum && c != '_') {
            segment_ = (segment_ + (upper ? c + 32 : c) + 1) * 0x2F0F3D51ULL;
        }
        if (alnum) word_len_ = std::min(word_len_ + 1, 255U);
        else word_len_ = 0;
        if (!alnum && c > ' ') last_token_ = c;
        if (c == '\n') line_prefix_ = 0;
        else if (pos - line_start_ <= 12) line_prefix_ = (line_prefix_ + c + 1) * 257;
        if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E' || c == 'x') {
            number_format_ = ((number_format_ << 3) | (c >= '0' && c <= '9' ? 1U : c == '.' ? 2U : c == '-' ? 3U : c == '+' ? 4U : c == 'x' ? 5U : 6U)) & 0xffff;
        } else number_format_ = 0;
        if (alnum) {
            if (word_ == 0) {
                previous_gap_ = word_gap_;
                word_gap_ = gap_;
                gap_ = 0;
            }
        } else {
            const auto normalized = c <= ' ' ? static_cast<std::uint8_t>(' ') : c;
            if (prev1 != c || c > ' ') gap_ = (gap_ + normalized + 1) * 257;
        }
        if (!alnum && word_ != 0) {
            line_words_ = std::min(line_words_ + 1, 63U);
        }
        if (c == '\n') {
            line_words_ = 0;
            previous_line_token_ = line_token_;
        }
        if (alnum) {
            const std::uint8_t lower = upper ? static_cast<std::uint8_t>(c + 32) : c;
            word_ = (word_ + lower + 1) * 0x2F0F3D51ULL;
        } else if (word_ != 0) {
            if (!line_token_done_) line_token_ = word_;
            prev_word2_ = prev_word_;
            prev_word_ = word_;
            word_ = 0;
            line_token_done_ = true;
        }
        if (c == '\n') {
            line_token_ = 0;
            line_token_done_ = false;
        }
        lower4_ = (lower4_ << 8) | (upper ? c + 32U : c);
        class_hist_ = ((class_hist_ << 3) | static_cast<std::uint32_t>(char_class(c))) & 0xffffff;
        update_categories(c);
        if (c >= '0' && c <= '9') {
            if (number_len_ == 0) before_number_ = prev1;
            if (number_len_ < 255) ++number_len_;
        } else {
            number_len_ = 0;
        }
        indirect3_[key_prev3] = static_cast<std::uint16_t>((indirect3_[key_prev3] << 8) | c);
        const std::uint16_t follow3 = indirect3_[key_cur3];
        hashes_[kNumOrders + 10] = word_ + prev_word_ * 0x9E3779B97F4A7C15ULL + prev_word2_ * 0xC2B2AE3D27D4EB4FULL + (31ULL << 58);
        hashes_[kNumOrders + 11] = lower4_ | (32ULL << 58);
        hashes_[kNumOrders + 12] = line_token_ ^ (static_cast<std::uint64_t>(std::min<std::size_t>(pos - line_start_, 63)) << 50) ^ (static_cast<std::uint64_t>(c) << 42) ^ (33ULL << 58);
        hashes_[kNumOrders + 13] = class_hist_ | (static_cast<std::uint64_t>(c) << 24) | (34ULL << 58);
        hashes_[kNumOrders + 14] = last3_new | (static_cast<std::uint64_t>(follow3) << 24) | (35ULL << 58);
        hashes_[kNumOrders + 15] = static_cast<std::uint64_t>(std::min(number_len_, 15)) | (static_cast<std::uint64_t>(before_number_) << 8) |
                                   (static_cast<std::uint64_t>(c) << 16) | (36ULL << 58);
        if (c == '\n') {
            prev_line_start_ = line_start_;
            prev_line_len_ = pos - line_start_;
            line_start_ = pos;
        }
        const std::size_t column = pos - line_start_;
        const std::uint8_t above = column < prev_line_len_ ? buf[prev_line_start_ + column] : 0;
        hashes_[kNumOrders + 0] = word_ ^ (static_cast<std::uint64_t>(alnum ? 0 : c) << 48) ^ (21ULL << 58);
        hashes_[kNumOrders + 1] = word_ * 0x9E3779B97F4A7C15ULL + prev_word_ + (22ULL << 58);
        hashes_[kNumOrders + 2] = (static_cast<std::uint64_t>(above) << 16) | (std::min<std::size_t>(column, 255) << 8) | (23ULL << 58);
        hashes_[kNumOrders + 3] = (static_cast<std::uint64_t>(above) << 8) | c | (24ULL << 58);

        indirect1_[prev1] = static_cast<std::uint16_t>((indirect1_[prev1] << 8) | c);
        indirect2_[prev2] = static_cast<std::uint16_t>((indirect2_[prev2] << 8) | c);
        hashes_[kNumOrders + 4] = c | (static_cast<std::uint64_t>(indirect1_[c]) << 8) | (25ULL << 58);
        hashes_[kNumOrders + 5] = last2_new | (static_cast<std::uint64_t>(indirect2_[last2_new]) << 16) | (26ULL << 58);
        hashes_[kNumOrders + 6] = ((last8_ >> 8) & 0xffff) | (27ULL << 58);
        hashes_[kNumOrders + 7] = ((last8_ >> 16) & 0xffff) | (28ULL << 58);

        const bool was_in_string = in_string_;
        if (in_string_) {
            if (escape_) escape_ = false;
            else if (c == '\\') escape_ = true;
            else if (c == '"') in_string_ = false;
        } else if (c == '"') {
            in_string_ = true;
        } else if (c == '{' || c == '[' || c == '(') {
            if (depth_ < 32) openers_[depth_] = c;
            if (depth_ < 255) ++depth_;
        } else if ((c == '}' || c == ']' || c == ')') && depth_ > 0) {
            --depth_;
        }
        const std::uint8_t opener = depth_ > 0 ? openers_[std::min(depth_, 32) - 1] : 0;
        if (c == '\n') {
            indent_ = 0;
            counting_indent_ = true;
        } else if (counting_indent_ && (c == ' ' || c == '\t')) {
            ++indent_;
        } else {
            counting_indent_ = false;
        }
        hashes_[kNumOrders + 8] = static_cast<std::uint64_t>(std::min(depth_, 63)) | (static_cast<std::uint64_t>(opener) << 8) |
                                  (static_cast<std::uint64_t>(in_string_) << 16) | (static_cast<std::uint64_t>(c) << 24) | (29ULL << 58);
        hashes_[kNumOrders + 9] = static_cast<std::uint64_t>(std::min(indent_, 63)) | (static_cast<std::uint64_t>(counting_indent_) << 6) |
                                  (static_cast<std::uint64_t>(last2_new) << 8) | (30ULL << 58);

        if (!was_in_string && in_string_) {
            string_hash_ = 0;
        } else if (was_in_string && !in_string_) {
            last_string_ = string_hash_;
        } else if (in_string_) {
            string_hash_ = (string_hash_ + c + 1) * 0x9E3779B97F4A7C15ULL;
        }
        if (!in_string_ && c == ':') {
            json_key_ = last_string_;
            value_hash_ = 0;
        } else if (!in_string_ && (c == ',' || c == '}' || c == ']' || c == '\n')) {
            value_hash_ = 0;
        } else {
            value_hash_ = (value_hash_ + c + 1) * 0xC2B2AE3D27D4EB4FULL;
        }
        hashes_[kNumOrders + 16] = line_token_ * 0x9E3779B97F4A7C15ULL + word_ + (38ULL << 58);
        hashes_[kNumOrders + 17] = line_token_ ^ (static_cast<std::uint64_t>(std::min(indent_, 63)) << 50) ^ (39ULL << 58);
        hashes_[kNumOrders + 18] = json_key_ * 0x9E3779B97F4A7C15ULL + value_hash_ + (40ULL << 58);
        hashes_[kNumOrders + 19] = 44ULL << 58;
        hashes_[kFirstDiscovered + 0] = segment_ ^ kDiscSeed0;
        hashes_[kFirstDiscovered + 1] = ((static_cast<std::uint64_t>(opener) << 8) ^
                                         (static_cast<std::uint64_t>(last_token_) << 16) ^ last2_new) ^ kDiscSeed1;
        hashes_[kFirstDiscovered + 2] = (line_prefix_ ^ (last8_ & 0xffff)) ^ kDiscSeed2;
        hashes_[kFirstDiscovered + 3] = (json_key_ ^ word_) ^ kDiscSeed3;
        hashes_[kFirstDiscovered + 4] = (prev_word2_ ^ word_) ^ kDiscSeed4;
        hashes_[kFirstDiscovered + 5] = (static_cast<std::uint64_t>(std::min(word_len_, 31U)) | (prev_word_ << 5)) ^ kDiscSeed5;
        hashes_[kFirstDiscovered + 6] = (static_cast<std::uint64_t>(number_format_) ^
                                         (static_cast<std::uint64_t>(before_number_) << 32)) ^ kDiscSeed6;
        const std::uint64_t cat_flag = static_cast<std::uint64_t>(category_collapsed_) << 57;
        hashes_[kFirstDiscovered + 7 + 0] = (category_lo_ & 0xffffULL) ^ cat_flag ^ kCatSeeds[0];
        hashes_[kFirstDiscovered + 7 + 1] = (category_lo_ & 0xffffffffULL) ^ cat_flag ^ kCatSeeds[1];
        hashes_[kFirstDiscovered + 7 + 2] = (category_lo_ & 0xffffffffffffULL) ^ cat_flag ^ kCatSeeds[2];
        hashes_[kFirstDiscovered + 7 + 3] = category_lo_ ^ cat_flag ^ kCatSeeds[3];
        hashes_[kFirstDiscovered + 7 + 4] = (category_lo_ ^ mix64(category_hi_ & 0xffffffffULL)) ^ cat_flag ^ kCatSeeds[4];
        hashes_[kFirstDiscovered + 7 + 5] = ((category_lo_ & 0xffffffffffffffULL) ^ ((last8_ & 0xffff) * 0x9E3779B97F4A7C15ULL)) ^ cat_flag ^ kCatSeeds[5];
        hashes_[kFirstDiscovered + 7 + 6] = ((category_lo_ & 0xffffffffffULL) ^ ((last8_ & 0xffffff) * 0xC2B2AE3D27D4EB4FULL)) ^ cat_flag ^ kCatSeeds[6];

        hashes_[kBaseHashed] = (word_ ^ word_gap_ * 0x9E3779B97F4A7C15ULL ^
                                (word_ == 0 ? gap_ : previous_gap_)) ^ kGapSeed;
        hashes_[kBaseHashed + 1] = (previous_line_token_ ^ word_ * 0x9E3779B97F4A7C15ULL ^
            (static_cast<std::uint64_t>(std::min(line_words_, 15U)) << 48)) ^ kLineWordSeed;

        update_matches_fused(buf, pos);
        int sequence = long_match_.predicted_sequence(buf, pos);
        if (sequence == 65536) sequence = short_match_.predicted_sequence(buf, pos);
        hashes_[kNumOrders + 20] = static_cast<std::uint64_t>(sequence) | (45ULL << 58);
        hashes_[kNumOrders + 21] = static_cast<std::uint64_t>(sequence) | (static_cast<std::uint64_t>(c) << 17) | (46ULL << 58);
    }

    void byte_update(const std::uint8_t* buf, std::size_t pos) {
        byte_update_prepare(buf, pos);
        for (int i = 0; i < kNumHashed; ++i) hashes_[i] = mix64(hashes_[i]);
        lookup_runs();
    }

    template <bool EmitPr = true>
    void predict() {
        int n = kPlanes * kNumHashed;
        const int c1 = static_cast<int>(last8_ & 0xff);
        inputs_[n++] = stretch(order0_.p(static_cast<std::size_t>(c1 * 256 + c0_)));
        const int expected = long_match_.predict(c0_, bitpos_, inputs_.data(), n);
        short_match_.predict(c0_, bitpos_, inputs_.data(), n);
        medium_match_.predict(c0_, bitpos_, inputs_.data(), n);
        small_match_.predict(c0_, bitpos_, inputs_.data(), n);

        const bool long_active = long_match_.expected() >= 0;
        const bool any_match = long_active || short_match_.expected() >= 0;
        const int match_expected = long_active ? expected : short_match_.expected();
        const bool both = long_active && short_match_.expected() >= 0;
        const int agreement = both ? (long_match_.predicted() == short_match_.predicted() ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? long_match_.set() : short_match_.set()) * 2 + (match_expected > 0 ? 1 : 0);
        emap_active_ = any_match;
        if (any_match) {
            const int byte = long_active ? long_match_.predicted() : short_match_.predicted();
            const int p = emap_.p(static_cast<std::size_t>((byte * 8 + bitpos_) * 256 + c1));
            inputs_[n++] = stretch(p);
            inputs_[n++] = (p - 32768) >> 4;
        } else {
            inputs_[n++] = 0;
            inputs_[n++] = 0;
        }
        inputs_[n++] = 256;

        const int selector = static_cast<unsigned>(c1 * 256 + c0_) * 0x9E3779B1U >> 18;
        const int selectors[5] = {match_set, c0_, c1 * 8 + bitpos_, c1_c2_class_ + bitpos_, selector};
        const int expected_byte = any_match ? (long_active ? long_match_.predicted() : short_match_.predicted()) : 256;
        const auto cx_c1 = static_cast<std::size_t>(c0_ | (c1 << 8));
        const auto cx_match = static_cast<std::size_t>(match_set * 256 + c0_);
        const auto cx_c2 = static_cast<std::size_t>((c1_c2_hash_ ^ static_cast<unsigned>(c0_)) & 0xffff);
        const auto cx_byte = static_cast<std::size_t>(expected_byte * 256 + c0_);

        // Prefetch large first-layer mixer rows selectively (avoid flooding LFBs).
        mix_extra_.prefetch(selectors[4]);
        mix_c1_.prefetch(selectors[2]);

        // Per context: linear probability, determinism-gated stretch, and the run model.
        for (int i = 0; i < kNumHashed; ++i) st_[i] = slots_[i][node_];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2_) predict_contexts_avx2(inputs_.data());
        else
#endif
        predict_contexts_scalar(inputs_.data());

        // Prefetch APMs right before mix5 so they stay in-flight without LFB eviction.
        apm_c1_.prefetch(cx_c1);
        apm_c2_.prefetch(cx_c2);
        apm_byte_.prefetch(cx_byte);
        apm_match_.prefetch(cx_match);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (mix_match_.avx2()) {
            Mixer* const first[5] = {&mix_match_, &mix_c0_, &mix_c1_, &mix_class_, &mix_extra_};
            Mixer::mix5(first, inputs_.data(), selectors, first_outputs_.data());
        } else
#endif
        {
            first_outputs_[0] = mix_match_.mix(inputs_.data(), selectors[0]);
            first_outputs_[1] = mix_c0_.mix(inputs_.data(), selectors[1]);
            first_outputs_[2] = mix_c1_.mix(inputs_.data(), selectors[2]);
            first_outputs_[3] = mix_class_.mix(inputs_.data(), selectors[3]);
            first_outputs_[4] = mix_extra_.mix(inputs_.data(), selectors[4]);
        }
        first_outputs_[5] = 256;
        for (int k = 0; k < 5; ++k) {
            const int middle = middle_[k].mix(first_outputs_.data(), selectors[k]);
            top_inputs_[k] = middle;
            top_inputs_[5 + k] = std::clamp(first_outputs_[k] - middle, -2 * kStretchMax, 2 * kStretchMax);
        }
        top_inputs_[10] = 256;
        const int mixed = squash(top_.mix(top_inputs_.data(), 0));

        if (!cocob_ && !cba_) [[likely]] {
            const int stretched = stretch(mixed) + 3072;
            const int lo = stretched / 192;
            const int fraction = stretched % 192;
            const int e0 = mixed;
            const int e1 = apm_c0_.p(lo, fraction, static_cast<std::size_t>(c0_));
            const int e2 = apm_c1_.p(lo, fraction, cx_c1);
            const int e3 = apm_match_.p(lo, fraction, cx_match);
            const int e4 = apm_c2_.p(lo, fraction, cx_c2);
            const int e5 = apm_byte_.p(lo, fraction, cx_byte);
            const std::uint32_t sum = static_cast<std::uint32_t>(e0 * 2 + e1 + e2 * 2 + e3 * 3 + e4 * 2 + e5 * 2);
            const int probability16 = std::clamp(static_cast<int>((sum + 6U) / 12U), 1, 65535);
            if constexpr (EmitPr) {
                pr_ = post_.p(probability16, bitpos_);
            } else {
                post_.set_index(probability16, bitpos_);
            }
        } else if (cocob_) {
            for (int i = 138; i < 150; ++i) inputs16_[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(inputs_[static_cast<std::size_t>(i)]);
            auto& cs = *cocob_;
            for (int k = 0; k < 5; ++k) cs.last_sets[static_cast<std::size_t>(k)] = selectors[k];
            cs.fill_spec_in(first_outputs_.data(), inputs16_.data());
            const int cf_set = kCharClass[static_cast<std::size_t>(c1)] * 8 + bitpos_;
            const int cf_out = cs.first_fast.mix(cs.spec_in.data(), cf_set);
            const int cr_set = agreement * 4 + (any_match ? 2 : 0) + (bitpos_ >= 4 ? 1 : 0);
            const int cr_out = cs.first_regime.mix(cs.spec_in.data(), cr_set);
            for (int k = 0; k < 10; ++k) cs.top_in[static_cast<std::size_t>(k)] = top_inputs_[static_cast<std::size_t>(k)];
            cs.top_in[10] = cf_out;
            cs.top_in[11] = cr_out;
            cs.top_in[12] = 256;
            const int top_c_out = cs.top_cocob.mix_i32(cs.top_in.data(), (any_match ? 8 : 0) | bitpos_);
            const int e_cocob = cs.top_cocob.pr();
            const int apm_in_stretch = (stretch(mixed) * 3 + top_c_out) >> 2;
            const int stretched = apm_in_stretch + 3072;
            const int lo = stretched / 192;
            const int fraction = stretched % 192;
            const int e0 = mixed;
            const int e1 = apm_c0_.p(lo, fraction, static_cast<std::size_t>(c0_));
            const int e2 = apm_c1_.p(lo, fraction, cx_c1);
            const int e3 = apm_match_.p(lo, fraction, cx_match);
            const int e4 = apm_c2_.p(lo, fraction, cx_c2);
            const int e5 = apm_byte_.p(lo, fraction, cx_byte);
            const int experts[7] = {e0, e1, e2, e3, e4, e5, e_cocob};
            const int fs_set = (any_match ? 32 : 0) | ((agreement > 0) ? 16 : 0) | ((c0_ >= 16) ? 8 : 0) | bitpos_;
            const int probability16 = cs.fs.combine(fs_set, experts);
            if constexpr (EmitPr) {
                pr_ = post_.p(probability16, bitpos_);
            } else {
                post_.set_index(probability16, bitpos_);
            }
        } else {
            for (int i = 138; i < 150; ++i) inputs16_[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(inputs_[static_cast<std::size_t>(i)]);
            auto& cs = *cba_;
            for (int k = 0; k < 5; ++k) cs.last_sets[static_cast<std::size_t>(k)] = selectors[k];
            cs.fill_spec_in(first_outputs_.data(), inputs16_.data());
            const int cf_set = kCharClass[static_cast<std::size_t>(c1)] * 8 + bitpos_;
            const int cf_out = cs.first_fast.mix(cs.spec_in.data(), cf_set);
            const int cr_set = agreement * 4 + (any_match ? 2 : 0) + (bitpos_ >= 4 ? 1 : 0);
            const int cr_out = cs.first_regime.mix(cs.spec_in.data(), cr_set);
            for (int k = 0; k < 10; ++k) cs.top_in[static_cast<std::size_t>(k)] = top_inputs_[static_cast<std::size_t>(k)];
            cs.top_in[10] = cf_out;
            cs.top_in[11] = cr_out;
            cs.top_in[12] = 256;
            const int top_c_out = cs.top_cba.mix_i32(cs.top_in.data(), (any_match ? 8 : 0) | bitpos_);
            const int e_cba = cs.top_cba.pr();
            const int apm_in_stretch = (stretch(mixed) * 3 + top_c_out) >> 2;
            const int stretched = apm_in_stretch + 3072;
            const int lo = stretched / 192;
            const int fraction = stretched % 192;
            const int e0 = mixed;
            const int e1 = apm_c0_.p(lo, fraction, static_cast<std::size_t>(c0_));
            const int e2 = apm_c1_.p(lo, fraction, cx_c1);
            const int e3 = apm_match_.p(lo, fraction, cx_match);
            const int e4 = apm_c2_.p(lo, fraction, cx_c2);
            const int e5 = apm_byte_.p(lo, fraction, cx_byte);
            const int experts[7] = {e0, e1, e2, e3, e4, e5, e_cba};
            const int fs_set = (any_match ? 32 : 0) | ((agreement > 0) ? 16 : 0) | ((c0_ >= 16) ? 8 : 0) | bitpos_;
            const int probability16 = cs.fs.combine(fs_set, experts);
            if constexpr (EmitPr) {
                pr_ = post_.p(probability16, bitpos_);
            } else {
                post_.set_index(probability16, bitpos_);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 32-bit binary arithmetic coder with 31-bit probabilities.
class Encoder {
public:
    explicit Encoder(std::vector<std::uint8_t>& out) : out_(out) {}

    void code(int y, int probability31) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(probability31)) >> 31);
        if (y) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000U) == 0) {
            out_.push_back(static_cast<std::uint8_t>(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 255;
        }
    }

    void flush() {
        for (int i = 0; i < 4; ++i) {
            out_.push_back(static_cast<std::uint8_t>(x1_ >> 24));
            x1_ <<= 8;
        }
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    std::vector<std::uint8_t>& out_;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
};

class Decoder {
public:
    Decoder(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | next();
    }

    int code(int probability31) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(probability31)) >> 31);
        const int y = x_ <= xmid;
        if (y) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000U) == 0) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 255;
            x_ = (x_ << 8) | next();
        }
        return y;
    }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    friend struct Avx512Engine;
#endif
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
    std::uint32_t x_ = 0;

    std::uint32_t next() {
        if (pos_ == size_) throw std::runtime_error("truncated HCM3 arithmetic body");
        return data_[pos_++];
    }
};

// ---------------------------------------------------------------------------
// Whole-engine AVX-512F/DQ/BW/VL + BMI1/BMI2 + POPCNT specialization.
// All hot kernels are compiled under the same target so GCC/Clang inline the
// entire per-bit pipeline without cross-target call boundaries or YMM spills.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)

#define HALO_AVX512_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,bmi,bmi2,lzcnt,popcnt")))
#define HALO_AVX512_INLINE HALO_AVX512_TARGET __attribute__((always_inline)) inline
#define HALO_AVX512_NOINLINE HALO_AVX512_TARGET __attribute__((noinline))

struct Avx512Engine {
    HALO_AVX512_INLINE static __m512i mix64x8(__m512i x) {
        const __m512i c1 = _mm512_set1_epi64(static_cast<long long>(0x7fb5d329728ea185ULL));
        const __m512i c2 = _mm512_set1_epi64(static_cast<long long>(0x81dadef4bc2dd44dULL));
        x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
        x = _mm512_mullo_epi64(x, c1);
        x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
        x = _mm512_mullo_epi64(x, c2);
        x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 33));
        return x;
    }

    HALO_AVX512_INLINE static int squash_fast(int d) {
        d = std::clamp(d, -kStretchMax, kStretchMax);
        return tables().squash[d + kStretchMax];
    }

    HALO_AVX512_INLINE static int stretch_fast(int p16) {
        return tables().stretch[p16];
    }

    HALO_AVX512_INLINE static int sm_p(StateMap& sm, std::size_t cx) {
        sm.cx_ = cx;
        return static_cast<int>(sm.t_[cx] >> 16);
    }

    HALO_AVX512_INLINE static void sm_update(StateMap& sm, int y) {
        std::uint32_t& e = sm.t_[sm.cx_];
        const std::uint32_t n = e & 1023U;
        const std::int64_t p22 = e >> 10;
        const std::int64_t target = y ? ((1 << 22) - 1) : 0;
        const std::int64_t next = p22 + (((target - p22) * tables().reciprocal[n]) >> 16);
        e = (static_cast<std::uint32_t>(next) << 10) | (n < sm.limit_ ? n + 1 : n);
    }

    HALO_AVX512_INLINE static int apm_p(Apm& apm, int lo, std::uint32_t wl, std::uint32_t wh, std::size_t w_ge_96, std::size_t cx) {
        const std::size_t base = cx * 33 + static_cast<std::size_t>(lo);
        apm.idx_ = base + w_ge_96;
        const std::uint32_t mixed = (apm.t_[base] >> 10) * wl + (apm.t_[base + 1] >> 10) * wh;
        return std::clamp(static_cast<int>(mixed / 12288U), 1, 65535);
    }

    HALO_AVX512_INLINE static void apm_update(Apm& apm, int y) {
        std::uint32_t& cell = apm.t_[apm.idx_];
        const std::uint32_t count = cell & 1023U;
        const std::int64_t probability = cell >> 10;
        const std::int64_t target = y ? ((1 << 22) - 1) : 0;
        const std::int64_t next = probability +
            (((target - probability) * tables().apm_reciprocal[count]) >> 30);
        cell = (static_cast<std::uint32_t>(next) << 10) | std::min(count + 1, 255U);
    }

    HALO_AVX512_INLINE static int post_p(PostRefiner& post, int probability16, int bit_position) {
        const std::size_t idx = static_cast<std::size_t>(bit_position) * 65536 + static_cast<std::size_t>(probability16);
        post.idx_ = idx;
        const std::uint8_t v = post.pack_[idx];
        const std::uint32_t p16 = static_cast<std::uint32_t>(probability16);
        if (v != 0xffU) [[likely]] {
            const std::uint32_t ones = (p16 >> 1) + (v & 15U);
            const std::uint32_t d_idx = 1U - (p16 & 1U) + (v >> 4) + (v & 15U);
            return static_cast<int>((static_cast<std::uint64_t>(2U * ones + 1U) * tables().post_recip[d_idx]) >> 32);
        }
        const std::uint64_t cell = post.ov_get(static_cast<std::uint32_t>(idx));
        return PostRefiner::compute_p31(cell >> 32, cell & 0xffffffffU);
    }

    HALO_AVX512_INLINE static void post_update(PostRefiner& post, int y) {
        const std::size_t idx = post.idx_;
        const std::uint8_t v = post.pack_[idx];
        if (v != 0xffU) [[likely]] {
            if (y) {
                if ((v & 15U) < 14U) [[likely]] {
                    post.pack_[idx] = static_cast<std::uint8_t>(v + 1U);
                    return;
                }
            } else {
                if (v < 0xe0U) [[likely]] {
                    post.pack_[idx] = static_cast<std::uint8_t>(v + 16U);
                    return;
                }
            }
            post.promote_bin(idx, v, y);
            return;
        }
        post.ov_update_existing(static_cast<std::uint32_t>(idx), y);
    }

    HALO_AVX512_INLINE static std::uint8_t* ht_lookup(HashTable::SlotPair* __restrict__ pairs_base, int shift, std::uint64_t hash) {
        const std::size_t i0 = static_cast<std::size_t>(hash >> shift);
        auto& pair = pairs_base[i0 >> 1];
        std::uint8_t* s0 = pair.ways[i0 & 1].data();
        std::uint8_t* s1 = pair.ways[(i0 & 1) ^ 1].data();
        const auto check = static_cast<std::uint8_t>((hash >> 8) | 1);
        const std::uint8_t c0 = s0[0];
        const std::uint8_t c1 = s1[0];
        const std::uint8_t b0 = s0[1];
        const std::uint8_t b1 = s1[1];
        const int p0 = (b0 >> 4) + (b0 & 15);
        const int p1 = (b1 >> 4) + (b1 & 15);
        std::uint8_t* victim = (p0 <= p1) ? s0 : s1;
        const bool hit0 = (c0 == check);
        const bool hit1 = (c1 == check);
        std::uint8_t* ptr = hit1 ? s1 : victim;
        ptr = hit0 ? s0 : ptr;
        const __mmask8 miss_mask = static_cast<__mmask8>((hit0 | hit1) ? 0U : 3U);
        _mm_mask_storeu_epi64(ptr, miss_mask, _mm_cvtsi32_si128(check));
        return ptr;
    }

    HALO_AVX512_INLINE static int match_predict16(MatchModel& mm, int bitpos, std::int16_t* dst) {
        if (!mm.active_) {
            mm.expected_ = -1;
            dst[0] = 0;
            dst[1] = 0;
            mm.set_ = 0;
            return -1;
        }
        const int exp = (mm.predicted_ >> (7 - bitpos)) & 1;
        mm.expected_ = exp;
        mm.set_ = mm.active_set_;
        const int p = sm_p(mm.sm_, mm.sm_base_ + static_cast<std::size_t>(exp));
        dst[0] = static_cast<std::int16_t>(stretch_fast(p));
        dst[1] = exp ? mm.stretch_pos_ : mm.stretch_neg_;
        return exp;
    }

    HALO_AVX512_INLINE static void match_update_bit(MatchModel& mm, int y) {
        if (mm.active_) {
            sm_update(mm.sm_, y);
            if (y != mm.expected_) {
                mm.miss_in_byte_ = true;
                mm.active_ = false;
            }
        }
    }

    HALO_AVX512_NOINLINE static void prefetch_nibbles_early(const Predictor& p, int next_c0, std::uint64_t* lh) {
        const __m512i salt = _mm512_set1_epi64(static_cast<long long>(static_cast<std::uint64_t>(next_c0) * 0x9E3779B97F4A7C15ULL));
        for (int i = 0; i < kLanes; i += 8) {
            const __m512i h = _mm512_load_si512(p.hashes_.data() + i);
            _mm512_store_si512(lh + i, mix64x8(_mm512_add_epi64(h, salt)));
        }
        _mm512_store_si512(lh + 48, _mm512_setzero_si512());
        _mm512_store_si512(lh + 56, _mm512_setzero_si512());
        const int shift = 64 - p.table_.bits_;
        const auto* pairs_base = p.table_.pairs_.data();
        for (int i = 0; i < 12; ++i) {
            __builtin_prefetch(&pairs_base[(lh[i] >> shift) >> 1], 1, 1);
        }
    }

    HALO_AVX512_NOINLINE static void finish_lookup_nibbles(Predictor& p, const std::uint64_t* lh) {
        const int shift = 64 - p.table_.bits_;
        auto* __restrict__ pairs_base = p.table_.pairs_.data();
        constexpr int kPrefetchDist = 16;
        for (int i = 12; i < kPrefetchDist; ++i) {
            __builtin_prefetch(&pairs_base[(lh[i] >> shift) >> 1], 1, 1);
        }
#pragma GCC unroll 2
        for (int i = 0; i < kNumHashed; ++i) {
            __builtin_prefetch(&pairs_base[(lh[i + kPrefetchDist] >> shift) >> 1], 1, 1);
            p.slots_[i] = ht_lookup(pairs_base, shift, lh[i]);
        }
        ++p.seen_gen_;
        if (p.seen_gen_ == 0) [[unlikely]] {
            p.seen_gen_tbl_.fill(0);
            p.seen_gen_ = 1;
        }
        const std::uint16_t g = p.seen_gen_;
        const auto base_addr = reinterpret_cast<std::uintptr_t>(pairs_base);
        bool unique = true;
        for (int i = 0; i < kNumHashed; ++i) {
            const auto idx = static_cast<std::uint32_t>((reinterpret_cast<std::uintptr_t>(p.slots_[i]) - base_addr) >> 4);
            std::uint32_t h = (idx * 2654435761U) >> 22;
            for (;;) {
                if (p.seen_gen_tbl_[h] != g) {
                    p.seen_gen_tbl_[h] = g;
                    p.seen_idx_tbl_[h] = idx;
                    break;
                }
                if (p.seen_idx_tbl_[h] == idx) {
                    unique = false;
                    goto done_unique;
                }
                h = (h + 1) & 1023U;
            }
        }
    done_unique:
        p.slots_unique_ = unique;
        for (int i = 0; i < kNumHashed; ++i) p.st_[i] = p.slots_[i][1];
    }

    HALO_AVX512_INLINE static void write_and_read_slots(
        std::uint8_t* const* __restrict__ slots,
        const std::uint8_t* __restrict__ next_st,
        std::uint8_t* __restrict__ st_out,
        int node, int next_node) {
#pragma GCC unroll 4
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint8_t* __restrict__ s = slots[i];
            const std::uint8_t ns = s[next_node];
            s[node] = next_st[i];
            st_out[i] = ns;
        }
    }

    HALO_AVX512_INLINE static void write_slots_only(
        std::uint8_t* const* __restrict__ slots,
        const std::uint8_t* __restrict__ next_st,
        int node) {
#pragma GCC unroll 4
        for (int i = 0; i < kNumHashed; ++i) {
            slots[i][node] = next_st[i];
        }
    }

    HALO_AVX512_NOINLINE static void match_update_byte_avx512(
        MatchModel& mm, const std::uint8_t* buf, std::size_t pos, std::size_t bucket) {
        if (mm.ptr_ != 0) {
            if (!mm.miss_in_byte_ && buf[mm.ptr_] == buf[pos - 1]) {
                if (mm.len_ < 65535) ++mm.len_;
                if (mm.miss_distance_ < 127) ++mm.miss_distance_;
                if (mm.misses_ > 0 && mm.len_ >= 16) mm.misses_ = 0;
            } else {
                ++mm.misses_;
                mm.miss_distance_ = 0;
                mm.len_ >>= 2;
            }
            if (mm.misses_ > mm.max_misses_) {
                mm.ptr_ = 0;
                mm.len_ = 0;
                mm.misses_ = 0;
            } else {
                ++mm.ptr_;
            }
        }
        mm.miss_in_byte_ = false;
        if (pos >= static_cast<std::size_t>(mm.min_len_)) [[likely]] {
            std::uint32_t* bptr = mm.table_.data() + bucket;
            if (mm.ptr_ == 0 || mm.misses_ > 0 || mm.len_ < static_cast<std::uint32_t>(mm.min_len_)) {
                std::uint32_t best_ptr = 0;
                std::uint32_t best_len = std::max<std::uint32_t>(
                    static_cast<std::uint32_t>(mm.min_len_) - 1, mm.ptr_ != 0 ? mm.len_ : 0);
                const std::uint8_t last_byte = buf[pos - 1];
                for (int way = 0; way < MatchModel::kWays; ++way) {
                    const std::uint32_t candidate = bptr[way];
                    if (candidate == 0 || candidate >= pos || candidate == mm.ptr_) continue;
                    const std::uint32_t limit = std::min(MatchModel::kMaxVerify, candidate);
                    if (limit <= best_len) continue;
                    if (buf[candidate - 1 - best_len] != buf[pos - 1 - best_len]) continue;
                    if (buf[candidate - 1] != last_byte) continue;
                    std::uint32_t n = 0;
                    bool mismatched = false;
                    while (limit - n >= sizeof(std::uint64_t)) {
                        std::uint64_t a, b;
                        std::memcpy(&a, buf + candidate - n - sizeof(a), sizeof(a));
                        std::memcpy(&b, buf + pos - n - sizeof(b), sizeof(b));
                        if (a != b) {
                            n += static_cast<std::uint32_t>(std::countl_zero(a ^ b) >> 3);
                            mismatched = true;
                            break;
                        }
                        n += sizeof(a);
                    }
                    if (!mismatched) {
                        while (n < limit && buf[candidate - 1 - n] == buf[pos - 1 - n]) ++n;
                    }
                    if (n > best_len) {
                        best_len = n;
                        best_ptr = candidate;
                    }
                }
                if (best_ptr != 0) {
                    mm.ptr_ = best_ptr;
                    mm.len_ = best_len;
                    mm.misses_ = 0;
                }
            }
            if (bptr[0] != pos) {
                bptr[3] = bptr[2];
                bptr[2] = bptr[1];
                bptr[1] = bptr[0];
                bptr[0] = static_cast<std::uint32_t>(pos);
            }
        }
        mm.predicted_ = mm.ptr_ != 0 ? buf[mm.ptr_] : 0;
        mm.length_bucket_ = (mm.len_ < 16) ? static_cast<int>(mm.len_)
                                           : std::min(31, 11 + static_cast<int>(std::bit_width(mm.len_)));
        mm.active_ = (mm.ptr_ != 0);
        const int lbucket = mm.length_bucket_;
        const int misses = std::min<int>(mm.misses_, 3);
        mm.active_set_ = misses ? 1 + std::min(lbucket, 14) : 16 + std::min(lbucket, 15);
        const int distance = std::min(7, static_cast<int>(std::bit_width(mm.miss_distance_)));
        mm.sm_base_ = static_cast<std::uint32_t>(((misses * 32 + lbucket) * 8 + distance) * 2);
        const int raw_mag = std::min(lbucket * 96, kStretchMax);
        mm.stretch_pos_ = static_cast<std::int16_t>(raw_mag >> misses);
        mm.stretch_neg_ = static_cast<std::int16_t>((-raw_mag) >> misses);
    }

    HALO_AVX512_NOINLINE static void prepare_byte_and_prefetch(
        Predictor& p, const std::uint8_t* buf, std::size_t pos, std::uint64_t* lh) {
        const std::uint8_t c = buf[pos - 1];
        const auto prev1 = static_cast<std::uint8_t>(p.last8_);
        const auto prev2 = static_cast<std::uint16_t>(p.last8_);
        const auto last2_new = static_cast<std::uint16_t>((p.last8_ << 8) | c);
        const auto key_prev3 = static_cast<std::size_t>(mix64(p.last8_ & 0xffffff) >> 48);
        const auto last3_new = ((p.last8_ << 8) | c) & 0xffffff;
        const auto key_cur3 = static_cast<std::size_t>(mix64(last3_new) >> 48);
        __builtin_prefetch(&p.indirect2_[prev2], 1, 1);
        __builtin_prefetch(&p.indirect2_[last2_new], 0, 1);
        __builtin_prefetch(&p.indirect3_[key_prev3], 1, 1);
        __builtin_prefetch(&p.indirect3_[key_cur3], 0, 1);

        // Single-loop branchless update_runs(c) with padded run_entries_[64] (no split-loop branch!).
        {
            constexpr int kPrefetchDist = 12;
#pragma GCC unroll 1
            for (int i = 0; i < kPrefetchDist; ++i) __builtin_prefetch(p.run_entries_[i], 1, 1);
#pragma GCC unroll 2
            for (int i = 0; i < kNumHashed; ++i) {
                __builtin_prefetch(p.run_entries_[i + kPrefetchDist], 1, 1);
                std::uint32_t& ref = *p.run_entries_[i];
                const std::uint32_t e = ref;
                const std::uint32_t count = e & 255U;
                const std::uint32_t expect_hi = (p.run_checks_[i] << 8) | c;
                const bool same = ((e >> 8) == expect_hi) & (count != 0);
                const std::uint32_t inc = e + static_cast<std::uint32_t>(count < 255U);
                const std::uint32_t fresh = (expect_hi << 8) | 1U;
                ref = same ? inc : fresh;
            }
        }

        p.hist3_ = (p.hist3_ << 8) | (p.hist2_ >> 56);
        p.hist2_ = (p.hist2_ << 8) | (p.last8_ >> 56);
        const std::uint64_t last8 = (p.last8_ << 8) | c;
        p.last8_ = last8;
        const int cls = kCharClass[c];
        p.c1_c2_class_ = (cls * 8 + kCharClass[prev1]) * 8;
        p.c1_c2_hash_ = static_cast<unsigned>((static_cast<unsigned>(prev1) << 8) | c) * 0x9E3779B1U;

        if (pos >= 8) [[likely]] {
            p.hashes_[0] = (last8 & 0xffULL) ^ kOrderConstXor[0];
            p.hashes_[1] = (last8 & 0xffffULL) ^ kOrderConstXor[1];
            p.hashes_[2] = (last8 & 0xffffffULL) ^ kOrderConstXor[2];
            p.hashes_[3] = (last8 & 0xffffffffULL) ^ kOrderConstXor[3];
            p.hashes_[4] = (last8 & 0xffffffffffULL) ^ kOrderConstXor[4];
            p.hashes_[5] = (last8 & 0xffffffffffffULL) ^ kOrderConstXor[5];
            p.hashes_[6] = (last8 & 0xffffffffffffffULL) ^ kOrderConstXor[6];
            p.hashes_[7] = last8 ^ kOrderConstXor[7];
        } else {
            const std::uint64_t pos_tag = static_cast<std::uint64_t>(pos) << 40;
            for (int i = 0; i < kNumOrders; ++i) {
                const int order = kOrders[i];
                const std::uint64_t low = order >= 8 ? last8 : (last8 & ((1ULL << (8 * order)) - 1));
                p.hashes_[i] = low ^ kOrderConstXor[i] ^ (pos < static_cast<std::size_t>(order) ? pos_tag : 0);
            }
        }

        const std::uint8_t flags = kByteFlags[c];
        const bool alnum = (flags & 1) != 0;
        const bool upper = (flags & 2) != 0;
        const bool digit = (flags & 4) != 0;
        const std::uint8_t lower = kToLower[c];
        const bool camel_boundary = upper && prev1 >= 'a' && prev1 <= 'z';
        if (c == '_' || camel_boundary || !alnum) p.segment_ = 0;
        if (alnum && c != '_') {
            p.segment_ = (p.segment_ + lower + 1) * 0x2F0F3D51ULL;
        }
        p.word_len_ = alnum ? std::min(p.word_len_ + 1, 255U) : 0U;
        if (!alnum && c > ' ') p.last_token_ = c;
        if (c == '\n') p.line_prefix_ = 0;
        else if (pos - p.line_start_ <= 12) p.line_prefix_ = (p.line_prefix_ + c + 1) * 257;
        const unsigned nf = flags >> 4;
        p.number_format_ = nf ? (((p.number_format_ << 3) | nf) & 0xffffU) : 0U;
        if (alnum) {
            if (p.word_ == 0) {
                p.previous_gap_ = p.word_gap_;
                p.word_gap_ = p.gap_;
                p.gap_ = 0;
            }
        } else {
            const auto normalized = c <= ' ' ? static_cast<std::uint8_t>(' ') : c;
            if (prev1 != c || c > ' ') p.gap_ = (p.gap_ + normalized + 1) * 257;
            if (p.word_ != 0) p.line_words_ = std::min(p.line_words_ + 1, 63U);
        }
        if (c == '\n') {
            p.line_words_ = 0;
            p.previous_line_token_ = p.line_token_;
        }
        if (alnum) {
            p.word_ = (p.word_ + lower + 1) * 0x2F0F3D51ULL;
        } else if (p.word_ != 0) {
            if (!p.line_token_done_) p.line_token_ = p.word_;
            p.prev_word2_ = p.prev_word_;
            p.prev_word_ = p.word_;
            p.word_ = 0;
            p.line_token_done_ = true;
        }
        if (c == '\n') {
            p.line_token_ = 0;
            p.line_token_done_ = false;
        }
        p.lower4_ = (p.lower4_ << 8) | lower;
        p.class_hist_ = ((p.class_hist_ << 3) | static_cast<std::uint32_t>(cls)) & 0xffffffU;
        {
            const int category = cls == 2 ? '0' : cls == 3 ? 'A' : cls == 4 ? 'a' : c >= 128 ? 128 : c;
            const bool collapsible = (cls >= 2 && cls <= 4);
            p.category_collapsed_ = collapsible && category == p.previous_category_;
            if (!p.category_collapsed_) {
                p.category_hi_ = (p.category_hi_ << 8) | (p.category_lo_ >> 56);
                p.category_lo_ = (p.category_lo_ << 8) | static_cast<unsigned>(category);
            }
            p.previous_category_ = category;
        }
        if (digit) {
            if (p.number_len_ == 0) p.before_number_ = prev1;
            if (p.number_len_ < 255) ++p.number_len_;
        } else {
            p.number_len_ = 0;
        }
        p.indirect3_[key_prev3] = static_cast<std::uint16_t>((p.indirect3_[key_prev3] << 8) | c);
        const std::uint16_t follow3 = p.indirect3_[key_cur3];
        p.hashes_[kNumOrders + 10] = p.word_ + p.prev_word_ * 0x9E3779B97F4A7C15ULL + p.prev_word2_ * 0xC2B2AE3D27D4EB4FULL + (31ULL << 58);
        p.hashes_[kNumOrders + 11] = p.lower4_ | (32ULL << 58);
        p.hashes_[kNumOrders + 12] = p.line_token_ ^ (static_cast<std::uint64_t>(std::min<std::size_t>(pos - p.line_start_, 63)) << 50) ^ (static_cast<std::uint64_t>(c) << 42) ^ (33ULL << 58);
        p.hashes_[kNumOrders + 13] = p.class_hist_ | (static_cast<std::uint64_t>(c) << 24) | (34ULL << 58);
        p.hashes_[kNumOrders + 14] = last3_new | (static_cast<std::uint64_t>(follow3) << 24) | (35ULL << 58);
        p.hashes_[kNumOrders + 15] = static_cast<std::uint64_t>(std::min(p.number_len_, 15)) | (static_cast<std::uint64_t>(p.before_number_) << 8) |
                                     (static_cast<std::uint64_t>(c) << 16) | (36ULL << 58);
        if (c == '\n') {
            p.prev_line_start_ = p.line_start_;
            p.prev_line_len_ = pos - p.line_start_;
            p.line_start_ = pos;
        }
        const std::size_t column = pos - p.line_start_;
        const std::uint8_t above = column < p.prev_line_len_ ? buf[p.prev_line_start_ + column] : 0;
        p.hashes_[kNumOrders + 0] = p.word_ ^ (static_cast<std::uint64_t>(alnum ? 0 : c) << 48) ^ (21ULL << 58);
        p.hashes_[kNumOrders + 1] = p.word_ * 0x9E3779B97F4A7C15ULL + p.prev_word_ + (22ULL << 58);
        p.hashes_[kNumOrders + 2] = (static_cast<std::uint64_t>(above) << 16) | (std::min<std::size_t>(column, 255) << 8) | (23ULL << 58);
        p.hashes_[kNumOrders + 3] = (static_cast<std::uint64_t>(above) << 8) | c | (24ULL << 58);

        p.indirect1_[prev1] = static_cast<std::uint16_t>((p.indirect1_[prev1] << 8) | c);
        p.indirect2_[prev2] = static_cast<std::uint16_t>((p.indirect2_[prev2] << 8) | c);
        p.hashes_[kNumOrders + 4] = c | (static_cast<std::uint64_t>(p.indirect1_[c]) << 8) | (25ULL << 58);
        p.hashes_[kNumOrders + 5] = last2_new | (static_cast<std::uint64_t>(p.indirect2_[last2_new]) << 16) | (26ULL << 58);
        p.hashes_[kNumOrders + 6] = ((last8 >> 8) & 0xffff) | (27ULL << 58);
        p.hashes_[kNumOrders + 7] = ((last8 >> 16) & 0xffff) | (28ULL << 58);

        const bool was_in_string = p.in_string_;
        if (p.in_string_) {
            if (p.escape_) p.escape_ = false;
            else if (c == '\\') p.escape_ = true;
            else if (c == '"') p.in_string_ = false;
        } else if (c == '"') {
            p.in_string_ = true;
        } else if (c == '{' || c == '[' || c == '(') {
            if (p.depth_ < 32) p.openers_[p.depth_] = c;
            if (p.depth_ < 255) ++p.depth_;
        } else if ((c == '}' || c == ']' || c == ')') && p.depth_ > 0) {
            --p.depth_;
        }
        const std::uint8_t opener = p.depth_ > 0 ? p.openers_[std::min(p.depth_, 32) - 1] : 0;
        if (c == '\n') {
            p.indent_ = 0;
            p.counting_indent_ = true;
        } else if (p.counting_indent_ && (c == ' ' || c == '\t')) {
            ++p.indent_;
        } else {
            p.counting_indent_ = false;
        }
        p.hashes_[kNumOrders + 8] = static_cast<std::uint64_t>(std::min(p.depth_, 63)) | (static_cast<std::uint64_t>(opener) << 8) |
                                    (static_cast<std::uint64_t>(p.in_string_) << 16) | (static_cast<std::uint64_t>(c) << 24) | (29ULL << 58);
        p.hashes_[kNumOrders + 9] = static_cast<std::uint64_t>(std::min(p.indent_, 63)) | (static_cast<std::uint64_t>(p.counting_indent_) << 6) |
                                    (static_cast<std::uint64_t>(last2_new) << 8) | (30ULL << 58);

        if (!was_in_string && p.in_string_) {
            p.string_hash_ = 0;
        } else if (was_in_string && !p.in_string_) {
            p.last_string_ = p.string_hash_;
        } else if (p.in_string_) {
            p.string_hash_ = (p.string_hash_ + c + 1) * 0x9E3779B97F4A7C15ULL;
        }
        if (!p.in_string_ && c == ':') {
            p.json_key_ = p.last_string_;
            p.value_hash_ = 0;
        } else if (!p.in_string_ && (c == ',' || c == '}' || c == ']' || c == '\n')) {
            p.value_hash_ = 0;
        } else {
            p.value_hash_ = (p.value_hash_ + c + 1) * 0xC2B2AE3D27D4EB4FULL;
        }
        p.hashes_[kNumOrders + 16] = p.line_token_ * 0x9E3779B97F4A7C15ULL + p.word_ + (38ULL << 58);
        p.hashes_[kNumOrders + 17] = p.line_token_ ^ (static_cast<std::uint64_t>(std::min(p.indent_, 63)) << 50) ^ (39ULL << 58);
        p.hashes_[kNumOrders + 18] = p.json_key_ * 0x9E3779B97F4A7C15ULL + p.value_hash_ + (40ULL << 58);
        p.hashes_[kNumOrders + 19] = 44ULL << 58;
        p.hashes_[kFirstDiscovered + 0] = p.segment_ ^ kDiscSeed0;
        p.hashes_[kFirstDiscovered + 1] = ((static_cast<std::uint64_t>(opener) << 8) ^
                                           (static_cast<std::uint64_t>(p.last_token_) << 16) ^ last2_new) ^ kDiscSeed1;
        p.hashes_[kFirstDiscovered + 2] = (p.line_prefix_ ^ (last8 & 0xffff)) ^ kDiscSeed2;
        p.hashes_[kFirstDiscovered + 3] = (p.json_key_ ^ p.word_) ^ kDiscSeed3;
        p.hashes_[kFirstDiscovered + 4] = (p.prev_word2_ ^ p.word_) ^ kDiscSeed4;
        p.hashes_[kFirstDiscovered + 5] = (static_cast<std::uint64_t>(std::min(p.word_len_, 31U)) | (p.prev_word_ << 5)) ^ kDiscSeed5;
        p.hashes_[kFirstDiscovered + 6] = (static_cast<std::uint64_t>(p.number_format_) ^
                                           (static_cast<std::uint64_t>(p.before_number_) << 32)) ^ kDiscSeed6;
        const std::uint64_t cat_flag = static_cast<std::uint64_t>(p.category_collapsed_) << 57;
        p.hashes_[kFirstDiscovered + 7 + 0] = (p.category_lo_ & 0xffffULL) ^ cat_flag ^ kCatSeeds[0];
        p.hashes_[kFirstDiscovered + 7 + 1] = (p.category_lo_ & 0xffffffffULL) ^ cat_flag ^ kCatSeeds[1];
        p.hashes_[kFirstDiscovered + 7 + 2] = (p.category_lo_ & 0xffffffffffffULL) ^ cat_flag ^ kCatSeeds[2];
        p.hashes_[kFirstDiscovered + 7 + 3] = p.category_lo_ ^ cat_flag ^ kCatSeeds[3];
        p.hashes_[kFirstDiscovered + 7 + 4] = (p.category_lo_ ^ mix64(p.category_hi_ & 0xffffffffULL)) ^ cat_flag ^ kCatSeeds[4];
        p.hashes_[kFirstDiscovered + 7 + 5] = ((p.category_lo_ & 0xffffffffffffffULL) ^ ((last8 & 0xffff) * 0x9E3779B97F4A7C15ULL)) ^ cat_flag ^ kCatSeeds[5];
        p.hashes_[kFirstDiscovered + 7 + 6] = ((p.category_lo_ & 0xffffffffffULL) ^ ((last8 & 0xffffff) * 0xC2B2AE3D27D4EB4FULL)) ^ cat_flag ^ kCatSeeds[6];

        p.hashes_[kBaseHashed] = (p.word_ ^ p.word_gap_ * 0x9E3779B97F4A7C15ULL ^
                                  (p.word_ == 0 ? p.gap_ : p.previous_gap_)) ^ kGapSeed;
        p.hashes_[kBaseHashed + 1] = (p.previous_line_token_ ^ p.word_ * 0x9E3779B97F4A7C15ULL ^
            (static_cast<std::uint64_t>(std::min(p.line_words_, 15U)) << 48)) ^ kLineWordSeed;

        // Unrolled fused 4-model match hash computation + parallel bucket prefetches.
        std::size_t b_short = 0, b_small = 0, b_med = 0, b_long = 0;
        if (pos >= 32) [[likely]] {
            constexpr std::uint64_t kMul = 0x9E3779B97F4A7C15ULL;
            const std::uint8_t* tail = buf + pos;
            std::uint64_t h = 0;
            h = (h + tail[-1] + 1) * kMul;
            h = (h + tail[-2] + 1) * kMul;
            h = (h + tail[-3] + 1) * kMul;
            h = (h + tail[-4] + 1) * kMul;
            b_short = p.short_match_.bucket_for_hash(h); p.short_match_.prefetch_bucket(b_short);
            h = (h + tail[-5] + 1) * kMul;
            h = (h + tail[-6] + 1) * kMul;
            h = (h + tail[-7] + 1) * kMul;
            h = (h + tail[-8] + 1) * kMul;
            b_small = p.small_match_.bucket_for_hash(h); p.small_match_.prefetch_bucket(b_small);
            for (int i = 9; i <= 16; ++i) h = (h + tail[-i] + 1) * kMul;
            b_med = p.medium_match_.bucket_for_hash(h); p.medium_match_.prefetch_bucket(b_med);
            for (int i = 17; i <= 32; ++i) h = (h + tail[-i] + 1) * kMul;
            b_long = p.long_match_.bucket_for_hash(h); p.long_match_.prefetch_bucket(b_long);
        } else if (pos >= 4) {
            std::uint64_t h = 0;
            for (std::size_t i = 1; i <= pos; ++i) {
                h = (h + buf[pos - i] + 1) * 0x9E3779B97F4A7C15ULL;
                if (i == 4) { b_short = p.short_match_.bucket_for_hash(h); p.short_match_.prefetch_bucket(b_short); }
                else if (i == 8) { b_small = p.small_match_.bucket_for_hash(h); p.small_match_.prefetch_bucket(b_small); }
                else if (i == 16) { b_med = p.medium_match_.bucket_for_hash(h); p.medium_match_.prefetch_bucket(b_med); }
            }
        }
        match_update_byte_avx512(p.long_match_, buf, pos, b_long);
        match_update_byte_avx512(p.short_match_, buf, pos, b_short);
        match_update_byte_avx512(p.medium_match_, buf, pos, b_med);
        match_update_byte_avx512(p.small_match_, buf, pos, b_small);

        int sequence = p.long_match_.predicted_sequence(buf, pos);
        if (sequence == 65536) sequence = p.short_match_.predicted_sequence(buf, pos);
        p.hashes_[kNumOrders + 20] = static_cast<std::uint64_t>(sequence) | (45ULL << 58);
        p.hashes_[kNumOrders + 21] = static_cast<std::uint64_t>(sequence) | (static_cast<std::uint64_t>(c) << 17) | (46ULL << 58);

        const __m512i rkey = _mm512_set1_epi64(static_cast<long long>(0x5bd1e9955bd1e995ULL));
        const __m512i nsalt = _mm512_set1_epi64(static_cast<long long>(0x9E3779B97F4A7C15ULL));
        alignas(64) std::uint64_t rh[kLanes];
#pragma GCC unroll 1
        for (int i = 0; i < kLanes; i += 8) {
            const __m512i raw = _mm512_load_si512(p.hashes_.data() + i);
            const __m512i h = mix64x8(raw);
            _mm512_store_si512(p.hashes_.data() + i, h);
            _mm512_store_si512(rh + i, mix64x8(_mm512_xor_si512(h, rkey)));
            _mm512_store_si512(lh + i, mix64x8(_mm512_add_epi64(h, nsalt)));
        }
        _mm512_store_si512(lh + 48, _mm512_setzero_si512());
        _mm512_store_si512(lh + 56, _mm512_setzero_si512());
        const int rshift = 64 - p.run_bits_;
        const int tshift = 64 - p.table_.bits_;
        std::uint32_t* runs = p.runs_.data();
        const auto* pairs_base = p.table_.pairs_.data();
#pragma GCC unroll 2
        for (int i = 0; i < kNumHashed; ++i) {
            p.run_entries_[i] = runs + (rh[i] >> rshift);
            p.run_checks_[i] = static_cast<std::uint32_t>(rh[i] & 0xffffU);
        }
        // Start prefetching first batch of runs_ + table_ BEFORE learn_bit (~400 cycles of overlap!).
#pragma GCC unroll 1
        for (int i = 0; i < 6; ++i) {
            __builtin_prefetch(p.run_entries_[i], 0, 1);
            __builtin_prefetch(&pairs_base[(lh[i] >> tshift) >> 1], 1, 1);
        }
    }

    HALO_AVX512_NOINLINE static void finish_runs_and_nibbles(Predictor& p, const std::uint64_t* lh) {
        const int tshift = 64 - p.table_.bits_;
        auto* __restrict__ pairs_base = p.table_.pairs_.data();
        for (int i = 6; i < 10; ++i) {
            __builtin_prefetch(p.run_entries_[i], 0, 1);
            __builtin_prefetch(&pairs_base[(lh[i] >> tshift) >> 1], 1, 1);
        }
#pragma GCC unroll 2
        for (int i = 0; i < kNumHashed; ++i) {
            __builtin_prefetch(p.run_entries_[i + 10], 0, 1);
            __builtin_prefetch(&pairs_base[(lh[i + 10] >> tshift) >> 1], 1, 1);
            p.run_values_[i] = *p.run_entries_[i];
            p.slots_[i] = ht_lookup(pairs_base, tshift, lh[i]);
        }
        ++p.seen_gen_;
        if (p.seen_gen_ == 0) [[unlikely]] {
            p.seen_gen_tbl_.fill(0);
            p.seen_gen_ = 1;
        }
        const std::uint16_t g = p.seen_gen_;
        const auto base_addr = reinterpret_cast<std::uintptr_t>(pairs_base);
        bool unique = true;
        for (int i = 0; i < kNumHashed; ++i) {
            const auto idx = static_cast<std::uint32_t>((reinterpret_cast<std::uintptr_t>(p.slots_[i]) - base_addr) >> 4);
            std::uint32_t h = (idx * 2654435761U) >> 22;
            for (;;) {
                if (p.seen_gen_tbl_[h] != g) {
                    p.seen_gen_tbl_[h] = g;
                    p.seen_idx_tbl_[h] = idx;
                    break;
                }
                if (p.seen_idx_tbl_[h] == idx) {
                    unique = false;
                    goto done_unique2;
                }
                h = (h + 1) & 1023U;
            }
        }
    done_unique2:
        p.slots_unique_ = unique;
        for (int i = 0; i < kNumHashed; ++i) p.st_[i] = p.slots_[i][1];

        // Precompute per-byte run invariants once per byte (valid across all 8 bits!).
        const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i c255 = _mm512_set1_epi32(255);
        const __m512i c31 = _mm512_set1_epi32(31);
        std::uint64_t active = 0;
        for (int v = 0; v < 3; ++v) {
            const __mmask16 valid_lanes = (v == 2) ? static_cast<__mmask16>(0x3fffU) : static_cast<__mmask16>(0xffffU);
            const __m512i lane = _mm512_add_epi32(iota, _mm512_set1_epi32(16 * v));
            const __m512i rv = _mm512_load_si512(p.run_values_.data() + 16 * v);
            const __m512i chk = _mm512_load_si512(p.run_checks_.data() + 16 * v);
            const __mmask16 m1 = _mm512_mask_cmpeq_epi32_mask(valid_lanes, _mm512_srli_epi32(rv, 16), chk);
            const __mmask16 act = _mm512_mask_test_epi32_mask(m1, rv, c255);
            active |= static_cast<std::uint64_t>(act) << (16 * v);
            const __m512i cnt = _mm512_min_epu32(_mm512_and_si512(rv, c255), c31);
            const __m512i rbase = _mm512_or_si512(lane, _mm512_slli_epi32(cnt, 7));
            _mm512_store_si512(p.rsm_base_.data() + 16 * v, rbase);
        }
        p.run_mask_ = active;
    }

    HALO_AVX512_INLINE static void predict_contexts16(Predictor& p, int bitpos, std::int16_t* in16) {
        const int* stretch_tab = reinterpret_cast<const int*>(tables().stretch.data());
        const int* smp = reinterpret_cast<const int*>(p.sm_.data());
        const int* rsp = reinterpret_cast<const int*>(p.rsm_.data());
        const __m512i zero = _mm512_setzero_si512();
        const __m256i zero256 = _mm256_setzero_si256();
        const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i c15 = _mm512_set1_epi32(15);
        const __m512i c64 = _mm512_set1_epi32(64);
        const __m512i c32768 = _mm512_set1_epi32(32768);
        const __m128i sh_exp6 = _mm_cvtsi32_si128(9 - bitpos);
        const std::uint64_t rm_all = p.run_mask_;

        // Phase 1: Issue ALL sm_ and active rsm_ gathers back-to-back (using pre-validated p.run_mask_!).
        __m512i e_v[3], re_v[3];
        __mmask16 det_v[3], act_v[3];
        for (int v = 0; v < 3; ++v) {
            const __mmask16 valid_lanes = (v == 2) ? static_cast<__mmask16>(0x3fffU) : static_cast<__mmask16>(0xffffU);
            const __m512i lane = _mm512_add_epi32(iota, _mm512_set1_epi32(16 * v));
            const __m512i s = _mm512_cvtepu8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(p.st_.data() + 16 * v)));
            const __m512i idx = _mm512_or_si512(lane, _mm512_slli_epi32(s, 6));
            _mm512_store_si512(p.sm_idx_.data() + 16 * v, idx);
            e_v[v] = _mm512_i32gather_epi32(idx, smp, 4);
            _mm512_store_si512(p.sm_e_.data() + 16 * v, e_v[v]);

            const __mmask16 nz = _mm512_test_epi32_mask(s, s);
            const __mmask16 z_hi = _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(s, 4), zero);
            const __mmask16 z_lo = _mm512_cmpeq_epi32_mask(_mm512_and_si512(s, c15), zero);
            det_v[v] = static_cast<__mmask16>(nz & (z_hi | z_lo) & valid_lanes);

            const __mmask16 act = static_cast<__mmask16>((rm_all >> (16 * v)) & 0xffffU);
            act_v[v] = act;
            if (act != 0) {
                const __m512i rbase = _mm512_load_si512(p.rsm_base_.data() + 16 * v);
                const __m512i rv = _mm512_load_si512(p.run_values_.data() + 16 * v);
                const __m512i ridx = _mm512_ternarylogic_epi32(rbase, _mm512_srl_epi32(rv, sh_exp6), c64, 0xf8);
                _mm512_store_si512(p.rsm_idx_.data() + 16 * v, ridx);
                re_v[v] = _mm512_mask_i32gather_epi32(zero, act, ridx, rsp, 4);
                _mm512_store_si512(p.rsm_e_.data() + 16 * v, re_v[v]);
            }
        }

        // Phase 2: Immediately emit plane_a, plane_b, and plane_c per chunk.
        for (int v = 0; v < 3; ++v) {
            const __m512i pr = _mm512_srli_epi32(e_v[v], 16);
            const __m256i pa = _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_sub_epi32(pr, c32768), 4));
            const __m256i pb = (det_v[v] != 0)
                ? _mm512_cvtepi32_epi16(_mm512_mask_i32gather_epi32(zero, det_v[v], pr, stretch_tab, 2))
                : zero256;
            const __m256i pc = (act_v[v] != 0)
                ? _mm512_cvtepi32_epi16(_mm512_mask_i32gather_epi32(zero, act_v[v], _mm512_srli_epi32(re_v[v], 16), stretch_tab, 2))
                : zero256;
            if (v < 2) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(in16 + 16 * v), pa);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(in16 + kNumHashed + 16 * v), pb);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(in16 + 2 * kNumHashed + 16 * v), pc);
            } else {
                const __mmask16 m14 = static_cast<__mmask16>(0x3fffU);
                _mm256_mask_storeu_epi16(in16 + 32, m14, pa);
                _mm256_mask_storeu_epi16(in16 + kNumHashed + 32, m14, pb);
                _mm256_mask_storeu_epi16(in16 + 2 * kNumHashed + 32, m14, pc);
            }
        }
    }

    HALO_AVX512_INLINE static void update_contexts(Predictor& p, int y, bool load_next_st) {
        const int* recip = reinterpret_cast<const int*>(tables().reciprocal.data());
        const __m512i zero = _mm512_setzero_si512();
        const __m512i target = _mm512_set1_epi32(y ? ((1 << 22) - 1) : 0);
        const __m512i c31 = _mm512_set1_epi32(31);
        const __m512i c64 = _mm512_set1_epi32(64);
        const __m512i c1023 = _mm512_set1_epi32(1023);
        const __m512i one = _mm512_set1_epi32(1);
        const __m512i c3u30 = _mm512_set1_epi32(static_cast<int>(3U << 30));

        alignas(64) std::uint32_t out[kLanes];
        for (int v = 0; v < 3; ++v) {
            const __m512i e = _mm512_load_si512(p.sm_e_.data() + 16 * v);
            __m512i n = _mm512_and_si512(e, c1023);
            __mmask16 cond = y ? _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(e, 30), zero)
                               : _mm512_cmpgt_epu32_mask(e, c3u30);
            cond &= _mm512_cmpgt_epi32_mask(n, c31);
            n = _mm512_mask_srli_epi32(n, cond, n, 1);
            const __m512i p22 = _mm512_srli_epi32(e, 10);
            const __m512i diff = _mm512_sub_epi32(target, p22);
            const __m512i r = _mm512_i32gather_epi32(n, recip, 4);
            const __m512i pe = _mm512_srli_epi64(_mm512_mul_epi32(diff, r), 16);
            const __m512i po = _mm512_slli_epi64(_mm512_srli_epi64(_mm512_mul_epi32(_mm512_srli_epi64(diff, 32), _mm512_srli_epi64(r, 32)), 16), 32);
            const __m512i delta = _mm512_mask_mov_epi32(pe, static_cast<__mmask16>(0xaaaaU), po);
            const __m512i next = _mm512_add_epi32(p22, delta);
            const __m512i count = _mm512_min_epu32(_mm512_add_epi32(n, one), c1023);
            _mm512_store_si512(out + 16 * v, _mm512_or_si512(_mm512_slli_epi32(next, 10), count));
        }
        std::uint32_t* __restrict__ smp = p.sm_.data();
        const std::uint32_t* __restrict__ smi = p.sm_idx_.data();
#pragma GCC unroll 4
        for (int i = 0; i < kNumHashed; ++i) smp[smi[i]] = out[i];

        // Vectorized rsm_ update from L1-cached rsm_e_ with masked AVX-512 scatter + incremental run_mask_ filter!
        const std::uint64_t rm_all = p.run_mask_;
        if (rm_all != 0) {
            int* __restrict__ rsmp = reinterpret_cast<int*>(p.rsm_.data());
            std::uint64_t next_rm = 0;
            for (int v = 0; v < 3; ++v) {
                const __mmask16 m = static_cast<__mmask16>((rm_all >> (16 * v)) & 0xffffU);
                if (m == 0) continue;
                const __m512i e = _mm512_load_si512(p.rsm_e_.data() + 16 * v);
                const __m512i ridx = _mm512_load_si512(p.rsm_idx_.data() + 16 * v);
                const __mmask16 exp1 = _mm512_mask_test_epi32_mask(m, ridx, c64);
                const __mmask16 keep = y ? exp1 : static_cast<__mmask16>(m ^ exp1);
                next_rm |= static_cast<std::uint64_t>(keep) << (16 * v);
                const __m512i n = _mm512_and_si512(e, c1023);
                const __m512i p22 = _mm512_srli_epi32(e, 10);
                const __m512i diff = _mm512_sub_epi32(target, p22);
                const __m512i r = _mm512_mask_i32gather_epi32(zero, m, n, recip, 4);
                const __m512i pe = _mm512_srli_epi64(_mm512_mul_epi32(diff, r), 16);
                const __m512i po = _mm512_slli_epi64(_mm512_srli_epi64(_mm512_mul_epi32(_mm512_srli_epi64(diff, 32), _mm512_srli_epi64(r, 32)), 16), 32);
                const __m512i delta = _mm512_mask_mov_epi32(pe, static_cast<__mmask16>(0xaaaaU), po);
                const __m512i next = _mm512_add_epi32(p22, delta);
                const __m512i count = _mm512_min_epu32(_mm512_add_epi32(n, one), c1023);
                const __m512i ne = _mm512_or_si512(_mm512_slli_epi32(next, 10), count);
                _mm512_mask_i32scatter_epi32(rsmp, m, ridx, ne, 4);
            }
            p.run_mask_ = next_rm;
        }

        // Update nibble-tree bit history states AND fuse next-bit st_ load with __restrict__!
        const int node = p.node_;
        const int next_node = (node << 1) | y;
        std::uint32_t rng = p.rng_;
        if (p.slots_unique_) [[likely]] {
            const __m512i sv = _mm512_load_si512(p.st_.data());
            const __m512i c0f = _mm512_set1_epi8(15);
            const __m512i c1 = _mm512_set1_epi8(1);
            const __m512i lo = _mm512_and_si512(sv, c0f);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(sv, 4), c0f);
            const __m128i lut128 = _mm_setr_epi8(0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 11, 12, 13);
            const __m512i lut = _mm512_broadcast_i32x4(lut128);
            __m512i next_v;
            std::uint64_t need_rng;
            if (y) {
                const __m512i grown = _mm512_min_epu8(_mm512_add_epi8(lo, c1), c0f);
                const __m512i halved = _mm512_slli_epi16(_mm512_shuffle_epi8(lut, hi), 4);
                next_v = _mm512_or_si512(halved, grown);
                const __mmask64 ge8 = _mm512_cmpge_epu8_mask(lo, _mm512_set1_epi8(8));
                const __mmask64 lt15 = _mm512_cmplt_epu8_mask(lo, c0f);
                need_rng = static_cast<std::uint64_t>(ge8 & lt15) & ((std::uint64_t{1} << kNumHashed) - 1);
            } else {
                const __m512i grown = _mm512_slli_epi16(_mm512_min_epu8(_mm512_add_epi8(hi, c1), c0f), 4);
                const __m512i halved = _mm512_shuffle_epi8(lut, lo);
                next_v = _mm512_or_si512(grown, halved);
                const __mmask64 ge8 = _mm512_cmpge_epu8_mask(hi, _mm512_set1_epi8(8));
                const __mmask64 lt15 = _mm512_cmplt_epu8_mask(hi, c0f);
                need_rng = static_cast<std::uint64_t>(ge8 & lt15) & ((std::uint64_t{1} << kNumHashed) - 1);
            }
            alignas(64) std::uint8_t next_st[64];
            _mm512_store_si512(next_st, next_v);
            const int dec = y ? 1 : 16;
            while (need_rng) {
                const int i = std::countr_zero(need_rng);
                need_rng &= need_rng - 1;
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                const int bucket = y ? (p.st_[i] & 15) : (p.st_[i] >> 4);
                next_st[i] = static_cast<std::uint8_t>(next_st[i] - (((rng & kBucketStepMask[bucket]) != 0) ? dec : 0));
            }
            if (load_next_st) {
                write_and_read_slots(p.slots_.data(), next_st, p.st_.data(), node, next_node);
            } else {
                write_slots_only(p.slots_.data(), next_st, node);
            }
        } else {
            const std::uint16_t* trans = kStateTransitions.data() + (y ? 256 : 0);
            const int dec = y ? 1 : 16;
            for (int i = 0; i < kNumHashed; ++i) {
                std::uint8_t& state = p.slots_[i][node];
                const auto tr = trans[state];
                const std::uint32_t mask = tr >> 8;
                int next = tr & 255;
                if (mask != 0) {
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    next -= ((rng & mask) != 0) ? dec : 0;
                }
                state = static_cast<std::uint8_t>(next);
            }
            if (load_next_st) {
                for (int i = 0; i < kNumHashed; ++i) p.st_[i] = p.slots_[i][next_node];
            }
        }
        p.rng_ = rng;
    }

    HALO_AVX512_NOINLINE static std::int64_t dot_i32_from_x16(const std::int16_t* x16, const std::int32_t* w) {
        __m512i se = _mm512_setzero_si512(), so = _mm512_setzero_si512();
        for (int i = 0; i < 160; i += 16) {
            const __m512i a = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + i)));
            const __m512i b = _mm512_loadu_si512(w + i);
            se = _mm512_add_epi64(se, _mm512_mul_epi32(a, b));
            so = _mm512_add_epi64(so, _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        }
        return _mm512_reduce_add_epi64(_mm512_add_epi64(se, so));
    }

    HALO_AVX512_INLINE static __m256i fold4_i32_to_i64(__m512i acc) {
        const __m512i q = _mm512_add_epi64(
            _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc)),
            _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(acc, 1)));
        return _mm256_add_epi64(_mm512_castsi512_si256(q), _mm512_extracti64x4_epi64(q, 1));
    }

    HALO_AVX512_INLINE static std::int64_t reduce_i32_to_i64(__m512i acc) {
        const __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc));
        const __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(acc, 1));
        return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
    }

    HALO_AVX512_NOINLINE static void mix5_fallback(Predictor& p, const int* sets) {
        const std::int16_t* x16 = p.inputs16_.data();
        Mixer* const m[5] = {&p.mix_match_, &p.mix_c0_, &p.mix_c1_, &p.mix_class_, &p.mix_extra_};
        for (int k = 0; k < 5; ++k) {
            const std::size_t base = static_cast<std::size_t>(sets[k]) * kNumInputs;
            std::int64_t dot;
            if (!m[k]->wide_) {
                const std::int16_t* wk = m[k]->w16_.data() + base;
                __m512i sk = _mm512_setzero_si512();
                for (int i = 0; i < 160; i += 32) {
                    sk = _mm512_dpwssd_epi32(sk, _mm512_load_si512(x16 + i), _mm512_loadu_si512(wk + i));
                }
                dot = reduce_i32_to_i64(sk);
            } else {
                dot = dot_i32_from_x16(x16, m[k]->w_.data() + base);
            }
            m[k]->x_ = p.inputs_.data();
            m[k]->base_ = base;
            const int out = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
            m[k]->pr_ = squash_fast(out);
            p.first_outputs_[k] = out;
        }
    }

    HALO_AVX512_INLINE static void mix5(Predictor& p, const int* sets) {
        static_assert(kNumInputs == 160, "mix5_vnni assumes kNumInputs == 160");
        const std::int16_t* x16 = p.inputs16_.data();
        Mixer* const m[5] = {&p.mix_match_, &p.mix_c0_, &p.mix_c1_, &p.mix_class_, &p.mix_extra_};
        if (m[0]->wide_ || m[1]->wide_ || m[2]->wide_ || m[3]->wide_ || m[4]->wide_) [[unlikely]] {
            mix5_fallback(p, sets);
            return;
        }
        const std::int16_t* w0 = m[0]->w16_.data() + static_cast<std::size_t>(sets[0]) * kNumInputs;
        const std::int16_t* w1 = m[1]->w16_.data() + static_cast<std::size_t>(sets[1]) * kNumInputs;
        const std::int16_t* w2 = m[2]->w16_.data() + static_cast<std::size_t>(sets[2]) * kNumInputs;
        const std::int16_t* w3 = m[3]->w16_.data() + static_cast<std::size_t>(sets[3]) * kNumInputs;
        const std::int16_t* w4 = m[4]->w16_.data() + static_cast<std::size_t>(sets[4]) * kNumInputs;

        // 5 iterations x 32 int16 = 160 (last 10 lanes of x16 are 0, every row is 320B = 5 x 64B cache lines!).
        __m512i s0 = _mm512_setzero_si512();
        __m512i s1 = _mm512_setzero_si512();
        __m512i s2 = _mm512_setzero_si512();
        __m512i s3 = _mm512_setzero_si512();
        __m512i s4 = _mm512_setzero_si512();

        for (int i = 0; i < 160; i += 32) {
            const __m512i a = _mm512_load_si512(x16 + i);
            s0 = _mm512_dpwssd_epi32(s0, a, _mm512_load_si512(w0 + i));
            s1 = _mm512_dpwssd_epi32(s1, a, _mm512_load_si512(w1 + i));
            s2 = _mm512_dpwssd_epi32(s2, a, _mm512_load_si512(w2 + i));
            s3 = _mm512_dpwssd_epi32(s3, a, _mm512_load_si512(w3 + i));
            s4 = _mm512_dpwssd_epi32(s4, a, _mm512_load_si512(w4 + i));
        }

        // 4-way SIMD transpose-fold for s0..s3 (exact int64_t, 3x fewer Port-5 shuffles) + s4.
        const __m256i q0 = fold4_i32_to_i64(s0);
        const __m256i q1 = fold4_i32_to_i64(s1);
        const __m256i q2 = fold4_i32_to_i64(s2);
        const __m256i q3 = fold4_i32_to_i64(s3);
        const __m256i t01 = _mm256_add_epi64(_mm256_unpacklo_epi64(q0, q1), _mm256_unpackhi_epi64(q0, q1));
        const __m256i t23 = _mm256_add_epi64(_mm256_unpacklo_epi64(q2, q3), _mm256_unpackhi_epi64(q2, q3));
        const __m128i d01 = _mm_add_epi64(_mm256_castsi256_si128(t01), _mm256_extracti128_si256(t01, 1));
        const __m128i d23 = _mm_add_epi64(_mm256_castsi256_si128(t23), _mm256_extracti128_si256(t23, 1));
        const std::int64_t dots[5] = {
            _mm_cvtsi128_si64(d01),
            _mm_cvtsi128_si64(_mm_unpackhi_epi64(d01, d01)),
            _mm_cvtsi128_si64(d23),
            _mm_cvtsi128_si64(_mm_unpackhi_epi64(d23, d23)),
            reduce_i32_to_i64(s4),
        };
        for (int k = 0; k < 5; ++k) {
            m[k]->x_ = p.inputs_.data();
            m[k]->base_ = static_cast<std::size_t>(sets[k]) * kNumInputs;
            const int out = static_cast<int>(std::clamp<std::int64_t>(dots[k] >> 16, -kStretchMax, kStretchMax));
            m[k]->pr_ = squash_fast(out);
            p.first_outputs_[k] = out;
        }
    }

    HALO_AVX512_INLINE static int mix_middle_and_top(Predictor& p, const int* sets) {
        p.first_outputs_[5] = 256;
        const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.first_outputs_.data()));
        const __m256i ah = _mm256_srli_epi64(a, 32);
        for (int k = 0; k < 5; ++k) {
            Mixer& mid = p.middle_[k];
            const std::size_t base = static_cast<std::size_t>(sets[k]) * 8;
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mid.w_.data() + base));
            const __m256i s = _mm256_add_epi64(_mm256_mul_epi32(a, b), _mm256_mul_epi32(ah, _mm256_srli_epi64(b, 32)));
            __m128i h = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            h = _mm_add_epi64(h, _mm_srli_si128(h, 8));
            const std::int64_t dot = _mm_cvtsi128_si64(h);
            mid.x_ = p.first_outputs_.data();
            mid.base_ = base;
            const int mo = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
            mid.pr_ = squash_fast(mo);
            p.top_inputs_[k] = mo;
            p.top_inputs_[5 + k] = std::clamp(p.first_outputs_[k] - mo, -2 * kStretchMax, 2 * kStretchMax);
        }
        p.top_inputs_[10] = 256;
        const __m512i ta = _mm512_load_si512(p.top_inputs_.data());
        const __m512i tb = _mm512_loadu_si512(p.top_.w_.data());
        const __m512i ts = _mm512_add_epi64(_mm512_mul_epi32(ta, tb),
                                            _mm512_mul_epi32(_mm512_srli_epi64(ta, 32), _mm512_srli_epi64(tb, 32)));
        const std::int64_t tdot = _mm512_reduce_add_epi64(ts);
        p.top_.x_ = p.top_inputs_.data();
        p.top_.base_ = 0;
        const int tout = static_cast<int>(std::clamp<std::int64_t>(tdot >> 16, -kStretchMax, kStretchMax));
        p.top_.pr_ = squash_fast(tout);
        return p.top_.pr_;
    }

    HALO_AVX512_NOINLINE static void update_first_i32(Mixer& m, const std::int16_t* x16, int start_i, std::int32_t err) {
        if (!m.wide_) m.promote_to_i32();
        std::int32_t* w = m.w_.data() + m.base_;
        for (int i = start_i; i < kNumInputs; ++i) {
            w[i] += (static_cast<std::int32_t>(x16[i]) * err) >> 17;
        }
    }

    HALO_AVX512_INLINE static void update_mixers(Predictor& p, int y) {
        const std::int32_t y16 = static_cast<std::int32_t>(y) << 16;
        Mixer* const first[5] = {&p.mix_match_, &p.mix_c0_, &p.mix_c1_, &p.mix_class_, &p.mix_extra_};
        const std::int16_t* __restrict__ x16 = p.inputs16_.data();
        // Load & sign-extend x16[0..159] into 10 ZMM registers ONCE for all 5 first-layer mixers!
        const __m512i x0 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 0)));
        const __m512i x1 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 16)));
        const __m512i x2 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 32)));
        const __m512i x3 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 48)));
        const __m512i x4 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 64)));
        const __m512i x5 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 80)));
        const __m512i x6 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 96)));
        const __m512i x7 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 112)));
        const __m512i x8 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 128)));
        const __m512i x9 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 144)));

        for (int k = 0; k < 5; ++k) {
            const std::int32_t err = y16 - first[k]->pr_;
            if (err >= kMixGate || err <= -kMixGate) {
                if (!first[k]->wide_) [[likely]] {
                    std::int16_t* __restrict__ wk = first[k]->w16_.data() + first[k]->base_;
                    const __m512i ev = _mm512_set1_epi32(err);
                    const __m512i d0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x0, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x1, ev), 17)), 1);
                    const __m512i d1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x2, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x3, ev), 17)), 1);
                    const __m512i d2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x4, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x5, ev), 17)), 1);
                    const __m512i d3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x6, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x7, ev), 17)), 1);
                    const __m512i d4 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x8, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x9, ev), 17)), 1);
                    const __m512i o0 = _mm512_load_si512(wk + 0);
                    const __m512i o1 = _mm512_load_si512(wk + 32);
                    const __m512i o2 = _mm512_load_si512(wk + 64);
                    const __m512i o3 = _mm512_load_si512(wk + 96);
                    const __m512i o4 = _mm512_load_si512(wk + 128);
                    const __m512i w0 = _mm512_add_epi16(o0, d0), s0 = _mm512_adds_epi16(o0, d0);
                    const __m512i w1 = _mm512_add_epi16(o1, d1), s1 = _mm512_adds_epi16(o1, d1);
                    const __m512i w2 = _mm512_add_epi16(o2, d2), s2 = _mm512_adds_epi16(o2, d2);
                    const __m512i w3 = _mm512_add_epi16(o3, d3), s3 = _mm512_adds_epi16(o3, d3);
                    const __m512i w4 = _mm512_add_epi16(o4, d4), s4 = _mm512_adds_epi16(o4, d4);
                    const __m512i ov01 = _mm512_or_si512(_mm512_xor_si512(w0, s0), _mm512_xor_si512(w1, s1));
                    const __m512i ov23 = _mm512_or_si512(_mm512_xor_si512(w2, s2), _mm512_xor_si512(w3, s3));
                    const __m512i ov = _mm512_ternarylogic_epi32(ov01, ov23, _mm512_xor_si512(w4, s4), 0xfe);
                    if (_mm512_test_epi32_mask(ov, ov) == 0) [[likely]] {
                        _mm512_store_si512(wk + 0, w0);
                        _mm512_store_si512(wk + 32, w1);
                        _mm512_store_si512(wk + 64, w2);
                        _mm512_store_si512(wk + 96, w3);
                        _mm512_store_si512(wk + 128, w4);
                    } else [[unlikely]] {
                        update_first_i32(*first[k], x16, 0, err);
                    }
                } else {
                    update_first_i32(*first[k], x16, 0, err);
                }
            }
        }

        // Middle mixers: kMiddleRate == 128 == 1 << 7 -> (x * err) >> 15 (exact in int32_t!).
        const __m256i ma = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.first_outputs_.data()));
        for (int k = 0; k < 5; ++k) {
            Mixer& mid = p.middle_[k];
            const std::int32_t err = y16 - mid.pr_;
            if (err >= kTopGate || err <= -kTopGate) {
                const __m256i delta = _mm256_srai_epi32(_mm256_mullo_epi32(ma, _mm256_set1_epi32(err)), 15);
                std::int32_t* w = mid.w_.data() + mid.base_;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)), delta));
            }
        }

        // Top mixer: kTopRate == 64 == 1 << 6 -> (x * err) >> 16 (exact in int32_t!).
        {
            const std::int32_t err = y16 - p.top_.pr_;
            if (err >= kTopGate || err <= -kTopGate) {
                const __m512i ta = _mm512_load_si512(p.top_inputs_.data());
                const __m512i delta = _mm512_srai_epi32(_mm512_mullo_epi32(ta, _mm512_set1_epi32(err)), 16);
                std::int32_t* w = p.top_.w_.data();
                _mm512_storeu_si512(w, _mm512_add_epi32(_mm512_loadu_si512(w), delta));
            }
        }
    }

    template <bool EmitPr>
    HALO_AVX512_NOINLINE static void predict_bit(Predictor& p) {
        const int bitpos = p.bitpos_;
        const int c1 = static_cast<int>(p.last8_ & 0xff);
        const int c0 = p.c0_;

        // Run the 4 tiny match models first (L1-resident, 100% branchless!) so we know match_set & emap_idx immediately.
        constexpr int kMatchBase = kPlanes * kNumHashed + 1;
        const int expected = match_predict16(p.long_match_, bitpos, p.inputs16_.data() + kMatchBase);
        const int short_exp = match_predict16(p.short_match_, bitpos, p.inputs16_.data() + kMatchBase + 2);
        match_predict16(p.medium_match_, bitpos, p.inputs16_.data() + kMatchBase + 4);
        match_predict16(p.small_match_, bitpos, p.inputs16_.data() + kMatchBase + 6);

        const bool long_active = expected >= 0;
        const bool any_match = long_active || short_exp >= 0;
        const int match_expected = long_active ? expected : short_exp;
        const bool both = long_active && short_exp >= 0;
        const int agreement = both ? (p.long_match_.predicted_ == p.short_match_.predicted_ ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? p.long_match_.set_ : p.short_match_.set_) * 2 + (match_expected > 0 ? 1 : 0);
        p.emap_active_ = any_match;
        const int expected_byte = any_match ? (long_active ? p.long_match_.predicted_ : p.short_match_.predicted_) : 256;

        const auto order0_idx = static_cast<std::size_t>(c1 * 256 + c0);
        const auto emap_idx = static_cast<std::size_t>((expected_byte * 8 + bitpos) * 256 + c1);

        const int selector = static_cast<int>((static_cast<unsigned>(c1 * 256 + c0) * 0x9E3779B1U) >> 18);
        const int selectors[5] = {match_set, c0, c1 * 8 + bitpos, p.c1_c2_class_ + bitpos, selector};
        const auto cx_c1 = static_cast<std::size_t>(c0 | (c1 << 8));
        const auto cx_match = static_cast<std::size_t>(match_set * 256 + c0);
        const auto cx_c2 = static_cast<std::size_t>((p.c1_c2_hash_ ^ static_cast<unsigned>(c0)) & 0xffffU);
        const auto cx_byte = static_cast<std::size_t>(expected_byte * 256 + c0);

        // Prefetch order0_, emap_, mix_extra_, mix_c1_, middle_[4] BEFORE predict_contexts16!
        __builtin_prefetch(&p.order0_.t_[order0_idx], 1, 3);
        if (any_match) __builtin_prefetch(&p.emap_.t_[emap_idx], 1, 1);
        if (!p.mix_extra_.wide_) [[likely]] {
            const char* pe = reinterpret_cast<const char*>(p.mix_extra_.w16_.data() + static_cast<std::size_t>(selectors[4]) * kNumInputs);
            __builtin_prefetch(pe, 1, 3);
            __builtin_prefetch(pe + 64, 1, 3);
            __builtin_prefetch(pe + 128, 1, 3);
            __builtin_prefetch(pe + 192, 1, 3);
            __builtin_prefetch(pe + 256, 1, 3);
        }
        if (!p.mix_c1_.wide_) [[likely]] {
            const char* pc1 = reinterpret_cast<const char*>(p.mix_c1_.w16_.data() + static_cast<std::size_t>(selectors[2]) * kNumInputs);
            __builtin_prefetch(pc1, 1, 3);
            __builtin_prefetch(pc1 + 64, 1, 3);
            __builtin_prefetch(pc1 + 128, 1, 3);
        }
        __builtin_prefetch(p.middle_[4].w_.data() + static_cast<std::size_t>(selectors[4]) * 8, 1, 3);

        // p.st_ is already populated by lookup_nibbles (bitpos 0,4) or update_contexts (bitpos 1,2,3,5,6,7).
        predict_contexts16(p, bitpos, p.inputs16_.data());

        // Now consume prefetched order0_ and emap_ (in L1D!) and bias term.
        p.inputs16_[kPlanes * kNumHashed] = static_cast<std::int16_t>(stretch_fast(sm_p(p.order0_, order0_idx)));
        if (any_match) {
            const int ep = sm_p(p.emap_, emap_idx);
            p.inputs16_[kMatchBase + 8] = static_cast<std::int16_t>(stretch_fast(ep));
            p.inputs16_[kMatchBase + 9] = static_cast<std::int16_t>((ep - 32768) >> 4);
        } else {
            p.inputs16_[kMatchBase + 8] = 0;
            p.inputs16_[kMatchBase + 9] = 0;
        }
        p.inputs16_[kMatchBase + 10] = 256;

        mix5(p, selectors);
        // Prefetch ONLY the 1 predicted cache line per APM (4 lines vs 12 -> 3x less DRAM/L3 traffic!)
        // using the average of first-layer outputs, overlapped with mix_middle_and_top!
        {
            const int avg = ((p.first_outputs_[0] + p.first_outputs_[1] + p.first_outputs_[2] +
                              p.first_outputs_[3] + p.first_outputs_[4]) * 13107) >> 16;
            const unsigned lo_e = static_cast<unsigned>(std::clamp(avg, -kStretchMax, kStretchMax) + 3072) / 192U;
            __builtin_prefetch(p.apm_c1_.t_.data() + cx_c1 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_c2_.t_.data() + cx_c2 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_byte_.t_.data() + cx_byte * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_match_.t_.data() + cx_match * 33 + lo_e, 1, 1);
        }
        const int mixed = mix_middle_and_top(p, selectors);

        const unsigned stretched = static_cast<unsigned>(stretch_fast(mixed) + 3072);
        const int lo = static_cast<int>(stretched / 192U);
        const std::uint32_t wh = stretched - static_cast<unsigned>(lo) * 192U;
        const std::uint32_t wl = 192U - wh;
        const std::size_t w_ge_96 = static_cast<std::size_t>(wh >= 96U);
        const int e0 = mixed;
        const int e1 = apm_p(p.apm_c0_, lo, wl, wh, w_ge_96, static_cast<std::size_t>(c0));
        const int e2 = apm_p(p.apm_c1_, lo, wl, wh, w_ge_96, cx_c1);
        const int e3 = apm_p(p.apm_match_, lo, wl, wh, w_ge_96, cx_match);
        const int e4 = apm_p(p.apm_c2_, lo, wl, wh, w_ge_96, cx_c2);
        const int e5 = apm_p(p.apm_byte_, lo, wl, wh, w_ge_96, cx_byte);
        const std::uint32_t sum = static_cast<std::uint32_t>(e0 * 2 + e1 + e2 * 2 + e3 * 3 + e4 * 2 + e5 * 2);
        const int probability16 = std::clamp(static_cast<int>((sum + 6U) / 12U), 1, 65535);
        if constexpr (EmitPr) {
            p.pr_ = post_p(p.post_, probability16, bitpos);
        } else {
            p.post_.idx_ = static_cast<std::size_t>(bitpos) * 65536 + static_cast<std::size_t>(probability16);
        }
    }

    HALO_AVX512_NOINLINE __attribute__((noclone)) static void learn_bit(Predictor& p, int y, bool load_next_st) {
        update_contexts(p, y, load_next_st);
        sm_update(p.order0_, y);
        if (p.emap_active_) sm_update(p.emap_, y);
        update_mixers(p, y);
        apm_update(p.apm_c0_, y);
        apm_update(p.apm_c1_, y);
        apm_update(p.apm_match_, y);
        apm_update(p.apm_c2_, y);
        apm_update(p.apm_byte_, y);
        post_update(p.post_, y);
    }

    template <bool EmitPr>
    HALO_AVX512_INLINE static void step_bit(Predictor& p, int y, const std::uint8_t* buf, std::size_t pos) {
        const int next_bit = (p.bitpos_ + 1) & 7;
        const bool same_nibble = (next_bit & 3) != 0;
        match_update_bit(p.long_match_, y);
        match_update_bit(p.short_match_, y);
        match_update_bit(p.medium_match_, y);
        match_update_bit(p.small_match_, y);
        if (same_nibble) [[likely]] {
            learn_bit(p, y, true);
            p.c0_ = (p.c0_ << 1) | y;
            p.bitpos_ = next_bit;
            p.node_ = (p.node_ << 1) | y;
        } else if (next_bit == 4) {
            // Overlap initial table_ prefetches with learn_bit (~300 cycles of free latency hiding!).
            const int next_c0 = (p.c0_ << 1) | y;
            alignas(64) std::uint64_t lh[64];
            prefetch_nibbles_early(p, next_c0, lh);
            learn_bit(p, y, false);
            p.c0_ = next_c0;
            p.bitpos_ = 4;
            finish_lookup_nibbles(p, lh);
            p.node_ = 1;
        } else {
            // Byte boundary (bitpos 7 -> 0): run byte_update_prepare +
            // issue runs_ & table_ prefetches BEFORE learn_bit so DRAM misses resolve in parallel!
            alignas(64) std::uint64_t lh[64];
            prepare_byte_and_prefetch(p, buf, pos, lh);
            learn_bit(p, y, false);
            p.c0_ = 1;
            p.bitpos_ = 0;
            finish_runs_and_nibbles(p, lh);
            p.node_ = 1;
        }
        predict_bit<EmitPr>(p);
    }

    HALO_AVX512_INLINE static int cocob_mix_i32_16(CocobMixer& cm, const int* x32, int set) {
        cm.x32_ = x32;
        cm.base_ = static_cast<std::size_t>(set) * 16;
        const __m512i a = _mm512_load_si512(x32);
        const __m512i b = _mm512_load_si512(cm.w_.data() + cm.base_);
        const __m512i s = _mm512_add_epi64(_mm512_mul_epi32(a, b),
                                           _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        return cm.finish_dot(_mm512_reduce_add_epi64(s));
    }

    HALO_AVX512_INLINE static int cocob_mix16(CocobMixer& cm, const std::int16_t* x16, int set) {
        cm.x16_ = x16;
        cm.base_ = static_cast<std::size_t>(set) * 16;
        const __m512i a = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16)));
        const __m512i b = _mm512_load_si512(cm.w_.data() + cm.base_);
        const __m512i s = _mm512_add_epi64(_mm512_mul_epi32(a, b),
                                           _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        return cm.finish_dot(_mm512_reduce_add_epi64(s));
    }

    HALO_AVX512_INLINE static void cocob_update16(CocobMixer& cm, int y, int gate) {
        if (!cm.x16_) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - cm.pr_;
        if (err < gate && err > -gate) return;
        std::int32_t* __restrict__ wp = cm.w_.data() + cm.base_;
        std::int32_t* __restrict__ tp = cm.theta_.data() + cm.base_;
        std::uint32_t* __restrict__ gp = cm.g_sum_.data() + cm.base_;
        std::int32_t* __restrict__ rp = cm.reward_.data() + cm.base_;
        const std::int32_t* __restrict__ w0p = cm.w0_vec_.data();
        const std::int16_t* __restrict__ x16 = cm.x16_;
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x16));
        std::uint32_t mask = _mm256_cmpneq_epi16_mask(xv, _mm256_setzero_si256());
        while (mask != 0) {
            const int i = std::countr_zero(mask);
            mask &= mask - 1U;
            cm.update_coord(i, x16[i], err, wp, tp, gp, rp, w0p);
        }
    }

    template <typename RowVisits, typename LastSets>
    HALO_AVX512_INLINE static void update_mixers_adaptive(Predictor& p, int y, RowVisits& row_visits, const LastSets& last_sets) {
        const std::int32_t y16 = static_cast<std::int32_t>(y) << 16;
        Mixer* const first[5] = {&p.mix_match_, &p.mix_c0_, &p.mix_c1_, &p.mix_class_, &p.mix_extra_};
        const std::int16_t* __restrict__ x16 = p.inputs16_.data();
        const __m512i x0 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 0)));
        const __m512i x1 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 16)));
        const __m512i x2 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 32)));
        const __m512i x3 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 48)));
        const __m512i x4 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 64)));
        const __m512i x5 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 80)));
        const __m512i x6 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 96)));
        const __m512i x7 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 112)));
        const __m512i x8 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 128)));
        const __m512i x9 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16 + 144)));

        for (int k = 0; k < 5; ++k) {
            const std::int32_t raw_err = y16 - first[k]->pr_;
            if (raw_err >= kMixGate || raw_err <= -kMixGate) {
                const auto ku = static_cast<std::size_t>(k);
                const auto s = static_cast<std::size_t>(last_sets[ku]);
                const std::uint16_t v = row_visits[ku][s];
                if (v < 65535U) row_visits[ku][s] = static_cast<std::uint16_t>(v + 1U);
                const std::int32_t err = (v < 4U) ? (raw_err * 3) : (v < 12U) ? (raw_err * 2) : (v < 32U) ? ((raw_err * 3) >> 1) : raw_err;
                if (!first[k]->wide_) [[likely]] {
                    std::int16_t* __restrict__ wk = first[k]->w16_.data() + first[k]->base_;
                    const __m512i ev = _mm512_set1_epi32(err);
                    const __m512i d0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x0, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x1, ev), 17)), 1);
                    const __m512i d1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x2, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x3, ev), 17)), 1);
                    const __m512i d2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x4, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x5, ev), 17)), 1);
                    const __m512i d3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x6, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x7, ev), 17)), 1);
                    const __m512i d4 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x8, ev), 17))),
                                                          _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_mullo_epi32(x9, ev), 17)), 1);
                    const __m512i o0 = _mm512_load_si512(wk + 0);
                    const __m512i o1 = _mm512_load_si512(wk + 32);
                    const __m512i o2 = _mm512_load_si512(wk + 64);
                    const __m512i o3 = _mm512_load_si512(wk + 96);
                    const __m512i o4 = _mm512_load_si512(wk + 128);
                    const __m512i w0 = _mm512_add_epi16(o0, d0), s0 = _mm512_adds_epi16(o0, d0);
                    const __m512i w1 = _mm512_add_epi16(o1, d1), s1 = _mm512_adds_epi16(o1, d1);
                    const __m512i w2 = _mm512_add_epi16(o2, d2), s2 = _mm512_adds_epi16(o2, d2);
                    const __m512i w3 = _mm512_add_epi16(o3, d3), s3 = _mm512_adds_epi16(o3, d3);
                    const __m512i w4 = _mm512_add_epi16(o4, d4), s4 = _mm512_adds_epi16(o4, d4);
                    const __m512i ov01 = _mm512_or_si512(_mm512_xor_si512(w0, s0), _mm512_xor_si512(w1, s1));
                    const __m512i ov23 = _mm512_or_si512(_mm512_xor_si512(w2, s2), _mm512_xor_si512(w3, s3));
                    const __m512i ov = _mm512_ternarylogic_epi32(ov01, ov23, _mm512_xor_si512(w4, s4), 0xfe);
                    if (_mm512_test_epi32_mask(ov, ov) == 0) [[likely]] {
                        _mm512_store_si512(wk + 0, w0);
                        _mm512_store_si512(wk + 32, w1);
                        _mm512_store_si512(wk + 64, w2);
                        _mm512_store_si512(wk + 96, w3);
                        _mm512_store_si512(wk + 128, w4);
                    } else [[unlikely]] {
                        update_first_i32(*first[k], x16, 0, err);
                    }
                } else {
                    update_first_i32(*first[k], x16, 0, err);
                }
            }
        }

        const __m256i ma = _mm256_load_si256(reinterpret_cast<const __m256i*>(p.first_outputs_.data()));
        for (int k = 0; k < 5; ++k) {
            const auto ku = static_cast<std::size_t>(k);
            Mixer& mid = p.middle_[ku];
            const std::int32_t raw_err = y16 - mid.pr_;
            if (raw_err >= kTopGate || raw_err <= -kTopGate) {
                const auto s = static_cast<std::size_t>(last_sets[ku]);
                const std::uint16_t v = row_visits[ku][s];
                const std::int32_t m_err = (v < 8U) ? (raw_err * 2) : (v < 24U) ? ((raw_err * 3) >> 1) : raw_err;
                const __m256i delta = _mm256_srai_epi32(_mm256_mullo_epi32(ma, _mm256_set1_epi32(m_err)), 15);
                std::int32_t* w = mid.w_.data() + mid.base_;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)), delta));
            }
        }

        {
            const std::int32_t err = y16 - p.top_.pr_;
            if (err >= kTopGate || err <= -kTopGate) {
                const __m512i ta = _mm512_load_si512(p.top_inputs_.data());
                const __m512i delta = _mm512_srai_epi32(_mm512_mullo_epi32(ta, _mm512_set1_epi32(err)), 16);
                std::int32_t* w = p.top_.w_.data();
                _mm512_storeu_si512(w, _mm512_add_epi32(_mm512_loadu_si512(w), delta));
            }
        }
    }

    HALO_AVX512_INLINE static void update_mixers_cocob(Predictor& p, int y) {
        update_mixers_adaptive(p, y, p.cocob_->row_visits, p.cocob_->last_sets);
    }

    HALO_AVX512_INLINE static void update_mixers_cba(Predictor& p, int y) {
        update_mixers_adaptive(p, y, p.cba_->row_visits, p.cba_->last_sets);
    }

    HALO_AVX512_INLINE static int cba_mix_i32_16(CbaPlusMixer& cm, const int* x32, int set) {
        cm.x32_ = x32;
        cm.x16_ = nullptr;
        cm.base_ = static_cast<std::size_t>(set) * 16;
        const __m512i a = _mm512_load_si512(x32);
        const __m512i b = _mm512_load_si512(cm.w_.data() + cm.base_);
        const __m512i s = _mm512_add_epi64(_mm512_mul_epi32(a, b),
                                           _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        return cm.finish_dot(_mm512_reduce_add_epi64(s));
    }

    HALO_AVX512_INLINE static int cba_mix16(CbaPlusMixer& cm, const std::int16_t* x16, int set) {
        cm.x16_ = x16;
        cm.x32_ = nullptr;
        cm.base_ = static_cast<std::size_t>(set) * 16;
        const __m512i a = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(x16)));
        const __m512i b = _mm512_load_si512(cm.w_.data() + cm.base_);
        const __m512i s = _mm512_add_epi64(_mm512_mul_epi32(a, b),
                                           _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32)));
        return cm.finish_dot(_mm512_reduce_add_epi64(s));
    }

    HALO_AVX512_INLINE static void cba_update16(CbaPlusMixer& cm, int y, int gate) {
        if (!cm.x16_) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - cm.pr_;
        if (err < gate && err > -gate) return;
        std::int32_t* __restrict__ wp = cm.w_.data() + cm.base_;
        std::int32_t* __restrict__ rpp = cm.rp_.data() + cm.base_;
        std::int32_t* __restrict__ rmp = cm.rm_.data() + cm.base_;
        const std::int32_t* __restrict__ w0p = cm.w0_vec_.data();
        const std::int16_t* __restrict__ x16 = cm.x16_;
        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x16));
        std::uint32_t mask = _mm256_cmpneq_epi16_mask(xv, _mm256_setzero_si256());
        while (mask != 0) {
            const int i = std::countr_zero(mask);
            mask &= mask - 1U;
            cm.update_coord(i, x16[i], err, wp, rpp, rmp, w0p);
        }
    }

    template <bool EmitPr>
    HALO_AVX512_NOINLINE static void predict_bit_cocob(Predictor& p) {
        auto& cs = *p.cocob_;
        const int bitpos = p.bitpos_;
        const int c1 = static_cast<int>(p.last8_ & 0xff);
        const int c0 = p.c0_;

        constexpr int kMatchBase = kPlanes * kNumHashed + 1;
        const int expected = match_predict16(p.long_match_, bitpos, p.inputs16_.data() + kMatchBase);
        const int short_exp = match_predict16(p.short_match_, bitpos, p.inputs16_.data() + kMatchBase + 2);
        match_predict16(p.medium_match_, bitpos, p.inputs16_.data() + kMatchBase + 4);
        match_predict16(p.small_match_, bitpos, p.inputs16_.data() + kMatchBase + 6);

        const bool long_active = expected >= 0;
        const bool any_match = long_active || short_exp >= 0;
        const int match_expected = long_active ? expected : short_exp;
        const bool both = long_active && short_exp >= 0;
        const int agreement = both ? (p.long_match_.predicted_ == p.short_match_.predicted_ ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? p.long_match_.set_ : p.short_match_.set_) * 2 + (match_expected > 0 ? 1 : 0);
        p.emap_active_ = any_match;
        const int expected_byte = any_match ? (long_active ? p.long_match_.predicted_ : p.short_match_.predicted_) : 256;

        const auto order0_idx = static_cast<std::size_t>(c1 * 256 + c0);
        const auto emap_idx = static_cast<std::size_t>((expected_byte * 8 + bitpos) * 256 + c1);

        const int selector = static_cast<int>((static_cast<unsigned>(c1 * 256 + c0) * 0x9E3779B1U) >> 18);
        const int selectors[5] = {match_set, c0, c1 * 8 + bitpos, p.c1_c2_class_ + bitpos, selector};
        for (int k = 0; k < 5; ++k) cs.last_sets[static_cast<std::size_t>(k)] = selectors[k];
        const auto cx_c1 = static_cast<std::size_t>(c0 | (c1 << 8));
        const auto cx_match = static_cast<std::size_t>(match_set * 256 + c0);
        const auto cx_c2 = static_cast<std::size_t>((p.c1_c2_hash_ ^ static_cast<unsigned>(c0)) & 0xffffU);
        const auto cx_byte = static_cast<std::size_t>(expected_byte * 256 + c0);

        __builtin_prefetch(&p.order0_.t_[order0_idx], 1, 3);
        if (any_match) __builtin_prefetch(&p.emap_.t_[emap_idx], 1, 1);
        if (!p.mix_extra_.wide_) [[likely]] {
            const char* pe = reinterpret_cast<const char*>(p.mix_extra_.w16_.data() + static_cast<std::size_t>(selectors[4]) * kNumInputs);
            __builtin_prefetch(pe, 1, 3);
            __builtin_prefetch(pe + 64, 1, 3);
            __builtin_prefetch(pe + 128, 1, 3);
            __builtin_prefetch(pe + 192, 1, 3);
            __builtin_prefetch(pe + 256, 1, 3);
        }
        if (!p.mix_c1_.wide_) [[likely]] {
            const char* pc1 = reinterpret_cast<const char*>(p.mix_c1_.w16_.data() + static_cast<std::size_t>(selectors[2]) * kNumInputs);
            __builtin_prefetch(pc1, 1, 3);
            __builtin_prefetch(pc1 + 64, 1, 3);
            __builtin_prefetch(pc1 + 128, 1, 3);
        }
        __builtin_prefetch(p.middle_[4].w_.data() + static_cast<std::size_t>(selectors[4]) * 8, 1, 3);
        predict_contexts16(p, bitpos, p.inputs16_.data());

        p.inputs16_[kPlanes * kNumHashed] = static_cast<std::int16_t>(stretch_fast(sm_p(p.order0_, order0_idx)));
        if (any_match) {
            const int ep = sm_p(p.emap_, emap_idx);
            p.inputs16_[kMatchBase + 8] = static_cast<std::int16_t>(stretch_fast(ep));
            p.inputs16_[kMatchBase + 9] = static_cast<std::int16_t>((ep - 32768) >> 4);
        } else {
            p.inputs16_[kMatchBase + 8] = 0;
            p.inputs16_[kMatchBase + 9] = 0;
        }
        p.inputs16_[kMatchBase + 10] = 256;

        mix5(p, selectors);
        {
            const int avg = ((p.first_outputs_[0] + p.first_outputs_[1] + p.first_outputs_[2] +
                              p.first_outputs_[3] + p.first_outputs_[4]) * 13107) >> 16;
            const unsigned lo_e = static_cast<unsigned>(std::clamp(avg, -kStretchMax, kStretchMax) + 3072) / 192U;
            __builtin_prefetch(p.apm_c1_.t_.data() + cx_c1 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_c2_.t_.data() + cx_c2 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_byte_.t_.data() + cx_byte * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_match_.t_.data() + cx_match * 33 + lo_e, 1, 1);
        }
        const int mixed = mix_middle_and_top(p, selectors);
        cs.fill_spec_in(p.first_outputs_.data(), p.inputs16_.data());
        const int cf_set = kCharClass[static_cast<std::size_t>(c1)] * 8 + bitpos;
        const int cf_out = cocob_mix16(cs.first_fast, cs.spec_in.data(), cf_set);
        const int cr_set = agreement * 4 + (any_match ? 2 : 0) + (bitpos >= 4 ? 1 : 0);
        const int cr_out = cocob_mix16(cs.first_regime, cs.spec_in.data(), cr_set);

        for (int k = 0; k < 10; ++k) cs.top_in[static_cast<std::size_t>(k)] = p.top_inputs_[static_cast<std::size_t>(k)];
        cs.top_in[10] = cf_out;
        cs.top_in[11] = cr_out;
        cs.top_in[12] = 256;
        const int top_c_out = cocob_mix_i32_16(cs.top_cocob, cs.top_in.data(), (any_match ? 8 : 0) | bitpos);
        const int e_cocob = cs.top_cocob.pr();

        const int apm_in_stretch = (stretch_fast(mixed) * 3 + top_c_out) >> 2;
        const unsigned stretched = static_cast<unsigned>(apm_in_stretch + 3072);
        const int lo = static_cast<int>(stretched / 192U);
        const std::uint32_t wh = stretched - static_cast<unsigned>(lo) * 192U;
        const std::uint32_t wl = 192U - wh;
        const std::size_t w_ge_96 = static_cast<std::size_t>(wh >= 96U);
        const int e0 = mixed;
        const int e1 = apm_p(p.apm_c0_, lo, wl, wh, w_ge_96, static_cast<std::size_t>(c0));
        const int e2 = apm_p(p.apm_c1_, lo, wl, wh, w_ge_96, cx_c1);
        const int e3 = apm_p(p.apm_match_, lo, wl, wh, w_ge_96, cx_match);
        const int e4 = apm_p(p.apm_c2_, lo, wl, wh, w_ge_96, cx_c2);
        const int e5 = apm_p(p.apm_byte_, lo, wl, wh, w_ge_96, cx_byte);
        const int experts[7] = {e0, e1, e2, e3, e4, e5, e_cocob};
        const int fs_set = (any_match ? 32 : 0) | ((agreement > 0) ? 16 : 0) | ((c0 >= 16) ? 8 : 0) | bitpos;
        const int probability16 = cs.fs.combine(fs_set, experts);
        if constexpr (EmitPr) {
            p.pr_ = post_p(p.post_, probability16, bitpos);
        } else {
            p.post_.idx_ = static_cast<std::size_t>(bitpos) * 65536 + static_cast<std::size_t>(probability16);
        }
    }

    HALO_AVX512_NOINLINE __attribute__((noclone)) static void learn_bit_cocob(Predictor& p, int y, bool load_next_st) {
        update_contexts(p, y, load_next_st);
        sm_update(p.order0_, y);
        if (p.emap_active_) sm_update(p.emap_, y);
        update_mixers_cocob(p, y);
        apm_update(p.apm_c0_, y);
        apm_update(p.apm_c1_, y);
        apm_update(p.apm_match_, y);
        apm_update(p.apm_c2_, y);
        apm_update(p.apm_byte_, y);
        post_update(p.post_, y);
    }

    template <bool EmitPr>
    HALO_AVX512_INLINE static void step_bit_cocob(Predictor& p, int y, const std::uint8_t* buf, std::size_t pos) {
        auto& cs = *p.cocob_;
        cocob_update16(cs.first_fast, y, kMixGate);
        cocob_update16(cs.first_regime, y, kMixGate);
        cs.top_cocob.update(y, kTopGate);
        cs.fs.update(y);

        const int next_bit = (p.bitpos_ + 1) & 7;
        const bool same_nibble = (next_bit & 3) != 0;
        match_update_bit(p.long_match_, y);
        match_update_bit(p.short_match_, y);
        match_update_bit(p.medium_match_, y);
        match_update_bit(p.small_match_, y);
        if (same_nibble) [[likely]] {
            learn_bit_cocob(p, y, true);
            p.c0_ = (p.c0_ << 1) | y;
            p.bitpos_ = next_bit;
            p.node_ = (p.node_ << 1) | y;
        } else if (next_bit == 4) {
            const int next_c0 = (p.c0_ << 1) | y;
            alignas(64) std::uint64_t lh[64];
            prefetch_nibbles_early(p, next_c0, lh);
            learn_bit_cocob(p, y, false);
            p.c0_ = next_c0;
            p.bitpos_ = 4;
            finish_lookup_nibbles(p, lh);
            p.node_ = 1;
        } else {
            alignas(64) std::uint64_t lh[64];
            prepare_byte_and_prefetch(p, buf, pos, lh);
            learn_bit_cocob(p, y, false);
            p.c0_ = 1;
            p.bitpos_ = 0;
            finish_runs_and_nibbles(p, lh);
            p.node_ = 1;
        }
        predict_bit_cocob<EmitPr>(p);
    }

    template <bool EmitPr>
    HALO_AVX512_NOINLINE static void predict_bit_cba(Predictor& p) {
        auto& cs = *p.cba_;
        const int bitpos = p.bitpos_;
        const int c1 = static_cast<int>(p.last8_ & 0xff);
        const int c0 = p.c0_;

        constexpr int kMatchBase = kPlanes * kNumHashed + 1;
        const int expected = match_predict16(p.long_match_, bitpos, p.inputs16_.data() + kMatchBase);
        const int short_exp = match_predict16(p.short_match_, bitpos, p.inputs16_.data() + kMatchBase + 2);
        match_predict16(p.medium_match_, bitpos, p.inputs16_.data() + kMatchBase + 4);
        match_predict16(p.small_match_, bitpos, p.inputs16_.data() + kMatchBase + 6);

        const bool long_active = expected >= 0;
        const bool any_match = long_active || short_exp >= 0;
        const int match_expected = long_active ? expected : short_exp;
        const bool both = long_active && short_exp >= 0;
        const int agreement = both ? (p.long_match_.predicted_ == p.short_match_.predicted_ ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? p.long_match_.set_ : p.short_match_.set_) * 2 + (match_expected > 0 ? 1 : 0);
        p.emap_active_ = any_match;
        const int expected_byte = any_match ? (long_active ? p.long_match_.predicted_ : p.short_match_.predicted_) : 256;

        const auto order0_idx = static_cast<std::size_t>(c1 * 256 + c0);
        const auto emap_idx = static_cast<std::size_t>((expected_byte * 8 + bitpos) * 256 + c1);

        const int selector = static_cast<int>((static_cast<unsigned>(c1 * 256 + c0) * 0x9E3779B1U) >> 18);
        const int selectors[5] = {match_set, c0, c1 * 8 + bitpos, p.c1_c2_class_ + bitpos, selector};
        for (int k = 0; k < 5; ++k) cs.last_sets[static_cast<std::size_t>(k)] = selectors[k];
        const auto cx_c1 = static_cast<std::size_t>(c0 | (c1 << 8));
        const auto cx_match = static_cast<std::size_t>(match_set * 256 + c0);
        const auto cx_c2 = static_cast<std::size_t>((p.c1_c2_hash_ ^ static_cast<unsigned>(c0)) & 0xffffU);
        const auto cx_byte = static_cast<std::size_t>(expected_byte * 256 + c0);

        __builtin_prefetch(&p.order0_.t_[order0_idx], 1, 3);
        if (any_match) __builtin_prefetch(&p.emap_.t_[emap_idx], 1, 1);
        if (!p.mix_extra_.wide_) [[likely]] {
            const char* pe = reinterpret_cast<const char*>(p.mix_extra_.w16_.data() + static_cast<std::size_t>(selectors[4]) * kNumInputs);
            __builtin_prefetch(pe, 1, 3);
            __builtin_prefetch(pe + 64, 1, 3);
            __builtin_prefetch(pe + 128, 1, 3);
            __builtin_prefetch(pe + 192, 1, 3);
            __builtin_prefetch(pe + 256, 1, 3);
        }
        if (!p.mix_c1_.wide_) [[likely]] {
            const char* pc1 = reinterpret_cast<const char*>(p.mix_c1_.w16_.data() + static_cast<std::size_t>(selectors[2]) * kNumInputs);
            __builtin_prefetch(pc1, 1, 3);
            __builtin_prefetch(pc1 + 64, 1, 3);
            __builtin_prefetch(pc1 + 128, 1, 3);
        }
        __builtin_prefetch(p.middle_[4].w_.data() + static_cast<std::size_t>(selectors[4]) * 8, 1, 3);
        predict_contexts16(p, bitpos, p.inputs16_.data());

        p.inputs16_[kPlanes * kNumHashed] = static_cast<std::int16_t>(stretch_fast(sm_p(p.order0_, order0_idx)));
        if (any_match) {
            const int ep = sm_p(p.emap_, emap_idx);
            p.inputs16_[kMatchBase + 8] = static_cast<std::int16_t>(stretch_fast(ep));
            p.inputs16_[kMatchBase + 9] = static_cast<std::int16_t>((ep - 32768) >> 4);
        } else {
            p.inputs16_[kMatchBase + 8] = 0;
            p.inputs16_[kMatchBase + 9] = 0;
        }
        p.inputs16_[kMatchBase + 10] = 256;

        mix5(p, selectors);
        {
            const int avg = ((p.first_outputs_[0] + p.first_outputs_[1] + p.first_outputs_[2] +
                              p.first_outputs_[3] + p.first_outputs_[4]) * 13107) >> 16;
            const unsigned lo_e = static_cast<unsigned>(std::clamp(avg, -kStretchMax, kStretchMax) + 3072) / 192U;
            __builtin_prefetch(p.apm_c1_.t_.data() + cx_c1 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_c2_.t_.data() + cx_c2 * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_byte_.t_.data() + cx_byte * 33 + lo_e, 1, 1);
            __builtin_prefetch(p.apm_match_.t_.data() + cx_match * 33 + lo_e, 1, 1);
        }
        const int mixed = mix_middle_and_top(p, selectors);
        cs.fill_spec_in(p.first_outputs_.data(), p.inputs16_.data());
        const int cf_set = kCharClass[static_cast<std::size_t>(c1)] * 8 + bitpos;
        const int cf_out = cba_mix16(cs.first_fast, cs.spec_in.data(), cf_set);
        const int cr_set = agreement * 4 + (any_match ? 2 : 0) + (bitpos >= 4 ? 1 : 0);
        const int cr_out = cba_mix16(cs.first_regime, cs.spec_in.data(), cr_set);

        for (int k = 0; k < 10; ++k) cs.top_in[static_cast<std::size_t>(k)] = p.top_inputs_[static_cast<std::size_t>(k)];
        cs.top_in[10] = cf_out;
        cs.top_in[11] = cr_out;
        cs.top_in[12] = 256;
        const int top_c_out = cba_mix_i32_16(cs.top_cba, cs.top_in.data(), (any_match ? 8 : 0) | bitpos);
        const int e_cba = cs.top_cba.pr();

        const int apm_in_stretch = (stretch_fast(mixed) * 3 + top_c_out) >> 2;
        const unsigned stretched = static_cast<unsigned>(apm_in_stretch + 3072);
        const int lo = static_cast<int>(stretched / 192U);
        const std::uint32_t wh = stretched - static_cast<unsigned>(lo) * 192U;
        const std::uint32_t wl = 192U - wh;
        const std::size_t w_ge_96 = static_cast<std::size_t>(wh >= 96U);
        const int e0 = mixed;
        const int e1 = apm_p(p.apm_c0_, lo, wl, wh, w_ge_96, static_cast<std::size_t>(c0));
        const int e2 = apm_p(p.apm_c1_, lo, wl, wh, w_ge_96, cx_c1);
        const int e3 = apm_p(p.apm_match_, lo, wl, wh, w_ge_96, cx_match);
        const int e4 = apm_p(p.apm_c2_, lo, wl, wh, w_ge_96, cx_c2);
        const int e5 = apm_p(p.apm_byte_, lo, wl, wh, w_ge_96, cx_byte);
        const int experts[7] = {e0, e1, e2, e3, e4, e5, e_cba};
        const int fs_set = (any_match ? 32 : 0) | ((agreement > 0) ? 16 : 0) | ((c0 >= 16) ? 8 : 0) | bitpos;
        const int probability16 = cs.fs.combine(fs_set, experts);
        if constexpr (EmitPr) {
            p.pr_ = post_p(p.post_, probability16, bitpos);
        } else {
            p.post_.idx_ = static_cast<std::size_t>(bitpos) * 65536 + static_cast<std::size_t>(probability16);
        }
    }

    HALO_AVX512_NOINLINE __attribute__((noclone)) static void learn_bit_cba(Predictor& p, int y, bool load_next_st) {
        update_contexts(p, y, load_next_st);
        sm_update(p.order0_, y);
        if (p.emap_active_) sm_update(p.emap_, y);
        update_mixers_cba(p, y);
        apm_update(p.apm_c0_, y);
        apm_update(p.apm_c1_, y);
        apm_update(p.apm_match_, y);
        apm_update(p.apm_c2_, y);
        apm_update(p.apm_byte_, y);
        post_update(p.post_, y);
    }

    template <bool EmitPr>
    HALO_AVX512_INLINE static void step_bit_cba(Predictor& p, int y, const std::uint8_t* buf, std::size_t pos) {
        auto& cs = *p.cba_;
        cba_update16(cs.first_fast, y, kMixGate);
        cba_update16(cs.first_regime, y, kMixGate);
        cs.top_cba.update(y, kTopGate);
        cs.fs.update(y);

        const int next_bit = (p.bitpos_ + 1) & 7;
        const bool same_nibble = (next_bit & 3) != 0;
        match_update_bit(p.long_match_, y);
        match_update_bit(p.short_match_, y);
        match_update_bit(p.medium_match_, y);
        match_update_bit(p.small_match_, y);
        if (same_nibble) [[likely]] {
            learn_bit_cba(p, y, true);
            p.c0_ = (p.c0_ << 1) | y;
            p.bitpos_ = next_bit;
            p.node_ = (p.node_ << 1) | y;
        } else if (next_bit == 4) {
            const int next_c0 = (p.c0_ << 1) | y;
            alignas(64) std::uint64_t lh[64];
            prefetch_nibbles_early(p, next_c0, lh);
            learn_bit_cba(p, y, false);
            p.c0_ = next_c0;
            p.bitpos_ = 4;
            finish_lookup_nibbles(p, lh);
            p.node_ = 1;
        } else {
            alignas(64) std::uint64_t lh[64];
            prepare_byte_and_prefetch(p, buf, pos, lh);
            learn_bit_cba(p, y, false);
            p.c0_ = 1;
            p.bitpos_ = 0;
            finish_runs_and_nibbles(p, lh);
            p.node_ = 1;
        }
        predict_bit_cba<EmitPr>(p);
    }

    HALO_AVX512_INLINE static void encode_bit_coder(Encoder& enc, int y, int probability31) {
        const std::uint32_t xmid = enc.x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(enc.x2_ - enc.x1_) * static_cast<std::uint32_t>(probability31)) >> 31);
        if (y) enc.x2_ = xmid;
        else enc.x1_ = xmid + 1;
        while (((enc.x1_ ^ enc.x2_) & 0xff000000U) == 0) {
            enc.out_.push_back(static_cast<std::uint8_t>(enc.x2_ >> 24));
            enc.x1_ <<= 8;
            enc.x2_ = (enc.x2_ << 8) | 255;
        }
    }

    HALO_AVX512_INLINE static int decode_bit_coder(Decoder& dec, int probability31) {
        const std::uint32_t xmid = dec.x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(dec.x2_ - dec.x1_) * static_cast<std::uint32_t>(probability31)) >> 31);
        const int y = dec.x_ <= xmid;
        if (y) dec.x2_ = xmid;
        else dec.x1_ = xmid + 1;
        while (((dec.x1_ ^ dec.x2_) & 0xff000000U) == 0) {
            dec.x1_ <<= 8;
            dec.x2_ = (dec.x2_ << 8) | 255;
            if (dec.pos_ == dec.size_) [[unlikely]] throw std::runtime_error("truncated HCM3 arithmetic body");
            dec.x_ = (dec.x_ << 8) | dec.data_[dec.pos_++];
        }
        return y;
    }

    HALO_AVX512_TARGET
    static void prime_range(Predictor& p, const std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const int c = history[i];
            for (int b = 7; b >= 0; --b) {
                step_bit<false>(p, (c >> b) & 1, history, i + 1);
            }
        }
        if (begin < end) p.finish_prime();
    }

    HALO_AVX512_TARGET
    static void encode_range(Predictor& p, Encoder& enc, const std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const int c = history[i];
            for (int b = 7; b >= 0; --b) {
                const int y = (c >> b) & 1;
                encode_bit_coder(enc, y, p.pr_);
                step_bit<true>(p, y, history, i + 1);
            }
        }
    }

    HALO_AVX512_TARGET
    static void decode_range(Predictor& p, Decoder& dec, std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            int c = 0;
            for (int b = 7; b >= 0; --b) {
                const int y = decode_bit_coder(dec, p.pr_);
                c = (c << 1) | y;
                if (b == 0) history[i] = static_cast<std::uint8_t>(c);
                step_bit<true>(p, y, history, i + 1);
            }
        }
    }

    HALO_AVX512_TARGET
    static void encode_range_cocob(Predictor& p, Encoder& enc, const std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const int c = history[i];
            for (int b = 7; b >= 0; --b) {
                const int y = (c >> b) & 1;
                encode_bit_coder(enc, y, p.pr_);
                step_bit_cocob<true>(p, y, history, i + 1);
            }
        }
    }

    HALO_AVX512_TARGET
    static void decode_range_cocob(Predictor& p, Decoder& dec, std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            int c = 0;
            for (int b = 7; b >= 0; --b) {
                const int y = decode_bit_coder(dec, p.pr_);
                c = (c << 1) | y;
                if (b == 0) history[i] = static_cast<std::uint8_t>(c);
                step_bit_cocob<true>(p, y, history, i + 1);
            }
        }
    }

    HALO_AVX512_TARGET
    static void encode_range_cba(Predictor& p, Encoder& enc, const std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const int c = history[i];
            for (int b = 7; b >= 0; --b) {
                const int y = (c >> b) & 1;
                encode_bit_coder(enc, y, p.pr_);
                step_bit_cba<true>(p, y, history, i + 1);
            }
        }
    }

    HALO_AVX512_TARGET
    static void decode_range_cba(Predictor& p, Decoder& dec, std::uint8_t* history, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            int c = 0;
            for (int b = 7; b >= 0; --b) {
                const int y = decode_bit_coder(dec, p.pr_);
                c = (c << 1) | y;
                if (b == 0) history[i] = static_cast<std::uint8_t>(c);
                step_bit_cba<true>(p, y, history, i + 1);
            }
        }
    }
};

#undef HALO_AVX512_TARGET
#undef HALO_AVX512_INLINE
#undef HALO_AVX512_NOINLINE

#endif

void run_prime(Predictor& predictor, const std::uint8_t* history, std::size_t begin, std::size_t end) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    if (have_avx512()) {
        Avx512Engine::prime_range(predictor, history, begin, end);
        return;
    }
#endif
    for (std::size_t i = begin; i < end; ++i) {
        const int c = history[i];
        for (int b = 7; b >= 0; --b)
            predictor.update<false>((c >> b) & 1, history, b == 0 ? i + 1 : i);
    }
    if (begin < end) predictor.finish_prime();
}

void run_encode(Predictor& predictor, Encoder& encoder, const std::uint8_t* history, std::size_t begin, std::size_t end, MixerMode mode = MixerMode::Standard) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    if (have_avx512()) {
        if (mode == MixerMode::Cocob) Avx512Engine::encode_range_cocob(predictor, encoder, history, begin, end);
        else if (mode == MixerMode::Cba) Avx512Engine::encode_range_cba(predictor, encoder, history, begin, end);
        else Avx512Engine::encode_range(predictor, encoder, history, begin, end);
        return;
    }
#endif
    (void)mode;
    for (std::size_t i = begin; i < end; ++i) {
        const int c = history[i];
        for (int b = 7; b >= 0; --b) {
            const int y = (c >> b) & 1;
            encoder.code(y, predictor.p());
            predictor.update<true>(y, history, b == 0 ? i + 1 : i);
        }
    }
}

void run_decode(Predictor& predictor, Decoder& decoder, std::uint8_t* history, std::size_t begin, std::size_t end, MixerMode mode = MixerMode::Standard) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(HALO_CM3_FORCE_SCALAR)
    if (have_avx512()) {
        if (mode == MixerMode::Cocob) Avx512Engine::decode_range_cocob(predictor, decoder, history, begin, end);
        else if (mode == MixerMode::Cba) Avx512Engine::decode_range_cba(predictor, decoder, history, begin, end);
        else Avx512Engine::decode_range(predictor, decoder, history, begin, end);
        return;
    }
#endif
    (void)mode;
    for (std::size_t i = begin; i < end; ++i) {
        int c = 0;
        for (int b = 7; b >= 0; --b) {
            const int y = decoder.code(predictor.p());
            c = (c << 1) | y;
            if (b == 0) history[i] = static_cast<std::uint8_t>(c);
            predictor.update<true>(y, history, b == 0 ? i + 1 : i);
        }
    }
}

constexpr char kMagic[4] = {'H', 'C', 'M', '3'};
constexpr char kCocobMagic[4] = {'H', 'C', 'M', '4'};
constexpr char kCbaMagic[4] = {'H', 'C', 'M', '5'};
constexpr char kSnapshotMagic[4] = {'H', 'P', 'M', '3'};
constexpr char kPriorMagic[4] = {'H', 'B', 'P', '3'};
constexpr std::uint64_t kPrimedGroupBudget = 8 * 1024 * 1024;
// Positions inside the shared history are 32-bit (match model); keep prime + target below that.
constexpr std::uint64_t kMaxPrimedHistory = (std::uint64_t{1} << 31) - 1;

MixerMode mixer_mode_for(Cm3Options options) {
    if (options.use_cocob && options.use_cba) {
        throw std::runtime_error("Cm3Options cannot enable both use_cocob and use_cba");
    }
    if (options.use_cba) return MixerMode::Cba;
    if (options.use_cocob) return MixerMode::Cocob;
    return MixerMode::Standard;
}

int table_bits_for(std::uint64_t size) {
    int bits = 12;
    while (bits < 20 && (std::uint64_t{1} << (bits + 2)) < size) ++bits;
    return bits;
}

std::uint64_t fnv1a64(std::span<const std::uint8_t> data) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto byte : data) h = (h ^ byte) * 0x100000001b3ULL;
    return h;
}

void put_varint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    do {
        std::uint8_t byte = value & 0x7f;
        value >>= 7;
        if (value) byte |= 0x80;
        out.push_back(byte);
    } while (value);
}

// Declared sizes are 64-bit on the wire; on 32-bit hosts a silent cast would truncate them.
std::size_t checked_size(std::uint64_t size, std::size_t extra = 0) {
    if (size > std::numeric_limits<std::size_t>::max() - extra) throw std::runtime_error("HCM declared size exceeds this platform's address space");
    return static_cast<std::size_t>(size);
}

std::uint64_t get_varint(std::span<const std::uint8_t> payload, std::size_t& pos, const char* what) {
    std::uint64_t value = 0;
    for (int shift = 0;; shift += 7) {
        if (pos >= payload.size() || shift > 63) throw std::runtime_error(std::string("truncated HCM ") + what);
        const std::uint8_t byte = payload[pos++];
        if (shift == 63 && (byte & 0xfe)) throw std::runtime_error(std::string("overflowing HCM3 ") + what);
        value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
        if (!(byte & 0x80)) return value;
    }
}

// Codes history[prime_size..] after training the predictor on history[0..prime_size)
// without emitting bits. With an empty prime this is exactly the HCM3/HCM4/HCM5 body.
void encode_body(std::vector<std::uint8_t>& out, const std::uint8_t* history, std::size_t prime_size, std::size_t total, int bits, MixerMode mode = MixerMode::Standard) {
    Predictor predictor(bits, mode);
    Encoder encoder(out);
    predictor.start();
    run_prime(predictor, history, 0, prime_size);
    run_encode(predictor, encoder, history, prime_size, total, mode);
    encoder.flush();
}

// `history` holds the prime followed by space for the target; fills the target in place.
void decode_body(std::span<const std::uint8_t> coded, std::uint8_t* history, std::size_t prime_size, std::size_t total, int bits, MixerMode mode = MixerMode::Standard) {
    Predictor predictor(bits, mode);
    Decoder decoder(coded.data(), coded.size());
    predictor.start();
    run_prime(predictor, history, 0, prime_size);
    run_decode(predictor, decoder, history, prime_size, total, mode);
}

}  // namespace

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw) {
    return encode(raw, Cm3Options{});
}

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw, Cm3Options options) {
    const MixerMode mode = mixer_mode_for(options);
    const char* magic = (mode == MixerMode::Cba) ? kCbaMagic : (mode == MixerMode::Cocob) ? kCocobMagic : kMagic;
    std::vector<std::uint8_t> out(magic, magic + 4);
    put_varint(out, raw.size());
    const int bits = table_bits_for(raw.size());
    out.push_back(static_cast<std::uint8_t>(bits));
    if (raw.empty()) return out;
    encode_body(out, raw.data(), 0, raw.size(), bits, mode);
    return out;
}

std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload) {
    return decode(payload, Cm3Options{});
}

std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload, Cm3Options options) {
    const MixerMode mode = mixer_mode_for(options);
    const char* magic = (mode == MixerMode::Cba) ? kCbaMagic : (mode == MixerMode::Cocob) ? kCocobMagic : kMagic;
    if (payload.size() < 6 || std::memcmp(payload.data(), magic, 4) != 0)
        throw std::runtime_error((mode == MixerMode::Cba) ? "not an HCM5 payload"
                                 : (mode == MixerMode::Cocob) ? "not an HCM4 payload"
                                                              : "not an HCM3 payload");
    std::size_t pos = 4;
    const std::uint64_t size = get_varint(payload, pos, "size");
    if (pos >= payload.size()) throw std::runtime_error("truncated HCM3 header");
    const int bits = payload[pos++];
    if (bits != table_bits_for(size)) throw std::runtime_error("HCM3 table size does not match payload size");
    if (size > (std::uint64_t{1} << 40)) throw std::runtime_error("HCM3 size out of range");

    if (size == 0) return {};
    if (payload.size() - pos < 4) throw std::runtime_error("truncated HCM3 arithmetic body");
    std::vector<std::uint8_t> out(checked_size(size));
    decode_body(payload.subspan(pos), out.data(), 0, out.size(), bits, mode);
    return out;
}

std::vector<std::uint8_t> encode_cocob(std::span<const std::uint8_t> raw) {
    return encode(raw, Cm3Options{.use_cocob = true});
}

std::vector<std::uint8_t> decode_cocob(std::span<const std::uint8_t> payload) {
    return decode(payload, Cm3Options{.use_cocob = true});
}

std::vector<std::uint8_t> compress_cm3_cocob(std::span<const std::uint8_t> raw) {
    return encode(raw, Cm3Options{.use_cocob = true});
}

std::vector<std::uint8_t> decompress_cm3_cocob(std::span<const std::uint8_t> payload) {
    return decode(payload, Cm3Options{.use_cocob = true});
}

std::vector<std::uint8_t> encode_cba(std::span<const std::uint8_t> raw) {
    return encode(raw, Cm3Options{.use_cba = true});
}

std::vector<std::uint8_t> decode_cba(std::span<const std::uint8_t> payload) {
    return decode(payload, Cm3Options{.use_cba = true});
}

struct PrimedModel::Impl {
    std::vector<std::uint8_t> prime;
    std::uint64_t digest;
    int bits;
    Predictor predictor;

    explicit Impl(std::span<const std::uint8_t> bytes)
        : prime(bytes.begin(), bytes.end()), digest(fnv1a64(bytes)),
          bits(table_bits_for(bytes.size() + kPrimedGroupBudget)), predictor(bits) {
        predictor.start();
        run_prime(predictor, prime.data(), 0, prime.size());
    }
};

PrimedModel::PrimedModel(std::span<const std::uint8_t> prime) {
    if (prime.size() > kMaxPrimedHistory) throw std::runtime_error("HPM3 prime exceeds 2 GiB history");
    impl_ = std::make_shared<const Impl>(prime);
}

std::size_t PrimedModel::snapshot_bytes() const {
    return sizeof(Impl) - sizeof(Predictor) + impl_->predictor.memory_bytes() + impl_->prime.capacity();
}

std::vector<std::uint8_t> PrimedModel::encode(std::span<const std::uint8_t> raw) const {
    return encode_impl(raw, false);
}

std::vector<std::uint8_t> PrimedModel::encode_impl(std::span<const std::uint8_t> raw, bool builtin) const {
    const auto& model = *impl_;
    if (raw.size() > kMaxPrimedHistory - model.prime.size())
        throw std::runtime_error("HPM3 prime + payload exceed 2 GiB history");
    const auto* magic = builtin ? kPriorMagic : kSnapshotMagic;
    std::vector<std::uint8_t> out(magic, magic + 4);
    put_varint(out, raw.size());
    put_varint(out, model.prime.size());
    for (int i = 0; i < 8; ++i)
        out.push_back(builtin ? kStaticPriorSha256[i] : static_cast<std::uint8_t>(model.digest >> (8 * i)));
    out.push_back(static_cast<std::uint8_t>(model.bits));
    if (raw.empty()) return out;
    std::vector<std::uint8_t> history;
    history.reserve(model.prime.size() + raw.size());
    history.insert(history.end(), model.prime.begin(), model.prime.end());
    history.insert(history.end(), raw.begin(), raw.end());
    auto predictor = model.predictor.clone();
    Encoder encoder(out);
    run_encode(*predictor, encoder, history.data(), model.prime.size(), history.size());
    encoder.flush();
    return out;
}

std::vector<std::uint8_t> PrimedModel::decode(std::span<const std::uint8_t> payload) const {
    return decode_impl(payload, false);
}

std::vector<std::uint8_t> PrimedModel::decode_impl(std::span<const std::uint8_t> payload, bool builtin) const {
    const auto& model = *impl_;
    if (payload.size() < 4 || std::memcmp(payload.data(), builtin ? kPriorMagic : kSnapshotMagic, 4) != 0)
        throw std::runtime_error("not an HPM3 payload");
    std::size_t pos = 4;
    const auto size = get_varint(payload, pos, "size");
    const auto prime_size = get_varint(payload, pos, "prime size");
    if (prime_size != model.prime.size()) throw std::runtime_error("HPM3 prime size mismatch");
    if (payload.size() - pos < 9) throw std::runtime_error("truncated HPM3 header");
    std::uint64_t digest = 0;
    for (int i = 0; i < 8; ++i) digest |= static_cast<std::uint64_t>(payload[pos++]) << (8 * i);
    std::uint64_t expected = model.digest;
    if (builtin) {
        expected = 0;
        for (int i = 0; i < 8; ++i) expected |= static_cast<std::uint64_t>(kStaticPriorSha256[i]) << (8 * i);
    }
    if (digest != expected) throw std::runtime_error("HPM3 prime digest mismatch");
    if (size > kMaxPrimedHistory - prime_size) throw std::runtime_error("HPM3 size out of range");
    if (payload[pos++] != model.bits) throw std::runtime_error("HPM3 table size does not match prime");
    if (size == 0) return {};
    if (payload.size() - pos < 4) throw std::runtime_error("truncated HPM3 arithmetic body");
    std::vector<std::uint8_t> history(model.prime.size() + checked_size(size, model.prime.size()));
    std::copy(model.prime.begin(), model.prime.end(), history.begin());
    auto predictor = model.predictor.clone();
    Decoder decoder(payload.data() + pos, payload.size() - pos);
    run_decode(*predictor, decoder, history.data(), model.prime.size(), history.size());
    return {history.begin() + static_cast<std::ptrdiff_t>(prime_size), history.end()};
}

namespace {
const PrimedModel& builtin_model() {
    static const PrimedModel model(kStaticPrior);
    return model;
}
}  // namespace

std::vector<std::uint8_t> encode_prior(std::span<const std::uint8_t> raw) {
    return builtin_model().encode_impl(raw, true);
}

std::vector<std::uint8_t> encode_prior_once(std::span<const std::uint8_t> raw) {
    constexpr std::size_t kPriorSize = sizeof(kStaticPrior);
    if (raw.size() > kMaxPrimedHistory - kPriorSize)
        throw std::runtime_error("HPM3 prime + payload exceed 2 GiB history");
    const int bits = table_bits_for(kPriorSize + kPrimedGroupBudget);
    std::vector<std::uint8_t> out(kPriorMagic, kPriorMagic + 4);
    put_varint(out, raw.size());
    put_varint(out, kPriorSize);
    for (int i = 0; i < 8; ++i) out.push_back(kStaticPriorSha256[i]);
    out.push_back(static_cast<std::uint8_t>(bits));
    if (raw.empty()) return out;
    std::vector<std::uint8_t> history;
    history.reserve(kPriorSize + raw.size());
    history.insert(history.end(), kStaticPrior, kStaticPrior + kPriorSize);
    history.insert(history.end(), raw.begin(), raw.end());
    Predictor predictor(bits);
    predictor.start();
    run_prime(predictor, history.data(), 0, kPriorSize);
    Encoder encoder(out);
    run_encode(predictor, encoder, history.data(), kPriorSize, history.size());
    encoder.flush();
    return out;
}

std::vector<std::uint8_t> decode_prior(std::span<const std::uint8_t> payload) {
    // Reject a different prior before paying the snapshot construction cost.
    if (payload.size() < 4 || std::memcmp(payload.data(), kPriorMagic, 4) != 0)
        throw std::runtime_error("not an HBP3 payload");
    std::size_t pos = 4;
    (void)get_varint(payload, pos, "size");
    if (get_varint(payload, pos, "prior size") != sizeof(kStaticPrior))
        throw std::runtime_error("HBP3 prior size mismatch");
    if (payload.size() - pos < 9) throw std::runtime_error("truncated HBP3 header");
    if (!std::equal(kStaticPriorSha256.begin(), kStaticPriorSha256.end(), payload.begin() + pos))
        throw std::runtime_error("HBP3 prior SHA-256 mismatch");
    return builtin_model().decode_impl(payload, true);
}

std::vector<std::uint8_t> decode_prior_once(std::span<const std::uint8_t> payload) {
    constexpr std::size_t kPriorSize = sizeof(kStaticPrior);
    if (payload.size() < 4 || std::memcmp(payload.data(), kPriorMagic, 4) != 0)
        throw std::runtime_error("not an HBP3 payload");
    std::size_t pos = 4;
    const auto size = get_varint(payload, pos, "size");
    if (get_varint(payload, pos, "prior size") != kPriorSize)
        throw std::runtime_error("HBP3 prior size mismatch");
    if (payload.size() - pos < 9) throw std::runtime_error("truncated HBP3 header");
    if (!std::equal(kStaticPriorSha256.begin(), kStaticPriorSha256.end(), payload.begin() + pos))
        throw std::runtime_error("HBP3 prior SHA-256 mismatch");
    pos += 8;
    const int expected_bits = table_bits_for(kPriorSize + kPrimedGroupBudget);
    if (size > kMaxPrimedHistory - kPriorSize) throw std::runtime_error("HPM3 size out of range");
    if (payload[pos++] != expected_bits) throw std::runtime_error("HPM3 table size does not match prime");
    if (size == 0) return {};
    if (payload.size() - pos < 4) throw std::runtime_error("truncated HPM3 arithmetic body");
    std::vector<std::uint8_t> history(kPriorSize + checked_size(size, kPriorSize));
    std::copy(kStaticPrior, kStaticPrior + kPriorSize, history.begin());
    Predictor predictor(expected_bits);
    predictor.start();
    run_prime(predictor, history.data(), 0, kPriorSize);
    Decoder decoder(payload.data() + pos, payload.size() - pos);
    run_decode(predictor, decoder, history.data(), kPriorSize, history.size());
    return {history.begin() + static_cast<std::ptrdiff_t>(kPriorSize), history.end()};
}

}  // namespace halo::cm3
