#include "halo_cm2.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace halo::cm2 {
namespace {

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
    std::array<std::int16_t, 65536> stretch{};
    std::array<std::uint32_t, 1024> reciprocal{};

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

inline std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}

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
    Mixer(int inputs, int sets, int rate, int gate, int init_weight)
        : n_(inputs), rate_(rate), gate_(gate), w_(static_cast<std::size_t>(inputs) * sets, init_weight) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        avx2_ = inputs >= 16 && __builtin_cpu_supports("avx2");
#endif
    }

    int mix(const int* x, int set) {
        x_ = x;
        base_ = static_cast<std::size_t>(set) * n_;
        std::int64_t dot = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (avx2_) dot = dot_avx2(x, w_.data() + base_, n_);
        else
#endif
        for (int i = 0; i < n_; ++i) dot += static_cast<std::int64_t>(x[i]) * w_[base_ + i];
        const int out = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
        pr_ = squash(out);
        return out;
    }

    void update(int y) {
        if (x_ == nullptr) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - pr_;
        if (err < gate_ && err > -gate_) return;
        const std::int64_t step = err * rate_;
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
        for (std::size_t base = 0; base < w_.size(); base += static_cast<std::size_t>(n_)) w_[base + static_cast<std::size_t>(i)] = weight;
    }

    void rebind(const int* x) { x_ = x; }
    std::size_t allocation_bytes() const { return w_.capacity() * sizeof(w_[0]); }

private:
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    bool avx2_ = false;

    __attribute__((target("avx2")))
    static std::int64_t dot_avx2(const int* x, const std::int32_t* w, int n) {
        __m256i sum = _mm256_setzero_si256();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            // Signed 32x32 -> 64 products: never truncate before the final >>16.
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
        // Frozen mixer rates are <=128, so error*rate fits in signed 32 bits.
        const __m256i scale = _mm256_set1_epi32(step);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i even = _mm256_srli_epi64(_mm256_mul_epi32(a, scale), 22);
            const __m256i odd = _mm256_srli_epi64(_mm256_mul_epi32(_mm256_srli_epi64(a, 32), scale), 22);
            // Only the low 32 shifted bits survive the scalar int32_t cast;
            // logical and arithmetic 64-bit shifts have identical low 32 bits.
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
    std::vector<std::int32_t> w_;
    const int* x_ = nullptr;
    std::size_t base_ = 0;
    int pr_ = 32768;
};

// Secondary estimation: refines a probability by context with 33 interpolated
// buckets. Entries are 22-bit so updates keep moving down to ~1/65536.
class Apm {
public:
    Apm(std::size_t contexts, int rate) : t_(contexts * 33), rate_(rate) {
        std::array<std::uint32_t, 33> initial;
        for (int j = 0; j < 33; ++j) initial[j] = static_cast<std::uint32_t>(squash(j * 192 - 3072)) << 6;
        for (std::size_t c = 0; c < contexts; ++c) {
            std::copy(initial.begin(), initial.end(), t_.begin() + c * 33);
        }
    }

    int p(int pr, std::size_t cx) {
        const int s = std::clamp(stretch(pr), -3071, 3071) + 3072;
        const int lo = s / 192;
        const int w = s % 192;
        idx_ = cx * 33 + lo;
        w_ = w;
        const std::uint64_t mixed = static_cast<std::uint64_t>(t_[idx_]) * (192 - w) + static_cast<std::uint64_t>(t_[idx_ + 1]) * w;
        return std::clamp(static_cast<int>((mixed / 192) >> 6), 1, 65535);
    }

    void update(int y) {
        const std::int64_t target = y ? (1 << 22) - 1 : 0;
        for (int j = 0; j < 2; ++j) {
            const int weight = j ? w_ : 192 - w_;
            const std::int64_t delta = ((target - static_cast<std::int64_t>(t_[idx_ + j])) * weight) / 192;
            t_[idx_ + j] = static_cast<std::uint32_t>(t_[idx_ + j] + (delta >> rate_));
        }
    }

    std::size_t allocation_bytes() const { return t_.capacity() * sizeof(t_[0]); }

private:
    std::vector<std::uint32_t> t_;
    int rate_;
    std::size_t idx_ = 0;
    int w_ = 0;
};

// ---------------------------------------------------------------------------
// Hashed nibble-bucket table: each slot holds a check byte and 15 bit histories
// (one per node of a nibble's binary tree). Two-way set associative.
class HashTable {
public:
    explicit HashTable(int bits) : bits_(bits), slots_(std::size_t{1} << bits) {}

    void prefetch(std::uint64_t hash) const {
        const std::size_t i = static_cast<std::size_t>(hash >> (64 - bits_));
        __builtin_prefetch(slots_[i].data(), 1, 1);
        __builtin_prefetch(slots_[i ^ 1].data(), 1, 1);
    }

    std::uint8_t* lookup(std::uint64_t hash) {
        const std::size_t i0 = static_cast<std::size_t>(hash >> (64 - bits_));
        const std::size_t i1 = i0 ^ 1;
        const auto check = static_cast<std::uint8_t>((hash >> 8) | 1);
        if (slots_[i0][0] == check) return slots_[i0].data();
        if (slots_[i1][0] == check) return slots_[i1].data();
        auto priority = [](const std::array<std::uint8_t, 16>& slot) { return (slot[1] >> 4) + (slot[1] & 15); };
        auto& victim = priority(slots_[i0]) <= priority(slots_[i1]) ? slots_[i0] : slots_[i1];
        victim.fill(0);
        victim[0] = check;
        return victim.data();
    }

    std::uint8_t* relocate(const HashTable& source, const std::uint8_t* ptr) {
        const auto offset = reinterpret_cast<std::uintptr_t>(ptr) -
                            reinterpret_cast<std::uintptr_t>(source.slots_.data());
        return slots_[offset / sizeof(slots_[0])].data();
    }
    std::size_t allocation_bytes() const { return slots_.capacity() * sizeof(slots_[0]); }

private:
    int bits_;
    std::vector<std::array<std::uint8_t, 16>> slots_;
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

    // Called at each byte boundary with the history so far (pos = bytes known).
    void update_byte(const std::uint8_t* buf, std::size_t pos) {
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
            std::uint64_t h = 0;
            for (int i = 1; i <= min_len_; ++i) h = (h + buf[pos - i] + 1) * 0x9E3779B97F4A7C15ULL;
            const std::size_t bucket = static_cast<std::size_t>(mix64(h) >> (64 - bits_)) * kWays;
            if (ptr_ == 0 || misses_ > 0 || len_ < static_cast<std::uint32_t>(min_len_)) {
                // Take the longest verified candidate; ties go to the most recent.
                std::uint32_t best_ptr = 0;
                std::uint32_t best_len = 0;
                for (int way = 0; way < kWays; ++way) {
                    const std::uint32_t candidate = table_[bucket + way];
                    if (candidate == 0 || candidate >= pos || candidate == ptr_) continue;
                    std::uint32_t n = 0;
                    const std::uint32_t limit = std::min(kMaxVerify, candidate);
                    // Compare backwards in words without reading before either
                    // history start. The byte loop locates the exact mismatch.
                    while (limit - n >= sizeof(std::uint64_t)) {
                        std::uint64_t a, b;
                        std::memcpy(&a, buf + candidate - n - sizeof(a), sizeof(a));
                        std::memcpy(&b, buf + pos - n - sizeof(b), sizeof(b));
                        if (a != b) break;
                        n += sizeof(a);
                    }
                    while (n < limit && buf[candidate - 1 - n] == buf[pos - 1 - n]) ++n;
                    if (n > best_len) {
                        best_len = n;
                        best_ptr = candidate;
                    }
                }
                if (best_len >= static_cast<std::uint32_t>(min_len_) && (ptr_ == 0 || best_len > len_)) {
                    ptr_ = best_ptr;
                    len_ = best_len;
                    misses_ = 0;
                }
            }
            if (table_[bucket] != pos) {
                for (int way = kWays - 1; way > 0; --way) table_[bucket + way] = table_[bucket + way - 1];
                table_[bucket] = static_cast<std::uint32_t>(pos);
            }
        }
        predicted_ = ptr_ != 0 ? buf[ptr_] : 0;
        length_bucket_ = length_bucket(len_);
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
    int predicted_ = 0;
    int length_bucket_ = 0;
    int expected_ = -1;
    int set_ = 0;
};

// ---------------------------------------------------------------------------

constexpr int kOrders[] = {1, 2, 3, 4, 5, 6, 7, 8};
constexpr int kNumOrders = sizeof(kOrders) / sizeof(kOrders[0]);
// + word x2, column x2, indirect x2, sparse x2, nesting, indentation,
//   word trigram, case-folded order 4, line-leading token, char-class pattern, indirect order 3, number,
//   line token+word, indent+line token, JSON key+value prefix, expected sequence x2
//   order-0 bit history
// + seven automatically discovered contexts (slots 30-36, greedy selection order)
constexpr int kNumHashed = kNumOrders + 29;
constexpr int kFirstDiscovered = kNumOrders + 22;
constexpr std::array<int, 7> kDiscoveredSeeds = {38, 43, 49, 67, 69, 34, 55};
constexpr int kNumInputs = kNumHashed * 3 + 1 + 4 * 2 + 2 + 1;

// Frozen HCM2 parameters (tuned on the pinned B3/B4 corpora; changing any of
// them changes the bitstream, so they are part of the format).
constexpr int kMixRate = 32;         // first-layer step scale
constexpr int kMixGate = 896;        // first/middle-layer error gate (16-bit units)
constexpr int kMixInit = 4096;       // first-layer initial weight (16.16)
constexpr int kMiddleRate = 128;
constexpr int kMiddleInit = 8192;
constexpr int kTopRate = 64;
constexpr int kTopGate = 96;
constexpr int kApmRate = 5;
constexpr int kLongMatchMin = 32;
constexpr int kShortMatchMin = 4;
constexpr int kMatchMaxMisses = 16;
// Final blend weights: mixer, SSE(c0), SSE(c1,c0), SSE(match), SSE(c2,c1,c0), SSE(expected byte).
constexpr std::array<int, 6> kBlend = {2, 1, 2, 3, 2, 2};
// The shared context table holds 2^(table_bits + 4) slots; match tables 2^table_bits buckets.
constexpr int kSharedTableExtraBits = 4;

class Predictor {
public:
    explicit Predictor(int table_bits)
        : table_(table_bits + kSharedTableExtraBits),
          order0_(256 * 256, 1023),
          long_match_(table_bits, kLongMatchMin, kMatchMaxMisses),
          short_match_(table_bits, kShortMatchMin, kMatchMaxMisses),
          medium_match_(table_bits, 16, kMatchMaxMisses),
          small_match_(table_bits, 8, kMatchMaxMisses),
          mix_match_(kNumInputs, 64 * 3, kMixRate, kMixGate, kMixInit),
          mix_c0_(kNumInputs, 256, kMixRate, kMixGate, kMixInit),
          mix_c1_(kNumInputs, 256 * 8, kMixRate, kMixGate, kMixInit),
          mix_class_(kNumInputs, 64 * 8, kMixRate, kMixGate, kMixInit),
          mix_extra_(kNumInputs, 16384, kMixRate, kMixGate, kMixInit),
          middle_{
              Mixer(6, 64 * 3, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(6, 256, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(6, 256 * 8, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(6, 64 * 8, kMiddleRate, kTopGate, kMiddleInit),
              Mixer(6, 16384, kMiddleRate, kTopGate, kMiddleInit),
          },
          top_(11, 1, kTopRate, kTopGate, 0),
          emap_(256 * 8 * 256, 1023),
          apm_c0_(256, kApmRate),
          apm_c1_(65536, kApmRate),
          apm_match_(64 * 3 * 256, kApmRate),
          apm_c2_(65536, kApmRate),
          apm_byte_(257 * 256, kApmRate) {
        for (int i = 0; i < kNumHashed; ++i) {
            maps_.emplace_back(256, 1023);
            run_maps_.emplace_back(64, 1023);
            slots_[i] = nullptr;
        }
        run_bits_ = table_bits + kSharedTableExtraBits;
        runs_.assign(std::size_t{1} << run_bits_, 0);
        // The top layer starts by passing middle outputs through; skip terms start at zero.
        for (int i = 0; i < 5; ++i) top_.set_input_weight(i, 65536 / 5);
    }

    int p() const { return pr_; }

    void update(int y, const std::uint8_t* buf, std::size_t pos) {
        // Learn from the bit just coded.
        if (y) update_contexts<1>();
        else update_contexts<0>();
        order0_.update(y);
        long_match_.update_bit(y);
        short_match_.update_bit(y);
        medium_match_.update_bit(y);
        small_match_.update_bit(y);
        if (emap_active_) emap_.update(y);
        mix_match_.update(y);
        mix_c0_.update(y);
        mix_c1_.update(y);
        mix_class_.update(y);
        mix_extra_.update(y);
        for (auto& middle : middle_) middle.update(y);
        top_.update(y);
        apm_c0_.update(y);
        apm_c1_.update(y);
        apm_match_.update(y);
        apm_c2_.update(y);
        apm_byte_.update(y);

        c0_ = (c0_ << 1) | y;
        ++bitpos_;
        if (bitpos_ == 8) {
            byte_update(buf, pos);
            c0_ = 1;
            bitpos_ = 0;
        }
        if (bitpos_ == 0 || bitpos_ == 4) {
            std::array<std::uint64_t, kNumHashed> lookup_hashes;
            for (int i = 0; i < kNumHashed; ++i) {
                lookup_hashes[i] = mix64(hashes_[i] + static_cast<std::uint64_t>(c0_) * 0x9E3779B97F4A7C15ULL);
                table_.prefetch(lookup_hashes[i]);
            }
            // Preserve lookup order: collisions may replace another context.
            for (int i = 0; i < kNumHashed; ++i) slots_[i] = table_.lookup(lookup_hashes[i]);
        }
        node_ = bitpos_ < 4 ? c0_ : ((1 << (bitpos_ - 4)) | (c0_ & ((1 << (bitpos_ - 4)) - 1)));
        predict();
    }

    void start() {
        for (int i = 0; i < kNumHashed; ++i) {
            const int seed = i < kNumOrders ? i : (i < kFirstDiscovered ? i + 4 : kDiscoveredSeeds[i - kFirstDiscovered]);
            hashes_[i] = mix64(static_cast<std::uint64_t>(seed + 1));
            slots_[i] = table_.lookup(mix64(hashes_[i] + 0x9E3779B97F4A7C15ULL));
        }
        lookup_runs();
        node_ = 1;
        predict();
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
        copy->mix_match_.rebind(copy->inputs_.data());
        copy->mix_c0_.rebind(copy->inputs_.data());
        copy->mix_c1_.rebind(copy->inputs_.data());
        copy->mix_class_.rebind(copy->inputs_.data());
        copy->mix_extra_.rebind(copy->inputs_.data());
        for (auto& middle : copy->middle_) middle.rebind(copy->first_outputs_.data());
        copy->top_.rebind(copy->top_inputs_.data());
        return copy;
    }

    std::size_t memory_bytes() const {
        std::size_t bytes = sizeof(*this) + table_.allocation_bytes() +
            maps_.capacity() * sizeof(StateMap) + run_maps_.capacity() * sizeof(StateMap) +
            runs_.capacity() * sizeof(runs_[0]) + order0_.allocation_bytes() +
            long_match_.allocation_bytes() + short_match_.allocation_bytes() +
            medium_match_.allocation_bytes() + small_match_.allocation_bytes() +
            mix_match_.allocation_bytes() + mix_c0_.allocation_bytes() +
            mix_c1_.allocation_bytes() + mix_class_.allocation_bytes() + top_.allocation_bytes() +
            emap_.allocation_bytes() + apm_c0_.allocation_bytes() + apm_c1_.allocation_bytes() +
            apm_match_.allocation_bytes() + apm_c2_.allocation_bytes() + apm_byte_.allocation_bytes() +
            indirect2_.capacity() * sizeof(indirect2_[0]) + indirect3_.capacity() * sizeof(indirect3_[0]);
        for (const auto& map : maps_) bytes += map.allocation_bytes();
        for (const auto& map : run_maps_) bytes += map.allocation_bytes();
        for (const auto& middle : middle_) bytes += middle.allocation_bytes();
        bytes += mix_extra_.allocation_bytes();
        return bytes;
    }

private:
    template<int Y>
    void update_contexts() {
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint8_t& state = slots_[i][node_];
            maps_[i].update(Y, true);
            state = next_state(state, Y, rng_);
            if (run_active_[i]) run_maps_[i].update(Y);
        }
    }

    // One table shared by every hashed context (the context id is part of each
    // hash), so dense contexts get room that sparse ones would waste.
    HashTable table_;
    std::vector<StateMap> maps_;
    std::array<std::uint8_t*, kNumHashed> slots_{};
    // Run model: per context, the last byte seen there and its repeat count.
    std::vector<std::uint32_t> runs_;
    std::vector<StateMap> run_maps_;
    std::array<std::uint32_t*, kNumHashed> run_entries_{};
    std::array<std::uint32_t, kNumHashed> run_checks_{};
    std::array<std::uint32_t, kNumHashed> run_values_{};
    std::array<bool, kNumHashed> run_active_{};
    int run_bits_ = 12;
    std::uint32_t rng_ = 0x9E3779B9U;

    void lookup_runs() {
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint64_t h = mix64(hashes_[i] ^ 0x5bd1e9955bd1e995ULL);
            run_entries_[i] = &runs_[static_cast<std::size_t>(h >> (64 - run_bits_))];
            __builtin_prefetch(run_entries_[i], 0, 1);
            run_checks_[i] = static_cast<std::uint32_t>(h & 0xffff);
        }
        // Entries change only in update_runs, at the next byte boundary.
        for (int i = 0; i < kNumHashed; ++i) run_values_[i] = *run_entries_[i];
    }

    void update_runs(std::uint8_t c) {
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint32_t& e = *run_entries_[i];
            const std::uint32_t count = e & 255;
            if ((e >> 16) == run_checks_[i] && count != 0 && ((e >> 8) & 255) == c) {
                if (count < 255) ++e;
            } else {
                e = (run_checks_[i] << 16) | (static_cast<std::uint32_t>(c) << 8) | 1;
            }
        }
    }
    std::array<std::uint64_t, kNumHashed> hashes_{};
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
    std::array<int, kNumInputs> inputs_{};
    std::array<int, 6> first_outputs_{};
    std::array<int, 11> top_inputs_{};


    static int char_class(int c) {
        if (c == ' ' || c == '\t') return 0;
        if (c == '\n' || c == '\r') return 1;
        if (c >= '0' && c <= '9') return 2;
        if (c >= 'A' && c <= 'Z') return 3;
        if (c >= 'a' && c <= 'z') return 4;
        if (c == '"' || c == '\'' || c == '`') return 5;
        if (c >= 128) return 6;
        return 7;
    }

    int c0_ = 1;
    int bitpos_ = 0;
    int node_ = 1;
    int pr_ = 32768;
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

    void byte_update(const std::uint8_t* buf, std::size_t pos) {
        const std::uint8_t c = buf[pos - 1];
        update_runs(c);
        hist3_ = (hist3_ << 8) | (hist2_ >> 56);
        hist2_ = (hist2_ << 8) | (last8_ >> 56);
        last8_ = (last8_ << 8) | c;
        for (int i = 0; i < kNumOrders; ++i) {
            const int order = kOrders[i];
            const std::uint64_t low = order >= 8 ? last8_ : (last8_ & ((1ULL << (8 * order)) - 1));
            const std::uint64_t mid = order <= 8 ? 0 : (order >= 16 ? hist2_ : (hist2_ & ((1ULL << (8 * (order - 8))) - 1)));
            const std::uint64_t high = order <= 16 ? 0 : (order >= 24 ? hist3_ : (hist3_ & ((1ULL << (8 * (order - 16))) - 1)));
            hashes_[i] = mix64(low ^ mix64(mid + static_cast<std::uint64_t>(order)) ^ mix64(high ^ 0xA5A5A5A5ULL) ^ (static_cast<std::uint64_t>(order) << 58) ^
                               (std::min<std::size_t>(pos, 32) < static_cast<std::size_t>(order) ? static_cast<std::uint64_t>(pos) << 40 : 0));
        }
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128 || c == '_';
        const bool upper = c >= 'A' && c <= 'Z';
        const auto previous = static_cast<std::uint8_t>(last8_ >> 8);
        const bool camel_boundary = upper && previous >= 'a' && previous <= 'z';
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
            const std::uint8_t lower = (c >= 'A' && c <= 'Z') ? static_cast<std::uint8_t>(c + 32) : c;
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
        lower4_ = (lower4_ << 8) | ((c >= 'A' && c <= 'Z') ? c + 32U : c);
        class_hist_ = ((class_hist_ << 3) | static_cast<std::uint32_t>(char_class(c))) & 0xffffff;
        if (c >= '0' && c <= '9') {
            if (number_len_ == 0) before_number_ = static_cast<std::uint8_t>(last8_ >> 8);
            if (number_len_ < 255) ++number_len_;
        } else {
            number_len_ = 0;
        }
        {
            // Indirect order 3: what followed the previous occurrence of the 3 bytes before c.
            const auto key_prev = static_cast<std::size_t>(mix64((last8_ >> 8) & 0xffffff) >> 48);
            indirect3_[key_prev] = static_cast<std::uint16_t>((indirect3_[key_prev] << 8) | c);
        }
        const std::uint64_t last3 = last8_ & 0xffffff;
        const std::uint16_t follow3 = indirect3_[static_cast<std::size_t>(mix64(last3) >> 48)];
        hashes_[kNumOrders + 10] = mix64(word_ + prev_word_ * 0x9E3779B97F4A7C15ULL + prev_word2_ * 0xC2B2AE3D27D4EB4FULL + (31ULL << 58));
        hashes_[kNumOrders + 11] = mix64(lower4_ | (32ULL << 58));
        hashes_[kNumOrders + 12] = mix64(line_token_ ^ (static_cast<std::uint64_t>(std::min<std::size_t>(pos - line_start_, 63)) << 50) ^ (static_cast<std::uint64_t>(c) << 42) ^ (33ULL << 58));
        hashes_[kNumOrders + 13] = mix64(class_hist_ | (static_cast<std::uint64_t>(c) << 24) | (34ULL << 58));
        hashes_[kNumOrders + 14] = mix64(last3 | (static_cast<std::uint64_t>(follow3) << 24) | (35ULL << 58));
        hashes_[kNumOrders + 15] = mix64(static_cast<std::uint64_t>(std::min(number_len_, 15)) | (static_cast<std::uint64_t>(before_number_) << 8) |
                                         (static_cast<std::uint64_t>(c) << 16) | (36ULL << 58));
        if (c == '\n') {
            prev_line_start_ = line_start_;
            prev_line_len_ = pos - line_start_;
            line_start_ = pos;
        }
        const std::size_t column = pos - line_start_;
        const std::uint8_t above = column < prev_line_len_ ? buf[prev_line_start_ + column] : 0;
        hashes_[kNumOrders + 0] = mix64(word_ ^ (static_cast<std::uint64_t>(alnum ? 0 : c) << 48) ^ (21ULL << 58));
        hashes_[kNumOrders + 1] = mix64(word_ * 0x9E3779B97F4A7C15ULL + prev_word_ + (22ULL << 58));
        hashes_[kNumOrders + 2] = mix64((static_cast<std::uint64_t>(above) << 16) | (std::min<std::size_t>(column, 255) << 8) | (23ULL << 58));
        hashes_[kNumOrders + 3] = mix64((static_cast<std::uint64_t>(above) << 8) | c | (24ULL << 58));

        // Indirect: what followed the previous occurrences of the last one/two bytes.
        const auto prev1 = static_cast<std::uint8_t>(last8_ >> 8);
        const auto prev2 = static_cast<std::uint16_t>(last8_ >> 8);
        indirect1_[prev1] = static_cast<std::uint16_t>((indirect1_[prev1] << 8) | c);
        indirect2_[prev2] = static_cast<std::uint16_t>((indirect2_[prev2] << 8) | c);
        const auto last2 = static_cast<std::uint16_t>(last8_);
        hashes_[kNumOrders + 4] = mix64(c | (static_cast<std::uint64_t>(indirect1_[c]) << 8) | (25ULL << 58));
        hashes_[kNumOrders + 5] = mix64(last2 | (static_cast<std::uint64_t>(indirect2_[last2]) << 16) | (26ULL << 58));
        // Sparse: skip the most recent byte(s).
        hashes_[kNumOrders + 6] = mix64(((last8_ >> 8) & 0xffff) | (27ULL << 58));
        hashes_[kNumOrders + 7] = mix64(((last8_ >> 16) & 0xffff) | (28ULL << 58));

        // Structure: bracket nesting and string state (code, JSON), indentation.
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
        hashes_[kNumOrders + 8] = mix64(static_cast<std::uint64_t>(std::min(depth_, 63)) | (static_cast<std::uint64_t>(opener) << 8) |
                                        (static_cast<std::uint64_t>(in_string_) << 16) | (static_cast<std::uint64_t>(c) << 24) | (29ULL << 58));
        hashes_[kNumOrders + 9] = mix64(static_cast<std::uint64_t>(std::min(indent_, 63)) | (static_cast<std::uint64_t>(counting_indent_) << 6) |
                                        (static_cast<std::uint64_t>(last2) << 8) | (30ULL << 58));

        // JSON: the most recent key and the bytes of its value so far.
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
        hashes_[kNumOrders + 16] = mix64(line_token_ * 0x9E3779B97F4A7C15ULL + word_ + (38ULL << 58));
        hashes_[kNumOrders + 17] = mix64(line_token_ ^ (static_cast<std::uint64_t>(std::min(indent_, 63)) << 50) ^ (39ULL << 58));
        hashes_[kNumOrders + 18] = mix64(json_key_ * 0x9E3779B97F4A7C15ULL + value_hash_ + (40ULL << 58));
        hashes_[kNumOrders + 19] = mix64(44ULL << 58);
        // Split identifier, opener/token, line prefix, JSON key/word,
        // second previous word, position in word, and number-format shape.
        hashes_[kFirstDiscovered + 0] = mix64(segment_ ^ mix64(106));
        hashes_[kFirstDiscovered + 1] = mix64(((static_cast<std::uint64_t>(opener) << 8) ^
                                               (static_cast<std::uint64_t>(last_token_) << 16) ^ last2) ^ mix64(111));
        hashes_[kFirstDiscovered + 2] = mix64((line_prefix_ ^ (last8_ & 0xffff)) ^ mix64(117));
        hashes_[kFirstDiscovered + 3] = mix64((json_key_ ^ word_) ^ mix64(135));
        hashes_[kFirstDiscovered + 4] = mix64((prev_word2_ ^ word_) ^ mix64(137));
        hashes_[kFirstDiscovered + 5] = mix64((static_cast<std::uint64_t>(std::min(word_len_, 31U)) | (prev_word_ << 5)) ^ mix64(102));
        hashes_[kFirstDiscovered + 6] = mix64((static_cast<std::uint64_t>(number_format_) ^
                                               (static_cast<std::uint64_t>(before_number_) << 32)) ^ mix64(123));

        long_match_.update_byte(buf, pos);
        short_match_.update_byte(buf, pos);
        medium_match_.update_byte(buf, pos);
        small_match_.update_byte(buf, pos);
        int sequence = long_match_.predicted_sequence(buf, pos);
        if (sequence == 65536) sequence = short_match_.predicted_sequence(buf, pos);
        hashes_[kNumOrders + 20] = mix64(static_cast<std::uint64_t>(sequence) | (45ULL << 58));
        hashes_[kNumOrders + 21] = mix64(static_cast<std::uint64_t>(sequence) | (static_cast<std::uint64_t>(c) << 17) | (46ULL << 58));
        lookup_runs();
    }

    void predict() {
        int n = 0;
        // Per context: linear probability, determinism-gated stretch, and the run model.
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint8_t state = slots_[i][node_];
            const int p = maps_[i].p(state);
            const int st = stretch(p);
            const int n0 = state >> 4;
            const int n1 = state & 15;
            const bool deterministic = state != 0 && (n0 == 0 || n1 == 0);
            inputs_[n++] = (p - 32768) >> 4;
            inputs_[n++] = deterministic ? st : 0;
            const std::uint32_t run = run_values_[i];
            const auto run_byte = static_cast<int>((run >> 8) & 255);
            run_active_[i] = (run >> 16) == run_checks_[i] && (run & 255) != 0 && ((run_byte + 256) >> (8 - bitpos_)) == c0_;
            if (run_active_[i]) {
                const int expected = (run_byte >> (7 - bitpos_)) & 1;
                inputs_[n++] = stretch(run_maps_[i].p(static_cast<std::size_t>(std::min<std::uint32_t>(run & 255, 31) * 2 + expected)));
            } else {
                inputs_[n++] = 0;
            }
        }
        const int c1 = static_cast<int>(last8_ & 0xff);
        inputs_[n++] = stretch(order0_.p(static_cast<std::size_t>(c1 * 256 + c0_)));
        const int expected = long_match_.predict(c0_, bitpos_, inputs_.data(), n);
        short_match_.predict(c0_, bitpos_, inputs_.data(), n);
        medium_match_.predict(c0_, bitpos_, inputs_.data(), n);
        small_match_.predict(c0_, bitpos_, inputs_.data(), n);

        const bool long_active = long_match_.expected() >= 0;
        const bool any_match = long_active || short_match_.expected() >= 0;
        const int match_expected = long_active ? expected : short_match_.expected();
        // Agreement between the two candidates: 0 = at most one predicts, 1 = they disagree, 2 = they agree.
        const bool both = long_active && short_match_.expected() >= 0;
        const int agreement = both ? (long_match_.predicted() == short_match_.predicted() ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? long_match_.set() : short_match_.set()) * 2 + (match_expected > 0 ? 1 : 0);
        // Which predicted bytes tend to be right after which previous byte.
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

        const int c2 = static_cast<int>((last8_ >> 8) & 0xff);
        // Previous byte plus the complete partial-byte prefix; 14-bit multiplicative hash.
        const int selector = static_cast<unsigned>(c1 * 256 + c0_) * 0x9E3779B1U >> 18;
        const int selectors[5] = {match_set, c0_, c1 * 8 + bitpos_, (char_class(c1) * 8 + char_class(c2)) * 8 + bitpos_, selector};
        first_outputs_[0] = mix_match_.mix(inputs_.data(), selectors[0]);
        first_outputs_[1] = mix_c0_.mix(inputs_.data(), selectors[1]);
        first_outputs_[2] = mix_c1_.mix(inputs_.data(), selectors[2]);
        first_outputs_[3] = mix_class_.mix(inputs_.data(), selectors[3]);
        first_outputs_[4] = mix_extra_.mix(inputs_.data(), selectors[4]);
        first_outputs_[5] = 256;
        for (int k = 0; k < 5; ++k) {
            const int middle = middle_[k].mix(first_outputs_.data(), selectors[k]);
            top_inputs_[k] = middle;
            top_inputs_[5 + k] = std::clamp(first_outputs_[k] - middle, -2 * kStretchMax, 2 * kStretchMax);
        }
        top_inputs_[10] = 256;
        const int mixed = squash(top_.mix(top_inputs_.data(), 0));

        const int expected_byte = any_match ? (long_active ? long_match_.predicted() : short_match_.predicted()) : 256;
        const std::array<int, 6> estimates = {
            mixed,
            apm_c0_.p(mixed, static_cast<std::size_t>(c0_)),
            apm_c1_.p(mixed, static_cast<std::size_t>(c0_ | (c1 << 8))),
            apm_match_.p(mixed, static_cast<std::size_t>(match_set * 256 + c0_)),
            apm_c2_.p(mixed, static_cast<std::size_t>((((c2 << 8) | c1) * 0x9E3779B1U ^ static_cast<unsigned>(c0_)) & 0xffff)),
            apm_byte_.p(mixed, static_cast<std::size_t>(expected_byte * 256 + c0_)),
        };
        std::int64_t sum = 0;
        std::int64_t total = 0;
        for (int k = 0; k < 6; ++k) {
            sum += static_cast<std::int64_t>(estimates[k]) * kBlend[k];
            total += kBlend[k];
        }
        pr_ = std::clamp(static_cast<int>((sum + total / 2) / total), 1, 65535);
    }
};

// ---------------------------------------------------------------------------
// 32-bit binary arithmetic coder with 16-bit probabilities.
class Encoder {
public:
    explicit Encoder(std::vector<std::uint8_t>& out) : out_(out) {}

    void code(int y, int p16) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(p16)) >> 16);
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
    std::vector<std::uint8_t>& out_;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
};

class Decoder {
public:
    Decoder(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | next();
    }

    int code(int p16) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(p16)) >> 16);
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
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
    std::uint32_t x_ = 0;

    std::uint32_t next() { return pos_ < size_ ? data_[pos_++] : 0; }
};

constexpr char kMagic[4] = {'H', 'C', 'M', '2'};
constexpr char kSnapshotMagic[4] = {'H', 'P', 'M', '2'};
constexpr std::uint64_t kPrimedGroupBudget = 8 * 1024 * 1024;
// Positions inside the shared history are 32-bit (match model); keep prime + target below that.
constexpr std::uint64_t kMaxPrimedHistory = (std::uint64_t{1} << 31) - 1;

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
        if (shift == 63 && (byte & 0xfe)) throw std::runtime_error(std::string("overflowing HCM2 ") + what);
        value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
        if (!(byte & 0x80)) return value;
    }
}

// Codes history[prime_size..] after training the predictor on history[0..prime_size)
// without emitting bits. With an empty prime this is exactly the HCM2 body.
void encode_body(std::vector<std::uint8_t>& out, const std::uint8_t* history, std::size_t prime_size, std::size_t total, int bits) {
    Predictor predictor(bits);
    Encoder encoder(out);
    predictor.start();
    for (std::size_t i = 0; i < total; ++i) {
        const int c = history[i];
        const bool coded = i >= prime_size;
        for (int b = 7; b >= 0; --b) {
            const int y = (c >> b) & 1;
            if (coded) encoder.code(y, predictor.p());
            predictor.update(y, history, b == 0 ? i + 1 : i);
        }
    }
    encoder.flush();
}

// `history` holds the prime followed by space for the target; fills the target in place.
void decode_body(std::span<const std::uint8_t> coded, std::uint8_t* history, std::size_t prime_size, std::size_t total, int bits) {
    Predictor predictor(bits);
    Decoder decoder(coded.data(), coded.size());
    predictor.start();
    for (std::size_t i = 0; i < prime_size; ++i) {
        const int c = history[i];
        for (int b = 7; b >= 0; --b) predictor.update((c >> b) & 1, history, b == 0 ? i + 1 : i);
    }
    for (std::size_t i = prime_size; i < total; ++i) {
        int c = 0;
        for (int b = 7; b >= 0; --b) {
            const int y = decoder.code(predictor.p());
            c = (c << 1) | y;
            if (b == 0) history[i] = static_cast<std::uint8_t>(c);
            predictor.update(y, history, b == 0 ? i + 1 : i);
        }
    }
}

}  // namespace

std::vector<std::uint8_t> encode(std::span<const std::uint8_t> raw) {
    std::vector<std::uint8_t> out(kMagic, kMagic + 4);
    put_varint(out, raw.size());
    const int bits = table_bits_for(raw.size());
    out.push_back(static_cast<std::uint8_t>(bits));
    if (raw.empty()) return out;
    encode_body(out, raw.data(), 0, raw.size(), bits);
    return out;
}

std::vector<std::uint8_t> decode(std::span<const std::uint8_t> payload) {
    if (payload.size() < 6 || std::memcmp(payload.data(), kMagic, 4) != 0) throw std::runtime_error("not an HCM2 payload");
    std::size_t pos = 4;
    const std::uint64_t size = get_varint(payload, pos, "size");
    if (pos >= payload.size()) throw std::runtime_error("truncated HCM2 header");
    const int bits = payload[pos++];
    if (bits != table_bits_for(size)) throw std::runtime_error("HCM2 table size does not match payload size");
    if (size > (std::uint64_t{1} << 40)) throw std::runtime_error("HCM2 size out of range");

    if (size == 0) return {};
    if (payload.size() - pos < 4) throw std::runtime_error("truncated HCM2 arithmetic body");
    std::vector<std::uint8_t> out(checked_size(size));
    decode_body(payload.subspan(pos), out.data(), 0, out.size(), bits);
    return out;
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
        for (std::size_t i = 0; i < prime.size(); ++i) {
            const int c = prime[i];
            for (int b = 7; b >= 0; --b)
                predictor.update((c >> b) & 1, prime.data(), b == 0 ? i + 1 : i);
        }
    }
};

PrimedModel::PrimedModel(std::span<const std::uint8_t> prime) {
    if (prime.size() > kMaxPrimedHistory) throw std::runtime_error("HPM2 prime exceeds 2 GiB history");
    impl_ = std::make_shared<const Impl>(prime);
}

std::size_t PrimedModel::snapshot_bytes() const {
    return sizeof(Impl) - sizeof(Predictor) + impl_->predictor.memory_bytes() + impl_->prime.capacity();
}

std::vector<std::uint8_t> PrimedModel::encode(std::span<const std::uint8_t> raw) const {
    const auto& model = *impl_;
    if (raw.size() > kMaxPrimedHistory - model.prime.size())
        throw std::runtime_error("HPM2 prime + payload exceed 2 GiB history");
    std::vector<std::uint8_t> out(kSnapshotMagic, kSnapshotMagic + 4);
    put_varint(out, raw.size());
    put_varint(out, model.prime.size());
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(model.digest >> (8 * i)));
    out.push_back(static_cast<std::uint8_t>(model.bits));
    if (raw.empty()) return out;
    std::vector<std::uint8_t> history;
    history.reserve(model.prime.size() + raw.size());
    history.insert(history.end(), model.prime.begin(), model.prime.end());
    history.insert(history.end(), raw.begin(), raw.end());
    auto predictor = model.predictor.clone();
    Encoder encoder(out);
    for (std::size_t i = model.prime.size(); i < history.size(); ++i) {
        const int c = history[i];
        for (int b = 7; b >= 0; --b) {
            const int y = (c >> b) & 1;
            encoder.code(y, predictor->p());
            predictor->update(y, history.data(), b == 0 ? i + 1 : i);
        }
    }
    encoder.flush();
    return out;
}

std::vector<std::uint8_t> PrimedModel::decode(std::span<const std::uint8_t> payload) const {
    const auto& model = *impl_;
    if (payload.size() < 4 || std::memcmp(payload.data(), kSnapshotMagic, 4) != 0)
        throw std::runtime_error("not an HPM2 payload");
    std::size_t pos = 4;
    const auto size = get_varint(payload, pos, "size");
    const auto prime_size = get_varint(payload, pos, "prime size");
    if (prime_size != model.prime.size()) throw std::runtime_error("HPM2 prime size mismatch");
    if (payload.size() - pos < 9) throw std::runtime_error("truncated HPM2 header");
    std::uint64_t digest = 0;
    for (int i = 0; i < 8; ++i) digest |= static_cast<std::uint64_t>(payload[pos++]) << (8 * i);
    if (digest != model.digest) throw std::runtime_error("HPM2 prime digest mismatch");
    if (size > kMaxPrimedHistory - prime_size) throw std::runtime_error("HPM2 size out of range");
    if (payload[pos++] != model.bits) throw std::runtime_error("HPM2 table size does not match prime");
    if (size == 0) return {};
    if (payload.size() - pos < 4) throw std::runtime_error("truncated HPM2 arithmetic body");
    std::vector<std::uint8_t> history(model.prime.size() + checked_size(size, model.prime.size()));
    std::copy(model.prime.begin(), model.prime.end(), history.begin());
    auto predictor = model.predictor.clone();
    Decoder decoder(payload.data() + pos, payload.size() - pos);
    for (std::size_t i = model.prime.size(); i < history.size(); ++i) {
        int c = 0;
        for (int b = 7; b >= 0; --b) {
            const int y = decoder.code(predictor->p());
            c = (c << 1) | y;
            if (b == 0) history[i] = static_cast<std::uint8_t>(c);
            predictor->update(y, history.data(), b == 0 ? i + 1 : i);
        }
    }
    return {history.begin() + static_cast<std::ptrdiff_t>(prime_size), history.end()};
}

}  // namespace halo::cm2
