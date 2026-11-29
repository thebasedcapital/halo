#include "halo_hsem.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

#include "halo_crypto.hpp"

namespace halo::hsem {
namespace {

__extension__ typedef __int128 int128;
__extension__ typedef unsigned __int128 uint128;

constexpr char kMagic[8] = {'H', 'A', 'L', 'O', 'H', 'S', 'E', '1'};
constexpr std::size_t kHeaderFixed = 8 + 4 * 5 + 32 + 4 + 4;  // magic, version, dim, tap, target, flags, sha, docs, passages
constexpr std::size_t kDocRecord = 4 + 8 + 4 + 4;
constexpr std::size_t kPassageRecord = 8 + 8 + 4 + 4 + 4 + 32;
constexpr std::uint32_t kRotIdH64x3 = 1;     // 3-pass exact rational H_64 + D + Pi orthogonal rotation
constexpr std::uint32_t kRotIdGhaH64x3 = 2;  // GHA signed-permutation preconditioner + 3-pass H_64 + D + Pi rotation
constexpr std::uint32_t kScaleShift = 30;
constexpr std::uint32_t kCosShift = 28;
constexpr std::uint32_t kDefaultQueryBits = 4;  // override at query time via HALO_HSEM_BQ=4|8
constexpr std::uint32_t kBqQShift = 13;         // Q2.13 fixed-point codebook coordinate shift (scale = 8192)
constexpr std::int32_t kBqQScale = 1 << kBqQShift;
constexpr std::int64_t kBqNormMul = 24LL * kBqQScale;  // sqrt(576) * 2^13 = 196608 (unit-variance Q2.13 coords)

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

struct Reader {
    const std::uint8_t* p;
    std::size_t n;
    std::size_t pos = 0;
    [[nodiscard]] std::size_t left() const { return n - pos; }
    std::uint32_t u32() {
        if (left() < 4) throw std::runtime_error("truncated HSEM section");
        std::uint32_t v = 0;
        for (int i = 3; i >= 0; --i) v = (v << 8) | p[pos + static_cast<std::size_t>(i)];
        pos += 4;
        return v;
    }
    std::uint64_t u64() {
        if (left() < 8) throw std::runtime_error("truncated HSEM section");
        std::uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | p[pos + static_cast<std::size_t>(i)];
        pos += 8;
        return v;
    }
};

// Round-half-away-from-zero integer division (divisor > 0).
std::int64_t div_round(std::int64_t num, std::int64_t den) {
    const std::int64_t half = den / 2;
    return num >= 0 ? (num + half) / den : -((-num + half) / den);
}

int128 div_round_i128(int128 num, int128 den) {
    const int128 half = den / 2;
    return num >= 0 ? (num + half) / den : -((-num + half) / den);
}

uint128 div_round_u128(uint128 num, uint128 den) {
    return (num + den / 2) / den;
}

// Exact integer floor(sqrt(x)) for 128-bit unsigned integers (zero floats).
uint128 isqrt_u128(uint128 x) {
    if (x == 0) return 0;
    // Count significant bits to start Newton iteration tightly above sqrt(x).
    const std::uint64_t hi = static_cast<std::uint64_t>(x >> 64);
    const unsigned bits = hi != 0
                              ? (64u + (64u - static_cast<unsigned>(std::countl_zero(hi))))
                              : (64u - static_cast<unsigned>(std::countl_zero(static_cast<std::uint64_t>(x))));
    uint128 r = uint128(1) << ((bits + 1u) / 2u);
    while (true) {
        const uint128 next = (r + x / r) >> 1;
        if (next >= r) return r;
        r = next;
    }
}

int clz_u128(uint128 x) {
    const std::uint64_t hi = static_cast<std::uint64_t>(x >> 64);
    if (hi != 0) return std::countl_zero(hi);
    const std::uint64_t lo = static_cast<std::uint64_t>(x);
    return 64 + std::countl_zero(lo);
}

std::size_t utf8_boundary(const std::uint8_t* d, std::size_t size, std::size_t pos) {
    while (pos > 0 && pos < size && (d[pos] & 0xC0u) == 0x80u) --pos;
    return pos;
}

std::array<std::uint8_t, 32> hex_to_bytes32(const std::string& hex) {
    std::array<std::uint8_t, 32> out{};
    if (hex.size() != 64) throw std::runtime_error("HSEM needs a 64-hex-digit model sha256");
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::runtime_error("HSEM model sha256 is not hex");
    };
    for (std::size_t i = 0; i < 32; ++i) out[i] = static_cast<std::uint8_t>(nib(hex[2 * i]) * 16 + nib(hex[2 * i + 1]));
    return out;
}

// Compile-time deterministic sign masks D_1, D_2, D_3 in {+1, -1}^576 (SplitMix64).
constexpr std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr std::array<std::array<std::uint64_t, kWords>, 3> make_sign_masks() {
    std::array<std::array<std::uint64_t, kWords>, 3> masks{};
    std::uint64_t state = 0x4853454d32524f54ULL;  // "HSEM2ROT"
    for (std::size_t pass = 0; pass < 3; ++pass) {
        for (std::size_t w = 0; w < kWords; ++w) {
            state = splitmix64(state + (pass * 31ULL + w + 1ULL) * 0x9e3779b97f4a7c15ULL);
            masks[pass][w] = state;
        }
    }
    return masks;
}

constexpr auto kSignMasks = make_sign_masks();

// In-place unnormalized 64-point Sylvester-Walsh-Hadamard transform (exact integer).
inline void fwht64(std::int64_t* a) {
    for (std::size_t len = 1; len < 64; len <<= 1) {
        for (std::size_t i = 0; i < 64; i += len << 1) {
            for (std::size_t j = 0; j < len; ++j) {
                const std::int64_t u = a[i + j];
                const std::int64_t v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

inline void apply_signs_and_fwht(const std::int64_t* src, std::int64_t* dst, std::size_t pass) {
    for (std::size_t w = 0; w < kWords; ++w) {
        const std::uint64_t mask = kSignMasks[pass][w];
        std::int64_t* blk = dst + w * 64;
        const std::int64_t* in_blk = src + w * 64;
        for (std::size_t k = 0; k < 64; ++k) {
            const bool neg = ((mask >> k) & 1ULL) != 0;
            blk[k] = neg ? -in_blk[k] : in_blk[k];
        }
        fwht64(blk);
    }
}

// Exact bijection Pi on {0..575}: transpose 9x64 -> 64x9 so every input block of 64
// distributes 7 or 8 elements into every output block of 64.
inline void permute_interblock(const std::int64_t* src, std::int64_t* dst) {
    for (std::size_t b = 0; b < kWords; ++b) {
        const std::int64_t* blk = src + b * 64;
        for (std::size_t k = 0; k < 64; ++k) {
            dst[k * kWords + b] = blk[k];
        }
    }
}

// Compute Q0.30 unbiased RaBitQ scale = round(2^30 * ||w||_2 / <w, g>) using pure 128-bit integer math.
std::uint32_t compute_rabitq_scale_q30(uint128 sum_sq, uint128 dot_w_g) {
    if (sum_sq == 0 || dot_w_g == 0) return 0;
    const int lz = clz_u128(sum_sq);
    const int shift = std::min<int>(static_cast<int>(kScaleShift), std::max<int>(0, (lz - 2) / 2));
    const uint128 norm_scaled = isqrt_u128(sum_sq << static_cast<unsigned>(2 * shift));
    const uint128 num = norm_scaled << static_cast<unsigned>(static_cast<int>(kScaleShift) - shift);
    uint128 s = div_round_u128(num, dot_w_g);
    const uint128 max_scale = uint128(1) << kScaleShift;
    if (s > max_scale) s = max_scale;
    if (s == 0) s = 1;
    return static_cast<std::uint32_t>(s);
}

// Quantize one rotated integer vector w = 512 * P(x - mu) into Extended RaBitQ B-bit bit-sliced code + Q0.30 scale.
void encode_rabitq_vector(const std::array<std::int64_t, kDim>& w, std::uint32_t bits,
                          std::uint64_t* out_codes, std::uint32_t& out_scale) {
    uint128 sum_sq = 0;
    uint128 l1 = 0;
    for (std::uint32_t j = 0; j < kDim; ++j) {
        const std::uint64_t a = w[j] < 0 ? static_cast<std::uint64_t>(-w[j]) : static_cast<std::uint64_t>(w[j]);
        l1 += a;
        sum_sq += static_cast<uint128>(a) * a;
    }
    std::memset(out_codes, 0, static_cast<std::size_t>(bits) * kWords * sizeof(std::uint64_t));
    if (sum_sq == 0) {
        out_scale = 0;
        return;
    }

    if (bits == 1) {
        // B = 1 (classic RaBitQ): g_j = sign(w_j) in {-1, +1}, c_j = (w_j >= 0).
        // <w, g> = ||w||_1 identically.
        for (std::uint32_t ww = 0; ww < kWords; ++ww) {
            std::uint64_t word = 0;
            for (std::uint32_t k = 0; k < 64; ++k) {
                if (w[ww * 64 + k] >= 0) word |= (1ULL << k);
            }
            out_codes[ww] = word;
        }
        out_scale = compute_rabitq_scale_q30(sum_sq, l1);
        return;
    }

    // B = 2 (Extended RaBitQ, Gao et al. SIGMOD 2025):
    // Grid g_j = 2*c_j - 3 in {-3, -1, +1, +3}.
    // Maximize cosine <w, g> / (||w|| * ||g||) exactly over all thresholds:
    // top-k coordinates by |w_j| receive |g_j| = 3, remaining (D - k) receive |g_j| = 1.
    // Numerator N_k = ||w||_1 + 2 * sum_{r=0}^{k-1} |w_{(r)}|, ||g||^2 = D + 8*k.
    std::array<std::uint32_t, kDim> order{};
    std::iota(order.begin(), order.end(), 0u);
    auto abs_w = [&](std::uint32_t idx) -> std::uint64_t {
        return w[idx] < 0 ? static_cast<std::uint64_t>(-w[idx]) : static_cast<std::uint64_t>(w[idx]);
    };
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        const std::uint64_t aa = abs_w(a), bb = abs_w(b);
        if (aa != bb) return aa > bb;
        return a < b;
    });

    // Scale N_k down if needed so N_k^2 * (D + 8k) fits comfortably in uint128.
    // max N_k <= 3 * 576 * 2^50 < 2^61; N_k^2 could reach 2^122 and * 5184 could overflow uint128.
    // Shifting N_k right by `nshift` keeps >= 55 bits of precision while preventing any overflow!
    const uint128 max_nk = l1 * 3;
    const unsigned max_nk_bits = 128u - static_cast<unsigned>(clz_u128(max_nk));
    const unsigned nshift = max_nk_bits > 56u ? (max_nk_bits - 56u) : 0u;

    std::uint32_t best_k = 0;
    uint128 best_num_s = l1 >> nshift;
    uint128 best_den = kDim;
    uint128 best_dot_w_g = l1;

    uint128 prefix = 0;
    for (std::uint32_t k = 1; k <= kDim; ++k) {
        prefix += abs_w(order[k - 1]);
        const uint128 nk = l1 + (prefix << 1);
        const uint128 nk_s = nk >> nshift;
        const uint128 den = static_cast<uint128>(kDim) + static_cast<uint128>(k) * 8u;
        // Compare (nk_s^2 / den) > (best_num_s^2 / best_den) -> (nk_s^2 * best_den) > (best_num_s^2 * den).
        // Since nk_s < 2^56, nk_s^2 < 2^112 and den <= 5184 < 2^13 -> product < 2^125 < 2^128!
        const uint128 lhs = (nk_s * nk_s) * best_den;
        const uint128 rhs = (best_num_s * best_num_s) * den;
        if (lhs > rhs) {
            best_k = k;
            best_num_s = nk_s;
            best_den = den;
            best_dot_w_g = nk;
        }
    }

    std::array<std::uint8_t, kDim> is_large{};
    for (std::uint32_t r = 0; r < best_k; ++r) is_large[order[r]] = 1;

    std::uint64_t* plane0 = out_codes;
    std::uint64_t* plane1 = out_codes + kWords;
    for (std::uint32_t ww = 0; ww < kWords; ++ww) {
        std::uint64_t w0 = 0;
        std::uint64_t w1 = 0;
        for (std::uint32_t k = 0; k < 64; ++k) {
            const std::uint32_t j = ww * 64 + k;
            // w >= 0 & large -> c=3 (11); w >= 0 & small -> c=2 (10);
            // w <  0 & small -> c=1 (01); w <  0 & large -> c=0 (00).
            const bool pos = w[j] >= 0;
            const std::uint32_t c = pos ? (is_large[j] ? 3u : 2u) : (is_large[j] ? 0u : 1u);
            if (c & 1u) w0 |= (1ULL << k);
            if (c & 2u) w1 |= (1ULL << k);
        }
        plane0[ww] = w0;
        plane1[ww] = w1;
    }
    out_scale = compute_rabitq_scale_q30(sum_sq, best_dot_w_g);
}

std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    return static_cast<std::uint32_t>(parsed);
}

// Hardware-accelerated POPCNT scan kernels for Extended RaBitQ (bit-identical to portable fallback).
struct ScoredHit {
    std::uint32_t passage = 0;
    std::int64_t score = 0;
};

template <std::uint32_t B, std::uint32_t BQ>
inline std::uint32_t popcnt_dot_portable(const std::uint64_t* code, const std::uint64_t (*q_planes)[kWords]) {
    std::uint32_t ip = 0;
    for (std::uint32_t b = 0; b < B; ++b) {
        std::uint32_t plane_ip = 0;
        const std::uint64_t* cb = code + b * kWords;
        for (std::uint32_t bq = 0; bq < BQ; ++bq) {
            const std::uint64_t* qb = q_planes[bq];
            const std::uint32_t c0 = static_cast<std::uint32_t>(std::popcount(cb[0] & qb[0])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[1] & qb[1])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[2] & qb[2]));
            const std::uint32_t c1 = static_cast<std::uint32_t>(std::popcount(cb[3] & qb[3])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[4] & qb[4])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[5] & qb[5]));
            const std::uint32_t c2 = static_cast<std::uint32_t>(std::popcount(cb[6] & qb[6])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[7] & qb[7])) +
                                     static_cast<std::uint32_t>(std::popcount(cb[8] & qb[8]));
            plane_ip += (c0 + c1 + c2) << bq;
        }
        ip += plane_ip << b;
    }
    return ip;
}

template <std::uint32_t B, std::uint32_t BQ>
void scan_rabitq_portable(const Section& s, const std::uint64_t (*q_planes)[kWords],
                          std::int64_t q_bar_sum, std::int64_t q_range, std::int64_t q_min_scaled,
                          std::vector<ScoredHit>& out) {
    constexpr std::int64_t M = (1LL << B) - 1;
    const std::size_t n = s.passages.size();
    const std::uint64_t* codes = s.codes.data();
    const std::uint32_t* scales = s.f_scale.data();
    const std::int16_t* fsums = s.f_sum.data();
    const std::int64_t m_q_bar_sum = M * q_bar_sum;
    for (std::size_t p = 0; p < n; ++p) {
        const std::uint32_t ip = popcnt_dot_portable<B, BQ>(codes + p * B * kWords, q_planes);
        const std::int64_t q_dot_g = q_range * (2 * static_cast<std::int64_t>(ip) - m_q_bar_sum) +
                                     q_min_scaled * static_cast<std::int64_t>(fsums[p]);
        out[p] = {static_cast<std::uint32_t>(p), static_cast<std::int64_t>(scales[p]) * q_dot_g};
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <std::uint32_t B, std::uint32_t BQ>
__attribute__((target("popcnt"))) void scan_rabitq_hwpopcnt(const Section& s, const std::uint64_t (*q_planes)[kWords],
                                                            std::int64_t q_bar_sum, std::int64_t q_range, std::int64_t q_min_scaled,
                                                            std::vector<ScoredHit>& out) {
    constexpr std::int64_t M = (1LL << B) - 1;
    const std::size_t n = s.passages.size();
    const std::uint64_t* codes = s.codes.data();
    const std::uint32_t* scales = s.f_scale.data();
    const std::int16_t* fsums = s.f_sum.data();
    const std::int64_t m_q_bar_sum = M * q_bar_sum;
    for (std::size_t p = 0; p < n; ++p) {
        const std::uint64_t* code = codes + p * B * kWords;
        std::uint32_t ip = 0;
        for (std::uint32_t b = 0; b < B; ++b) {
            std::uint32_t plane_ip = 0;
            const std::uint64_t* cb = code + b * kWords;
            for (std::uint32_t bq = 0; bq < BQ; ++bq) {
                const std::uint64_t* qb = q_planes[bq];
                const std::uint32_t c0 = static_cast<std::uint32_t>(__builtin_popcountll(cb[0] & qb[0])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[1] & qb[1])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[2] & qb[2]));
                const std::uint32_t c1 = static_cast<std::uint32_t>(__builtin_popcountll(cb[3] & qb[3])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[4] & qb[4])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[5] & qb[5]));
                const std::uint32_t c2 = static_cast<std::uint32_t>(__builtin_popcountll(cb[6] & qb[6])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[7] & qb[7])) +
                                         static_cast<std::uint32_t>(__builtin_popcountll(cb[8] & qb[8]));
                plane_ip += (c0 + c1 + c2) << bq;
            }
            ip += plane_ip << b;
        }
        const std::int64_t q_dot_g = q_range * (2 * static_cast<std::int64_t>(ip) - m_q_bar_sum) +
                                     q_min_scaled * static_cast<std::int64_t>(fsums[p]);
        out[p] = {static_cast<std::uint32_t>(p), static_cast<std::int64_t>(scales[p]) * q_dot_g};
    }
}
#endif

template <std::uint32_t B, std::uint32_t BQ>
void dispatch_scan_rabitq(const Section& s, const std::uint64_t (*q_planes)[kWords],
                          std::int64_t q_bar_sum, std::int64_t q_range, std::int64_t q_min_scaled,
                          std::vector<ScoredHit>& out) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_popcnt = __builtin_cpu_supports("popcnt");
    if (has_popcnt) {
        scan_rabitq_hwpopcnt<B, BQ>(s, q_planes, q_bar_sum, q_range, q_min_scaled, out);
        return;
    }
#endif
    scan_rabitq_portable<B, BQ>(s, q_planes, q_bar_sum, q_range, q_min_scaled, out);
}

// FlyHash / BioHash (Gem #13): deterministic sparse {+1, -1} expansion (M = 1024, fan-in = 48)
// followed by k-Winner-Take-All (k = 16) packed into 20 bytes/passage (16 * 10 bits).
struct FlyEdge {
    std::uint16_t idx[kFlyFanIn]{};
    std::uint64_t neg_mask = 0;
};

struct FlyCell {
    std::int64_t act = 0;
    std::uint16_t idx = 0;
};

const std::array<FlyEdge, kFlyExpansion>& fly_edges() {
    static const std::array<FlyEdge, kFlyExpansion> edges = [] {
        std::array<FlyEdge, kFlyExpansion> tbl{};
        std::uint64_t state = 0x464c594841534833ULL;  // "FLYHASH3"
        const auto next_u64 = [&state] {
            state += 0x9e3779b97f4a7c15ULL;
            std::uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        for (std::uint32_t m = 0; m < kFlyExpansion; ++m) {
            for (std::uint32_t t = 0; t < kFlyFanIn; ++t) {
                std::uint16_t coord = 0;
                bool dup = true;
                while (dup) {
                    coord = static_cast<std::uint16_t>(next_u64() % kDim);
                    dup = false;
                    for (std::uint32_t prev = 0; prev < t; ++prev) {
                        if (tbl[m].idx[prev] == coord) {
                            dup = true;
                            break;
                        }
                    }
                }
                tbl[m].idx[t] = coord;
                if ((next_u64() & 1ULL) != 0ULL) tbl[m].neg_mask |= (1ULL << t);
            }
        }
        return tbl;
    }();
    return edges;
}

template <typename T>
std::array<FlyCell, kFlyExpansion> fly_project(const T* v) {
    const auto& edges = fly_edges();
    std::array<FlyCell, kFlyExpansion> cells{};
    for (std::uint32_t m = 0; m < kFlyExpansion; ++m) {
        const auto& e = edges[m];
        std::int64_t sum = 0;
        const std::uint64_t nm = e.neg_mask;
        for (std::uint32_t t = 0; t < kFlyFanIn; ++t) {
            const std::int64_t val = static_cast<std::int64_t>(v[e.idx[t]]);
            sum += ((nm >> t) & 1ULL) ? -val : val;
        }
        cells[m] = {sum, static_cast<std::uint16_t>(m)};
    }
    return cells;
}

inline bool fly_cell_better(const FlyCell& a, const FlyCell& b) {
    if (a.act != b.act) return a.act > b.act;
    return a.idx < b.idx;
}

template <typename T>
std::array<std::uint16_t, kFlyTopK> fly_select_top_k(const T* v) {
    auto cells = fly_project(v);
    std::partial_sort(cells.begin(), cells.begin() + kFlyTopK, cells.end(), fly_cell_better);
    std::array<std::uint16_t, kFlyTopK> winners{};
    for (std::uint32_t i = 0; i < kFlyTopK; ++i) winners[i] = cells[i].idx;
    std::sort(winners.begin(), winners.end());
    return winners;
}

void pack_fly_winners(const std::array<std::uint16_t, kFlyTopK>& winners, std::uint8_t* out20) {
    std::memset(out20, 0, kFlyBytes);
    for (std::uint32_t i = 0; i < kFlyTopK; ++i) {
        const std::uint32_t bit = i * 10u;
        const std::uint32_t byte = bit / 8u;
        const std::uint32_t shift = bit % 8u;
        const std::uint32_t w = winners[i] & 0x3ffu;
        out20[byte] |= static_cast<std::uint8_t>((w << shift) & 0xffu);
        out20[byte + 1] |= static_cast<std::uint8_t>((w >> (8u - shift)) & 0xffu);
        if (shift > 6u) {
            out20[byte + 2] |= static_cast<std::uint8_t>((w >> (16u - shift)) & 0xffu);
        }
    }
}

std::array<std::uint16_t, kFlyTopK> unpack_fly_winners(const std::uint8_t* in20) {
    std::array<std::uint16_t, kFlyTopK> winners{};
    for (std::uint32_t i = 0; i < kFlyTopK; ++i) {
        const std::uint32_t bit = i * 10u;
        const std::uint32_t byte = bit / 8u;
        const std::uint32_t shift = bit % 8u;
        std::uint32_t v = static_cast<std::uint32_t>(in20[byte]) |
                          (static_cast<std::uint32_t>(in20[byte + 1]) << 8);
        if (shift > 6u) {
            v |= (static_cast<std::uint32_t>(in20[byte + 2]) << 16);
        }
        winners[i] = static_cast<std::uint16_t>((v >> shift) & 0x3ffu);
    }
    return winners;
}

// Greedy Hadamard Alignment (GHA) exact orthogonal signed-permutation preconditioner P_0 on R^576.
// Disperses LLM outlier channels (including SmolLM2's known outlier channels 199 & 507 plus
// deterministic stride-coprime shuffle idx -> (idx * 73 + 17) % 576) into distinct 64-dim WHT blocks
// so no two outlier dimensions share a block before the 3-pass H_64/8 WHT rotation.
constexpr std::array<std::uint16_t, kDim> make_gha_perm() {
    std::array<std::uint16_t, kDim> perm{};
    for (std::uint32_t i = 0; i < kDim; ++i) {
        perm[i] = static_cast<std::uint16_t>((i * 73u + 17u) % kDim);
    }
    // Under (i * 73 + 17) % 576, 199 -> 144 (WHT block 2) and 507 -> 164 (also WHT block 2).
    // Swap 507's target with the channel targeting WHT block 6 (slot 164 + 4*64 = 420)
    // so the permutation remains an exact bijection while guaranteeing 199 and 507 occupy distinct blocks.
    const std::uint16_t target_507 = perm[507];
    const std::uint16_t desired_507 = static_cast<std::uint16_t>((target_507 + 4u * 64u) % kDim);
    for (std::uint32_t i = 0; i < kDim; ++i) {
        if (perm[i] == desired_507) {
            perm[507] = desired_507;
            perm[i] = target_507;
            break;
        }
    }
    return perm;
}

constexpr std::array<std::uint64_t, kWords> make_gha_sign_masks() {
    std::array<std::uint64_t, kWords> masks{};
    std::uint64_t state = 0x4853454d34474841ULL;  // "HSEM4GHA"
    for (std::size_t w = 0; w < kWords; ++w) {
        state = splitmix64(state + (w + 1ULL) * 0x9e3779b97f4a7c15ULL);
        masks[w] = state;
    }
    return masks;
}

constexpr auto kGhaPerm = make_gha_perm();
constexpr auto kGhaSignMasks = make_gha_sign_masks();

inline void apply_gha_preconditioner(const std::int64_t* src, std::int64_t* dst) {
    for (std::uint32_t w = 0; w < kWords; ++w) {
        const std::uint64_t mask = kGhaSignMasks[w];
        for (std::uint32_t k = 0; k < 64; ++k) {
            const std::uint32_t idx = w * 64u + k;
            const bool neg = ((mask >> k) & 1ULL) != 0;
            dst[kGhaPerm[idx]] = neg ? -src[idx] : src[idx];
        }
    }
}

// Offline-optimal 16-centroid 2D spherical/Gaussian Lloyd-Max codebook for the exact
// block marginal f_{2,576} on sqrt(576) * S^{575} (Ann et al. arXiv:2605.19972):
// 5-fold symmetric 1+5+5+5 star (origin + r1=0.8719 + r2=1.7107 + r3=2.0097),
// quantized in exact Q2.13 (scale = 8192). Achieves MSE/dim = 0.1083 vs 0.1182 for
// 1D 4-level Extended RaBitQ B=2 (-8.4% quantization distortion at the same 148 B/passage).
// Because centroid 0 is (0, 0), every block's nearest centroid satisfies <u_b, c_b> >= ||c_b||^2 / 2 >= 0,
// guaranteeing strictly positive <w, c_hat> and bounded Q0.30 scale <= 2^30 for every nonzero vector.
constexpr std::int16_t kBqCodebook[kBqCentroids][2] = {
    {     0,      0},
    {  7142,      0},
    {  2207,   6793},
    { -5778,   4198},
    { -5778,  -4198},
    {  2207,  -6793},
    { 11338,   8237},
    { -4331,  13328},
    {-14014,      0},
    { -4331, -13328},
    { 11338,  -8237},
    { 16463,      0},
    {  5087,  15657},
    {-13319,   9677},
    {-13319,  -9677},
    {  5087, -15657},
};

// Compute exact unbiased BlockQuant Q0.30 scale = round(2^30 * 2^13 * ||w||_2 / <w, c_hat>) in pure uint128 math.
std::uint32_t compute_blockquant_scale_q30(uint128 sum_sq, uint128 dot_w_c) {
    if (sum_sq == 0 || dot_w_c == 0) return 0;
    constexpr int kTotalShift = static_cast<int>(kScaleShift + kBqQShift);  // 43
    const int lz = clz_u128(sum_sq);
    const int s = std::min<int>(kTotalShift, std::max<int>(0, (lz - 2) / 2));
    const uint128 norm_s = isqrt_u128(sum_sq << static_cast<unsigned>(2 * s));
    const int rem = kTotalShift - s;
    const int norm_lz = clz_u128(norm_s);
    uint128 num = 0;
    uint128 den = dot_w_c;
    if (rem <= norm_lz - 1) {
        num = norm_s << static_cast<unsigned>(rem);
    } else {
        const unsigned drop = static_cast<unsigned>(rem - (norm_lz - 1));
        num = norm_s << static_cast<unsigned>(norm_lz - 1);
        den >>= drop;
        if (den == 0) return static_cast<std::uint32_t>(1u << kScaleShift);
    }
    uint128 sc = div_round_u128(num, den);
    const uint128 max_scale = uint128(1) << kScaleShift;
    if (sc > max_scale) sc = max_scale;
    if (sc == 0) sc = 1;
    return static_cast<std::uint32_t>(sc);
}

// Quantize one GHA-rotated integer vector w = 512 * P_gha(x - mu) into HSEM4 BlockQuant (p=2, B=2)
// packed 4-bit centroid codes (144 B) + Q0.30 unbiased scale (4 B). Pure integer arithmetic.
void encode_blockquant_vector(const std::array<std::int64_t, kDim>& w,
                              std::uint8_t* out_codes, std::uint32_t& out_scale) {
    uint128 sum_sq = 0;
    for (std::uint32_t j = 0; j < kDim; ++j) {
        const std::uint64_t a = w[j] < 0 ? static_cast<std::uint64_t>(-w[j]) : static_cast<std::uint64_t>(w[j]);
        sum_sq += static_cast<uint128>(a) * a;
    }
    std::memset(out_codes, 0, kBqBytes);
    if (sum_sq == 0) {
        out_scale = 0;
        return;
    }

    // Normalize w into Q2.13 unit-variance coordinates u_j = round(w_j * sqrt(576) * 8192 / ||w||_2).
    const int lz = clz_u128(sum_sq);
    const int norm_shift = std::min<int>(16, std::max<int>(0, (lz - 2) / 2));
    const uint128 norm_s = isqrt_u128(sum_sq << static_cast<unsigned>(2 * norm_shift));
    const int128 norm_den = static_cast<int128>(norm_s);
    std::array<std::int64_t, kDim> u{};
    for (std::uint32_t j = 0; j < kDim; ++j) {
        const int128 num = (static_cast<int128>(w[j]) * kBqNormMul) << static_cast<unsigned>(norm_shift);
        u[j] = static_cast<std::int64_t>(div_round_i128(num, norm_den));
    }

    int128 dot_w_c = 0;
    for (std::uint32_t b = 0; b < kBqBlocks; ++b) {
        const std::int64_t u0 = u[2u * b];
        const std::int64_t u1 = u[2u * b + 1u];
        std::uint32_t best_c = 0;
        std::int64_t best_d2 = u0 * u0 + u1 * u1;  // centroid 0 is (0, 0)
        for (std::uint32_t c = 1; c < kBqCentroids; ++c) {
            const std::int64_t d0 = u0 - kBqCodebook[c][0];
            const std::int64_t d1 = u1 - kBqCodebook[c][1];
            const std::int64_t d2 = d0 * d0 + d1 * d1;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_c = c;
            }
        }
        if ((b & 1u) == 0u) {
            out_codes[b >> 1] = static_cast<std::uint8_t>(best_c);
        } else {
            out_codes[b >> 1] |= static_cast<std::uint8_t>(best_c << 4);
        }
        dot_w_c += static_cast<int128>(w[2u * b]) * kBqCodebook[best_c][0] +
                   static_cast<int128>(w[2u * b + 1u]) * kBqCodebook[best_c][1];
    }

    if (dot_w_c <= 0) {
        out_scale = 0;
        return;
    }
    out_scale = compute_blockquant_scale_q30(sum_sq, static_cast<uint128>(dot_w_c));
}

}  // namespace

std::array<std::int64_t, kDim> rotate_exact_scaled(const std::int64_t* in) {
    std::array<std::int64_t, kDim> a{};
    std::array<std::int64_t, kDim> tmp{};
    apply_signs_and_fwht(in, a.data(), 0);
    permute_interblock(a.data(), tmp.data());
    apply_signs_and_fwht(tmp.data(), a.data(), 1);
    permute_interblock(a.data(), tmp.data());
    apply_signs_and_fwht(tmp.data(), a.data(), 2);
    return a;
}

std::array<std::int64_t, kDim> rotate(const std::int64_t* in) {
    auto a = rotate_exact_scaled(in);
    for (auto& v : a) v = div_round(v, 512);
    return a;
}

std::array<std::int64_t, kDim> rotate_gha_exact_scaled(const std::int64_t* in) {
    std::array<std::int64_t, kDim> pre{};
    apply_gha_preconditioner(in, pre.data());
    return rotate_exact_scaled(pre.data());
}

std::array<std::int64_t, kDim> rotate_gha(const std::int64_t* in) {
    auto a = rotate_gha_exact_scaled(in);
    for (auto& v : a) v = div_round(v, 512);
    return a;
}

Receipt make_receipt(const std::uint8_t* file, std::size_t size, std::uint64_t start, std::uint64_t end) {
    if (start >= end || end > size) throw std::runtime_error("HSEM receipt range outside file");
    std::uint64_t newlines_before = 0;
    std::size_t line_begin = 0;
    for (std::size_t i = 0; i < start; ++i) {
        if (file[i] == '\n') {
            ++newlines_before;
            line_begin = i + 1;
        }
    }
    std::uint64_t newlines_inside = 0;
    for (std::size_t i = static_cast<std::size_t>(start); i + 1 < end; ++i) newlines_inside += file[i] == '\n';
    std::size_t line_end = static_cast<std::size_t>(end) - 1;
    while (line_end < size && file[line_end] != '\n') ++line_end;
    if (line_end < size) ++line_end;  // keep the line ending, like read_file
    Receipt r;
    r.first_line = static_cast<std::uint32_t>(newlines_before + 1);
    r.last_line = static_cast<std::uint32_t>(newlines_before + 1 + newlines_inside);
    r.span_sha256 = halo::crypto::sha256(std::span<const std::uint8_t>(file + line_begin, line_end - line_begin));
    return r;
}

std::string hex(const std::array<std::uint8_t, 32>& digest) {
    static constexpr char lut[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = lut[digest[i] >> 4];
        out[2 * i + 1] = lut[digest[i] & 15u];
    }
    return out;
}

std::vector<ByteRange> plan_passages(const std::uint8_t* d, std::size_t size) {
    // Lines keep their '\n'; over-long lines are cut at the last ASCII space within kPlanHard bytes.
    std::vector<ByteRange> pieces;
    std::size_t s = 0;
    while (s < size) {
        const void* nl = std::memchr(d + s, '\n', size - s);
        std::size_t e = nl == nullptr ? size : static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl) - d) + 1;
        while (e - s > kPlanHard) {
            std::size_t cut = s + kPlanHard;
            std::size_t k = std::string::npos;
            for (std::size_t q = cut; q-- > s + 1;) {
                if (d[q] == ' ') {
                    k = q;
                    break;
                }
            }
            cut = (k != std::string::npos && k > s) ? k + 1 : utf8_boundary(d, size, cut);
            if (cut <= s) cut = s + kPlanHard;
            pieces.push_back({s, cut});
            s = cut;
        }
        pieces.push_back({s, e});
        s = e;
    }
    std::vector<ByteRange> out;
    bool open = false;
    std::uint64_t ps = 0;
    std::uint64_t acc = 0;
    for (const auto& piece : pieces) {
        const std::uint64_t n = piece.end - piece.start;
        if (open && acc + n > kPlanMax) {
            out.push_back({ps, ps + acc});
            open = false;
            acc = 0;
        }
        if (!open) {
            ps = piece.start;
            open = true;
        }
        acc += n;
        if (acc >= kPlanTarget) {
            out.push_back({ps, ps + acc});
            open = false;
            acc = 0;
        }
    }
    if (open && acc > 0) {
        if (acc < kPlanTail && !out.empty()) out.back().end = ps + acc;
        else out.push_back({ps, ps + acc});
    }
    return out;
}

Pooler::Pooler(const hdet1::DetSession& session, const std::vector<std::uint8_t>& raw, std::vector<ByteRange> docs, int tap_layer)
    : session_(session), tap_layer_(tap_layer) {
    if (docs.empty()) docs.push_back({0, raw.size()});
    for (const auto& doc : docs) {
        if (doc.start > doc.end || doc.end > raw.size()) throw std::runtime_error("HSEM document range outside unit");
        for (auto range : plan_passages(raw.data() + doc.start, static_cast<std::size_t>(doc.end - doc.start))) {
            passages_.push_back({range.start + doc.start, range.end + doc.start});
        }
    }
    sums_.assign(passages_.size() * kDim, 0);
    counts_.assign(passages_.size(), 0);
    passage_starts_.reserve(passages_.size());
    for (const auto& r : passages_) passage_starts_.push_back(r.start);
    if (passage_starts_.size() >= 16) {
        passage_pgm_ = halo::pgm::PgmIndex::build(passage_starts_, 16);
    }
}

void Pooler::on_begin(const std::vector<std::int32_t>& tokens, int block) {
    block_ = block > 0 ? block : 1024;
    std::fill(sums_.begin(), sums_.end(), 0);
    std::fill(counts_.begin(), counts_.end(), 0u);
    token_start_.resize(tokens.size());
    std::uint64_t at = 0;
    std::vector<std::int32_t> one(1);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        token_start_[i] = at;
        one[0] = tokens[i];
        at += session_.detokenize(one).size();
    }
}

void Pooler::on_state(std::size_t token_index, const std::int32_t* final_hidden, const std::int32_t* tap_hidden) {
    if (token_index == 0 || token_index % static_cast<std::size_t>(block_) == 0 || token_index > token_start_.size()) return;
    const std::int32_t* h = tap_layer_ >= 0 ? tap_hidden : final_hidden;
    if (h == nullptr) throw std::runtime_error("HSEM hidden state unavailable (tap layer out of range?)");
    const std::uint64_t at = token_start_[token_index - 1];
    // Passages are sorted and disjoint: last passage whose start <= at.
    std::size_t lo = 0;
    if (!passage_pgm_.empty()) {
        lo = passage_pgm_.upper_bound(passage_starts_, at);
    } else {
        std::size_t hi = passages_.size();
        while (lo < hi) {
            const std::size_t mid = (lo + hi) / 2;
            if (passages_[mid].start <= at) lo = mid + 1;
            else hi = mid;
        }
    }
    if (lo == 0) return;
    const std::size_t p = lo - 1;
    if (at >= passages_[p].end) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto* acc = sums_.data() + p * kDim;
    for (std::uint32_t j = 0; j < kDim; ++j) acc[j] += h[j];
    ++counts_[p];
}

std::vector<PooledPassage> Pooler::finish() const {
    std::vector<PooledPassage> out;
    for (std::size_t p = 0; p < passages_.size(); ++p) {
        if (counts_[p] == 0) continue;
        PooledPassage pp;
        pp.start = passages_[p].start;
        pp.end = passages_[p].end;
        pp.tokens = counts_[p];
        pp.mean.resize(kDim);
        for (std::uint32_t j = 0; j < kDim; ++j) pp.mean[j] = static_cast<std::int32_t>(div_round(sums_[p * kDim + j], counts_[p]));
        out.push_back(std::move(pp));
    }
    return out;
}

void Section::finalize_norms() {
    doc_firsts.resize(docs.size());
    for (std::size_t i = 0; i < docs.size(); ++i) doc_firsts[i] = docs[i].first;
    if (doc_firsts.size() >= 16) {
        doc_pgm = halo::pgm::PgmIndex::build(doc_firsts, 16);
    } else {
        doc_pgm = {};
    }
    if (version == kVersionV1) {
        f_sum.clear();
        fly_postings.clear();
        norm2.assign(passages.size(), 0);
        for (std::size_t p = 0; p < passages.size(); ++p) {
            std::uint32_t s = 0;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                const std::int32_t v = vectors[p * kDim + j];
                s += static_cast<std::uint32_t>(v * v);
            }
            norm2[p] = s;
        }
        return;
    }
    if (version == kVersionV3) {
        norm2.clear();
        f_sum.clear();
        fly_postings.assign(kFlyExpansion, {});
        for (std::size_t p = 0; p < passages.size(); ++p) {
            const auto winners = unpack_fly_winners(fly_codes.data() + p * kFlyBytes);
            for (const auto w : winners) {
                fly_postings[w].push_back(static_cast<std::uint32_t>(p));
            }
        }
        return;
    }
    if (version == kVersionV4) {
        norm2.clear();
        f_sum.clear();
        fly_postings.clear();
        return;
    }
    norm2.clear();
    fly_postings.clear();
    f_sum.assign(passages.size(), 0);
    const std::int32_t m = static_cast<std::int32_t>((1u << bits) - 1u);
    const std::size_t stride = static_cast<std::size_t>(bits) * kWords;
    for (std::size_t p = 0; p < passages.size(); ++p) {
        const std::uint64_t* code = codes.data() + p * stride;
        std::int32_t sum_c = 0;
        for (std::uint32_t b = 0; b < bits; ++b) {
            std::int32_t pop = 0;
            for (std::uint32_t w = 0; w < kWords; ++w) {
                pop += static_cast<std::int32_t>(std::popcount(code[b * kWords + w]));
            }
            sum_c += pop << b;
        }
        f_sum[p] = static_cast<std::int16_t>(2 * sum_c - static_cast<std::int32_t>(kDim) * m);
    }
}

std::vector<std::int8_t> quantize(const Section& section, const std::vector<std::int32_t>& mean) {
    if (mean.size() != kDim || section.mean.size() != kDim) throw std::runtime_error("HSEM vector dimension mismatch");
    std::array<std::int64_t, kDim> v{};
    std::int64_t maxabs = 0;
    for (std::uint32_t j = 0; j < kDim; ++j) {
        v[j] = static_cast<std::int64_t>(mean[j]) - section.mean[j];
        maxabs = std::max<std::int64_t>(maxabs, v[j] < 0 ? -v[j] : v[j]);
    }
    std::vector<std::int8_t> q(kDim, 0);
    if (maxabs == 0) return q;
    if (section.version == kVersionV2 || section.version == kVersionV3) {
        // Apply exact rational orthogonal rotation P before int8 scaling so outlier spikes
        // are spread across all 576 coordinates without crushing dynamic range.
        const auto w = rotate_exact_scaled(v.data());
        std::int64_t wmax = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            wmax = std::max<std::int64_t>(wmax, w[j] < 0 ? -w[j] : w[j]);
        }
        if (wmax == 0) return q;
        for (std::uint32_t j = 0; j < kDim; ++j) q[j] = static_cast<std::int8_t>(div_round(w[j] * 127, wmax));
        return q;
    }
    if (section.version == kVersionV4) {
        // Apply exact GHA signed-permutation preconditioner + 3-pass H_64/8 WHT rotation before int8 scaling.
        const auto w = rotate_gha_exact_scaled(v.data());
        std::int64_t wmax = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            wmax = std::max<std::int64_t>(wmax, w[j] < 0 ? -w[j] : w[j]);
        }
        if (wmax == 0) return q;
        for (std::uint32_t j = 0; j < kDim; ++j) q[j] = static_cast<std::int8_t>(div_round(w[j] * 127, wmax));
        return q;
    }
    for (std::uint32_t j = 0; j < kDim; ++j) q[j] = static_cast<std::int8_t>(div_round(v[j] * 127, maxabs));
    return q;
}

Section build_section_with_options(const std::vector<DocInput>& docs, int tap_layer, const std::string& model_sha256_hex,
                                   std::uint32_t version, std::uint32_t bits) {
    if (version != kVersionV1 && version != kVersionV2 && version != kVersionV3 && version != kVersionV4) {
        throw std::runtime_error("unsupported HSEM version");
    }
    if (version == kVersionV2 && bits != 1 && bits != 2) {
        throw std::runtime_error("unsupported HSEM2 RaBitQ bit width (expected 1 or 2)");
    }
    Section s;
    s.version = version;
    s.bits = version == kVersionV2 ? bits
           : (version == kVersionV3 ? kFlyTopK
           : (version == kVersionV4 ? kBqBits : 0u));
    s.tap = tap_layer < 0 ? kNoTap : static_cast<std::uint32_t>(tap_layer);
    s.model_sha256 = hex_to_bytes32(model_sha256_hex);
    s.mean.assign(kDim, 0);
    std::size_t total = 0;
    std::vector<std::int64_t> sum(kDim, 0);
    for (const auto& d : docs) {
        for (const auto& p : d.passages) {
            if (p.mean.size() != kDim) throw std::runtime_error("HSEM pooled vector has wrong dimension");
            for (std::uint32_t j = 0; j < kDim; ++j) sum[j] += p.mean[j];
            ++total;
        }
    }
    if (total >= 2) {
        for (std::uint32_t j = 0; j < kDim; ++j) s.mean[j] = static_cast<std::int32_t>(div_round(sum[j], static_cast<std::int64_t>(total)));
    }
    if (version == kVersionV2) {
        s.codes.reserve(total * static_cast<std::size_t>(bits) * kWords);
        s.f_scale.reserve(total);
    } else if (version == kVersionV3) {
        s.fly_codes.reserve(total * kFlyBytes);
    } else if (version == kVersionV4) {
        s.bq_codes.reserve(total * kBqBytes);
        s.f_scale.reserve(total);
    } else {
        s.vectors.reserve(total * kDim);
    }
    for (const auto& d : docs) {
        if (d.passages.empty()) continue;
        Doc doc;
        doc.doc_id = d.doc_id;
        doc.size = d.size;
        doc.first = static_cast<std::uint32_t>(s.passages.size());
        doc.count = static_cast<std::uint32_t>(d.passages.size());
        for (const auto& p : d.passages) {
            s.passages.push_back({p.start, p.end, p.tokens, p.receipt});
            if (version == kVersionV1) {
                const auto q = quantize(s, p.mean);
                s.vectors.insert(s.vectors.end(), q.begin(), q.end());
            } else if (version == kVersionV3) {
                const auto q = quantize(s, p.mean);
                const auto winners = fly_select_top_k(q.data());
                const std::size_t base = s.fly_codes.size();
                s.fly_codes.resize(base + kFlyBytes, 0);
                pack_fly_winners(winners, s.fly_codes.data() + base);
            } else if (version == kVersionV4) {
                std::array<std::int64_t, kDim> centered{};
                for (std::uint32_t j = 0; j < kDim; ++j) {
                    centered[j] = static_cast<std::int64_t>(p.mean[j]) - s.mean[j];
                }
                const auto rotated = rotate_gha_exact_scaled(centered.data());
                const std::size_t base = s.bq_codes.size();
                s.bq_codes.resize(base + kBqBytes, 0);
                std::uint32_t scale = 0;
                encode_blockquant_vector(rotated, s.bq_codes.data() + base, scale);
                s.f_scale.push_back(scale);
            } else {
                std::array<std::int64_t, kDim> centered{};
                for (std::uint32_t j = 0; j < kDim; ++j) {
                    centered[j] = static_cast<std::int64_t>(p.mean[j]) - s.mean[j];
                }
                const auto rotated = rotate_exact_scaled(centered.data());
                const std::size_t base = s.codes.size();
                s.codes.resize(base + static_cast<std::size_t>(bits) * kWords, 0);
                std::uint32_t scale = 0;
                encode_rabitq_vector(rotated, bits, s.codes.data() + base, scale);
                s.f_scale.push_back(scale);
            }
        }
        s.docs.push_back(doc);
    }
    s.finalize_norms();
    return s;
}

Section build_section(const std::vector<DocInput>& docs, int tap_layer, const std::string& model_sha256_hex) {
    const std::uint32_t version = env_u32("HALO_HSEM_VERSION", kVersion);
    const std::uint32_t bits = env_u32("HALO_HSEM_BITS", kDefaultBits);
    return build_section_with_options(docs, tap_layer, model_sha256_hex, version, bits);
}

std::vector<std::uint8_t> encode_section(const Section& s) {
    if (s.version != kVersionV1 && s.version != kVersionV2 && s.version != kVersionV3 && s.version != kVersionV4) {
        throw std::runtime_error("unsupported HSEM version in encode_section");
    }
    if (s.version == kVersionV1 && s.vectors.size() != s.passages.size() * kDim) {
        throw std::runtime_error("inconsistent HSEM1 vector payload size in encode_section");
    }
    if (s.version == kVersionV2) {
        if (s.bits != 1 && s.bits != 2) {
            throw std::runtime_error("unsupported HSEM2 bit width in encode_section");
        }
        if (s.codes.size() != s.passages.size() * static_cast<std::size_t>(s.bits) * kWords ||
            s.f_scale.size() != s.passages.size()) {
            throw std::runtime_error("inconsistent HSEM2 RaBitQ payload size in encode_section");
        }
    }
    if (s.version == kVersionV3 && s.fly_codes.size() != s.passages.size() * kFlyBytes) {
        throw std::runtime_error("inconsistent HSEM3 FlyHash payload size in encode_section");
    }
    if (s.version == kVersionV4 &&
        (s.bq_codes.size() != s.passages.size() * kBqBytes || s.f_scale.size() != s.passages.size())) {
        throw std::runtime_error("inconsistent HSEM4 BlockQuant payload size in encode_section");
    }
    const std::size_t vec_stride = s.version == kVersionV1
                                       ? static_cast<std::size_t>(kDim)
                                       : (s.version == kVersionV3 ? static_cast<std::size_t>(kFlyBytes)
                                       : (s.version == kVersionV4 ? static_cast<std::size_t>(kBqBytes) + 4u
                                                                  : static_cast<std::size_t>(s.bits) * kWords * 8 + 4));
    const std::uint32_t flags = s.version == kVersionV1 ? 0u
                              : (s.version == kVersionV3 ? kFlyTopK
                              : (s.version == kVersionV4 ? ((kRotIdGhaH64x3 << 4) | kBqBits)
                                                         : ((kRotIdH64x3 << 4) | s.bits)));

    std::vector<std::uint8_t> out;
    out.reserve(kHeaderFixed + kDim * 4 + s.docs.size() * kDocRecord + s.passages.size() * (kPassageRecord + vec_stride));
    out.insert(out.end(), kMagic, kMagic + 8);
    put_u32(out, s.version);
    put_u32(out, kDim);
    put_u32(out, s.tap);
    put_u32(out, static_cast<std::uint32_t>(kPlanTarget));
    put_u32(out, flags);
    out.insert(out.end(), s.model_sha256.begin(), s.model_sha256.end());
    put_u32(out, static_cast<std::uint32_t>(s.docs.size()));
    put_u32(out, static_cast<std::uint32_t>(s.passages.size()));
    for (auto m : s.mean) put_u32(out, static_cast<std::uint32_t>(m));
    for (const auto& d : s.docs) {
        put_u32(out, d.doc_id);
        put_u64(out, d.size);
        put_u32(out, d.first);
        put_u32(out, d.count);
    }
    for (const auto& p : s.passages) {
        put_u64(out, p.start);
        put_u64(out, p.end);
        put_u32(out, p.tokens);
        put_u32(out, p.receipt.first_line);
        put_u32(out, p.receipt.last_line);
        out.insert(out.end(), p.receipt.span_sha256.begin(), p.receipt.span_sha256.end());
    }
    if (s.version == kVersionV1) {
        for (auto v : s.vectors) out.push_back(static_cast<std::uint8_t>(v));
    } else if (s.version == kVersionV3) {
        out.insert(out.end(), s.fly_codes.begin(), s.fly_codes.end());
    } else if (s.version == kVersionV4) {
        for (std::size_t p = 0; p < s.passages.size(); ++p) {
            const std::uint8_t* code = s.bq_codes.data() + p * kBqBytes;
            out.insert(out.end(), code, code + kBqBytes);
            put_u32(out, s.f_scale[p]);
        }
    } else {
        const std::size_t words_per_passage = static_cast<std::size_t>(s.bits) * kWords;
        for (std::size_t p = 0; p < s.passages.size(); ++p) {
            const std::uint64_t* code = s.codes.data() + p * words_per_passage;
            for (std::size_t w = 0; w < words_per_passage; ++w) put_u64(out, code[w]);
            put_u32(out, s.f_scale[p]);
        }
    }
    return out;
}

Section decode_section(const std::uint8_t* data, std::size_t size) {
    if (size < kHeaderFixed || std::memcmp(data, kMagic, 8) != 0) throw std::runtime_error("missing HSEM magic");
    Reader r{data, size, 8};
    const std::uint32_t version = r.u32();
    if (version != kVersionV1 && version != kVersionV2 && version != kVersionV3 && version != kVersionV4) {
        throw std::runtime_error("unsupported HSEM version");
    }
    if (r.u32() != kDim) throw std::runtime_error("unsupported HSEM dimension");
    Section s;
    s.version = version;
    s.tap = r.u32();
    if (s.tap != kNoTap && s.tap > 1024) throw std::runtime_error("invalid HSEM tap layer");
    if (r.u32() != kPlanTarget) throw std::runtime_error("unsupported HSEM passage plan");
    const std::uint32_t flags = r.u32();
    if (version == kVersionV1) {
        if (flags != 0) throw std::runtime_error("unsupported HSEM1 flags");
        s.bits = 0;
    } else if (version == kVersionV3) {
        if (flags != kFlyTopK) throw std::runtime_error("unsupported HSEM3 flags");
        s.bits = kFlyTopK;
    } else if (version == kVersionV4) {
        const std::uint32_t bits = flags & 0x0fu;
        const std::uint32_t rot_id = (flags >> 4) & 0x0fu;
        const std::uint32_t reserved = flags >> 8;
        if (reserved != 0 || rot_id != kRotIdGhaH64x3 || bits != kBqBits) {
            throw std::runtime_error("unsupported HSEM4 flags");
        }
        s.bits = bits;
    } else {
        const std::uint32_t bits = flags & 0x0fu;
        const std::uint32_t rot_id = (flags >> 4) & 0x0fu;
        const std::uint32_t reserved = flags >> 8;
        if (reserved != 0 || rot_id != kRotIdH64x3 || (bits != 1 && bits != 2)) {
            throw std::runtime_error("unsupported HSEM2 flags");
        }
        s.bits = bits;
    }
    std::memcpy(s.model_sha256.data(), data + r.pos, 32);
    r.pos += 32;
    const std::uint32_t doc_count = r.u32();
    const std::uint32_t passage_count = r.u32();
    const std::size_t vec_stride = version == kVersionV1
                                       ? static_cast<std::size_t>(kDim)
                                       : (version == kVersionV3 ? static_cast<std::size_t>(kFlyBytes)
                                       : (version == kVersionV4 ? static_cast<std::size_t>(kBqBytes) + 4u
                                                                : static_cast<std::size_t>(s.bits) * kWords * 8 + 4));
    // All counts are bounded by the bytes actually present before anything is allocated.
    if (r.left() < static_cast<std::size_t>(kDim) * 4) throw std::runtime_error("truncated HSEM mean");
    if (doc_count > r.left() / kDocRecord || passage_count > r.left() / (kPassageRecord + vec_stride)) {
        throw std::runtime_error("HSEM counts exceed section size");
    }
    s.mean.resize(kDim);
    for (auto& m : s.mean) m = static_cast<std::int32_t>(r.u32());
    if (static_cast<std::uint64_t>(doc_count) * kDocRecord + static_cast<std::uint64_t>(passage_count) * (kPassageRecord + vec_stride) != r.left()) {
        throw std::runtime_error("HSEM section length does not match its counts");
    }
    s.docs.resize(doc_count);
    std::uint64_t expect_first = 0;
    for (auto& d : s.docs) {
        d.doc_id = r.u32();
        d.size = r.u64();
        d.first = r.u32();
        d.count = r.u32();
        if (d.first != expect_first || d.count == 0 || d.count > passage_count - d.first) throw std::runtime_error("HSEM document passage range is invalid");
        expect_first += d.count;
    }
    if (expect_first != passage_count) throw std::runtime_error("HSEM documents do not cover all passages");
    s.passages.resize(passage_count);
    for (auto& p : s.passages) {
        p.start = r.u64();
        p.end = r.u64();
        p.tokens = r.u32();
        p.receipt.first_line = r.u32();
        p.receipt.last_line = r.u32();
        if (r.left() < 32) throw std::runtime_error("truncated HSEM receipt");
        std::memcpy(p.receipt.span_sha256.data(), data + r.pos, 32);
        r.pos += 32;
    }
    for (const auto& d : s.docs) {
        std::uint64_t prev_end = 0;
        for (std::uint32_t i = 0; i < d.count; ++i) {
            const auto& p = s.passages[d.first + i];
            if (p.start >= p.end || p.end > d.size || p.start < prev_end) throw std::runtime_error("HSEM passage range is invalid");
            if (p.receipt.first_line == 0 || p.receipt.last_line < p.receipt.first_line) throw std::runtime_error("HSEM passage line range is invalid");
            prev_end = p.end;
        }
    }
    if (version == kVersionV1) {
        s.vectors.resize(static_cast<std::size_t>(passage_count) * kDim);
        for (auto& v : s.vectors) v = static_cast<std::int8_t>(data[r.pos++]);
    } else if (version == kVersionV3) {
        const std::size_t bytes_needed = static_cast<std::size_t>(passage_count) * kFlyBytes;
        s.fly_codes.assign(data + r.pos, data + r.pos + bytes_needed);
        r.pos += bytes_needed;
        for (std::size_t p = 0; p < passage_count; ++p) {
            const auto winners = unpack_fly_winners(s.fly_codes.data() + p * kFlyBytes);
            for (std::uint32_t i = 1; i < kFlyTopK; ++i) {
                if (winners[i] <= winners[i - 1]) {
                    throw std::runtime_error("HSEM3 winners not strictly ascending");
                }
            }
        }
    } else if (version == kVersionV4) {
        s.bq_codes.resize(static_cast<std::size_t>(passage_count) * kBqBytes);
        s.f_scale.resize(passage_count);
        for (std::size_t p = 0; p < passage_count; ++p) {
            if (r.left() < kBqBytes + 4u) throw std::runtime_error("truncated HSEM4 payload");
            std::memcpy(s.bq_codes.data() + p * kBqBytes, data + r.pos, kBqBytes);
            r.pos += kBqBytes;
            s.f_scale[p] = r.u32();
            if (s.f_scale[p] > (1u << kScaleShift)) throw std::runtime_error("HSEM4 invalid BlockQuant scale");
        }
    } else {
        const std::size_t words_per_passage = static_cast<std::size_t>(s.bits) * kWords;
        s.codes.resize(static_cast<std::size_t>(passage_count) * words_per_passage);
        s.f_scale.resize(passage_count);
        for (std::size_t p = 0; p < passage_count; ++p) {
            std::uint64_t* code = s.codes.data() + p * words_per_passage;
            for (std::size_t w = 0; w < words_per_passage; ++w) code[w] = r.u64();
            s.f_scale[p] = r.u32();
            if (s.f_scale[p] > (1u << kScaleShift)) throw std::runtime_error("HSEM2 invalid RaBitQ scale");
        }
    }
    s.finalize_norms();
    return s;
}

std::vector<std::int32_t> embed_text(hdet1::DetSession& session, std::string_view text) {
    auto tokens = session.tokenize(text);
    if (tokens.empty()) throw std::runtime_error("empty semantic query");
    if (tokens.size() > kMaxQueryTokens) tokens.resize(kMaxQueryTokens);
    session.reset();
    std::vector<std::int64_t> sum(kDim, 0);
    for (const auto tok : tokens) {
        (void)session.step(tok);
        const std::int32_t* h = session.tap_layer() >= 0 ? session.hidden_tap_q16_15() : session.hidden_final_q16_15();
        if (h == nullptr) throw std::runtime_error("HSEM hidden state unavailable (tap layer out of range?)");
        for (std::uint32_t j = 0; j < kDim; ++j) sum[j] += h[j];
    }
    std::vector<std::int32_t> mean(kDim);
    for (std::uint32_t j = 0; j < kDim; ++j) mean[j] = static_cast<std::int32_t>(div_round(sum[j], static_cast<std::int64_t>(tokens.size())));
    return mean;
}

std::vector<Hit> search(const Section& s, const std::vector<std::int8_t>& q, std::size_t k) {
    if (q.size() != kDim) throw std::runtime_error("HSEM query dimension mismatch");
    const std::size_t n = s.passages.size();
    k = std::min(k, n);
    if (k == 0) return {};

    if (s.version == kVersionV1) {
        if (s.norm2.size() != n || s.vectors.size() != n * kDim) {
            throw std::runtime_error("HSEM1 section is unfinalized or malformed (call finalize_norms())");
        }
        std::vector<Hit> hits(n);
        for (std::size_t p = 0; p < n; ++p) {
            std::int32_t dot = 0;
            const std::int8_t* v = s.vectors.data() + p * kDim;
            for (std::uint32_t j = 0; j < kDim; ++j) dot += static_cast<std::int32_t>(v[j]) * q[j];
            hits[p] = {static_cast<std::uint32_t>(p), dot};
        }
        // cosine order == order of sign(dot)*dot^2/norm2 (query norm is common); exact via __int128.
        const auto better = [&](const Hit& a, const Hit& b) {
            const std::int64_t na = std::max<std::int64_t>(s.norm2[a.passage], 1), nb = std::max<std::int64_t>(s.norm2[b.passage], 1);
            const std::int64_t sa = (a.dot < 0 ? -1 : 1) * static_cast<std::int64_t>(a.dot) * a.dot;
            const std::int64_t sb = (b.dot < 0 ? -1 : 1) * static_cast<std::int64_t>(b.dot) * b.dot;
            const int128 lhs = static_cast<int128>(sa) * nb, rhs = static_cast<int128>(sb) * na;
            if (lhs != rhs) return lhs > rhs;
            return a.passage < b.passage;
        };
        std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(k), hits.end(), better);
        hits.resize(k);
        return hits;
    }

    if (s.version == kVersionV3) {
        bool q_nonzero = false;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            if (q[j] != 0) {
                q_nonzero = true;
                break;
            }
        }
        if (!q_nonzero) {
            std::vector<Hit> hits(k);
            for (std::size_t i = 0; i < k; ++i) hits[i] = {static_cast<std::uint32_t>(i), 0};
            return hits;
        }
        auto cells = fly_project(q.data());
        constexpr std::uint32_t kQueryTop = kFlyQueryTopK < kFlyExpansion ? kFlyQueryTopK : (kFlyExpansion - 1u);
        std::partial_sort(cells.begin(), cells.begin() + kQueryTop + 1u, cells.end(), fly_cell_better);
        const std::int64_t baseline = cells[kQueryTop].act;
        std::vector<std::int32_t> scores(n, 0);
        std::int64_t max_score = 0;
        for (std::uint32_t r = 0; r < kQueryTop; ++r) {
            const std::int32_t wq = static_cast<std::int32_t>((cells[r].act - baseline) + 1);
            if (r < kFlyTopK) max_score += wq;
            const std::uint16_t w = cells[r].idx;
            if (w >= s.fly_postings.size()) continue;
            for (const auto p : s.fly_postings[w]) {
                scores[p] += wq;
            }
        }
        if (max_score <= 0) max_score = 1;
        std::vector<Hit> hits(n);
        for (std::size_t p = 0; p < n; ++p) {
            hits[p] = {static_cast<std::uint32_t>(p), scores[p]};
        }
        const auto better = [](const Hit& a, const Hit& b) {
            if (a.dot != b.dot) return a.dot > b.dot;
            return a.passage < b.passage;
        };
        std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(k), hits.end(), better);
        hits.resize(k);
        for (auto& h : hits) {
            const std::int64_t scaled = div_round(static_cast<std::int64_t>(h.dot) << kCosShift, max_score);
            h.dot = static_cast<std::int32_t>(std::clamp<std::int64_t>(scaled, 0, static_cast<std::int64_t>(1) << kCosShift));
        }
        return hits;
    }

    if (s.version == kVersionV4) {
        // HSEM4 (v4): BlockQuant (p=2, B=2) + GHA asymmetric integer LUT search (100% zero-float).
        std::uint64_t q_norm2 = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            const std::int32_t v = q[j];
            q_norm2 += static_cast<std::uint64_t>(v * v);
        }
        if (q_norm2 == 0) {
            std::vector<Hit> hits(k);
            for (std::size_t i = 0; i < k; ++i) hits[i] = {static_cast<std::uint32_t>(i), 0};
            return hits;
        }
        // Build 288 x 16 = 4608-entry int32 LUT (18 KiB, fits in L1d cache) once per query.
        // Max |lut[b][c]| <= 128 * 22996 = 2,943,488; max |sum of 288| <= 847,724,544 < 2^30 < INT32_MAX.
        std::int32_t lut[kBqBlocks][kBqCentroids];
        for (std::uint32_t b = 0; b < kBqBlocks; ++b) {
            const std::int32_t q0 = q[2u * b];
            const std::int32_t q1 = q[2u * b + 1u];
            std::int32_t* row = lut[b];
            for (std::uint32_t c = 0; c < kBqCentroids; ++c) {
                row[c] = q0 * static_cast<std::int32_t>(kBqCodebook[c][0]) +
                         q1 * static_cast<std::int32_t>(kBqCodebook[c][1]);
            }
        }
        std::vector<ScoredHit> scored(n);
        const std::uint8_t* codes = s.bq_codes.data();
        const std::uint32_t* scales = s.f_scale.data();
        for (std::size_t p = 0; p < n; ++p) {
            const std::uint8_t* code = codes + p * kBqBytes;
            std::int32_t acc0 = 0;
            std::int32_t acc1 = 0;
            std::int32_t acc2 = 0;
            std::int32_t acc3 = 0;
            for (std::uint32_t bi = 0; bi < kBqBytes; bi += 4u) {
                const std::uint8_t b0 = code[bi];
                const std::uint8_t b1 = code[bi + 1u];
                const std::uint8_t b2 = code[bi + 2u];
                const std::uint8_t b3 = code[bi + 3u];
                acc0 += lut[2u * bi][b0 & 0x0fu] + lut[2u * bi + 1u][b0 >> 4];
                acc1 += lut[2u * bi + 2u][b1 & 0x0fu] + lut[2u * bi + 3u][b1 >> 4];
                acc2 += lut[2u * bi + 4u][b2 & 0x0fu] + lut[2u * bi + 5u][b2 >> 4];
                acc3 += lut[2u * bi + 6u][b3 & 0x0fu] + lut[2u * bi + 7u][b3 >> 4];
            }
            const std::int64_t acc = static_cast<std::int64_t>(acc0 + acc1) + static_cast<std::int64_t>(acc2 + acc3);
            scored[p] = {static_cast<std::uint32_t>(p), static_cast<std::int64_t>(scales[p]) * acc};
        }
        const auto better = [](const ScoredHit& a, const ScoredHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.passage < b.passage;
        };
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(), better);

        // Convert top-k exact scores to Q28 fixed-point cosines using pure integer isqrt:
        //   q_norm_q12 = isqrt(q_norm2 << 24)  (exact to ~2.5e-7)
        //   score = f_scale * <q, c_hat> ~= 2^30 * 2^13 * ||q||_2 * cos_est = 2^43 * ||q||_2 * cos_est
        //   cos_q28 = score / (q_norm_q12 << 3)  (2^(43 - 15) = 2^28)
        const int128 q_norm_q12 = static_cast<int128>(isqrt_u128(static_cast<uint128>(q_norm2) << 24));
        const int128 denom = q_norm_q12 << 3;
        std::vector<Hit> hits(k);
        for (std::size_t i = 0; i < k; ++i) {
            int128 cos_q28 = denom > 0 ? div_round_i128(static_cast<int128>(scored[i].score), denom) : 0;
            if (cos_q28 > std::numeric_limits<std::int32_t>::max()) cos_q28 = std::numeric_limits<std::int32_t>::max();
            if (cos_q28 < std::numeric_limits<std::int32_t>::min()) cos_q28 = std::numeric_limits<std::int32_t>::min();
            hits[i] = {scored[i].passage, static_cast<std::int32_t>(cos_q28)};
        }
        return hits;
    }

    // HSEM2 (v2): Extended RaBitQ asymmetric bit-sliced POPCNT search (100% pure integer).
    std::uint64_t q_norm2 = 0;
    std::int32_t q_min = 127;
    std::int32_t q_max = -128;
    for (std::uint32_t j = 0; j < kDim; ++j) {
        const std::int32_t v = q[j];
        q_norm2 += static_cast<std::uint64_t>(v * v);
        if (v < q_min) q_min = v;
        if (v > q_max) q_max = v;
    }
    if (q_norm2 == 0) {
        std::vector<Hit> hits(k);
        for (std::size_t i = 0; i < k; ++i) hits[i] = {static_cast<std::uint32_t>(i), 0};
        return hits;
    }

    const std::uint32_t bq = env_u32("HALO_HSEM_BQ", kDefaultQueryBits) == 8u ? 8u : 4u;
    std::vector<ScoredHit> scored(n);
    std::int64_t q_denom_factor = 1;

    if (bq == 4u) {
        // 4-bit asymmetric query quantization into 4 bit-planes of 9 uint64_t words:
        //   q_j ~= q_min + (R / 15) * q_bar_j,  q_bar_j in {0..15}.
        //   15 * <q, g_i> ~= R * (2 * <q_bar, c_i> - M * sum(q_bar)) + 15 * q_min * f_sum[i].
        const std::int32_t q_range = std::max<std::int32_t>(1, q_max - q_min);
        std::uint64_t q_planes[4][kWords] = {};
        std::int64_t q_bar_sum = 0;
        for (std::uint32_t w = 0; w < kWords; ++w) {
            std::uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (std::uint32_t bit = 0; bit < 64; ++bit) {
                const std::int32_t v = q[w * 64 + bit];
                const std::uint32_t qb = static_cast<std::uint32_t>(div_round(static_cast<std::int64_t>(v - q_min) * 15, q_range));
                q_bar_sum += qb;
                if (qb & 1u) p0 |= (1ULL << bit);
                if (qb & 2u) p1 |= (1ULL << bit);
                if (qb & 4u) p2 |= (1ULL << bit);
                if (qb & 8u) p3 |= (1ULL << bit);
            }
            q_planes[0][w] = p0;
            q_planes[1][w] = p1;
            q_planes[2][w] = p2;
            q_planes[3][w] = p3;
        }
        q_denom_factor = 15;
        if (s.bits == 1) {
            dispatch_scan_rabitq<1, 4>(s, q_planes, q_bar_sum, q_range, 15LL * q_min, scored);
        } else {
            dispatch_scan_rabitq<2, 4>(s, q_planes, q_bar_sum, q_range, 15LL * q_min, scored);
        }
    } else {
        // 8-bit exact asymmetric query representation:
        //   q_bar_j = q_j + 128 in {1..255} (zero query quantization error beyond int8).
        //   <q, g_i> = (2 * <q_bar, c_i> - M * sum(q_bar)) - 128 * f_sum[i].
        std::uint64_t q_planes[8][kWords] = {};
        std::int64_t q_bar_sum = 0;
        for (std::uint32_t w = 0; w < kWords; ++w) {
            std::uint64_t pl[8] = {};
            for (std::uint32_t bit = 0; bit < 64; ++bit) {
                const std::uint32_t qb = static_cast<std::uint32_t>(static_cast<std::int32_t>(q[w * 64 + bit]) + 128);
                q_bar_sum += qb;
                for (std::uint32_t b = 0; b < 8; ++b) {
                    if ((qb >> b) & 1u) pl[b] |= (1ULL << bit);
                }
            }
            for (std::uint32_t b = 0; b < 8; ++b) q_planes[b][w] = pl[b];
        }
        q_denom_factor = 1;
        if (s.bits == 1) {
            dispatch_scan_rabitq<1, 8>(s, q_planes, q_bar_sum, 1, -128, scored);
        } else {
            dispatch_scan_rabitq<2, 8>(s, q_planes, q_bar_sum, 1, -128, scored);
        }
    }

    const auto better = [](const ScoredHit& a, const ScoredHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.passage < b.passage;
    };
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(), better);

    // Convert top-k exact scores to Q28 fixed-point cosines using pure integer isqrt:
    //   q_norm_q12 = isqrt(q_norm2 << 24)  (exact to ~2.5e-7)
    //   score = cos_est * 2^30 * q_denom_factor * ||q||_2
    //   cos_q28 = score * 2^10 / (q_denom_factor * q_norm_q12)
    const int128 q_norm_q12 = static_cast<int128>(isqrt_u128(static_cast<uint128>(q_norm2) << 24));
    const int128 denom = q_norm_q12 * q_denom_factor;
    std::vector<Hit> hits(k);
    for (std::size_t i = 0; i < k; ++i) {
        int128 cos_q28 = denom > 0 ? div_round_i128(static_cast<int128>(scored[i].score) << 10, denom) : 0;
        if (cos_q28 > std::numeric_limits<std::int32_t>::max()) cos_q28 = std::numeric_limits<std::int32_t>::max();
        if (cos_q28 < std::numeric_limits<std::int32_t>::min()) cos_q28 = std::numeric_limits<std::int32_t>::min();
        hits[i] = {scored[i].passage, static_cast<std::int32_t>(cos_q28)};
    }
    return hits;
}

double cosine_for_display(const Section& s, const std::vector<std::int8_t>& q, const Hit& hit) {
    if (s.version == kVersionV2 || s.version == kVersionV3 || s.version == kVersionV4) {
        constexpr std::int32_t kOne = 1 << kCosShift;
        const std::int32_t clamped = std::clamp(hit.dot, -kOne, kOne);
        return static_cast<double>(clamped) / static_cast<double>(kOne);
    }
    std::uint64_t qn = 0;
    for (auto v : q) qn += static_cast<std::uint64_t>(static_cast<std::int32_t>(v) * v);
    const uint128 prod = static_cast<uint128>(qn) * s.norm2[hit.passage];
    if (prod == 0) return 0.0;
    // Pure integer Q28 cosine: (dot << 44) / isqrt(prod << 32) == (dot / sqrt(prod)) * 2^28.
    const int128 denom_q16 = static_cast<int128>(isqrt_u128(prod << 32));
    if (denom_q16 == 0) return 0.0;
    const int128 cos_q28 = div_round_i128(static_cast<int128>(hit.dot) << 44, denom_q16);
    constexpr std::int32_t kOne = 1 << kCosShift;
    const std::int32_t clamped = static_cast<std::int32_t>(std::clamp<int128>(cos_q28, -kOne, kOne));
    return static_cast<double>(clamped) / static_cast<double>(kOne);
}

const Doc& doc_of(const Section& s, std::uint32_t passage) {
    if (s.docs.empty()) throw std::runtime_error("HSEM passage has no document");
    if (s.doc_firsts.size() == s.docs.size() && s.doc_firsts.size() >= 16 && !s.doc_pgm.empty()) {
        const std::size_t ub = s.doc_pgm.upper_bound(s.doc_firsts, static_cast<std::uint64_t>(passage));
        if (ub > 0) {
            const auto& d = s.docs[ub - 1];
            if (passage >= d.first && passage - d.first < d.count) return d;
        }
        throw std::runtime_error("HSEM passage has no document");
    }
    for (const auto& d : s.docs) {
        if (passage >= d.first && passage - d.first < d.count) return d;
    }
    throw std::runtime_error("HSEM passage has no document");
}

}  // namespace halo::hsem
