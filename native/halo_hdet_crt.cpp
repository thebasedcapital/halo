#include "halo_hdet_crt.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace halo::hdet1::crt {
namespace {

__extension__ typedef __int128 int128_t;
__extension__ typedef unsigned __int128 uint128_t;

[[nodiscard]] std::uint32_t isqrt_u64(std::uint64_t x) noexcept {
    if (x == 0) return 0;
    std::uint64_t r = std::uint64_t{1} << ((64u - static_cast<unsigned>(std::countl_zero(x)) + 1u) / 2u);
    for (;;) {
        const std::uint64_t next = (r + x / r) >> 1u;
        if (next >= r) return static_cast<std::uint32_t>(r);
        r = next;
    }
}

// Pure-integer log2(x) in Q16.16 (strictly integer arithmetic). Monotone and accurate to < 2^-15.
[[nodiscard]] std::uint32_t log2_q16(std::uint32_t x) noexcept {
    if (x <= 1u) return 0u;
    const unsigned msb = 31u - static_cast<unsigned>(std::countl_zero(x));
    std::uint64_t rem = (static_cast<std::uint64_t>(x) << (31u - msb)) >> 1u;  // Q1.30 in [2^30, 2^31)
    std::uint32_t frac = 0;
    for (unsigned bit = 0; bit < 16u; ++bit) {
        rem = (rem * rem) >> 30u;  // Q2.30
        frac <<= 1u;
        if (rem >= (std::uint64_t{1} << 31u)) {
            rem >>= 1u;
            frac |= 1u;
        }
    }
    return (msb << 16u) | frac;
}

[[nodiscard]] std::uint32_t mod_pos_i64(std::int64_t v, std::uint32_t m) noexcept {
    const std::int64_t r = v % static_cast<std::int64_t>(m);
    return static_cast<std::uint32_t>(r < 0 ? r + static_cast<std::int64_t>(m) : r);
}

[[nodiscard]] std::uint32_t mod_inv(std::uint32_t a, std::uint32_t m) {
    std::int64_t t = 0, newt = 1;
    std::int64_t r = static_cast<std::int64_t>(m);
    std::int64_t newr = static_cast<std::int64_t>(a % m);
    while (newr != 0) {
        const std::int64_t q = r / newr;
        const std::int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        const std::int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) throw std::runtime_error("HDET-CRT: non-coprime moduli in Garner inverse");
    if (t < 0) t += static_cast<std::int64_t>(m);
    return static_cast<std::uint32_t>(t);
}

[[nodiscard]] std::uint32_t mod_pos_i128(int128_t v, std::uint32_t m) noexcept {
    const int128_t mm = static_cast<int128_t>(m);
    const int128_t r = v % mm;
    return static_cast<std::uint32_t>(r < 0 ? r + mm : r);
}

[[nodiscard]] std::uint8_t format_native_scale_shift(Format fmt) noexcept {
    switch (fmt) {
        case Format::INT8:     return 0u;
        case Format::FP8_E4M3: return 9u;  // Maps all 240 finite OCP E4M3FN values to exact integers (subnormal 2^-9 -> 1)
        case Format::FP6_E3M2: return 4u;  // Maps all 63 finite OCP E3M2 values to exact integers [-448, 448]
        case Format::FP4_E2M1: return 1u;  // Maps all 15 finite OCP E2M1 values to exact integers [-12, 12] (base-13 cover)
    }
    return 0u;
}

[[nodiscard]] unsigned format_radix_bits(Format fmt) noexcept {
    switch (fmt) {
        case Format::INT8:     return 8u;
        case Format::FP8_E4M3: return 4u;  // exact signed range [-16, 16] -> 4-bit radix
        case Format::FP6_E3M2: return 3u;  // exact signed range [-8, 8]   -> 3-bit radix
        case Format::FP4_E2M1: return 2u;  // exact signed range [-4, 4]   -> 2-bit radix
    }
    return 2u;
}

[[nodiscard]] bool is_prime(std::uint32_t n) noexcept {
    if (n < 2u) return false;
    if (n % 2u == 0u) return n == 2u;
    for (std::uint32_t d = 3u; d * d <= n; d += 2u) {
        if (n % d == 0u) return false;
    }
    return true;
}

// Compute round_scaled_q8_24 bit-identically to halo_hdet1_int.cpp:360.
[[nodiscard]] std::int64_t round_shift_even_i128(int128_t value, unsigned shift) noexcept {
    const bool neg = value < 0;
    const uint128_t mag = neg ? static_cast<uint128_t>(-value) : static_cast<uint128_t>(value);
    const uint128_t q = mag >> shift;
    const uint128_t mask = (uint128_t{1} << shift) - 1u;
    const uint128_t rem = mag & mask;
    const uint128_t half = uint128_t{1} << (shift - 1u);
    const uint128_t rounded = (rem > half || (rem == half && (q & 1u) != 0u)) ? (q + 1u) : q;
    const int128_t signed_val = neg ? -static_cast<int128_t>(rounded) : static_cast<int128_t>(rounded);
    if (signed_val > std::numeric_limits<std::int64_t>::max()) return std::numeric_limits<std::int64_t>::max();
    if (signed_val < std::numeric_limits<std::int64_t>::min()) return std::numeric_limits<std::int64_t>::min();
    return static_cast<std::int64_t>(signed_val);
}

[[nodiscard]] std::int64_t round_scaled_q8_24_exact(std::int64_t acc, std::int32_t scale_q8_24) noexcept {
    std::int64_t product = 0;
    if (!__builtin_mul_overflow(acc, static_cast<std::int64_t>(scale_q8_24), &product)) {
        const std::int64_t f = product >> 24;
        const std::int64_t r = product & 0xffffff;
        return f + ((r + (f & 1)) > 0x800000 ? 1 : 0);
    }
    return round_shift_even_i128(static_cast<int128_t>(acc) * static_cast<int128_t>(scale_q8_24), 24);
}

// Compute dot product of two integer vectors while verifying every operand encodes
// exactly in `fmt` (at exponent bias 2^-scale_shift) and the running partial sum
// never reaches 2^acc_exact_bits.
[[nodiscard]] std::int64_t verified_lowp_dot(
    Format fmt,
    std::uint8_t scale_shift,
    unsigned acc_exact_bits,
    const std::int32_t* u,
    const std::int32_t* v,
    std::size_t n,
    bool verify_format_bits
) {
    const std::int64_t acc_limit = (acc_exact_bits >= 62u)
        ? std::numeric_limits<std::int64_t>::max()
        : (std::int64_t{1} << acc_exact_bits);
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t a = u[i];
        std::int32_t b = v[i];
        if (verify_format_bits) {
            const std::uint8_t ab = encode_exact_scaled_int_bits(fmt, scale_shift, a);
            const std::uint8_t bb = encode_exact_scaled_int_bits(fmt, scale_shift, b);
            a = decode_exact_scaled_int_bits(fmt, scale_shift, ab);
            b = decode_exact_scaled_int_bits(fmt, scale_shift, bb);
            if (a != u[i] || b != v[i]) {
                throw std::runtime_error("HDET-CRT: format roundtrip precision loss detected");
            }
        }
        sum += static_cast<std::int64_t>(a) * static_cast<std::int64_t>(b);
        if (sum >= acc_limit || sum <= -acc_limit) {
            throw std::runtime_error("HDET-CRT: low-precision accumulator exactness bound exceeded");
        }
    }
    return sum;
}

// Enumerate all exact signed integers v in [-cap, cap] representable by (fmt, scale_shift),
// sorted by ascending |v| so minimum-magnitude covers are always preferred.
[[nodiscard]] std::vector<std::int32_t> build_exact_alphabet(Format fmt, std::uint8_t scale_shift, std::int32_t cap) {
    std::vector<std::int32_t> vals;
    if (fmt == Format::INT8) {
        const std::int32_t lo = std::max<std::int32_t>(-128, -cap);
        const std::int32_t hi = std::min<std::int32_t>(127, cap);
        vals.reserve(static_cast<std::size_t>(hi - lo + 1));
        for (std::int32_t v = lo; v <= hi; ++v) vals.push_back(v);
    } else {
        const unsigned max_bits = (fmt == Format::FP8_E4M3) ? 256u : ((fmt == Format::FP6_E3M2) ? 64u : 16u);
        vals.reserve(max_bits);
        for (unsigned bits = 0u; bits < max_bits; ++bits) {
            if (fmt == Format::FP8_E4M3 && ((bits & 0x7fu) == 0x7fu)) continue;  // NaN
            const std::int32_t v = decode_exact_scaled_int_bits(fmt, scale_shift, static_cast<std::uint8_t>(bits));
            if (v < -cap || v > cap) continue;
            if (!format_represents_exact_scaled_int(fmt, scale_shift, v)) continue;
            // Ensure decoding actually matches exact integer (skip sub-integer fractions when scale_shift < native).
            if (encode_exact_scaled_int_bits(fmt, scale_shift, v) != static_cast<std::uint8_t>(bits) && v != 0) {
                continue;
            }
            vals.push_back(v);
        }
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    }
    std::sort(vals.begin(), vals.end(), [](std::int32_t a, std::int32_t b) {
        const std::int32_t aa = (a < 0) ? -a : a;
        const std::int32_t bb = (b < 0) ? -b : b;
        if (aa != bb) return aa < bb;
        return a < b;
    });
    return vals;
}

// Build single-limb modular cover lut_d0[r] == v in A with v == r (mod m).
[[nodiscard]] bool try_build_single_limb_lut(
    std::uint32_t m,
    const std::vector<std::int32_t>& alphabet,
    std::vector<std::int32_t>& lut_out,
    std::int32_t& max_abs_out
) {
    constexpr std::int32_t kUnset = std::numeric_limits<std::int32_t>::min();
    lut_out.assign(m, kUnset);
    std::uint32_t filled = 0u;
    std::int32_t max_abs = 0;
    for (const std::int32_t v : alphabet) {
        const std::uint32_t r = mod_pos_i64(v, m);
        if (lut_out[r] == kUnset) {
            lut_out[r] = v;
            const std::int32_t av = (v < 0) ? -v : v;
            if (av > max_abs) max_abs = av;
            if (++filled == m) {
                max_abs_out = max_abs;
                return true;
            }
        }
    }
    lut_out.clear();
    return false;
}

// Build 2-limb modular cover (lut_d0[r] + B * lut_d1[r] == r mod m) from explicit candidate pairs.
[[nodiscard]] bool try_build_two_limb_lut_from_pairs(
    std::uint32_t m,
    std::int32_t B,
    const std::vector<std::pair<std::int32_t, std::int32_t>>& pairs,
    std::vector<std::int32_t>& d0_out,
    std::vector<std::int32_t>& d1_out,
    std::int32_t& limb_max_out,
    std::int32_t& sum_max_out
) {
    constexpr std::int32_t kUnset = std::numeric_limits<std::int32_t>::min();
    d0_out.assign(m, kUnset);
    d1_out.assign(m, kUnset);
    std::uint32_t filled = 0u;
    std::int32_t lmax = 0;
    std::int32_t smax = 0;
    for (const auto& [a, b] : pairs) {
        const std::uint32_t r = mod_pos_i64(static_cast<std::int64_t>(a) + static_cast<std::int64_t>(B) * static_cast<std::int64_t>(b), m);
        if (d0_out[r] == kUnset) {
            d0_out[r] = a;
            d1_out[r] = b;
            const std::int32_t aa = (a < 0) ? -a : a;
            const std::int32_t bb = (b < 0) ? -b : b;
            const std::int32_t ss = ((a + b) < 0) ? -(a + b) : (a + b);
            if (aa > lmax) lmax = aa;
            if (bb > lmax) lmax = bb;
            if (ss > smax) smax = ss;
            if (++filled == m) {
                limb_max_out = lmax;
                sum_max_out = smax;
                return true;
            }
        }
    }
    d0_out.clear();
    d1_out.clear();
    return false;
}

// Fast analytic balanced two-limb LUT builder when [-limb_max, limb_max] is contiguous in A.
[[nodiscard]] bool try_build_balanced_two_limb_lut(
    std::uint32_t m,
    std::int32_t radix_b,
    std::int32_t limb_max,
    std::vector<std::int32_t>& d0_out,
    std::vector<std::int32_t>& d1_out
) {
    const std::int64_t max_r = static_cast<std::int64_t>(limb_max) + static_cast<std::int64_t>(radix_b) * static_cast<std::int64_t>(limb_max);
    if (static_cast<std::int64_t>(m / 2u) > max_r) return false;
    d0_out.resize(m);
    d1_out.resize(m);
    const std::int32_t half_m = static_cast<std::int32_t>(m / 2u);
    const std::int32_t half_b = radix_b / 2;
    for (std::uint32_t r = 0u; r < m; ++r) {
        const std::int32_t s = (static_cast<std::int32_t>(r) <= half_m)
            ? static_cast<std::int32_t>(r)
            : (static_cast<std::int32_t>(r) - static_cast<std::int32_t>(m));
        std::int32_t q = (s >= 0) ? ((s + half_b) / radix_b) : (-((-s + half_b) / radix_b));
        std::int32_t rem = s - q * radix_b;
        if (rem > limb_max) { rem -= radix_b; ++q; }
        if (rem < -limb_max) { rem += radix_b; --q; }
        if (rem < -limb_max || rem > limb_max || q < -limb_max || q > limb_max) {
            d0_out.clear();
            d1_out.clear();
            return false;
        }
        d0_out[r] = rem;
        d1_out[r] = q;
    }
    return true;
}

}  // namespace

const char* format_name(Format fmt) noexcept {
    switch (fmt) {
        case Format::INT8:     return "INT8";
        case Format::FP8_E4M3: return "FP8_E4M3";
        case Format::FP6_E3M2: return "FP6_E3M2";
        case Format::FP4_E2M1: return "FP4_E2M1";
    }
    return "UNKNOWN";
}

bool format_represents_exact_scaled_int(Format fmt, std::uint8_t scale_shift, std::int32_t v) noexcept {
    if (fmt == Format::INT8) {
        return scale_shift == 0u && v >= -128 && v <= 127;
    }
    const std::uint32_t mag = (v < 0) ? static_cast<std::uint32_t>(-static_cast<std::int64_t>(v))
                                      : static_cast<std::uint32_t>(v);
    if (mag == 0u) return true;
    const unsigned msb = 31u - static_cast<unsigned>(std::countl_zero(mag));
    if (fmt == Format::FP8_E4M3) {
        // OCP E4M3FN: bias=7, mant=3, subnormal unit = 2^-9, max finite = 448 = 7 * 2^6.
        // Scaled by 2^s: exact integers have smallest unit 2^(s-9), max = 448 * 2^s.
        if (scale_shift > 9u) return false;
        const std::uint64_t max_mag = std::uint64_t{448} << scale_shift;
        if (mag > max_mag) return false;
        // Normal range: unbiased exp in [-6, 8] => scaled msb in [s-6, s+8].
        // Subnormal range: m * 2^(s-9) for m in 1..7 (only integer when s >= 9 or divisible).
        const int scaled_e = static_cast<int>(msb) - static_cast<int>(scale_shift) + 7;
        if (scaled_e <= 0) {
            // Subnormal: mag must equal m * 2^(s-9) with m in 1..7.
            const unsigned sub_shift = 9u - scale_shift;
            if (sub_shift >= 32u) return false;
            return ((mag & ((1u << sub_shift) - 1u)) == 0u) && ((mag >> sub_shift) <= 7u);
        }
        if (scaled_e > 15) return false;
        if (msb <= 3u) return true;
        const unsigned low_bits = msb - 3u;
        if ((mag & ((1u << low_bits) - 1u)) != 0u) return false;
        const unsigned mant = (mag >> low_bits) & 0x07u;
        if (scaled_e == 15 && mant == 7u) return false;  // NaN
        return true;
    }
    if (fmt == Format::FP6_E3M2) {
        // OCP E3M2: bias=3, mant=2, subnormal unit = 2^-4, max finite = 28 = 7 * 2^2.
        if (scale_shift > 4u) return false;
        const std::uint64_t max_mag = std::uint64_t{28} << scale_shift;
        if (mag > max_mag) return false;
        const int scaled_e = static_cast<int>(msb) - static_cast<int>(scale_shift) + 3;
        if (scaled_e <= 0) {
            const unsigned sub_shift = 4u - scale_shift;
            return ((mag & ((1u << sub_shift) - 1u)) == 0u) && ((mag >> sub_shift) <= 3u);
        }
        if (scaled_e > 7) return false;
        if (msb <= 2u) return true;
        const unsigned low_bits = msb - 2u;
        return (mag & ((1u << low_bits) - 1u)) == 0u;
    }
    if (fmt == Format::FP4_E2M1) {
        // OCP E2M1: bias=1, mant=1, subnormal unit = 2^-1, max finite = 6.
        if (scale_shift > 1u) return false;
        if (scale_shift == 0u) return mag <= 4u || mag == 6u;
        // scale_shift == 1: {0, 1, 2, 3, 4, 6, 8, 12}
        return mag <= 4u || mag == 6u || mag == 8u || mag == 12u;
    }
    return false;
}

bool format_represents_exact_int(Format fmt, std::int32_t v) noexcept {
    return format_represents_exact_scaled_int(fmt, 0u, v);
}

std::uint8_t encode_exact_scaled_int_bits(Format fmt, std::uint8_t scale_shift, std::int32_t v) {
    if (!format_represents_exact_scaled_int(fmt, scale_shift, v)) {
        throw std::runtime_error("HDET-CRT: integer not exactly representable in target low-precision format");
    }
    if (fmt == Format::INT8) {
        return static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
    }
    const std::uint8_t sign = (v < 0) ? 1u : 0u;
    const std::uint32_t mag = (v < 0) ? static_cast<std::uint32_t>(-static_cast<std::int64_t>(v))
                                      : static_cast<std::uint32_t>(v);
    if (mag == 0u) return 0u;
    const unsigned msb = 31u - static_cast<unsigned>(std::countl_zero(mag));
    if (fmt == Format::FP8_E4M3) {
        const int scaled_e = static_cast<int>(msb) - static_cast<int>(scale_shift) + 7;
        if (scaled_e <= 0) {
            const std::uint8_t mant = static_cast<std::uint8_t>((mag >> (9u - scale_shift)) & 0x07u);
            return static_cast<std::uint8_t>((sign << 7u) | mant);
        }
        const std::uint8_t exp = static_cast<std::uint8_t>(scaled_e);
        const std::uint8_t mant = (msb <= 3u)
            ? static_cast<std::uint8_t>((mag << (3u - msb)) & 0x07u)
            : static_cast<std::uint8_t>((mag >> (msb - 3u)) & 0x07u);
        return static_cast<std::uint8_t>((sign << 7u) | (exp << 3u) | mant);
    }
    if (fmt == Format::FP6_E3M2) {
        const int scaled_e = static_cast<int>(msb) - static_cast<int>(scale_shift) + 3;
        if (scaled_e <= 0) {
            const std::uint8_t mant = static_cast<std::uint8_t>((mag >> (4u - scale_shift)) & 0x03u);
            return static_cast<std::uint8_t>((sign << 5u) | mant);
        }
        const std::uint8_t exp = static_cast<std::uint8_t>(scaled_e);
        const std::uint8_t mant = (msb <= 2u)
            ? static_cast<std::uint8_t>((mag << (2u - msb)) & 0x03u)
            : static_cast<std::uint8_t>((mag >> (msb - 2u)) & 0x03u);
        return static_cast<std::uint8_t>((sign << 5u) | (exp << 2u) | mant);
    }
    // FP4_E2M1: sign(1) | exp(2, bias=1) | mant(1)
    const int scaled_e = static_cast<int>(msb) - static_cast<int>(scale_shift) + 1;
    if (scaled_e <= 0) {
        return static_cast<std::uint8_t>((sign << 3u) | 0x01u);  // subnormal 0.5 * 2^1 = 1
    }
    const std::uint8_t exp = static_cast<std::uint8_t>(scaled_e);
    const std::uint8_t mant = (msb <= 1u)
        ? static_cast<std::uint8_t>((mag << (1u - msb)) & 0x01u)
        : static_cast<std::uint8_t>((mag >> (msb - 1u)) & 0x01u);
    return static_cast<std::uint8_t>((sign << 3u) | (exp << 1u) | mant);
}

std::int32_t decode_exact_scaled_int_bits(Format fmt, std::uint8_t scale_shift, std::uint8_t bits) noexcept {
    if (fmt == Format::INT8) {
        return static_cast<std::int32_t>(static_cast<std::int8_t>(bits));
    }
    if (fmt == Format::FP8_E4M3) {
        const bool neg = (bits >> 7u) != 0u;
        const unsigned exp = (bits >> 3u) & 0x0fu;
        const unsigned mant = bits & 0x07u;
        if (exp == 0u) {
            if (scale_shift < 9u) return 0;
            const std::int32_t mag = static_cast<std::int32_t>(mant << (scale_shift - 9u));
            return neg ? -mag : mag;
        }
        const int shift = static_cast<int>(exp) - 10 + static_cast<int>(scale_shift);
        const std::uint32_t sig = 8u | mant;
        if (shift < 0) {
            const unsigned rsh = static_cast<unsigned>(-shift);
            if (rsh >= 4u || (sig & ((1u << rsh) - 1u)) != 0u) return 0;
            const std::int32_t mag = static_cast<std::int32_t>(sig >> rsh);
            return neg ? -mag : mag;
        }
        const std::int32_t mag = static_cast<std::int32_t>(sig << static_cast<unsigned>(shift));
        return neg ? -mag : mag;
    }
    if (fmt == Format::FP6_E3M2) {
        const bool neg = ((bits >> 5u) & 1u) != 0u;
        const unsigned exp = (bits >> 2u) & 0x07u;
        const unsigned mant = bits & 0x03u;
        if (exp == 0u) {
            if (scale_shift < 4u) return 0;
            const std::int32_t mag = static_cast<std::int32_t>(mant << (scale_shift - 4u));
            return neg ? -mag : mag;
        }
        const int shift = static_cast<int>(exp) - 5 + static_cast<int>(scale_shift);
        const std::uint32_t sig = 4u | mant;
        if (shift < 0) {
            const unsigned rsh = static_cast<unsigned>(-shift);
            if (rsh >= 3u || (sig & ((1u << rsh) - 1u)) != 0u) return 0;
            const std::int32_t mag = static_cast<std::int32_t>(sig >> rsh);
            return neg ? -mag : mag;
        }
        const std::int32_t mag = static_cast<std::int32_t>(sig << static_cast<unsigned>(shift));
        return neg ? -mag : mag;
    }
    const bool neg = ((bits >> 3u) & 1u) != 0u;
    const unsigned exp = (bits >> 1u) & 0x03u;
    const unsigned mant = bits & 0x01u;
    if (exp == 0u) {
        if (scale_shift < 1u) return 0;
        const std::int32_t mag = static_cast<std::int32_t>(mant << (scale_shift - 1u));
        return neg ? -mag : mag;
    }
    const int shift = static_cast<int>(exp) - 2 + static_cast<int>(scale_shift);
    const std::uint32_t sig = 2u | mant;
    if (shift < 0) {
        const unsigned rsh = static_cast<unsigned>(-shift);
        if (rsh >= 2u || (sig & ((1u << rsh) - 1u)) != 0u) return 0;
        const std::int32_t mag = static_cast<std::int32_t>(sig >> rsh);
        return neg ? -mag : mag;
    }
    const std::int32_t mag = static_cast<std::int32_t>(sig << static_cast<unsigned>(shift));
    return neg ? -mag : mag;
}

std::uint8_t encode_exact_int_bits(Format fmt, std::int32_t v) {
    return encode_exact_scaled_int_bits(fmt, 0u, v);
}

std::int32_t decode_exact_int_bits(Format fmt, std::uint8_t bits) noexcept {
    return decode_exact_scaled_int_bits(fmt, 0u, bits);
}

CrtScheme solve_crt_scheme(
    Format fmt,
    unsigned target_bits,
    std::size_t inner_dim,
    unsigned acc_exact_bits,
    unsigned naive_weight_bits,
    unsigned naive_act_bits
) {
    if (target_bits < 8u || target_bits > 62u) {
        throw std::runtime_error("HDET-CRT: target_bits must be in [8, 62]");
    }
    if (inner_dim == 0u) {
        throw std::runtime_error("HDET-CRT: inner_dim must be > 0");
    }
    if (acc_exact_bits < 16u || acc_exact_bits > 62u) {
        throw std::runtime_error("HDET-CRT: acc_exact_bits must be in [16, 62]");
    }

    // Maximum limb value such that K * L^2 < 2^acc_exact_bits (guaranteed zero rounding).
    const std::uint64_t acc_cap = (std::uint64_t{1} << acc_exact_bits) - 1u;
    const std::int32_t acc_limb_cap = static_cast<std::int32_t>(isqrt_u64(acc_cap / static_cast<std::uint64_t>(inner_dim)));
    const std::uint8_t scale_shift = format_native_scale_shift(fmt);
    const std::vector<std::int32_t> alphabet = build_exact_alphabet(fmt, scale_shift, acc_limb_cap);
    if (alphabet.size() < 5u) {
        throw std::runtime_error("HDET-CRT: accumulator exactness too tight for inner_dim");
    }

    // Fast membership lookup for exact non-contiguous scaled alphabet (bounded by acc_limb_cap).
    const std::int32_t max_alpha_abs = [&]() {
        std::int32_t mx = 0;
        for (std::int32_t v : alphabet) {
            const std::int32_t av = (v < 0) ? -v : v;
            if (av > mx) mx = av;
        }
        return mx;
    }();
    std::vector<std::uint8_t> in_alpha(static_cast<std::size_t>(2 * max_alpha_abs + 1), 0u);
    for (std::int32_t v : alphabet) {
        in_alpha[static_cast<std::size_t>(v + max_alpha_abs)] = 1u;
    }
    auto has_val = [&](std::int32_t v) -> bool {
        return v >= -max_alpha_abs && v <= max_alpha_abs &&
               in_alpha[static_cast<std::size_t>(v + max_alpha_abs)] != 0u;
    };

    // Contiguous symmetric bound [-c_max, c_max] inside alphabet (for fast analytic 2-limb fallback).
    std::int32_t c_max = 0;
    while (has_val(c_max + 1) && has_val(-(c_max + 1))) ++c_max;
    const std::int32_t l_kar_cont = c_max / 2;
    const std::int32_t b_kar_cont = 2 * l_kar_cont + 1;
    const std::uint32_t m_max_kar_cont = (l_kar_cont >= 1)
        ? static_cast<std::uint32_t>(2 * (l_kar_cont + b_kar_cont * l_kar_cont) + 1)
        : 0u;
    const std::int32_t b_sch_cont = 2 * c_max + 1;
    const std::uint32_t m_max_sch_cont = static_cast<std::uint32_t>(
        std::min<std::int64_t>(2048, 2 * (static_cast<std::int64_t>(c_max) + static_cast<std::int64_t>(b_sch_cont) * c_max) + 1));

    // Precompute exact 1-limb non-contiguous modular cover table for m in [3..256].
    std::array<std::int32_t, 257> single_max_abs{};
    single_max_abs.fill(-1);
    std::uint32_t m_max_1 = 0u;
    std::vector<std::int32_t> tmp_lut;
    const std::uint32_t scan_m1 = static_cast<std::uint32_t>(std::min<std::size_t>(256u, alphabet.size()));
    for (std::uint32_t m = 3u; m <= scan_m1; ++m) {
        std::int32_t mx = 0;
        if (try_build_single_limb_lut(m, alphabet, tmp_lut, mx)) {
            single_max_abs[m] = mx;
            m_max_1 = m;
        }
    }

    // For narrow formats (FP4 E2M1: 15 values -> 225 pairs!), precompute exact non-contiguous
    // Karatsuba (a,b in A with a+b in A) and Schoolbook (a,b in A) pair lists sorted by magnitude.
    std::vector<std::pair<std::int32_t, std::int32_t>> fp4_kar_pairs;
    std::vector<std::pair<std::int32_t, std::int32_t>> fp4_sch_pairs;
    if (fmt == Format::FP4_E2M1) {
        for (std::int32_t a : alphabet) {
            for (std::int32_t b : alphabet) {
                fp4_sch_pairs.emplace_back(a, b);
                if (has_val(a + b)) fp4_kar_pairs.emplace_back(a, b);
            }
        }
        auto pair_cmp = [](const std::pair<std::int32_t, std::int32_t>& x,
                           const std::pair<std::int32_t, std::int32_t>& y) {
            const int ax = std::max(std::abs(x.first), std::abs(x.second));
            const int ay = std::max(std::abs(y.first), std::abs(y.second));
            if (ax != ay) return ax < ay;
            return (std::abs(x.first) + std::abs(x.second)) < (std::abs(y.first) + std::abs(y.second));
        };
        std::sort(fp4_kar_pairs.begin(), fp4_kar_pairs.end(), pair_cmp);
        std::sort(fp4_sch_pairs.begin(), fp4_sch_pairs.end(), pair_cmp);
    }

    const std::uint32_t global_m_max = (fmt == Format::FP4_E2M1)
        ? 225u
        : std::max({m_max_1, m_max_kar_cont, m_max_sch_cont,
                    std::min<std::uint32_t>(2048u, m_max_1 * m_max_1)});

    struct GroupOption {
        CrtChannel ch;
        std::uint32_t log2_q16_val = 0;
    };
    std::vector<std::vector<GroupOption>> groups;

    std::vector<std::int32_t> tmp_d0, tmp_d1;
    auto best_option_for_m = [&](std::uint32_t m, std::uint32_t p, bool& valid_out) -> CrtChannel {
        valid_out = true;
        // 1. Single-limb non-contiguous scaled cover (cost 1).
        if (m <= 256u && single_max_abs[m] >= 0) {
            CrtChannel ch{};
            ch.modulus = m;
            ch.prime_base = p;
            ch.method = LimbMethod::SingleLimb;
            ch.gemm_cost = 1u;
            ch.scale_shift = scale_shift;
            ch.limb_max = single_max_abs[m];
            ch.sum_limb_max = single_max_abs[m];
            ch.radix_b = 1;
            return ch;
        }
        // 2. Two-limb Karatsuba (cost 3).
        if (fmt == Format::FP4_E2M1) {
            constexpr std::array<std::int32_t, 8> kKarBases = {13, 11, 9, 7, 5, 15, 17, 19};
            for (const std::int32_t B : kKarBases) {
                std::int32_t lmax = 0, smax = 0;
                if (try_build_two_limb_lut_from_pairs(m, B, fp4_kar_pairs, tmp_d0, tmp_d1, lmax, smax)) {
                    CrtChannel ch{};
                    ch.modulus = m;
                    ch.prime_base = p;
                    ch.method = LimbMethod::TwoLimbKaratsuba;
                    ch.gemm_cost = 3u;
                    ch.scale_shift = scale_shift;
                    ch.limb_max = lmax;
                    ch.sum_limb_max = smax;
                    ch.radix_b = B;
                    return ch;
                }
            }
        } else if (l_kar_cont >= 1 && m <= m_max_kar_cont) {
            CrtChannel ch{};
            ch.modulus = m;
            ch.prime_base = p;
            ch.method = LimbMethod::TwoLimbKaratsuba;
            ch.gemm_cost = 3u;
            ch.scale_shift = scale_shift;
            ch.limb_max = l_kar_cont;
            ch.sum_limb_max = 2 * l_kar_cont;
            ch.radix_b = b_kar_cont;
            return ch;
        }
        // 3. Two-limb Schoolbook (cost 4).
        if (fmt == Format::FP4_E2M1) {
            constexpr std::array<std::int32_t, 8> kSchBases = {13, 11, 9, 19, 24, 15, 17, 21};
            for (const std::int32_t B : kSchBases) {
                std::int32_t lmax = 0, smax = 0;
                if (try_build_two_limb_lut_from_pairs(m, B, fp4_sch_pairs, tmp_d0, tmp_d1, lmax, smax)) {
                    CrtChannel ch{};
                    ch.modulus = m;
                    ch.prime_base = p;
                    ch.method = LimbMethod::TwoLimbSchoolbook;
                    ch.gemm_cost = 4u;
                    ch.scale_shift = scale_shift;
                    ch.limb_max = lmax;
                    ch.sum_limb_max = lmax;
                    ch.radix_b = B;
                    return ch;
                }
            }
            valid_out = false;
            return CrtChannel{};
        }
        if (m <= m_max_sch_cont) {
            CrtChannel ch{};
            ch.modulus = m;
            ch.prime_base = p;
            ch.method = LimbMethod::TwoLimbSchoolbook;
            ch.gemm_cost = 4u;
            ch.scale_shift = scale_shift;
            ch.limb_max = c_max;
            ch.sum_limb_max = c_max;
            ch.radix_b = b_sch_cont;
            return ch;
        }
        // Exact square of a 1-limb covered prime power (e.g., m = b1^2 with B = b1).
        const std::uint32_t r = isqrt_u64(m);
        if (r * r == m && r <= 256u && single_max_abs[r] >= 0) {
            CrtChannel ch{};
            ch.modulus = m;
            ch.prime_base = p;
            ch.method = LimbMethod::TwoLimbSchoolbook;
            ch.gemm_cost = 4u;
            ch.scale_shift = scale_shift;
            ch.limb_max = single_max_abs[r];
            ch.sum_limb_max = single_max_abs[r];
            ch.radix_b = static_cast<std::int32_t>(r);
            return ch;
        }
        valid_out = false;
        return CrtChannel{};
    };

    for (std::uint32_t p = 2u; p <= global_m_max; ++p) {
        if (!is_prime(p)) continue;
        std::array<CrtChannel, 5> best_ch_by_cost{};
        std::array<bool, 5> has_cost{};
        std::uint64_t pe = p;
        while (pe <= global_m_max) {
            const std::uint32_t m = static_cast<std::uint32_t>(pe);
            if (m >= 3u) {
                bool ok = false;
                const auto ch = best_option_for_m(m, p, ok);
                if (ok && (!has_cost[ch.gemm_cost] || m > best_ch_by_cost[ch.gemm_cost].modulus)) {
                    best_ch_by_cost[ch.gemm_cost] = ch;
                    has_cost[ch.gemm_cost] = true;
                }
            }
            if (pe > global_m_max / p) break;
            pe *= p;
        }
        std::vector<GroupOption> opts;
        for (std::uint32_t c : {1u, 3u, 4u}) {
            if (has_cost[c]) {
                bool dominated = false;
                for (const auto& prev : opts) {
                    if (prev.ch.modulus >= best_ch_by_cost[c].modulus) dominated = true;
                }
                if (!dominated) {
                    const auto& ch = best_ch_by_cost[c];
                    opts.push_back({ch, log2_q16(ch.modulus)});
                }
            }
        }
        if (!opts.empty()) groups.push_back(std::move(opts));
    }

    // Grouped 0/1 Knapsack DP: maximize exact log2_q16(prod m_i) for each GEMM count g in [0..kMaxGemms].
    constexpr std::uint32_t kMaxGemms = 96u;
    const std::size_t ng = groups.size();
    std::vector<std::uint32_t> dp(kMaxGemms + 1u, 0u);
    // choice[gi][g] = option index in groups[gi], or -1 if skipped.
    std::vector<std::vector<std::int8_t>> choice(ng, std::vector<std::int8_t>(kMaxGemms + 1u, -1));

    for (std::size_t gi = 0; gi < ng; ++gi) {
        auto next_dp = dp;
        for (std::uint32_t g = 0u; g <= kMaxGemms; ++g) {
            for (std::size_t oi = 0; oi < groups[gi].size(); ++oi) {
                const std::uint32_t cost = groups[gi][oi].ch.gemm_cost;
                if (g < cost) continue;
                const std::uint32_t cand = dp[g - cost] + groups[gi][oi].log2_q16_val;
                if (cand > next_dp[g]) {
                    next_dp[g] = cand;
                    choice[gi][g] = static_cast<std::int8_t>(oi);
                }
            }
        }
        dp = std::move(next_dp);
    }

    // Find smallest GEMM budget g whose exact __int128 modulus product M strictly exceeds 2^target_bits.
    const uint128_t required_M = uint128_t{1} << target_bits;
    std::uint32_t chosen_g = kMaxGemms + 1u;
    std::vector<CrtChannel> chosen_channels;

    for (std::uint32_t g = 1u; g <= kMaxGemms; ++g) {
        if (dp[g] < (target_bits << 16u)) continue;  // fast lower-bound filter
        // Backtrack and verify exact __int128 product.
        std::vector<CrtChannel> cand_ch;
        std::uint32_t cur_g = g;
        uint128_t prod = 1u;
        bool overflow = false;
        for (std::size_t gi = ng; gi-- > 0;) {
            const std::int8_t oi = choice[gi][cur_g];
            if (oi >= 0) {
                const auto& ch = groups[gi][static_cast<std::size_t>(oi)].ch;
                cand_ch.push_back(ch);
                cur_g -= ch.gemm_cost;
                if (prod > (std::numeric_limits<uint128_t>::max() / ch.modulus)) {
                    overflow = true;
                } else {
                    prod *= ch.modulus;
                }
            }
        }
        if (overflow || prod > required_M) {
            chosen_g = g;
            chosen_channels = std::move(cand_ch);
            break;
        }
    }

    if (chosen_g > kMaxGemms || chosen_channels.empty()) {
        throw std::runtime_error("HDET-CRT: no valid CRT scheme within GEMM budget");
    }

    // Sort channels largest modulus first for clean Garner conditioning & readability.
    std::sort(chosen_channels.begin(), chosen_channels.end(),
              [](const CrtChannel& a, const CrtChannel& b) { return a.modulus > b.modulus; });

    // Materialize exact O(1) modular residue LUTs for every chosen channel.
    for (auto& ch : chosen_channels) {
        const std::uint32_t m = ch.modulus;
        if (ch.method == LimbMethod::SingleLimb) {
            std::int32_t mx = 0;
            if (!try_build_single_limb_lut(m, alphabet, ch.lut_d0, mx)) {
                throw std::runtime_error("HDET-CRT: failed to build single-limb residue LUT");
            }
            ch.limb_max = mx;
            ch.sum_limb_max = mx;
        } else if (fmt == Format::FP4_E2M1) {
            const auto& pairs = (ch.method == LimbMethod::TwoLimbKaratsuba) ? fp4_kar_pairs : fp4_sch_pairs;
            std::int32_t lmax = 0, smax = 0;
            if (!try_build_two_limb_lut_from_pairs(m, ch.radix_b, pairs, ch.lut_d0, ch.lut_d1, lmax, smax)) {
                throw std::runtime_error("HDET-CRT: failed to build FP4 two-limb residue LUT");
            }
            ch.limb_max = lmax;
            ch.sum_limb_max = (ch.method == LimbMethod::TwoLimbKaratsuba) ? smax : lmax;
        } else if (ch.method == LimbMethod::TwoLimbSchoolbook &&
                   static_cast<std::uint64_t>(ch.radix_b) * static_cast<std::uint64_t>(ch.radix_b) == m &&
                   ch.radix_b <= 256 && single_max_abs[static_cast<std::size_t>(ch.radix_b)] >= 0) {
            std::vector<std::int32_t> base_lut;
            std::int32_t mx = 0;
            if (!try_build_single_limb_lut(static_cast<std::uint32_t>(ch.radix_b), alphabet, base_lut, mx)) {
                throw std::runtime_error("HDET-CRT: failed to build base square LUT");
            }
            const std::uint32_t B = static_cast<std::uint32_t>(ch.radix_b);
            ch.lut_d0.resize(m);
            ch.lut_d1.resize(m);
            for (std::uint32_t r = 0u; r < m; ++r) {
                const std::int32_t d0 = base_lut[r % B];
                const std::int64_t rem = static_cast<std::int64_t>(r) - static_cast<std::int64_t>(d0);
                const std::int64_t q = (rem >= 0) ? (rem / static_cast<std::int64_t>(B))
                                                  : -((-rem) / static_cast<std::int64_t>(B));
                ch.lut_d0[r] = d0;
                ch.lut_d1[r] = base_lut[mod_pos_i64(q, B)];
            }
            ch.limb_max = mx;
            ch.sum_limb_max = mx;
        } else {
            if (!try_build_balanced_two_limb_lut(m, ch.radix_b, ch.limb_max, ch.lut_d0, ch.lut_d1)) {
                throw std::runtime_error("HDET-CRT: failed to build balanced two-limb residue LUT");
            }
        }
    }

    CrtScheme scheme{};
    scheme.format = fmt;
    scheme.target_bits = target_bits;
    scheme.inner_dim = inner_dim;
    scheme.acc_exact_bits = acc_exact_bits;
    scheme.total_gemms = chosen_g;
    std::uint32_t log_sum_q16 = 0;
    for (const auto& ch : chosen_channels) {
        if (ch.method == LimbMethod::SingleLimb) ++scheme.single_limb_count;
        else ++scheme.two_limb_count;
        log_sum_q16 += log2_q16(ch.modulus);
    }
    scheme.achieved_bits_q8 = log_sum_q16 >> 8u;
    const unsigned rb = format_radix_bits(fmt);
    const std::uint32_t w_limbs = (naive_weight_bits + rb - 1u) / rb;
    const std::uint32_t a_limbs = (naive_act_bits + rb - 1u) / rb;
    scheme.naive_radix_gemms = w_limbs * a_limbs;

    const std::size_t nc = chosen_channels.size();
    scheme.garner_inv.resize(nc);
    for (std::size_t i = 0; i < nc; ++i) {
        scheme.garner_inv[i].resize(i);
        for (std::size_t j = 0; j < i; ++j) {
            scheme.garner_inv[i][j] = mod_inv(chosen_channels[j].modulus, chosen_channels[i].modulus);
        }
    }
    scheme.channels = std::move(chosen_channels);
    return scheme;
}

std::int64_t garner_reconstruct_signed(
    const CrtScheme& scheme,
    const std::uint32_t* residues
) {
    const std::size_t nc = scheme.channels.size();
    std::array<std::uint32_t, 64> v{};
    if (nc == 0u || nc > v.size()) {
        throw std::runtime_error("HDET-CRT: invalid channel count for Garner reconstruction");
    }
    for (std::size_t i = 0; i < nc; ++i) {
        const std::uint32_t mi = scheme.channels[i].modulus;
        std::uint64_t x = residues[i] % mi;
        for (std::size_t j = 0; j < i; ++j) {
            const std::uint32_t vj = v[j] % mi;
            const std::uint64_t diff = (x >= vj) ? (x - vj) : (x + mi - vj);
            x = (diff * scheme.garner_inv[i][j]) % mi;
        }
        v[i] = static_cast<std::uint32_t>(x);
    }
    // Assemble X in [0, M) and M = prod m_i using exact uint128_t.
    uint128_t X = v[nc - 1u];
    uint128_t M = scheme.channels[nc - 1u].modulus;
    for (std::size_t i = nc - 1u; i-- > 0;) {
        const std::uint32_t mi = scheme.channels[i].modulus;
        X = X * mi + v[i];
        M = M * mi;
    }
    if (X * 2u >= M) {
        return -static_cast<std::int64_t>(M - X);
    }
    return static_cast<std::int64_t>(X);
}

std::int64_t crt_dot_exact(
    const CrtScheme& scheme,
    const std::int32_t* a,
    const std::int32_t* b,
    std::size_t n,
    bool verify_format_bits
) {
    if (n > scheme.inner_dim) {
        throw std::runtime_error("HDET-CRT: dot length exceeds planned inner_dim");
    }
    const std::size_t nc = scheme.channels.size();
    std::array<std::uint32_t, 64> residues{};
    std::vector<std::int32_t> a0(n), b0(n), a1, b1, as, bs;

    for (std::size_t ci = 0; ci < nc; ++ci) {
        const auto& ch = scheme.channels[ci];
        const std::uint32_t m = ch.modulus;
        if (ch.method == LimbMethod::SingleLimb) {
            for (std::size_t k = 0; k < n; ++k) {
                a0[k] = ch.lut_d0[mod_pos_i64(a[k], m)];
                b0[k] = ch.lut_d0[mod_pos_i64(b[k], m)];
            }
            const std::int64_t prod = verified_lowp_dot(
                scheme.format, ch.scale_shift, scheme.acc_exact_bits, a0.data(), b0.data(), n, verify_format_bits);
            residues[ci] = mod_pos_i64(prod, m);
        } else if (ch.method == LimbMethod::TwoLimbKaratsuba) {
            if (a1.size() < n) { a1.resize(n); b1.resize(n); }
            if (as.size() < n) { as.resize(n); bs.resize(n); }
            for (std::size_t k = 0; k < n; ++k) {
                const std::uint32_t ra = mod_pos_i64(a[k], m);
                const std::uint32_t rb = mod_pos_i64(b[k], m);
                a0[k] = ch.lut_d0[ra];
                a1[k] = ch.lut_d1[ra];
                b0[k] = ch.lut_d0[rb];
                b1[k] = ch.lut_d1[rb];
                as[k] = a0[k] + a1[k];
                bs[k] = b0[k] + b1[k];
            }
            const std::int64_t p00 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a0.data(), b0.data(), n, verify_format_bits);
            const std::int64_t p11 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a1.data(), b1.data(), n, verify_format_bits);
            const std::int64_t pss = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, as.data(), bs.data(), n, verify_format_bits);
            const int128_t mid = static_cast<int128_t>(pss) - static_cast<int128_t>(p00) - static_cast<int128_t>(p11);
            const int128_t B = static_cast<int128_t>(ch.radix_b);
            const int128_t comb = static_cast<int128_t>(p00) + B * mid + (B * B) * static_cast<int128_t>(p11);
            residues[ci] = mod_pos_i128(comb, m);
        } else {
            // TwoLimbSchoolbook (4 GEMMs)
            if (a1.size() < n) { a1.resize(n); b1.resize(n); }
            for (std::size_t k = 0; k < n; ++k) {
                const std::uint32_t ra = mod_pos_i64(a[k], m);
                const std::uint32_t rb = mod_pos_i64(b[k], m);
                a0[k] = ch.lut_d0[ra];
                a1[k] = ch.lut_d1[ra];
                b0[k] = ch.lut_d0[rb];
                b1[k] = ch.lut_d1[rb];
            }
            const std::int64_t p00 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a0.data(), b0.data(), n, verify_format_bits);
            const std::int64_t p01 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a0.data(), b1.data(), n, verify_format_bits);
            const std::int64_t p10 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a1.data(), b0.data(), n, verify_format_bits);
            const std::int64_t p11 = verified_lowp_dot(scheme.format, ch.scale_shift, scheme.acc_exact_bits, a1.data(), b1.data(), n, verify_format_bits);
            const int128_t B = static_cast<int128_t>(ch.radix_b);
            const int128_t comb = static_cast<int128_t>(p00) + B * (static_cast<int128_t>(p01) + static_cast<int128_t>(p10)) + (B * B) * static_cast<int128_t>(p11);
            residues[ci] = mod_pos_i128(comb, m);
        }
    }
    return garner_reconstruct_signed(scheme, residues.data());
}

void matvec_q8_0_q16_15_crt(
    const intk::Q8_0_Block* weights,
    std::size_t rows,
    std::size_t cols,
    const std::int32_t* x,
    std::int32_t* y,
    Format fmt,
    unsigned acc_exact_bits,
    bool verify_format_bits,
    CrtMatvecStats* stats
) {
    if (cols == 0u || (cols % 32u) != 0u) {
        throw std::runtime_error("HDET-CRT: Q8_0 cols must be a nonzero multiple of 32");
    }
    const std::size_t blocks = cols / 32u;
    // Pre-solve the 3 adaptive Q8_0 block schemes (K=32):
    //   i16: |acc| <= 32 * 128 * 32768 = 2^27 -> needs > 2^28 (28 bits)
    //   i24: |acc| <= 32 * 128 * 2^23  = 2^35 -> needs > 2^36 (36 bits)
    //   i32: |acc| <= 32 * 128 * 2^31  = 2^43 -> needs > 2^44 (44 bits)
    const CrtScheme sch_i16 = solve_crt_scheme(fmt, 28u, 32u, acc_exact_bits, 8u, 16u);
    const CrtScheme sch_i24 = solve_crt_scheme(fmt, 36u, 32u, acc_exact_bits, 8u, 24u);
    const CrtScheme sch_i32 = solve_crt_scheme(fmt, 44u, 32u, acc_exact_bits, 8u, 32u);

    // Classify each 32-element activation block once across all rows.
    std::vector<std::uint8_t> blk_tier(blocks, 2u);
    for (std::size_t b = 0; b < blocks; ++b) {
        bool fits16 = true;
        bool fits24 = true;
        for (std::size_t i = 0; i < 32u; ++i) {
            const std::int32_t v = x[b * 32u + i];
            if (v < -32768 || v > 32767) fits16 = false;
            if (v < -8388608 || v > 8388607) fits24 = false;
        }
        blk_tier[b] = fits16 ? 0u : (fits24 ? 1u : 2u);
    }

    CrtMatvecStats local{};
    std::array<std::int32_t, 32> w32{};
    for (std::size_t row = 0; row < rows; ++row) {
        std::int64_t sum = 0;
        const auto* row_blocks = weights + row * blocks;
        for (std::size_t b = 0; b < blocks; ++b) {
            for (std::size_t i = 0; i < 32u; ++i) {
                w32[i] = static_cast<std::int32_t>(row_blocks[b].qs[i]);
            }
            const CrtScheme& sch = (blk_tier[b] == 0u) ? sch_i16 : ((blk_tier[b] == 1u) ? sch_i24 : sch_i32);
            if (blk_tier[b] == 0u) ++local.blocks_i16;
            else if (blk_tier[b] == 1u) ++local.blocks_i24;
            else ++local.blocks_i32;
            local.total_lowp_gemms += sch.total_gemms;
            local.naive_radix_gemms += sch.naive_radix_gemms;

            const std::int64_t acc = crt_dot_exact(sch, w32.data(), x + b * 32u, 32u, verify_format_bits);
            sum += round_scaled_q8_24_exact(acc, row_blocks[b].scale_q8_24);
        }
        y[row] = intk::sat_q16_15(sum);
    }
    if (stats) *stats = local;
}

ProbeResult probe_accumulator_exactness(
    unsigned acc_exact_bits,
    DotBackendFn backend,
    void* ctx
) {
    ProbeResult res{};
    if (acc_exact_bits < 16u || acc_exact_bits > 31u || backend == nullptr) {
        res.exact = false;
        res.detail = "invalid probe parameters";
        return res;
    }
    // Target exact sum S_max = 2^acc_exact_bits - 1 (e.g. 16,777,215 for FP32 2^24).
    // Construct 4 adversarial test vectors using only FP8-exact integers in [-16, 16]:
    //  0: Monotone climb to exact +(2^E - 1) (256-step chunks + odd +1 tail).
    //  1: Monotone descent to exact -(2^E - 1).
    //  2: Peak-cancellation probe: climbs to +(2^E - 1) then subtracts back to +1
    //     (catches intermediate rounding/truncation that masks itself at the final sum!).
    //  3: Interleaved +-16*16 pairs with odd parity tail at 2^E - 1 boundary.
    const std::int64_t s_max = (std::int64_t{1} << acc_exact_bits) - 1;
    const std::size_t q256 = static_cast<std::size_t>(s_max / 256);
    const std::int32_t rem = static_cast<std::int32_t>(s_max % 256);

    auto run_vec = [&](std::uint32_t vid, const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b, const char* desc) -> bool {
        ++res.vectors_tested;
        std::int64_t ref = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            ref += static_cast<std::int64_t>(a[i]) * static_cast<std::int64_t>(b[i]);
        }
        const std::int64_t got = backend(a.data(), b.data(), a.size(), ctx);
        if (got != ref) {
            res.exact = false;
            res.first_failed_vector = vid;
            res.expected_sum = ref;
            res.observed_sum = got;
            res.detail = std::string("accumulator exactness failure on ") + desc;
            return false;
        }
        return true;
    };

    // Vector 0: exact +(2^E - 1) using only {16, 15, 1}
    {
        std::vector<std::int32_t> a(q256, 16), b(q256, 16);
        std::int32_t r = rem;
        while (r >= 15) { a.push_back(15); b.push_back(1); r -= 15; }
        while (r > 0)   { a.push_back(1);  b.push_back(1); --r; }
        if (!run_vec(0u, a, b, "positive 2^E-1 boundary")) return res;
    }
    // Vector 1: exact -(2^E - 1)
    {
        std::vector<std::int32_t> a(q256, -16), b(q256, 16);
        std::int32_t r = rem;
        while (r >= 15) { a.push_back(-15); b.push_back(1); r -= 15; }
        while (r > 0)   { a.push_back(-1);  b.push_back(1); --r; }
        if (!run_vec(1u, a, b, "negative -(2^E-1) boundary")) return res;
    }
    // Vector 2: peak +(2^E - 1) followed by cancellation down to +1 (exposes intermediate bit-drop!)
    {
        std::vector<std::int32_t> a, b;
        a.reserve(q256 * 2u + 32u);
        b.reserve(q256 * 2u + 32u);
        for (std::size_t i = 0; i < q256; ++i) { a.push_back(16); b.push_back(16); }
        std::int32_t r = rem;
        while (r >= 15) { a.push_back(15); b.push_back(1); r -= 15; }
        while (r > 0)   { a.push_back(1);  b.push_back(1); --r; }
        // Now subtract (2^E - 2) back down to +1
        for (std::size_t i = 0; i < q256; ++i) { a.push_back(-16); b.push_back(16); }
        r = rem - 1;
        while (r >= 15) { a.push_back(-15); b.push_back(1); r -= 15; }
        while (r > 0)   { a.push_back(-1);  b.push_back(1); --r; }
        if (!run_vec(2u, a, b, "peak-(2^E-1)-then-cancel-to-+1")) return res;
    }
    // Vector 3: odd-LSB perturbation at peak +(2^E - 1): climb to 2^E - 256, add +1 repeatedly 255 times
    {
        std::vector<std::int32_t> a, b;
        const std::size_t base = (q256 > 0u) ? (q256 - 1u) : 0u;
        a.reserve(base + 512u);
        b.reserve(base + 512u);
        for (std::size_t i = 0; i < base; ++i) { a.push_back(16); b.push_back(16); }
        const std::int64_t tail = s_max - static_cast<std::int64_t>(base) * 256;
        for (std::int64_t k = 0; k < tail; ++k) { a.push_back(1); b.push_back(1); }
        if (!run_vec(3u, a, b, "odd-LSB single-step climb at 2^E-1")) return res;
    }

    res.exact = true;
    res.detail = "all adversarial exactness vectors passed (0-ULP exact)";
    return res;
}

}  // namespace halo::hdet1::crt
