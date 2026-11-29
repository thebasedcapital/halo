#pragma once

// Exact-integer PGM-Index (Ferragina & Vinciguerra, PVLDB 2020) and
// compressed monotone array LaVector (Boffa, Ferragina & Vinciguerra, ACM TALG 2022).
//
// Zero floating-point arithmetic: all convex-hull / shrinking-cone slopes and
// predictions use exact 128-bit integer arithmetic (__int128 / unsigned __int128).

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace halo::pgm {

__extension__ typedef __int128 int128;
__extension__ typedef unsigned __int128 uint128;

constexpr std::string_view kLaVectorMagic = "HALOLAV1";

struct Segment {
    std::uint64_t key = 0;        // x0
    std::uint64_t intercept = 0;  // y0
    std::uint64_t num = 0;        // slope numerator (>= 0)
    std::uint64_t den = 1;        // slope denominator (0 = constant-key run [intercept, seg_end))

    [[nodiscard]] std::uint64_t predict_u64(std::uint64_t k) const noexcept {
        if (den == 0 || k <= key) return intercept;
        const uint128 dx = static_cast<uint128>(k - key);
        const uint128 dy = (dx * static_cast<uint128>(num)) / static_cast<uint128>(den);
        const uint128 sum = static_cast<uint128>(intercept) + dy;
        return sum > static_cast<uint128>(UINT64_MAX) ? UINT64_MAX : static_cast<std::uint64_t>(sum);
    }

    [[nodiscard]] std::size_t predict_clamped(std::uint64_t k, std::size_t seg_end) const noexcept {
        const std::uint64_t p = predict_u64(k);
        return p >= seg_end ? seg_end : static_cast<std::size_t>(p);
    }
};

namespace detail {

inline void put_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xffu));
}

inline void put_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xffu));
}

inline std::uint32_t get_u32_le(std::span<const std::uint8_t> in, std::size_t& pos) {
    if (in.size() - pos < 4) throw std::runtime_error("truncated LaVector u32");
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(in[pos++]) << (i * 8);
    return v;
}

inline std::uint64_t get_u64_le(std::span<const std::uint8_t> in, std::size_t& pos) {
    if (in.size() - pos < 8) throw std::runtime_error("truncated LaVector u64");
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(in[pos++]) << (i * 8);
    return v;
}

inline void normalize_ratio(uint128 num, uint128 den, std::uint64_t& out_num, std::uint64_t& out_den) noexcept {
    if (den == 0 || num == 0) {
        out_num = 0;
        out_den = 1;
        return;
    }
    const auto hi = num > den ? num : den;
    unsigned bits = 0;
    uint128 tmp = hi;
    while (tmp > (uint128{1} << 62)) {
        tmp >>= 1;
        ++bits;
    }
    if (bits > 0) {
        num >>= bits;
        den >>= bits;
        if (den == 0) den = 1;
    }
    out_num = static_cast<std::uint64_t>(num);
    out_den = static_cast<std::uint64_t>(den);
}

inline Segment fit_cone_segment(std::span<const std::uint64_t> keys, std::size_t i0, std::size_t end, std::size_t build_eps) {
    const std::uint64_t x0 = keys[i0];
    const std::uint64_t y0 = static_cast<std::uint64_t>(i0);
    uint128 lo_num = 0, lo_den = 1;
    uint128 hi_num = 0, hi_den = 0;
    bool has_hi = false;
    for (std::size_t i = i0 + 1; i < end; ++i) {
        const std::uint64_t dx = keys[i] - x0;
        if (dx == 0) continue;
        const uint128 dy = static_cast<uint128>(i - i0);
        const uint128 cand_hi = dy + static_cast<uint128>(build_eps);
        const uint128 cand_lo = dy > static_cast<uint128>(build_eps) ? (dy - static_cast<uint128>(build_eps)) : uint128{0};
        const uint128 dx128 = static_cast<uint128>(dx);
        if (cand_lo * lo_den > lo_num * dx128) {
            lo_num = cand_lo;
            lo_den = dx128;
        }
        if (!has_hi || cand_hi * hi_den < hi_num * dx128) {
            hi_num = cand_hi;
            hi_den = dx128;
            has_hi = true;
        }
    }
    Segment seg;
    seg.key = x0;
    seg.intercept = y0;
    if (!has_hi) {
        seg.num = 0;
        seg.den = 1;
    } else {
        std::uint64_t l_n = 0, l_d = 1, h_n = 0, h_d = 1;
        normalize_ratio(lo_num, lo_den, l_n, l_d);
        normalize_ratio(hi_num, hi_den, h_n, h_d);
        const uint128 mid_num = static_cast<uint128>(l_n) * h_d + static_cast<uint128>(h_n) * l_d;
        const uint128 mid_den = uint128{2} * static_cast<uint128>(l_d) * h_d;
        normalize_ratio(mid_num, mid_den, seg.num, seg.den);
    }
    return seg;
}

// Build one level of exact-integer epsilon-approximate segments over sorted non-decreasing keys.
// Invariants guaranteed on output:
//   1. Segment keys `segs[s].key` are STRICTLY increasing (`segs[s].key < segs[s+1].key`).
//   2. Duplicate runs are never split across two segments.
//   3. For every non-constant segment (`den >= 1`) and every index `j` in `[intercept, seg_end)`,
//      `|seg.predict_u64(keys[j]) - j| <= eps` holds strictly.
//   4. For every constant-run segment (`den == 0`), `keys[j] == seg.key` for all `j` in `[intercept, seg_end)`.
inline std::vector<Segment> build_segments(std::span<const std::uint64_t> keys, std::size_t eps) {
    const std::size_t n = keys.size();
    std::vector<Segment> segs;
    if (n == 0) return segs;
    const std::size_t build_eps = eps;

    std::size_t i0 = 0;
    while (i0 < n) {
        const std::uint64_t x0 = keys[i0];
        const std::uint64_t y0 = static_cast<std::uint64_t>(i0);

        // Measure the initial duplicate run at i0.
        std::size_t run_end = i0 + 1;
        while (run_end < n && keys[run_end] == x0) ++run_end;
        if (run_end < n && keys[run_end] < x0) {
            throw std::runtime_error("PGM-Index keys must be sorted non-decreasing");
        }
        if (run_end - i0 > eps) {
            // Emit one constant-key run segment covering the entire duplicate run.
            segs.push_back(Segment{x0, y0, 0, 0});
            i0 = run_end;
            continue;
        }

        uint128 lo_num = 0, lo_den = 1;
        uint128 hi_num = 0, hi_den = 0;
        bool has_hi = false;

        std::size_t i = run_end;
        while (i < n) {
            const std::uint64_t x = keys[i];
            if (x < keys[i - 1]) throw std::runtime_error("PGM-Index keys must be sorted non-decreasing");
            const uint128 dy = static_cast<uint128>(i - i0);
            const uint128 cand_hi_num = dy + static_cast<uint128>(build_eps);
            const uint128 cand_lo_num = dy > static_cast<uint128>(build_eps) ? (dy - static_cast<uint128>(build_eps)) : uint128{0};
            const uint128 dx128 = static_cast<uint128>(x - x0);

            uint128 next_lo_num = lo_num, next_lo_den = lo_den;
            if (cand_lo_num * next_lo_den > next_lo_num * dx128) {
                next_lo_num = cand_lo_num;
                next_lo_den = dx128;
            }
            uint128 next_hi_num = hi_num, next_hi_den = hi_den;
            bool next_has_hi = has_hi;
            if (!next_has_hi || cand_hi_num * next_hi_den < next_hi_num * dx128) {
                next_hi_num = cand_hi_num;
                next_hi_den = dx128;
                next_has_hi = true;
            }
            if (next_has_hi && next_lo_num * next_hi_den > next_hi_num * next_lo_den) {
                break;
            }
            lo_num = next_lo_num;
            lo_den = next_lo_den;
            hi_num = next_hi_num;
            hi_den = next_hi_den;
            has_hi = next_has_hi;
            ++i;
        }

        // Never split a duplicate run across segment boundaries.
        if (i < n && i > run_end && keys[i] == keys[i - 1]) {
            const std::uint64_t dup_key = keys[i];
            while (i > run_end && keys[i - 1] == dup_key) --i;
        }

        // Fit midpoint slope and verify exact <= eps bound after normalize_ratio rounding.
        Segment seg = fit_cone_segment(keys, i0, i, build_eps);
        while (i > run_end) {
            std::size_t bad = i;
            for (std::size_t j = i0; j < i; ++j) {
                const std::uint64_t pred = seg.predict_u64(keys[j]);
                const std::uint64_t diff = pred >= j ? (pred - j) : (j - pred);
                if (diff > eps) {
                    bad = j;
                    break;
                }
            }
            if (bad == i) break;
            i = bad;
            if (i > run_end && keys[i] == keys[i - 1]) {
                const std::uint64_t dup_key = keys[i];
                while (i > run_end && keys[i - 1] == dup_key) --i;
            }
            if (i <= run_end) {
                i = run_end;
                seg = Segment{x0, y0, 0, 0};
                break;
            }
            seg = fit_cone_segment(keys, i0, i, build_eps);
        }

        // If the segment only covers the initial duplicate run [i0, run_end), mark as constant run.
        if (i == run_end) {
            seg = Segment{x0, y0, 0, 0};
        }

        segs.push_back(seg);
        i0 = i;
    }
    return segs;
}

}  // namespace detail

class PgmIndex {
public:
    PgmIndex() = default;

    static PgmIndex build(std::span<const std::uint64_t> keys, std::size_t epsilon = 16) {
        if (epsilon < 1) throw std::runtime_error("PGM-Index epsilon must be >= 1");
        PgmIndex idx;
        idx.n_ = keys.size();
        idx.epsilon_ = epsilon;
        if (keys.empty()) return idx;

        auto level0 = detail::build_segments(keys, epsilon);
        idx.levels_.push_back(std::move(level0));
        while (idx.levels_.back().size() > 32) {
            const auto& prev = idx.levels_.back();
            std::vector<std::uint64_t> anchors;
            anchors.reserve(prev.size());
            for (const auto& s : prev) anchors.push_back(s.key);
            auto next = detail::build_segments(anchors, epsilon);
            if (next.size() >= prev.size()) break;
            idx.levels_.push_back(std::move(next));
        }
        return idx;
    }

    [[nodiscard]] bool empty() const noexcept { return n_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] std::size_t epsilon() const noexcept { return epsilon_; }
    [[nodiscard]] std::size_t levels() const noexcept { return levels_.size(); }

    [[nodiscard]] std::size_t segment_count() const noexcept {
        std::size_t total = 0;
        for (const auto& lv : levels_) total += lv.size();
        return total;
    }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return sizeof(*this) + segment_count() * sizeof(Segment);
    }

    // Returns [lo, hi) in [0, n_] guaranteed to contain std::lower_bound(keys, key).
    [[nodiscard]] std::pair<std::size_t, std::size_t> approx_range(std::uint64_t key) const noexcept {
        if (n_ == 0 || levels_.empty()) return {0, 0};
        if (key <= levels_[0][0].key) return {0, 1};

        // Top-level binary search over the smallest level (strictly increasing segment keys).
        const auto& top = levels_.back();
        std::size_t pos = find_seg_binary(top, key);

        // Descend through intermediate levels using O(1) prediction + bounded search.
        for (std::size_t lv = levels_.size() - 1; lv-- > 0;) {
            const auto& seg = levels_[lv + 1][pos];
            const auto& child = levels_[lv];
            const std::size_t seg_start = static_cast<std::size_t>(seg.intercept);
            const std::size_t seg_end = (pos + 1 < levels_[lv + 1].size())
                                            ? static_cast<std::size_t>(levels_[lv + 1][pos + 1].intercept)
                                            : child.size();
            if (seg.den == 0) {
                pos = (key <= seg.key) ? seg_start : (seg_end > 0 ? seg_end - 1 : 0);
                continue;
            }
            const std::size_t pred = seg.predict_clamped(key, seg_end);
            // Subtract (epsilon_ + 1) because we seek the last child with child[p].key <= key,
            // which can be lower_bound(child, key) - 1.
            const std::size_t lo = (pred > seg_start + epsilon_ + 1) ? (pred - epsilon_ - 1) : seg_start;
            const std::size_t hi = std::min(seg_end, pred + epsilon_ + 2);
            pos = find_seg_bounded(child, lo, hi, key);
        }

        const auto& seg = levels_[0][pos];
        const std::size_t seg_start = static_cast<std::size_t>(seg.intercept);
        const std::size_t seg_end = (pos + 1 < levels_[0].size())
                                        ? static_cast<std::size_t>(levels_[0][pos + 1].intercept)
                                        : n_;
        if (seg.den == 0) {
            if (key <= seg.key) return {seg_start, std::min(n_, seg_start + 1)};
            return {seg_end, std::min(n_, seg_end + 1)};
        }
        const std::size_t pred = seg.predict_clamped(key, seg_end);
        const std::size_t lo = (pred > seg_start + epsilon_) ? (pred - epsilon_) : seg_start;
        const std::size_t hi = std::min(seg_end, pred + epsilon_ + 2);
        return {lo, hi};
    }

    [[nodiscard]] std::size_t lower_bound(std::span<const std::uint64_t> keys, std::uint64_t key) const noexcept {
        const auto [lo, hi] = approx_range(key);
        const auto it = std::lower_bound(keys.begin() + static_cast<std::ptrdiff_t>(lo),
                                         keys.begin() + static_cast<std::ptrdiff_t>(hi),
                                         key);
        return static_cast<std::size_t>(it - keys.begin());
    }

    [[nodiscard]] std::size_t upper_bound(std::span<const std::uint64_t> keys, std::uint64_t key) const noexcept {
        if (key == UINT64_MAX) return keys.size();
        return lower_bound(keys, key + 1ULL);
    }

    [[nodiscard]] const std::vector<Segment>& base_segments() const noexcept { return levels_.front(); }

private:
    static std::size_t find_seg_binary(const std::vector<Segment>& segs, std::uint64_t key) noexcept {
        std::size_t lo = 0;
        std::size_t hi = segs.size();
        while (lo + 1 < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (segs[mid].key <= key) lo = mid;
            else hi = mid;
        }
        return lo;
    }

    static std::size_t find_seg_bounded(const std::vector<Segment>& segs, std::size_t lo, std::size_t hi, std::uint64_t key) noexcept {
        if (lo >= segs.size()) return segs.size() - 1;
        while (lo + 1 < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (segs[mid].key <= key) lo = mid;
            else hi = mid;
        }
        return lo;
    }

    std::size_t n_ = 0;
    std::size_t epsilon_ = 16;
    std::vector<std::vector<Segment>> levels_;
};

// Compressed monotone integer array (la_vector):
// Stores piecewise-linear segments in key-space (i -> keys[i]) and bit-packs
// signed ZigZag residuals `keys[i] - seg.predict_u64(i)` in fixed-width bit slots.
class LaVector {
public:
    LaVector() = default;

    static LaVector build(std::span<const std::uint64_t> keys, std::size_t epsilon = 64) {
        if (epsilon < 1) throw std::runtime_error("LaVector epsilon must be >= 1");
        LaVector v;
        v.n_ = keys.size();
        if (keys.empty()) return v;

        std::size_t i0 = 0;
        while (i0 < v.n_) {
            const std::uint64_t y0 = keys[i0];
            uint128 lo_num = 0, lo_den = 1;
            uint128 hi_num = 0, hi_den = 0;
            bool has_hi = false;
            std::size_t i = i0 + 1;
            while (i < v.n_) {
                if (keys[i] < keys[i - 1]) throw std::runtime_error("LaVector keys must be sorted non-decreasing");
                const uint128 dx = static_cast<uint128>(i - i0);
                const uint128 dy = static_cast<uint128>(keys[i] - y0);
                const uint128 cand_hi = dy + static_cast<uint128>(epsilon);
                const uint128 cand_lo = dy > static_cast<uint128>(epsilon) ? (dy - static_cast<uint128>(epsilon)) : uint128{0};
                uint128 next_lo_num = lo_num, next_lo_den = lo_den;
                if (cand_lo * next_lo_den > next_lo_num * dx) {
                    next_lo_num = cand_lo;
                    next_lo_den = dx;
                }
                uint128 next_hi_num = hi_num, next_hi_den = hi_den;
                bool next_has_hi = has_hi;
                if (!next_has_hi || cand_hi * next_hi_den < next_hi_num * dx) {
                    next_hi_num = cand_hi;
                    next_hi_den = dx;
                    next_has_hi = true;
                }
                if (next_has_hi && next_lo_num * next_hi_den > next_hi_num * next_lo_den) break;
                lo_num = next_lo_num;
                lo_den = next_lo_den;
                hi_num = next_hi_num;
                hi_den = next_hi_den;
                has_hi = next_has_hi;
                ++i;
            }
            Segment seg;
            seg.key = static_cast<std::uint64_t>(i0);  // x0 = index
            seg.intercept = y0;                         // y0 = keys[i0]
            if (!has_hi) {
                seg.num = 0;
                seg.den = 1;
            } else {
                std::uint64_t l_n = 0, l_d = 1, h_n = 0, h_d = 1;
                detail::normalize_ratio(lo_num, lo_den, l_n, l_d);
                detail::normalize_ratio(hi_num, hi_den, h_n, h_d);
                const uint128 mid_num = static_cast<uint128>(l_n) * h_d + static_cast<uint128>(h_n) * l_d;
                const uint128 mid_den = uint128{2} * static_cast<uint128>(l_d) * h_d;
                detail::normalize_ratio(mid_num, mid_den, seg.num, seg.den);
            }
            v.segs_.push_back(seg);
            i0 = i;
        }

        // Compute exact ZigZag residuals and minimum bit-width.
        std::vector<std::uint64_t> zz(v.n_, 0);
        std::uint64_t max_zz = 0;
        std::size_t seg_idx = 0;
        for (std::size_t i = 0; i < v.n_; ++i) {
            while (seg_idx + 1 < v.segs_.size() && v.segs_[seg_idx + 1].key <= i) ++seg_idx;
            const std::uint64_t pred = v.segs_[seg_idx].predict_u64(i);
            const int128 err = static_cast<int128>(keys[i]) - static_cast<int128>(pred);
            const uint128 abs_err = err >= 0 ? static_cast<uint128>(err) : static_cast<uint128>(-err);
            const uint128 z128 = err >= 0 ? (abs_err << 1) : ((abs_err << 1) - 1u);
            if (z128 > UINT64_MAX) throw std::runtime_error("LaVector residual exceeds 64 bits");
            const std::uint64_t z = static_cast<std::uint64_t>(z128);
            zz[i] = z;
            if (z > max_zz) max_zz = z;
        }
        v.bits_ = max_zz == 0 ? 1u : static_cast<unsigned>(std::bit_width(max_zz));
        const std::size_t total_bits = v.n_ * v.bits_;
        v.packed_.assign((total_bits + 63u) / 64u + 1u, 0ULL);
        for (std::size_t i = 0; i < v.n_; ++i) {
            const std::size_t bit_pos = i * v.bits_;
            const std::size_t word = bit_pos / 64u;
            const unsigned off = static_cast<unsigned>(bit_pos % 64u);
            v.packed_[word] |= (zz[i] << off);
            if (off + v.bits_ > 64u) {
                v.packed_[word + 1] |= (zz[i] >> (64u - off));
            }
        }
        v.rebuild_seg_index();
        return v;
    }

    [[nodiscard]] std::vector<std::uint8_t> serialize() const {
        const std::size_t payload_words = n_ == 0 ? 0 : (n_ * bits_ + 63u) / 64u;
        std::vector<std::uint8_t> out;
        out.reserve(8 + 8 + 4 + 4 + segs_.size() * 32 + payload_words * 8);
        out.insert(out.end(), kLaVectorMagic.begin(), kLaVectorMagic.end());
        detail::put_u64_le(out, static_cast<std::uint64_t>(n_));
        detail::put_u32_le(out, static_cast<std::uint32_t>(bits_));
        detail::put_u32_le(out, static_cast<std::uint32_t>(segs_.size()));
        for (const auto& s : segs_) {
            detail::put_u64_le(out, s.key);
            detail::put_u64_le(out, s.intercept);
            detail::put_u64_le(out, s.num);
            detail::put_u64_le(out, s.den);
        }
        for (std::size_t w = 0; w < payload_words; ++w) {
            detail::put_u64_le(out, packed_[w]);
        }
        return out;
    }

    [[nodiscard]] static LaVector deserialize(std::span<const std::uint8_t> data) {
        if (data.size() < 24 || std::memcmp(data.data(), kLaVectorMagic.data(), 8) != 0) {
            throw std::runtime_error("missing LaVector magic");
        }
        std::size_t pos = 8;
        const std::uint64_t n64 = detail::get_u64_le(data, pos);
        const std::uint32_t bits = detail::get_u32_le(data, pos);
        const std::uint32_t seg_count = detail::get_u32_le(data, pos);
        if (bits < 1 || bits > 64) throw std::runtime_error("invalid LaVector bit width");
        if (n64 == 0) {
            if (seg_count != 0 || pos != data.size()) throw std::runtime_error("empty LaVector has trailing bytes");
            return LaVector{};
        }
        if (seg_count == 0 || seg_count > n64) throw std::runtime_error("invalid LaVector segment count");
        const std::size_t rem = data.size() - pos;
        if (seg_count > rem / 32u) throw std::runtime_error("LaVector segment table exceeds payload");
        const uint128 total_bits = static_cast<uint128>(n64) * static_cast<uint128>(bits);
        const uint128 words128 = (total_bits + 63u) / 64u;
        const uint128 needed = static_cast<uint128>(seg_count) * 32u + words128 * 8u;
        if (needed != static_cast<uint128>(rem)) {
            throw std::runtime_error("LaVector byte length mismatch");
        }
        LaVector v;
        v.n_ = static_cast<std::size_t>(n64);
        v.bits_ = bits;
        v.segs_.resize(seg_count);
        for (std::size_t s = 0; s < seg_count; ++s) {
            v.segs_[s].key = detail::get_u64_le(data, pos);
            v.segs_[s].intercept = detail::get_u64_le(data, pos);
            v.segs_[s].num = detail::get_u64_le(data, pos);
            v.segs_[s].den = detail::get_u64_le(data, pos);
            if (v.segs_[s].den == 0) throw std::runtime_error("LaVector segment has zero denominator");
            if (v.segs_[s].key >= n64) throw std::runtime_error("LaVector segment key out of range");
            if (s == 0) {
                if (v.segs_[s].key != 0) throw std::runtime_error("LaVector first segment must start at 0");
            } else {
                if (v.segs_[s].key <= v.segs_[s - 1].key) throw std::runtime_error("LaVector segment keys not strictly increasing");
                if (v.segs_[s].intercept < v.segs_[s - 1].intercept) throw std::runtime_error("LaVector segment intercepts not monotone");
            }
        }
        const std::size_t words = static_cast<std::size_t>(words128);
        v.packed_.assign(words + 1u, 0ULL);
        for (std::size_t w = 0; w < words; ++w) v.packed_[w] = detail::get_u64_le(data, pos);
        v.rebuild_seg_index();
        return v;
    }

    [[nodiscard]] bool empty() const noexcept { return n_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] unsigned bits_per_element() const noexcept { return bits_; }
    [[nodiscard]] std::size_t segment_count() const noexcept { return segs_.size(); }

    [[nodiscard]] std::size_t serialized_bytes() const noexcept {
        const std::size_t payload_words = n_ == 0 ? 0 : (n_ * bits_ + 63u) / 64u;
        return 24 + segs_.size() * 32 + payload_words * 8;
    }

    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return sizeof(*this) + segs_.size() * sizeof(Segment) + packed_.size() * sizeof(std::uint64_t) +
               seg_key_index_.memory_bytes() + seg_intercepts_.size() * sizeof(std::uint64_t);
    }

    [[nodiscard]] std::uint64_t select(std::size_t i) const {
        if (i >= n_) throw std::out_of_range("LaVector::select out of range");
        std::size_t lo = 0, hi = segs_.size();
        while (lo + 1 < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (segs_[mid].key <= i) lo = mid;
            else hi = mid;
        }
        return select_in_seg(i, lo);
    }

    [[nodiscard]] std::size_t lower_bound(std::uint64_t key) const noexcept {
        if (n_ == 0) return 0;
        if (key <= segs_[0].intercept) return 0;
        // First segment whose intercept >= key; the first element >= key lies in segment (lb_seg - 1)
        // or right at segs_[lb_seg].key.
        const std::size_t lb_seg = seg_key_index_.lower_bound(seg_intercepts_, key);
        if (lb_seg == 0) return 0;
        const std::size_t seg = lb_seg - 1;
        std::size_t lo = static_cast<std::size_t>(segs_[seg].key);
        std::size_t hi = lb_seg < segs_.size() ? static_cast<std::size_t>(segs_[lb_seg].key) : n_;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (select_in_seg(mid, seg) < key) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    [[nodiscard]] std::size_t upper_bound(std::uint64_t key) const noexcept {
        if (key == UINT64_MAX) return n_;
        return lower_bound(key + 1ULL);
    }

private:
    void rebuild_seg_index() {
        seg_intercepts_.clear();
        seg_intercepts_.reserve(segs_.size());
        for (const auto& s : segs_) seg_intercepts_.push_back(s.intercept);
        seg_key_index_ = PgmIndex::build(seg_intercepts_, 8);
    }

    [[nodiscard]] std::uint64_t select_in_seg(std::size_t i, std::size_t seg_idx) const noexcept {
        const std::uint64_t pred = segs_[seg_idx].predict_u64(i);
        const std::size_t bit_pos = i * bits_;
        const std::size_t word = bit_pos / 64u;
        const unsigned off = static_cast<unsigned>(bit_pos % 64u);
        const std::uint64_t mask = bits_ == 64u ? ~0ULL : ((1ULL << bits_) - 1ULL);
        std::uint64_t z = (packed_[word] >> off);
        if (off + bits_ > 64u) z |= (packed_[word + 1] << (64u - off));
        z &= mask;
        const int128 err = (z & 1ULL) == 0 ? static_cast<int128>(z >> 1) : -static_cast<int128>((z >> 1) + 1ULL);
        return static_cast<std::uint64_t>(static_cast<int128>(pred) + err);
    }

    std::size_t n_ = 0;
    unsigned bits_ = 1;
    std::vector<Segment> segs_;
    std::vector<std::uint64_t> packed_;
    std::vector<std::uint64_t> seg_intercepts_;
    PgmIndex seg_key_index_;
};

}  // namespace halo::pgm
