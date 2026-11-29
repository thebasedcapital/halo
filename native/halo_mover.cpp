#include "halo_mover.hpp"
#include "halo_zstd.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace halo::mover {
namespace {

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xffU));
}

std::uint32_t read_u32_le(std::span<const std::uint8_t> data, std::size_t& pos) {
    if (pos + 4 > data.size()) throw std::runtime_error("HMVR1: truncated u32");
    const std::uint32_t v = static_cast<std::uint32_t>(data[pos]) |
                            (static_cast<std::uint32_t>(data[pos + 1]) << 8U) |
                            (static_cast<std::uint32_t>(data[pos + 2]) << 16U) |
                            (static_cast<std::uint32_t>(data[pos + 3]) << 24U);
    pos += 4;
    return v;
}

void append_varint(std::vector<std::uint8_t>& out, std::uint64_t v) {
    while (v >= 0x80U) {
        out.push_back(static_cast<std::uint8_t>((v & 0x7fU) | 0x80U));
        v >>= 7U;
    }
    out.push_back(static_cast<std::uint8_t>(v));
}

std::uint64_t read_varint(std::span<const std::uint8_t> data, std::size_t& pos) {
    std::uint64_t v = 0;
    unsigned shift = 0;
    while (pos < data.size()) {
        const std::uint8_t b = data[pos++];
        if (shift >= 63U && b > 1U) throw std::runtime_error("HMVR1: varint overflow");
        v |= static_cast<std::uint64_t>(b & 0x7fU) << shift;
        if ((b & 0x80U) == 0) return v;
        shift += 7U;
        if (shift >= 64U) throw std::runtime_error("HMVR1: varint shift overflow");
    }
    throw std::runtime_error("HMVR1: truncated varint");
}

std::uint64_t zigzag_encode(std::int64_t v) noexcept {
    return (static_cast<std::uint64_t>(v) << 1U) ^ static_cast<std::uint64_t>(v >> 63);
}

std::int64_t zigzag_decode(std::uint64_t u) noexcept {
    return static_cast<std::int64_t>((u >> 1U) ^ (~(u & 1ULL) + 1ULL));
}

// ---------------------------------------------------------------------------
// SA-IS: O(N) Induced Suffix Sorting (Nong, Zhang & Chan 2009)
// ---------------------------------------------------------------------------

void get_buckets(
    std::span<const std::int32_t> T,
    std::int32_t K,
    std::vector<std::int32_t>& bucket_start,
    std::vector<std::int32_t>& bucket_end
) {
    bucket_start.assign(static_cast<std::size_t>(K), 0);
    bucket_end.assign(static_cast<std::size_t>(K), 0);
    for (const std::int32_t c : T) {
        ++bucket_end[static_cast<std::size_t>(c)];
    }
    std::int32_t sum = 0;
    for (std::int32_t c = 0; c < K; ++c) {
        bucket_start[static_cast<std::size_t>(c)] = sum;
        sum += bucket_end[static_cast<std::size_t>(c)];
        bucket_end[static_cast<std::size_t>(c)] = sum;
    }
}

void induce_sort(
    std::vector<std::int32_t>& SA,
    std::span<const std::int32_t> T,
    const std::vector<std::uint8_t>& is_S,
    const std::vector<std::int32_t>& bucket_start,
    const std::vector<std::int32_t>& bucket_end,
    std::vector<std::int32_t>& bkt
) {
    const std::int32_t n = static_cast<std::int32_t>(T.size());
    // 1. Induce L-type suffixes from left to right.
    bkt = bucket_start;
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t j = SA[static_cast<std::size_t>(i)] - 1;
        if (j >= 0 && !is_S[static_cast<std::size_t>(j)]) {
            const std::int32_t c = T[static_cast<std::size_t>(j)];
            SA[static_cast<std::size_t>(bkt[static_cast<std::size_t>(c)]++)] = j;
        }
    }
    // 2. Induce S-type suffixes from right to left.
    bkt = bucket_end;
    for (std::int32_t i = n - 1; i >= 0; --i) {
        const std::int32_t j = SA[static_cast<std::size_t>(i)] - 1;
        if (j >= 0 && is_S[static_cast<std::size_t>(j)]) {
            const std::int32_t c = T[static_cast<std::size_t>(j)];
            SA[static_cast<std::size_t>(--bkt[static_cast<std::size_t>(c)])] = j;
        }
    }
}

// Generic interval struct for a-balancing both M_LF and M_Phi.
struct BalanceInterval {
    std::uint32_t start = 0;
    std::uint32_t len = 0;
    std::uint32_t pi = 0;
    std::uint16_t sym = 0;
    std::int32_t orig_index = -1; // >= 0 for original unsplit head, -1 for split continuation
};

// Enforces Nishimoto & Tabei (2021) / Bertram et al. (2024) a-balancing invariant (a = 8):
// Every interval's output range [pi, pi + len - 1] spans across fewer than a = 8 input intervals,
// so every Move step takes at most a - 1 = 7 pointer increments (<= 8 loop checks) in the worst case.
void balance_intervals(std::vector<BalanceInterval>& intervals, std::uint32_t n) {
    if (intervals.empty()) return;
    constexpr std::size_t kStep = kBalanceA - 2; // 6: cuts off 6 boundaries per split, guaranteeing r' <= r * a / (a - 1)
    std::vector<std::uint32_t> starts;
    for (;;) {
        const std::size_t m = intervals.size();
        starts.resize(m + 1);
        for (std::size_t i = 0; i < m; ++i) starts[i] = intervals[i].start;
        starts[m] = n;

        auto find_interval = [&](std::uint32_t pos) -> std::size_t {
            auto it = std::upper_bound(starts.begin(), starts.begin() + static_cast<std::ptrdiff_t>(m), pos);
            return static_cast<std::size_t>((it - starts.begin()) - 1);
        };

        bool any_split = false;
        std::vector<BalanceInterval> next;
        next.reserve(m + m / 8 + 4);
        for (std::size_t i = 0; i < m; ++i) {
            BalanceInterval cur = intervals[i];
            std::size_t d = find_interval(cur.pi);
            const std::size_t e = find_interval(cur.pi + cur.len - 1);
            if (e - d >= kBalanceA) {
                any_split = true;
                while (e - d >= kBalanceA) {
                    const std::uint32_t split_target = starts[d + kStep];
                    const std::uint32_t delta = split_target - cur.pi;
                    next.push_back(BalanceInterval{cur.start, delta, cur.pi, cur.sym, cur.orig_index});
                    cur.start += delta;
                    cur.len -= delta;
                    cur.pi += delta;
                    cur.orig_index = -1;
                    d += kStep;
                }
            }
            next.push_back(cur);
        }
        intervals = std::move(next);
        if (!any_split) break;
    }
}

// Enforces Brown & Langmead (arXiv:2602.11029, Feb 2026) length-capping:
// Single-pass O(r') interval splitting capping every interval length at max_len.
// Zero binary searches and zero iterative fixpoint passes.
void cap_intervals(std::vector<BalanceInterval>& intervals, std::uint32_t max_len) {
    if (intervals.empty() || max_len == 0U) return;
    std::vector<BalanceInterval> next;
    next.reserve(intervals.size() + intervals.size() / 4U + 4U);
    for (BalanceInterval cur : intervals) {
        if (cur.len <= max_len) {
            next.push_back(cur);
            continue;
        }
        while (cur.len > max_len) {
            next.push_back(BalanceInterval{cur.start, max_len, cur.pi, cur.sym, cur.orig_index});
            cur.start += max_len;
            cur.len -= max_len;
            cur.pi += max_len;
            cur.orig_index = -1;
        }
        next.push_back(cur);
    }
    intervals = std::move(next);
}

struct BackwardResult {
    bool found = false;
    std::uint32_t b = 0;
    std::uint32_t e = 0;
    std::uint32_t sa_b = 0;
    std::uint32_t sa_e = 0;
};

std::pair<std::uint32_t, std::uint32_t> step_move_lf(
    const std::vector<MoveLfRow>& m_lf,
    std::uint32_t n,
    std::uint32_t pos,
    std::uint32_t run
) noexcept {
    (void)n;
    const auto& row = m_lf[run];
    const std::uint32_t next_pos = row.pi + (pos - row.p);
    std::uint32_t next_run = row.d;
    const std::uint32_t total_runs = static_cast<std::uint32_t>(m_lf.size());
    while (next_run + 1U < total_runs && m_lf[next_run + 1U].p <= next_pos) {
        ++next_run;
    }
    return {next_pos, next_run};
}

std::pair<std::uint32_t, std::uint32_t> step_move_phi(
    const std::vector<MovePhiRow>& m_phi,
    std::uint32_t sa_val,
    std::uint32_t phi_run
) noexcept {
    const auto& row = m_phi[phi_run];
    const std::uint32_t next_sa = row.pi + (sa_val - row.q);
    std::uint32_t next_run = row.d;
    const std::uint32_t total_runs = static_cast<std::uint32_t>(m_phi.size());
    while (next_run + 1U < total_runs && m_phi[next_run + 1U].q <= next_sa) {
        ++next_run;
    }
    return {next_sa, next_run};
}

BackwardResult backward_search(const Index& idx, std::span<const std::uint8_t> pattern) noexcept {
    if (pattern.empty() || idx.n <= 1 || idx.m_lf.empty()) return {};
    const std::uint32_t r_lf = static_cast<std::uint32_t>(idx.m_lf.size());
    const auto run_end_pos = [&](std::uint32_t r) noexcept -> std::uint32_t {
        return (r + 1U < r_lf ? idx.m_lf[r + 1U].p : idx.n) - 1U;
    };

    // Last byte of pattern: initialize SA interval [b, e] and endpoint SA values via Toehold Lemma.
    const std::uint16_t c_last = static_cast<std::uint16_t>(pattern.back()) + 2U;
    const auto& last_runs = idx.char_runs[c_last];
    if (last_runs.empty()) return {};

    const std::uint32_t r_b0 = last_runs.front();
    const std::uint32_t r_e0 = last_runs.back();
    const std::uint32_t b0 = idx.m_lf[r_b0].p;
    const std::uint32_t e0 = run_end_pos(r_e0);

    auto [b, r_b] = step_move_lf(idx.m_lf, idx.n, b0, r_b0);
    auto [e, r_e] = step_move_lf(idx.m_lf, idx.n, e0, r_e0);
    std::uint32_t sa_b = idx.sa_start[r_b0] - 1U;
    std::uint32_t sa_e = idx.sa_end[r_e0] - 1U;

    for (std::size_t k = pattern.size() - 1; k-- > 0;) {
        const std::uint16_t c = static_cast<std::uint16_t>(pattern[k]) + 2U;
        const auto& runs = idx.char_runs[c];
        if (runs.empty()) return {};

        std::uint32_t b_prime = 0;
        std::uint32_t r_b_prime = 0;
        std::uint32_t next_sa_b = 0;
        if (idx.m_lf[r_b].l == c) {
            b_prime = b;
            r_b_prime = r_b;
            next_sa_b = sa_b - 1U;
        } else {
            const auto it = std::upper_bound(runs.begin(), runs.end(), r_b);
            if (it == runs.end() || *it > r_e) return {};
            r_b_prime = *it;
            b_prime = idx.m_lf[r_b_prime].p;
            next_sa_b = idx.sa_start[r_b_prime] - 1U;
        }

        std::uint32_t e_prime = 0;
        std::uint32_t r_e_prime = 0;
        std::uint32_t next_sa_e = 0;
        if (idx.m_lf[r_e].l == c) {
            e_prime = e;
            r_e_prime = r_e;
            next_sa_e = sa_e - 1U;
        } else {
            auto it = std::lower_bound(runs.begin(), runs.end(), r_e);
            if (it == runs.begin()) return {};
            r_e_prime = *(--it);
            if (r_e_prime < r_b_prime) return {};
            e_prime = run_end_pos(r_e_prime);
            next_sa_e = idx.sa_end[r_e_prime] - 1U;
        }

        std::tie(b, r_b) = step_move_lf(idx.m_lf, idx.n, b_prime, r_b_prime);
        std::tie(e, r_e) = step_move_lf(idx.m_lf, idx.n, e_prime, r_e_prime);
        sa_b = next_sa_b;
        sa_e = next_sa_e;
    }

    return BackwardResult{true, b, e, sa_b, sa_e};
}

} // namespace

std::vector<std::int32_t> sais_suffix_array(std::span<const std::int32_t> T, std::int32_t alphabet_size) {
    const std::int32_t n = static_cast<std::int32_t>(T.size());
    if (n == 0) return {};
    if (n == 1) return {0};

    std::vector<std::uint8_t> is_S(static_cast<std::size_t>(n), 0);
    is_S[static_cast<std::size_t>(n - 1)] = 1;
    for (std::int32_t i = n - 2; i >= 0; --i) {
        const std::int32_t ti = T[static_cast<std::size_t>(i)];
        const std::int32_t ti1 = T[static_cast<std::size_t>(i + 1)];
        if (ti < ti1) is_S[static_cast<std::size_t>(i)] = 1;
        else if (ti > ti1) is_S[static_cast<std::size_t>(i)] = 0;
        else is_S[static_cast<std::size_t>(i)] = is_S[static_cast<std::size_t>(i + 1)];
    }
    const auto is_LMS = [&](std::int32_t i) noexcept -> bool {
        return i > 0 && is_S[static_cast<std::size_t>(i)] != 0 && is_S[static_cast<std::size_t>(i - 1)] == 0;
    };

    std::vector<std::int32_t> bucket_start, bucket_end, bkt;
    get_buckets(T, alphabet_size, bucket_start, bucket_end);

    std::vector<std::int32_t> lms_pos;
    lms_pos.reserve(static_cast<std::size_t>(n / 2 + 1));
    for (std::int32_t i = 1; i < n; ++i) {
        if (is_LMS(i)) lms_pos.push_back(i);
    }
    const std::int32_t m = static_cast<std::int32_t>(lms_pos.size());

    std::vector<std::int32_t> SA(static_cast<std::size_t>(n), -1);
    bkt = bucket_end;
    for (std::int32_t i = 0; i < m; ++i) {
        const std::int32_t pos = lms_pos[static_cast<std::size_t>(i)];
        const std::int32_t c = T[static_cast<std::size_t>(pos)];
        SA[static_cast<std::size_t>(--bkt[static_cast<std::size_t>(c)])] = pos;
    }
    induce_sort(SA, T, is_S, bucket_start, bucket_end, bkt);

    std::vector<std::int32_t> sorted_lms;
    sorted_lms.reserve(static_cast<std::size_t>(m));
    for (std::int32_t i = 0; i < n; ++i) {
        if (is_LMS(SA[static_cast<std::size_t>(i)])) {
            sorted_lms.push_back(SA[static_cast<std::size_t>(i)]);
        }
    }

    // Name each sorted LMS substring. Use SA[n/2..n-1] or a dedicated array for LMS names.
    std::vector<std::int32_t> lms_names(static_cast<std::size_t>(n), -1);
    std::int32_t current_name = 0;
    lms_names[static_cast<std::size_t>(sorted_lms[0])] = 0;
    for (std::int32_t k = 1; k < m; ++k) {
        const std::int32_t p = sorted_lms[static_cast<std::size_t>(k - 1)];
        const std::int32_t q = sorted_lms[static_cast<std::size_t>(k)];
        bool equal = true;
        for (std::int32_t d = 0;; ++d) {
            if (T[static_cast<std::size_t>(p + d)] != T[static_cast<std::size_t>(q + d)] ||
                is_S[static_cast<std::size_t>(p + d)] != is_S[static_cast<std::size_t>(q + d)]) {
                equal = false;
                break;
            }
            if (d > 0 && (is_LMS(p + d) || is_LMS(q + d))) {
                equal = is_LMS(p + d) && is_LMS(q + d);
                break;
            }
        }
        if (!equal) ++current_name;
        lms_names[static_cast<std::size_t>(q)] = current_name;
    }

    std::vector<std::int32_t> T1(static_cast<std::size_t>(m));
    for (std::int32_t i = 0; i < m; ++i) {
        T1[static_cast<std::size_t>(i)] = lms_names[static_cast<std::size_t>(lms_pos[static_cast<std::size_t>(i)])];
    }

    std::vector<std::int32_t> SA1;
    if (current_name + 1 < m) {
        SA1 = sais_suffix_array(T1, current_name + 1);
    } else {
        SA1.resize(static_cast<std::size_t>(m));
        for (std::int32_t i = 0; i < m; ++i) {
            SA1[static_cast<std::size_t>(T1[static_cast<std::size_t>(i)])] = i;
        }
    }

    SA.assign(static_cast<std::size_t>(n), -1);
    bkt = bucket_end;
    for (std::int32_t i = m - 1; i >= 0; --i) {
        const std::int32_t pos = lms_pos[static_cast<std::size_t>(SA1[static_cast<std::size_t>(i)])];
        const std::int32_t c = T[static_cast<std::size_t>(pos)];
        SA[static_cast<std::size_t>(--bkt[static_cast<std::size_t>(c)])] = pos;
    }
    induce_sort(SA, T, is_S, bucket_start, bucket_end, bkt);
    return SA;
}

Index build_index(std::span<const DocInput> docs, BuildMode mode) {
    std::uint64_t total_len = 0;
    std::uint64_t total_raw = 0;
    for (const auto& doc : docs) {
        total_raw += doc.bytes.size();
        if (!doc.bytes.empty()) {
            total_len += doc.bytes.size() + 1ULL; // +1 for separator/sentinel
        }
    }
    if (total_len == 0) total_len = 1; // single EOF sentinel 0
    if (total_len > kMaxTextBytes) {
        throw std::runtime_error("HMVR1: concatenated corpus exceeds 256 MiB maximum");
    }

    Index idx;
    idx.n = static_cast<std::uint32_t>(total_len);
    idx.raw_bytes = static_cast<std::uint32_t>(total_raw);
    idx.files.reserve(docs.size());

    std::vector<std::int32_t> T;
    T.reserve(static_cast<std::size_t>(total_len));
    for (const auto& doc : docs) {
        const std::uint32_t start = static_cast<std::uint32_t>(T.size());
        const std::uint32_t len = static_cast<std::uint32_t>(doc.bytes.size());
        idx.files.push_back(FileSpan{doc.file_index, start, len});
        if (!doc.bytes.empty()) {
            for (const std::uint8_t b : doc.bytes) {
                T.push_back(static_cast<std::int32_t>(b) + 2);
            }
            T.push_back(1); // inter-file separator sentinel
        }
    }
    if (T.empty()) {
        T.push_back(0);
    } else {
        T.back() = 0; // unique EOF sentinel at T[n-1]
    }

    const auto SA = sais_suffix_array(T, static_cast<std::int32_t>(kAlphabetSize));
    const std::uint32_t n = idx.n;

    // Compute BWT runs and character frequencies.
    idx.C.fill(0);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint16_t c = static_cast<std::uint16_t>(T[static_cast<std::size_t>(i)]);
        ++idx.C[c + 1U];
    }
    for (std::size_t c = 1; c <= kAlphabetSize; ++c) {
        idx.C[c] += idx.C[c - 1];
    }

    std::array<std::uint32_t, kAlphabetSize> lf_cursor = {};
    for (std::size_t c = 0; c < kAlphabetSize; ++c) lf_cursor[c] = idx.C[c];

    std::vector<BalanceInterval> lf_intervals;
    std::uint32_t run_start = 0;
    std::uint16_t prev_bwt = static_cast<std::uint16_t>(
        T[static_cast<std::size_t>((static_cast<std::uint32_t>(SA[0]) + n - 1U) % n)]);
    for (std::uint32_t i = 1; i <= n; ++i) {
        const std::uint16_t cur_bwt = (i < n)
            ? static_cast<std::uint16_t>(T[static_cast<std::size_t>((static_cast<std::uint32_t>(SA[i]) + n - 1U) % n)])
            : static_cast<std::uint16_t>(0xffffU);
        if (i == n || cur_bwt != prev_bwt) {
            const std::uint32_t len = i - run_start;
            const std::uint32_t pi = lf_cursor[prev_bwt];
            lf_cursor[prev_bwt] += len;
            lf_intervals.push_back(BalanceInterval{
                run_start, len, pi, prev_bwt, static_cast<std::int32_t>(lf_intervals.size())
            });
            run_start = i;
            prev_bwt = cur_bwt;
        }
    }
    idx.r_raw = static_cast<std::uint32_t>(lf_intervals.size());

    // 1. Cap or a-balance M_LF.
    if (mode == BuildMode::LengthCapped) {
        const std::uint32_t cap = compute_length_cap(n, idx.r_raw);
        idx.length_capped = true;
        idx.length_cap = cap;
        cap_intervals(lf_intervals, cap);
    } else {
        idx.length_capped = false;
        idx.length_cap = 0U;
        balance_intervals(lf_intervals, n);
    }
    const std::uint32_t r_lf = static_cast<std::uint32_t>(lf_intervals.size());

    idx.m_lf.resize(r_lf);
    idx.sa_start.resize(r_lf);
    idx.sa_end.resize(r_lf);
    for (auto& v : idx.char_runs) v.clear();

    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const auto& iv = lf_intervals[i];
        idx.m_lf[i] = MoveLfRow{iv.start, iv.pi, 0, iv.sym};
        idx.sa_start[i] = static_cast<std::uint32_t>(SA[iv.start]);
        idx.sa_end[i] = static_cast<std::uint32_t>(SA[iv.start + iv.len - 1U]);
        idx.char_runs[iv.sym].push_back(i);
    }

    // Populate d[i] for M_LF in O(r') linear time via monotonic char_runs sweep.
    std::uint32_t d_ptr = 0;
    for (std::size_t c = 0; c < kAlphabetSize; ++c) {
        for (const std::uint32_t run_idx : idx.char_runs[c]) {
            const std::uint32_t target = idx.m_lf[run_idx].pi;
            while (d_ptr + 1U < r_lf && idx.m_lf[d_ptr + 1U].p <= target) {
                ++d_ptr;
            }
            idx.m_lf[run_idx].d = d_ptr;
        }
    }

    // 2. Construct and a-balance M_Phi from (sa_start[k], sa_end[(k - 1) mod r']).
    std::vector<std::uint32_t> order(r_lf);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return idx.sa_start[a] < idx.sa_start[b];
    });

    idx.head_rank.resize(r_lf);
    std::vector<BalanceInterval> phi_intervals;
    phi_intervals.reserve(r_lf);
    for (std::uint32_t h = 0; h < r_lf; ++h) {
        const std::uint32_t k = order[h];
        idx.head_rank[k] = h;
        const std::uint32_t q_start = idx.sa_start[k];
        const std::uint32_t q_end = (h + 1U < r_lf) ? idx.sa_start[order[h + 1U]] : n;
        const std::uint32_t prev_k = (k == 0) ? (r_lf - 1U) : (k - 1U);
        const std::uint32_t pi_phi = idx.sa_end[prev_k];
        phi_intervals.push_back(BalanceInterval{
            q_start, q_end - q_start, pi_phi, 0, static_cast<std::int32_t>(k)
        });
    }

    if (mode == BuildMode::LengthCapped) {
        cap_intervals(phi_intervals, idx.length_cap);
    } else {
        balance_intervals(phi_intervals, n);
    }
    const std::uint32_t r_phi = static_cast<std::uint32_t>(phi_intervals.size());
    idx.m_phi.resize(r_phi);
    idx.phi_is_split.resize(r_phi);
    std::vector<std::uint32_t> q_starts(r_phi);
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        idx.m_phi[j] = MovePhiRow{phi_intervals[j].start, phi_intervals[j].pi, 0};
        idx.phi_is_split[j] = (phi_intervals[j].orig_index < 0) ? 1U : 0U;
        q_starts[j] = phi_intervals[j].start;
    }
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        if (idx.phi_is_split[j] != 0 && j > 0) {
            std::uint32_t d = idx.m_phi[j - 1U].d;
            while (d + 1U < r_phi && q_starts[d + 1U] <= idx.m_phi[j].pi) ++d;
            idx.m_phi[j].d = d;
        } else {
            auto it = std::upper_bound(q_starts.begin(), q_starts.end(), idx.m_phi[j].pi);
            idx.m_phi[j].d = static_cast<std::uint32_t>((it - q_starts.begin()) - 1);
        }
    }

    return idx;
}

std::uint64_t Index::count(std::span<const std::uint8_t> pattern) const {
    const auto res = backward_search(*this, pattern);
    if (!res.found) return 0;
    return static_cast<std::uint64_t>(res.e - res.b) + 1ULL;
}

std::vector<Hit> Index::locate(std::span<const std::uint8_t> pattern, std::size_t max_hits) const {
    const auto res = backward_search(*this, pattern);
    if (!res.found) return {};

    const std::size_t occ = static_cast<std::size_t>(res.e - res.b) + 1U;
    std::vector<std::uint32_t> global_offsets(occ);

    std::uint32_t s = res.sa_e;
    auto it_phi = std::upper_bound(
        m_phi.begin(), m_phi.end(), s,
        [](std::uint32_t val, const MovePhiRow& row) { return val < row.q; }
    );
    std::uint32_t phi_run = static_cast<std::uint32_t>((it_phi - m_phi.begin()) - 1);

    global_offsets[0] = s;
    for (std::size_t step = 1; step < occ; ++step) {
        std::tie(s, phi_run) = step_move_phi(m_phi, s, phi_run);
        global_offsets[step] = s;
    }

    const std::size_t take = (max_hits == 0 || max_hits >= occ) ? occ : max_hits;
    if (take < occ) {
        std::partial_sort(
            global_offsets.begin(),
            global_offsets.begin() + static_cast<std::ptrdiff_t>(take),
            global_offsets.end()
        );
    } else {
        std::sort(global_offsets.begin(), global_offsets.end());
    }

    std::vector<Hit> hits;
    hits.reserve(take);
    for (std::size_t i = 0; i < take; ++i) {
        const std::uint32_t pos = global_offsets[i];
        auto it_file = std::upper_bound(
            files.begin(), files.end(), pos,
            [](std::uint32_t val, const FileSpan& span) { return val < span.start_offset; }
        );
        if (it_file == files.begin()) {
            throw std::runtime_error("HMVR1: locate position precedes first file span");
        }
        --it_file;
        if (pos < it_file->start_offset || pos - it_file->start_offset >= it_file->byte_length) {
            throw std::runtime_error("HMVR1: locate position falls outside file span");
        }
        hits.push_back(Hit{it_file->file_index, pos - it_file->start_offset});
    }
    return hits;
}

void Index::verify_invariants() const {
    if (n == 0 || m_lf.empty() || m_phi.empty()) {
        throw std::runtime_error("HMVR1 invariant failure: empty index structures");
    }
    if (m_lf.front().p != 0 || m_phi.front().q != 0) {
        throw std::runtime_error("HMVR1 invariant failure: Move tables must start at 0");
    }
    if (sa_start.size() != m_lf.size() || sa_end.size() != m_lf.size()) {
        throw std::runtime_error("HMVR1 invariant failure: SA boundary sample size mismatch");
    }
    const std::uint32_t cap = length_capped
        ? (length_cap > 0U ? length_cap : compute_length_cap(n, r_raw))
        : 0U;

    if (length_capped) {
        const std::uint64_t max_allowed_r_lf =
            static_cast<std::uint64_t>(r_raw) + static_cast<std::uint64_t>(n / cap) + 2ULL;
        if (static_cast<std::uint64_t>(m_lf.size()) > max_allowed_r_lf) {
            throw std::runtime_error("HMVR1 invariant failure: r' exceeds length-capping bound");
        }
    } else {
        // Check r' <= r * a / (a - 1) + 2 and worst-case step count < a for M_LF.
        const std::uint64_t max_allowed_r_lf =
            (static_cast<std::uint64_t>(r_raw) * kBalanceA) / (kBalanceA - 1U) + 2ULL;
        if (static_cast<std::uint64_t>(m_lf.size()) > max_allowed_r_lf) {
            throw std::runtime_error("HMVR1 invariant failure: r' exceeds a-balancing bound");
        }
    }

    for (std::size_t i = 0; i < m_lf.size(); ++i) {
        const std::uint32_t next_p = (i + 1 < m_lf.size()) ? m_lf[i + 1].p : n;
        if (m_lf[i].p >= next_p) throw std::runtime_error("HMVR1 invariant failure: non-monotonic M_LF.p");
        const std::uint32_t len = next_p - m_lf[i].p;
        if (m_lf[i].pi > n - len) throw std::runtime_error("HMVR1 invariant failure: M_LF.pi out of bounds");
        if (m_lf[i].d >= m_lf.size() || m_lf[m_lf[i].d].p > m_lf[i].pi) {
            throw std::runtime_error("HMVR1 invariant failure: invalid M_LF.d");
        }
        if (m_lf[i].d + 1 < m_lf.size() && m_lf[m_lf[i].d + 1].p <= m_lf[i].pi) {
            throw std::runtime_error("HMVR1 invariant failure: M_LF.d is not exact interval containing pi");
        }
        if (length_capped) {
            if (len > cap) {
                throw std::runtime_error("HMVR1 invariant failure: M_LF interval exceeds length cap");
            }
        } else {
            // Check end of output interval takes < a steps.
            std::uint32_t end_run = m_lf[i].d;
            std::uint32_t steps = 0;
            const std::uint32_t end_pos = m_lf[i].pi + len - 1U;
            while (end_run + 1U < m_lf.size() && m_lf[end_run + 1U].p <= end_pos) {
                ++end_run;
                ++steps;
                if (steps >= kBalanceA) {
                    throw std::runtime_error("HMVR1 invariant failure: M_LF step count >= a");
                }
            }
        }
    }
    for (std::size_t j = 0; j < m_phi.size(); ++j) {
        const std::uint32_t next_q = (j + 1 < m_phi.size()) ? m_phi[j + 1].q : n;
        if (m_phi[j].q >= next_q) throw std::runtime_error("HMVR1 invariant failure: non-monotonic M_Phi.q");
        const std::uint32_t len = next_q - m_phi[j].q;
        if (m_phi[j].pi > n - len) throw std::runtime_error("HMVR1 invariant failure: M_Phi.pi out of bounds");
        if (m_phi[j].d >= m_phi.size() || m_phi[m_phi[j].d].q > m_phi[j].pi) {
            throw std::runtime_error("HMVR1 invariant failure: invalid M_Phi.d");
        }
        if (m_phi[j].d + 1 < m_phi.size() && m_phi[m_phi[j].d + 1].q <= m_phi[j].pi) {
            throw std::runtime_error("HMVR1 invariant failure: M_Phi.d is not exact interval containing pi");
        }
        if (length_capped) {
            if (len > cap) {
                throw std::runtime_error("HMVR1 invariant failure: M_Phi interval exceeds length cap");
            }
        } else {
            std::uint32_t end_run = m_phi[j].d;
            std::uint32_t steps = 0;
            const std::uint32_t end_pos = m_phi[j].pi + len - 1U;
            while (end_run + 1U < m_phi.size() && m_phi[end_run + 1U].q <= end_pos) {
                ++end_run;
                ++steps;
                if (steps >= kBalanceA) {
                    throw std::runtime_error("HMVR1 invariant failure: M_Phi step count >= a");
                }
            }
        }
    }
}

std::vector<std::uint8_t> encode_section(const Index& idx) {
    idx.verify_invariants();
    const std::uint32_t r_lf = static_cast<std::uint32_t>(idx.m_lf.size());
    const std::uint32_t r_phi = static_cast<std::uint32_t>(idx.m_phi.size());
    const std::uint32_t num_files = static_cast<std::uint32_t>(idx.files.size());

    std::vector<std::uint8_t> inner;
    inner.reserve(static_cast<std::size_t>(r_lf) * 7U + static_cast<std::size_t>( num_files) * 6U + 64U);

    // 1. FileSpan table: (file_index_delta, byte_length)
    std::uint32_t prev_file_idx = 0;
    for (std::uint32_t f = 0; f < num_files; ++f) {
        if (f > 0 && idx.files[f].file_index < prev_file_idx) {
            throw std::runtime_error("HMVR1 encode: FileSpan file_index must be non-decreasing");
        }
        const std::uint32_t delta_idx = (f == 0) ? idx.files[f].file_index : (idx.files[f].file_index - prev_file_idx);
        append_varint(inner, delta_idx);
        append_varint(inner, idx.files[f].byte_length);
        prev_file_idx = idx.files[f].file_index;
    }

    // 2. M_LF run lengths (len - 1 as varint)
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint32_t next_p = (i + 1U < r_lf) ? idx.m_lf[i + 1U].p : idx.n;
        const std::uint32_t len = next_p - idx.m_lf[i].p;
        append_varint(inner, len - 1U);
    }

    // 3. M_LF characters: 1 byte per run (for l >= 2: l - 2; for l < 2: 0), plus sentinel run list
    std::vector<std::pair<std::uint32_t, std::uint8_t>> sentinels;
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint16_t l = idx.m_lf[i].l;
        if (l < 2U) {
            inner.push_back(0U);
            sentinels.emplace_back(i, static_cast<std::uint8_t>(l));
        } else {
            inner.push_back(static_cast<std::uint8_t>(l - 2U));
        }
    }
    append_varint(inner, sentinels.size());
    std::uint32_t prev_sent_run = 0;
    for (std::size_t s = 0; s < sentinels.size(); ++s) {
        const std::uint32_t delta_run = (s == 0) ? sentinels[s].first : (sentinels[s].first - prev_sent_run);
        append_varint(inner, (static_cast<std::uint64_t>(delta_run) << 1U) | sentinels[s].second);
        prev_sent_run = sentinels[s].first;
    }

    // 4. M_Phi interval lengths (len - 1 as varint)
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        const std::uint32_t next_q = (j + 1U < r_phi) ? idx.m_phi[j + 1U].q : idx.n;
        const std::uint32_t len = next_q - idx.m_phi[j].q;
        append_varint(inner, len - 1U);
    }

    // 5. phi_is_split packed bitvector (ceil(r_phi / 8) bytes)
    const std::size_t split_bytes = (static_cast<std::size_t>(r_phi) + 7U) / 8U;
    for (std::size_t b = 0; b < split_bytes; ++b) {
        std::uint8_t mask = 0;
        for (std::size_t bit = 0; bit < 8U; ++bit) {
            const std::size_t j = b * 8U + bit;
            if (j < r_phi && idx.phi_is_split[j] != 0) {
                mask |= static_cast<std::uint8_t>(1U << bit);
            }
        }
        inner.push_back(mask);
    }

    // 6. head_rank[0..r'-1] (zig-zag delta coded)
    std::int64_t prev_rank = 0;
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::int64_t cur_rank = static_cast<std::int64_t>(idx.head_rank[i]);
        append_varint(inner, zigzag_encode(cur_rank - prev_rank));
        prev_rank = cur_rank;
    }

    // 7. sa_end[i] - sa_start[i] ONLY for runs with len > 1 (when len == 1, sa_end[i] == sa_start[i])
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint32_t next_p = (i + 1U < r_lf) ? idx.m_lf[i + 1U].p : idx.n;
        const std::uint32_t len = next_p - idx.m_lf[i].p;
        if (len > 1U) {
            const std::int64_t diff = static_cast<std::int64_t>(idx.sa_end[i]) - static_cast<std::int64_t>(idx.sa_start[i]);
            append_varint(inner, zigzag_encode(diff));
        }
    }

    halo::zstd::EncodeOptions zopt;
    zopt.level = 19;
    zopt.checksum = true;
    const auto compressed = halo::zstd::compress(inner, zopt);

    std::vector<std::uint8_t> out;
    out.reserve(44U + compressed.size());
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    append_u32_le(out, kVersion);
    const std::uint32_t flags = idx.length_capped ? 3U : 1U; // bit 0 = zstd compressed, bit 1 = length_capped
    append_u32_le(out, flags);
    append_u32_le(out, idx.n);
    append_u32_le(out, idx.raw_bytes);
    append_u32_le(out, idx.r_raw);
    append_u32_le(out, r_lf);
    append_u32_le(out, r_phi);
    append_u32_le(out, num_files);
    append_u32_le(out, static_cast<std::uint32_t>(inner.size()));
    out.insert(out.end(), compressed.begin(), compressed.end());
    return out;
}

Index decode_section(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 44U) {
        throw std::runtime_error("HMVR1: section too short (< 44 bytes)");
    }
    if (std::string_view(reinterpret_cast<const char*>(bytes.data()), 8) != kMagic) {
        throw std::runtime_error("HMVR1: invalid magic");
    }
    std::size_t hpos = 8;
    const std::uint32_t version = read_u32_le(bytes, hpos);
    if (version != kVersion) {
        throw std::runtime_error("HMVR1: unsupported version " + std::to_string(version));
    }
    const std::uint32_t flags = read_u32_le(bytes, hpos);
    if (flags > 3U) {
        throw std::runtime_error("HMVR1: unsupported flags");
    }
    const std::uint32_t n = read_u32_le(bytes, hpos);
    const std::uint32_t raw_bytes = read_u32_le(bytes, hpos);
    const std::uint32_t r_raw = read_u32_le(bytes, hpos);
    const std::uint32_t r_lf = read_u32_le(bytes, hpos);
    const std::uint32_t r_phi = read_u32_le(bytes, hpos);
    const std::uint32_t num_files = read_u32_le(bytes, hpos);
    const std::uint32_t uncompressed_size = read_u32_le(bytes, hpos);

    if (n == 0 || n > kMaxTextBytes) {
        throw std::runtime_error("HMVR1: invalid text length n");
    }
    if (raw_bytes > n) {
        throw std::runtime_error("HMVR1: raw_bytes exceeds n");
    }
    if (r_raw == 0 || r_raw > r_lf || r_lf > r_phi || r_phi > n) {
        throw std::runtime_error("HMVR1: invalid run counts (r_raw, r_lf, r_phi)");
    }
    if (num_files > kMaxTextBytes) {
        throw std::runtime_error("HMVR1: excessive num_files");
    }
    constexpr std::uint32_t kMaxPayloadBytes = 256U << 20;
    if (uncompressed_size == 0 || uncompressed_size > kMaxPayloadBytes) {
        throw std::runtime_error("HMVR1: invalid uncompressed payload size");
    }

    const auto payload_span = bytes.subspan(44);
    std::vector<std::uint8_t> inner_buf;
    std::span<const std::uint8_t> inner;
    if ((flags & 1U) != 0) {
        const auto declared = halo::zstd::frame_content_size(payload_span);
        if (declared == halo::zstd::invalid_size ||
            (declared != halo::zstd::unknown_size && declared != uncompressed_size)) {
            throw std::runtime_error("HMVR1: zstd frame size mismatch");
        }
        halo::zstd::DecodeOptions dopt;
        dopt.max_output = uncompressed_size;
        dopt.max_window = std::max<std::size_t>(uncompressed_size, 1U << 20);
        inner_buf = halo::zstd::decompress(payload_span, dopt);
        if (inner_buf.size() != uncompressed_size) {
            throw std::runtime_error("HMVR1: decompressed payload size mismatch");
        }
        inner = inner_buf;
    } else {
        if (payload_span.size() != uncompressed_size) {
            throw std::runtime_error("HMVR1: raw payload size mismatch");
        }
        inner = payload_span;
    }

    Index idx;
    idx.n = n;
    idx.raw_bytes = raw_bytes;
    idx.r_raw = r_raw;
    idx.length_capped = (flags & 2U) != 0U;
    idx.length_cap = idx.length_capped ? compute_length_cap(n, r_raw) : 0U;
    idx.files.resize(num_files);

    std::size_t pos = 0;

    // 1. FileSpan table
    std::uint64_t cur_file_idx = 0;
    std::uint64_t cur_offset = 0;
    std::uint64_t sum_raw = 0;
    for (std::uint32_t f = 0; f < num_files; ++f) {
        const std::uint64_t delta_idx = read_varint(inner, pos);
        const std::uint64_t byte_len = read_varint(inner, pos);
        if (f == 0) cur_file_idx = delta_idx;
        else cur_file_idx += delta_idx;
        if (cur_file_idx > UINT32_MAX || byte_len > n) {
            throw std::runtime_error("HMVR1: file span overflow");
        }
        if (cur_offset > n || (byte_len > 0 && cur_offset + byte_len + 1ULL > n)) {
            throw std::runtime_error("HMVR1: file span exceeds n");
        }
        idx.files[f] = FileSpan{
            static_cast<std::uint32_t>(cur_file_idx),
            static_cast<std::uint32_t>(cur_offset),
            static_cast<std::uint32_t>(byte_len)
        };
        sum_raw += byte_len;
        if (byte_len > 0) cur_offset += byte_len + 1ULL;
    }
    if (sum_raw != raw_bytes || (cur_offset == 0 ? 1ULL : cur_offset) != n) {
        throw std::runtime_error("HMVR1: file span total length mismatch");
    }

    // 2. M_LF run lengths
    idx.m_lf.resize(r_lf);
    std::vector<std::uint32_t> lf_lens(r_lf);
    std::uint64_t p_sum = 0;
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint64_t len_minus_1 = read_varint(inner, pos);
        if (len_minus_1 >= n || p_sum + len_minus_1 + 1ULL > n) {
            throw std::runtime_error("HMVR1: M_LF run length overflow");
        }
        const std::uint32_t len = static_cast<std::uint32_t>(len_minus_1 + 1ULL);
        idx.m_lf[i].p = static_cast<std::uint32_t>(p_sum);
        lf_lens[i] = len;
        p_sum += len;
    }
    if (p_sum != n) {
        throw std::runtime_error("HMVR1: M_LF run lengths do not sum to n");
    }

    // 3. M_LF characters + sentinels
    if (pos + r_lf > inner.size()) {
        throw std::runtime_error("HMVR1: truncated M_LF characters");
    }
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        idx.m_lf[i].l = static_cast<std::uint16_t>(inner[pos++]) + 2U;
    }
    const std::uint64_t sentinel_count = read_varint(inner, pos);
    if (sentinel_count == 0 || sentinel_count > r_lf) {
        throw std::runtime_error("HMVR1: invalid sentinel run count");
    }
    std::uint64_t sent_run = 0;
    std::uint32_t eof_total = 0;
    for (std::uint64_t s = 0; s < sentinel_count; ++s) {
        const std::uint64_t packed = read_varint(inner, pos);
        const std::uint64_t delta_run = packed >> 1U;
        const std::uint16_t sym = static_cast<std::uint16_t>(packed & 1ULL);
        if (s == 0) sent_run = delta_run;
        else {
            if (delta_run == 0) throw std::runtime_error("HMVR1: duplicate sentinel run index");
            sent_run += delta_run;
        }
        if (sent_run >= r_lf || idx.m_lf[sent_run].l != 2U) {
            throw std::runtime_error("HMVR1: invalid sentinel run position");
        }
        idx.m_lf[sent_run].l = sym;
        if (sym == 0U) eof_total += lf_lens[sent_run];
    }
    if (eof_total != 1U) {
        throw std::runtime_error("HMVR1: EOF sentinel must have total frequency 1");
    }

    // Reconstruct C, char_runs, pi, and d for M_LF in O(r') linear time.
    idx.C.fill(0);
    for (auto& v : idx.char_runs) v.clear();
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint16_t c = idx.m_lf[i].l;
        idx.C[c + 1U] += lf_lens[i];
        idx.char_runs[c].push_back(i);
    }
    for (std::size_t c = 1; c <= kAlphabetSize; ++c) {
        idx.C[c] += idx.C[c - 1];
    }
    std::array<std::uint32_t, kAlphabetSize> cursor = {};
    for (std::size_t c = 0; c < kAlphabetSize; ++c) cursor[c] = idx.C[c];
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::uint16_t c = idx.m_lf[i].l;
        idx.m_lf[i].pi = cursor[c];
        cursor[c] += lf_lens[i];
    }
    std::uint32_t d_ptr = 0;
    for (std::size_t c = 0; c < kAlphabetSize; ++c) {
        for (const std::uint32_t run_idx : idx.char_runs[c]) {
            const std::uint32_t target = idx.m_lf[run_idx].pi;
            while (d_ptr + 1U < r_lf && idx.m_lf[d_ptr + 1U].p <= target) ++d_ptr;
            idx.m_lf[run_idx].d = d_ptr;
        }
    }

    // 4. M_Phi interval lengths
    idx.m_phi.resize(r_phi);
    std::vector<std::uint32_t> phi_lens(r_phi);
    std::vector<std::uint32_t> q_starts(r_phi);
    std::uint64_t q_sum = 0;
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        const std::uint64_t len_minus_1 = read_varint(inner, pos);
        if (len_minus_1 >= n || q_sum + len_minus_1 + 1ULL > n) {
            throw std::runtime_error("HMVR1: M_Phi interval length overflow");
        }
        const std::uint32_t len = static_cast<std::uint32_t>(len_minus_1 + 1ULL);
        idx.m_phi[j].q = static_cast<std::uint32_t>(q_sum);
        q_starts[j] = static_cast<std::uint32_t>(q_sum);
        phi_lens[j] = len;
        q_sum += len;
    }
    if (q_sum != n) {
        throw std::runtime_error("HMVR1: M_Phi interval lengths do not sum to n");
    }

    // 5. phi_is_split bitvector
    const std::size_t split_bytes = (static_cast<std::size_t>(r_phi) + 7U) / 8U;
    if (pos + split_bytes > inner.size()) {
        throw std::runtime_error("HMVR1: truncated phi_is_split bitvector");
    }
    idx.phi_is_split.resize(r_phi);
    std::vector<std::uint32_t> head_phi_indices;
    head_phi_indices.reserve(r_lf);
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        const std::uint8_t bit = (inner[pos + (j / 8U)] >> (j % 8U)) & 1U;
        idx.phi_is_split[j] = bit;
        if (bit == 0U) head_phi_indices.push_back(j);
    }
    pos += split_bytes;
    if (head_phi_indices.size() != r_lf || idx.phi_is_split[0] != 0U) {
        throw std::runtime_error("HMVR1: phi_is_split unsplit count must equal r_lf");
    }

    // 6. head_rank[0..r'-1] -> reconstruct sa_start[0..r'-1]
    idx.head_rank.resize(r_lf);
    idx.sa_start.resize(r_lf);
    std::vector<std::uint32_t> inv_head_rank(r_lf, UINT32_MAX);
    std::int64_t prev_rank = 0;
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        const std::int64_t delta = zigzag_decode(read_varint(inner, pos));
        const std::int64_t cur_rank = prev_rank + delta;
        if (cur_rank < 0 || cur_rank >= static_cast<std::int64_t>(r_lf)) {
            throw std::runtime_error("HMVR1: head_rank out of range");
        }
        const std::uint32_t h = static_cast<std::uint32_t>(cur_rank);
        if (inv_head_rank[h] != UINT32_MAX) {
            throw std::runtime_error("HMVR1: duplicate head_rank");
        }
        inv_head_rank[h] = i;
        idx.head_rank[i] = h;
        idx.sa_start[i] = idx.m_phi[head_phi_indices[h]].q;
        prev_rank = cur_rank;
    }

    // 7. sa_end[0..r'-1]
    idx.sa_end.resize(r_lf);
    for (std::uint32_t i = 0; i < r_lf; ++i) {
        if (lf_lens[i] == 1U) {
            idx.sa_end[i] = idx.sa_start[i];
        } else {
            const std::int64_t diff = zigzag_decode(read_varint(inner, pos));
            const std::int64_t val = static_cast<std::int64_t>(idx.sa_start[i]) + diff;
            if (val < 0 || val >= static_cast<std::int64_t>(n)) {
                throw std::runtime_error("HMVR1: sa_end out of range");
            }
            idx.sa_end[i] = static_cast<std::uint32_t>(val);
        }
    }

    if (pos != inner.size()) {
        throw std::runtime_error("HMVR1: trailing bytes in inner payload");
    }

    // Reconstruct M_Phi.pi and M_Phi.d
    std::uint32_t h_cursor = 0;
    for (std::uint32_t j = 0; j < r_phi; ++j) {
        if (idx.phi_is_split[j] == 0U) {
            const std::uint32_t k = inv_head_rank[h_cursor++];
            const std::uint32_t prev_k = (k == 0U) ? (r_lf - 1U) : (k - 1U);
            idx.m_phi[j].pi = idx.sa_end[prev_k];
            if (idx.m_phi[j].pi > n - phi_lens[j]) {
                throw std::runtime_error("HMVR1: M_Phi.pi out of bounds");
            }
            auto it = std::upper_bound(q_starts.begin(), q_starts.end(), idx.m_phi[j].pi);
            idx.m_phi[j].d = static_cast<std::uint32_t>((it - q_starts.begin()) - 1);
        } else {
            if (idx.m_phi[j - 1U].pi > n - phi_lens[j - 1U]) {
                throw std::runtime_error("HMVR1: M_Phi split pi overflow");
            }
            idx.m_phi[j].pi = idx.m_phi[j - 1U].pi + phi_lens[j - 1U];
            if (idx.m_phi[j].pi > n - phi_lens[j]) {
                throw std::runtime_error("HMVR1: M_Phi split pi out of bounds");
            }
            std::uint32_t d = idx.m_phi[j - 1U].d;
            while (d + 1U < r_phi && q_starts[d + 1U] <= idx.m_phi[j].pi) ++d;
            idx.m_phi[j].d = d;
        }
    }

    idx.verify_invariants();
    return idx;
}

} // namespace halo::mover
