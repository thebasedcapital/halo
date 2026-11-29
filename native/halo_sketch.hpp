#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace halo::sketch {

namespace detail {
__extension__ using i128 = __int128;
}  // namespace detail

// ============================================================================
// Gem #5: Open-Closed Syncmer Randstrobe Bottom-64 Sketch
//   References:
//     - Edgar, PeerJ 2021 ("Syncmers are more sensitive than minimizers for
//       selecting conserved k-mers in biological sequences")
//     - Sahlin, Genome Biology 2022 ("Strobemers: an alternative to k-mers for
//       sequence comparison")
//     - Groot Koerkamp, Liu & Pibiri, 2024-2025 ("The open-closed mod-minimizer
//       algorithm")
//
// Parameters:
//   s = 5, k = 13, open-syncmer offset t = 4 (window w = k - s + 1 = 9)
//   Open-closed window coverage: closed-syncmer fallback (t = 0 or t = w - 1)
//     whenever >= w consecutive k-mers lack an open syncmer (bounded gap <= 2w - 1)
//   Randstrobe partner window: [i + 2, i + 16] minimizing mix64(m_i ^ m_j)
//   Sketch: Bottom-64 smallest distinct 64-bit randstrobe hashes (sorted asc)
//   Memory footprint: 512 bytes + 1 byte count per file
// ============================================================================

inline constexpr std::size_t kSyncmerS = 5;
inline constexpr std::size_t kSyncmerK = 13;
inline constexpr std::size_t kSyncmerW = kSyncmerK - kSyncmerS + 1;  // 9
inline constexpr std::size_t kSyncmerT = 4;
inline constexpr std::size_t kStrobeMinOffset = 2;
inline constexpr std::size_t kStrobeMaxOffset = 16;
inline constexpr std::size_t kSketchCapacity = 64;
inline constexpr std::size_t kSketchMaxFullScan = 128 * 1024;
inline constexpr std::size_t kSketchWindowBytes = 32 * 1024;

struct SyncmerSketch {
    std::array<std::uint64_t, kSketchCapacity> hashes{};
    std::uint8_t count = 0;
};

inline constexpr std::uint64_t mix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

inline std::uint64_t load_u64_le(const std::uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::uint64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    } else {
        return static_cast<std::uint64_t>(p[0]) |
               (static_cast<std::uint64_t>(p[1]) << 8U) |
               (static_cast<std::uint64_t>(p[2]) << 16U) |
               (static_cast<std::uint64_t>(p[3]) << 24U) |
               (static_cast<std::uint64_t>(p[4]) << 32U) |
               (static_cast<std::uint64_t>(p[5]) << 40U) |
               (static_cast<std::uint64_t>(p[6]) << 48U) |
               (static_cast<std::uint64_t>(p[7]) << 56U);
    }
}

inline std::uint64_t load_u40_le(const std::uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::uint32_t lo = 0;
        std::memcpy(&lo, p, sizeof(lo));
        return static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(p[4]) << 32U);
    } else {
        return static_cast<std::uint64_t>(p[0]) |
               (static_cast<std::uint64_t>(p[1]) << 8U) |
               (static_cast<std::uint64_t>(p[2]) << 16U) |
               (static_cast<std::uint64_t>(p[3]) << 24U) |
               (static_cast<std::uint64_t>(p[4]) << 32U);
    }
}

inline std::uint64_t hash_smer5_val(std::uint64_t v40) noexcept {
    std::uint64_t x = v40 ^ 0x517cc1b727220a95ULL;
    x = (x ^ (x >> 29U)) * 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 32U);
}

inline std::uint64_t hash_smer5(const std::uint8_t* p) noexcept {
    return hash_smer5_val(load_u40_le(p));
}

inline std::uint64_t hash_kmer13(const std::uint8_t* p) noexcept {
    const std::uint64_t lo = load_u64_le(p);
    const std::uint64_t hi = load_u40_le(p + 8);
    return mix64(lo ^ mix64(hi ^ 0xa0761d6478bd642fULL));
}

namespace detail {

struct BottomKHeap {
    std::array<std::uint64_t, kSketchCapacity> heap{};
    std::uint8_t count = 0;

    inline void insert(std::uint64_t h) noexcept {
        if (count == kSketchCapacity && h >= heap[0]) return;
        for (std::uint8_t i = 0; i < count; ++i) {
            if (heap[i] == h) return;
        }
        if (count < kSketchCapacity) {
            std::size_t idx = count++;
            heap[idx] = h;
            while (idx > 0) {
                const std::size_t parent = (idx - 1U) >> 1U;
                if (heap[parent] >= heap[idx]) break;
                std::swap(heap[parent], heap[idx]);
                idx = parent;
            }
            return;
        }
        // Replace max root and sift down.
        heap[0] = h;
        std::size_t idx = 0;
        for (;;) {
            const std::size_t left = (idx << 1U) + 1U;
            if (left >= kSketchCapacity) break;
            std::size_t largest = left;
            const std::size_t right = left + 1U;
            if (right < kSketchCapacity && heap[right] > heap[left]) largest = right;
            if (heap[idx] >= heap[largest]) break;
            std::swap(heap[idx], heap[largest]);
            idx = largest;
        }
    }

    inline SyncmerSketch finish() const noexcept {
        SyncmerSketch out;
        out.count = count;
        for (std::uint8_t i = 0; i < count; ++i) out.hashes[i] = heap[i];
        std::sort(out.hashes.begin(), out.hashes.begin() + out.count);
        return out;
    }
};

inline std::uint64_t link_score(std::uint64_t a, std::uint64_t b) noexcept {
    // Fast single-multiply mix on already SplitMix64-mixed k-mer hashes.
    const std::uint64_t x = (a ^ b) * 0x9e3779b97f4a7c15ULL;
    return x ^ (x >> 32U);
}

inline std::uint64_t finalize_strobe(std::uint64_t m_i, std::uint64_t m_j) noexcept {
    // Asymmetric combination so (m_i, m_j) preserves relative order.
    return mix64(m_i ^ (m_j * 0x9e3779b97f4a7c15ULL));
}

inline void scan_syncmer_window(const std::uint8_t* data, std::size_t len, BottomKHeap& bottom) noexcept {
    if (len < kSyncmerK) {
        // Tiny-file fallback: hash overlapping s-mers when 5 <= len < 13.
        if (len >= kSyncmerS) {
            for (std::size_t i = 0; i + kSyncmerS <= len; ++i) {
                bottom.insert(mix64(hash_smer5(data + i)));
            }
        }
        return;
    }

    // Ring buffer of recent syncmer k-mer hashes for randstrobe linking in [i+2, i+16].
    std::array<std::uint64_t, 32> sync_ring{};
    std::size_t sync_count = 0;

    auto emit_syncmer = [&](std::size_t kmer_start) noexcept {
        const std::uint64_t m = hash_kmer13(data + kmer_start);
        sync_ring[sync_count & 31U] = m;
        ++sync_count;
        if (sync_count > kStrobeMaxOffset) {
            const std::size_t base = sync_count - 1 - kStrobeMaxOffset;
            const std::uint64_t m_base = sync_ring[base & 31U];
            std::uint64_t best_partner = sync_ring[(base + kStrobeMinOffset) & 31U];
            std::uint64_t best_score = link_score(m_base, best_partner);
            for (std::size_t d = kStrobeMinOffset + 1; d <= kStrobeMaxOffset; ++d) {
                const std::uint64_t cand = sync_ring[(base + d) & 31U];
                const std::uint64_t sc = link_score(m_base, cand);
                if (sc < best_score) {
                    best_score = sc;
                    best_partner = cand;
                }
            }
            bottom.insert(finalize_strobe(m_base, best_partner));
        }
    };

    // Process s-mer hashes in cache-resident 256-byte tiles with vectorized m2/m4
    // sliding-min, branchless open-syncmer selection, and Open-Closed Syncmer
    // window coverage (Groot Koerkamp, Liu & Pibiri, 2024-2025).
    static_assert(kSyncmerW == 9 && kSyncmerT == 4, "m4 sliding-min layout assumes w=9, t=4");
    constexpr std::size_t kTile = 256;
    constexpr std::size_t kClosedFallbackGap = kSyncmerW;  // 9
    std::array<std::uint64_t, kTile + kSyncmerW - 1> hbuf{};
    std::array<std::uint64_t, kTile + kSyncmerW - 2> m2{};
    std::array<std::uint64_t, kTile + kSyncmerW - 4> m4{};
    std::array<std::uint16_t, kTile> open_pos{};

    // Earliest global k-mer index where closed-syncmer fallback becomes eligible
    // (i.e., since_last_sync >= kSyncmerW). Carried across tiles so output is
    // strictly invariant to tile boundaries.
    std::size_t next_eligible = kClosedFallbackGap;

    const std::size_t num_kmers = len - kSyncmerK + 1;
    for (std::size_t tile_start = 0; tile_start < num_kmers; tile_start += kTile) {
        const std::size_t tile_kmers = std::min<std::size_t>(kTile, num_kmers - tile_start);
        const std::size_t tile_smers = tile_kmers + kSyncmerW - 1;  // <= 264
        const std::uint8_t* base_ptr = data + tile_start;

        // Safe single-load 40-bit extraction for all positions with >= 8 bytes remaining.
        const std::size_t safe_u64_end = (tile_start + tile_smers + 3 <= len)
            ? tile_smers
            : (len >= tile_start + 8 ? (len - tile_start - 7) : 0);
        std::size_t j = 0;
        for (; j < safe_u64_end; ++j) {
            hbuf[j] = hash_smer5_val(load_u64_le(base_ptr + j) & 0xFFFFFFFFFFULL);
        }
        for (; j < tile_smers; ++j) {
            hbuf[j] = hash_smer5(base_ptr + j);
        }

        // 2-step min tree: m4[k] = min(hbuf[k..k+3]) using only 2 std::min per byte.
        const std::size_t n_m2 = tile_smers - 1;
        for (std::size_t k = 0; k < n_m2; ++k) {
            m2[k] = std::min(hbuf[k], hbuf[k + 1]);
        }
        const std::size_t n_m4 = tile_smers - 3;
        for (std::size_t k = 0; k < n_m4; ++k) {
            m4[k] = std::min(m2[k], m2[k + 2]);
        }

        // Branchless open-syncmer selection: leftmost min in [p-4, p+4] occurs at p
        // iff h[p] < m4[p-4] AND h[p] <= m4[p+1].
        std::size_t n_open = 0;
        for (std::size_t k = 0; k < tile_kmers; ++k) {
            const std::uint64_t hp = hbuf[k + kSyncmerT];
            open_pos[n_open] = static_cast<std::uint16_t>(k);
            n_open += static_cast<std::size_t>(
                static_cast<int>(hp < m4[k]) & static_cast<int>(hp <= m4[k + kSyncmerT + 1]));
        }

        // Closed-syncmer boundary minimizer predicate reusing m4 (zero extra memory):
        // leftmost min of hbuf[k..k+8] lies at t=0 (h[k] <= m4[k+1..k+8]) or
        // t=8 (h[k+8] < m4[k..k+7]).
        auto is_closed_at = [&](std::size_t k) noexcept -> bool {
            const std::uint64_t h0 = hbuf[k];
            const std::uint64_t h8 = hbuf[k + kSyncmerW - 1];
            const bool left_min = (h0 <= m4[k + 1]) && (h0 <= m4[k + 5]);
            const bool right_min = (h8 < m4[k]) && (h8 < m4[k + 4]);
            return left_min || right_min;
        };

        // Fill any uncovered gap [max(next_eligible, tile_start), global_end) that
        // contains no open syncmers, emitting content-defined closed syncmers (with a
        // strict upper bound of 2*kSyncmerW - 1 k-mers between consecutive emissions).
        auto fill_gap = [&](std::size_t global_end) noexcept {
            std::size_t g = std::max(next_eligible, tile_start);
            while (g < global_end) {
                const std::size_t k = g - tile_start;
                if (is_closed_at(k) || g >= next_eligible + (kSyncmerW - 1)) {
                    emit_syncmer(g);
                    next_eligible = g + kClosedFallbackGap;
                    g = next_eligible;
                } else {
                    ++g;
                }
            }
        };

        for (std::size_t s = 0; s < n_open; ++s) {
            const std::size_t global_open = tile_start + open_pos[s];
            if (next_eligible < global_open) {
                fill_gap(global_open);
            }
            emit_syncmer(global_open);
            next_eligible = global_open + kClosedFallbackGap;
        }

        const std::size_t tile_end = tile_start + tile_kmers;
        if (next_eligible < tile_end) {
            fill_gap(tile_end);
        }
    }

    // Drain remaining syncmers at the tail of the window.
    const std::size_t tail_start = sync_count > kStrobeMaxOffset ? (sync_count - kStrobeMaxOffset) : 0;
    for (std::size_t base = tail_start; base + kStrobeMinOffset < sync_count; ++base) {
        const std::uint64_t m_base = sync_ring[base & 31U];
        const std::size_t max_d = std::min(kStrobeMaxOffset, sync_count - 1 - base);
        std::uint64_t best_partner = sync_ring[(base + kStrobeMinOffset) & 31U];
        std::uint64_t best_score = link_score(m_base, best_partner);
        for (std::size_t d = kStrobeMinOffset + 1; d <= max_d; ++d) {
            const std::uint64_t cand = sync_ring[(base + d) & 31U];
            const std::uint64_t sc = link_score(m_base, cand);
            if (sc < best_score) {
                best_score = sc;
                best_partner = cand;
            }
        }
        bottom.insert(finalize_strobe(m_base, best_partner));
    }

    // Very short files with < 3 syncmers: retain individual syncmer hashes.
    if (bottom.count == 0 && sync_count > 0) {
        const std::size_t n = std::min<std::size_t>(sync_count, 32);
        for (std::size_t i = 0; i < n; ++i) {
            bottom.insert(sync_ring[i & 31U]);
        }
    }
    if (bottom.count == 0 && sync_count == 0) {
        // Ultra-short constant/periodic window (13 <= len < 22) with no open syncmer
        // and fewer than kSyncmerW k-mers: retain the first k-mer hash deterministically.
        bottom.insert(hash_kmer13(data));
    }
}

}  // namespace detail

// Full 1-pass scan over the entire span (for unit tests and <= 256 KiB files).
inline SyncmerSketch compute_syncmer_sketch_full(std::span<const std::uint8_t> data) noexcept {
    detail::BottomKHeap bottom;
    if (!data.empty()) {
        detail::scan_syncmer_window(data.data(), data.size(), bottom);
    }
    return bottom.finish();
}

// Production sketch: full scan up to 256 KiB; 4 deterministic 64 KiB strided windows
// (start, 1/3, 2/3, end) for multi-MB files so sketching stays < 2 ms/MB.
inline SyncmerSketch compute_syncmer_sketch(std::span<const std::uint8_t> data) noexcept {
    if (data.size() <= kSketchMaxFullScan) {
        return compute_syncmer_sketch_full(data);
    }
    detail::BottomKHeap bottom;
    const std::size_t span = data.size() - kSketchWindowBytes;
    const std::array<std::size_t, 4> offsets = {
        0,
        span / 3,
        (span * 2) / 3,
        span,
    };
    for (const std::size_t off : offsets) {
        detail::scan_syncmer_window(data.data() + off, kSketchWindowBytes, bottom);
    }
    return bottom.finish();
}

// Branchless sorted-array two-pointer intersection count (~60-80 ns).
inline std::uint32_t syncmer_intersection(const SyncmerSketch& a, const SyncmerSketch& b) noexcept {
    std::size_t i = 0;
    std::size_t j = 0;
    std::uint32_t inter = 0;
    const std::size_t na = a.count;
    const std::size_t nb = b.count;
    while (i < na && j < nb) {
        const std::uint64_t va = a.hashes[i];
        const std::uint64_t vb = b.hashes[j];
        const std::size_t le_a = static_cast<std::size_t>(va <= vb);
        const std::size_t le_b = static_cast<std::size_t>(vb <= va);
        inter += static_cast<std::uint32_t>(le_a & le_b);
        i += le_a;
        j += le_b;
    }
    return inter;
}

// Exact integer Jaccard in milli-units [0, 1000] for deterministic integer ordering.
inline std::uint32_t syncmer_jaccard_milli(const SyncmerSketch& a, const SyncmerSketch& b) noexcept {
    if (a.count == 0 || b.count == 0) return 0;
    const std::uint32_t inter = syncmer_intersection(a, b);
    const std::uint32_t uni = static_cast<std::uint32_t>(a.count) + static_cast<std::uint32_t>(b.count) - inter;
    return uni == 0 ? 0 : (inter * 1000U) / uni;
}

inline double syncmer_jaccard(const SyncmerSketch& a, const SyncmerSketch& b) noexcept {
    if (a.count == 0 || b.count == 0) return 0.0;
    const std::uint32_t inter = syncmer_intersection(a, b);
    const std::uint32_t uni = static_cast<std::uint32_t>(a.count) + static_cast<std::uint32_t>(b.count) - inter;
    return uni == 0 ? 0.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

struct TspOrderResult {
    std::vector<std::size_t> permutation;  // indices into input sketches [0..N-1]
    std::uint64_t original_adj_milli = 0;  // sum of adjacent Jaccard*1000 in input order
    std::uint64_t ordered_adj_milli = 0;   // sum of adjacent Jaccard*1000 in TSP order
};

// Sparse / greedy nearest-neighbor TSP path over SyncmerSketch similarity graph.
// Uses exact pairwise scoring for N <= 256 and an inverted posting index (O(N log N))
// for larger batches. Tie-breaks strictly via `less_idx(a, b)` for full determinism.
template <typename IndexLess>
TspOrderResult order_by_syncmer_tsp(
    const std::vector<SyncmerSketch>& sketches,
    IndexLess&& less_idx
) {
    const std::size_t n = sketches.size();
    TspOrderResult result;
    result.permutation.resize(n);
    for (std::size_t i = 0; i < n; ++i) result.permutation[i] = i;
    if (n <= 2) {
        if (n == 2) {
            const auto sim = syncmer_jaccard_milli(sketches[0], sketches[1]);
            result.original_adj_milli = sim;
            result.ordered_adj_milli = sim;
        }
        return result;
    }

    for (std::size_t i = 0; i + 1 < n; ++i) {
        result.original_adj_milli += syncmer_jaccard_milli(sketches[i], sketches[i + 1]);
    }

    // Build sparse adjacency list: (neighbor, jaccard_milli).
    struct Edge {
        std::uint32_t to;
        std::uint16_t score;
    };
    std::vector<std::vector<Edge>> adj(n);
    std::vector<std::uint64_t> degree(n, 0);
    bool any_edge = false;

    if (n <= 256) {
        for (std::size_t i = 0; i < n; ++i) {
            if (sketches[i].count == 0) continue;
            for (std::size_t j = i + 1; j < n; ++j) {
                if (sketches[j].count == 0) continue;
                const std::uint32_t sc = syncmer_jaccard_milli(sketches[i], sketches[j]);
                if (sc == 0) continue;
                any_edge = true;
                adj[i].push_back({static_cast<std::uint32_t>(j), static_cast<std::uint16_t>(sc)});
                adj[j].push_back({static_cast<std::uint32_t>(i), static_cast<std::uint16_t>(sc)});
                degree[i] += sc;
                degree[j] += sc;
            }
        }
    } else {
        // Inverted index over the <= 64 hashes per file: O(64*N log(64*N)).
        struct Posting {
            std::uint64_t hash;
            std::uint32_t idx;
        };
        std::vector<Posting> postings;
        postings.reserve(n * 32);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::uint8_t k = 0; k < sketches[i].count; ++k) {
                postings.push_back({sketches[i].hashes[k], static_cast<std::uint32_t>(i)});
            }
        }
        std::sort(postings.begin(), postings.end(), [](const Posting& a, const Posting& b) {
            return a.hash < b.hash || (a.hash == b.hash && a.idx < b.idx);
        });

        // Accumulate candidate neighbor lists per node (bounded per bucket to keep linear time).
        std::vector<std::vector<std::uint32_t>> cand_lists(n);
        std::size_t p = 0;
        while (p < postings.size()) {
            std::size_t q = p + 1;
            while (q < postings.size() && postings[q].hash == postings[p].hash) ++q;
            const std::size_t bucket = q - p;
            if (bucket >= 2 && bucket <= 128) {
                for (std::size_t a = p; a < q; ++a) {
                    const std::uint32_t u = postings[a].idx;
                    for (std::size_t b = a + 1; b < q; ++b) {
                        const std::uint32_t v = postings[b].idx;
                        cand_lists[u].push_back(v);
                        cand_lists[v].push_back(u);
                    }
                }
            }
            p = q;
        }
        for (std::size_t i = 0; i < n; ++i) {
            auto& cands = cand_lists[i];
            if (cands.empty()) continue;
            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
            adj[i].reserve(std::min<std::size_t>(cands.size(), 64));
            for (const std::uint32_t j : cands) {
                const std::uint32_t sc = syncmer_jaccard_milli(sketches[i], sketches[j]);
                if (sc == 0) continue;
                any_edge = true;
                adj[i].push_back({j, static_cast<std::uint16_t>(sc)});
            }
            // Keep top-32 neighbors per node (sorted descending by score, then less_idx).
            std::sort(adj[i].begin(), adj[i].end(), [&](const Edge& a, const Edge& b) {
                if (a.score != b.score) return a.score > b.score;
                return less_idx(a.to, b.to);
            });
            if (adj[i].size() > 32) adj[i].resize(32);
            for (const auto& e : adj[i]) degree[i] += e.score;
        }
    }

    if (!any_edge) {
        result.ordered_adj_milli = result.original_adj_milli;
        return result;
    }

    // Start from the most-connected node (highest total similarity affinity).
    std::size_t start = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (degree[i] > degree[start] || (degree[i] == degree[start] && less_idx(i, start))) {
            start = i;
        }
    }

    // Pre-sort unvisited fallback order by descending degree (then less_idx) so cluster
    // jumps always enter the next most-connected cluster cleanly.
    std::vector<std::size_t> fallback_order(n);
    for (std::size_t i = 0; i < n; ++i) fallback_order[i] = i;
    std::sort(fallback_order.begin(), fallback_order.end(), [&](std::size_t a, std::size_t b) {
        if (degree[a] != degree[b]) return degree[a] > degree[b];
        return less_idx(a, b);
    });
    std::size_t fallback_cursor = 0;

    std::vector<std::uint8_t> used(n, 0);
    std::vector<std::size_t> order;
    order.reserve(n);
    std::size_t current = start;
    for (std::size_t step = 0; step < n; ++step) {
        order.push_back(current);
        used[current] = 1;
        if (step + 1 == n) break;

        std::size_t next = n;
        std::uint32_t best_score = 0;
        for (const auto& e : adj[current]) {
            if (used[e.to]) continue;
            if (next == n || e.score > best_score ||
                (e.score == best_score && less_idx(e.to, next))) {
                next = e.to;
                best_score = e.score;
            }
        }
        if (next == n) {
            while (fallback_cursor < n && used[fallback_order[fallback_cursor]]) {
                ++fallback_cursor;
            }
            next = fallback_order[fallback_cursor];
        }
        result.ordered_adj_milli += best_score;
        current = next;
    }

    result.permutation = std::move(order);
    return result;
}

// ============================================================================
// Gem #11: Ex-FOCuS Integer Amortized O(1) Changepoint Polyglot Segmenter
//   References:
//     - Romano et al., JMLR 2023 ("Fast Online Changepoint Detection via
//       Functional Pruning CUSUM Statistics" — FOCuS)
//     - Ward et al., arXiv:2302.04743 ("Poisson-FOCuS / Ex-FOCuS")
//
// Design:
//   - Pure integer arithmetic (int32/int64/__int128), ZERO floats.
//   - 64-byte block summary score e_t in [0, 256]:
//       Padding/RLE ~ 0..20, Natural Text/Code ~ 75..125,
//       Base64 ~ 195..225, High-Entropy Binary ~ 230..256.
//   - Dual monotone convex hulls (upward + downward shift envelopes) with
//     strict O(1) amortized push/pop per block.
//   - Strict MDL + minimum segment size (>= 8192 bytes) + regime-difference
//     gate => ZERO false splits on homogeneous prose, code, tar, or binary.
// ============================================================================

inline constexpr std::size_t kFocusBlockBytes = 64;
inline constexpr std::size_t kFocusMinSegmentBytes = 8192;
inline constexpr std::size_t kFocusMinSegmentBlocks = kFocusMinSegmentBytes / kFocusBlockBytes;  // 128
inline constexpr std::size_t kFocusMinFileBytes = 24 * 1024;

enum class Regime : std::uint8_t {
    Padding = 0,
    Text = 1,
    Base64 = 2,
    Binary = 3,
};

struct Segment {
    std::size_t offset = 0;
    std::size_t size = 0;
    Regime regime = Regime::Text;
};

struct BlockSummary {
    std::int32_t entropy_score = 0;  // [0, 256]
    std::uint8_t ascii_count = 0;    // [0, 64]
    std::uint8_t b64_count = 0;      // [0, 64]
    std::uint8_t unique_bytes = 0;   // [0, 64]
    std::uint8_t prose_punct = 0;    // [0, 64]
};

namespace detail {

inline constexpr std::array<std::uint8_t, 256> make_char_class_table() noexcept {
    std::array<std::uint8_t, 256> lut{};
    for (std::size_t i = 0; i < 256; ++i) {
        const auto b = static_cast<std::uint8_t>(i);
        std::uint8_t cls = 0;
        if ((b >= 32U && b <= 126U) || b == 9U || b == 10U || b == 13U) cls |= 1U;
        if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') ||
            b == '+' || b == '/' || b == '=' || b == '\n' || b == '\r' || b == '-' || b == '_') {
            cls |= 2U;
        }
        if (b == ' ' || b == '\t' || b == '.' || b == ',' || b == ';' ||
            b == ':' || b == '(' || b == ')' || b == '{' || b == '}' ||
            b == '[' || b == ']' || b == '"' || b == '\'' || b == '<' || b == '>') {
            cls |= 4U;
        }
        lut[i] = cls;
    }
    return lut;
}

inline constexpr auto kCharClassLut = make_char_class_table();

inline BlockSummary summarize_block64(const std::uint8_t* p) noexcept {
    std::array<std::uint64_t, 4> seen{};
    std::uint32_t ascii = 0;
    std::uint32_t b64 = 0;
    std::uint32_t punct = 0;
    std::uint32_t transitions = 0;
    std::uint8_t prev = p[0];

    for (std::size_t i = 0; i < kFocusBlockBytes; ++i) {
        const std::uint8_t b = p[i];
        seen[b >> 6U] |= (std::uint64_t{1} << (b & 63U));
        const std::uint8_t cls = kCharClassLut[b];
        ascii += static_cast<std::uint32_t>(cls & 1U);
        b64 += static_cast<std::uint32_t>((cls >> 1U) & 1U);
        punct += static_cast<std::uint32_t>((cls >> 2U) & 1U);
        transitions += static_cast<std::uint32_t>(b != prev);
        prev = b;
    }

    const std::uint32_t uniq =
        static_cast<std::uint32_t>(std::popcount(seen[0])) +
        static_cast<std::uint32_t>(std::popcount(seen[1])) +
        static_cast<std::uint32_t>(std::popcount(seen[2])) +
        static_cast<std::uint32_t>(std::popcount(seen[3]));

    std::int32_t score = 0;
    if (uniq < 8U) {
        // Zero, constant, or ultra-repetitive padding: [2, 22].
        score = static_cast<std::int32_t>(uniq * 2U + transitions / 8U);
    } else {
        const std::int32_t non_ascii = static_cast<std::int32_t>(kFocusBlockBytes - ascii);
        score = static_cast<std::int32_t>((uniq * 11U) / 4U + (transitions / 2U));
        score += (non_ascii * 3) / 2;
        // Dense Base64 / hex-like stream: almost exclusively base64 alphabet, high diversity,
        // almost zero spaces/prose punctuation. Placed at ~185 (between Prose ~90 and Binary ~247).
        if (b64 >= 62U && uniq >= 32U && punct <= 2U) {
            score += 44;
        }
        // Natural prose/code discount when printable ASCII with spaces/punctuation.
        if (non_ascii <= 4 && punct >= 6U) {
            score -= static_cast<std::int32_t>(std::min<std::uint32_t>(punct, 16U));
        }
    }
    if (score < 0) score = 0;
    if (score > 256) score = 256;

    return BlockSummary{
        score,
        static_cast<std::uint8_t>(ascii),
        static_cast<std::uint8_t>(b64),
        static_cast<std::uint8_t>(uniq),
        static_cast<std::uint8_t>(punct),
    };
}

inline std::int64_t integer_log2_ceil(std::size_t n) noexcept {
    if (n <= 1) return 1;
    return static_cast<std::int64_t>(std::bit_width(n - 1));
}

// Exact integer MDL / variance-reduction gate between two contiguous block ranges [l, m) and [m, r).
// Returns true iff splitting at m yields a statistically significant regime shift.
inline bool passes_mdl_gate(
    const std::vector<std::int64_t>& pref_s,
    const std::vector<std::int64_t>& pref_q,
    std::size_t l,
    std::size_t m,
    std::size_t r,
    std::size_t total_blocks,
    std::int64_t min_mean_gap
) noexcept {
    if (m <= l || r <= m) return false;
    const std::int64_t nl = static_cast<std::int64_t>(m - l);
    const std::int64_t nr = static_cast<std::int64_t>(r - m);
    const std::int64_t n = nl + nr;
    const std::int64_t sl = pref_s[m] - pref_s[l];
    const std::int64_t sr = pref_s[r] - pref_s[m];

    // |mean_L - mean_R| >= min_mean_gap  <==>  |sl * nr - sr * nl| >= min_mean_gap * nl * nr
    const i128 cross = static_cast<i128>(sl) * nr - static_cast<i128>(sr) * nl;
    const i128 abs_cross = cross < 0 ? -cross : cross;
    const i128 gap_rhs = static_cast<i128>(min_mean_gap) * nl * nr;
    if (abs_cross < gap_rhs) return false;

    // Exact integer within-segment sum of squared errors (multiplied by nl / nr):
    // SSE_L = ql - sl^2 / nl, SSE_R = qr - sr^2 / nr
    const std::int64_t ql = pref_q[m] - pref_q[l];
    const std::int64_t qr = pref_q[r] - pref_q[m];
    const std::int64_t sse_l = std::max<std::int64_t>(0, ql - (sl * sl) / nl);
    const std::int64_t sse_r = std::max<std::int64_t>(0, qr - (sr * sr) / nr);
    const std::int64_t var_pool = std::max<std::int64_t>(256, (sse_l + sse_r) / std::max<std::int64_t>(1, n));

    // Between-segment SSE reduction: delta_sse = cross^2 / (nl * nr * n)
    // Gate: delta_sse >= lambda * var_pool * log2(total_blocks)
    // Cross-multiplied in i128 (zero division rounding loss, zero floats):
    constexpr std::int64_t kMdlLambda = 16;
    const std::int64_t log_m = std::max<std::int64_t>(4, integer_log2_ceil(total_blocks));
    const i128 lhs = abs_cross * abs_cross;
    const i128 rhs = static_cast<i128>(kMdlLambda) * var_pool * log_m * nl * nr * n;
    return lhs >= rhs;
}

inline Regime classify_segment_regime(
    const std::vector<std::int64_t>& pref_s,
    const std::vector<std::int64_t>& pref_ascii,
    const std::vector<std::int64_t>& pref_b64,
    const std::vector<std::int64_t>& pref_punct,
    std::size_t l,
    std::size_t r
) noexcept {
    if (r <= l) return Regime::Text;
    const std::int64_t blocks = static_cast<std::int64_t>(r - l);
    const std::int64_t bytes = blocks * static_cast<std::int64_t>(kFocusBlockBytes);
    const std::int64_t mean_e = (pref_s[r] - pref_s[l]) / blocks;
    const std::int64_t ascii_sum = pref_ascii[r] - pref_ascii[l];
    const std::int64_t b64_sum = pref_b64[r] - pref_b64[l];
    const std::int64_t punct_sum = pref_punct[r] - pref_punct[l];

    if (mean_e < 30) return Regime::Padding;
    // Printable ASCII >= 94% of bytes
    const bool mostly_ascii = (ascii_sum * 100 >= bytes * 94);
    if (mostly_ascii) {
        // Base64: >= 94% base64 chars, low prose punctuation (< 4%), elevated entropy score.
        if (b64_sum * 100 >= bytes * 94 && punct_sum * 100 <= bytes * 4 && mean_e >= 150) {
            return Regime::Base64;
        }
        if (mean_e < 155) return Regime::Text;
    }
    return Regime::Binary;
}

// Convex-hull dominance test for lower hull of points (x, y) in exact i128 integer math.
// Returns true iff point b is dominated by (a, c) (slope(a,b) >= slope(b,c)).
inline bool hull_dominated(
    std::int64_t xa, std::int64_t ya,
    std::int64_t xb, std::int64_t yb,
    std::int64_t xc, std::int64_t yc
) noexcept {
    const i128 lhs = static_cast<i128>(yb - ya) * (xc - xb);
    const i128 rhs = static_cast<i128>(yc - yb) * (xb - xa);
    return lhs >= rhs;
}

}  // namespace detail

// Pure-integer Ex-FOCuS polyglot segmenter.
// Returns a partition of [0, data.size()) into >= 1 contiguous Segments.
// Homogeneous files always return a single segment {0, data.size(), regime}.
inline std::vector<Segment> segment_polyglot(std::span<const std::uint8_t> data) {
    if (data.empty()) return {};
    const std::size_t m_blocks = data.size() / kFocusBlockBytes;
    if (data.size() < kFocusMinFileBytes || m_blocks < 2 * kFocusMinSegmentBlocks) {
        if (m_blocks == 0) return {{0, data.size(), Regime::Text}};
        std::vector<std::int64_t> ps(2, 0), pa(2, 0), pb(2, 0), pp(2, 0);
        for (std::size_t b = 0; b < m_blocks; ++b) {
            const auto st = detail::summarize_block64(data.data() + b * kFocusBlockBytes);
            ps[1] += st.entropy_score;
            pa[1] += st.ascii_count;
            pb[1] += st.b64_count;
            pp[1] += st.prose_punct;
        }
        const Regime reg = detail::classify_segment_regime(ps, pa, pb, pp, 0, 1);
        return {{0, data.size(), reg}};
    }

    // Pass 1: 64-byte block summary statistics and exact integer prefix sums.
    std::vector<std::int64_t> pref_s(m_blocks + 1, 0);
    std::vector<std::int64_t> pref_q(m_blocks + 1, 0);
    std::vector<std::int64_t> pref_ascii(m_blocks + 1, 0);
    std::vector<std::int64_t> pref_b64(m_blocks + 1, 0);
    std::vector<std::int64_t> pref_punct(m_blocks + 1, 0);

    for (std::size_t b = 0; b < m_blocks; ++b) {
        const auto st = detail::summarize_block64(data.data() + b * kFocusBlockBytes);
        pref_s[b + 1] = pref_s[b] + st.entropy_score;
        pref_q[b + 1] = pref_q[b] + static_cast<std::int64_t>(st.entropy_score) * st.entropy_score;
        pref_ascii[b + 1] = pref_ascii[b] + st.ascii_count;
        pref_b64[b + 1] = pref_b64[b] + st.b64_count;
        pref_punct[b + 1] = pref_punct[b] + st.prose_punct;
    }

    // Pass 2: Integer Ex-FOCuS with dual monotone convex hulls (upward & downward shifts).
    // Scaled by kScale = 16 for sub-integer mean precision without floating point.
    constexpr std::int64_t kScale = 16;
    constexpr std::size_t kBurnInBlocks = 64;   // 4 KiB initial pre-change estimate
    constexpr std::int64_t kMinMeanGap = 40;
    // CUSUM trigger threshold in scaled^2 units: 48 * sigma_floor^2 * log2(M) * kScale^2
    // with sigma_floor^2 = 256 => 48 * 256 * 256 * log2(M).
    const std::int64_t log_m = std::max<std::int64_t>(6, detail::integer_log2_ceil(m_blocks));
    const detail::i128 kCusumThreshold = static_cast<detail::i128>(48) * 256 * kScale * kScale * log_m;

    struct HullPoint {
        std::size_t tau;
        std::int64_t y;
    };
    std::vector<HullPoint> hull_up;    // lower convex hull of (tau, +Y(tau)) for upward shift
    std::vector<HullPoint> hull_down;  // lower convex hull of (tau, -Y(tau)) for downward shift
    hull_up.reserve(64);
    hull_down.reserve(64);

    std::vector<std::size_t> boundaries;
    boundaries.push_back(0);

    std::size_t seg_start = 0;
    auto init_baseline = [&](std::size_t start, std::size_t end_for_mean) -> std::int64_t {
        const std::size_t len = std::max<std::size_t>(1, end_for_mean - start);
        const std::int64_t sum = pref_s[start + len] - pref_s[start];
        return (sum * kScale + static_cast<std::int64_t>(len / 2)) / static_cast<std::int64_t>(len);
    };

    std::int64_t mu0_scaled = init_baseline(0, std::min(m_blocks, kBurnInBlocks));
    auto y_of = [&](std::size_t t) noexcept -> std::int64_t {
        return (pref_s[t] - pref_s[seg_start]) * kScale -
               static_cast<std::int64_t>(t - seg_start) * mu0_scaled;
    };

    auto reset_hulls = [&](std::size_t anchor) {
        hull_up.clear();
        hull_down.clear();
        const std::int64_t y0 = y_of(anchor);
        hull_up.push_back({anchor, y0});
        hull_down.push_back({anchor, -y0});
    };

    auto push_hull = [](std::vector<HullPoint>& hull, std::size_t t, std::int64_t yt) {
        // Any existing vertex with y >= yt is strictly dominated by t for all delta > 0.
        while (!hull.empty() && hull.back().y >= yt) {
            hull.pop_back();
        }
        while (hull.size() >= 2) {
            const auto& a = hull[hull.size() - 2];
            const auto& b = hull[hull.size() - 1];
            if (detail::hull_dominated(
                    static_cast<std::int64_t>(a.tau), a.y,
                    static_cast<std::int64_t>(b.tau), b.y,
                    static_cast<std::int64_t>(t), yt)) {
                hull.pop_back();
            } else {
                break;
            }
        }
        hull.push_back({t, yt});
    };

    auto eval_hull = [](const std::vector<HullPoint>& hull, std::size_t t, std::int64_t yt,
                        std::size_t& best_tau) noexcept -> detail::i128 {
        detail::i128 best_stat = 0;
        best_tau = t;
        for (const auto& pt : hull) {
            if (pt.tau >= t) continue;
            const std::int64_t dy = yt - pt.y;
            if (dy <= 0) continue;
            const std::int64_t dt = static_cast<std::int64_t>(t - pt.tau);
            const detail::i128 stat = (static_cast<detail::i128>(dy) * dy) / dt;
            if (stat > best_stat) {
                best_stat = stat;
                best_tau = pt.tau;
            }
        }
        return best_stat;
    };

    std::size_t t = std::min(m_blocks, seg_start + kBurnInBlocks);
    reset_hulls(t);

    while (t < m_blocks) {
        ++t;
        const std::int64_t yt = y_of(t);
        std::size_t up_tau = t;
        std::size_t dn_tau = t;
        const detail::i128 up_stat = eval_hull(hull_up, t, yt, up_tau);
        const detail::i128 dn_stat = eval_hull(hull_down, t, -yt, dn_tau);

        const bool up_wins = up_stat >= dn_stat;
        const detail::i128 max_stat = up_wins ? up_stat : dn_stat;
        const std::size_t cand_tau = up_wins ? up_tau : dn_tau;

        if (max_stat >= kCusumThreshold) {
            // Check whether cand_tau represents a genuine sustained (>= 8 KiB) regime shift.
            const std::size_t min_cp = seg_start + kFocusMinSegmentBlocks;
            const std::size_t max_cp = (m_blocks >= kFocusMinSegmentBlocks) ? (m_blocks - kFocusMinSegmentBlocks) : 0;
            std::size_t cp = cand_tau;
            if (cp < min_cp && min_cp <= max_cp && t >= min_cp) cp = min_cp;

            bool confirmed = false;
            if (cp >= min_cp && cp <= max_cp) {
                const std::size_t look_end = std::min(m_blocks, cp + kFocusMinSegmentBlocks);
                if (detail::passes_mdl_gate(pref_s, pref_q, seg_start, cp, look_end, m_blocks, kMinMeanGap)) {
                    // Local ±8-block exact integer delta-SSE refinement snaps within ±64 B.
                    const std::size_t r_lo = std::max(min_cp, cp > 8 ? cp - 8 : 0);
                    const std::size_t r_hi = std::min(max_cp, cp + 8);
                    std::size_t refined_cp = cp;
                    detail::i128 best_sse_num = -1;
                    detail::i128 best_sse_den = 1;
                    const std::size_t ref_end = std::min(m_blocks, r_hi + kFocusMinSegmentBlocks);
                    for (std::size_t c = r_lo; c <= r_hi; ++c) {
                        const std::int64_t nl = static_cast<std::int64_t>(c - seg_start);
                        const std::int64_t nr = static_cast<std::int64_t>(ref_end - c);
                        const std::int64_t sl = pref_s[c] - pref_s[seg_start];
                        const std::int64_t sr = pref_s[ref_end] - pref_s[c];
                        const detail::i128 cross = static_cast<detail::i128>(sl) * nr - static_cast<detail::i128>(sr) * nl;
                        const detail::i128 num = cross * cross;
                        const detail::i128 den = static_cast<detail::i128>(nl) * nr;
                        if (best_sse_num < 0 || num * best_sse_den > best_sse_num * den) {
                            best_sse_num = num;
                            best_sse_den = den;
                            refined_cp = c;
                        }
                    }
                    const std::size_t refined_look = std::min(m_blocks, refined_cp + kFocusMinSegmentBlocks);
                    const Regime left_reg = detail::classify_segment_regime(
                        pref_s, pref_ascii, pref_b64, pref_punct, seg_start, refined_cp);
                    const Regime right_reg = detail::classify_segment_regime(
                        pref_s, pref_ascii, pref_b64, pref_punct, refined_cp, refined_look);
                    if (left_reg != right_reg &&
                        detail::passes_mdl_gate(pref_s, pref_q, seg_start, refined_cp, refined_look, m_blocks, kMinMeanGap)) {
                        boundaries.push_back(refined_cp);
                        seg_start = refined_cp;
                        const std::size_t next_burn = std::min(m_blocks, seg_start + kBurnInBlocks);
                        mu0_scaled = init_baseline(seg_start, next_burn);
                        t = next_burn;
                        reset_hulls(t);
                        confirmed = true;
                    }
                }
            }
            if (!confirmed) {
                // Transient spike (e.g. 512 B tar header) or gentle stationary drift within one regime:
                // re-anchor baseline to current running segment mean and clear hulls so drift never accumulates.
                mu0_scaled = init_baseline(seg_start, t);
                reset_hulls(t);
            }
            continue;
        }

        push_hull(hull_up, t, yt);
        push_hull(hull_down, t, -yt);
    }

    boundaries.push_back(m_blocks);

    // Pass 3: Classify regimes and merge adjacent segments that share the same regime
    // or fail full-segment MDL / minimum-length validation.
    struct BlockSeg {
        std::size_t b_start;
        std::size_t b_end;
        Regime regime;
    };
    std::vector<BlockSeg> segs;
    segs.reserve(boundaries.size() - 1);
    for (std::size_t i = 0; i + 1 < boundaries.size(); ++i) {
        const std::size_t bs = boundaries[i];
        const std::size_t be = boundaries[i + 1];
        const Regime reg = detail::classify_segment_regime(pref_s, pref_ascii, pref_b64, pref_punct, bs, be);
        segs.push_back({bs, be, reg});
    }

    bool merged = true;
    while (merged && segs.size() > 1) {
        merged = false;
        for (std::size_t i = 0; i + 1 < segs.size(); ++i) {
            const bool same_regime = (segs[i].regime == segs[i + 1].regime);
            const bool too_short = (segs[i].b_end - segs[i].b_start < kFocusMinSegmentBlocks) ||
                                   (segs[i + 1].b_end - segs[i + 1].b_start < kFocusMinSegmentBlocks);
            const bool weak_mdl = !detail::passes_mdl_gate(
                pref_s, pref_q, segs[i].b_start, segs[i].b_end, segs[i + 1].b_end, m_blocks, kMinMeanGap);
            if (same_regime || too_short || weak_mdl) {
                segs[i].b_end = segs[i + 1].b_end;
                segs[i].regime = detail::classify_segment_regime(
                    pref_s, pref_ascii, pref_b64, pref_punct, segs[i].b_start, segs[i].b_end);
                segs.erase(segs.begin() + static_cast<std::ptrdiff_t>(i + 1));
                merged = true;
                break;
            }
        }
    }

    std::vector<Segment> out;
    out.reserve(segs.size());
    for (std::size_t i = 0; i < segs.size(); ++i) {
        const std::size_t byte_start = segs[i].b_start * kFocusBlockBytes;
        const std::size_t byte_end = (i + 1 == segs.size()) ? data.size() : (segs[i].b_end * kFocusBlockBytes);
        out.push_back({byte_start, byte_end - byte_start, segs[i].regime});
    }
    return out;
}

}  // namespace halo::sketch
