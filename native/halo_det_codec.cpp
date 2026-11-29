#include "halo_det_codec.hpp"
#include "halo_crypto.hpp"
#include "halo_hdet1_bpe.hpp"
#include "halo_hdet1_cuda.hpp"
#include "halo_hdet1_int.hpp"
#include "hdet1_tables/hdet1_tables.hpp"
#include "halo_rans.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <iomanip>
#include <memory>
#include <sstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace halo::hdet1 {
namespace {

constexpr char kMagic[4] = {'H', 'L', 'N', '6'};
constexpr char kMagicV7[4] = {'H', 'L', 'N', '7'};

void write_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>(v & 0xffu));
        v >>= 8;
    }
}

std::uint32_t read_u32(const std::vector<std::uint8_t>& data, std::size_t& off) {
    if (off + 4 > data.size()) throw std::runtime_error("truncated HLN7 u32");
    std::uint32_t v = 0;
    for (int i = 3; i >= 0; --i) v = (v << 8) | data[off + static_cast<std::size_t>(i)];
    off += 4;
    return v;
}

void write_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>(v & 0xffu));
        v >>= 8;
    }
}

std::uint64_t read_u64(const std::vector<std::uint8_t>& data, std::size_t& off) {
    if (off + 8 > data.size()) throw std::runtime_error("truncated HLN6 u64");
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | data[off + static_cast<std::size_t>(i)];
    off += 8;
    return v;
}

void write_varu32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<std::uint8_t>((v & 0x7fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(v));
}

std::uint32_t read_varu32(const std::vector<std::uint8_t>& data, std::size_t& off) {
    std::uint32_t v = 0;
    unsigned shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (off >= data.size()) throw std::runtime_error("truncated HLN7 varu32");
        const std::uint8_t b = data[off++];
        if (i == 4 && (b & 0xf0u) != 0) throw std::runtime_error("overflow HLN7 varu32");
        v |= static_cast<std::uint32_t>(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) return v;
        shift += 7;
    }
    throw std::runtime_error("malformed HLN7 varu32");
}

std::string bytes_to_string(const std::vector<std::uint8_t>& raw) {
    return std::string(reinterpret_cast<const char*>(raw.data()), raw.size());
}

std::vector<std::uint8_t> string_to_bytes(const std::string& text) {
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

void validate_cumulative_total(const std::vector<std::uint32_t>& cum, std::uint32_t vocab_n, std::uint32_t expected_total) {
    if (cum.size() != static_cast<std::size_t>(vocab_n) + 1) throw std::runtime_error("HDET cumulative table/vocab mismatch");
    if (cum.empty() || cum.front() != 0 || cum.back() != expected_total) throw std::runtime_error("HDET cumulative table has wrong total");
    for (std::size_t i = 0; i + 1 < cum.size(); ++i) {
        const std::uint32_t freq = cum[i + 1] - cum[i];
        if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
    }
}

void validate_cumulative(const std::vector<std::uint32_t>& cum, std::uint32_t vocab_n) {
    validate_cumulative_total(cum, vocab_n, kHln6FreqTotal);
}

[[nodiscard]] std::size_t hdet2_batch_env(const standalone::Engine* eng = nullptr,
                                          std::size_t max_ctx = 0,
                                          bool quarot_kv = false) {
    const std::size_t def = intk::cuda_enabled() ? 32u : 16u;
    const char* v = std::getenv("HDET2_BATCH");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const auto n = std::strtoul(v, &end, 10);
        return (end == v || n == 0) ? def : static_cast<std::size_t>(std::min<unsigned long>(n, 64ul));
    }
    if (eng != nullptr && max_ctx > 0 && (!quarot_kv || eng->head_dim() == 64u) && intk::cuda_enabled()) {
        const std::size_t per_lane_kv =
            quarot_kv
                ? (2u * eng->num_layers() * eng->num_kv_heads() * max_ctx * (eng->head_dim() * sizeof(std::int16_t) + 1u))
                : (2u * eng->num_layers() * eng->num_kv_heads() * max_ctx * eng->head_dim() * sizeof(std::int32_t));
        const std::size_t est_weights =
            eng->estimated_cuda_weight_bytes() > 0u
                ? eng->estimated_cuda_weight_bytes()
                : (eng->num_layers() * eng->hidden_dim() * eng->hidden_dim() * 14u +
                   static_cast<std::size_t>(eng->vocab_n()) * eng->hidden_dim() * 2u);
        const std::size_t budget = intk::cuda_kv_budget_bytes(est_weights);
        if (per_lane_kv > 0 && budget > 0) {
            const std::size_t vram_cap = std::max<std::size_t>(1u, budget / per_lane_kv);
            return std::min<std::size_t>(def, vram_cap);
        }
    }
    return def;
}

[[nodiscard]] bool spec_decode_enabled() {
    const char* v = std::getenv("HALO_SPEC_DECODE");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

[[nodiscard]] bool spec_stats_enabled() {
    const char* v = std::getenv("HALO_SPEC_STATS");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

[[nodiscard]] bool canon_bpe_enabled() {
    const char* v = std::getenv("HALO_CANON_BPE");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

[[nodiscard]] bool quarot_kv_enabled() {
    const char* v = std::getenv("HALO_QUAROT_KV");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

[[nodiscard]] intk::CudaCanonMaskDesc make_cuda_canon_mask_desc(const bpe::BpeCanonMask& mask) {
    static_assert(sizeof(bpe::BpeCanonMask::SpineNode) == 8u);
    static_assert(sizeof(bpe::BpeCanonMask::ConflictEntry) == 8u);
    intk::CudaCanonMaskDesc d{};
    d.cache_key = static_cast<const void*>(&mask);
    d.vocab_size = mask.vocab_size();
    d.static_banned_count = static_cast<std::uint32_t>(mask.static_banned_count());
    d.multi_space_banned_count = static_cast<std::uint32_t>(mask.multi_space_banned_count());
    d.static_ban = mask.static_ban_data();
    d.multi_space_ban = mask.multi_space_ban_data();
    d.u_multi_space_end = mask.u_multi_space_end_data();
    d.u_accept_v_mask = mask.u_accept_v_mask_data();
    d.rsp_begin = mask.rsp_begin_data();
    d.rsp_begin_count = mask.rsp_begin_size();
    d.rsp_nodes_u32 = reinterpret_cast<const std::uint32_t*>(mask.rsp_nodes_data());
    d.rsp_nodes_count = mask.rsp_nodes_size();
    d.lc_begin = mask.lc_begin_data();
    d.lc_begin_count = mask.lc_begin_size();
    d.lc_entries_u32 = reinterpret_cast<const std::uint32_t*>(mask.lc_entries_data());
    d.lc_entries_count = mask.lc_entries_size();
    return d;
}

void masked_logits_to_freqs_q16_15_v4(const std::int32_t* logits,
                                      std::size_t n,
                                      const bpe::BpeCanonMask& mask,
                                      std::int32_t prev_tok,
                                      std::uint32_t* freqs,
                                      std::uint32_t freq_total = kHln7FreqTotalV4) {
    if (n == 0u || n > freq_total) throw std::runtime_error("HDET2 v4 frequency table has invalid vocabulary size");
    thread_local std::vector<std::uint8_t> banned;
    banned.resize(n);
    const std::size_t banned_count = mask.fill_banned(prev_tok, banned.data(), n);
    if (banned_count >= n) throw std::runtime_error("HDET2 canonical BPE mask banned entire vocabulary");
    intk::logits_to_freqs_q16_15_v4_masked(logits, banned.data(), n, n - banned_count, freqs, freq_total);
}

void masked_logits_to_cdf_q16_15_v4(const std::int32_t* logits,
                                    std::size_t n,
                                    const bpe::BpeCanonMask& mask,
                                    std::int32_t prev_tok,
                                    std::uint32_t* cdf,
                                    std::uint32_t freq_total = kHln7FreqTotalV4) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    masked_logits_to_freqs_q16_15_v4(logits, n, mask, prev_tok, freqs.data(), freq_total);
    cdf[0] = 0u;
    for (std::size_t i = 0; i < n; ++i) cdf[i + 1u] = cdf[i] + freqs[i];
}

void masked_logits_to_cdf_lut_q16_15_v4(const std::int32_t* logits,
                                        std::size_t n,
                                        const bpe::BpeCanonMask& mask,
                                        std::int32_t prev_tok,
                                        std::uint32_t* cdf,
                                        std::uint32_t* lut,
                                        std::uint32_t freq_total = kHln7FreqTotalV4,
                                        std::uint32_t* top1_out = nullptr) {
    thread_local std::vector<std::uint32_t> freqs;
    freqs.resize(n);
    masked_logits_to_freqs_q16_15_v4(logits, n, mask, prev_tok, freqs.data(), freq_total);
    constexpr unsigned shift = kHln7RansBitsV4 - intk::kCdfLutBits;
    cdf[0] = 0u;
    lut[0] = 0u;
    std::uint32_t cur_bucket = 0u;
    std::uint32_t acc = 0u;
    std::uint32_t best_f = 0u;
    std::uint32_t best_sym = 0u;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t f = freqs[i];
        if (f > best_f) {
            best_f = f;
            best_sym = static_cast<std::uint32_t>(i);
        }
        acc += f;
        cdf[i + 1u] = acc;
        const std::uint32_t b_end = acc >> shift;
        while (cur_bucket < b_end) {
            ++cur_bucket;
            lut[cur_bucket] = static_cast<std::uint32_t>(i);
        }
    }
    while (cur_bucket < intk::kCdfLutSize) {
        ++cur_bucket;
        lut[cur_bucket] = static_cast<std::uint32_t>(n);
    }
    if (top1_out != nullptr) *top1_out = best_sym;
}

std::uint32_t build_v4_cdf_lut(const std::vector<std::uint32_t>& cum, std::uint32_t vocab_n,
                               std::array<std::uint32_t, intk::kCdfLutSize + 1>& lut) {
    constexpr unsigned shift = kHln7RansBitsV4 - intk::kCdfLutBits;
    lut[0] = 0;
    std::uint32_t cur_bucket = 0;
    std::uint32_t best_f = 0;
    std::uint32_t best_sym = 0;
    for (std::uint32_t i = 0; i < vocab_n; ++i) {
        const std::uint32_t f = cum[i + 1] - cum[i];
        if (f > best_f) {
            best_f = f;
            best_sym = i;
        }
        const std::uint32_t b_end = cum[i + 1] >> shift;
        while (cur_bucket < b_end) {
            ++cur_bucket;
            lut[cur_bucket] = i;
        }
    }
    while (cur_bucket < intk::kCdfLutSize) {
        ++cur_bucket;
        lut[cur_bucket] = vocab_n;
    }
    return best_sym;
}

// 100% deterministic, zero-weight, integer-only speculative token drafter.
// Uses chained O(1) hash-indexed multi-order suffix matching (Prompt Lookup
// Decoding over already-decoded block tokens, orders 16 down to 2), frequency-
// and recency-weighted order-1 bigram chaining, and most-frequent unigram
// fallback. Never modifies any bitstream or adapter state.
class SpecTokenDrafter {
public:
    explicit SpecTokenDrafter(std::uint32_t vocab_n, std::size_t cap)
        : vocab_(vocab_n) {
        hist_.reserve(cap);
        prev_.reserve(cap);
        reset();
    }

    void reset() {
        hist_.clear();
        prev_.clear();
        head_.fill(-1);
        uni_keys_.fill(-1);
        uni_cnts_.fill(0);
        top1_tok_ = 0;
        top1_cnt_ = 0;
        top2_tok_ = 0;
        top2_cnt_ = 0;
    }

    void observe(std::int32_t tok) {
        const auto idx = static_cast<std::int32_t>(hist_.size());
        hist_.push_back(tok);
        const std::size_t h = hash1(static_cast<std::uint32_t>(tok));
        prev_.push_back(head_[h]);
        head_[h] = idx;
        // Track frequent unigrams in a small open-addressed table.
        std::size_t slot = static_cast<std::size_t>((static_cast<std::uint32_t>(tok) * 2654435761u) >> 24) & (kUniSlots - 1u);
        for (std::size_t probe = 0; probe < 8u; ++probe) {
            const std::size_t s = (slot + probe) & (kUniSlots - 1u);
            if (uni_keys_[s] == tok) {
                const std::uint16_t c = ++uni_cnts_[s];
                update_top_unigram(tok, c);
                return;
            }
            if (uni_keys_[s] < 0) {
                uni_keys_[s] = tok;
                uni_cnts_[s] = 1u;
                update_top_unigram(tok, 1u);
                return;
            }
        }
    }

    // Plans adaptive draft count and writes `out_count` speculative next tokens
    // into `out[0 .. out_count - 1]` (predicting tok[pos], tok[pos+1], ...).
    void plan_and_draft(std::size_t max_drafts, std::uint32_t ema_acc_q8,
                        std::int32_t* out, std::size_t& out_count) const {
        out_count = 0;
        if (max_drafts == 0 || hist_.empty()) return;
        const std::size_t pos = hist_.size();

        int best_ml = 0;
        std::size_t best_m = 0;
        std::uint32_t best_ml_votes = 0;
        std::uint32_t best_ml_total = 0;
        std::int32_t best_o1_tok = -1;
        std::uint32_t best_o1_cnt = 0;
        std::uint32_t total_o1_occ = 0;
        find_match_for_tail(hist_.data(), pos, best_ml, best_m, best_ml_votes, best_ml_total,
                            best_o1_tok, best_o1_cnt, total_o1_occ);

        // Cost-aware adaptive K selection calibrated to AVX-512 VNNI 4-lane (ZMM)
        // and 8-lane (2xZMM) microkernel boundaries:
        //   K=2 (1 draft):  4-lane ZMM microkernel (0.82x cost of B=1!)
        //   K=3 (2 drafts): 4-lane ZMM microkernel (1.03x cost of B=1!)
        //   K=4 (3 drafts): full 4-lane ZMM microkernel (1.24x cost of B=1!)
        //   K=8 (7 drafts): full 8-lane 2-row VNNI microkernel (1.97x cost)
        //   K=16 (15 drafts): 2x8 VNNI tiles (2.86x cost, for long exact repeats)
        std::size_t target_drafts = 0u;
        if (best_ml >= 6) {
            target_drafts = (ema_acc_q8 >= 896u) ? 15u : 7u;
        } else if (best_ml >= 3) {
            if (best_ml_total <= 1u || best_ml_votes * 2u >= best_ml_total) {
                target_drafts = 7u;
            } else {
                target_drafts = 3u;
            }
        } else if (best_ml == 2) {
            if (best_ml_total == 1u || best_ml_votes * 2u >= best_ml_total) {
                target_drafts = (best_ml_votes >= 2u && ema_acc_q8 >= 640u) ? 7u : 3u;
            } else {
                target_drafts = 0u;
            }
        } else if (best_ml == 1) {
            if (best_o1_cnt >= 2u && best_o1_cnt * 2u >= total_o1_occ) {
                target_drafts = 3u;
            } else {
                target_drafts = 0u;
            }
        } else {
            target_drafts = 0u;
        }
        if (target_drafts > max_drafts) target_drafts = max_drafts;
        if (target_drafts == 0) return;

        if (best_ml >= 2) {
            const std::size_t period = (pos - 1u) - best_m;
            for (std::size_t d = 0; d < target_drafts; ++d) {
                const std::size_t src = best_m + 1u + d;
                if (src < pos) {
                    out[d] = hist_[src];
                } else {
                    out[d] = out[d - period];
                }
            }
            out_count = target_drafts;
            return;
        }

        // Order-1 or unigram fallback: chain autoregressively using a tiny local tail.
        std::array<std::int32_t, 32> tail{};
        const std::size_t seed_n = std::min<std::size_t>(pos, 8u);
        for (std::size_t i = 0; i < seed_n; ++i) tail[i] = hist_[pos - seed_n + i];
        std::size_t tail_len = seed_n;

        const std::int32_t first = (best_ml == 1 && best_o1_tok >= 0) ? best_o1_tok : fallback_unigram(hist_[pos - 1u]);
        out[0] = clamp_tok(first);
        if (tail_len < tail.size()) tail[tail_len++] = out[0];

        for (std::size_t d = 1u; d < target_drafts; ++d) {
            int ml = 0;
            std::size_t m = 0;
            std::uint32_t ml_v = 0, ml_t = 0, o1c = 0, o1t = 0;
            std::int32_t o1 = -1;
            find_match_for_tail(tail.data(), tail_len, ml, m, ml_v, ml_t, o1, o1c, o1t);
            std::int32_t nxt = -1;
            if (ml >= 2 && m + 1u < pos) {
                nxt = hist_[m + 1u];
            } else if (ml >= 1 && o1 >= 0) {
                nxt = o1;
            } else {
                nxt = fallback_unigram(out[d - 1u]);
            }
            out[d] = clamp_tok(nxt);
            if (tail_len < tail.size()) tail[tail_len++] = out[d];
        }
        out_count = target_drafts;
    }

private:
    static constexpr std::size_t kHashSize = 4096u;
    static constexpr std::size_t kUniSlots = 256u;
    static constexpr std::size_t kMaxChain = 64u;
    static constexpr int kMaxOrder = 16;

    static std::size_t hash1(std::uint32_t a) {
        return static_cast<std::size_t>((a * 2654435761u) >> 20) & (kHashSize - 1u);
    }

    std::int32_t clamp_tok(std::int32_t t) const {
        if (t < 0 || static_cast<std::uint32_t>(t) >= vocab_) return 0;
        return t;
    }

    std::int32_t fallback_unigram(std::int32_t avoid) const {
        if (top1_cnt_ > 0 && top1_tok_ != avoid) return clamp_tok(top1_tok_);
        if (top2_cnt_ > 0 && top2_tok_ != avoid) return clamp_tok(top2_tok_);
        return clamp_tok(top1_tok_);
    }

    void update_top_unigram(std::int32_t tok, std::uint16_t cnt) {
        if (tok == top1_tok_) {
            top1_cnt_ = cnt;
            return;
        }
        if (cnt > top1_cnt_) {
            top2_tok_ = top1_tok_;
            top2_cnt_ = top1_cnt_;
            top1_tok_ = tok;
            top1_cnt_ = cnt;
        } else if (tok == top2_tok_) {
            top2_cnt_ = cnt;
        } else if (cnt > top2_cnt_) {
            top2_tok_ = tok;
            top2_cnt_ = cnt;
        }
    }

    void find_match_for_tail(const std::int32_t* tail, std::size_t tail_len,
                             int& best_ml, std::size_t& best_m,
                             std::uint32_t& best_ml_votes, std::uint32_t& best_ml_total,
                             std::int32_t& best_o1_tok, std::uint32_t& best_o1_cnt,
                             std::uint32_t& total_o1_occ) const {
        best_ml = 0;
        best_m = 0;
        best_ml_votes = 0;
        best_ml_total = 0;
        best_o1_tok = -1;
        best_o1_cnt = 0;
        total_o1_occ = 0;
        const std::size_t pos = hist_.size();
        if (tail_len == 0 || pos < 2u) return;
        const std::int32_t last = tail[tail_len - 1u];
        const std::size_t h = hash1(static_cast<std::uint32_t>(last));

        struct Cand {
            std::int32_t tok = -1;
            std::uint32_t cnt = 0;
            std::size_t latest = 0;
        };
        std::array<Cand, 16> cands{};
        std::size_t cand_n = 0;
        std::array<Cand, 16> ml_cands{};
        std::size_t ml_cand_n = 0;

        std::int32_t m = head_[h];
        std::size_t steps = 0;
        while (m >= 0 && steps < kMaxChain) {
            const auto um = static_cast<std::size_t>(m);
            m = prev_[um];
            ++steps;
            if (um + 1u >= pos) continue;
            if (hist_[um] != last) continue;
            ++total_o1_occ;

            int ml = 1;
            const int max_k = static_cast<int>(std::min<std::size_t>({static_cast<std::size_t>(kMaxOrder), um + 1u, tail_len}));
            while (ml < max_k && hist_[um - static_cast<std::size_t>(ml)] == tail[tail_len - 1u - static_cast<std::size_t>(ml)]) {
                ++ml;
            }
            const std::int32_t follower = hist_[um + 1u];
            if (ml > best_ml) {
                best_ml = ml;
                best_m = um;
                best_ml_total = 1u;
                ml_cands[0] = Cand{follower, 1u, um};
                ml_cand_n = 1u;
            } else if (ml == best_ml) {
                ++best_ml_total;
                bool fnd = false;
                for (std::size_t c = 0; c < ml_cand_n; ++c) {
                    if (ml_cands[c].tok == follower) {
                        ++ml_cands[c].cnt;
                        fnd = true;
                        break;
                    }
                }
                if (!fnd && ml_cand_n < ml_cands.size()) {
                    ml_cands[ml_cand_n++] = Cand{follower, 1u, um};
                }
            }
            bool found = false;
            for (std::size_t c = 0; c < cand_n; ++c) {
                if (cands[c].tok == follower) {
                    ++cands[c].cnt;
                    found = true;
                    break;
                }
            }
            if (!found && cand_n < cands.size()) {
                cands[cand_n++] = Cand{follower, 1u, um};
            }
        }
        if (ml_cand_n > 0) {
            std::size_t best_mc = 0;
            std::uint64_t best_mscore = static_cast<std::uint64_t>(ml_cands[0].cnt) * 2ull + 1ull;
            for (std::size_t c = 1u; c < ml_cand_n; ++c) {
                const std::uint64_t sc = static_cast<std::uint64_t>(ml_cands[c].cnt) * 2ull;
                if (sc > best_mscore) {
                    best_mscore = sc;
                    best_mc = c;
                }
            }
            best_m = ml_cands[best_mc].latest;
            best_ml_votes = ml_cands[best_mc].cnt;
        }
        if (cand_n > 0) {
            std::size_t best_c = 0;
            std::uint64_t best_score = static_cast<std::uint64_t>(cands[0].cnt) * 2ull + 1ull;  // recency bonus for most recent
            for (std::size_t c = 1u; c < cand_n; ++c) {
                const std::uint64_t sc = static_cast<std::uint64_t>(cands[c].cnt) * 2ull;
                if (sc > best_score) {
                    best_score = sc;
                    best_c = c;
                }
            }
            best_o1_tok = cands[best_c].tok;
            best_o1_cnt = cands[best_c].cnt;
        }
    }

    std::uint32_t vocab_ = 0;
    std::vector<std::int32_t> hist_;
    std::vector<std::int32_t> prev_;
    std::array<std::int32_t, kHashSize> head_{};
    std::array<std::int32_t, kUniSlots> uni_keys_{};
    std::array<std::uint16_t, kUniSlots> uni_cnts_{};
    std::int32_t top1_tok_ = 0;
    std::uint16_t top1_cnt_ = 0;
    std::int32_t top2_tok_ = 0;
    std::uint16_t top2_cnt_ = 0;
};

// Zero-float deterministic int32 online token-level adapter (per block, so
// blocks stay 100% independent for batched decode and O(1) random access).
// Surprisal-gated: only records/boosts tokens where the frozen LLM actually
// had high surprisal (max_logit - logit[tok] > kSurprisalThresh), preventing
// logit distortion on well-calibrated in-distribution prose while capturing
// repeating out-of-distribution identifiers, schema keys, logs, and jargon.
class OnlineTokenAdapter {
public:
    explicit OnlineTokenAdapter(std::uint32_t vocab_n)
        : vocab_(vocab_n), bias_(vocab_n, 0), o1_(kSlots), o2_(kSlots) {}

    void reset() {
        for (const auto tok : touched_) bias_[tok] = 0;
        touched_.clear();
        for (auto& e : o1_) e = Slot{};
        for (auto& e : o2_) e = Slot{};
        prev1_ = -1;
        prev2_ = -1;
    }

    void apply(const std::int32_t* base_logits, std::vector<std::int32_t>& out) const {
        out.assign(base_logits, base_logits + vocab_);
        for (const auto tok : touched_) {
            out[tok] = intk::add_sat_q16_15(out[tok], bias_[tok]);
        }
        if (prev1_ >= 0) {
            const auto& s1 = o1_[hash1(static_cast<std::uint32_t>(prev1_))];
            if (s1.valid && s1.count >= 2 && s1.key1 == static_cast<std::uint32_t>(prev1_) && s1.pred < vocab_) {
                const std::int32_t boost = std::min<std::int32_t>(kOrder1Max, static_cast<std::int32_t>(s1.count - 1) * kOrder1Step);
                out[s1.pred] = intk::add_sat_q16_15(out[s1.pred], boost);
            }
        }
        if (prev1_ >= 0 && prev2_ >= 0) {
            const auto& s2 = o2_[hash2(static_cast<std::uint32_t>(prev2_), static_cast<std::uint32_t>(prev1_))];
            if (s2.valid && s2.key2 == static_cast<std::uint32_t>(prev2_) && s2.key1 == static_cast<std::uint32_t>(prev1_) && s2.pred < vocab_) {
                const std::int32_t boost = std::min<std::int32_t>(kOrder2Max, static_cast<std::int32_t>(s2.count) * kOrder2Step);
                out[s2.pred] = intk::add_sat_q16_15(out[s2.pred], boost);
            }
        }
    }

    void observe(std::int32_t tok, std::uint32_t sym_freq) {
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_) return;
        const auto u = static_cast<std::uint32_t>(tok);
        // Self-regulating surprisal gate: only reinforce tokens whose current
        // modeled probability is < 1/16 (> 4 bits of surprisal). Zero O(V) scan,
        // automatically stops over-boosting well-predicted tokens.
        if (sym_freq < kSurprisalFreqMax) {
            if (bias_[u] == 0) touched_.push_back(u);
            bias_[u] = std::min<std::int32_t>(kUnigramMax, bias_[u] + kUnigramStep);
            if (prev1_ >= 0) {
                auto& s1 = o1_[hash1(static_cast<std::uint32_t>(prev1_))];
                if (s1.valid && s1.key1 == static_cast<std::uint32_t>(prev1_) && s1.pred == u) {
                    if (s1.count < 8) ++s1.count;
                } else {
                    s1 = Slot{true, 1, static_cast<std::uint32_t>(prev1_), 0, u};
                }
            }
            if (prev1_ >= 0 && prev2_ >= 0) {
                auto& s2 = o2_[hash2(static_cast<std::uint32_t>(prev2_), static_cast<std::uint32_t>(prev1_))];
                if (s2.valid && s2.key2 == static_cast<std::uint32_t>(prev2_) && s2.key1 == static_cast<std::uint32_t>(prev1_) && s2.pred == u) {
                    if (s2.count < 8) ++s2.count;
                } else {
                    s2 = Slot{true, 1, static_cast<std::uint32_t>(prev1_), static_cast<std::uint32_t>(prev2_), u};
                }
            }
        }
        prev2_ = prev1_;
        prev1_ = tok;
    }

private:
    static constexpr std::size_t kSlots = 4096;
    static constexpr std::uint32_t kSurprisalFreqMax = kHln7FreqTotal >> 4;  // p < 1/16 (> 4 bits)
    static constexpr std::int32_t kUnigramStep = 4096;                       // +0.125 logit in Q16.15
    static constexpr std::int32_t kUnigramMax = 32768;                       // +1.000 logit cap
    static constexpr std::int32_t kOrder1Step = 12288;                       // +0.375 logit per confirmed repeat
    static constexpr std::int32_t kOrder1Max = 36864;                        // +1.125 cap
    static constexpr std::int32_t kOrder2Step = 24576;                       // +0.750 logit per match
    static constexpr std::int32_t kOrder2Max = 73728;                        // +2.250 cap

    struct Slot {
        bool valid = false;
        std::uint8_t count = 0;
        std::uint32_t key1 = 0;
        std::uint32_t key2 = 0;
        std::uint32_t pred = 0;
    };

    static std::size_t hash1(std::uint32_t a) {
        return static_cast<std::size_t>((a * 2654435761u) >> 20) & (kSlots - 1u);
    }

    static std::size_t hash2(std::uint32_t a, std::uint32_t b) {
        const std::uint32_t h = (a * 2246822519u) ^ (b * 3266489917u);
        return static_cast<std::size_t>((h ^ (h >> 16)) * 2654435761u >> 20) & (kSlots - 1u);
    }

    std::uint32_t vocab_;
    std::vector<std::int32_t> bias_;
    std::vector<std::uint32_t> touched_;
    std::vector<Slot> o1_;
    std::vector<Slot> o2_;
    std::int32_t prev1_ = -1;
    std::int32_t prev2_ = -1;
};

__extension__ using uint128_t = unsigned __int128;

[[nodiscard]] std::uint64_t isqrt_u128_exact(uint128_t n) {
    if (n == 0) return 0;
    uint128_t tmp = n;
    unsigned bits = 0;
    while (tmp > 0) {
        tmp >>= 1;
        ++bits;
    }
    uint128_t x = static_cast<uint128_t>(1) << ((bits + 1u) / 2u);
    for (;;) {
        const uint128_t y = (x + n / x) >> 1;
        if (y >= x) return static_cast<std::uint64_t>(x);
        x = y;
    }
}

[[nodiscard]] std::uint32_t exp2_neg_q0_30_exact(std::uint64_t fine_q23) {
    const std::uint64_t idx = fine_q23 >> 23;
    const std::uint64_t int_bits = idx >> 8;
    if (int_bits >= 30ull) return 0u;
    const std::size_t sub_idx = static_cast<std::size_t>(idx & 255ull);
    const std::int64_t w0 = tables::kExp2Q0_30[sub_idx];
    const std::int64_t w1 = tables::kExp2Q0_30[sub_idx + 1];
    const std::int64_t frac = static_cast<std::int64_t>(fine_q23 & ((std::uint64_t{1} << 23) - 1ull));
    const std::int64_t interp = w0 - intk::round_shift_even((w0 - w1) * frac, 23);
    if (interp <= 0) return 0u;
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(interp) >> int_bits);
}

// Integer-only deterministic per-block online adapter for HLN7 v4 combining:
// 1. Sparse log-space bias OGD (AdaGrad per-token step decay on true token +
//    high-probability false positives with p >= 1/256).
// 2. Exact integer probability-space Grid-Bayes mixer blending the adapted LLM
//    with a causally mean-centered Continuous Neural Cache over final hidden
//    states and an exact multi-order (orders 2..8) token suffix matcher.
// All state is strictly per-block so O(1) random-access seek stays intact.
class OnlineProbMixAdapter {
public:
    OnlineProbMixAdapter(std::uint32_t vocab_n, std::size_t block_cap, std::size_t hidden_dim = 576)
        : hidden_dim_(hidden_dim),
          vocab_(vocab_n),
          block_cap_(block_cap),
          bias_(vocab_n, 0),
          cnt_(vocab_n, 0),
          in_active_(vocab_n, 0),
          adapted_(vocab_n, 0),
          llm_freqs_(vocab_n, 0),
          mix_freqs_(vocab_n, 0),
          upd_stamp_(vocab_n, 0),
          sparse_slot_(vocab_n, -1),
          h_hist_(block_cap * hidden_dim, 0),
          sims_(block_cap, 0),
          run_sum_(hidden_dim, 0),
          cur_raw_h_(hidden_dim, 0),
          cur_h_(hidden_dim, 0),
          centered_h_(hidden_dim, 0) {
        active_.reserve(2048);
        fp_tokens_.reserve(256);
        hist_.reserve(block_cap);
        nc_toks_.reserve(block_cap);
        nc_mass_.reserve(block_cap);
        match_toks_.reserve(block_cap);
        match_mass_.reserve(block_cap);
        reset();
    }

    void reset() {
        for (const auto tk : active_) {
            bias_[tk] = 0;
            cnt_[tk] = 0;
            in_active_[tk] = 0;
        }
        active_.clear();
        fp_tokens_.clear();
        hist_.clear();
        std::fill(run_sum_.begin(), run_sum_.end(), 0);
        std::fill(cur_raw_h_.begin(), cur_raw_h_.end(), 0);
        std::fill(cur_h_.begin(), cur_h_.end(), 0);
        has_cur_h_ = false;
        gw_ = kGridPrior;
        nc_toks_.clear();
        nc_mass_.clear();
        nc_total_ = 0;
        has_nc_ = false;
        match_toks_.clear();
        match_mass_.clear();
        match_total_ = 0;
        has_match_ = false;
        has_pending_cdf_ = false;
    }

    void build_cdf(const std::int32_t* raw_logits,
                   const std::int32_t* hidden_q16_15,
                   std::vector<std::uint32_t>& cum_out,
                   const bpe::BpeCanonMask* canon_mask = nullptr) {
        adapted_.assign(raw_logits, raw_logits + vocab_);
        for (const auto tk : active_) {
            adapted_[tk] = intk::add_sat_q16_15(adapted_[tk], bias_[tk]);
        }
        const std::size_t pos = hist_.size();
        if (canon_mask != nullptr) {
            const std::int32_t prev_tok = pos > 0u ? hist_[pos - 1u] : -1;
            masked_logits_to_freqs_q16_15_v4(adapted_.data(), vocab_, *canon_mask, prev_tok, llm_freqs_.data(), kHln7FreqTotalV4);
        } else {
            intk::logits_to_freqs_q16_15_v4(adapted_.data(), vocab_, llm_freqs_.data(), kHln7FreqTotalV4);
        }

        fp_tokens_.clear();
        constexpr std::uint32_t kFpMin = kHln7FreqTotalV4 >> 8;
        for (std::uint32_t v = 0; v < vocab_; ++v) {
            if (llm_freqs_[v] >= kFpMin) fp_tokens_.push_back(v);
        }

        // Causally center and unit-normalize current final hidden state (Q1.14)
        has_cur_h_ = (hidden_q16_15 != nullptr && hidden_dim_ > 0);
        if (has_cur_h_) {
            uint128_t sq = 0;
            for (std::size_t i = 0; i < hidden_dim_; ++i) {
                const std::int32_t hv = hidden_q16_15[i];
                cur_raw_h_[i] = hv;
                const std::int64_t mean = pos > 0 ? (run_sum_[i] / static_cast<std::int64_t>(pos)) : 0;
                const std::int64_t cv = static_cast<std::int64_t>(hv) - mean;
                centered_h_[i] = cv;
                const std::uint64_t acv = cv < 0 ? static_cast<std::uint64_t>(-cv) : static_cast<std::uint64_t>(cv);
                sq += static_cast<uint128_t>(acv) * static_cast<uint128_t>(acv);
            }
            const std::uint64_t norm = isqrt_u128_exact(sq);
            if (norm > 0) {
                for (std::size_t i = 0; i < hidden_dim_; ++i) {
                    const std::int64_t q = (centered_h_[i] * 16384) / static_cast<std::int64_t>(norm);
                    cur_h_[i] = static_cast<std::int16_t>(std::clamp<std::int64_t>(q, -16384, 16384));
                }
            } else {
                std::fill(cur_h_.begin(), cur_h_.end(), 0);
            }
        }

        // Exact multi-order token suffix match (orders 2..8 within current block)
        match_toks_.clear();
        match_mass_.clear();
        match_total_ = 0;
        has_match_ = false;
        if (pos >= 2) {
            static constexpr std::uint64_t kOrdW[9] = {0, 1, 16, 256, 4096, 32768, 262144, 2097152, 16777216};
            for (std::size_t j = 1; j < pos; ++j) {
                int ord = 0;
                while (ord < 8 && j >= static_cast<std::size_t>(ord) + 1 &&
                       pos >= static_cast<std::size_t>(ord) + 1 &&
                       hist_[j - 1 - static_cast<std::size_t>(ord)] == hist_[pos - 1 - static_cast<std::size_t>(ord)]) {
                    ++ord;
                }
                if (ord >= 2) {
                    const std::uint32_t tok = static_cast<std::uint32_t>(hist_[j]);
                    if (llm_freqs_[tok] == 0u) continue;
                    const std::uint64_t w = kOrdW[ord];
                    match_total_ += w;
                    std::int32_t sl = sparse_slot_[tok];
                    if (sl < 0) {
                        sl = static_cast<std::int32_t>(match_toks_.size());
                        sparse_slot_[tok] = sl;
                        match_toks_.push_back(tok);
                        match_mass_.push_back(w);
                    } else {
                        match_mass_[static_cast<std::size_t>(sl)] += w;
                    }
                }
            }
            for (const auto tk : match_toks_) sparse_slot_[tk] = -1;
            has_match_ = (match_total_ > 0);
        }

        // Centered Continuous Neural Cache (pos >= 4)
        nc_toks_.clear();
        nc_mass_.clear();
        nc_total_ = 0;
        has_nc_ = false;
        if (pos >= 4 && has_cur_h_) {
            constexpr std::uint64_t kNcMult = 3403904ull;  // theta=18 * log2(e) * 2^17
            std::int32_t max_sim = -16384;
            for (std::size_t j = 0; j < pos; ++j) {
                const std::int16_t* hj = h_hist_.data() + j * hidden_dim_;
                std::int64_t acc = 0;
                for (std::size_t i = 0; i < hidden_dim_; ++i) {
                    acc += static_cast<std::int64_t>(cur_h_[i]) * static_cast<std::int64_t>(hj[i]);
                }
                const auto s = static_cast<std::int32_t>(acc >> 14);
                sims_[j] = s;
                if (s > max_sim) max_sim = s;
            }
            for (std::size_t j = 0; j < pos; ++j) {
                const std::uint32_t u = exp2_neg_q0_30_exact(static_cast<std::uint64_t>(max_sim - sims_[j]) * kNcMult);
                if (u == 0) continue;
                const std::uint32_t tok = static_cast<std::uint32_t>(hist_[j]);
                if (llm_freqs_[tok] == 0u) continue;
                nc_total_ += u;
                std::int32_t sl = sparse_slot_[tok];
                if (sl < 0) {
                    sl = static_cast<std::int32_t>(nc_toks_.size());
                    sparse_slot_[tok] = sl;
                    nc_toks_.push_back(tok);
                    nc_mass_.push_back(u);
                } else {
                    nc_mass_[static_cast<std::size_t>(sl)] += u;
                }
            }
            for (const auto tk : nc_toks_) sparse_slot_[tk] = -1;
            has_nc_ = (nc_total_ > 0);
        }

        // Posterior-averaged Grid-Bayes probability-space mix weights (Q12)
        std::uint64_t a_nc = 0;
        std::uint64_t a_match = 0;
        if (pos >= 4 && (has_nc_ || has_match_)) {
            std::uint64_t gsum = 0;
            for (int g = 0; g < kGridN; ++g) {
                gsum += gw_[g];
                if (has_nc_) a_nc += gw_[g] * kGridNc[g];
                if (has_match_) a_match += gw_[g] * kGridMatch[g];
            }
            if (gsum > 0) {
                a_nc /= gsum;
                a_match /= gsum;
            }
        }

        const std::uint64_t a_local = a_nc + a_match;
        if (a_local == 0) {
            cum_out[0] = 0;
            for (std::uint32_t v = 0; v < vocab_; ++v) cum_out[v + 1] = cum_out[v] + llm_freqs_[v];
            has_pending_cdf_ = true;
            return;
        }

        const std::uint64_t a_llm = 4096ull - a_local;
        std::uint64_t used = 0;
        std::uint32_t argmax_v = 0;
        std::uint32_t argmax_f = 0;
        for (std::uint32_t v = 0; v < vocab_; ++v) {
            const std::uint32_t lf = llm_freqs_[v];
            if (lf == 0u) {
                mix_freqs_[v] = 0u;
                continue;
            }
            const std::uint32_t f = 1u + static_cast<std::uint32_t>((static_cast<std::uint64_t>(lf - 1u) * a_llm) >> 12);
            mix_freqs_[v] = f;
            used += f;
            if (f > argmax_f) {
                argmax_f = f;
                argmax_v = v;
            }
        }
        const std::uint64_t rem = static_cast<std::uint64_t>(kHln7FreqTotalV4) - used;
        const std::uint64_t nc_budget = has_nc_ ? ((rem * a_nc) / a_local) : 0ull;
        const std::uint64_t match_budget = has_match_ ? (rem - nc_budget) : 0ull;
        std::uint64_t added = 0;
        if (nc_budget > 0 && nc_total_ > 0) {
            for (std::size_t i = 0; i < nc_toks_.size(); ++i) {
                const auto add = static_cast<std::uint32_t>((static_cast<uint128_t>(nc_mass_[i]) * nc_budget) / nc_total_);
                mix_freqs_[nc_toks_[i]] += add;
                added += add;
            }
        }
        if (match_budget > 0 && match_total_ > 0) {
            for (std::size_t i = 0; i < match_toks_.size(); ++i) {
                const auto add = static_cast<std::uint32_t>((static_cast<uint128_t>(match_mass_[i]) * match_budget) / match_total_);
                mix_freqs_[match_toks_[i]] += add;
                added += add;
            }
        }
        if (rem > added) {
            mix_freqs_[argmax_v] += static_cast<std::uint32_t>(rem - added);
        }
        cum_out[0] = 0;
        for (std::uint32_t v = 0; v < vocab_; ++v) cum_out[v + 1] = cum_out[v] + mix_freqs_[v];
        has_pending_cdf_ = true;
    }

    void observe(std::int32_t tok) {
        if (!has_pending_cdf_) {
            throw std::logic_error("OnlineProbMixAdapter::observe() called without a preceding build_cdf()");
        }
        has_pending_cdf_ = false;
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_) return;
        const auto y = static_cast<std::uint32_t>(tok);
        const std::size_t pos = hist_.size();

        // 1. Update exact integer Grid-Bayes posterior with 1/128 Fixed-Share
        if (pos >= 4 && (has_nc_ || has_match_)) {
            const std::uint32_t p_llm_y = llm_freqs_[y];
            std::uint32_t p_nc_y = 0;
            if (has_nc_ && nc_total_ > 0) {
                for (std::size_t i = 0; i < nc_toks_.size(); ++i) {
                    if (nc_toks_[i] == y) {
                        p_nc_y = static_cast<std::uint32_t>((static_cast<uint128_t>(nc_mass_[i]) * kHln7FreqTotalV4) / nc_total_);
                        break;
                    }
                }
            }
            std::uint32_t p_m_y = 0;
            if (has_match_ && match_total_ > 0) {
                for (std::size_t i = 0; i < match_toks_.size(); ++i) {
                    if (match_toks_[i] == y) {
                        p_m_y = static_cast<std::uint32_t>((static_cast<uint128_t>(match_mass_[i]) * kHln7FreqTotalV4) / match_total_);
                        break;
                    }
                }
            }
            std::array<std::uint64_t, kGridN> ngw{};
            std::uint64_t nsum = 0;
            for (int g = 0; g < kGridN; ++g) {
                const std::uint64_t gn = has_nc_ ? kGridNc[g] : 0u;
                const std::uint64_t gm = has_match_ ? kGridMatch[g] : 0u;
                const std::uint64_t gl = 4096ull - gn - gm;
                const std::uint32_t pg = std::max<std::uint32_t>(
                    1u, static_cast<std::uint32_t>((gl * p_llm_y + gn * p_nc_y + gm * p_m_y) >> 12));
                ngw[g] = (gw_[g] * pg) >> 12;
                nsum += ngw[g];
            }
            if (nsum > 0) {
                for (int g = 0; g < kGridN; ++g) {
                    const std::uint64_t norm = (ngw[g] * 4096ull) / nsum;
                    gw_[g] = ((127ull * norm + kGridPrior[g]) >> 7);
                    if (gw_[g] < 4ull) gw_[g] = 4ull;
                }
            }
        }

        // 2. Sparse log-space bias OGD (AdaGrad per-token step decay on y + active + FPs)
        ++cur_stamp_;
        if (cur_stamp_ == 0) {
            std::fill(upd_stamp_.begin(), upd_stamp_.end(), 0u);
            cur_stamp_ = 1;
        }
        constexpr std::int64_t kEtaQ15 = 8192;  // 0.250 in Q16.15
        constexpr std::uint32_t kFpMin = kHln7FreqTotalV4 >> 8;
        const auto upd = [&](std::uint32_t tk, bool is_y) {
            const std::uint32_t p = llm_freqs_[tk];
            if (!is_y && p < kFpMin) return;
            if (!in_active_[tk]) {
                in_active_[tk] = 1;
                active_.push_back(tk);
            }
            if (is_y && cnt_[tk] < 65535u) ++cnt_[tk];
            const std::int64_t err = is_y ? (static_cast<std::int64_t>(kHln7FreqTotalV4) - static_cast<std::int64_t>(p))
                                          : -static_cast<std::int64_t>(p);
            std::int64_t step = (kEtaQ15 * err) >> 24;
            if (cnt_[tk] > 1u) {
                step = (step * 8) / (7 + std::min<int>(cnt_[tk], 64));
            }
            const std::int64_t nb = static_cast<std::int64_t>(bias_[tk]) + step;
            bias_[tk] = static_cast<std::int32_t>(std::clamp<std::int64_t>(nb, -5 * 32768, 5 * 32768));
        };
        upd_stamp_[y] = cur_stamp_;
        upd(y, true);
        const std::size_t an = active_.size();
        for (std::size_t ai = 0; ai < an; ++ai) {
            const auto tk = active_[ai];
            if (upd_stamp_[tk] == cur_stamp_) continue;
            upd_stamp_[tk] = cur_stamp_;
            upd(tk, false);
        }
        for (const auto tk : fp_tokens_) {
            if (upd_stamp_[tk] == cur_stamp_) continue;
            upd_stamp_[tk] = cur_stamp_;
            upd(tk, false);
        }

        // 3. Append token & centered hidden state to per-block history
        if (pos < block_cap_) {
            if (has_cur_h_) {
                for (std::size_t i = 0; i < hidden_dim_; ++i) run_sum_[i] += cur_raw_h_[i];
                std::copy(cur_h_.begin(), cur_h_.end(), h_hist_.data() + pos * hidden_dim_);
            }
            hist_.push_back(tok);
        }
    }

private:
    static constexpr int kGridN = 8;
    static constexpr std::array<std::uint32_t, kGridN> kGridNc    = {0, 64, 192, 384,   0,    0,    0, 128};
    static constexpr std::array<std::uint32_t, kGridN> kGridMatch = {0,  0,   0,   0, 256, 1024, 3584, 384};
    static constexpr std::array<std::uint64_t, kGridN> kGridPrior = {3276, 256, 128, 64, 128, 112, 64, 68};

    std::size_t hidden_dim_;
    std::uint32_t vocab_;
    std::size_t block_cap_;
    std::vector<std::int32_t> bias_;
    std::vector<std::uint16_t> cnt_;
    std::vector<std::uint8_t> in_active_;
    std::vector<std::uint32_t> active_;
    std::vector<std::uint32_t> fp_tokens_;
    std::vector<std::int32_t> adapted_;
    std::vector<std::uint32_t> llm_freqs_;
    std::vector<std::uint32_t> mix_freqs_;
    std::vector<std::uint32_t> upd_stamp_;
    std::uint32_t cur_stamp_ = 0;
    std::vector<std::int32_t> sparse_slot_;
    std::vector<std::int32_t> hist_;
    std::vector<std::int16_t> h_hist_;
    std::vector<std::int32_t> sims_;
    std::vector<std::int64_t> run_sum_;
    std::vector<std::int32_t> cur_raw_h_;
    std::vector<std::int16_t> cur_h_;
    std::vector<std::int64_t> centered_h_;
    bool has_cur_h_ = false;
    std::array<std::uint64_t, kGridN> gw_ = kGridPrior;
    std::vector<std::uint32_t> nc_toks_;
    std::vector<std::uint64_t> nc_mass_;
    std::uint64_t nc_total_ = 0;
    bool has_nc_ = false;
    std::vector<std::uint32_t> match_toks_;
    std::vector<std::uint64_t> match_mass_;
    std::uint64_t match_total_ = 0;
    bool has_match_ = false;
    bool has_pending_cdf_ = false;
};

std::string sha256_hex(const std::vector<std::uint8_t>& data) {
    const auto digest = halo::crypto::sha256(data);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

[[nodiscard]] unsigned hdet1_threads_env() {
    const char* v = std::getenv("HDET1_THREADS");
    if (v == nullptr || v[0] == '\0') return 1;
    char* end = nullptr;
    const auto n = std::strtoul(v, &end, 10);
    return (end == v || n == 0) ? 1u : static_cast<unsigned>(std::min<unsigned long>(n, 64ul));
}

}  // namespace

std::vector<std::uint8_t> hln6_encode_bytes(DetSession& session, const std::vector<std::uint8_t>& raw, int block, HiddenObserver* observer) {
    if (block <= 0) block = 1024;
    const auto tokens = session.tokenize(bytes_to_string(raw));
    if (string_to_bytes(session.detokenize(tokens)) != raw) throw std::runtime_error("HDET1 tokenizer is not byte-exact for this input");
    struct TapRestore {
        DetSession& s;
        int prev;
        bool active;
        ~TapRestore() {
            if (active) s.set_tap_layer(prev);
        }
    } tap_restore{session, session.tap_layer(), observer != nullptr};
    if (observer) session.set_tap_layer(observer->tap_layer());  // the next block reset() refreshes the tap buffer
    if (observer) observer->on_begin(tokens, block);
    const int tap_layer = observer ? observer->tap_layer() : -1;
    struct Interval { std::uint32_t lo; std::uint32_t freq; };
    const std::size_t block_n = tokens.empty() ? 0 : (tokens.size() + static_cast<std::size_t>(block) - 1u) / static_cast<std::size_t>(block);
    std::vector<std::vector<Interval>> by_block(block_n);
    const auto encode_block = [&](DetSession& s, std::size_t b) {
        const std::size_t start = b * static_cast<std::size_t>(block);
        const std::size_t end = std::min(tokens.size(), start + static_cast<std::size_t>(block));
        auto& out = by_block[b];
        out.reserve(end - start);
        s.reset();
        const std::int32_t* logits = s.logits_i32();
        for (std::size_t i = start; i < end; ++i) {
            if (observer) observer->on_state(i, s.hidden_final_q16_15(), tap_layer >= 0 ? s.hidden_tap_q16_15() : nullptr);
            const auto& cum = s.cumulative_table(logits);
            validate_cumulative(cum, s.vocab_n());
            const std::int32_t tok = tokens[i];
            if (tok < 0 || static_cast<std::uint32_t>(tok) >= s.vocab_n()) throw std::runtime_error("HDET1 token out of vocab");
            const auto idx = static_cast<std::size_t>(tok);
            out.push_back({cum[idx], cum[idx + 1] - cum[idx]});
            if (i + 1 < end) logits = s.step(tok);
        }
    };

    // HDET1_THREADS is a total budget: block-level workers get the outer
    // split and each block worker hands the remainder to the deterministic
    // matvec/attention pool (intk::ScopedWorkerThreads). The single-threaded
    // and single-block paths keep the full budget for the inner pool.
    const unsigned total_threads = hdet1_threads_env();
    const unsigned workers = std::min<unsigned>(total_threads, static_cast<unsigned>(std::max<std::size_t>(1, block_n)));
    if (workers <= 1 || block_n <= 1) {
        for (std::size_t b = 0; b < block_n; ++b) encode_block(session, b);
    } else {
        std::atomic<std::size_t> next{0};
        std::mutex error_mu;
        std::exception_ptr error;
        std::vector<std::thread> threads;
        threads.reserve(workers);
        const unsigned inner = std::max(1u, total_threads / workers);
        for (unsigned w = 0; w < workers; ++w) {
            threads.emplace_back([&, w, inner] {
                const halo::hdet1::intk::ScopedWorkerThreads scoped_workers(inner);
                DetSession local;
                DetSession& s = w == 0 ? session : local;
                if (w != 0) {
                    s.set_tap_layer(tap_layer);
                    s.load(session.model_path());
                }
                try {
                    for (;;) {
                        const std::size_t b = next.fetch_add(1);
                        if (b >= block_n) break;
                        encode_block(s, b);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mu);
                    if (!error) error = std::current_exception();
                }
            });
        }
        for (auto& t : threads) t.join();
        if (error) std::rethrow_exception(error);
    }

    std::vector<Interval> intervals;
    intervals.reserve(tokens.size());
    for (const auto& part : by_block) intervals.insert(intervals.end(), part.begin(), part.end());

    RansEncoder enc(kHln6RansBits);
    for (std::size_t i = intervals.size(); i-- > 0;) enc.encode(intervals[i].lo, intervals[i].freq);
    const auto payload = enc.finish();

    std::vector<std::uint8_t> out;
    out.reserve(4 + 1 + 8 + 8 + 8 + payload.size());
    out.insert(out.end(), kMagic, kMagic + 4);
    out.push_back(kHln6DetSpecVersion);
    write_u64(out, raw.size());
    write_u64(out, tokens.size());
    write_u64(out, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<std::uint8_t> hln6_decode_bytes(DetSession& session, const std::vector<std::uint8_t>& blob, int block) {
    if (blob.size() >= 4 && std::equal(kMagicV7, kMagicV7 + 4, blob.begin())) {
        return hln7_decode_bytes(session, blob);
    }
    if (block <= 0) block = 1024;
    if (blob.size() < 4 + 1 + 8 + 8 + 8 || !std::equal(kMagic, kMagic + 4, blob.begin())) throw std::runtime_error("not an HLN6 blob");
    std::size_t off = 4;
    const std::uint8_t version = blob[off++];
    if (version != 1 && version != kHln6DetSpecVersion) throw std::runtime_error("unsupported HLN6 det spec version");
    const std::uint64_t raw_size = read_u64(blob, off);
    const std::uint64_t token_count = read_u64(blob, off);
    const std::uint64_t payload_size = read_u64(blob, off);
    if (payload_size != blob.size() - off) throw std::runtime_error("bad HLN6 payload length");
    std::vector<std::uint8_t> payload(blob.begin() + static_cast<std::ptrdiff_t>(off), blob.end());

    RansDecoder dec(payload, kHln6RansBits);
    std::vector<std::int32_t> tokens;
    tokens.reserve(static_cast<std::size_t>(token_count));

    for (std::size_t start = 0; start < static_cast<std::size_t>(token_count); start += static_cast<std::size_t>(block)) {
        const std::size_t end = std::min(static_cast<std::size_t>(token_count), start + static_cast<std::size_t>(block));
        session.reset();
        const std::int32_t* logits = session.logits_i32();
        for (std::size_t i = start; i < end; ++i) {
            const auto& cum = session.cumulative_table(logits);
            validate_cumulative(cum, session.vocab_n());
            const std::uint32_t sym = dec.decode(cum);
            if (sym >= session.vocab_n()) throw std::runtime_error("decoded HDET1 token out of vocab");
            const auto tok = static_cast<std::int32_t>(sym);
            tokens.push_back(tok);
            if (i + 1 < end) logits = session.step(tok);
        }
    }
    dec.finish();

    const auto raw = string_to_bytes(session.detokenize(tokens));
    if (raw.size() != raw_size) throw std::runtime_error("decoded HLN6 raw length mismatch");
    return raw;
}

namespace {

struct Hln7Header {
    std::uint8_t version = 0;
    std::uint8_t flags = 0;
    std::uint32_t block_tokens = 0;
    std::uint64_t raw_size = 0;
    std::uint64_t token_count = 0;
    std::uint32_t block_count = 0;
    std::vector<std::uint32_t> block_sizes;
    std::vector<std::uint32_t> block_raw_sizes;  // populated when flags & kHln7FlagByteIndex
    std::size_t payload_offset = 0;
};

Hln7Header parse_hln7_header(const std::vector<std::uint8_t>& blob) {
    if (blob.size() < 4 + 1 + 1 + 4 + 8 + 8 + 4 || !std::equal(kMagicV7, kMagicV7 + 4, blob.begin())) {
        throw std::runtime_error("not an HLN7 blob");
    }
    Hln7Header h;
    std::size_t off = 4;
    h.version = blob[off++];
    if (h.version != kHln7DetSpecVersion) throw std::runtime_error("unsupported HLN7 det spec version");
    h.flags = blob[off++];
    constexpr std::uint8_t kKnownFlags = kHln7FlagOnlineAdapt | kHln7FlagByteIndex | kHln7FlagV4 | kHln7FlagCanonBpe | kHln7FlagQuarotKv;
    if ((h.flags & ~kKnownFlags) != 0) throw std::runtime_error("unsupported HLN7 flags");
    h.block_tokens = read_u32(blob, off);
    if (h.block_tokens == 0 || h.block_tokens > 4095u) throw std::runtime_error("invalid HLN7 block_tokens");
    h.raw_size = read_u64(blob, off);
    h.token_count = read_u64(blob, off);
    h.block_count = read_u32(blob, off);
    const std::uint64_t expected_blocks = h.token_count == 0 ? 0 : (h.token_count + h.block_tokens - 1u) / h.block_tokens;
    if (h.block_count != expected_blocks) throw std::runtime_error("HLN7 block_count mismatch");
    const bool has_byte_index = (h.flags & kHln7FlagByteIndex) != 0;
    const bool is_v4 = (h.flags & kHln7FlagV4) != 0;
    h.block_sizes.resize(h.block_count);
    std::uint64_t total_payload = 0;
    if (is_v4) {
        for (std::uint32_t b = 0; b < h.block_count; ++b) {
            h.block_sizes[b] = read_varu32(blob, off);
            total_payload += h.block_sizes[b];
        }
        if (has_byte_index) {
            h.block_raw_sizes.resize(h.block_count);
            std::uint64_t total_raw = 0;
            for (std::uint32_t b = 0; b < h.block_count; ++b) {
                h.block_raw_sizes[b] = read_varu32(blob, off);
                total_raw += h.block_raw_sizes[b];
            }
            if (total_raw != h.raw_size) throw std::runtime_error("HLN7 block raw size directory mismatch");
        }
    } else {
        const std::size_t dir_bytes = static_cast<std::size_t>(h.block_count) * (has_byte_index ? 8u : 4u);
        if (off + dir_bytes > blob.size()) throw std::runtime_error("truncated HLN7 block directory");
        for (std::uint32_t b = 0; b < h.block_count; ++b) {
            h.block_sizes[b] = read_u32(blob, off);
            total_payload += h.block_sizes[b];
        }
        if (has_byte_index) {
            h.block_raw_sizes.resize(h.block_count);
            std::uint64_t total_raw = 0;
            for (std::uint32_t b = 0; b < h.block_count; ++b) {
                h.block_raw_sizes[b] = read_u32(blob, off);
                total_raw += h.block_raw_sizes[b];
            }
            if (total_raw != h.raw_size) throw std::runtime_error("HLN7 block raw size directory mismatch");
        }
    }
    h.payload_offset = off;
    if (total_payload != blob.size() - off) throw std::runtime_error("bad HLN7 block payload total length");
    return h;
}

}  // namespace

std::vector<std::uint8_t> hln7_encode_bytes(
    DetSession& session,
    const std::vector<std::uint8_t>& raw,
    int block,
    bool online_adapt,
    HiddenObserver* observer,
    bool quarot_kv) {
    if (block <= 0) block = 1024;
    if (block > 4095) throw std::runtime_error("HLN7 block size exceeds 4095 tokens");
    const auto tokens = session.tokenize(bytes_to_string(raw));
    if (string_to_bytes(session.detokenize(tokens)) != raw) throw std::runtime_error("HDET2 tokenizer is not byte-exact for this input");

    struct TapRestore {
        DetSession& s;
        int prev;
        bool active;
        ~TapRestore() {
            if (active) s.set_tap_layer(prev);
        }
    } tap_restore{session, session.tap_layer(), observer != nullptr};
    if (observer) session.set_tap_layer(observer->tap_layer());
    if (observer) observer->on_begin(tokens, block);
    const int tap_layer = observer ? observer->tap_layer() : -1;

    struct Interval { std::uint32_t lo; std::uint32_t freq; };
    const std::size_t block_sz = static_cast<std::size_t>(block);
    const std::size_t block_n = tokens.empty() ? 0 : (tokens.size() + block_sz - 1u) / block_sz;
    std::vector<std::vector<std::uint8_t>> block_payloads(block_n);
    const bool use_quarot = quarot_kv || quarot_kv_enabled();

    const bpe::BpeCanonMask* canon_mask = nullptr;
    if (canon_bpe_enabled()) {
        const auto* candidate = bpe::find_or_build_canon_mask(session.vocab(), session.model_path());
        if (candidate != nullptr && candidate->verify_sequence(tokens, block_sz)) {
            canon_mask = candidate;
        }
    }

    if (block_n > 0) {
        auto& eng = session.standalone_engine();
        const std::uint32_t vocab_n = session.vocab_n();
        const std::size_t batch_cap = std::min(block_n, hdet2_batch_env(&eng, block_sz + 1u, use_quarot));
        auto batch_state = eng.make_batch_state(batch_cap, block_sz + 1u, use_quarot);
        std::vector<OnlineProbMixAdapter> adapters;
        if (online_adapt) {
            adapters.reserve(batch_cap);
            for (std::size_t i = 0; i < batch_cap; ++i) adapters.emplace_back(vocab_n, block_sz, session.hidden_dim());
        }
        std::vector<std::vector<std::uint32_t>> lane_cums(batch_cap, std::vector<std::uint32_t>(vocab_n + 1, 0));
        std::vector<std::uint8_t> lane_active(batch_cap, 0);
        std::vector<std::int32_t> lane_prev_tokens(batch_cap, -1);
        std::vector<std::int32_t> step_tokens(batch_cap, 0);
        std::vector<std::vector<Interval>> wave_intervals(batch_cap);

        struct CdfJob {
            const standalone::Engine* eng;
            const standalone::Engine::BatchState* st;
            std::vector<OnlineProbMixAdapter>* adapters;
            std::vector<std::vector<std::uint32_t>>* cums;
            const std::uint8_t* active_mask;
            const std::int32_t* prev_tokens;
            const bpe::BpeCanonMask* canon_mask;
            std::uint32_t vocab_n;
            bool online_adapt;
        };
        auto cdf_job_fn = [](std::size_t begin, std::size_t end, void* ctx) {
            const intk::ScopedWorkerThreads serial_lane(1);
            auto& j = *static_cast<CdfJob*>(ctx);
            for (std::size_t lane = begin; lane < end; ++lane) {
                if (!j.active_mask[lane]) continue;
                const std::int32_t* raw_logits = j.eng->batch_logits_i32(*j.st, lane);
                if (j.online_adapt) {
                    const std::int32_t* hidden = j.eng->batch_hidden_final_q16_15(*j.st, lane);
                    (*j.adapters)[lane].build_cdf(raw_logits, hidden, (*j.cums)[lane], j.canon_mask);
                } else if (j.canon_mask != nullptr) {
                    masked_logits_to_cdf_q16_15_v4(raw_logits, j.vocab_n, *j.canon_mask, j.prev_tokens[lane], (*j.cums)[lane].data(), kHln7FreqTotalV4);
                } else {
                    intk::logits_to_cdf_q16_15_v4(raw_logits, j.vocab_n, (*j.cums)[lane].data(), kHln7FreqTotalV4);
                }
            }
        };

        const bool use_spec = spec_decode_enabled();
        bool try_gpu_v4 = (!online_adapt && observer == nullptr && intk::cuda_enabled());
        intk::CudaCanonMaskDesc gpu_cm_desc{};
        const intk::CudaCanonMaskDesc* gpu_cm_ptr = nullptr;
        if (try_gpu_v4 && canon_mask != nullptr) {
            gpu_cm_desc = make_cuda_canon_mask_desc(*canon_mask);
            gpu_cm_ptr = &gpu_cm_desc;
        }
        std::vector<std::uint32_t> gpu_v4_inputs;
        std::vector<intk::CudaV4CodeResult> gpu_v4_out;
        std::vector<std::vector<std::uint32_t>> causal_cums;
        std::vector<std::size_t> causal_slot_lanes;
        std::vector<std::int32_t> causal_slot_tokens;
        std::vector<std::int32_t> causal_slot_prev_tokens;
        std::vector<std::size_t> lane_slot_begin(batch_cap, 0);
        std::vector<std::size_t> lane_slot_count(batch_cap, 0);
        const std::int32_t bos = eng.bos_token();

        struct CausalCdfJob {
            const standalone::Engine* eng;
            const standalone::Engine::BatchState* st;
            std::vector<std::vector<std::uint32_t>>* cums;
            const std::int32_t* prev_tokens;
            const bpe::BpeCanonMask* canon_mask;
            std::uint32_t vocab_n;
        };
        auto causal_cdf_fn = [](std::size_t begin, std::size_t end, void* ctx) {
            const intk::ScopedWorkerThreads serial_lane(1);
            auto& j = *static_cast<CausalCdfJob*>(ctx);
            for (std::size_t slot = begin; slot < end; ++slot) {
                const std::int32_t* raw_logits = j.eng->batch_logits_i32(*j.st, slot);
                if (j.canon_mask != nullptr) {
                    masked_logits_to_cdf_q16_15_v4(raw_logits, j.vocab_n, *j.canon_mask, j.prev_tokens[slot], (*j.cums)[slot].data(), kHln7FreqTotalV4);
                } else {
                    intk::logits_to_cdf_q16_15_v4(raw_logits, j.vocab_n, (*j.cums)[slot].data(), kHln7FreqTotalV4);
                }
            }
        };

        for (std::size_t wave_start = 0; wave_start < block_n; wave_start += batch_cap) {
            const std::size_t active = std::min(batch_cap, block_n - wave_start);
            std::size_t max_len = 0;
            for (std::size_t lane = 0; lane < active; ++lane) {
                const std::size_t start = (wave_start + lane) * block_sz;
                const std::size_t len = std::min(block_sz, tokens.size() - start);
                if (len > max_len) max_len = len;
                wave_intervals[lane].clear();
                wave_intervals[lane].reserve(len);
                if (online_adapt) adapters[lane].reset();
            }
            if (use_spec && active < 8u) {
                // Encode-side causal prefill: saturate VNNI/AVX2 GEMM tiles by
                // forwarding K consecutive tokens per block in a single weight pass.
                const std::size_t chunk_k = std::max<std::size_t>(1u, 16u / active);
                eng.clear_batch(*batch_state, active);
                for (std::size_t pos = 0; pos < max_len; pos += chunk_k) {
                    causal_slot_lanes.clear();
                    causal_slot_tokens.clear();
                    causal_slot_prev_tokens.clear();
                    for (std::size_t lane = 0; lane < active; ++lane) {
                        const std::size_t start = (wave_start + lane) * block_sz;
                        const std::size_t len = std::min(block_sz, tokens.size() - start);
                        if (pos >= len) {
                            lane_slot_begin[lane] = 0;
                            lane_slot_count[lane] = 0;
                            continue;
                        }
                        const std::size_t k = std::min(chunk_k, len - pos);
                        lane_slot_begin[lane] = causal_slot_tokens.size();
                        lane_slot_count[lane] = k;
                        for (std::size_t j = 0; j < k; ++j) {
                            const std::size_t tpos = pos + j;
                            const std::int32_t prev_tok = (tpos == 0) ? -1 : tokens[start + tpos - 1u];
                            const std::int32_t in_tok = (tpos == 0) ? bos : prev_tok;
                            if (in_tok < 0 || static_cast<std::uint32_t>(in_tok) >= vocab_n) {
                                throw std::runtime_error("HDET2 token out of vocab");
                            }
                            causal_slot_lanes.push_back(lane);
                            causal_slot_tokens.push_back(in_tok);
                            causal_slot_prev_tokens.push_back(prev_tok);
                        }
                    }
                    const std::size_t total_slots = causal_slot_tokens.size();
                    if (total_slots == 0) break;
                    if (try_gpu_v4) {
                        gpu_v4_inputs.resize(total_slots);
                        gpu_v4_out.resize(total_slots);
                        for (std::size_t lane = 0; lane < active; ++lane) {
                            const std::size_t cnt = lane_slot_count[lane];
                            const std::size_t start = (wave_start + lane) * block_sz;
                            const std::size_t base = lane_slot_begin[lane];
                            for (std::size_t j = 0; j < cnt; ++j) {
                                const std::int32_t tok = tokens[start + pos + j];
                                if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_n) {
                                    throw std::runtime_error("HDET2 token out of vocab");
                                }
                                gpu_v4_inputs[base + j] = static_cast<std::uint32_t>(tok);
                            }
                        }
                        if (eng.step_causal_batch_multi_v4_code(*batch_state, causal_slot_lanes.data(),
                                                                causal_slot_tokens.data(), total_slots,
                                                                gpu_cm_ptr, causal_slot_prev_tokens.data(),
                                                                gpu_v4_inputs.data(), kHln7FreqTotalV4,
                                                                false, gpu_v4_out.data())) {
                            for (std::size_t lane = 0; lane < active; ++lane) {
                                const std::size_t cnt = lane_slot_count[lane];
                                const std::size_t base = lane_slot_begin[lane];
                                for (std::size_t j = 0; j < cnt; ++j) {
                                    const auto& r = gpu_v4_out[base + j];
                                    if (r.freq == 0) throw std::runtime_error("HDET zero-frequency token");
                                    wave_intervals[lane].push_back({r.lo, r.freq});
                                }
                            }
                            continue;
                        }
                        if (pos > 0u) {
                            throw std::runtime_error("HDET2 mid-wave GPU v4 causal encode failed (cannot fall back to unpopulated CPU KV cache)");
                        }
                        try_gpu_v4 = false;
                    }
                    eng.step_causal_batch_multi(*batch_state, causal_slot_lanes.data(), causal_slot_tokens.data(), total_slots);

                    if (!online_adapt) {
                        if (causal_cums.size() < total_slots) {
                            const std::size_t old = causal_cums.size();
                            causal_cums.resize(total_slots);
                            for (std::size_t s = old; s < total_slots; ++s) causal_cums[s].assign(vocab_n + 1u, 0);
                        }
                        if (total_slots > 1u) {
                            CausalCdfJob job{&eng, batch_state.get(), &causal_cums, causal_slot_prev_tokens.data(), canon_mask, vocab_n};
                            intk::parallel_for(total_slots, causal_cdf_fn, &job);
                        } else if (canon_mask != nullptr) {
                            masked_logits_to_cdf_q16_15_v4(eng.batch_logits_i32(*batch_state, 0), vocab_n, *canon_mask, causal_slot_prev_tokens[0], causal_cums[0].data(), kHln7FreqTotalV4);
                        } else {
                            intk::logits_to_cdf_q16_15_v4(eng.batch_logits_i32(*batch_state, 0), vocab_n, causal_cums[0].data(), kHln7FreqTotalV4);
                        }
                        for (std::size_t lane = 0; lane < active; ++lane) {
                            const std::size_t cnt = lane_slot_count[lane];
                            if (cnt == 0) continue;
                            const std::size_t start = (wave_start + lane) * block_sz;
                            const std::size_t base = lane_slot_begin[lane];
                            for (std::size_t j = 0; j < cnt; ++j) {
                                const std::size_t slot = base + j;
                                const std::size_t tok_idx = start + pos + j;
                                if (observer) {
                                    observer->on_state(tok_idx, eng.batch_hidden_final_q16_15(*batch_state, slot),
                                                       tap_layer >= 0 ? eng.batch_hidden_tap_q16_15(*batch_state, slot) : nullptr);
                                }
                                const auto& cum = causal_cums[slot];
                                if (cum.size() != static_cast<std::size_t>(vocab_n) + 1u || cum.front() != 0 || cum.back() != kHln7FreqTotalV4) {
                                    throw std::runtime_error("HDET cumulative table has wrong total");
                                }
                                const std::int32_t tok = tokens[tok_idx];
                                if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_n) throw std::runtime_error("HDET2 token out of vocab");
                                const auto idx = static_cast<std::size_t>(tok);
                                const std::uint32_t freq = cum[idx + 1u] - cum[idx];
                                if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
                                wave_intervals[lane].push_back({cum[idx], freq});
                            }
                        }
                    } else {
                        // OnlineProbMixAdapter is sequential within each block and independent across blocks.
                        struct AdaptLaneJob {
                            const standalone::Engine* eng;
                            const standalone::Engine::BatchState* st;
                            std::vector<OnlineProbMixAdapter>* adapters;
                            std::vector<std::vector<std::uint32_t>>* lane_cums;
                            std::vector<std::vector<Interval>>* wave_intervals;
                            const std::vector<std::int32_t>* tokens;
                            const std::size_t* lane_slot_begin;
                            const std::size_t* lane_slot_count;
                            const bpe::BpeCanonMask* canon_mask;
                            std::size_t wave_start;
                            std::size_t block_sz;
                            std::size_t pos;
                            std::uint32_t vocab_n;
                            HiddenObserver* observer;
                            int tap_layer;
                            bool parallel_lanes;
                        };
                        auto adapt_lane_fn = [](std::size_t begin, std::size_t end, void* ctx) {
                            auto& j = *static_cast<AdaptLaneJob*>(ctx);
                            std::unique_ptr<intk::ScopedWorkerThreads> serial;
                            if (j.parallel_lanes) serial = std::make_unique<intk::ScopedWorkerThreads>(1);
                            for (std::size_t lane = begin; lane < end; ++lane) {
                                const std::size_t cnt = j.lane_slot_count[lane];
                                if (cnt == 0) continue;
                                const std::size_t start = (j.wave_start + lane) * j.block_sz;
                                const std::size_t base = j.lane_slot_begin[lane];
                                auto& cum = (*j.lane_cums)[lane];
                                auto& adapter = (*j.adapters)[lane];
                                auto& out_ivs = (*j.wave_intervals)[lane];
                                for (std::size_t s = 0; s < cnt; ++s) {
                                    const std::size_t slot = base + s;
                                    const std::size_t tok_idx = start + j.pos + s;
                                    const std::int32_t* raw_logits = j.eng->batch_logits_i32(*j.st, slot);
                                    const std::int32_t* hidden = j.eng->batch_hidden_final_q16_15(*j.st, slot);
                                    if (j.observer) {
                                        j.observer->on_state(tok_idx, hidden,
                                                             j.tap_layer >= 0 ? j.eng->batch_hidden_tap_q16_15(*j.st, slot) : nullptr);
                                    }
                                    adapter.build_cdf(raw_logits, hidden, cum, j.canon_mask);
                                    if (cum.size() != static_cast<std::size_t>(j.vocab_n) + 1u || cum.front() != 0 || cum.back() != kHln7FreqTotalV4) {
                                        throw std::runtime_error("HDET cumulative table has wrong total");
                                    }
                                    const std::int32_t tok = (*j.tokens)[tok_idx];
                                    if (tok < 0 || static_cast<std::uint32_t>(tok) >= j.vocab_n) throw std::runtime_error("HDET2 token out of vocab");
                                    const auto idx = static_cast<std::size_t>(tok);
                                    const std::uint32_t freq = cum[idx + 1u] - cum[idx];
                                    if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
                                    out_ivs.push_back({cum[idx], freq});
                                    adapter.observe(tok);
                                }
                            }
                        };
                        const bool par = active > 1u && observer == nullptr;
                        AdaptLaneJob ajob{&eng, batch_state.get(), &adapters, &lane_cums, &wave_intervals,
                                          &tokens, lane_slot_begin.data(), lane_slot_count.data(), canon_mask,
                                          wave_start, block_sz, pos, vocab_n, observer, tap_layer, par};
                        if (par) intk::parallel_for(active, adapt_lane_fn, &ajob);
                        else adapt_lane_fn(0, active, &ajob);
                    }
                }
            } else {
                bool gpu_v4_done = false;
                if (try_gpu_v4 && max_len > 0) {
                    gpu_v4_inputs.resize(active);
                    gpu_v4_out.resize(active);
                    std::fill(lane_prev_tokens.begin(), lane_prev_tokens.begin() + static_cast<std::ptrdiff_t>(active), -1);
                    for (std::size_t lane = 0; lane < active; ++lane) {
                        const std::size_t start = (wave_start + lane) * block_sz;
                        const std::int32_t tok0 = tokens[start];
                        if (tok0 < 0 || static_cast<std::uint32_t>(tok0) >= vocab_n) {
                            throw std::runtime_error("HDET2 token out of vocab");
                        }
                        gpu_v4_inputs[lane] = static_cast<std::uint32_t>(tok0);
                    }
                    if (eng.reset_batch_v4_code(*batch_state, active, gpu_cm_ptr, lane_prev_tokens.data(),
                                                gpu_v4_inputs.data(), kHln7FreqTotalV4, false, gpu_v4_out.data())) {
                        for (std::size_t lane = 0; lane < active; ++lane) {
                            if (gpu_v4_out[lane].freq == 0) throw std::runtime_error("HDET zero-frequency token");
                            wave_intervals[lane].push_back({gpu_v4_out[lane].lo, gpu_v4_out[lane].freq});
                            lane_prev_tokens[lane] = static_cast<std::int32_t>(gpu_v4_inputs[lane]);
                        }
                        for (std::size_t pos = 1; pos < max_len; ++pos) {
                            std::size_t step_count = 0;
                            for (std::size_t lane = 0; lane < active; ++lane) {
                                const std::size_t start = (wave_start + lane) * block_sz;
                                const std::size_t len = std::min(block_sz, tokens.size() - start);
                                if (pos < len) {
                                    const std::int32_t tok = tokens[start + pos];
                                    if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_n) {
                                        throw std::runtime_error("HDET2 token out of vocab");
                                    }
                                    step_tokens[lane] = lane_prev_tokens[lane];
                                    gpu_v4_inputs[lane] = static_cast<std::uint32_t>(tok);
                                    step_count = lane + 1u;
                                }
                            }
                            if (step_count == 0) break;
                            if (!eng.step_batch_v4_code(*batch_state, step_tokens.data(), step_count, gpu_cm_ptr,
                                                        lane_prev_tokens.data(), gpu_v4_inputs.data(),
                                                        kHln7FreqTotalV4, false, gpu_v4_out.data())) {
                                throw std::runtime_error("GPU-resident v4 encode step failed");
                            }
                            for (std::size_t lane = 0; lane < step_count; ++lane) {
                                if (gpu_v4_out[lane].freq == 0) throw std::runtime_error("HDET zero-frequency token");
                                wave_intervals[lane].push_back({gpu_v4_out[lane].lo, gpu_v4_out[lane].freq});
                                lane_prev_tokens[lane] = static_cast<std::int32_t>(gpu_v4_inputs[lane]);
                            }
                        }
                        gpu_v4_done = true;
                    }
                }
                if (!gpu_v4_done) {
                eng.reset_batch(*batch_state, active);
                std::fill(lane_prev_tokens.begin(), lane_prev_tokens.end(), -1);
                for (std::size_t pos = 0; pos < max_len; ++pos) {
                    std::size_t live_lanes = 0;
                    for (std::size_t lane = 0; lane < active; ++lane) {
                        const std::size_t start = (wave_start + lane) * block_sz;
                        const std::size_t len = std::min(block_sz, tokens.size() - start);
                        const bool live = pos < len;
                        lane_active[lane] = live ? 1u : 0u;
                        if (live) live_lanes = lane + 1;
                    }
                    if (live_lanes > 0) {
                        CdfJob job{&eng, batch_state.get(), &adapters, &lane_cums, lane_active.data(), lane_prev_tokens.data(), canon_mask, vocab_n, online_adapt};
                        intk::parallel_for(live_lanes, cdf_job_fn, &job);
                    }
                    std::size_t step_count = 0;
                    for (std::size_t lane = 0; lane < live_lanes; ++lane) {
                        if (!lane_active[lane]) continue;
                        const std::size_t start = (wave_start + lane) * block_sz;
                        const std::size_t len = std::min(block_sz, tokens.size() - start);
                        const std::size_t tok_idx = start + pos;
                        if (observer) {
                            observer->on_state(tok_idx, eng.batch_hidden_final_q16_15(*batch_state, lane),
                                               tap_layer >= 0 ? eng.batch_hidden_tap_q16_15(*batch_state, lane) : nullptr);
                        }
                        const auto& cum = lane_cums[lane];
                        if (cum.size() != static_cast<std::size_t>(vocab_n) + 1u || cum.front() != 0 || cum.back() != kHln7FreqTotalV4) {
                            throw std::runtime_error("HDET cumulative table has wrong total");
                        }
                        const std::int32_t tok = tokens[tok_idx];
                        if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_n) throw std::runtime_error("HDET2 token out of vocab");
                        const auto idx = static_cast<std::size_t>(tok);
                        const std::uint32_t freq = cum[idx + 1] - cum[idx];
                        if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
                        wave_intervals[lane].push_back({cum[idx], freq});
                        if (online_adapt) adapters[lane].observe(tok);
                        lane_prev_tokens[lane] = tok;
                        if (pos + 1 < len) {
                            step_tokens[lane] = tok;
                            step_count = lane + 1;
                        } else {
                            step_tokens[lane] = 0;
                        }
                    }
                    if (step_count > 0) {
                        // Active lanes with pos + 1 < len form a prefix because only the last block can be shorter.
                        eng.step_batch(*batch_state, step_tokens.data(), step_count);
                    }
                }
                }
            }
            for (std::size_t lane = 0; lane < active; ++lane) {
                RansEncoder enc(kHln7RansBitsV4);
                const auto& ivs = wave_intervals[lane];
                for (std::size_t i = ivs.size(); i-- > 0;) enc.encode(ivs[i].lo, ivs[i].freq);
                block_payloads[wave_start + lane] = enc.finish_compact();
            }
        }
    }

    std::vector<std::uint32_t> block_raw_sizes(block_n, 0);
    std::uint64_t block_raw_sum = 0;
    bool byte_index_exact = true;
    for (std::size_t b = 0; b < block_n; ++b) {
        const std::size_t start = b * block_sz;
        const std::size_t len = std::min(block_sz, tokens.size() - start);
        const std::vector<std::int32_t> slice(tokens.begin() + static_cast<std::ptrdiff_t>(start),
                                              tokens.begin() + static_cast<std::ptrdiff_t>(start + len));
        const auto part = string_to_bytes(session.detokenize(slice));
        if (part.size() > std::numeric_limits<std::uint32_t>::max() ||
            block_raw_sum + part.size() > raw.size() ||
            !std::equal(part.begin(), part.end(), raw.begin() + static_cast<std::ptrdiff_t>(block_raw_sum))) {
            byte_index_exact = false;
            break;
        }
        block_raw_sizes[b] = static_cast<std::uint32_t>(part.size());
        block_raw_sum += part.size();
    }
    if (block_raw_sum != raw.size()) byte_index_exact = false;

    std::size_t total_payload_bytes = 0;
    for (const auto& p : block_payloads) total_payload_bytes += p.size();
    std::uint8_t flags = kHln7FlagV4 | (online_adapt ? kHln7FlagOnlineAdapt : 0u);
    if (byte_index_exact) flags |= kHln7FlagByteIndex;
    if (canon_mask != nullptr) flags |= kHln7FlagCanonBpe;
    if (use_quarot) flags |= kHln7FlagQuarotKv;
    std::vector<std::uint8_t> out;
    out.reserve(4 + 1 + 1 + 4 + 8 + 8 + 4 + block_n * (byte_index_exact ? 6u : 3u) + total_payload_bytes);
    out.insert(out.end(), kMagicV7, kMagicV7 + 4);
    out.push_back(kHln7DetSpecVersion);
    out.push_back(flags);
    write_u32(out, static_cast<std::uint32_t>(block_sz));
    write_u64(out, raw.size());
    write_u64(out, tokens.size());
    write_u32(out, static_cast<std::uint32_t>(block_n));
    for (const auto& p : block_payloads) write_varu32(out, static_cast<std::uint32_t>(p.size()));
    if (byte_index_exact) {
        for (const auto rs : block_raw_sizes) write_varu32(out, rs);
    }
    for (const auto& p : block_payloads) out.insert(out.end(), p.begin(), p.end());
    return out;
}

namespace {

// Shared batched block-range decoder for HLN7: decodes blocks [first_block, last_block)
// in lockstep waves using Engine::step_batch and returns concatenated tokens.
std::vector<std::int32_t> decode_hln7_blocks_tokens(
    DetSession& session,
    const std::vector<std::uint8_t>& blob,
    const Hln7Header& h,
    std::size_t first_block,
    std::size_t last_block) {
    if (first_block >= last_block || last_block > h.block_count) return {};
    const bool online_adapt = (h.flags & kHln7FlagOnlineAdapt) != 0;
    const bool is_v4 = (h.flags & kHln7FlagV4) != 0;
    const bool canon_bpe = (h.flags & kHln7FlagCanonBpe) != 0;
    const bool quarot_kv = (h.flags & kHln7FlagQuarotKv) != 0;
    const bpe::BpeCanonMask* canon_mask = nullptr;
    if (canon_bpe) {
        if (!is_v4) throw std::runtime_error("HLN7 canonical BPE mask requires v4 flag");
        canon_mask = bpe::find_or_build_canon_mask(session.vocab(), session.model_path());
        if (canon_mask == nullptr) throw std::runtime_error("failed to build HLN7 canonical BPE mask");
    }
    const std::uint32_t rans_bits = is_v4 ? kHln7RansBitsV4 : kHln7RansBits;
    const std::uint32_t freq_total = is_v4 ? kHln7FreqTotalV4 : kHln7FreqTotal;
    const std::size_t block_sz = h.block_tokens;
    const std::size_t tok_begin = first_block * block_sz;
    const std::size_t tok_end = std::min<std::size_t>(static_cast<std::size_t>(h.token_count), last_block * block_sz);
    std::vector<std::int32_t> tokens(tok_end - tok_begin, 0);

    std::vector<std::size_t> block_offsets(h.block_count, 0);
    std::size_t cur_off = h.payload_offset;
    for (std::uint32_t b = 0; b < h.block_count; ++b) {
        block_offsets[b] = cur_off;
        cur_off += h.block_sizes[b];
    }

    auto& eng = session.standalone_engine();
    const std::uint32_t vocab_n = session.vocab_n();
    const std::size_t range_blocks = last_block - first_block;
    const std::size_t batch_cap = std::min<std::size_t>(range_blocks, hdet2_batch_env(&eng, block_sz + 1u, quarot_kv));
    auto batch_state = eng.make_batch_state(batch_cap, block_sz + 1u, quarot_kv);

    std::vector<OnlineTokenAdapter> v3_adapters;
    std::vector<OnlineProbMixAdapter> v4_adapters;
    if (online_adapt) {
        if (is_v4) {
            v4_adapters.reserve(batch_cap);
            for (std::size_t i = 0; i < batch_cap; ++i) v4_adapters.emplace_back(vocab_n, block_sz, session.hidden_dim());
        } else {
            v3_adapters.reserve(batch_cap);
            for (std::size_t i = 0; i < batch_cap; ++i) v3_adapters.emplace_back(vocab_n);
        }
    }
    std::vector<std::vector<std::int32_t>> adapted_logits(batch_cap);
    std::vector<std::vector<std::uint32_t>> lane_cums(batch_cap, std::vector<std::uint32_t>(vocab_n + 1, 0));
    std::vector<std::array<std::uint32_t, intk::kCdfLutSize + 1>> lane_luts(batch_cap);
    std::vector<std::uint32_t> lane_top1(batch_cap, ~std::uint32_t{0});
    std::vector<std::uint8_t> lane_active(batch_cap, 0);
    std::vector<std::int32_t> lane_prev_tokens(batch_cap, -1);
    std::vector<std::int32_t> step_tokens(batch_cap, 0);
    std::vector<std::vector<std::uint8_t>> wave_bufs(batch_cap);
    std::vector<std::unique_ptr<RansDecoder>> decoders(batch_cap);

    struct CdfDecJob {
        const standalone::Engine* eng;
        const standalone::Engine::BatchState* st;
        const std::vector<OnlineTokenAdapter>* v3_adapters;
        std::vector<OnlineProbMixAdapter>* v4_adapters;
        std::vector<std::vector<std::int32_t>>* adapted;
        std::vector<std::vector<std::uint32_t>>* cums;
        std::vector<std::array<std::uint32_t, intk::kCdfLutSize + 1>>* luts;
        std::uint32_t* top1s;
        const std::uint8_t* active_mask;
        const std::int32_t* prev_tokens;
        const bpe::BpeCanonMask* canon_mask;
        std::uint32_t vocab_n;
        bool online_adapt;
        bool is_v4;
    };
    auto cdf_dec_fn = [](std::size_t begin, std::size_t end, void* ctx) {
        const intk::ScopedWorkerThreads serial_lane(1);
        auto& j = *static_cast<CdfDecJob*>(ctx);
        for (std::size_t lane = begin; lane < end; ++lane) {
            if (!j.active_mask[lane]) continue;
            const std::int32_t* raw_logits = j.eng->batch_logits_i32(*j.st, lane);
            j.top1s[lane] = ~std::uint32_t{0};
            if (j.is_v4) {
                if (j.online_adapt) {
                    const std::int32_t* hidden = j.eng->batch_hidden_final_q16_15(*j.st, lane);
                    auto& cum = (*j.cums)[lane];
                    auto& lut = (*j.luts)[lane];
                    (*j.v4_adapters)[lane].build_cdf(raw_logits, hidden, cum, j.canon_mask);
                    j.top1s[lane] = build_v4_cdf_lut(cum, j.vocab_n, lut);
                } else if (j.canon_mask != nullptr) {
                    masked_logits_to_cdf_lut_q16_15_v4(raw_logits, j.vocab_n, *j.canon_mask, j.prev_tokens[lane],
                                                       (*j.cums)[lane].data(), (*j.luts)[lane].data(), kHln7FreqTotalV4,
                                                       &j.top1s[lane]);
                } else {
                    intk::logits_to_cdf_lut_q16_15_v4(raw_logits, j.vocab_n, (*j.cums)[lane].data(),
                                                      (*j.luts)[lane].data(), kHln7FreqTotalV4, &j.top1s[lane]);
                }
            } else {
                const std::int32_t* use_logits = raw_logits;
                if (j.online_adapt) {
                    (*j.v3_adapters)[lane].apply(raw_logits, (*j.adapted)[lane]);
                    use_logits = (*j.adapted)[lane].data();
                }
                intk::logits_to_cdf_lut_q16_15_v3(use_logits, j.vocab_n, (*j.cums)[lane].data(), (*j.luts)[lane].data(), kHln7FreqTotal);
            }
        }
    };

    const bool use_spec = spec_decode_enabled();
    const bool try_gpu_v4_dec = (is_v4 && !online_adapt && intk::cuda_enabled());
    intk::CudaCanonMaskDesc gpu_cm_desc{};
    const intk::CudaCanonMaskDesc* gpu_cm_ptr = nullptr;
    if (try_gpu_v4_dec && canon_mask != nullptr) {
        gpu_cm_desc = make_cuda_canon_mask_desc(*canon_mask);
        gpu_cm_ptr = &gpu_cm_desc;
    }
    std::vector<std::uint32_t> gpu_v4_slots(batch_cap, 0);
    std::vector<intk::CudaV4CodeResult> gpu_v4_out(batch_cap);
    const bool log_spec_stats = spec_stats_enabled();
    std::uint64_t stat_spec_batches = 0;
    std::uint64_t stat_spec_tokens = 0;
    std::uint64_t stat_spec_slots = 0;
    std::vector<SpecTokenDrafter> drafters;
    if (use_spec) {
        const std::size_t max_spec_lanes = std::min<std::size_t>(batch_cap, 2u);
        drafters.reserve(max_spec_lanes);
        for (std::size_t i = 0; i < max_spec_lanes; ++i) drafters.emplace_back(vocab_n, block_sz);
    }

    const auto decode_from_slot = [&](std::size_t lane, std::size_t slot, std::int32_t prev_tok) -> std::int32_t {
        const intk::ScopedWorkerThreads serial_cdf(1);
        const std::int32_t* raw_logits = eng.batch_logits_i32(*batch_state, slot);
        auto& cum = lane_cums[lane];
        auto& lut = lane_luts[lane];
        std::uint32_t top1_sym = ~std::uint32_t{0};
        if (is_v4) {
            if (online_adapt) {
                const std::int32_t* hidden = eng.batch_hidden_final_q16_15(*batch_state, slot);
                v4_adapters[lane].build_cdf(raw_logits, hidden, cum, canon_mask);
                top1_sym = build_v4_cdf_lut(cum, vocab_n, lut);
            } else if (canon_mask != nullptr) {
                masked_logits_to_cdf_lut_q16_15_v4(raw_logits, vocab_n, *canon_mask, prev_tok, cum.data(), lut.data(), kHln7FreqTotalV4, &top1_sym);
            } else {
                intk::logits_to_cdf_lut_q16_15_v4(raw_logits, vocab_n, cum.data(), lut.data(), kHln7FreqTotalV4, &top1_sym);
            }
        } else {
            const std::int32_t* use_logits = raw_logits;
            if (online_adapt) {
                v3_adapters[lane].apply(raw_logits, adapted_logits[lane]);
                use_logits = adapted_logits[lane].data();
            }
            intk::logits_to_cdf_lut_q16_15_v3(use_logits, vocab_n, cum.data(), lut.data(), kHln7FreqTotal);
        }
        if (cum.size() != static_cast<std::size_t>(vocab_n) + 1u || cum.front() != 0 || cum.back() != freq_total) {
            throw std::runtime_error("HDET cumulative table has wrong total");
        }
        const std::uint32_t sym = decoders[lane]->decode_lut(cum, lut.data(), rans_bits - intk::kCdfLutBits, top1_sym);
        if (sym >= vocab_n) throw std::runtime_error("decoded HDET2 token out of vocab");
        const std::uint32_t freq = cum[sym + 1u] - cum[sym];
        if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
        const auto tok = static_cast<std::int32_t>(sym);
        if (online_adapt) {
            if (is_v4) v4_adapters[lane].observe(tok);
            else v3_adapters[lane].observe(tok, freq);
        }
        return tok;
    };

    for (std::size_t wave_start = first_block; wave_start < last_block; wave_start += batch_cap) {
        const std::size_t active = std::min<std::size_t>(batch_cap, last_block - wave_start);
        std::size_t max_len = 0;
        for (std::size_t lane = 0; lane < active; ++lane) {
            const std::size_t b = wave_start + lane;
            const std::size_t start = b * block_sz;
            const std::size_t len = std::min<std::size_t>(block_sz, static_cast<std::size_t>(h.token_count) - start);
            if (len > max_len) max_len = len;
            wave_bufs[lane].assign(blob.begin() + static_cast<std::ptrdiff_t>(block_offsets[b]),
                                   blob.begin() + static_cast<std::ptrdiff_t>(block_offsets[b] + h.block_sizes[b]));
            decoders[lane] = std::make_unique<RansDecoder>(wave_bufs[lane], rans_bits, is_v4);
            if (online_adapt) {
                if (is_v4) v4_adapters[lane].reset();
                else v3_adapters[lane].reset();
            }
        }
        if (use_spec && active <= 2u && max_len > 0) {
            eng.reset_batch(*batch_state, active);
            // Deterministic Draft-and-Verify Speculative Decompression:
            // Verifies [exact_tok, draft_1, ..., draft_{K-1}] in one causal
            // weight pass, lazily builds CDFs only up to the first mismatch,
            // and rewinds KV pos in O(1) on rejection.
            std::array<std::size_t, 2> lane_start{};
            std::array<std::size_t, 2> lane_len{};
            std::array<std::size_t, 2> lane_pos{};
            std::array<std::int32_t, 2> lane_cur_tok{};
            std::array<bool, 2> lane_done{};
            std::array<std::uint32_t, 2> ema_acc_q8{256u, 256u};
            std::array<std::size_t, 2> lane_slot_base{};
            std::array<std::size_t, 2> lane_k{};
            std::array<std::int32_t, 16> draft_buf{};
            std::vector<std::size_t> spec_lanes;
            std::vector<std::int32_t> spec_tokens;
            spec_lanes.reserve(16u);
            spec_tokens.reserve(16u);

            for (std::size_t lane = 0; lane < active; ++lane) {
                lane_start[lane] = (wave_start + lane) * block_sz;
                lane_len[lane] = std::min<std::size_t>(block_sz, static_cast<std::size_t>(h.token_count) - lane_start[lane]);
                drafters[lane].reset();
                if (lane_len[lane] == 0) {
                    lane_done[lane] = true;
                } else {
                    const std::int32_t tok0 = decode_from_slot(lane, lane, -1);
                    tokens[(lane_start[lane] - tok_begin) + 0u] = tok0;
                    drafters[lane].observe(tok0);
                    lane_pos[lane] = 0u;
                    lane_cur_tok[lane] = tok0;
                    lane_done[lane] = (lane_len[lane] <= 1u);
                }
            }

            for (;;) {
                std::size_t live_now = 0;
                for (std::size_t lane = 0; lane < active; ++lane) {
                    if (!lane_done[lane]) ++live_now;
                }
                if (live_now == 0) break;

                spec_lanes.clear();
                spec_tokens.clear();
                const std::size_t max_k = (live_now == 1u) ? 16u : 8u;
                for (std::size_t lane = 0; lane < active; ++lane) {
                    if (lane_done[lane]) {
                        lane_k[lane] = 0;
                        continue;
                    }
                    const std::size_t rem_after = lane_len[lane] - (lane_pos[lane] + 1u);
                    std::size_t draft_n = 0;
                    if (rem_after > 1u) {
                        const std::size_t max_d = std::min(max_k - 1u, rem_after - 1u);
                        drafters[lane].plan_and_draft(max_d, ema_acc_q8[lane], draft_buf.data(), draft_n);
                    }
                    const std::size_t k = 1u + draft_n;
                    lane_slot_base[lane] = spec_tokens.size();
                    lane_k[lane] = k;
                    spec_lanes.push_back(lane);
                    spec_tokens.push_back(lane_cur_tok[lane]);
                    for (std::size_t d = 0; d < draft_n; ++d) {
                        spec_lanes.push_back(lane);
                        spec_tokens.push_back(draft_buf[d]);
                    }
                }

                eng.step_causal_batch_multi(*batch_state, spec_lanes.data(), spec_tokens.data(), spec_tokens.size());
                ++stat_spec_batches;
                stat_spec_slots += spec_tokens.size();

                for (std::size_t lane = 0; lane < active; ++lane) {
                    const std::size_t k = lane_k[lane];
                    if (k == 0) continue;
                    const std::size_t base = lane_slot_base[lane];
                    std::size_t accepted_drafts = 0;
                    for (std::size_t s = 0; s < k; ++s) {
                        const std::int32_t actual = decode_from_slot(lane, base + s, spec_tokens[base + s]);
                        const std::size_t p_tok = lane_pos[lane] + 1u + s;
                        tokens[(lane_start[lane] - tok_begin) + p_tok] = actual;
                        drafters[lane].observe(actual);
                        if (s + 1u < k && actual == spec_tokens[base + s + 1u]) {
                            ++accepted_drafts;
                            continue;
                        }
                        lane_pos[lane] = p_tok;
                        lane_cur_tok[lane] = actual;
                        eng.rewind_batch_lane(*batch_state, lane, p_tok + 1u);
                        if (p_tok + 1u >= lane_len[lane]) lane_done[lane] = true;
                        break;
                    }
                    stat_spec_tokens += 1u + accepted_drafts;
                    ema_acc_q8[lane] = (ema_acc_q8[lane] * 3u + static_cast<std::uint32_t>(accepted_drafts) * 256u) >> 2;
                }
            }
        } else {
            bool gpu_v4_done = false;
            if (try_gpu_v4_dec && max_len > 0) {
                std::fill(lane_prev_tokens.begin(), lane_prev_tokens.begin() + static_cast<std::ptrdiff_t>(active), -1);
                for (std::size_t lane = 0; lane < active; ++lane) {
                    gpu_v4_slots[lane] = decoders[lane]->current_slot();
                }
                if (eng.reset_batch_v4_code(*batch_state, active, gpu_cm_ptr, lane_prev_tokens.data(),
                                            gpu_v4_slots.data(), kHln7FreqTotalV4, true, gpu_v4_out.data())) {
                    for (std::size_t lane = 0; lane < active; ++lane) {
                        const std::size_t start = (wave_start + lane) * block_sz;
                        const auto& r = gpu_v4_out[lane];
                        if (r.sym >= vocab_n) throw std::runtime_error("decoded HDET2 token out of vocab");
                        if (r.freq == 0) throw std::runtime_error("HDET zero-frequency token");
                        decoders[lane]->advance_interval(r.lo, r.freq);
                        const auto tok = static_cast<std::int32_t>(r.sym);
                        tokens[(start - tok_begin) + 0u] = tok;
                        lane_prev_tokens[lane] = tok;
                    }
                    for (std::size_t pos = 1; pos < max_len; ++pos) {
                        std::size_t step_count = 0;
                        for (std::size_t lane = 0; lane < active; ++lane) {
                            const std::size_t start = (wave_start + lane) * block_sz;
                            const std::size_t len = std::min<std::size_t>(block_sz, static_cast<std::size_t>(h.token_count) - start);
                            if (pos < len) {
                                step_tokens[lane] = lane_prev_tokens[lane];
                                gpu_v4_slots[lane] = decoders[lane]->current_slot();
                                step_count = lane + 1u;
                            }
                        }
                        if (step_count == 0) break;
                        if (!eng.step_batch_v4_code(*batch_state, step_tokens.data(), step_count, gpu_cm_ptr,
                                                    lane_prev_tokens.data(), gpu_v4_slots.data(),
                                                    kHln7FreqTotalV4, true, gpu_v4_out.data())) {
                            throw std::runtime_error("GPU-resident v4 decode step failed");
                        }
                        for (std::size_t lane = 0; lane < step_count; ++lane) {
                            const std::size_t start = (wave_start + lane) * block_sz;
                            const auto& r = gpu_v4_out[lane];
                            if (r.sym >= vocab_n) throw std::runtime_error("decoded HDET2 token out of vocab");
                            if (r.freq == 0) throw std::runtime_error("HDET zero-frequency token");
                            decoders[lane]->advance_interval(r.lo, r.freq);
                            const auto tok = static_cast<std::int32_t>(r.sym);
                            tokens[(start - tok_begin) + pos] = tok;
                            lane_prev_tokens[lane] = tok;
                        }
                    }
                    gpu_v4_done = true;
                }
            }
            if (!gpu_v4_done && max_len > 0) {
            eng.reset_batch(*batch_state, active);
            std::fill(lane_prev_tokens.begin(), lane_prev_tokens.end(), -1);
            for (std::size_t pos = 0; pos < max_len; ++pos) {
                std::size_t live_lanes = 0;
                for (std::size_t lane = 0; lane < active; ++lane) {
                    const std::size_t start = (wave_start + lane) * block_sz;
                    const std::size_t len = std::min<std::size_t>(block_sz, static_cast<std::size_t>(h.token_count) - start);
                    const bool live = pos < len;
                    lane_active[lane] = live ? 1u : 0u;
                    if (live) live_lanes = lane + 1;
                }
                if (live_lanes > 0) {
                    CdfDecJob job{&eng, batch_state.get(), &v3_adapters, &v4_adapters, &adapted_logits, &lane_cums, &lane_luts, lane_top1.data(), lane_active.data(), lane_prev_tokens.data(), canon_mask, vocab_n, online_adapt, is_v4};
                    intk::parallel_for(live_lanes, cdf_dec_fn, &job);
                }
                std::size_t step_count = 0;
                for (std::size_t lane = 0; lane < live_lanes; ++lane) {
                    if (!lane_active[lane]) continue;
                    const std::size_t start = (wave_start + lane) * block_sz;
                    const std::size_t len = std::min<std::size_t>(block_sz, static_cast<std::size_t>(h.token_count) - start);
                    const auto& cum = lane_cums[lane];
                    if (cum.size() != static_cast<std::size_t>(vocab_n) + 1u || cum.front() != 0 || cum.back() != freq_total) {
                        throw std::runtime_error("HDET cumulative table has wrong total");
                    }
                    const std::uint32_t sym = decoders[lane]->decode_lut(cum, lane_luts[lane].data(), rans_bits - intk::kCdfLutBits, lane_top1[lane]);
                    if (sym >= vocab_n) throw std::runtime_error("decoded HDET2 token out of vocab");
                    const std::uint32_t freq = cum[sym + 1] - cum[sym];
                    if (freq == 0) throw std::runtime_error("HDET zero-frequency token");
                    const auto tok = static_cast<std::int32_t>(sym);
                    tokens[(start - tok_begin) + pos] = tok;
                    if (online_adapt) {
                        if (is_v4) v4_adapters[lane].observe(tok);
                        else v3_adapters[lane].observe(tok, freq);
                    }
                    lane_prev_tokens[lane] = tok;
                    if (pos + 1 < len) {
                        step_tokens[lane] = tok;
                        step_count = lane + 1;
                    } else {
                        step_tokens[lane] = 0;
                    }
                }
                if (step_count > 0) eng.step_batch(*batch_state, step_tokens.data(), step_count);
            }
            }
        }
        for (std::size_t lane = 0; lane < active; ++lane) decoders[lane]->finish();
    }
    if (log_spec_stats && stat_spec_batches > 0) {
        const std::uint64_t avg_x1000 = (stat_spec_tokens * 1000ull) / stat_spec_batches;
        const std::uint64_t slot_x1000 = (stat_spec_slots * 1000ull) / stat_spec_batches;
        std::fprintf(stderr,
                     "[spec-decode] tokens=%llu batches=%llu avg_tok_per_batch=%llu.%03llu avg_K=%llu.%03llu\n",
                     static_cast<unsigned long long>(stat_spec_tokens),
                     static_cast<unsigned long long>(stat_spec_batches),
                     static_cast<unsigned long long>(avg_x1000 / 1000ull),
                     static_cast<unsigned long long>(avg_x1000 % 1000ull),
                     static_cast<unsigned long long>(slot_x1000 / 1000ull),
                     static_cast<unsigned long long>(slot_x1000 % 1000ull));
    }
    return tokens;
}

}  // namespace

std::vector<std::uint8_t> hln7_decode_bytes(DetSession& session, const std::vector<std::uint8_t>& blob) {
    const auto h = parse_hln7_header(blob);
    const auto tokens = decode_hln7_blocks_tokens(session, blob, h, 0, h.block_count);
    const auto raw = string_to_bytes(session.detokenize(tokens));
    if (raw.size() != h.raw_size) throw std::runtime_error("decoded HLN7 raw length mismatch");
    return raw;
}

std::vector<std::uint8_t> hln7_decode_block(DetSession& session, const std::vector<std::uint8_t>& blob, std::size_t block_index) {
    const auto h = parse_hln7_header(blob);
    if (block_index >= h.block_count) throw std::runtime_error("HLN7 block_index out of range");
    const auto tokens = decode_hln7_blocks_tokens(session, blob, h, block_index, block_index + 1u);
    return string_to_bytes(session.detokenize(tokens));
}

bool hln7_can_decode_byte_range(const std::vector<std::uint8_t>& blob) {
    if (blob.size() < 6 || !std::equal(kMagicV7, kMagicV7 + 4, blob.begin())) return false;
    return blob[4] == kHln7DetSpecVersion && (blob[5] & kHln7FlagByteIndex) != 0;
}

std::vector<std::uint8_t> hln7_decode_byte_range(
    DetSession& session,
    const std::vector<std::uint8_t>& blob,
    std::uint64_t offset,
    std::uint64_t size) {
    const auto h = parse_hln7_header(blob);
    if (offset > h.raw_size || size > h.raw_size - offset) throw std::runtime_error("HLN7 byte range out of bounds");
    if (size == 0) return {};
    if ((h.flags & kHln7FlagByteIndex) == 0) {
        const auto all = hln7_decode_bytes(session, blob);
        return std::vector<std::uint8_t>(all.begin() + static_cast<std::ptrdiff_t>(offset),
                                         all.begin() + static_cast<std::ptrdiff_t>(offset + size));
    }
    const std::uint64_t end = offset + size;
    std::size_t first_block = h.block_count;
    std::size_t last_block = 0;
    std::uint64_t first_block_byte = 0;
    std::uint64_t cur = 0;
    for (std::size_t b = 0; b < h.block_count; ++b) {
        const std::uint64_t next = cur + h.block_raw_sizes[b];
        if (next > offset && cur < end) {
            if (first_block == h.block_count) {
                first_block = b;
                first_block_byte = cur;
            }
            last_block = b + 1;
        }
        cur = next;
    }
    const auto tokens = decode_hln7_blocks_tokens(session, blob, h, first_block, last_block);
    const auto span_bytes = string_to_bytes(session.detokenize(tokens));
    const std::size_t local_off = static_cast<std::size_t>(offset - first_block_byte);
    if (local_off > span_bytes.size() || size > span_bytes.size() - local_off) {
        throw std::runtime_error("HLN7 decoded byte-range length mismatch");
    }
    return std::vector<std::uint8_t>(span_bytes.begin() + static_cast<std::ptrdiff_t>(local_off),
                                     span_bytes.begin() + static_cast<std::ptrdiff_t>(local_off + size));
}

std::string hln6_blob_sha256(const std::vector<std::uint8_t>& blob) {
    return sha256_hex(blob);
}

}  // namespace halo::hdet1
