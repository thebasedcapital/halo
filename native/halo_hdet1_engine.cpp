#include "halo_hdet1_engine.hpp"

#include "hdet1_tables/hdet1_tables.hpp"
#include "halo_hdet1_gguf.hpp"
#include "halo_hdet1_cuda.hpp"
#include "halo_hdet1_int.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace halo::hdet1::standalone {
namespace {

using intk::Q8_0_Block;
__extension__ typedef unsigned __int128 uint128_t;

constexpr std::size_t kMaxHeadDim = 128;
constexpr std::size_t kCtx = 4096;
constexpr std::uint32_t kDefaultRopeBaseBits = 0x47c35000u;  // 100000.0f (SmolLM2-135M committed LUT)
constexpr std::int32_t kAttnScaleLog2E64 = 94548;          // round(log2(e) * 2^16)
constexpr std::int32_t kAttnScaleLog2E128 = 66855;         // round(log2(e) * 2^16 * 8 / sqrt(128))

[[nodiscard]] std::size_t sat_count(const std::vector<std::int32_t>& x) {
    return static_cast<std::size_t>(std::count(x.begin(), x.end(), intk::kQ16_15Min)) +
           static_cast<std::size_t>(std::count(x.begin(), x.end(), intk::kQ16_15Max));
}

[[nodiscard]] std::int32_t f32_bits_to_q6_24(std::uint32_t bits) {
    const bool neg = (bits >> 31u) != 0;
    const std::uint32_t exp = (bits >> 23u) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) return neg ? std::numeric_limits<std::int32_t>::min() : std::numeric_limits<std::int32_t>::max();
    if (exp == 0 && mant == 0) return 0;
    if (exp != 0) mant |= 0x800000u;
    const int shift = static_cast<int>(exp == 0 ? 1u : exp) - 126;
    std::int64_t mag = 0;
    if (shift >= 0) {
        if (shift >= 31) return neg ? std::numeric_limits<std::int32_t>::min() : std::numeric_limits<std::int32_t>::max();
        mag = static_cast<std::int64_t>(mant) << static_cast<unsigned>(shift);
    } else {
        mag = intk::round_shift_even(static_cast<std::int64_t>(mant), static_cast<unsigned>(-shift));
    }
    if (neg) mag = -mag;
    if (mag > std::numeric_limits<std::int32_t>::max()) return std::numeric_limits<std::int32_t>::max();
    if (mag < std::numeric_limits<std::int32_t>::min()) return std::numeric_limits<std::int32_t>::min();
    return static_cast<std::int32_t>(mag);
}

// Convert positive IEEE-754 float32 bits into exact Q32.32 fixed-point uint64_t (zero floats).
[[nodiscard]] std::uint64_t f32_bits_to_q32_32(std::uint32_t bits) {
    if ((bits >> 31u) != 0u) throw std::runtime_error("HDET2 negative RoPE freq_base");
    const std::uint32_t exp = (bits >> 23u) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0u || exp == 0xffu) throw std::runtime_error("HDET2 invalid RoPE freq_base");
    mant |= 0x800000u;
    const int shift = static_cast<int>(exp) - 118;  // (exp - 127 - 23) + 32
    if (shift >= 0) {
        if (shift >= 40) throw std::runtime_error("HDET2 RoPE freq_base overflow");
        return static_cast<std::uint64_t>(mant) << static_cast<unsigned>(shift);
    }
    const unsigned rshift = static_cast<unsigned>(-shift);
    if (rshift >= 24u) return 0u;
    return (static_cast<std::uint64_t>(mant) + (std::uint64_t{1} << (rshift - 1u))) >> rshift;
}

[[nodiscard]] std::uint64_t isqrt_u128(uint128_t x) {
    if (x == 0) return 0;
    const std::uint64_t hi = static_cast<std::uint64_t>(x >> 64u);
    const unsigned bits = hi != 0
                              ? (64u + (64u - static_cast<unsigned>(std::countl_zero(hi))))
                              : (64u - static_cast<unsigned>(std::countl_zero(static_cast<std::uint64_t>(x))));
    uint128_t r = uint128_t{1} << ((bits + 1u) / 2u);
    for (;;) {
        const uint128_t next = (r + x / r) >> 1u;
        if (next >= r) return static_cast<std::uint64_t>(r);
        r = next;
    }
}

// Exact zero-float integer RoPE LUT builder for arbitrary rope.freq_base (head_dim in {64, 128}):
//   inv_freq[p] = base^(-p/rope_pairs) via 5 (hd=64) or 6 (hd=128) exact integer square roots in Q0.60,
//   (cos, sin)  = 36-step integer CORDIC in Q2.60 -> Q1.14 (0 LSB error vs float64).
void build_custom_rope_tables(std::uint32_t freq_base_bits,
                              std::size_t rope_pairs,
                              std::vector<std::int16_t>& cos_out,
                              std::vector<std::int16_t>& sin_out) {
    constexpr std::int64_t kCordicGainInvQ60 = 700114967507363456LL;
    constexpr std::uint64_t kTwoPiQ58 = 1811004864519280640ULL;
    constexpr std::uint64_t kPiQ58 = 905502432259640320ULL;
    constexpr std::uint64_t kHalfPiQ58 = 452751216129820160ULL;
    constexpr std::array<std::int64_t, 36> kAtanQ60 = {
        905502432259640320LL, 534549298976576448LL, 282441168888798112LL, 143371547418228448LL,
        71963988336308048LL,  36017075762092180LL,  18012932708689206LL,  9007016009513623LL,
        4503576721087964LL,   2251796950380271LL,   1125899548928888LL,   562949908682076LL,
        281474971118251LL,    140737487656277LL,    70368744090283LL,     35184372077909LL,
        17592186043051LL,     8796093022037LL,      4398046511083LL,      2199023255549LL,
        1099511627776LL,      549755813888LL,       274877906944LL,       137438953472LL,
        68719476736LL,        34359738368LL,        17179869184LL,        8589934592LL,
        4294967296LL,         2147483648LL,         1073741824LL,         536870912LL,
        268435456LL,          134217728LL,          67108864LL,           33554432LL,
    };

    const std::uint64_t base_q32 = f32_bits_to_q32_32(freq_base_bits);
    if (base_q32 < (std::uint64_t{1} << 32u)) throw std::runtime_error("HDET2 RoPE freq_base must be >= 1");
    std::uint64_t s = static_cast<std::uint64_t>(((uint128_t{1} << 92u) + (base_q32 >> 1u)) / base_q32);
    const int isqrt_steps = (rope_pairs == 64u) ? 6 : 5;
    for (int step = 0; step < isqrt_steps; ++step) {
        s = isqrt_u128(static_cast<uint128_t>(s) << 60u);
    }
    const std::uint64_t ratio_q60 = s;
    std::vector<std::uint64_t> inv_freq(rope_pairs, 0);
    inv_freq[0] = std::uint64_t{1} << 60u;
    for (std::size_t p = 1; p < rope_pairs; ++p) {
        inv_freq[p] = static_cast<std::uint64_t>((static_cast<uint128_t>(inv_freq[p - 1]) * ratio_q60 + (uint128_t{1} << 59u)) >> 60u);
    }

    cos_out.resize(kCtx * rope_pairs);
    sin_out.resize(kCtx * rope_pairs);
    for (std::size_t pos = 0; pos < kCtx; ++pos) {
        for (std::size_t pair = 0; pair < rope_pairs; ++pair) {
            std::uint64_t ang_q58 = static_cast<std::uint64_t>(
                ((static_cast<uint128_t>(pos) * inv_freq[pair] + 2u) >> 2u) % kTwoPiQ58);
            std::int64_t sign_c = 1;
            std::int64_t sign_s = 1;
            if (ang_q58 >= kPiQ58) {
                ang_q58 -= kPiQ58;
                sign_c = -1;
                sign_s = -1;
            }
            if (ang_q58 > kHalfPiQ58) {
                ang_q58 = kPiQ58 - ang_q58;
                sign_c = -sign_c;
            }
            std::int64_t z = static_cast<std::int64_t>(ang_q58 << 2u);
            std::int64_t x = kCordicGainInvQ60;
            std::int64_t y = 0;
            for (std::size_t k = 0; k < kAtanQ60.size(); ++k) {
                if (z >= 0) {
                    const std::int64_t nx = x - (y >> k);
                    const std::int64_t ny = y + (x >> k);
                    x = nx;
                    y = ny;
                    z -= kAtanQ60[k];
                } else {
                    const std::int64_t nx = x + (y >> k);
                    const std::int64_t ny = y - (x >> k);
                    x = nx;
                    y = ny;
                    z += kAtanQ60[k];
                }
            }
            const std::int64_t cq = intk::round_shift_even(x * sign_c, 46);
            const std::int64_t sq = intk::round_shift_even(y * sign_s, 46);
            cos_out[pos * rope_pairs + pair] = static_cast<std::int16_t>(std::clamp<std::int64_t>(cq, -16384, 16384));
            sin_out[pos * rope_pairs + pair] = static_cast<std::int16_t>(std::clamp<std::int64_t>(sq, -16384, 16384));
        }
    }
}

void apply_head_norm_inplace(std::int32_t* x, std::size_t heads_n, std::size_t head_dim, const std::vector<std::int32_t>& w, std::int32_t eps_q6_24) {
    if (w.empty()) return;
    std::int32_t tmp[kMaxHeadDim];
    for (std::size_t h = 0; h < heads_n; ++h) {
        std::int32_t* hp = x + h * head_dim;
        intk::rmsnorm_q16_15_to_q16_15(hp, w.data(), head_dim, eps_q6_24, tmp);
        std::copy(tmp, tmp + head_dim, hp);
    }
}

void apply_rope_custom(std::int32_t* x, std::size_t heads_n, std::size_t head_dim, std::uint32_t pos,
                       bool neox_rope, const std::int16_t* cos_tbl, const std::int16_t* sin_tbl) {
    if (pos >= kCtx) throw std::runtime_error("HDET2 RoPE position out of range");
    const std::size_t pairs = head_dim / 2u;
    const std::int16_t* cp = cos_tbl + static_cast<std::size_t>(pos) * pairs;
    const std::int16_t* sp = sin_tbl + static_cast<std::size_t>(pos) * pairs;
    for (std::size_t h = 0; h < heads_n; ++h) {
        std::int32_t* base = x + h * head_dim;
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            const std::size_t i0 = neox_rope ? pair : (pair * 2u);
            const std::size_t i1 = neox_rope ? (pair + pairs) : (pair * 2u + 1u);
            const std::int64_t x0 = base[i0];
            const std::int64_t x1 = base[i1];
            const std::int64_t c = cp[pair];
            const std::int64_t s = sp[pair];
            base[i0] = intk::sat_q16_15(intk::round_shift_even(x0 * c - x1 * s, 14));
            base[i1] = intk::sat_q16_15(intk::round_shift_even(x0 * s + x1 * c, 14));
        }
    }
}

// delta is Q3.12-scale; scale_log2e_q16 = round(log2(e) * 2^16 * (8 / sqrt(head_dim))).
[[nodiscard]] std::uint32_t score_weight(std::int32_t max_score, std::int32_t score, std::int32_t scale_log2e_q16) {
    const auto delta = static_cast<std::int64_t>(max_score) - static_cast<std::int64_t>(score);
    const auto fine = delta * static_cast<std::int64_t>(scale_log2e_q16);
    const auto idx = fine >> 23;
    if (idx >= 4095) {
        const auto w = static_cast<std::uint32_t>(tables::kExp2Q0_30[4095]);
        return w == 0 ? 1u : w;
    }
    const std::int64_t w0 = tables::kExp2Q0_30[static_cast<std::size_t>(idx)];
    const std::int64_t w1 = tables::kExp2Q0_30[static_cast<std::size_t>(idx) + 1];
    const std::int64_t frac = fine & ((std::int64_t{1} << 23) - 1);
    const auto w = static_cast<std::uint32_t>(w0 - intk::round_shift_even((w0 - w1) * frac, 23));
    return w == 0 ? 1u : w;
}

void matvec_wide32(const std::vector<Q8_0_Block>& w, std::size_t rows, std::size_t cols, const std::vector<std::int32_t>& x, std::vector<std::int32_t>& y) {
    y.resize(rows);
    intk::matvec_q8_0_q16_15_wide(w.data(), rows, cols, x.data(), y.data());
}

struct Layer {
    std::vector<std::int32_t> attn_norm;  // Q19.12
    std::vector<std::int32_t> q_norm;     // optional per-head QK-Norm Q19.12 (length head_dim)
    std::vector<std::int32_t> k_norm;     // optional per-head QK-Norm Q19.12 (length head_dim)
    std::vector<std::int32_t> ffn_norm;   // Q19.12
    std::vector<Q8_0_Block> qkv;      // fused [q (dim) | k (kv_dim) | v (kv_dim)]
    std::vector<Q8_0_Block> o;
    std::vector<Q8_0_Block> gate_up;  // fused [ffn_gate (ffn) | ffn_up (ffn)]
    std::vector<Q8_0_Block> ffn_down;
    std::vector<std::int32_t> k_cache;
    std::vector<std::int32_t> v_cache;
};

std::string layer_name(std::size_t layer, const char* suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

}  // namespace

struct Engine::BatchState {
    std::size_t batch = 0;        // number of independent KV streams
    std::size_t scratch_cap = 0;  // capacity of per-slot activation/logit scratch (>= batch)
    std::size_t max_ctx = 0;
    std::size_t v_stride = 0;  // padded stride >= max_ctx avoiding 4K L1d set-aliasing
    std::size_t num_layers = 0;
    std::size_t dim = 0;
    std::size_t q_dim = 0;
    std::size_t ffn = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 64;
    std::size_t gqa_group = 0;
    std::size_t kv_dim = 0;
    std::size_t qkv_dim = 0;
    std::size_t gate_up_dim = 0;
    std::int32_t attn_scale_log2e_q16 = kAttnScaleLog2E64;
    std::uint32_t vocab = 0;
    std::vector<std::uint64_t> pos;
    // Per-layer KV caches:
    //   k_caches[layer] = [batch][kv_heads][max_ctx][kHeadDim] (contiguous along t per KV head)
    //   v_caches[layer] = [batch][kv_dim][max_ctx]             (contiguous along t per KV dim)
    std::vector<std::vector<std::int32_t>> k_caches;
    std::vector<std::vector<std::int32_t>> v_caches;
    std::vector<std::vector<std::uint8_t>> k_fits_28;
    std::vector<std::vector<std::uint32_t>> v_max_abs;
    bool quarot_kv = false;
    std::vector<std::vector<std::int16_t>> k_caches_i16;
    std::vector<std::vector<std::int16_t>> v_caches_i16;
    std::vector<std::vector<std::uint8_t>> k_shifts;
    std::vector<std::vector<std::uint8_t>> v_shifts;
    std::vector<std::vector<std::uint32_t>> v_head_max_abs;
    // Per-slot scratch buffers (grown on demand, zero per-token heap allocs).
    std::vector<std::vector<std::int32_t>> hidden;
    std::vector<std::vector<std::int32_t>> norm_wide;
    std::vector<std::vector<std::int32_t>> qkv;
    std::vector<std::vector<std::int32_t>> ctx;
    std::vector<std::vector<std::int32_t>> gate_up;
    std::vector<std::vector<std::int32_t>> ffn_act;
    std::vector<std::vector<std::int32_t>> projected;
    std::vector<std::vector<std::int32_t>> ffn_out;
    std::vector<std::vector<std::int32_t>> logits_in;
    std::vector<std::vector<std::int32_t>> logits;
    std::vector<std::vector<std::int32_t>> tap;
    // Pointer arrays and causal slot metadata reused across calls.
    std::vector<const std::int32_t*> in_ptrs;
    std::vector<std::int32_t*> out_ptrs;
    std::vector<std::size_t> causal_lanes;
    std::vector<std::uint64_t> causal_pos;
    std::vector<std::uint8_t> slot_k_ok28;
    std::vector<std::uint32_t> slot_v_max;
    std::vector<std::uint32_t> slot_v_head_max;
    // Optional VRAM-resident GPU KV cache + slot metadata (used when cuda_enabled() && !quarot_kv).
    std::shared_ptr<void> gpu_kv;
    bool gpu_kv_attempted = false;
    bool gpu_kv_active = false;
    std::vector<std::uint32_t> gpu_slot_lanes;
    std::vector<std::uint32_t> gpu_slot_pos;
    std::vector<std::int32_t*> gpu_lin_ptrs;
    std::vector<std::int32_t*> gpu_tap_ptrs;
};

struct Engine::Impl {
    gguf::ModelFile model;
    std::size_t dim = 0;
    std::size_t q_dim = 0;
    std::size_t ffn = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 64;
    std::size_t gqa_group = 0;
    std::size_t kv_dim = 0;
    std::size_t qkv_dim = 0;
    std::size_t gate_up_dim = 0;
    std::int32_t attn_scale_log2e_q16 = kAttnScaleLog2E64;
    bool has_qk_norm = false;
    bool neox_rope = false;
    bool use_custom_rope = false;
    std::size_t cuda_weight_bytes_est = 0;
    std::vector<std::int16_t> rope_cos_q1_14;
    std::vector<std::int16_t> rope_sin_q1_14;
    std::vector<Layer> layers;
    std::vector<intk::CudaLayerDesc> cuda_layers;
    std::vector<Q8_0_Block> token_embd;
    std::vector<Q8_0_Block> output_weight;  // non-empty when model has untied output.weight
    std::vector<std::int32_t> output_norm;  // Q19.12
    std::vector<std::int32_t> hidden;
    std::vector<std::int32_t> logits_in;
    std::vector<std::int32_t> logits;
    std::vector<std::int32_t> tap;  // copy of `hidden` after block tap_layer (read-only export)
    // Hoisted single-stream scratch buffers (eliminates ~70 heap allocs/token).
    std::vector<std::int32_t> norm_wide;
    std::vector<std::int32_t> qkv;
    std::vector<std::int32_t> ctx;
    std::vector<std::int32_t> gate_up;
    std::vector<std::int32_t> ffn_act;
    std::vector<std::int32_t> projected;
    std::vector<std::int32_t> ffn_out;
    int tap_layer = -1;
    std::vector<std::size_t> last_layer_saturation;
    std::uint64_t pos = 0;
    std::uint32_t vocab = 0;
    std::int32_t bos = 1;
    std::int32_t eps_q6_24 = 1;

    [[nodiscard]] const std::vector<Q8_0_Block>& lm_head_weights() const {
        return output_weight.empty() ? token_embd : output_weight;
    }

    void apply_rope_heads(std::int32_t* x, std::size_t heads_n, std::uint32_t p) const {
        if (use_custom_rope || neox_rope) {
            const std::int16_t* cos_p = use_custom_rope ? rope_cos_q1_14.data() : tables::kRopeCosQ1_14.data();
            const std::int16_t* sin_p = use_custom_rope ? rope_sin_q1_14.data() : tables::kRopeSinQ1_14.data();
            apply_rope_custom(x, heads_n, head_dim, p, neox_rope, cos_p, sin_p);
        } else {
            intk::rope_heads_q16_15(x, heads_n, head_dim, p);
        }
    }

    void evict_cuda_weights() {
        if (!token_embd.empty()) intk::cuda_evict_weights(token_embd.data());
        if (!output_weight.empty()) intk::cuda_evict_weights(output_weight.data());
        if (!output_norm.empty()) intk::cuda_evict_i32(output_norm.data());
        if (!rope_cos_q1_14.empty()) intk::cuda_evict_i16(rope_cos_q1_14.data());
        if (!rope_sin_q1_14.empty()) intk::cuda_evict_i16(rope_sin_q1_14.data());
        for (const auto& l : layers) {
            if (!l.attn_norm.empty()) intk::cuda_evict_i32(l.attn_norm.data());
            if (!l.q_norm.empty()) intk::cuda_evict_i32(l.q_norm.data());
            if (!l.k_norm.empty()) intk::cuda_evict_i32(l.k_norm.data());
            if (!l.ffn_norm.empty()) intk::cuda_evict_i32(l.ffn_norm.data());
            if (!l.qkv.empty()) intk::cuda_evict_weights(l.qkv.data());
            if (!l.o.empty()) intk::cuda_evict_weights(l.o.data());
            if (!l.gate_up.empty()) intk::cuda_evict_weights(l.gate_up.data());
            if (!l.ffn_down.empty()) intk::cuda_evict_weights(l.ffn_down.data());
        }
    }

    ~Impl() {
        evict_cuda_weights();
    }

    void load(const std::string& path) {
        evict_cuda_weights();
        model = gguf::read_model_file(path);
        dim = static_cast<std::size_t>(model.config.embedding_length);
        ffn = static_cast<std::size_t>(model.config.feed_forward_length);
        heads = static_cast<std::size_t>(model.config.head_count);
        kv_heads = static_cast<std::size_t>(model.config.head_count_kv);
        const std::size_t rope_dim = static_cast<std::size_t>(model.config.rope_dimension_count);
        if (dim == 0 || (dim % 32u) != 0 || ffn == 0 || (ffn % 32u) != 0 ||
            heads == 0 || kv_heads == 0 || (heads % kv_heads) != 0 ||
            (rope_dim != 64u && rope_dim != 128u)) {
            throw std::runtime_error("unsupported HDET2 model geometry");
        }
        head_dim = rope_dim;
        q_dim = heads * head_dim;
        if ((q_dim % 32u) != 0) throw std::runtime_error("unsupported HDET2 q_dim geometry");
        gqa_group = heads / kv_heads;
        kv_dim = kv_heads * head_dim;
        qkv_dim = q_dim + 2u * kv_dim;
        gate_up_dim = 2u * ffn;
        attn_scale_log2e_q16 = (head_dim == 128u) ? kAttnScaleLog2E128 : kAttnScaleLog2E64;
        neox_rope = (model.config.architecture == "qwen3");
        vocab = static_cast<std::uint32_t>(model.config.vocab_size);
        bos = model.tokenizer.bos_id >= 0
                  ? static_cast<std::int32_t>(model.tokenizer.bos_id)
                  : (model.tokenizer.eos_id >= 0 ? static_cast<std::int32_t>(model.tokenizer.eos_id) : 1);
        eps_q6_24 = f32_bits_to_q6_24(model.config.rms_eps_f32_bits);

        const std::uint32_t effective_rope_base =
            model.config.rope_freq_base_f32_bits != 0u ? model.config.rope_freq_base_f32_bits : kDefaultRopeBaseBits;
        if (head_dim != 64u || effective_rope_base != kDefaultRopeBaseBits) {
            use_custom_rope = true;
            build_custom_rope_tables(effective_rope_base, head_dim / 2u, rope_cos_q1_14, rope_sin_q1_14);
        } else {
            use_custom_rope = false;
            rope_cos_q1_14.clear();
            rope_sin_q1_14.clear();
        }

        token_embd = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, "token_embd.weight"));
        if (const auto* out_w = gguf::find_tensor(model, "output.weight"); out_w != nullptr) {
            output_weight = gguf::read_q8_0_tensor(model, *out_w);
        } else {
            output_weight.clear();
        }
        output_norm = gguf::read_f32_tensor_q19_12(model, gguf::require_tensor(model, "output_norm.weight"));
        if (output_norm.size() != dim) throw std::runtime_error("HDET2 output_norm size mismatch");

        has_qk_norm = false;
        layers.clear();
        layers.resize(static_cast<std::size_t>(model.config.block_count));
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto& l = layers[i];
            l.attn_norm = gguf::read_f32_tensor_q19_12(model, gguf::require_tensor(model, layer_name(i, "attn_norm.weight")));
            l.ffn_norm = gguf::read_f32_tensor_q19_12(model, gguf::require_tensor(model, layer_name(i, "ffn_norm.weight")));
            if (l.attn_norm.size() != dim || l.ffn_norm.size() != dim) {
                throw std::runtime_error("HDET2 layer norm size mismatch");
            }
            const auto* qn = gguf::find_tensor(model, layer_name(i, "attn_q_norm.weight"));
            const auto* kn = gguf::find_tensor(model, layer_name(i, "attn_k_norm.weight"));
            if ((qn != nullptr) != (kn != nullptr)) {
                throw std::runtime_error("HDET2 partial QK-Norm tensors in layer " + std::to_string(i));
            }
            if (qn != nullptr) {
                l.q_norm = gguf::read_f32_tensor_q19_12(model, *qn);
                l.k_norm = gguf::read_f32_tensor_q19_12(model, *kn);
                if (l.q_norm.size() != head_dim || l.k_norm.size() != head_dim) {
                    throw std::runtime_error("HDET2 QK-Norm size mismatch");
                }
                has_qk_norm = true;
            }
            auto wq = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "attn_q.weight")));
            auto wk = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "attn_k.weight")));
            auto wv = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "attn_v.weight")));
            l.qkv.reserve(wq.size() + wk.size() + wv.size());
            l.qkv.insert(l.qkv.end(), wq.begin(), wq.end());
            l.qkv.insert(l.qkv.end(), wk.begin(), wk.end());
            l.qkv.insert(l.qkv.end(), wv.begin(), wv.end());
            l.o = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "attn_output.weight")));
            auto wg = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "ffn_gate.weight")));
            auto wu = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "ffn_up.weight")));
            l.gate_up.reserve(wg.size() + wu.size());
            l.gate_up.insert(l.gate_up.end(), wg.begin(), wg.end());
            l.gate_up.insert(l.gate_up.end(), wu.begin(), wu.end());
            l.ffn_down = gguf::read_q8_0_tensor(model, gguf::require_tensor(model, layer_name(i, "ffn_down.weight")));
            l.k_cache.assign(kCtx * kv_dim, 0);
            l.v_cache.assign(kCtx * kv_dim, 0);
        }
        hidden.assign(dim, 0);
        logits_in.assign(dim, 0);
        logits.assign(vocab, 0);
        norm_wide.assign(dim, 0);
        qkv.assign(qkv_dim, 0);
        ctx.assign(q_dim, 0);
        gate_up.assign(gate_up_dim, 0);
        ffn_act.assign(ffn, 0);
        projected.assign(dim, 0);
        ffn_out.assign(dim, 0);
        last_layer_saturation.assign(layers.size(), 0);
        cuda_layers.resize(layers.size());
        auto weight_vram_bytes = [](const std::vector<Q8_0_Block>& w) -> std::size_t {
            bool is_q4 = true;
            for (const auto& blk : w) {
                for (std::size_t k = 0; k < 32u; ++k) {
                    if (blk.qs[k] < -8 || blk.qs[k] > 7) {
                        is_q4 = false;
                        break;
                    }
                }
                if (!is_q4) break;
            }
            return w.size() * ((is_q4 ? 16u : 32u) + 4u);
        };
        cuda_weight_bytes_est = weight_vram_bytes(lm_head_weights());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& l = layers[i];
            cuda_weight_bytes_est += weight_vram_bytes(l.qkv) + weight_vram_bytes(l.o) +
                                     weight_vram_bytes(l.gate_up) + weight_vram_bytes(l.ffn_down);
            cuda_layers[i] = intk::CudaLayerDesc{
                l.attn_norm.data(),
                l.q_norm.empty() ? nullptr : l.q_norm.data(),
                l.k_norm.empty() ? nullptr : l.k_norm.data(),
                l.ffn_norm.data(),
                l.qkv.data(),
                l.o.data(),
                l.gate_up.data(),
                l.ffn_down.data(),
            };
        }
    }

    void reset() {
        pos = 0;
        run_token(bos);
    }

    void run_token(std::int32_t token) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) throw std::runtime_error("HDET1 token out of vocab");
        if (pos >= kCtx) pos = 0;
        const auto blocks_per_row = dim / 32u;
        intk::dequantize_q8_0_row_q16_15(token_embd.data() + static_cast<std::size_t>(token) * blocks_per_row, blocks_per_row, hidden.data());

        for (std::size_t layer_idx = 0; layer_idx < layers.size(); ++layer_idx) {
            auto& l = layers[layer_idx];
            std::size_t layer_sat = 0;
            intk::rmsnorm_q16_15_to_q16_15(hidden.data(), l.attn_norm.data(), dim, eps_q6_24, norm_wide.data());
            layer_sat += sat_count(norm_wide);
            matvec_wide32(l.qkv, qkv_dim, dim, norm_wide, qkv);
            layer_sat += sat_count(qkv);
            std::int32_t* q_ptr = qkv.data();
            std::int32_t* k_ptr = q_ptr + q_dim;
            const std::int32_t* v_ptr = k_ptr + kv_dim;
            apply_head_norm_inplace(q_ptr, heads, head_dim, l.q_norm, eps_q6_24);
            apply_head_norm_inplace(k_ptr, kv_heads, head_dim, l.k_norm, eps_q6_24);
            apply_rope_heads(q_ptr, heads, static_cast<std::uint32_t>(pos));
            apply_rope_heads(k_ptr, kv_heads, static_cast<std::uint32_t>(pos));
            std::copy(k_ptr, k_ptr + kv_dim, l.k_cache.begin() + static_cast<std::ptrdiff_t>(pos * kv_dim));
            for (std::size_t i = 0; i < kv_dim; ++i) l.v_cache[i * kCtx + pos] = v_ptr[i];
            attention(l, q_ptr, ctx);
            matvec_wide32(l.o, dim, q_dim, ctx, projected);
            layer_sat += sat_count(ctx) + sat_count(projected);
            for (std::size_t i = 0; i < dim; ++i) hidden[i] = intk::add_sat_q16_15(hidden[i], projected[i]);
            layer_sat += sat_count(hidden);

            intk::rmsnorm_q16_15_to_q16_15(hidden.data(), l.ffn_norm.data(), dim, eps_q6_24, norm_wide.data());
            layer_sat += sat_count(norm_wide);
            matvec_wide32(l.gate_up, gate_up_dim, dim, norm_wide, gate_up);
            layer_sat += sat_count(gate_up);
            const std::int32_t* gate_ptr = gate_up.data();
            const std::int32_t* up_ptr = gate_ptr + ffn;
            for (std::size_t i = 0; i < ffn; ++i) {
                const auto silu = intk::silu_q16_15(gate_ptr[i]);
                ffn_act[i] = intk::sat_q16_15(intk::round_shift_even(static_cast<std::int64_t>(silu) * up_ptr[i], 15));
            }
            layer_sat += sat_count(ffn_act);
            matvec_wide32(l.ffn_down, dim, ffn, ffn_act, ffn_out);
            layer_sat += sat_count(ffn_out);
            for (std::size_t i = 0; i < dim; ++i) hidden[i] = intk::add_sat_q16_15(hidden[i], ffn_out[i]);
            layer_sat += sat_count(hidden);
            last_layer_saturation[layer_idx] = layer_sat;
            if (tap_layer >= 0 && static_cast<std::size_t>(tap_layer) == layer_idx) tap.assign(hidden.begin(), hidden.end());
        }

        intk::rmsnorm_q16_15_to_q16_15(hidden.data(), output_norm.data(), dim, eps_q6_24, logits_in.data());
        intk::matvec_q8_0_q16_15_wide(lm_head_weights().data(), vocab, dim, logits_in.data(), logits.data());
        ++pos;
    }

    struct AttnJob {
        const Impl* self;
        const Layer* layer;
        const std::int32_t* q;
        std::int32_t* out;
    };

    static void attention_heads(std::size_t head_begin, std::size_t head_end, void* ctx) {
        const auto& job = *static_cast<const AttnJob*>(ctx);
        const auto& self = *job.self;
        const auto& l = *job.layer;
        const auto pos = self.pos;
        const std::size_t kv_dim = self.kv_dim;
        const std::size_t gqa_group = self.gqa_group;
        const std::size_t hd = self.head_dim;
        const std::int32_t sc_log2e = self.attn_scale_log2e_q16;
        thread_local std::vector<std::int32_t> scores;
        thread_local std::vector<std::uint32_t> weights;
        scores.resize(static_cast<std::size_t>(pos) + 1u);
        weights.resize(scores.size());
        for (std::size_t head = head_begin; head < head_end; ++head) {
            const auto kv_head = head / gqa_group;
            const auto* qh = job.q + head * hd;
            std::int32_t max_score = std::numeric_limits<std::int32_t>::min();
            for (std::size_t t = 0; t <= pos; ++t) {
                const auto score = intk::attn_score_q3_12(qh, l.k_cache.data() + t * kv_dim + kv_head * hd, hd);
                scores[t] = score;
                if (score > max_score) max_score = score;
            }
            std::uint64_t weight_sum = 0;
            for (std::size_t t = 0; t < scores.size(); ++t) {
                weights[t] = score_weight(max_score, scores[t], sc_log2e);
                weight_sum += weights[t];
            }
            for (std::size_t i = 0; i < hd; ++i) {
                job.out[head * hd + i] =
                    intk::attn_weighted_avg_q16_15(weights.data(), l.v_cache.data() + (kv_head * hd + i) * kCtx, weights.size(), weight_sum);
            }
        }
    }

    void attention(const Layer& l, const std::int32_t* q_ptr, std::vector<std::int32_t>& out) const {
        out.assign(q_dim, 0);
        AttnJob job{this, &l, q_ptr, out.data()};
        intk::parallel_for(heads, &attention_heads, &job);
    }

    struct BatchAttnJob {
        Engine::BatchState* state;
        std::size_t layer_idx;
        std::size_t active_batch;
    };

    static void quantize_quarot_kv_slot(
        const std::int32_t* k_ptr, const std::int32_t* v_ptr,
        std::size_t lane, std::uint32_t p, std::size_t kv_heads, std::size_t max_ctx,
        std::vector<std::int16_t>& kc_i16, std::vector<std::int16_t>& vc_i16,
        std::vector<std::uint8_t>& k_sh, std::vector<std::uint8_t>& v_sh,
        std::uint32_t* slot_v_head_max_out) {
        constexpr std::size_t kQrHeadDim = 64u;
        for (std::size_t kh = 0; kh < kv_heads; ++kh) {
            const std::size_t head_base = lane * kv_heads + kh;
            const std::size_t pos_idx = head_base * max_ctx + p;
            intk::quantize_quarot_head_i16(k_ptr + kh * kQrHeadDim,
                                           kc_i16.data() + pos_idx * kQrHeadDim,
                                           k_sh[pos_idx]);
            intk::quantize_quarot_head_i16(v_ptr + kh * kQrHeadDim,
                                           vc_i16.data() + pos_idx * kQrHeadDim,
                                           v_sh[pos_idx],
                                           slot_v_head_max_out + kh);
        }
    }

    // Fused GQA attention for arbitrary gqa_group = heads / kv_heads (chunked 3-wide to reuse
    // exact AVX-512 VNNI / AVX2 / scalar GQA3 kernels with zero overhead for gqa_group == 3).
    static void attention_kv_group_impl(
        Engine::BatchState& st, std::size_t layer_idx,
        std::size_t lane, std::size_t act_slot, std::size_t kv_head, std::size_t seq_len,
        std::int32_t* scores0, std::int32_t* scores1, std::int32_t* scores2,
        std::uint32_t* weights0, std::uint32_t* weights1, std::uint32_t* weights2) {
        const std::size_t gqa_group = st.gqa_group;
        const std::size_t h_base = kv_head * gqa_group;
        const std::size_t kv_heads = st.kv_heads;
        const std::size_t hd = st.head_dim;
        const std::size_t kv_dim = st.kv_dim;
        const std::size_t max_ctx = st.max_ctx;
        const std::size_t v_stride = st.v_stride;
        const std::int32_t sc_log2e = st.attn_scale_log2e_q16;
        const std::int32_t* q_slot = st.qkv[act_slot].data();
        std::int32_t* ctx_slot = st.ctx[act_slot].data();
        alignas(64) std::int32_t scratch_o1[kMaxHeadDim];
        alignas(64) std::int32_t scratch_o2[kMaxHeadDim];

        if (st.quarot_kv) {
            constexpr std::size_t kQrHeadDim = 64u;
            const std::size_t head_idx = lane * kv_heads + kv_head;
            const std::size_t kv_off = head_idx * max_ctx;
            const std::int16_t* k_base = st.k_caches_i16[layer_idx].data() + kv_off * kQrHeadDim;
            const std::uint8_t* k_sh = st.k_shifts[layer_idx].data() + kv_off;
            const std::int16_t* v_base = st.v_caches_i16[layer_idx].data() + kv_off * kQrHeadDim;
            const std::uint8_t* v_sh = st.v_shifts[layer_idx].data() + kv_off;
            const std::uint32_t v_hmax = st.v_head_max_abs[layer_idx][head_idx];
            for (std::size_t g = 0; g < gqa_group; g += 3u) {
                const std::size_t rem = std::min<std::size_t>(3u, gqa_group - g);
                const std::size_t h0 = h_base + g;
                const std::size_t h1 = h0 + (rem > 1u ? 1u : 0u);
                const std::size_t h2 = h0 + (rem > 2u ? 2u : 0u);
                const std::int32_t* q0 = q_slot + h0 * kQrHeadDim;
                const std::int32_t* q1 = q_slot + h1 * kQrHeadDim;
                const std::int32_t* q2 = q_slot + h2 * kQrHeadDim;
                std::int32_t max0 = std::numeric_limits<std::int32_t>::min();
                std::int32_t max1 = max0;
                std::int32_t max2 = max0;
                intk::attn_scores_gqa3_quarot_i16_q3_12(q0, q1, q2, k_base, k_sh, seq_len,
                                                        scores0, scores1, scores2, max0, max1, max2);
                std::uint64_t ws0 = 0, ws1 = 0, ws2 = 0;
                intk::attn_score_weights_q0_30(scores0, seq_len, max0, weights0, ws0, sc_log2e);
                intk::attn_score_weights_q0_30(scores1, seq_len, max1, weights1, ws1, sc_log2e);
                intk::attn_score_weights_q0_30(scores2, seq_len, max2, weights2, ws2, sc_log2e);
                std::int32_t* o0 = ctx_slot + h0 * kQrHeadDim;
                std::int32_t* o1 = rem > 1u ? (ctx_slot + h1 * kQrHeadDim) : scratch_o1;
                std::int32_t* o2 = rem > 2u ? (ctx_slot + h2 * kQrHeadDim) : scratch_o2;
                intk::attn_weighted_avg_gqa3_quarot_i16_rows(
                    weights0, weights1, weights2, v_base, v_sh, seq_len, ws0, ws1, ws2, v_hmax, o0, o1, o2);
            }
            return;
        }

        const auto& kc = st.k_caches[layer_idx];
        const auto& vc = st.v_caches[layer_idx];
        const std::int32_t* k_base = kc.data() + (lane * kv_heads + kv_head) * max_ctx * hd;
        const bool k_ok28 = st.k_fits_28[layer_idx][lane * kv_heads + kv_head] != 0;
        const std::int32_t* lane_v = vc.data() + lane * kv_dim * v_stride;
        const std::uint32_t* lane_vmax = st.v_max_abs[layer_idx].data() + lane * kv_dim;
        for (std::size_t g = 0; g < gqa_group; g += 3u) {
            const std::size_t rem = std::min<std::size_t>(3u, gqa_group - g);
            const std::size_t h0 = h_base + g;
            const std::size_t h1 = h0 + (rem > 1u ? 1u : 0u);
            const std::size_t h2 = h0 + (rem > 2u ? 2u : 0u);
            const std::int32_t* q0 = q_slot + h0 * hd;
            const std::int32_t* q1 = q_slot + h1 * hd;
            const std::int32_t* q2 = q_slot + h2 * hd;
            std::int32_t max0 = std::numeric_limits<std::int32_t>::min();
            std::int32_t max1 = max0;
            std::int32_t max2 = max0;
            intk::attn_scores_gqa3_q3_12(q0, q1, q2, k_base, seq_len, hd, k_ok28,
                                         scores0, scores1, scores2, max0, max1, max2);
            std::uint64_t ws0 = 0, ws1 = 0, ws2 = 0;
            intk::attn_score_weights_q0_30(scores0, seq_len, max0, weights0, ws0, sc_log2e);
            intk::attn_score_weights_q0_30(scores1, seq_len, max1, weights1, ws1, sc_log2e);
            intk::attn_score_weights_q0_30(scores2, seq_len, max2, weights2, ws2, sc_log2e);
            std::int32_t* o0 = ctx_slot + h0 * hd;
            std::int32_t* o1 = rem > 1u ? (ctx_slot + h1 * hd) : scratch_o1;
            std::int32_t* o2 = rem > 2u ? (ctx_slot + h2 * hd) : scratch_o2;
            intk::attn_weighted_avg_gqa3_rows(
                weights0, weights1, weights2,
                lane_v + kv_head * hd * v_stride, v_stride, hd, seq_len,
                ws0, ws1, ws2, lane_vmax + kv_head * hd,
                o0, o1, o2);
        }
    }

    static void attention_batch_kv_groups(std::size_t begin, std::size_t end, void* ctx) {
        const auto& job = *static_cast<const BatchAttnJob*>(ctx);
        auto& st = *job.state;
        const std::size_t kv_heads = st.kv_heads;
        thread_local std::vector<std::int32_t> scores0, scores1, scores2;
        thread_local std::vector<std::uint32_t> weights0, weights1, weights2;
        for (std::size_t work = begin; work < end; ++work) {
            const std::size_t lane = work / kv_heads;
            const std::size_t kv_head = work % kv_heads;
            const std::size_t seq_len = static_cast<std::size_t>(st.pos[lane]) + 1u;
            scores0.resize(seq_len);
            scores1.resize(seq_len);
            scores2.resize(seq_len);
            weights0.resize(seq_len);
            weights1.resize(seq_len);
            weights2.resize(seq_len);
            attention_kv_group_impl(st, job.layer_idx, lane, lane, kv_head, seq_len,
                                    scores0.data(), scores1.data(), scores2.data(),
                                    weights0.data(), weights1.data(), weights2.data());
        }
    }

    struct LanePrepJob {
        const Impl* self;
        Engine::BatchState* st;
        const Layer* layer;
        const Layer* next_layer;
        std::size_t layer_idx;
        int phase;  // 0=attn_norm, 1=qknorm+rope+kv, 2=add_o+ffn_norm, 3=silu_mul, 4=add_ffn+tap+(next_attn_norm or final_norm)
    };

    static void lane_prep_range(std::size_t begin, std::size_t end, void* ctx) {
        const auto& j = *static_cast<const LanePrepJob*>(ctx);
        auto& st = *j.st;
        const auto& self = *j.self;
        const std::size_t dim = self.dim;
        const std::size_t q_dim = self.q_dim;
        const std::size_t ffn = self.ffn;
        const std::size_t heads = self.heads;
        const std::size_t kv_heads = self.kv_heads;
        const std::size_t hd = self.head_dim;
        const std::size_t kv_dim = self.kv_dim;
        const std::size_t max_ctx = st.max_ctx;
        if (j.phase == 0) {
            const auto& l = *j.layer;
            for (std::size_t lane = begin; lane < end; ++lane) {
                intk::rmsnorm_q16_15_to_q16_15(st.hidden[lane].data(), l.attn_norm.data(), dim, self.eps_q6_24, st.norm_wide[lane].data());
            }
        } else if (j.phase == 1) {
            const auto& l = *j.layer;
            if (st.quarot_kv) {
                auto& kc_i16 = st.k_caches_i16[j.layer_idx];
                auto& vc_i16 = st.v_caches_i16[j.layer_idx];
                auto& k_sh = st.k_shifts[j.layer_idx];
                auto& v_sh = st.v_shifts[j.layer_idx];
                auto& vm_head = st.v_head_max_abs[j.layer_idx];
                thread_local std::vector<std::uint32_t> slot_vmax;
                slot_vmax.resize(kv_heads);
                for (std::size_t lane = begin; lane < end; ++lane) {
                    const auto p = static_cast<std::uint32_t>(st.pos[lane]);
                    std::int32_t* q_ptr = st.qkv[lane].data();
                    std::int32_t* k_ptr = q_ptr + q_dim;
                    const std::int32_t* v_ptr = k_ptr + kv_dim;
                    apply_head_norm_inplace(q_ptr, heads, hd, l.q_norm, self.eps_q6_24);
                    apply_head_norm_inplace(k_ptr, kv_heads, hd, l.k_norm, self.eps_q6_24);
                    self.apply_rope_heads(q_ptr, heads, p);
                    self.apply_rope_heads(k_ptr, kv_heads, p);
                    quantize_quarot_kv_slot(k_ptr, v_ptr, lane, p, kv_heads, max_ctx, kc_i16, vc_i16, k_sh, v_sh, slot_vmax.data());
                    std::uint32_t* lvm = vm_head.data() + lane * kv_heads;
                    if (p == 0) {
                        for (std::size_t kh = 0; kh < kv_heads; ++kh) lvm[kh] = slot_vmax[kh];
                    } else {
                        for (std::size_t kh = 0; kh < kv_heads; ++kh) {
                            if (slot_vmax[kh] > lvm[kh]) lvm[kh] = slot_vmax[kh];
                        }
                    }
                }
                return;
            }
            auto& kc = st.k_caches[j.layer_idx];
            auto& vc = st.v_caches[j.layer_idx];
            auto& kf = st.k_fits_28[j.layer_idx];
            auto& vm = st.v_max_abs[j.layer_idx];
            for (std::size_t lane = begin; lane < end; ++lane) {
                const auto p = static_cast<std::uint32_t>(st.pos[lane]);
                std::int32_t* q_ptr = st.qkv[lane].data();
                std::int32_t* k_ptr = q_ptr + q_dim;
                const std::int32_t* v_ptr = k_ptr + kv_dim;
                apply_head_norm_inplace(q_ptr, heads, hd, l.q_norm, self.eps_q6_24);
                apply_head_norm_inplace(k_ptr, kv_heads, hd, l.k_norm, self.eps_q6_24);
                self.apply_rope_heads(q_ptr, heads, p);
                self.apply_rope_heads(k_ptr, kv_heads, p);
                for (std::size_t kh = 0; kh < kv_heads; ++kh) {
                    std::int32_t* dst_k = kc.data() + ((lane * kv_heads + kh) * max_ctx + p) * hd;
                    const std::int32_t* src_k = k_ptr + kh * hd;
                    std::uint8_t ok28 = (p == 0) ? 1u : kf[lane * kv_heads + kh];
                    if (ok28) {
                        std::uint32_t or_shifted = 0;
                        for (std::size_t i = 0; i < hd; ++i) {
                            const std::int32_t v = src_k[i];
                            dst_k[i] = v;
                            or_shifted |= static_cast<std::uint32_t>(v) + (1u << 28);
                        }
                        if ((or_shifted & 0xe0000000u) != 0) ok28 = 0;
                    } else {
                        std::copy(src_k, src_k + hd, dst_k);
                    }
                    kf[lane * kv_heads + kh] = ok28;
                }
                std::int32_t* lane_v = vc.data() + lane * kv_dim * st.v_stride;
                std::uint32_t* lane_vm = vm.data() + lane * kv_dim;
                if (p == 0) {
                    for (std::size_t i = 0; i < kv_dim; ++i) {
                        const std::int32_t v = v_ptr[i];
                        lane_v[i * st.v_stride] = v;
                        lane_vm[i] = v < 0 ? static_cast<std::uint32_t>(-(static_cast<std::int64_t>(v))) : static_cast<std::uint32_t>(v);
                    }
                } else {
                    for (std::size_t i = 0; i < kv_dim; ++i) {
                        const std::int32_t v = v_ptr[i];
                        lane_v[i * st.v_stride + p] = v;
                        const auto mag = v < 0 ? static_cast<std::uint32_t>(-(static_cast<std::int64_t>(v))) : static_cast<std::uint32_t>(v);
                        if (mag > lane_vm[i]) lane_vm[i] = mag;
                    }
                }
            }
        } else if (j.phase == 2) {
            const auto& l = *j.layer;
            for (std::size_t lane = begin; lane < end; ++lane) {
                intk::add_sat_q16_15_vec(st.hidden[lane].data(), st.projected[lane].data(), dim);
                intk::rmsnorm_q16_15_to_q16_15(st.hidden[lane].data(), l.ffn_norm.data(), dim, self.eps_q6_24, st.norm_wide[lane].data());
            }
        } else if (j.phase == 3) {
            for (std::size_t lane = begin; lane < end; ++lane) {
                const std::int32_t* gate_ptr = st.gate_up[lane].data();
                const std::int32_t* up_ptr = gate_ptr + ffn;
                intk::silu_mul_q16_15(gate_ptr, up_ptr, ffn, st.ffn_act[lane].data());
            }
        } else if (j.phase == 4) {
            const bool do_tap = self.tap_layer >= 0 && static_cast<std::size_t>(self.tap_layer) == j.layer_idx;
            for (std::size_t lane = begin; lane < end; ++lane) {
                intk::add_sat_q16_15_vec(st.hidden[lane].data(), st.ffn_out[lane].data(), dim);
                if (do_tap) st.tap[lane].assign(st.hidden[lane].begin(), st.hidden[lane].end());
                if (j.next_layer != nullptr) {
                    intk::rmsnorm_q16_15_to_q16_15(st.hidden[lane].data(), j.next_layer->attn_norm.data(), dim, self.eps_q6_24, st.norm_wide[lane].data());
                } else {
                    intk::rmsnorm_q16_15_to_q16_15(st.hidden[lane].data(), self.output_norm.data(), dim, self.eps_q6_24, st.logits_in[lane].data());
                }
            }
        }
    }

    static void ensure_scratch(Engine::BatchState& st, std::size_t need) {
        if (need <= st.scratch_cap) return;
        const auto grow_2d = [&](std::vector<std::vector<std::int32_t>>& v, std::size_t width) {
            const std::size_t old = v.size();
            v.resize(need);
            for (std::size_t i = old; i < need; ++i) v[i].assign(width, 0);
        };
        grow_2d(st.hidden, st.dim);
        grow_2d(st.norm_wide, st.dim);
        grow_2d(st.qkv, st.qkv_dim);
        grow_2d(st.ctx, st.q_dim);
        grow_2d(st.gate_up, st.gate_up_dim);
        grow_2d(st.ffn_act, st.ffn);
        grow_2d(st.projected, st.dim);
        grow_2d(st.ffn_out, st.dim);
        grow_2d(st.logits_in, st.dim);
        grow_2d(st.logits, st.vocab);
        st.tap.resize(need);
        st.in_ptrs.resize(need, nullptr);
        st.out_ptrs.resize(need, nullptr);
        st.causal_lanes.resize(need, 0);
        st.causal_pos.resize(need, 0);
        st.slot_k_ok28.resize(need * st.kv_heads, 1);
        st.slot_v_max.resize(need * st.kv_dim, 0);
        st.slot_v_head_max.resize(need * st.kv_heads, 0);
        st.gpu_slot_lanes.resize(need, 0);
        st.gpu_slot_pos.resize(need, 0);
        st.gpu_lin_ptrs.resize(need, nullptr);
        st.gpu_tap_ptrs.resize(need, nullptr);
        st.scratch_cap = need;
    }

    [[nodiscard]] bool try_cuda_resident(Engine::BatchState& st,
                                         const std::uint32_t* slot_lanes,
                                         const std::uint32_t* slot_pos,
                                         std::size_t total_slots,
                                         const intk::CudaV4CodeReq* v4_code = nullptr) const {
        if (!intk::cuda_enabled() || layers.empty() || (st.quarot_kv && head_dim != 64u)) return false;
        if (!st.gpu_kv_active) {
            for (std::size_t s = 0; s < total_slots; ++s) {
                if (st.pos[slot_lanes[s]] != 0) return false;
            }
        }
        if (!st.gpu_kv_attempted) {
            st.gpu_kv_attempted = true;
            st.gpu_kv = intk::cuda_create_kv_cache(layers.size(), st.batch, kv_heads, st.max_ctx, head_dim, st.quarot_kv);
        }
        if (st.gpu_kv == nullptr) return false;

        intk::CudaForwardDesc desc{};
        desc.dim = dim;
        desc.q_dim = q_dim;
        desc.ffn = ffn;
        desc.heads = heads;
        desc.kv_heads = kv_heads;
        desc.head_dim = head_dim;
        desc.vocab = vocab;
        desc.num_layers = layers.size();
        desc.max_ctx = st.max_ctx;
        desc.batch_cap = st.batch;
        desc.eps_q6_24 = eps_q6_24;
        desc.attn_scale_log2e_q16 = attn_scale_log2e_q16;
        desc.neox_rope = neox_rope;
        desc.tap_layer = tap_layer;
        desc.layers = cuda_layers.data();
        desc.output_norm = output_norm.data();
        desc.lm_head = lm_head_weights().data();
        if (use_custom_rope) {
            desc.rope_cos = rope_cos_q1_14.data();
            desc.rope_sin = rope_sin_q1_14.data();
            desc.rope_ctx = kCtx;
        } else {
            desc.rope_cos = tables::kRopeCosQ1_14.data();
            desc.rope_sin = tables::kRopeSinQ1_14.data();
            desc.rope_ctx = tables::kRopeContext;
        }

        const bool want_tap = (v4_code == nullptr) && tap_layer >= 0 && static_cast<std::size_t>(tap_layer) < layers.size();
        for (std::size_t s = 0; s < total_slots; ++s) {
            st.in_ptrs[s] = st.hidden[s].data();
            if (v4_code == nullptr) {
                st.gpu_lin_ptrs[s] = st.logits_in[s].data();
                st.out_ptrs[s] = st.logits[s].data();
                if (want_tap) {
                    st.tap[s].resize(dim);
                    st.gpu_tap_ptrs[s] = st.tap[s].data();
                }
            }
        }
        if (!intk::cuda_forward_resident(st.gpu_kv.get(), desc, slot_lanes, slot_pos, total_slots,
                                         st.in_ptrs.data(),
                                         v4_code == nullptr ? st.gpu_lin_ptrs.data() : nullptr,
                                         v4_code == nullptr ? st.out_ptrs.data() : nullptr,
                                         want_tap ? st.gpu_tap_ptrs.data() : nullptr,
                                         v4_code)) {
            return false;
        }
        st.gpu_kv_active = true;
        return true;
    }

    static void causal_kv_write_range(std::size_t begin, std::size_t end, void* ctx) {
        const auto& j = *static_cast<const LanePrepJob*>(ctx);
        auto& st = *j.st;
        const auto& self = *j.self;
        const auto& l = *j.layer;
        const std::size_t q_dim = self.q_dim;
        const std::size_t heads = self.heads;
        const std::size_t kv_heads = self.kv_heads;
        const std::size_t hd = self.head_dim;
        const std::size_t kv_dim = self.kv_dim;
        const std::size_t max_ctx = st.max_ctx;
        if (st.quarot_kv) {
            auto& kc_i16 = st.k_caches_i16[j.layer_idx];
            auto& vc_i16 = st.v_caches_i16[j.layer_idx];
            auto& k_sh = st.k_shifts[j.layer_idx];
            auto& v_sh = st.v_shifts[j.layer_idx];
            for (std::size_t slot = begin; slot < end; ++slot) {
                const std::size_t lane = st.causal_lanes[slot];
                const auto p = static_cast<std::uint32_t>(st.causal_pos[slot]);
                std::int32_t* q_ptr = st.qkv[slot].data();
                std::int32_t* k_ptr = q_ptr + q_dim;
                const std::int32_t* v_ptr = k_ptr + kv_dim;
                apply_head_norm_inplace(q_ptr, heads, hd, l.q_norm, self.eps_q6_24);
                apply_head_norm_inplace(k_ptr, kv_heads, hd, l.k_norm, self.eps_q6_24);
                self.apply_rope_heads(q_ptr, heads, p);
                self.apply_rope_heads(k_ptr, kv_heads, p);
                quantize_quarot_kv_slot(k_ptr, v_ptr, lane, p, kv_heads, max_ctx, kc_i16, vc_i16, k_sh, v_sh,
                                        st.slot_v_head_max.data() + slot * kv_heads);
            }
            return;
        }
        auto& kc = st.k_caches[j.layer_idx];
        auto& vc = st.v_caches[j.layer_idx];
        for (std::size_t slot = begin; slot < end; ++slot) {
            const std::size_t lane = st.causal_lanes[slot];
            const auto p = static_cast<std::uint32_t>(st.causal_pos[slot]);
            std::int32_t* q_ptr = st.qkv[slot].data();
            std::int32_t* k_ptr = q_ptr + q_dim;
            const std::int32_t* v_ptr = k_ptr + kv_dim;
            apply_head_norm_inplace(q_ptr, heads, hd, l.q_norm, self.eps_q6_24);
            apply_head_norm_inplace(k_ptr, kv_heads, hd, l.k_norm, self.eps_q6_24);
            self.apply_rope_heads(q_ptr, heads, p);
            self.apply_rope_heads(k_ptr, kv_heads, p);
            for (std::size_t kh = 0; kh < kv_heads; ++kh) {
                std::int32_t* dst_k = kc.data() + ((lane * kv_heads + kh) * max_ctx + p) * hd;
                const std::int32_t* src_k = k_ptr + kh * hd;
                std::uint32_t or_shifted = 0;
                for (std::size_t i = 0; i < hd; ++i) {
                    const std::int32_t v = src_k[i];
                    dst_k[i] = v;
                    or_shifted |= static_cast<std::uint32_t>(v) + (1u << 28);
                }
                st.slot_k_ok28[slot * kv_heads + kh] = ((or_shifted & 0xe0000000u) == 0) ? 1u : 0u;
            }
            std::int32_t* lane_v = vc.data() + lane * kv_dim * st.v_stride;
            std::uint32_t* sv_max = st.slot_v_max.data() + slot * kv_dim;
            for (std::size_t i = 0; i < kv_dim; ++i) {
                const std::int32_t v = v_ptr[i];
                lane_v[i * st.v_stride + p] = v;
                sv_max[i] = v < 0 ? static_cast<std::uint32_t>(-(static_cast<std::int64_t>(v))) : static_cast<std::uint32_t>(v);
            }
        }
    }

    static void attention_causal_kv_groups(std::size_t begin, std::size_t end, void* ctx) {
        const auto& job = *static_cast<const BatchAttnJob*>(ctx);
        auto& st = *job.state;
        const std::size_t total_slots = job.active_batch;
        thread_local std::vector<std::int32_t> scores0, scores1, scores2;
        thread_local std::vector<std::uint32_t> weights0, weights1, weights2;
        for (std::size_t work = begin; work < end; ++work) {
            const std::size_t kv_head = work / total_slots;
            const std::size_t slot = work % total_slots;
            const std::size_t lane = st.causal_lanes[slot];
            const std::size_t seq_len = static_cast<std::size_t>(st.causal_pos[slot]) + 1u;
            scores0.resize(seq_len);
            scores1.resize(seq_len);
            scores2.resize(seq_len);
            weights0.resize(seq_len);
            weights1.resize(seq_len);
            weights2.resize(seq_len);
            attention_kv_group_impl(st, job.layer_idx, lane, slot, kv_head, seq_len,
                                    scores0.data(), scores1.data(), scores2.data(),
                                    weights0.data(), weights1.data(), weights2.data());
        }
    }

    void run_tokens_causal_batch_multi(Engine::BatchState& st, const std::size_t* slot_lanes,
                                       const std::int32_t* tokens, std::size_t total_slots) const {
        if (total_slots == 0) return;
        ensure_scratch(st, total_slots);
        std::vector<std::uint64_t> lane_next_pos = st.pos;
        const auto blocks_per_row = dim / 32u;
        for (std::size_t slot = 0; slot < total_slots; ++slot) {
            const std::size_t lane = slot_lanes[slot];
            if (lane >= st.batch) throw std::runtime_error("HDET2 causal batch lane out of range");
            const std::int32_t token = tokens[slot];
            if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) throw std::runtime_error("HDET2 token out of vocab");
            const std::uint64_t p = lane_next_pos[lane]++;
            if (p >= st.max_ctx) throw std::runtime_error("HDET2 causal batch exceeds max_ctx");
            st.causal_lanes[slot] = lane;
            st.causal_pos[slot] = p;
            st.gpu_slot_lanes[slot] = static_cast<std::uint32_t>(lane);
            st.gpu_slot_pos[slot] = static_cast<std::uint32_t>(p);
            intk::dequantize_q8_0_row_q16_15(token_embd.data() + static_cast<std::size_t>(token) * blocks_per_row, blocks_per_row, st.hidden[slot].data());
        }
        const bool was_gpu_active = st.gpu_kv_active;
        if (try_cuda_resident(st, st.gpu_slot_lanes.data(), st.gpu_slot_pos.data(), total_slots)) {
            st.pos = std::move(lane_next_pos);
            return;
        }
        if (was_gpu_active) {
            throw std::runtime_error("HDET2 mid-stream CUDA resident forward failed (cannot fall back to unpopulated CPU KV cache)");
        }
        st.gpu_kv_active = false;
        const auto run_mv = [&](const std::vector<Q8_0_Block>& w, std::size_t rows, std::size_t cols,
                                const std::vector<std::vector<std::int32_t>>& xs,
                                std::vector<std::vector<std::int32_t>>& ys) {
            for (std::size_t slot = 0; slot < total_slots; ++slot) {
                st.in_ptrs[slot] = xs[slot].data();
                st.out_ptrs[slot] = ys[slot].data();
            }
            intk::matvec_batch_q8_0_q16_15_wide(w.data(), rows, cols, st.in_ptrs.data(), st.out_ptrs.data(), total_slots);
        };
        const auto run_slots = [&](const Layer* l, const Layer* next_l, std::size_t layer_idx, int phase) {
            LanePrepJob job{this, &st, l, next_l, layer_idx, phase};
            if (total_slots > 16u) intk::parallel_for(total_slots, &lane_prep_range, &job);
            else lane_prep_range(0, total_slots, &job);
        };
        if (!layers.empty()) {
            run_slots(&layers[0], nullptr, 0, 0);
        }
        for (std::size_t layer_idx = 0; layer_idx < layers.size(); ++layer_idx) {
            const auto& l = layers[layer_idx];
            const Layer* next_l = (layer_idx + 1u < layers.size()) ? &layers[layer_idx + 1u] : nullptr;
            run_mv(l.qkv, qkv_dim, dim, st.norm_wide, st.qkv);
            {
                LanePrepJob kv_job{this, &st, &l, nullptr, layer_idx, 1};
                if (total_slots > 16u) intk::parallel_for(total_slots, &causal_kv_write_range, &kv_job);
                else causal_kv_write_range(0, total_slots, &kv_job);
                if (st.quarot_kv) {
                    auto& vhm = st.v_head_max_abs[layer_idx];
                    for (std::size_t slot = 0; slot < total_slots; ++slot) {
                        const std::size_t lane = st.causal_lanes[slot];
                        const std::uint64_t p = st.causal_pos[slot];
                        const std::uint32_t* sv = st.slot_v_head_max.data() + slot * kv_heads;
                        std::uint32_t* lvhm = vhm.data() + lane * kv_heads;
                        if (p == 0) {
                            for (std::size_t kh = 0; kh < kv_heads; ++kh) lvhm[kh] = sv[kh];
                        } else {
                            for (std::size_t kh = 0; kh < kv_heads; ++kh) {
                                if (sv[kh] > lvhm[kh]) lvhm[kh] = sv[kh];
                            }
                        }
                    }
                } else {
                    auto& kf = st.k_fits_28[layer_idx];
                    auto& vm = st.v_max_abs[layer_idx];
                    for (std::size_t slot = 0; slot < total_slots; ++slot) {
                        const std::size_t lane = st.causal_lanes[slot];
                        const std::uint64_t p = st.causal_pos[slot];
                        const std::uint8_t* sk = st.slot_k_ok28.data() + slot * kv_heads;
                        const std::uint32_t* sv = st.slot_v_max.data() + slot * kv_dim;
                        std::uint8_t* lkf = kf.data() + lane * kv_heads;
                        std::uint32_t* lvm = vm.data() + lane * kv_dim;
                        if (p == 0) {
                            for (std::size_t kh = 0; kh < kv_heads; ++kh) lkf[kh] = sk[kh];
                            for (std::size_t i = 0; i < kv_dim; ++i) lvm[i] = sv[i];
                        } else {
                            for (std::size_t kh = 0; kh < kv_heads; ++kh) lkf[kh] &= sk[kh];
                            for (std::size_t i = 0; i < kv_dim; ++i) {
                                if (sv[i] > lvm[i]) lvm[i] = sv[i];
                            }
                        }
                    }
                }
            }
            BatchAttnJob attn_job{&st, layer_idx, total_slots};
            intk::parallel_for(total_slots * kv_heads, &attention_causal_kv_groups, &attn_job);
            run_mv(l.o, dim, q_dim, st.ctx, st.projected);
            run_slots(&l, nullptr, layer_idx, 2);
            run_mv(l.gate_up, gate_up_dim, dim, st.norm_wide, st.gate_up);
            run_slots(&l, nullptr, layer_idx, 3);
            run_mv(l.ffn_down, dim, ffn, st.ffn_act, st.ffn_out);
            run_slots(&l, next_l, layer_idx, 4);
        }
        if (layers.empty()) {
            for (std::size_t slot = 0; slot < total_slots; ++slot) {
                intk::rmsnorm_q16_15_to_q16_15(st.hidden[slot].data(), output_norm.data(), dim, eps_q6_24, st.logits_in[slot].data());
            }
        }
        run_mv(lm_head_weights(), vocab, dim, st.logits_in, st.logits);
        st.pos = std::move(lane_next_pos);
    }

    void run_tokens_batch(Engine::BatchState& st, const std::int32_t* tokens, std::size_t active) const {
        if (active == 0) return;
        if (active > st.batch) throw std::runtime_error("HDET2 active batch exceeds BatchState capacity");
        const auto blocks_per_row = dim / 32u;
        for (std::size_t lane = 0; lane < active; ++lane) {
            const std::int32_t token = tokens[lane];
            if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) throw std::runtime_error("HDET2 token out of vocab");
            if (st.pos[lane] >= st.max_ctx) st.pos[lane] = 0;
            st.gpu_slot_lanes[lane] = static_cast<std::uint32_t>(lane);
            st.gpu_slot_pos[lane] = static_cast<std::uint32_t>(st.pos[lane]);
            intk::dequantize_q8_0_row_q16_15(token_embd.data() + static_cast<std::size_t>(token) * blocks_per_row, blocks_per_row, st.hidden[lane].data());
        }
        const bool was_gpu_active = st.gpu_kv_active;
        if (try_cuda_resident(st, st.gpu_slot_lanes.data(), st.gpu_slot_pos.data(), active)) {
            for (std::size_t lane = 0; lane < active; ++lane) ++st.pos[lane];
            return;
        }
        if (was_gpu_active) {
            throw std::runtime_error("HDET2 mid-stream CUDA resident batch forward failed (cannot fall back to unpopulated CPU KV cache)");
        }
        st.gpu_kv_active = false;
        const auto run_mv = [&](const std::vector<Q8_0_Block>& w, std::size_t rows, std::size_t cols,
                                const std::vector<std::vector<std::int32_t>>& xs,
                                std::vector<std::vector<std::int32_t>>& ys) {
            for (std::size_t lane = 0; lane < active; ++lane) {
                st.in_ptrs[lane] = xs[lane].data();
                st.out_ptrs[lane] = ys[lane].data();
            }
            intk::matvec_batch_q8_0_q16_15_wide(w.data(), rows, cols, st.in_ptrs.data(), st.out_ptrs.data(), active);
        };
        const auto run_lanes = [&](const Layer* l, const Layer* next_l, std::size_t layer_idx, int phase) {
            LanePrepJob job{this, &st, l, next_l, layer_idx, phase};
            if (active > 1) intk::parallel_for(active, &lane_prep_range, &job);
            else lane_prep_range(0, 1, &job);
        };
        if (!layers.empty()) {
            run_lanes(&layers[0], nullptr, 0, 0);
        }
        for (std::size_t layer_idx = 0; layer_idx < layers.size(); ++layer_idx) {
            const auto& l = layers[layer_idx];
            const Layer* next_l = (layer_idx + 1u < layers.size()) ? &layers[layer_idx + 1u] : nullptr;
            run_mv(l.qkv, qkv_dim, dim, st.norm_wide, st.qkv);
            run_lanes(&l, nullptr, layer_idx, 1);
            BatchAttnJob attn_job{&st, layer_idx, active};
            intk::parallel_for(active * kv_heads, &attention_batch_kv_groups, &attn_job);
            run_mv(l.o, dim, q_dim, st.ctx, st.projected);
            run_lanes(&l, nullptr, layer_idx, 2);
            run_mv(l.gate_up, gate_up_dim, dim, st.norm_wide, st.gate_up);
            run_lanes(&l, nullptr, layer_idx, 3);
            run_mv(l.ffn_down, dim, ffn, st.ffn_act, st.ffn_out);
            run_lanes(&l, next_l, layer_idx, 4);
        }
        if (layers.empty()) {
            for (std::size_t lane = 0; lane < active; ++lane) {
                intk::rmsnorm_q16_15_to_q16_15(st.hidden[lane].data(), output_norm.data(), dim, eps_q6_24, st.logits_in[lane].data());
            }
        }
        run_mv(lm_head_weights(), vocab, dim, st.logits_in, st.logits);
        for (std::size_t lane = 0; lane < active; ++lane) ++st.pos[lane];
    }

    std::string debug_summary() const {
        std::ostringstream out;
        out << "{\"layer_saturation\":[";
        for (std::size_t i = 0; i < last_layer_saturation.size(); ++i) {
            if (i) out << ',';
            out << last_layer_saturation[i];
        }
        out << "]}";
        return out.str();
    }
};

Engine::~Engine() {
    delete impl_;
}

void Engine::load(const std::string& gguf_path) {
    if (impl_ == nullptr) impl_ = new Impl();
    impl_->tap_layer = pending_tap_layer_;
    impl_->load(gguf_path);
    impl_->reset();
}

void Engine::reset() {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    impl_->reset();
}

const std::int32_t* Engine::step(std::int32_t token) {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    impl_->run_token(token);
    return impl_->logits.data();
}

const std::int32_t* Engine::logits_i32() const {
    return impl_ == nullptr || impl_->logits.empty() ? nullptr : impl_->logits.data();
}

std::uint32_t Engine::vocab_n() const {
    return impl_ == nullptr ? 0 : impl_->vocab;
}

std::int32_t Engine::bos_token() const {
    return impl_ == nullptr ? 1 : impl_->bos;
}

std::uint64_t Engine::position() const {
    return impl_ == nullptr ? 0 : impl_->pos;
}

std::size_t Engine::hidden_dim() const {
    return impl_ == nullptr ? 0 : impl_->dim;
}

std::size_t Engine::head_dim() const {
    return impl_ == nullptr ? 0 : impl_->head_dim;
}

std::size_t Engine::num_layers() const {
    return impl_ == nullptr ? 0 : impl_->layers.size();
}

std::size_t Engine::num_heads() const {
    return impl_ == nullptr ? 0 : impl_->heads;
}

std::size_t Engine::num_kv_heads() const {
    return impl_ == nullptr ? 0 : impl_->kv_heads;
}

bool Engine::has_qk_norm() const {
    return impl_ != nullptr && impl_->has_qk_norm;
}

bool Engine::has_untied_lm_head() const {
    return impl_ != nullptr && !impl_->output_weight.empty();
}

std::size_t Engine::estimated_cuda_weight_bytes() const {
    return impl_ == nullptr ? 0u : impl_->cuda_weight_bytes_est;
}

const std::int32_t* Engine::hidden_final_q16_15() const {
    return impl_ == nullptr || impl_->logits_in.empty() ? nullptr : impl_->logits_in.data();
}

void Engine::set_tap_layer(int layer) {
    pending_tap_layer_ = layer < 0 ? -1 : layer;
    if (impl_ != nullptr) {
        impl_->tap_layer = pending_tap_layer_;
        impl_->tap.clear();
    }
}

int Engine::tap_layer() const {
    return impl_ == nullptr ? pending_tap_layer_ : impl_->tap_layer;
}

const std::int32_t* Engine::hidden_tap_q16_15() const {
    return impl_ == nullptr || impl_->tap.empty() ? nullptr : impl_->tap.data();
}

std::string Engine::debug_summary() const {
    return impl_ == nullptr ? "{}" : impl_->debug_summary();
}

void Engine::BatchStateDeleter::operator()(BatchState* p) const {
    delete p;
}

Engine::BatchStatePtr Engine::make_batch_state(std::size_t batch, std::size_t max_ctx, bool quarot_kv) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (batch == 0) throw std::runtime_error("HDET2 batch size must be > 0");
    if (max_ctx == 0 || max_ctx > kCtx) max_ctx = kCtx;
    if (quarot_kv && impl_->head_dim != 64u) throw std::runtime_error("HDET2 QuaRot KV cache currently requires head_dim == 64");
    BatchStatePtr st(new BatchState());
    st->batch = batch;
    st->max_ctx = max_ctx;
    st->quarot_kv = quarot_kv;
    std::size_t vs = (max_ctx + 15u) & ~std::size_t{15};
    if ((vs & 16u) == 0) vs += 16u;
    st->v_stride = vs;
    st->num_layers = impl_->layers.size();
    st->dim = impl_->dim;
    st->q_dim = impl_->q_dim;
    st->ffn = impl_->ffn;
    st->heads = impl_->heads;
    st->kv_heads = impl_->kv_heads;
    st->head_dim = impl_->head_dim;
    st->gqa_group = impl_->gqa_group;
    st->kv_dim = impl_->kv_dim;
    st->qkv_dim = impl_->qkv_dim;
    st->gate_up_dim = impl_->gate_up_dim;
    st->attn_scale_log2e_q16 = impl_->attn_scale_log2e_q16;
    st->vocab = impl_->vocab;
    st->pos.assign(batch, 0);
    if (quarot_kv) {
        st->k_caches_i16.resize(st->num_layers);
        st->v_caches_i16.resize(st->num_layers);
        st->k_shifts.resize(st->num_layers);
        st->v_shifts.resize(st->num_layers);
        st->v_head_max_abs.resize(st->num_layers);
        for (std::size_t l = 0; l < st->num_layers; ++l) {
            st->k_caches_i16[l].assign(batch * max_ctx * st->kv_dim, 0);
            st->v_caches_i16[l].assign(batch * max_ctx * st->kv_dim, 0);
            st->k_shifts[l].assign(batch * st->kv_heads * max_ctx, 0);
            st->v_shifts[l].assign(batch * st->kv_heads * max_ctx, 0);
            st->v_head_max_abs[l].assign(batch * st->kv_heads, 0);
        }
    } else {
        st->k_caches.resize(st->num_layers);
        st->v_caches.resize(st->num_layers);
        st->k_fits_28.resize(st->num_layers);
        st->v_max_abs.resize(st->num_layers);
        for (std::size_t l = 0; l < st->num_layers; ++l) {
            st->k_caches[l].assign(batch * max_ctx * st->kv_dim, 0);
            st->v_caches[l].assign(batch * st->kv_dim * st->v_stride, 0);
            st->k_fits_28[l].assign(batch * st->kv_heads, 1);
            st->v_max_abs[l].assign(batch * st->kv_dim, 0);
        }
    }
    Impl::ensure_scratch(*st, batch);
    return st;
}

std::size_t Engine::batch_kv_cache_bytes(const BatchState& state) const {
    std::size_t bytes = 0;
    const auto add_vecs = [&bytes](const auto& vv) {
        for (const auto& v : vv) bytes += v.size() * sizeof(*v.data());
    };
    add_vecs(state.k_caches);
    add_vecs(state.v_caches);
    add_vecs(state.k_fits_28);
    add_vecs(state.v_max_abs);
    add_vecs(state.k_caches_i16);
    add_vecs(state.v_caches_i16);
    add_vecs(state.k_shifts);
    add_vecs(state.v_shifts);
    add_vecs(state.v_head_max_abs);
    return bytes;
}

void Engine::reset_batch(BatchState& state, std::size_t active_batch) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (active_batch == 0 || active_batch > state.batch) throw std::runtime_error("HDET2 invalid active_batch");
    std::vector<std::int32_t> bos_tokens(active_batch, impl_->bos);
    // Reset every lane cursor so unused lanes never block GPU residency re-entry or read stale KV.
    for (std::size_t lane = 0; lane < state.batch; ++lane) state.pos[lane] = 0;
    state.gpu_kv_active = false;
    impl_->run_tokens_batch(state, bos_tokens.data(), active_batch);
}

void Engine::clear_batch(BatchState& state, std::size_t active_batch) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (active_batch == 0 || active_batch > state.batch) throw std::runtime_error("HDET2 invalid active_batch");
    for (std::size_t lane = 0; lane < state.batch; ++lane) state.pos[lane] = 0;
    state.gpu_kv_active = false;
}

void Engine::rewind_batch_lane(BatchState& state, std::size_t lane, std::uint64_t new_pos) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (lane >= state.batch) throw std::runtime_error("HDET2 invalid lane in rewind_batch_lane");
    if (new_pos > state.pos[lane]) throw std::runtime_error("HDET2 rewind_batch_lane cannot advance pos");
    state.pos[lane] = new_pos;
}

std::uint64_t Engine::batch_position(const BatchState& state, std::size_t lane) const {
    if (lane >= state.pos.size()) throw std::runtime_error("HDET2 invalid lane in batch_position");
    return state.pos[lane];
}

void Engine::step_batch(BatchState& state, const std::int32_t* tokens, std::size_t active_batch) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    impl_->run_tokens_batch(state, tokens, active_batch);
}

void Engine::step_causal_batch(BatchState& state, const std::int32_t* tokens, std::size_t count, std::size_t lane) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (count == 0) return;
    if (lane >= state.batch) throw std::runtime_error("HDET2 invalid lane in step_causal_batch");
    std::vector<std::size_t> lanes(count, lane);
    impl_->run_tokens_causal_batch_multi(state, lanes.data(), tokens, count);
}

void Engine::step_causal_batch_multi(BatchState& state, const std::size_t* slot_lanes, const std::int32_t* tokens, std::size_t total_slots) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    impl_->run_tokens_causal_batch_multi(state, slot_lanes, tokens, total_slots);
}

bool Engine::reset_batch_v4_code(BatchState& state,
                                 std::size_t active_batch,
                                 const intk::CudaCanonMaskDesc* canon_mask,
                                 const std::int32_t* prev_tokens,
                                 const std::uint32_t* inputs,
                                 std::uint32_t freq_total,
                                 bool decode_mode,
                                 intk::CudaV4CodeResult* out) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (active_batch == 0 || active_batch > state.batch) throw std::runtime_error("HDET2 invalid active_batch");
    if (!intk::cuda_enabled() || impl_->layers.empty() || (state.quarot_kv && impl_->head_dim != 64u)) return false;
    const auto blocks_per_row = impl_->dim / 32u;
    const auto bos = impl_->bos;
    for (std::size_t lane = 0; lane < active_batch; ++lane) {
        state.pos[lane] = 0;
        state.gpu_slot_lanes[lane] = static_cast<std::uint32_t>(lane);
        state.gpu_slot_pos[lane] = 0u;
        intk::dequantize_q8_0_row_q16_15(impl_->token_embd.data() + static_cast<std::size_t>(bos) * blocks_per_row,
                                         blocks_per_row, state.hidden[lane].data());
    }
    state.gpu_kv_active = false;
    intk::CudaV4CodeReq req{};
    req.canon_mask = canon_mask;
    req.prev_tokens = prev_tokens;
    req.inputs = inputs;
    req.freq_total = freq_total;
    req.decode_mode = decode_mode;
    req.out = out;
    if (!impl_->try_cuda_resident(state, state.gpu_slot_lanes.data(), state.gpu_slot_pos.data(), active_batch, &req)) {
        return false;
    }
    for (std::size_t lane = 0; lane < active_batch; ++lane) state.pos[lane] = 1u;
    return true;
}

bool Engine::step_batch_v4_code(BatchState& state,
                                const std::int32_t* tokens,
                                std::size_t active_batch,
                                const intk::CudaCanonMaskDesc* canon_mask,
                                const std::int32_t* prev_tokens,
                                const std::uint32_t* inputs,
                                std::uint32_t freq_total,
                                bool decode_mode,
                                intk::CudaV4CodeResult* out) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (active_batch == 0) return true;
    if (active_batch > state.batch) throw std::runtime_error("HDET2 active batch exceeds BatchState capacity");
    if (!intk::cuda_enabled() || impl_->layers.empty() || (state.quarot_kv && impl_->head_dim != 64u) || !state.gpu_kv_active) return false;
    const auto blocks_per_row = impl_->dim / 32u;
    for (std::size_t lane = 0; lane < active_batch; ++lane) {
        const std::int32_t token = tokens[lane];
        if (token < 0 || static_cast<std::uint32_t>(token) >= impl_->vocab) throw std::runtime_error("HDET2 token out of vocab");
        const std::uint64_t p = (state.pos[lane] >= state.max_ctx) ? 0u : state.pos[lane];
        state.gpu_slot_lanes[lane] = static_cast<std::uint32_t>(lane);
        state.gpu_slot_pos[lane] = static_cast<std::uint32_t>(p);
        intk::dequantize_q8_0_row_q16_15(impl_->token_embd.data() + static_cast<std::size_t>(token) * blocks_per_row,
                                         blocks_per_row, state.hidden[lane].data());
    }
    intk::CudaV4CodeReq req{};
    req.canon_mask = canon_mask;
    req.prev_tokens = prev_tokens;
    req.inputs = inputs;
    req.freq_total = freq_total;
    req.decode_mode = decode_mode;
    req.out = out;
    if (!impl_->try_cuda_resident(state, state.gpu_slot_lanes.data(), state.gpu_slot_pos.data(), active_batch, &req)) {
        return false;
    }
    for (std::size_t lane = 0; lane < active_batch; ++lane) {
        state.pos[lane] = static_cast<std::uint64_t>(state.gpu_slot_pos[lane]) + 1u;
    }
    return true;
}

bool Engine::step_causal_batch_multi_v4_code(BatchState& state,
                                             const std::size_t* slot_lanes,
                                             const std::int32_t* tokens,
                                             std::size_t total_slots,
                                             const intk::CudaCanonMaskDesc* canon_mask,
                                             const std::int32_t* prev_tokens,
                                             const std::uint32_t* inputs,
                                             std::uint32_t freq_total,
                                             bool decode_mode,
                                             intk::CudaV4CodeResult* out) const {
    if (impl_ == nullptr) throw std::runtime_error("HDET1 engine is not loaded");
    if (total_slots == 0) return true;
    if (!intk::cuda_enabled() || impl_->layers.empty() || (state.quarot_kv && impl_->head_dim != 64u)) return false;
    Impl::ensure_scratch(state, total_slots);
    std::vector<std::uint64_t> lane_next_pos = state.pos;
    const auto blocks_per_row = impl_->dim / 32u;
    for (std::size_t slot = 0; slot < total_slots; ++slot) {
        const std::size_t lane = slot_lanes[slot];
        if (lane >= state.batch) throw std::runtime_error("HDET2 causal batch lane out of range");
        const std::int32_t token = tokens[slot];
        if (token < 0 || static_cast<std::uint32_t>(token) >= impl_->vocab) throw std::runtime_error("HDET2 token out of vocab");
        const std::uint64_t p = lane_next_pos[lane]++;
        if (p >= state.max_ctx) throw std::runtime_error("HDET2 causal batch exceeds max_ctx");
        state.gpu_slot_lanes[slot] = static_cast<std::uint32_t>(lane);
        state.gpu_slot_pos[slot] = static_cast<std::uint32_t>(p);
        intk::dequantize_q8_0_row_q16_15(impl_->token_embd.data() + static_cast<std::size_t>(token) * blocks_per_row,
                                         blocks_per_row, state.hidden[slot].data());
    }
    intk::CudaV4CodeReq req{};
    req.canon_mask = canon_mask;
    req.prev_tokens = prev_tokens;
    req.inputs = inputs;
    req.freq_total = freq_total;
    req.decode_mode = decode_mode;
    req.out = out;
    if (!impl_->try_cuda_resident(state, state.gpu_slot_lanes.data(), state.gpu_slot_pos.data(), total_slots, &req)) {
        return false;
    }
    state.pos = std::move(lane_next_pos);
    return true;
}

const std::int32_t* Engine::batch_logits_i32(const BatchState& state, std::size_t lane) const {
    return lane < state.logits.size() ? state.logits[lane].data() : nullptr;
}

const std::int32_t* Engine::batch_hidden_final_q16_15(const BatchState& state, std::size_t lane) const {
    return lane < state.logits_in.size() ? state.logits_in[lane].data() : nullptr;
}

const std::int32_t* Engine::batch_hidden_tap_q16_15(const BatchState& state, std::size_t lane) const {
    return lane < state.tap.size() && !state.tap[lane].empty() ? state.tap[lane].data() : nullptr;
}

}  // namespace halo::hdet1::standalone
