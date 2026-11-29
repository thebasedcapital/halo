#pragma once

#include "halo_hdet1_int.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace halo::hdet1::intk {

struct CudaLayerDesc {
    const std::int32_t* attn_norm = nullptr;   // Q19.12
    const std::int32_t* q_norm = nullptr;      // optional per-head QK-Norm Q19.12 (length head_dim)
    const std::int32_t* k_norm = nullptr;      // optional per-head QK-Norm Q19.12 (length head_dim)
    const std::int32_t* ffn_norm = nullptr;    // Q19.12
    const Q8_0_Block* qkv = nullptr;
    const Q8_0_Block* o = nullptr;
    const Q8_0_Block* gate_up = nullptr;
    const Q8_0_Block* ffn_down = nullptr;
};

struct CudaForwardDesc {
    std::size_t dim = 0;
    std::size_t q_dim = 0;  // heads * head_dim (defaults to dim if 0)
    std::size_t ffn = 0;
    std::size_t heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 64;
    std::size_t vocab = 0;
    std::size_t num_layers = 0;
    std::size_t max_ctx = 0;
    std::size_t batch_cap = 0;
    std::int32_t eps_q6_24 = 0;
    std::int32_t attn_scale_log2e_q16 = 94548;
    bool neox_rope = false;
    int tap_layer = -1;
    const CudaLayerDesc* layers = nullptr;
    const std::int32_t* output_norm = nullptr;  // Q19.12
    const Q8_0_Block* lm_head = nullptr;
    const std::int16_t* rope_cos = nullptr;
    const std::int16_t* rope_sin = nullptr;
    std::size_t rope_ctx = 0;
};

// Runtime deterministic integer dp4a GPU backend loaded dynamically via
// dlopen("libcuda.so.1") with embedded PTX (zero link-time CUDA dependencies,
// zero non-integer arithmetic). Produces outputs bit-identical to the CPU
// scalar/AVX2/VNNI kernels on SM >= 7.5 devices.
[[nodiscard]] bool cuda_available();
[[nodiscard]] bool cuda_enabled();
void set_cuda_enabled(bool enabled);
[[nodiscard]] std::string cuda_device_name();
[[nodiscard]] std::size_t cuda_kv_budget_bytes(std::size_t est_model_weight_bytes);
void cuda_evict_weights(const Q8_0_Block* weights);
void cuda_evict_i16(const std::int16_t* ptr);
void cuda_evict_i32(const std::int32_t* ptr);
[[nodiscard]] bool cuda_matvec_batch_q8_0_q16_15_wide(const Q8_0_Block* weights,
                                                      std::size_t rows,
                                                      std::size_t cols,
                                                      const std::int32_t* const* xs,
                                                      std::int32_t* const* ys,
                                                      std::size_t batch);

[[nodiscard]] std::shared_ptr<void> cuda_create_kv_cache(std::size_t num_layers,
                                                         std::size_t batch_cap,
                                                         std::size_t kv_heads,
                                                         std::size_t max_ctx,
                                                         std::size_t head_dim,
                                                         bool quarot_i16 = false);

struct CudaCanonMaskDesc {
    const void* cache_key = nullptr;
    std::uint32_t vocab_size = 0;
    std::uint32_t static_banned_count = 0;
    std::uint32_t multi_space_banned_count = 0;
    const std::uint8_t* static_ban = nullptr;
    const std::uint8_t* multi_space_ban = nullptr;
    const std::uint8_t* u_multi_space_end = nullptr;
    const std::uint8_t* u_accept_v_mask = nullptr;
    const std::uint32_t* rsp_begin = nullptr;
    std::size_t rsp_begin_count = 0;
    const std::uint32_t* rsp_nodes_u32 = nullptr;   // 2 u32 per node: [sym, consumed_rank]
    std::size_t rsp_nodes_count = 0;
    const std::uint32_t* lc_begin = nullptr;
    std::size_t lc_begin_count = 0;
    const std::uint32_t* lc_entries_u32 = nullptr;  // 2 u32 per entry: [rank, v_packed]
    std::size_t lc_entries_count = 0;
};

struct CudaV4CodeResult {
    std::uint32_t sym = 0;
    std::uint32_t lo = 0;
    std::uint32_t freq = 0;
};

struct CudaV4CodeReq {
    const CudaCanonMaskDesc* canon_mask = nullptr;
    const std::int32_t* prev_tokens = nullptr;  // length total_slots (used when canon_mask != nullptr)
    const std::uint32_t* inputs = nullptr;      // length total_slots: target_tok (encode) or rans_slot (decode)
    std::uint32_t freq_total = 1u << 24;
    bool decode_mode = false;
    CudaV4CodeResult* out = nullptr;            // length total_slots
};

[[nodiscard]] bool cuda_forward_resident(void* kv_cache,
                                         const CudaForwardDesc& desc,
                                         const std::uint32_t* slot_lanes,
                                         const std::uint32_t* slot_pos,
                                         std::size_t total_slots,
                                         const std::int32_t* const* hidden_in,
                                         std::int32_t* const* logits_in_out,
                                         std::int32_t* const* logits_out,
                                         std::int32_t* const* tap_out,
                                         const CudaV4CodeReq* v4_code = nullptr);

}  // namespace halo::hdet1::intk
