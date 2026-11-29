#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace halo::hdet1::intk {
struct CudaCanonMaskDesc;
struct CudaV4CodeResult;
}  // namespace halo::hdet1::intk

namespace halo::hdet1::standalone {

class Engine {
public:
    struct BatchState;

    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void load(const std::string& gguf_path);
    void reset();

    [[nodiscard]] const std::int32_t* step(std::int32_t token);
    [[nodiscard]] const std::int32_t* logits_i32() const;
    [[nodiscard]] std::uint32_t vocab_n() const;
    [[nodiscard]] std::int32_t bos_token() const;
    [[nodiscard]] std::uint64_t position() const;
    [[nodiscard]] std::string debug_summary() const;

    // Batched multi-stream deterministic inference: processes up to `batch`
    // independent streams in lockstep through matvec_batch_q8_0_q16_15_wide,
    // loading Q8_0 weights once per batch tile while producing bit-identical
    // logits to independent single-stream Engine::step() calls.
    struct BatchStateDeleter {
        void operator()(BatchState* p) const;
    };
    using BatchStatePtr = std::unique_ptr<BatchState, BatchStateDeleter>;
    [[nodiscard]] BatchStatePtr make_batch_state(std::size_t batch, std::size_t max_ctx, bool quarot_kv = false) const;
    void reset_batch(BatchState& state, std::size_t active_batch) const;
    void clear_batch(BatchState& state, std::size_t active_batch) const;
    void rewind_batch_lane(BatchState& state, std::size_t lane, std::uint64_t new_pos) const;
    [[nodiscard]] std::uint64_t batch_position(const BatchState& state, std::size_t lane = 0) const;
    [[nodiscard]] std::size_t batch_kv_cache_bytes(const BatchState& state) const;
    void step_batch(BatchState& state, const std::int32_t* tokens, std::size_t active_batch) const;
    // Exact causal batched forward: runs `count` consecutive tokens on `lane`
    // (or multiple lanes via step_causal_batch_multi) in one weight-read pass,
    // producing bit-identical logits, hidden_final, tap, and KV cache to
    // sequential Engine::step() calls.
    void step_causal_batch(BatchState& state, const std::int32_t* tokens, std::size_t count, std::size_t lane = 0) const;
    void step_causal_batch_multi(BatchState& state, const std::size_t* slot_lanes, const std::int32_t* tokens, std::size_t total_slots) const;
    // GPU-resident exact v4 softmax + BpeCanonMask + encode/decode symbol coding:
    // executes LM head + v4 probability distribution + target interval / rANS slot
    // lookup directly in VRAM (12 B/slot DtoH instead of vocab * 4 B/slot). Returns
    // false without mutating BatchState::pos if the GPU resident path is unavailable.
    [[nodiscard]] bool reset_batch_v4_code(BatchState& state,
                                           std::size_t active_batch,
                                           const intk::CudaCanonMaskDesc* canon_mask,
                                           const std::int32_t* prev_tokens,
                                           const std::uint32_t* inputs,
                                           std::uint32_t freq_total,
                                           bool decode_mode,
                                           intk::CudaV4CodeResult* out) const;
    [[nodiscard]] bool step_batch_v4_code(BatchState& state,
                                          const std::int32_t* tokens,
                                          std::size_t active_batch,
                                          const intk::CudaCanonMaskDesc* canon_mask,
                                          const std::int32_t* prev_tokens,
                                          const std::uint32_t* inputs,
                                          std::uint32_t freq_total,
                                          bool decode_mode,
                                          intk::CudaV4CodeResult* out) const;
    [[nodiscard]] bool step_causal_batch_multi_v4_code(BatchState& state,
                                                       const std::size_t* slot_lanes,
                                                       const std::int32_t* tokens,
                                                       std::size_t total_slots,
                                                       const intk::CudaCanonMaskDesc* canon_mask,
                                                       const std::int32_t* prev_tokens,
                                                       const std::uint32_t* inputs,
                                                       std::uint32_t freq_total,
                                                       bool decode_mode,
                                                       intk::CudaV4CodeResult* out) const;
    [[nodiscard]] const std::int32_t* batch_logits_i32(const BatchState& state, std::size_t lane) const;
    [[nodiscard]] const std::int32_t* batch_hidden_final_q16_15(const BatchState& state, std::size_t lane) const;
    [[nodiscard]] const std::int32_t* batch_hidden_tap_q16_15(const BatchState& state, std::size_t lane) const;

    // Read-only hidden-state export (does not touch any decode-critical value):
    // the final RMS-normalised hidden vector (the input of the logits matvec) of
    // the most recent step()/load()/reset(), Q16.15, hidden_dim() entries; and,
    // when set_tap_layer(L) was called with L >= 0, the residual stream after
    // transformer block L (Q16.15) of the same step. nullptr when unavailable.
    static constexpr std::size_t kHiddenDim = 576;
    [[nodiscard]] std::size_t hidden_dim() const;
    [[nodiscard]] std::size_t head_dim() const;
    [[nodiscard]] std::size_t num_layers() const;
    [[nodiscard]] std::size_t num_heads() const;
    [[nodiscard]] std::size_t num_kv_heads() const;
    [[nodiscard]] bool has_qk_norm() const;
    [[nodiscard]] bool has_untied_lm_head() const;
    [[nodiscard]] std::size_t estimated_cuda_weight_bytes() const;
    [[nodiscard]] const std::int32_t* hidden_final_q16_15() const;
    void set_tap_layer(int layer);  // -1 disables the tap
    [[nodiscard]] int tap_layer() const;
    [[nodiscard]] const std::int32_t* hidden_tap_q16_15() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int pending_tap_layer_ = -1;
};

}  // namespace halo::hdet1::standalone
