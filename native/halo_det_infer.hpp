#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "halo_hdet1_engine.hpp"

namespace halo::hdet1 {

// HDET1 decode-critical code is implemented without C/C++ binary floating-point
// types in native/halo_det_infer.cpp. Keep that translation unit integer-only:
// the committed tables are the numerical specification, and fast-math builds
// must produce identical golden hashes.
class DetSession {
public:
    DetSession();
    ~DetSession();
    DetSession(const DetSession&) = delete;
    DetSession& operator=(const DetSession&) = delete;

    void load(const std::string& gguf_path);
    void reset();
    // HDET2 (det_spec_version=3) single-BOS reset: feeds BOS once at pos=0
    // (fixing the legacy double-BOS [BOS, BOS] sequence of HLN6 v1/v2).
    void reset_v3();

    [[nodiscard]] const std::int32_t* step(std::int32_t token);
    [[nodiscard]] const std::int32_t* logits_i32() const;

    [[nodiscard]] const std::vector<std::uint32_t>& freq_table(const std::int32_t* logits = nullptr);
    [[nodiscard]] const std::vector<std::uint32_t>& cumulative_table(const std::int32_t* logits = nullptr);
    // HDET2 (det_spec_version=3) 2^22 cumulative table with exact log2(e) scaling.
    [[nodiscard]] const std::vector<std::uint32_t>& cumulative_table_v3(const std::int32_t* logits = nullptr);
    [[nodiscard]] standalone::Engine& standalone_engine();
    [[nodiscard]] const standalone::Engine& standalone_engine() const;

    [[nodiscard]] std::uint32_t vocab_n() const;
    [[nodiscard]] std::vector<std::int32_t> tokenize(std::string_view bytes) const;
    [[nodiscard]] std::string detokenize(const std::vector<std::int32_t>& tokens) const;
    [[nodiscard]] const std::vector<std::string>& vocab() const;
    [[nodiscard]] const std::string& model_sha256() const;
    [[nodiscard]] const std::string& model_path() const;
    [[nodiscard]] std::uint64_t position() const;

    // Read-only hidden-state export for HSEM1 (see halo_hsem.hpp). Values belong to
    // the step that produced logits_i32(); they never feed back into coding.
    static constexpr std::size_t kHiddenDim = 576;
    [[nodiscard]] std::size_t hidden_dim() const;
    [[nodiscard]] const std::int32_t* hidden_final_q16_15() const;
    void set_tap_layer(int layer);
    [[nodiscard]] int tap_layer() const;
    [[nodiscard]] const std::int32_t* hidden_tap_q16_15() const;

private:
    struct Impl;
    Impl* impl_;
};

std::vector<std::string> hdet1_g1_prompts();
std::string hdet1_logits_stream_sha256(DetSession& session, const std::string& prompt, std::uint32_t steps);

}  // namespace halo::hdet1
