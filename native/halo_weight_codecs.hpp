#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace halo_native_gguf {
std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);
std::vector<std::uint8_t> decode_payload(const std::vector<std::uint8_t>& payload);
std::vector<std::uint8_t> decode_payload_consuming(std::vector<std::uint8_t>&& payload);

// Zero-float HGD2 tensor-aware lossless delta codec across related .gguf checkpoints.
// Supports identical-tensor elision (0 B), F16/BF16/F32 Ordered-Sub, and GGML block-quantized
// component deltas (FP16 Ordered-Sub scales, carry-free nibble ZigZag4, byte ZigZag8, XOR masks)
// with automatic per-tensor standalone HGN2 fallback.
std::vector<std::uint8_t> encode_delta_payload(
    std::span<const std::uint8_t> target_data,
    std::span<const std::uint8_t> donor_data
);
std::vector<std::uint8_t> decode_delta_payload(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::uint8_t> donor_data
);

struct LineageSample {
    struct TensorSample {
        std::string name;
        std::int32_t type_id = 0;
        std::uint64_t nbytes = 0;
        std::vector<std::uint8_t> sample_bytes;  // strided block/element samples
    };
    std::uint64_t total_tensor_bytes = 0;
    std::vector<TensorSample> tensors;
};

[[nodiscard]] bool try_sample_lineage(std::span<const std::uint8_t> data, LineageSample& out);
[[nodiscard]] std::uint64_t estimate_delta_mbit_per_byte(
    const LineageSample& target,
    const LineageSample& donor
);
}  // namespace halo_native_gguf

namespace halo_native_safetensors {
std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data);
std::vector<std::uint8_t> decode_payload(const std::vector<std::uint8_t>& payload);
std::vector<std::uint8_t> decode_payload_consuming(std::vector<std::uint8_t>&& payload);

// Zero-float HSN3 tensor-aware lossless delta codec across related .safetensors checkpoints
// (single-file or multi-shard donors: model-00001-of-0000N.safetensors).
std::vector<std::uint8_t> encode_delta_payload(
    std::span<const std::uint8_t> target_data,
    std::span<const std::uint8_t> donor_data
);
std::vector<std::uint8_t> encode_delta_payload_multi(
    std::span<const std::uint8_t> target_data,
    std::span<const std::span<const std::uint8_t>> donor_shards
);
std::vector<std::uint8_t> decode_delta_payload(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::uint8_t> donor_data
);
std::vector<std::uint8_t> decode_delta_payload_multi(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::span<const std::uint8_t>> donor_shards
);

struct LineageSample {
    struct TensorSample {
        std::string name;
        std::string dtype;
        std::uint64_t elems = 0;
        std::uint64_t nbytes = 0;
        std::vector<std::uint32_t> ordered_vals;
    };
    std::uint64_t total_tensor_bytes = 0;
    std::vector<TensorSample> tensors;
};

[[nodiscard]] bool try_sample_lineage(std::span<const std::uint8_t> data, LineageSample& out);
// Returns estimated delta cost in milli-bits per byte of target tensor data (standalone BF16 ~ 6680 mbit/B;
// lower is better; returns >= 8000 if unrelated or no delta savings expected).
[[nodiscard]] std::uint64_t estimate_delta_mbit_per_byte(
    const LineageSample& target,
    const LineageSample& donor
);
}  // namespace halo_native_safetensors
