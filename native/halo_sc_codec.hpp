#pragma once

#include "halo_bio_common.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace halo::sc {

struct EncodeStats {
    std::uint64_t raw_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    std::uint64_t num_rows = 0;
    std::uint64_t num_cols = 0;
    std::uint64_t nnz = 0;
    bool is_gzip = false;
};

[[nodiscard]] bool is_sc_candidate(std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] bool is_sc_stream(std::span<const std::uint8_t> prefix) noexcept;

[[nodiscard]] std::vector<std::uint8_t> encode_sc(
    std::span<const std::uint8_t> raw,
    EncodeStats* stats = nullptr);

[[nodiscard]] std::vector<std::uint8_t> decode_sc(
    std::span<const std::uint8_t> payload);

[[nodiscard]] halo::bio_common::BioIndexSummary inspect_sc_index(
    std::span<const std::uint8_t> payload);

[[nodiscard]] halo::bio_common::BioQueryResult query_sc_payload(
    std::span<const std::uint8_t> payload,
    const halo::bio_common::BioQuerySpec& q);

}  // namespace halo::sc
