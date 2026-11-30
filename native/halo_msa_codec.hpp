#pragma once

#include "halo_bio_common.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace halo::msa {

struct EncodeStats {
    std::uint64_t raw_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    std::uint64_t num_seqs = 0;
    std::uint64_t align_width = 0;
    std::uint8_t subformat = 0;  // 1=A3M, 2=Stockholm
    bool is_gzip = false;
};

[[nodiscard]] bool is_msa_candidate(std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] bool is_msa_stream(std::span<const std::uint8_t> prefix) noexcept;

[[nodiscard]] std::vector<std::uint8_t> encode_msa(
    std::span<const std::uint8_t> raw,
    EncodeStats* stats = nullptr
);

[[nodiscard]] std::vector<std::uint8_t> decode_msa(std::span<const std::uint8_t> payload);

[[nodiscard]] halo::bio_common::BioIndexSummary inspect_msa_index(
    std::span<const std::uint8_t> payload
);

[[nodiscard]] halo::bio_common::BioQueryResult query_msa_payload(
    std::span<const std::uint8_t> payload,
    const halo::bio_common::BioQuerySpec& q
);

}  // namespace halo::msa
