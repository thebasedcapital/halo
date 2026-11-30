#pragma once

#include "halo_bio_common.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace halo::pdb {

struct EncodeStats {
    std::uint64_t raw_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    std::uint64_t atom_count = 0;
    std::uint8_t subformat = 0;  // 1=mmCIF, 2=PDB
    bool is_gzip = false;
};

[[nodiscard]] bool is_pdb_candidate(std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] bool is_pdb_stream(std::span<const std::uint8_t> prefix) noexcept;

[[nodiscard]] std::vector<std::uint8_t> encode_pdb(
    std::span<const std::uint8_t> raw,
    EncodeStats* stats = nullptr
);

[[nodiscard]] std::vector<std::uint8_t> decode_pdb(std::span<const std::uint8_t> payload);

[[nodiscard]] halo::bio_common::BioIndexSummary inspect_pdb_index(
    std::span<const std::uint8_t> payload
);

[[nodiscard]] halo::bio_common::BioQueryResult query_pdb_payload(
    std::span<const std::uint8_t> payload,
    const halo::bio_common::BioQuerySpec& q
);

}  // namespace halo::pdb
