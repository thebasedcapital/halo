#pragma once

#include "halo_container.hpp"

#include <cstddef>
#include <filesystem>
#include <string>

// Read-only archive inspection that never decodes payload bytes: metadata,
// manifest listing, and lexical/HRR index queries.
namespace halo::query {

struct QueryOptions {
    std::size_t limit = 10;
    bool hrr_requested = false;
    bool include_hrr = true;
};

// Footer metadata plus "_metadata_offset" (start of the trailing metadata block).
json read_metadata(const std::filesystem::path& archive);
json metadata_with_trailing_index(const std::filesystem::path& archive, json metadata);
json metadata_with_manifest_files(const std::filesystem::path& archive, json metadata, SectionReadStats* stats = nullptr);

json list_archive(const json& metadata);
json contract_archive(const std::filesystem::path& archive, const json& metadata);
json context_archive(const std::filesystem::path& archive, const json& metadata);
json models_archive(const json& metadata);

bool has_seekable_index(const json& metadata);
// Ranked file hits only (the `search` CLI shape).
json search_archive(const std::filesystem::path& archive, const json& metadata, const std::string& query, const QueryOptions& options);
// Ranked hits plus bytes-consulted, contract and integrity receipts (the `query` CLI shape).
json query_archive(const std::filesystem::path& archive, const json& metadata, const std::string& query, const QueryOptions& options);

}  // namespace halo::query
