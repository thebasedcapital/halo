#pragma once

#include "halo_container.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <istream>
#include <optional>
#include <string>
#include <vector>

// Model Context Protocol server (JSON-RPC 2.0, newline-delimited, stdio) that
// mounts one .halo archive as read-only agent memory. Every byte returned to a
// client comes from a hash-checked, byte-exact decode.
namespace halo::mcp {

struct ArchiveBackend {
    std::filesystem::path path;
    // Footer metadata with manifest files hydrated and "_metadata_offset" set.
    json metadata;
    // Byte-exact decode, refusing uncached physical units over the remaining budget.
    std::function<std::vector<std::uint8_t>(std::size_t index, std::optional<std::uint64_t> remaining)> read_file;
    // Metadata-only receipt: codec, total unit_raw_bytes, number of other sharing files.
    std::function<json(std::size_t index)> decode_unit;
    // Cumulative physical raw bytes decoded, including units subsequently evicted.
    std::function<std::uint64_t()> bytes_decoded;
    // Full archive verification, with the same uncached-unit budget preflight.
    std::function<json(std::optional<std::uint64_t> remaining)> verify;
    std::function<std::string(int codec)> codec_name;
    // Present only when the archive carries an HSEM1 section: embeds the query with HDET1 and
    // returns the top `limit` passages as rows {rank, doc_id (manifest file index), start, end
    // (byte range inside the file), tokens, cosine, first_line, last_line, span_sha256 (the pack-time receipt of
    // those whole lines)}. Used by `semantic_search` and RRF-fused `hybrid_search`; `verify` re-decodes and checks them.
    std::function<json(const std::string& query, std::size_t limit)> semantic_search;
    // Present only when the archive carries HVC1/HBG1 indexed genomic files: zero-decode interval
    // directory inspection (info_only=true) and sub-block genomic region / rsID / sample-projected
    // querying without decompressing non-overlapping blocks.
    std::function<json(const json& args, std::optional<std::uint64_t> remaining)> bio_query;
};

// Reads requests from `in` until EOF; `send` receives one serialized message per call.
void serve(std::istream& in, const std::function<void(const std::string&)>& send, const ArchiveBackend& backend);

}  // namespace halo::mcp
