#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <string_view>
#include <vector>

#include "halo_json.hpp"

namespace halo {

constexpr std::size_t kHaloHeaderSize = 64;
constexpr std::size_t kHaloFooterSize = 16;
// v0.2 archive order is fixed: 64-byte header, payload/section bytes, metadata,
// then the 16-byte footer. Section offsets are absolute archive offsets and must
// point wholly inside the payload/section region before metadata.

struct HaloHeader {
    std::uint8_t format_major = 0;
    std::uint8_t format_minor = 1;
    std::array<std::uint8_t, 32> model_hash{};
    std::uint32_t inference_spec_version = 1;
    std::uint64_t profile_flags = 0;
    std::uint64_t block_map_offset = 0;
};

std::uint64_t profile_flags(const std::vector<std::string>& profiles);
std::vector<std::string> profiles_from_flags(std::uint64_t flags);

std::vector<std::uint8_t> encode_header(const HaloHeader& header);
HaloHeader decode_header(const std::vector<std::uint8_t>& raw);

// Auto writes compact HZM3 or schema-dictionary HZD1 when smaller than JSON.
// HZM3 optionally ends in a 32-byte logical-root digest; legacy streams omit it.
// Explicit json/zlib/zlib-dict1/slim-v3 preserves target framing for exact sync.
// HZD1 is zlib with the frozen schema-only dictionary in halo_container.cpp;
// legacy HZJ1 and raw JSON remain readable.
std::vector<std::uint8_t> encode_metadata(json metadata, std::string_view codec = "auto");
// Classify physical framing, independently of a possibly stale JSON codec label.
// Decoding still validates the selected format.
std::string_view metadata_encoding(const std::vector<std::uint8_t>& raw);
json decode_metadata(const std::vector<std::uint8_t>& raw);

std::vector<std::uint8_t> encode_footer(std::uint64_t metadata_size);
std::pair<json, std::uint64_t> read_footer_metadata(const std::filesystem::path& archive);
json read_section_json(const std::filesystem::path& archive, const json& section);

struct SectionReadStats {
    std::uint64_t bytes_read = 0;
    std::uint64_t reads = 0;
    std::uint32_t doc_count = 0;
    std::uint32_t term_count = 0;
    std::uint64_t blocks_decompressed = 0;
    std::uint64_t fuse_filtered_terms = 0;
};

// --- Binary manifest section -------------------------------------------------
// MAN1: compact file lookup. Layout (offsets relative to section start):
//   8B magic "HALOMAN1" | u32 file_count | u32 record_size |
//   u64 path_table_offset | u64 extra_table_offset |
//   file_count x fixed records | path table | per-file extra JSON table
// Record v1:
//   u64 path_offset | u32 path_len | u64 size | 32B file_sha256 |
//   32B chunk_hash | u64 chunk_size | u64 extra_offset | u32 extra_len
// Doc ids index records by manifest order.

struct ManifestEntry {
    std::uint32_t doc_id = 0;
    std::string path;
    std::uint64_t size = 0;
    std::string sha256;
};

std::vector<std::uint8_t> encode_manifest1_section(const json& files);
// MAN3 (legacy): 16-byte header ("HALOMAN3", u32 docs, u32 blocks), then
// blocks x (u32 first_doc, u32 count, u64 section_offset, u64 stored_size).
// Each native-zlib block holds at most 64 complete JSON file rows.
// MAN4 retains that directory, uses magic "HALOMAN4" / "halo-manifest4",
// and native-zstd level 19 blocks targeting 32 KiB raw (4 MiB hard limit).
// A block starts with varint directory_count + length-prefixed directories,
// varint chunk_hash_count + 32-byte hashes, and varint string_count + strings.
// Each row: directory id, basename prefix length, length-prefixed suffix, size,
// flags (bit 0: file digest; bit 1: codec string id), optional fields, chunk count,
// chunk refs, then length-prefixed residual JSON. A chunk ref is hash id + flags:
// bits 0..5 select size, solid_offset, solid_size, format string id, digest, extras.
// Selected fields follow in that order; extras are length-prefixed JSON objects.
// Paths front-code against the previous basename. All integers are varints.
// Blocks contain <=1024 rows; hash/string dictionaries and chunk counts <=65536.
// File and slice SHA-256 digests are omitted unless explicitly requested.
std::vector<std::uint8_t> encode_manifest4_section(
    const json& files, bool include_hashes = false, std::size_t block_target = 32 * 1024);
// Lookup/read/search dispatches legacy MAN1/MAN3 and current MAN4.
std::map<std::uint32_t, ManifestEntry> manifest1_lookup(
    const std::filesystem::path& archive,
    const json& section,
    const std::vector<std::uint32_t>& doc_ids,
    SectionReadStats* stats = nullptr
);
json manifest1_read_all(const std::filesystem::path& archive, const json& section, SectionReadStats* stats = nullptr);
// Semantic file ranking from chunk-hash scores, with hrr_search's ordering and
// duplicate-ref semantics. Scans MAN1 records/extras or MAN3/MAN4 blocks for chunk
// membership. All archive reads, including block directories, are tracked.
// No file-vector/doc-id equivalence is assumed; HRR2 may omit file vectors.
json manifest1_hrr_search(
    const std::filesystem::path& archive,
    const json& section,
    const std::map<std::string, double>& chunk_scores,
    std::size_t limit = 10,
    SectionReadStats* stats = nullptr
);

// --- Seekable binary trailing-index sections -------------------------------
// HIDX1/HIDX2: term postings. Layout (offsets relative to section start):
//   8B magic "HALOIDX1" or "HALOIDX2" | u32 doc_count | u32 term_count | u32 block_count |
//   u32 block_index_bytes | block index | blocks
// Block index entry: varint(first_term_len) first_term varint(block_offset) varint(block_size);
// block_offset is relative to the start of the blocks region (header + block index end).
// HIDX1 block: repeated varint(term_len) term varint(postings_count)
//        then postings_count x (varint doc_id_delta, varint count); doc ids ascending.
// HIDX2 stores the same block payload, zlib-compressed independently per block.
// HIDX3 ("HALOIDX3", section codec "halo-hidx3") retains that header/index
// and independently compressed blocks; each term is varint(shared_prefix_len),
// varint(suffix_len), suffix, followed by unchanged delta-doc/count postings.
// Prefix resets per block. Blocks target 4 KiB raw and may not exceed 8 MiB.
// HIDX4 ("HALOIDX4", "halo-hidx4") retains HIDX3's front-coded payload,
// using independent native-zstd level 19 blocks targeting 32 KiB raw,
// optionally followed by a tagged "HBF3"..."3FBH" 3-wise Binary Fuse Filter
// trailer (for vocab_size >= 64) for O(1) negative-term rejection prior to
// posting-block decompression. Legacy HIDX4 sections without a trailer remain valid.
// HRR1/HRR2: packed sign-bit vectors.
//   HRR1 legacy:
//     8B magic "HALOHRR1" | u32 dimensions | u32 chunk_count | u32 file_count |
//     chunk_count x (u32 chunk_order_index, dims/8 bytes) |
//     file_count x (u32 doc_id, dims/8 bytes)
//   HRR2 compact:
//     8B magic "HALOHRR2" | u32 dimensions | u32 chunk_count | u32 file_count=0 |
//     chunk_count x (u32 chunk_order_index, dims/8 bytes)
//     File-level bundle vectors are pruned because native HRR search ranks manifest
//     files through their chunk refs and only consults chunk vectors.
// New writers cap the HRR section at 64 KiB and fail rather than silently
// omit vectors. This creation limit does not restrict legacy section reads.


// doc id -> occurrence count, per term. Doc ids index the manifest files array.
using HidxPostings = std::map<std::string, std::map<std::uint32_t, int>>;

std::vector<std::uint8_t> encode_hidx_section(
    const HidxPostings& terms, std::uint32_t doc_count, std::size_t block_target = 32 * 1024);
// Ranged lookup: reads header + block index + only the blocks containing `terms`.
HidxPostings hidx_lookup(
    const std::filesystem::path& archive,
    const json& section,
    const std::vector<std::string>& terms,
    SectionReadStats* stats = nullptr
);

struct HrrEntry {
    std::uint32_t id = 0;                // chunk_order index or manifest doc id
    std::vector<std::uint8_t> vector;    // dimensions/8 packed bytes
};

std::vector<std::uint8_t> encode_hrr1_section(
    std::uint32_t dimensions,
    const std::vector<HrrEntry>& chunk_entries,
    const std::vector<HrrEntry>& file_entries
);
struct Hrr1Section {
    std::uint32_t dimensions = 0;
    std::vector<HrrEntry> chunk_entries;
    std::vector<HrrEntry> file_entries;
};
Hrr1Section read_hrr1_section(const std::filesystem::path& archive, const json& section, SectionReadStats* stats = nullptr);

}  // namespace halo
