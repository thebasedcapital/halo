#include "halo_container.hpp"
#include <algorithm>

#include <fstream>
#include <map>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <span>
#include <string_view>

#include "halo_core.hpp"
#include "halo_zlib.hpp"
#include "halo_zstd.hpp"

namespace halo {
namespace {

constexpr std::string_view kMagic = "HALO";
constexpr std::string_view kFooterMagic = "HALOFOOT";
constexpr std::string_view kMetadataZlibMagic = "HZJ1";
constexpr std::string_view kMetadataDictionaryMagic = "HZD1";
// Frozen format dictionary: schema keys and reserved values only. Never add
// corpus paths, hashes or model names. Changing these bytes needs a new magic.
// SHA-256: 6abcf0206238338960f1781079c622dcb5d1c81809989985ca3fe8e70b1ffc47
constexpr std::string_view kMetadataZlibDictionary =
    R"("attributes":,"audio":,"available":,"backend":,"batch_width":,"binary":,"block":,"block_map_offset":,)"
    R"("build_command":,"bytes":,"checkpoint_profile":,"chunk_count":,"chunk_order":,"chunk_store_offset":,"chunks":,)"
    R"("codec":,"codec_layer":,"codec_name":,"codec_policy":,"container_codec":,"contract":,"cross_modal_context":,"ctx":,)"
    R"("dataset_profile":,"deferred":,"det_spec_version":,"determinism":,"directories":,"enabled":,"encrypted":,)"
    R"("encryption":,"fidelity":,"file_count":,"files":,"files_section":,"fixed_header_size":,"footer_size":,)"
    R"("forced_codec":,"format":,"format_version":,"generative_layers":,"group_size":,"groups":,"hash":,"height":,)"
    R"("honesty_label":,"images":,"index_budget":,"inference_spec_version":,"integrity":,"kind":,"layout":,"level":,)"
    R"("levels":,"llm":,"llm_context":,"manifest":,"media_ladder":,"media_previews":,"media_type":,"merkle_root":,)"
    R"("metadata":,"metadata_codec":,"modality":,"model":,"model_path":,"model_registry":,"model_sha256":,"name":,"ngl":,)"
    R"("offset":,"original":,"original_size":,"parity_symbols":,"path":,"payload":,"payload_sha256":,"preview_supported":,)"
    R"("profiles":,"receipt_type":,"reconstructed":,"recovery":,"representation":,"role":,"root":,"route_tau":,"scope":,)"
    R"("sectioned_trailer":,"sections":,"sha256":,"size":,"solid":,"solid_files_v2_section":,"solid_format":,)"
    R"("solid_offset":,"solid_size":,"stored_size":,"text":,"trailing_index":,"trailing_index_offset":,"verification":,)"
    R"("width":,"exact","preserved","sha256","sha256-merkle-l4-exact","preview-not-implemented","exact-archive-chunks",)"
    R"("native-hln6-det","standalone-hdet1-level1","reset","zlib-dict1",false,true,null)";
static_assert([] {
    std::uint32_t a = 1, b = 0;
    for (const unsigned char byte : kMetadataZlibDictionary) {
        a = (a + byte) % 65521;
        b = (b + a) % 65521;
    }
    return kMetadataZlibDictionary.size() == 1604 && ((b << 16) | a) == 0x3d2326ec;
}(), "HZD1 dictionary is immutable; changed bytes require a new format magic");

constexpr std::string_view kMetadataSlimMagic = "HZM3";
const std::map<std::string, std::uint64_t> kProfileBits = {
    {"archive", 1ull << 0},
    {"dataset", 1ull << 1},
    {"media", 1ull << 2},
    {"checkpoint", 1ull << 3},
    {"preview", 1ull << 4},
};

void append_u32_be(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}

void append_u64_be(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}

std::uint32_t read_u32_be(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    if (pos + 4 > raw.size()) throw std::runtime_error("truncated u32");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value = (value << 8) | raw[pos++];
    return value;
}

std::uint64_t read_u64_be(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    if (pos + 8 > raw.size()) throw std::runtime_error("truncated u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value = (value << 8) | raw[pos++];
    return value;
}

std::vector<std::uint8_t> zlib_compress(std::span<const std::uint8_t> raw, std::string_view dictionary = {}) {
    return halo::zlib_encode(raw, 9, {reinterpret_cast<const std::uint8_t*>(dictionary.data()), dictionary.size()});
}

std::vector<std::uint8_t> zlib_decompress(std::span<const std::uint8_t> raw, bool schema_dictionary = false) {
    const auto dictionary = schema_dictionary ? kMetadataZlibDictionary : std::string_view{};
    return halo::zlib_decode(raw, std::numeric_limits<std::size_t>::max(),
                            {reinterpret_cast<const std::uint8_t*>(dictionary.data()), dictionary.size()}, schema_dictionary);
}

void append_slim_varint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(value | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t read_slim_varint(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    std::uint64_t value = 0;
    unsigned int shift = 0;
    while (pos < raw.size()) {
        const auto byte = raw[pos++];
        if (shift >= 64 && (byte & 0x7f) != 0) throw std::runtime_error("slim metadata varint overflow");
        value |= (static_cast<std::uint64_t>(byte & 0x7f) << shift);
        if ((byte & 0x80) == 0) return value;
        shift += 7;
    }
    throw std::runtime_error("truncated slim metadata varint");
}

void append_string(std::vector<std::uint8_t>& out, const std::string& value) {
    append_slim_varint(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

std::string read_string(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    const auto size = read_slim_varint(raw, pos);
    if (size > raw.size() - pos) throw std::runtime_error("truncated slim metadata string");
    std::string out(reinterpret_cast<const char*>(raw.data() + pos), static_cast<std::size_t>(size));
    pos += static_cast<std::size_t>(size);
    return out;
}

std::vector<std::uint8_t> hex_to_bytes(const std::string& hex) {
    if (hex.size() != 64) throw std::runtime_error("invalid slim metadata hash");
    std::vector<std::uint8_t> out;
    out.reserve(32);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        const auto byte = static_cast<unsigned long>(std::stoul(hex.substr(i, 2), nullptr, 16));
        out.push_back(static_cast<std::uint8_t>(byte));
    }
    return out;
}

std::string bytes_to_hex(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    static constexpr char kHex[] = "0123456789abcdef";
    if (32 > raw.size() - pos) throw std::runtime_error("truncated slim metadata hash");
    std::string out;
    out.reserve(64);
    for (std::size_t i = 0; i < 32; ++i) {
        const auto byte = raw[pos++];
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0f]);
    }
    return out;
}

std::optional<std::vector<std::uint8_t>> encode_slim_metadata(const json& metadata) {
    if (metadata.value("format", "") != "HALO" || metadata.value("format_version", "") != "0.3") return std::nullopt;
    // Slim-v3 has no external-prime fields; preserve that dependency in generic metadata.
    if (metadata.contains("prime")) return std::nullopt;
    const auto manifest = metadata.value("manifest", json::object());
    const auto layout = metadata.value("layout", json::object());
    const auto sections = layout.value("sections", json::object());
    if (!manifest.contains("solid_files_v2") || !sections.contains("solid_files_v2")) return std::nullopt;
    // Slim-v3 only encodes solid_files_v2 and has no LLM model or extra trailer section (e.g. HSEM1) fields.
    if (sections.size() != 1) return std::nullopt;
    if (metadata.value("model", json::object()).value("llm", json::object()).value("enabled", false)) return std::nullopt;
    if (metadata.value("chunk_order", json::array()).size() != 1 || metadata.value("chunks", json::object()).size() != 1) return std::nullopt;
    const auto chunk_hash = metadata["chunk_order"].front().get<std::string>();
    const auto chunk = metadata["chunks"].at(chunk_hash);
    const auto chunk_codec = chunk.value("codec", 0);
    if (chunk_codec == 4 || chunk_codec == 11 || chunk_codec == 13) return std::nullopt;
    const auto section = sections.at("solid_files_v2");
    if (chunk.value("encrypted", false)) return std::nullopt;
    if (metadata.value("trailing_index", json::object()).value("enabled", false)) return std::nullopt;
    if (metadata.value("cross_modal_context", json::object()).value("enabled", false)) return std::nullopt;
    if (metadata.value("integrity", json::object()).value("recovery", json::object()).value("enabled", false)) return std::nullopt;
    if (metadata.contains("delta")) return std::nullopt;
    if (metadata.contains("signatures") && metadata["signatures"].is_array() && !metadata["signatures"].empty()) return std::nullopt;
    if (metadata.value("integrity", json::object()).contains("signatures")) {
        const auto& sigs = metadata.at("integrity").at("signatures");
        if (sigs.is_array() && !sigs.empty()) return std::nullopt;
    }
    if (metadata.contains("profiles")) {
        const auto& profs = metadata["profiles"];
        if (!profs.is_array() || profs.size() != 1u || profs.front() != "archive") return std::nullopt;
    }
    for (const auto& dir : manifest.value("directories", json::array())) {
        if (dir.value("mode", 493ULL) != 493ULL || dir.value("mtime_ns", 0ULL) != 0ULL) return std::nullopt;
    }

    std::vector<std::uint8_t> out;
    out.insert(out.end(), kMetadataSlimMagic.begin(), kMetadataSlimMagic.end());
    append_string(out, manifest.value("root", std::string()));
    const auto directories = manifest.value("directories", json::array());
    append_slim_varint(out, directories.size());
    for (const auto& dir : directories) append_string(out, dir.value("path", std::string()));
    append_slim_varint(out, manifest.value("file_count", 0ULL));
    const auto chunk_hash_bytes = hex_to_bytes(chunk_hash);
    out.insert(out.end(), chunk_hash_bytes.begin(), chunk_hash_bytes.end());
    const auto payload_hash_bytes = hex_to_bytes(chunk.value("payload_sha256", std::string()));
    out.insert(out.end(), payload_hash_bytes.begin(), payload_hash_bytes.end());
    append_slim_varint(out, chunk.value("offset", 0ULL));
    append_slim_varint(out, chunk.value("stored_size", 0ULL));
    append_slim_varint(out, chunk.value("original_size", 0ULL));
    append_slim_varint(out, chunk.value("codec", 0ULL));
    const auto solid = chunk.value("solid", json::object());
    append_string(out, solid.value("format", std::string()));
    append_slim_varint(out, solid.value("uncompressed_size", chunk.value("original_size", 0ULL)));
    append_slim_varint(out, solid.value("file_count", manifest.value("file_count", 0ULL)));
    append_string(out, section.value("codec", std::string()));
    append_slim_varint(out, section.value("offset", 0ULL));
    append_slim_varint(out, section.value("stored_size", 0ULL));
    append_slim_varint(out, section.value("raw_size", 0ULL));
    append_slim_varint(out, section.value("file_hashes", false) ? 1 : 0);
    const auto section_hash_bytes = hex_to_bytes(section.value("payload_sha256", std::string()));
    out.insert(out.end(), section_hash_bytes.begin(), section_hash_bytes.end());
    const auto integrity = metadata.value("integrity", json::object());
    if (integrity.contains("logical_root")) {
        const auto logical_hash = hex_to_bytes(integrity.at("logical_root").get<std::string>());
        out.insert(out.end(), logical_hash.begin(), logical_hash.end());
    }
    return out;
}

json decode_slim_metadata(const std::vector<std::uint8_t>& raw) {
    std::size_t pos = kMetadataSlimMagic.size();
    const auto root = read_string(raw, pos);
    const auto dir_count = read_slim_varint(raw, pos);
    json directories = json::array();
    for (std::uint64_t i = 0; i < dir_count; ++i) directories.push_back({{"path", read_string(raw, pos)}, {"mode", 493}, {"mtime_ns", 0}});
    const auto file_count = read_slim_varint(raw, pos);
    const auto chunk_hash = bytes_to_hex(raw, pos);
    const auto payload_sha256 = bytes_to_hex(raw, pos);
    const auto chunk_offset = read_slim_varint(raw, pos);
    const auto stored_size = read_slim_varint(raw, pos);
    const auto original_size = read_slim_varint(raw, pos);
    const auto codec = read_slim_varint(raw, pos);
    const auto solid_format = read_string(raw, pos);
    const auto solid_uncompressed = read_slim_varint(raw, pos);
    const auto solid_file_count = read_slim_varint(raw, pos);
    const auto section_codec = read_string(raw, pos);
    const auto section_offset = read_slim_varint(raw, pos);
    const auto section_stored_size = read_slim_varint(raw, pos);
    const auto section_raw_size = read_slim_varint(raw, pos);
    const auto file_hashes = read_slim_varint(raw, pos) != 0;
    const auto section_payload_sha256 = bytes_to_hex(raw, pos);
    std::optional<std::string> logical_hash;
    if (raw.size() - pos == 32) logical_hash = bytes_to_hex(raw, pos);
    if (pos != raw.size()) throw std::runtime_error("trailing bytes in slim metadata");

    const auto codec_name = [&]() -> const char* {
        switch (codec) {
            case 10: return "xz";
            case 15: return "cm";
            case 16: return "cm-primed";
            case 17: return "hvm";
            case 18: return "cm2";
            case 19: return "cm2-primed";
            case 20: return "container-cm2";
            case 21: return "cm3";
            case 22: return "cm3-primed";
            case 23: return "cm3-prior";
            case 24: return "container-cm3";
            case 25: return "bcj-zstd";
            case 26: return "bcj-xz";
            case 27: return "bcj-cm3";
            case 28: return "cm4";
            case 29: return "bcj-cm4";
            default: return "";
        }
    }();
    const json section = {
        {"name", "solid_files_v2"},
        {"kind", "solid_files_v2"},
        {"codec", section_codec},
        {"offset", section_offset},
        {"stored_size", section_stored_size},
        {"raw_size", section_raw_size},
        {"file_hashes", file_hashes},
        {"payload_sha256", section_payload_sha256},
    };
    json metadata = {
        {"format", "HALO"},
        {"format_version", "0.3"},
        {"profiles", json::array({"archive"})},
        {"model", {{"name", "halo-native-cpp"}, {"hash", std::string(64, '0')}, {"inference_spec_version", 1}, {"determinism", "native-cpp-exact"}, {"llm", {{"enabled", false}}}}},
        {"layout", {{"metadata_codec", "slim-v3"}, {"fixed_header_size", kHaloHeaderSize}, {"chunk_store_offset", kHaloHeaderSize}, {"block_map_offset", 0}, {"sectioned_trailer", true}, {"trailing_index_offset", 0}, {"sections", {{"solid_files_v2", section}}}, {"footer_size", kHaloFooterSize}, {"codec_policy", "auto"}, {"forced_codec", nullptr}}},
        {"contract", {{"text", "exact"}, {"binary", "exact"}, {"metadata", "preserved"}, {"images", "exact-if-present"}, {"audio", "exact-if-present"}, {"media_previews", "labeled-non-original-if-present"}, {"generative_layers", "none"}, {"encryption", "none"}, {"verification", {{"file_count", file_count}, {"chunk_count", 1}, {"merkle_root", chunk_hash}, {"receipt_type", "sha256-merkle-l4-exact"}}}}},
        {"manifest", {{"root", root}, {"directories", directories}, {"file_count", file_count}, {"solid_files_v2", section}}},
        {"chunks", {{chunk_hash, {{"hash", chunk_hash}, {"offset", chunk_offset}, {"stored_size", stored_size}, {"original_size", original_size}, {"codec", codec}, {"codec_name", codec_name}, {"fidelity", "L4"}, {"modality", "weight"}, {"encrypted", false}, {"encryption", nullptr}, {"payload_sha256", payload_sha256}, {"solid", {{"format", solid_format}, {"uncompressed_size", solid_uncompressed}, {"file_count", solid_file_count}}}}}}},
        {"chunk_order", json::array({chunk_hash})},
        {"trailing_index", {{"enabled", false}, {"deferred", true}, {"build_command", "halo_archive_cli index ARCHIVE.halo OUT.halo"}}},
        {"index_budget", {{"enabled", false}}},
        {"cross_modal_context", {{"enabled", false}}},
        {"checkpoint_profile", {{"enabled", false}}},
        {"dataset_profile", {{"enabled", false}}},
        {"encryption", {{"enabled", false}}},
        {"integrity", {{"hash", "sha256"}, {"merkle_root", chunk_hash}, {"payload", "per-chunk-payload-sha256"}, {"recovery", {{"enabled", false}, {"kind", nullptr}, {"scope", "encoded chunk payloads"}, {"group_size", 4}, {"parity_symbols", 0}, {"groups", json::array()}}}}},
        {"model_registry", {{"available", true}, {"hash", std::string(64, '0')}, {"role", "native-cpp-exact"}}},
    };
    if (logical_hash) metadata["integrity"]["logical_root"] = *logical_hash;
    return metadata;
}


std::vector<std::uint8_t> read_at(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + path.string());
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (in.gcount() != static_cast<std::streamsize>(out.size())) throw std::runtime_error("truncated archive read");
    return out;
}

std::uint64_t read_metadata_start_from_footer(const std::filesystem::path& archive, std::uint64_t file_size) {
    if (file_size < kHaloHeaderSize + kHaloFooterSize) throw std::runtime_error("archive is too small to contain HALO metadata");
    const auto footer = read_at(archive, file_size - kHaloFooterSize, kHaloFooterSize);
    std::size_t pos = 0;
    const auto metadata_size = read_u64_be(footer, pos);
    if (std::string_view(reinterpret_cast<const char*>(footer.data() + pos), kFooterMagic.size()) != kFooterMagic) throw std::runtime_error("missing HALO footer magic");
    const auto payload_room = file_size - kHaloFooterSize;
    if (metadata_size > payload_room || payload_room - metadata_size < kHaloHeaderSize) throw std::runtime_error("HALO metadata overlaps the fixed header");
    return payload_room - metadata_size;
}

std::pair<std::uint64_t, std::uint64_t> checked_section_extent(
    const std::filesystem::path& archive,
    const json& section,
    const std::string& expected_codec,
    const std::string& codec_error
) {
    if (!section.is_object()) throw std::runtime_error("HALO section reference must be an object");
    const auto offset = section.value("offset", 0ULL);
    const auto stored_size = section.value("stored_size", 0ULL);
    if (section.value("codec", std::string()) != expected_codec) throw std::runtime_error(codec_error);
    const auto file_size = std::filesystem::file_size(archive);
    const auto metadata_start = read_metadata_start_from_footer(archive, file_size);
    if (offset < kHaloHeaderSize || stored_size > metadata_start - kHaloHeaderSize || offset > metadata_start - stored_size) {
        throw std::runtime_error("HALO section extent is outside archive payload");
    }
    return {offset, stored_size};
}


}  // namespace

std::uint64_t profile_flags(const std::vector<std::string>& profiles) {
    std::uint64_t flags = 0;
    std::vector<std::string> unknown;
    for (const auto& profile : profiles) {
        const auto found = kProfileBits.find(profile);
        if (found == kProfileBits.end()) {
            unknown.push_back(profile);
        } else {
            flags |= found->second;
        }
    }
    if (!unknown.empty()) throw std::runtime_error("unknown HALO profile: " + unknown.front());
    return flags;
}

std::vector<std::string> profiles_from_flags(std::uint64_t flags) {
    std::vector<std::string> out;
    for (const auto& [name, bit] : kProfileBits) {
        if ((flags & bit) != 0) out.push_back(name);
    }
    return out;
}

std::vector<std::uint8_t> encode_header(const HaloHeader& header) {
    std::vector<std::uint8_t> out;
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    out.push_back(header.format_major);
    out.push_back(header.format_minor);
    out.insert(out.end(), header.model_hash.begin(), header.model_hash.end());
    append_u32_be(out, header.inference_spec_version);
    append_u64_be(out, header.profile_flags);
    append_u64_be(out, header.block_map_offset);
    out.insert(out.end(), 6, 0);
    if (out.size() != kHaloHeaderSize) throw std::runtime_error("internal HALO header size mismatch");
    return out;
}

HaloHeader decode_header(const std::vector<std::uint8_t>& raw) {
    if (raw.size() != kHaloHeaderSize) throw std::runtime_error("HALO header must be 64 bytes");
    if (std::string_view(reinterpret_cast<const char*>(raw.data()), 4) != kMagic) throw std::runtime_error("missing HALO magic bytes");
    std::size_t pos = 4;
    HaloHeader header;
    header.format_major = raw[pos++];
    header.format_minor = raw[pos++];
    std::copy(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + 32), header.model_hash.begin());
    pos += 32;
    header.inference_spec_version = read_u32_be(raw, pos);
    header.profile_flags = read_u64_be(raw, pos);
    header.block_map_offset = read_u64_be(raw, pos);
    return header;
}

std::vector<std::uint8_t> encode_metadata(json metadata, std::string_view codec) {
    if (codec == "auto" || codec == "slim-v3") {
        if (auto slim = encode_slim_metadata(metadata)) return *slim;
        if (codec != "auto") throw std::runtime_error("metadata is not eligible for slim-v3");
    }
    if (codec != "auto" && codec != "json" && codec != "zlib" && codec != "zlib-dict1") {
        throw std::runtime_error("unsupported HALO metadata codec");
    }
    if (codec == "json") {
        metadata["layout"]["metadata_codec"] = "json";
        const auto text = metadata.dump(-1, ' ', false, json::error_handler_t::strict);
        return {text.begin(), text.end()};
    }
    const bool preset = codec != "zlib";
    metadata["layout"]["metadata_codec"] = preset ? "zlib-dict1" : "zlib";
    const auto raw_text = metadata.dump(-1, ' ', false, json::error_handler_t::strict);
    const std::span<const std::uint8_t> raw(reinterpret_cast<const std::uint8_t*>(raw_text.data()), raw_text.size());
    auto compressed = zlib_compress(raw, preset ? kMetadataZlibDictionary : std::string_view{});
    const auto magic = preset ? kMetadataDictionaryMagic : kMetadataZlibMagic;
    compressed.insert(compressed.begin(), magic.begin(), magic.end());
    if (codec != "auto" || compressed.size() < raw.size()) return compressed;
    metadata["layout"]["metadata_codec"] = "json";
    const auto json_text = metadata.dump(-1, ' ', false, json::error_handler_t::strict);
    return {json_text.begin(), json_text.end()};
}

std::string_view metadata_encoding(const std::vector<std::uint8_t>& raw) {
    const auto prefix = raw.size() >= 4 ? std::string_view(reinterpret_cast<const char*>(raw.data()), 4) : std::string_view{};
    if (prefix == kMetadataSlimMagic) return "slim-v3";
    if (prefix == kMetadataDictionaryMagic) return "zlib-dict1";
    if (prefix == kMetadataZlibMagic) return "zlib";
    return "json";
}

json decode_metadata(const std::vector<std::uint8_t>& raw) {
    const std::string codec(metadata_encoding(raw));
    std::vector<std::uint8_t> payload;
    if (codec == "slim-v3") {
        return decode_slim_metadata(raw);
    }
    if (codec == "zlib-dict1") {
        payload = zlib_decompress(std::span<const std::uint8_t>(raw).subspan(kMetadataDictionaryMagic.size()), true);
    } else if (codec == "zlib") {
        payload = zlib_decompress(std::span<const std::uint8_t>(raw).subspan(kMetadataZlibMagic.size()));
    }
    const auto& document = codec == "json" ? raw : payload;
    auto metadata = json::parse(document.begin(), document.end());
    if (!metadata.is_object()) throw std::runtime_error("HALO metadata root must be an object");
    if (!metadata.contains("layout") || !metadata["layout"].is_object()) metadata["layout"] = json::object();
    metadata["layout"]["metadata_codec"] = metadata["layout"].value("metadata_codec", codec);
    return metadata;
}

std::vector<std::uint8_t> encode_footer(std::uint64_t metadata_size) {
    std::vector<std::uint8_t> out;
    append_u64_be(out, metadata_size);
    out.insert(out.end(), kFooterMagic.begin(), kFooterMagic.end());
    if (out.size() != kHaloFooterSize) throw std::runtime_error("internal HALO footer size mismatch");
    return out;
}

std::pair<json, std::uint64_t> read_footer_metadata(const std::filesystem::path& archive) {
    const auto file_size = std::filesystem::file_size(archive);
    const auto metadata_start = read_metadata_start_from_footer(archive, file_size);
    const auto metadata_size = file_size - kHaloFooterSize - metadata_start;
    auto metadata = decode_metadata(read_at(archive, metadata_start, metadata_size));
    metadata["layout"]["block_map_offset"] = metadata_start;
    if (metadata.value("trailing_index", json::object()).value("enabled", false) == false) {
        metadata["layout"]["trailing_index_offset"] = metadata_start;
    }
    return {metadata, metadata_start};
}

json read_section_json(const std::filesystem::path& archive, const json& section) {
    const auto [offset, stored_size] = checked_section_extent(
        archive,
        section,
        "halo-json-zlib",
        "unsupported HALO section codec"
    );
    return decode_metadata(read_at(archive, offset, stored_size));
}

namespace {

constexpr std::string_view kManifestMagic = "HALOMAN1";
constexpr std::size_t kManifestHeaderSize = 32;
constexpr std::size_t kManifestRecordSize = 104;
constexpr std::string_view kHidx1Magic = "HALOIDX1";
constexpr std::string_view kHidx2Magic = "HALOIDX2";
constexpr std::string_view kHidx3Magic = "HALOIDX3";
constexpr std::string_view kHidx4Magic = "HALOIDX4";
constexpr std::string_view kManifest4Magic = "HALOMAN4";
constexpr std::string_view kManifest3Magic = "HALOMAN3";
constexpr std::size_t kManifest3BlockDocs = 64;
constexpr std::size_t kManifest3BlockLimit = 4 * 1024 * 1024;
constexpr std::string_view kHrrMagic = "HALOHRR1";
constexpr std::string_view kHrr2Magic = "HALOHRR2";
constexpr std::size_t kHidxHeaderSize = 24;

void append_varint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(value) | 0x80);
        value >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t read_varint(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    std::uint64_t value = 0;
    int shift = 0;
    while (pos < raw.size()) {
        const auto byte = raw[pos++];
        const auto payload = static_cast<std::uint64_t>(byte & 0x7f);
        if (shift == 63 && payload > 1) throw std::runtime_error("invalid varint in HALO index section");
        value |= payload << shift;
        if ((byte & 0x80) == 0) return value;
        if (shift >= 63) throw std::runtime_error("invalid varint in HALO index section");
        shift += 7;
    }
    throw std::runtime_error("truncated varint in HALO index section");
}

std::string read_term(const std::vector<std::uint8_t>& raw, std::size_t& pos) {
    const auto length = read_varint(raw, pos);
    if (length > raw.size() || pos > raw.size() - static_cast<std::size_t>(length)) throw std::runtime_error("truncated term in HALO index section");
    std::string term(reinterpret_cast<const char*>(raw.data() + pos), static_cast<std::size_t>(length));
    pos += static_cast<std::size_t>(length);
    return term;
}

std::pair<std::uint64_t, std::uint64_t> validated_section_extent(
    const std::filesystem::path& archive,
    const json& section,
    const std::string& expected_codec,
    SectionReadStats* stats = nullptr
) {
    const auto extent = checked_section_extent(
        archive,
        section,
        expected_codec,
        "unexpected HALO section codec; wanted " + expected_codec
    );
    if (stats != nullptr) {
        stats->bytes_read += kHaloFooterSize;
        ++stats->reads;
    }
    return extent;
}

std::vector<std::uint8_t> tracked_read(
    const std::filesystem::path& archive,
    std::uint64_t offset,
    std::uint64_t size,
    SectionReadStats* stats
) {
    if (stats != nullptr) {
        stats->bytes_read += size;
        ++stats->reads;
    }
    return read_at(archive, offset, size);
}

void validate_hidx_block_refs(
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& extents,
    std::uint64_t blocks_size
) {
    auto sorted = extents;
    std::sort(sorted.begin(), sorted.end());
    std::uint64_t previous_end = 0;
    for (const auto& [offset, size] : sorted) {
        if (offset > blocks_size || size > blocks_size - offset) throw std::runtime_error("HALO HIDX1 block extent overruns section");
        if (offset < previous_end) throw std::runtime_error("HALO HIDX1 block extents overlap");
        previous_end = offset + size;
    }
}



std::vector<std::uint8_t> hex_to_digest(const std::string& hex) {
    if (hex.size() != 64) throw std::runtime_error("HALO digest hex must be 64 characters");
    std::vector<std::uint8_t> out;
    out.reserve(32);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        out.push_back(static_cast<std::uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

std::string digest_to_hex(const std::vector<std::uint8_t>& raw, std::size_t pos) {
    if (pos + 32 > raw.size()) throw std::runtime_error("truncated digest in HALO manifest section");
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (std::size_t i = 0; i < 32; ++i) {
        const auto byte = raw[pos + i];
        out.push_back(digits[(byte >> 4) & 0x0f]);
        out.push_back(digits[byte & 0x0f]);
    }
    return out;
}

struct ManifestRecordRef {
    std::uint64_t path_offset = 0;
    std::uint32_t path_len = 0;
    std::uint64_t size = 0;
    std::string sha256;
    std::string chunk_hash;
    std::uint64_t chunk_size = 0;
    std::uint64_t extra_offset = 0;
    std::uint32_t extra_len = 0;
};

ManifestRecordRef parse_manifest_record(const std::vector<std::uint8_t>& raw, std::size_t pos = 0) {
    if (pos > raw.size() || raw.size() - pos < kManifestRecordSize) throw std::runtime_error("HALO manifest record has wrong size");
    ManifestRecordRef ref;
    ref.path_offset = read_u64_be(raw, pos);
    ref.path_len = read_u32_be(raw, pos);
    ref.size = read_u64_be(raw, pos);
    ref.sha256 = digest_to_hex(raw, pos);
    pos += 32;
    ref.chunk_hash = digest_to_hex(raw, pos);
    pos += 32;
    ref.chunk_size = read_u64_be(raw, pos);
    ref.extra_offset = read_u64_be(raw, pos);
    ref.extra_len = read_u32_be(raw, pos);
    return ref;
}

void validate_manifest_tables(
    const ManifestRecordRef& ref,
    std::uint64_t path_table_size,
    std::uint64_t extra_table_size
) {
    if (ref.path_len > path_table_size || ref.path_offset > path_table_size - ref.path_len) throw std::runtime_error("HALO manifest path extent overruns section");
    if (ref.extra_len > extra_table_size || ref.extra_offset > extra_table_size - ref.extra_len) throw std::runtime_error("HALO manifest extra extent overruns section");
}

struct Manifest1Tables {
    std::uint64_t offset;
    std::uint32_t file_count;
    std::uint64_t path_table_offset;
    std::uint64_t extra_table_offset;
    std::uint64_t path_table_size;
    std::uint64_t extra_table_size;
};

Manifest1Tables read_manifest1_tables(
    const std::filesystem::path& archive,
    const json& section,
    SectionReadStats* stats
) {
    const auto [offset, stored_size] = validated_section_extent(archive, section, "halo-manifest1", stats);
    if (stored_size < kManifestHeaderSize) throw std::runtime_error("HALO MAN1 section is too small");
    const auto header = tracked_read(archive, offset, kManifestHeaderSize, stats);
    if (std::string_view(reinterpret_cast<const char*>(header.data()), kManifestMagic.size()) != kManifestMagic) throw std::runtime_error("missing HALO MAN1 magic");
    std::size_t pos = kManifestMagic.size();
    const auto file_count = read_u32_be(header, pos);
    const auto record_size = read_u32_be(header, pos);
    const auto path_table_offset = read_u64_be(header, pos);
    const auto extra_table_offset = read_u64_be(header, pos);
    if (stats != nullptr) stats->doc_count = file_count;
    if (record_size != kManifestRecordSize) throw std::runtime_error("unsupported HALO MAN1 record size");
    const auto records_end = kManifestHeaderSize + static_cast<std::uint64_t>(file_count) * record_size;
    if (records_end > path_table_offset || path_table_offset > extra_table_offset || extra_table_offset > stored_size) throw std::runtime_error("invalid HALO MAN1 table offsets");
    return {offset, file_count, path_table_offset, extra_table_offset,
            extra_table_offset - path_table_offset, stored_size - extra_table_offset};
}

json manifest_file_json(
    std::uint32_t doc_id,
    const std::string& path,
    const ManifestRecordRef& ref,
    const json& extra
) {
    json file = extra.is_object() ? extra : json::object();
    file["doc_id"] = doc_id;
    file["path"] = path;
    file["size"] = ref.size;
    file["sha256"] = ref.sha256;
    file["fidelity"] = file.value("fidelity", std::string("L4"));
    if (!file.contains("modality")) file["modality"] = nullptr;
    if (!file.contains("media_ladder")) file["media_ladder"] = nullptr;
    if (!file.contains("chunks")) file["chunks"] = json::array({{{"hash", ref.chunk_hash}, {"size", ref.chunk_size}}});
    return file;
}

struct Manifest3Block {
    std::uint32_t first;
    std::uint32_t count;
    std::uint64_t offset;
    std::uint64_t size;
    bool packed = false;
};

std::vector<Manifest3Block> read_manifest3_blocks(
    const std::filesystem::path& archive, const json& section, SectionReadStats* stats
) {
    const bool packed = section.value("codec", std::string()) == "halo-manifest4";
    const auto [offset, size] = validated_section_extent(archive, section, packed ? "halo-manifest4" : "halo-manifest3", stats);
    if (size < 16) throw std::runtime_error("truncated HALO MAN3 header");
    const auto header = tracked_read(archive, offset, 16, stats);
    if (std::string_view(reinterpret_cast<const char*>(header.data()), 8) != (packed ? kManifest4Magic : kManifest3Magic))
        throw std::runtime_error("missing HALO manifest block magic");
    std::size_t pos = 8;
    const auto docs = read_u32_be(header, pos);
    const auto count = read_u32_be(header, pos);
    if (stats) stats->doc_count = docs;
    if (count > docs || count > (size - 16) / 24)
        throw std::runtime_error("invalid HALO MAN3 block count");
    const auto index = tracked_read(archive, offset + 16, static_cast<std::uint64_t>(count) * 24, stats);
    std::vector<Manifest3Block> blocks;
    blocks.reserve(count);
    pos = 0;
    std::uint64_t next_doc = 0, previous_end = 16 + index.size();
    for (std::uint32_t i = 0; i < count; ++i) {
        Manifest3Block block{read_u32_be(index, pos), read_u32_be(index, pos),
                             read_u64_be(index, pos), read_u64_be(index, pos), packed};
        if (block.first != next_doc || block.count == 0 || block.count > (packed ? 1024 : kManifest3BlockDocs) ||
            block.count > docs - next_doc || block.offset != previous_end ||
            block.offset > size || block.size > size - block.offset)
            throw std::runtime_error("invalid HALO MAN3 block extent");
        next_doc += block.count;
        previous_end = block.offset + block.size;
        block.offset += offset;
        blocks.push_back(block);
    }
    if (next_doc != docs || previous_end != size) throw std::runtime_error("incomplete HALO MAN3 index");
    return blocks;
}

json read_manifest3_block(const std::filesystem::path& archive, const Manifest3Block& block, SectionReadStats* stats) {
    const auto compressed = tracked_read(archive, block.offset, block.size, stats);
    const auto raw = block.packed
        ? zstd::decompress(compressed, {.max_output = kManifest3BlockLimit, .max_window = kManifest3BlockLimit})
        : zlib_decode(compressed, kManifest3BlockLimit);
    json files = json::array();
    if (block.packed) {
        std::size_t pos = 0;
        const auto directory_count = read_varint(raw, pos);
        if (directory_count > block.count || directory_count > raw.size() - pos)
            throw std::runtime_error("invalid HALO MAN4 directory count");
        std::vector<std::string> directories;
        directories.reserve(static_cast<std::size_t>(directory_count));
        for (std::uint64_t i = 0; i < directory_count; ++i) directories.push_back(read_term(raw, pos));
        const auto hash_count = read_varint(raw, pos);
        if (hash_count > 65536 || hash_count > (raw.size() - pos) / 32)
            throw std::runtime_error("invalid HALO MAN4 chunk dictionary");
        std::vector<std::string> hashes;
        hashes.reserve(static_cast<std::size_t>(hash_count));
        for (std::uint64_t i = 0; i < hash_count; ++i) {
            hashes.push_back(digest_to_hex(raw, pos));
            pos += 32;
        }
        const auto string_count = read_varint(raw, pos);
        if (string_count > 65536 || string_count > raw.size() - pos)
            throw std::runtime_error("invalid HALO MAN4 string dictionary");
        std::vector<std::string> strings;
        strings.reserve(static_cast<std::size_t>(string_count));
        for (std::uint64_t i = 0; i < string_count; ++i) strings.push_back(read_term(raw, pos));
        const auto read_extra = [&]() {
            const auto length = read_varint(raw, pos);
            if (length > raw.size() - pos) throw std::runtime_error("truncated HALO MAN4 extras");
            auto extra = json::parse(raw.begin() + static_cast<std::ptrdiff_t>(pos),
                                     raw.begin() + static_cast<std::ptrdiff_t>(pos + length));
            pos += static_cast<std::size_t>(length);
            if (!extra.is_object()) throw std::runtime_error("invalid HALO MAN4 extras");
            return extra;
        };
        const auto read_string_id = [&]() -> const std::string& {
            const auto id = read_varint(raw, pos);
            if (id >= strings.size()) throw std::runtime_error("invalid HALO MAN4 string reference");
            return strings[id];
        };
        std::string previous_name;
        for (std::uint32_t i = 0; i < block.count; ++i) {
            const auto directory = read_varint(raw, pos);
            const auto prefix = read_varint(raw, pos);
            if (directory >= directories.size() || prefix > previous_name.size())
                throw std::runtime_error("invalid HALO MAN4 path reference");
            auto name = previous_name.substr(0, static_cast<std::size_t>(prefix)) + read_term(raw, pos);
            const auto size = read_varint(raw, pos);
            const auto flags = read_varint(raw, pos);
            if (flags > 3) throw std::runtime_error("unsupported HALO MAN4 file flags");
            std::string hash;
            if (flags & 1) {
                hash = digest_to_hex(raw, pos);
                pos += 32;
            }
            std::string codec;
            if (flags & 2) codec = read_string_id();
            const auto chunk_count = read_varint(raw, pos);
            if (chunk_count > 65536 || chunk_count > (raw.size() - pos) / 2)
                throw std::runtime_error("invalid HALO MAN4 chunk count");
            json chunks = json::array();
            for (std::uint64_t c = 0; c < chunk_count; ++c) {
                const auto id = read_varint(raw, pos);
                const auto chunk_flags = read_varint(raw, pos);
                if (id >= hashes.size() || chunk_flags > 63) throw std::runtime_error("invalid HALO MAN4 chunk reference");
                json chunk = {{"hash", hashes[id]}};
                if (chunk_flags & 1) chunk["size"] = read_varint(raw, pos);
                if (chunk_flags & 2) chunk["solid_offset"] = read_varint(raw, pos);
                if (chunk_flags & 4) chunk["solid_size"] = read_varint(raw, pos);
                if (chunk_flags & 8) chunk["solid_format"] = read_string_id();
                if (chunk_flags & 16) {
                    chunk["sha256"] = digest_to_hex(raw, pos);
                    pos += 32;
                }
                if (chunk_flags & 32) {
                    const auto extra = read_extra();
                    for (const auto& [key, value] : extra.items()) chunk[key] = value;
                }
                chunks.push_back(std::move(chunk));
            }
            auto row = read_extra();
            row["chunks"] = std::move(chunks);
            if (flags & 2) row["codec_layer"] = std::move(codec);
            row["path"] = directories[directory] + name;
            row["size"] = size;
            if (!hash.empty()) row["sha256"] = std::move(hash);
            files.push_back(std::move(row));
            previous_name = std::move(name);
        }
        if (pos != raw.size()) throw std::runtime_error("HALO MAN4 block has trailing bytes");
    } else {
        files = json::parse(raw.begin(), raw.end());
    }
    if (!files.is_array() || files.size() != block.count) throw std::runtime_error("invalid HALO MAN3 row count");
    for (const auto& file : files) {
        if (!file.is_object() || !file.contains("path") || !file.at("path").is_string() ||
            !file.contains("chunks") || !file.at("chunks").is_array())
            throw std::runtime_error("invalid HALO MAN3 file row");
    }
    return files;
}
}  // namespace

std::vector<std::uint8_t> encode_manifest1_section(const json& files) {
    if (!files.is_array()) throw std::runtime_error("HALO manifest section writer needs a file array");
    std::vector<std::uint8_t> records;
    std::vector<std::uint8_t> paths;
    std::vector<std::uint8_t> extras;
    records.reserve(files.size() * kManifestRecordSize);
    for (const auto& file : files) {
        const auto path = file.value("path", std::string());
        const auto sha = file.value("sha256", std::string());
        const auto chunks = file.value("chunks", json::array());
        if (path.empty()) throw std::runtime_error("HALO manifest file path is empty");
        if (!chunks.is_array() || chunks.empty()) throw std::runtime_error("HALO manifest file has no chunk reference");
        const auto chunk = chunks.front();
        const auto chunk_hash = chunk.value("hash", sha);
        json extra = json::object();
        extra["fidelity"] = file.contains("fidelity") ? file["fidelity"] : json("L4");
        extra["modality"] = file.contains("modality") ? file["modality"] : json(nullptr);
        extra["media_ladder"] = file.contains("media_ladder") ? file["media_ladder"] : json(nullptr);
        if (chunks.size() != 1 || chunk.contains("solid_offset") || chunk.contains("solid_size") || chunk.contains("solid_format")) {
            extra["chunks"] = chunks;
        }
        const auto extra_text = extra.dump(-1, ' ', false, json::error_handler_t::strict);

        append_u64_be(records, paths.size());
        append_u32_be(records, static_cast<std::uint32_t>(path.size()));
        append_u64_be(records, file.value("size", 0ULL));
        const auto sha_bytes = hex_to_digest(sha);
        records.insert(records.end(), sha_bytes.begin(), sha_bytes.end());
        const auto chunk_hash_bytes = hex_to_digest(chunk_hash);
        records.insert(records.end(), chunk_hash_bytes.begin(), chunk_hash_bytes.end());
        append_u64_be(records, chunk.value("size", file.value("size", 0ULL)));
        append_u64_be(records, extras.size());
        append_u32_be(records, static_cast<std::uint32_t>(extra_text.size()));

        paths.insert(paths.end(), path.begin(), path.end());
        extras.insert(extras.end(), extra_text.begin(), extra_text.end());
    }

    std::vector<std::uint8_t> out;
    const auto path_table_offset = kManifestHeaderSize + records.size();
    const auto extra_table_offset = path_table_offset + paths.size();
    out.reserve(kManifestHeaderSize + records.size() + paths.size() + extras.size());
    out.insert(out.end(), kManifestMagic.begin(), kManifestMagic.end());
    append_u32_be(out, static_cast<std::uint32_t>(files.size()));
    append_u32_be(out, static_cast<std::uint32_t>(kManifestRecordSize));
    append_u64_be(out, path_table_offset);
    append_u64_be(out, extra_table_offset);
    out.insert(out.end(), records.begin(), records.end());
    out.insert(out.end(), paths.begin(), paths.end());
    out.insert(out.end(), extras.begin(), extras.end());
    return out;
}

std::vector<std::uint8_t> encode_manifest4_section(const json& files, bool include_hashes, std::size_t block_target) {
    if (!files.is_array() || files.size() > std::numeric_limits<std::uint32_t>::max() ||
        block_target == 0 || block_target > kManifest3BlockLimit / 2)
        throw std::runtime_error("invalid HALO MAN4 files or block target");
    struct Block { std::uint32_t first; std::uint32_t count; std::vector<std::uint8_t> payload; };
    std::vector<Block> blocks;
    std::size_t first = 0;
    const auto extras = [](const json& object, bool file) {
        std::string out = "{";
        bool comma = false;
        for (const auto& [key, value] : object.items()) {
            if (key == "sha256" || (file && (key == "path" || key == "size" || key == "doc_id" ||
                key == "chunks" || (key == "codec_layer" && value.is_string()))) ||
                (!file && (key == "hash" || key == "size" || key == "solid_offset" || key == "solid_size" || key == "solid_format")))
                continue;
            if (comma) out += ',';
            comma = true;
            out += json(key).dump() + ':' + value.dump();
        }
        out += '}';
        return out;
    };
    while (first < files.size()) {
        std::vector<std::uint8_t> rows;
        std::map<std::string, std::uint32_t> directory_ids;
        std::vector<std::string> directories;
        std::map<std::string, std::uint32_t> hash_ids, string_ids;
        std::vector<std::string> hashes, strings;
        const auto dictionary_id = [](const std::string& value, auto& ids, auto& values) {
            const auto [it, inserted] = ids.emplace(value, static_cast<std::uint32_t>(values.size()));
            if (inserted) values.push_back(value);
            return it->second;
        };
        std::string previous_name;
        std::size_t next = first;
        for (; next < files.size() && next - first < 1024; ++next) {
            const auto& file = files[next];
            const auto path = file.at("path").get<std::string>();
            const auto slash = path.find_last_of('/');
            const auto directory = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
            const auto name = slash == std::string::npos ? path : path.substr(slash + 1);
            const auto [found, inserted] = directory_ids.emplace(directory, static_cast<std::uint32_t>(directories.size()));
            if (inserted) directories.push_back(directory);
            append_varint(rows, found->second);
            std::size_t prefix = 0;
            while (prefix < previous_name.size() && prefix < name.size() && previous_name[prefix] == name[prefix]) ++prefix;
            append_varint(rows, prefix);
            append_varint(rows, name.size() - prefix);
            rows.insert(rows.end(), name.begin() + static_cast<std::ptrdiff_t>(prefix), name.end());
            previous_name = name;
            append_varint(rows, file.value("size", 0ULL));
            const auto hash = include_hashes ? file.value("sha256", std::string()) : std::string();
            const bool has_codec = file.contains("codec_layer") && file.at("codec_layer").is_string();
            append_varint(rows, (hash.empty() ? 0 : 1) | (has_codec ? 2 : 0));
            if (!hash.empty()) {
                const auto digest = hex_to_digest(hash);
                if (digest.size() != 32) throw std::runtime_error("invalid HALO MAN4 file digest");
                rows.insert(rows.end(), digest.begin(), digest.end());
            }
            if (has_codec) append_varint(rows, dictionary_id(file.at("codec_layer").get<std::string>(), string_ids, strings));
            const auto& chunks = file.at("chunks");
            if (!chunks.is_array() || chunks.size() > 65536) throw std::runtime_error("invalid HALO MAN4 chunk array");
            append_varint(rows, chunks.size());
            for (const auto& chunk : chunks) {
                append_varint(rows, dictionary_id(chunk.at("hash").get<std::string>(), hash_ids, hashes));
                const auto extra = extras(chunk, false);
                const bool has_digest = include_hashes && chunk.contains("sha256") && !chunk.at("sha256").get<std::string>().empty();
                const unsigned flags = (chunk.contains("size") ? 1 : 0) | (chunk.contains("solid_offset") ? 2 : 0) |
                    (chunk.contains("solid_size") ? 4 : 0) | (chunk.contains("solid_format") ? 8 : 0) |
                    (has_digest ? 16 : 0) | (extra != "{}" ? 32 : 0);
                append_varint(rows, flags);
                if (flags & 1) append_varint(rows, chunk.at("size").get<std::uint64_t>());
                if (flags & 2) append_varint(rows, chunk.at("solid_offset").get<std::uint64_t>());
                if (flags & 4) append_varint(rows, chunk.at("solid_size").get<std::uint64_t>());
                if (flags & 8) append_varint(rows, dictionary_id(chunk.at("solid_format").get<std::string>(), string_ids, strings));
                if (flags & 16) {
                    const auto digest = hex_to_digest(chunk.at("sha256").get<std::string>());
                    if (digest.size() != 32) throw std::runtime_error("invalid HALO MAN4 slice digest");
                    rows.insert(rows.end(), digest.begin(), digest.end());
                }
                if (flags & 32) {
                    append_varint(rows, extra.size());
                    rows.insert(rows.end(), extra.begin(), extra.end());
                }
            }
            const auto extra = extras(file, true);
            append_varint(rows, extra.size());
            rows.insert(rows.end(), extra.begin(), extra.end());
            if (rows.size() > kManifest3BlockLimit / 2) throw std::runtime_error("HALO MAN4 row exceeds block limit");
            if (rows.size() >= block_target) { ++next; break; }
        }
        std::vector<std::uint8_t> raw;
        append_varint(raw, directories.size());
        for (const auto& directory : directories) {
            append_varint(raw, directory.size());
            raw.insert(raw.end(), directory.begin(), directory.end());
        }
        if (hashes.size() > 65536 || strings.size() > 65536) throw std::runtime_error("HALO MAN4 dictionary exceeds limit");
        append_varint(raw, hashes.size());
        for (const auto& hash : hashes) {
            const auto digest = hex_to_digest(hash);
            if (digest.size() != 32) throw std::runtime_error("invalid HALO MAN4 chunk hash");
            raw.insert(raw.end(), digest.begin(), digest.end());
        }
        append_varint(raw, strings.size());
        for (const auto& value : strings) {
            append_varint(raw, value.size());
            raw.insert(raw.end(), value.begin(), value.end());
        }
        raw.insert(raw.end(), rows.begin(), rows.end());
        if (raw.size() > kManifest3BlockLimit) throw std::runtime_error("HALO MAN4 block exceeds limit");
        blocks.push_back({static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(next - first),
                          zstd::compress(raw, {.level = 19, .checksum = true})});
        first = next;
    }
    std::vector<std::uint8_t> out(kManifest4Magic.begin(), kManifest4Magic.end());
    append_u32_be(out, static_cast<std::uint32_t>(files.size()));
    append_u32_be(out, static_cast<std::uint32_t>(blocks.size()));
    std::uint64_t offset = 16 + blocks.size() * 24;
    for (const auto& block : blocks) {
        append_u32_be(out, block.first);
        append_u32_be(out, block.count);
        append_u64_be(out, offset);
        append_u64_be(out, block.payload.size());
        offset += block.payload.size();
    }
    for (const auto& block : blocks) out.insert(out.end(), block.payload.begin(), block.payload.end());
    return out;
}

std::map<std::uint32_t, ManifestEntry> manifest1_lookup(
    const std::filesystem::path& archive,
    const json& section,
    const std::vector<std::uint32_t>& doc_ids,
    SectionReadStats* stats
) {
    if (section.value("codec", std::string()) == "halo-manifest3" || section.value("codec", std::string()) == "halo-manifest4") {
        const auto blocks = read_manifest3_blocks(archive, section, stats);
        std::map<std::uint32_t, ManifestEntry> out;
        const std::set<std::uint32_t> wanted(doc_ids.begin(), doc_ids.end());
        for (const auto& block : blocks) {
            auto first = wanted.lower_bound(block.first);
            if (first == wanted.end() || *first - block.first >= block.count) continue;
            const auto rows = read_manifest3_block(archive, block, stats);
            for (; first != wanted.end() && *first - block.first < block.count; ++first) {
                const auto& row = rows[*first - block.first];
                out[*first] = {*first, row.at("path").get<std::string>(), row.value("size", 0ULL), row.value("sha256", std::string())};
            }
        }
        return out;
    }
    const auto tables = read_manifest1_tables(archive, section, stats);

    std::map<std::uint32_t, ManifestEntry> out;
    std::set<std::uint32_t> unique_doc_ids(doc_ids.begin(), doc_ids.end());
    for (const auto doc_id : unique_doc_ids) {
        if (doc_id >= tables.file_count) continue;
        const auto raw_record = tracked_read(archive, tables.offset + kManifestHeaderSize + static_cast<std::uint64_t>(doc_id) * kManifestRecordSize, kManifestRecordSize, stats);
        const auto ref = parse_manifest_record(raw_record);
        validate_manifest_tables(ref, tables.path_table_size, tables.extra_table_size);
        const auto raw_path = tracked_read(archive, tables.offset + tables.path_table_offset + ref.path_offset, ref.path_len, stats);
        ManifestEntry entry;
        entry.doc_id = doc_id;
        entry.path.assign(raw_path.begin(), raw_path.end());
        entry.size = ref.size;
        entry.sha256 = ref.sha256;
        out[doc_id] = std::move(entry);
    }
    return out;
}

json manifest1_hrr_search(
    const std::filesystem::path& archive,
    const json& section,
    const std::map<std::string, double>& chunk_scores,
    std::size_t limit,
    SectionReadStats* stats
) {
    if (limit == 0 || chunk_scores.empty()) return json::array();
    if (std::none_of(chunk_scores.begin(), chunk_scores.end(), [](const auto& entry) { return entry.second > 0.0; })) return json::array();
    if (section.value("codec", std::string()) == "halo-manifest3" || section.value("codec", std::string()) == "halo-manifest4") {
        std::vector<json> results;
        for (const auto& block : read_manifest3_blocks(archive, section, stats)) {
            for (const auto& row : read_manifest3_block(archive, block, stats)) {
                std::vector<json> scored;
                for (const auto& chunk : row.at("chunks")) {
                    const auto hash = chunk.value("hash", std::string());
                    const auto found = chunk_scores.find(hash);
                    if (found != chunk_scores.end()) scored.push_back({{"hash", hash}, {"score", found->second}});
                }
                std::sort(scored.begin(), scored.end(), [](const json& a, const json& b) { return a.value("score", 0.0) > b.value("score", 0.0); });
                if (scored.empty() || scored.front().value("score", 0.0) <= 0.0) continue;
                const auto best = scored.front().value("score", 0.0);
                if (scored.size() > 3) scored.resize(3);
                results.push_back({{"path", row.at("path")}, {"size", row.value("size", 0ULL)},
                                   {"sha256", row.contains("sha256") ? row["sha256"] : json(nullptr)}, {"score", best}, {"top_chunks", std::move(scored)}});
            }
        }
        std::sort(results.begin(), results.end(), [](const json& a, const json& b) {
            if (a.value("score", 0.0) != b.value("score", 0.0)) return a.value("score", 0.0) > b.value("score", 0.0);
            return a.value("path", std::string()) < b.value("path", std::string());
        });
        if (results.size() > limit) results.resize(limit);
        return results;
    }
    const auto tables = read_manifest1_tables(archive, section, stats);
    std::vector<json> results;
    std::vector<std::uint8_t> extra_window;
    std::uint64_t extra_window_offset = 0;
    const auto read_extra = [&](const ManifestRecordRef& ref) -> json {
        if (ref.extra_len == 0) return json::object();
        if (extra_window.empty() || ref.extra_offset < extra_window_offset ||
            ref.extra_offset - extra_window_offset > extra_window.size() ||
            ref.extra_len > extra_window.size() - static_cast<std::size_t>(ref.extra_offset - extra_window_offset)) {
            extra_window_offset = ref.extra_offset;
            const auto window_size = std::max<std::uint64_t>(ref.extra_len, std::min<std::uint64_t>(64 * 1024, tables.extra_table_size - ref.extra_offset));
            extra_window = tracked_read(archive, tables.offset + tables.extra_table_offset + ref.extra_offset, window_size, stats);
        }
        const auto begin = extra_window.begin() + static_cast<std::ptrdiff_t>(ref.extra_offset - extra_window_offset);
        return json::parse(begin, begin + ref.extra_len);
    };

    // HRR ids identify chunk_order entries, not files. MAN1 extras may override
    // the fixed first-chunk field (multi-chunk/solid files), so every row must
    // be inspected. Keep only one extra JSON row alive and never hydrate files.
    constexpr std::uint64_t records_per_batch = 256;
    for (std::uint64_t first = 0; first < tables.file_count; first += records_per_batch) {
        const auto count = std::min<std::uint64_t>(records_per_batch, tables.file_count - first);
        const auto records = tracked_read(archive, tables.offset + kManifestHeaderSize + first * kManifestRecordSize, count * kManifestRecordSize, stats);
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto ref = parse_manifest_record(records, static_cast<std::size_t>(i * kManifestRecordSize));
            validate_manifest_tables(ref, tables.path_table_size, tables.extra_table_size);
            const auto extra = read_extra(ref);
            std::vector<json> scored_chunks;
            const auto score_chunk = [&](const std::string& hash) {
                const auto found = chunk_scores.find(hash);
                if (found != chunk_scores.end()) scored_chunks.push_back({{"hash", hash}, {"score", found->second}});
            };
            if (extra.is_object() && extra.contains("chunks")) {
                for (const auto& chunk : extra.at("chunks")) score_chunk(chunk.value("hash", std::string()));
            } else {
                score_chunk(ref.chunk_hash);
            }
            if (scored_chunks.empty()) continue;
            // Match hrr_search's score-only sort, including equal-score chunk
            // order and duplicate references; do not deduplicate chunk refs.
            std::sort(scored_chunks.begin(), scored_chunks.end(), [](const json& left, const json& right) {
                return left.value("score", 0.0) > right.value("score", 0.0);
            });
            const auto best = scored_chunks.front().value("score", 0.0);
            if (best <= 0.0) continue;
            if (scored_chunks.size() > 3) scored_chunks.resize(3);
            const auto raw_path = tracked_read(archive, tables.offset + tables.path_table_offset + ref.path_offset, ref.path_len, stats);
            results.push_back({
                {"path", std::string(raw_path.begin(), raw_path.end())},
                {"score", best},
                {"size", ref.size},
                {"sha256", ref.sha256},
                {"top_chunks", std::move(scored_chunks)},
            });
        }
    }
    std::sort(results.begin(), results.end(), [](const json& left, const json& right) {
        const auto ls = left.value("score", 0.0);
        const auto rs = right.value("score", 0.0);
        if (ls != rs) return ls > rs;
        return left.value("path", std::string()) < right.value("path", std::string());
    });
    if (results.size() > limit) results.resize(limit);
    return results;
}

json manifest1_read_all(const std::filesystem::path& archive, const json& section, SectionReadStats* stats) {
    if (section.value("codec", std::string()) == "halo-manifest3" || section.value("codec", std::string()) == "halo-manifest4") {
        json files = json::array();
        for (const auto& block : read_manifest3_blocks(archive, section, stats)) {
            auto rows = read_manifest3_block(archive, block, stats);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                rows[i]["doc_id"] = block.first + i;
                files.push_back(std::move(rows[i]));
            }
        }
        return files;
    }
    const auto [offset, stored_size] = validated_section_extent(archive, section, "halo-manifest1", stats);
    if (stored_size < kManifestHeaderSize) throw std::runtime_error("HALO MAN1 section is too small");
    const auto raw = tracked_read(archive, offset, stored_size, stats);
    if (std::string_view(reinterpret_cast<const char*>(raw.data()), kManifestMagic.size()) != kManifestMagic) throw std::runtime_error("missing HALO MAN1 magic");
    std::size_t pos = kManifestMagic.size();
    const auto file_count = read_u32_be(raw, pos);
    const auto record_size = read_u32_be(raw, pos);
    const auto path_table_offset = read_u64_be(raw, pos);
    const auto extra_table_offset = read_u64_be(raw, pos);
    if (stats != nullptr) stats->doc_count = file_count;
    if (record_size != kManifestRecordSize) throw std::runtime_error("unsupported HALO MAN1 record size");
    const auto records_end = kManifestHeaderSize + static_cast<std::uint64_t>(file_count) * record_size;
    if (records_end > path_table_offset || path_table_offset > extra_table_offset || extra_table_offset > stored_size) throw std::runtime_error("invalid HALO MAN1 table offsets");
    const auto path_table_size = extra_table_offset - path_table_offset;
    const auto extra_table_size = stored_size - extra_table_offset;

    json files = json::array();
    for (std::uint32_t doc_id = 0; doc_id < file_count; ++doc_id) {
        const auto record_begin = kManifestHeaderSize + static_cast<std::uint64_t>(doc_id) * record_size;
        const auto ref = parse_manifest_record(raw, static_cast<std::size_t>(record_begin));
        validate_manifest_tables(ref, path_table_size, extra_table_size);
        const std::string path(reinterpret_cast<const char*>(raw.data() + path_table_offset + ref.path_offset), ref.path_len);
        json extra = json::object();
        if (ref.extra_len != 0) {
            extra = json::parse(raw.begin() + static_cast<std::ptrdiff_t>(extra_table_offset + ref.extra_offset), raw.begin() + static_cast<std::ptrdiff_t>(extra_table_offset + ref.extra_offset + ref.extra_len));
        }
        files.push_back(manifest_file_json(doc_id, path, ref, extra));
    }
    return files;
}

std::vector<std::uint8_t> encode_hidx_section(const HidxPostings& terms, std::uint32_t doc_count, std::size_t block_target) {
    if (block_target == 0 || block_target > 4 * 1024 * 1024)
        throw std::runtime_error("invalid HALO HIDX4 block target");
    struct BlockRef {
        std::string first_term;
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };
    std::vector<std::uint8_t> blocks;
    std::vector<BlockRef> refs;
    std::vector<std::uint8_t> current;
    std::string current_first;
    std::string previous_term;
    const auto flush = [&]() {
        if (current.empty()) return;
        const auto compressed = zstd::compress(current, {.level = 19, .checksum = true});
        refs.push_back({current_first, blocks.size(), compressed.size()});
        blocks.insert(blocks.end(), compressed.begin(), compressed.end());
        current.clear();
        previous_term.clear();
    };
    for (const auto& [term, postings] : terms) {
        if (current.empty()) current_first = term;
        std::size_t prefix = 0;
        while (prefix < previous_term.size() && prefix < term.size() && previous_term[prefix] == term[prefix]) ++prefix;
        append_varint(current, prefix);
        append_varint(current, term.size() - prefix);
        current.insert(current.end(), term.begin() + static_cast<std::ptrdiff_t>(prefix), term.end());
        previous_term = term;
        append_varint(current, postings.size());
        std::uint32_t previous = 0;
        for (const auto& [doc_id, count] : postings) {  // std::map keeps doc ids ascending
            append_varint(current, doc_id - previous);
            previous = doc_id;
            append_varint(current, static_cast<std::uint64_t>(count));
        }
        if (current.size() > 8 * 1024 * 1024) throw std::runtime_error("HALO HIDX3 block exceeds 8 MiB");
        if (current.size() >= block_target) flush();
    }
    flush();
    std::vector<std::uint8_t> index;
    for (const auto& ref : refs) {
        append_varint(index, ref.first_term.size());
        index.insert(index.end(), ref.first_term.begin(), ref.first_term.end());
        append_varint(index, ref.offset);
        append_varint(index, ref.size);
    }
    std::vector<std::uint8_t> fuse_trailer;
    if (terms.size() >= 64) {
        std::vector<std::string> vocab;
        vocab.reserve(terms.size());
        for (const auto& [term, _postings] : terms) vocab.push_back(term);
        auto zor_bytes = ZorFilter8::build_terms(vocab).serialize();
        auto bf_bytes = BinaryFuse8::build_terms(vocab).serialize();
        fuse_trailer = (zor_bytes.size() <= bf_bytes.size()) ? std::move(zor_bytes) : std::move(bf_bytes);
    }
    std::vector<std::uint8_t> out;
    out.reserve(kHidxHeaderSize + index.size() + blocks.size() + fuse_trailer.size());
    out.insert(out.end(), kHidx4Magic.begin(), kHidx4Magic.end());
    append_u32_be(out, doc_count);
    append_u32_be(out, static_cast<std::uint32_t>(terms.size()));
    append_u32_be(out, static_cast<std::uint32_t>(refs.size()));
    append_u32_be(out, static_cast<std::uint32_t>(index.size()));
    out.insert(out.end(), index.begin(), index.end());
    out.insert(out.end(), blocks.begin(), blocks.end());
    out.insert(out.end(), fuse_trailer.begin(), fuse_trailer.end());
    return out;
}

HidxPostings hidx_lookup(
    const std::filesystem::path& archive,
    const json& section,
    const std::vector<std::string>& terms,
    SectionReadStats* stats
) {
    const auto codec = section.value("codec", std::string());
    const auto [offset, stored_size] = validated_section_extent(
        archive, section, codec == "halo-hidx4" ? "halo-hidx4" : codec == "halo-hidx3" ? "halo-hidx3" : "halo-hidx1", stats);
    if (stored_size < kHidxHeaderSize) throw std::runtime_error("HALO HIDX1 section is too small");
    std::ifstream in(archive, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + archive.string());
    const auto stream_read = [&](std::uint64_t read_offset, std::uint64_t read_size) {
        if (stats != nullptr) {
            stats->bytes_read += read_size;
            ++stats->reads;
        }
        in.seekg(static_cast<std::streamoff>(read_offset), std::ios::beg);
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(read_size));
        if (!buf.empty()) in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (in.gcount() != static_cast<std::streamsize>(buf.size())) throw std::runtime_error("truncated archive read");
        return buf;
    };
    const auto header = stream_read(offset, kHidxHeaderSize);
    const std::string_view magic(reinterpret_cast<const char*>(header.data()), kHidx1Magic.size());
    const bool zstd_blocks = magic == kHidx4Magic;
    const bool front_coded = magic == kHidx3Magic || zstd_blocks;
    const bool compressed_blocks = magic == kHidx2Magic || front_coded;
    if (magic != kHidx1Magic && !compressed_blocks) throw std::runtime_error("missing HALO HIDX magic");
    std::size_t pos = kHidx1Magic.size();
    const auto doc_count = read_u32_be(header, pos);
    const auto term_count = read_u32_be(header, pos);
    const auto block_count = read_u32_be(header, pos);
    const auto block_index_bytes = read_u32_be(header, pos);
    if (stats != nullptr) {
        stats->doc_count = doc_count;
        stats->term_count = term_count;
    }
    HidxPostings out;
    if (kHidxHeaderSize + block_index_bytes > stored_size) throw std::runtime_error("HALO HIDX1 block index overruns section");
    const auto blocks_base = offset + kHidxHeaderSize + block_index_bytes;
    const auto blocks_size = stored_size - kHidxHeaderSize - block_index_bytes;
    if (block_count == 0) {
        if (block_index_bytes != 0 || blocks_size != 0) throw std::runtime_error("HALO HIDX1 empty index has trailing bytes");
        return out;
    }
    const auto index_raw = stream_read(offset + kHidxHeaderSize, block_index_bytes);
    if (block_count > block_index_bytes / 3 || block_count > term_count)
        throw std::runtime_error("invalid HALO HIDX block count");
    struct BlockRef {
        std::string first_term;
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };
    std::vector<BlockRef> refs;
    refs.reserve(block_count);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> block_extents;
    block_extents.reserve(block_count);
    std::size_t index_pos = 0;
    std::string previous_first_term;
    std::uint64_t blocks_end = 0;
    for (std::uint32_t i = 0; i < block_count; ++i) {
        BlockRef ref;
        ref.first_term = read_term(index_raw, index_pos);
        if (i != 0 && ref.first_term <= previous_first_term) throw std::runtime_error("HALO HIDX1 block terms are not strictly ordered");
        previous_first_term = ref.first_term;
        ref.offset = read_varint(index_raw, index_pos);
        ref.size = read_varint(index_raw, index_pos);
        block_extents.push_back({ref.offset, ref.size});
        if (ref.offset <= blocks_size && ref.size <= blocks_size - ref.offset) {
            blocks_end = std::max(blocks_end, ref.offset + ref.size);
        }
        refs.push_back(std::move(ref));
    }
    if (index_pos != index_raw.size()) throw std::runtime_error("HALO HIDX1 block index has trailing bytes");
    validate_hidx_block_refs(block_extents, blocks_size);
    if (terms.empty()) return out;

    std::vector<std::string> candidate_terms;
    if (zstd_blocks && blocks_end < blocks_size) {
        const auto trailing_size = blocks_size - blocks_end;
        const auto raw_fuse = stream_read(blocks_base + blocks_end, trailing_size);
        if (raw_fuse.size() < 4) throw std::runtime_error("truncated HIDX4 filter trailer");
        const std::string_view filter_magic(reinterpret_cast<const char*>(raw_fuse.data()), 4);
        candidate_terms.reserve(terms.size());
        if (filter_magic == "HZR1") {
            const auto zor = ZorFilter8::deserialize(raw_fuse);
            for (const auto& term : terms) {
                if (zor.contains(term)) {
                    candidate_terms.push_back(term);
                } else if (stats != nullptr) {
                    ++stats->fuse_filtered_terms;
                }
            }
        } else if (filter_magic == "HBF3") {
            const auto fuse = BinaryFuse8::deserialize(raw_fuse);
            for (const auto& term : terms) {
                if (fuse.contains(term)) {
                    candidate_terms.push_back(term);
                } else if (stats != nullptr) {
                    ++stats->fuse_filtered_terms;
                }
            }
        } else {
            throw std::runtime_error("unknown HIDX4 filter trailer magic");
        }
        if (candidate_terms.empty()) return out;
    } else {
        candidate_terms = terms;
    }

    std::map<std::size_t, std::vector<std::string>> wanted_blocks;  // block -> query terms in it
    for (const auto& term : candidate_terms) {
        // Last block whose first_term <= term holds the term when present.
        std::size_t low = 0;
        std::size_t high = refs.size();
        while (low < high) {
            const auto mid = (low + high) / 2;
            if (refs[mid].first_term <= term) low = mid + 1;
            else high = mid;
        }
        if (low == 0) continue;
        wanted_blocks[low - 1].push_back(term);
    }
    for (const auto& [block_id, block_terms] : wanted_blocks) {
        const auto& ref = refs[block_id];
        auto block = stream_read(blocks_base + ref.offset, ref.size);
        if (stats != nullptr) ++stats->blocks_decompressed;
        if (zstd_blocks) block = zstd::decompress(block, {.max_output = 8 * 1024 * 1024, .max_window = 8 * 1024 * 1024});
        else if (compressed_blocks) block = zlib_decode(block, front_coded ? 8 * 1024 * 1024 : zlib_decode_limit(block.size()));
        std::size_t block_pos = 0;
        std::string previous_term;
        while (block_pos < block.size()) {
            const auto prefix = front_coded ? read_varint(block, block_pos) : 0;
            if (prefix > previous_term.size()) throw std::runtime_error("invalid HALO HIDX term prefix");
            auto term = previous_term.substr(0, static_cast<std::size_t>(prefix)) + read_term(block, block_pos);
            if (!previous_term.empty() && term <= previous_term) throw std::runtime_error("unordered HALO HIDX terms");
            previous_term = term;
            const auto postings_count = read_varint(block, block_pos);
            if (postings_count > (block.size() - block_pos) / 2) throw std::runtime_error("invalid HALO HIDX postings count");
            const bool wanted = std::find(block_terms.begin(), block_terms.end(), term) != block_terms.end();
            std::uint32_t doc_id = 0;
            for (std::uint64_t i = 0; i < postings_count; ++i) {
                const auto delta = read_varint(block, block_pos);
                if (delta > std::numeric_limits<std::uint32_t>::max() - doc_id ||
                    (i != 0 && delta == 0)) throw std::runtime_error("invalid HALO HIDX document delta");
                doc_id += static_cast<std::uint32_t>(delta);
                const auto count = read_varint(block, block_pos);
                if (doc_id >= doc_count || count == 0 || count > std::numeric_limits<int>::max())
                    throw std::runtime_error("invalid HALO HIDX posting");
                if (wanted) out[term][doc_id] = static_cast<int>(count);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> encode_hrr1_section(
    std::uint32_t dimensions,
    const std::vector<HrrEntry>& chunk_entries,
    const std::vector<HrrEntry>& file_entries
) {
    const std::size_t vector_bytes = dimensions / 8;
    // A capped writer never silently drops vectors (which would change search).
    // Legacy readers intentionally do not impose this new creation policy.
    constexpr std::size_t hrr_section_cap = 64 * 1024;
    if (dimensions == 0 || dimensions % 8 != 0 || vector_bytes > hrr_section_cap - 24 ||
        chunk_entries.size() > (hrr_section_cap - 20) / (4 + vector_bytes))
        throw std::runtime_error("HRR index exceeds the 64 KiB section cap; use --no-index or a solid archive");
    for (const auto& entry : chunk_entries) {
        if (entry.vector.size() != vector_bytes) throw std::runtime_error("HALO HRR1 vector width mismatch");
    }
    for (const auto& entry : file_entries) {
        if (entry.vector.size() != vector_bytes) throw std::runtime_error("HALO HRR1 vector width mismatch");
    }

    std::vector<std::uint8_t> out;
    if (!file_entries.empty()) {
        out.reserve(20 + chunk_entries.size() * (4 + vector_bytes));
        out.insert(out.end(), kHrr2Magic.begin(), kHrr2Magic.end());
        append_u32_be(out, dimensions);
        append_u32_be(out, static_cast<std::uint32_t>(chunk_entries.size()));
        append_u32_be(out, 0);
        for (const auto& entry : chunk_entries) {
            append_u32_be(out, entry.id);
            out.insert(out.end(), entry.vector.begin(), entry.vector.end());
        }
        return out;
    }

    out.reserve(20 + chunk_entries.size() * (4 + vector_bytes));
    out.insert(out.end(), kHrrMagic.begin(), kHrrMagic.end());
    append_u32_be(out, dimensions);
    append_u32_be(out, static_cast<std::uint32_t>(chunk_entries.size()));
    append_u32_be(out, 0);
    for (const auto& entry : chunk_entries) {
        append_u32_be(out, entry.id);
        out.insert(out.end(), entry.vector.begin(), entry.vector.end());
    }
    return out;
}

Hrr1Section read_hrr1_section(const std::filesystem::path& archive, const json& section, SectionReadStats* stats) {
    const auto [offset, stored_size] = validated_section_extent(archive, section, "halo-hrr1", stats);
    const auto raw = tracked_read(archive, offset, stored_size, stats);
    if (raw.size() < 20) throw std::runtime_error("missing HALO HRR magic");
    const std::string_view magic(reinterpret_cast<const char*>(raw.data()), kHrrMagic.size());
    const bool compact = magic == kHrr2Magic;
    if (magic != kHrrMagic && !compact) throw std::runtime_error("missing HALO HRR magic");
    std::size_t pos = kHrrMagic.size();
    Hrr1Section out;
    out.dimensions = read_u32_be(raw, pos);
    const auto chunk_count = read_u32_be(raw, pos);
    const auto file_count = read_u32_be(raw, pos);
    const std::size_t vector_bytes = out.dimensions / 8;
    if (out.dimensions == 0 || out.dimensions % 8 != 0 ||
        chunk_count > (raw.size() - pos) / (4 + vector_bytes))
        throw std::runtime_error("invalid HALO HRR dimensions or chunk count");

    out.chunk_entries.reserve(chunk_count);
    for (std::uint32_t i = 0; i < chunk_count; ++i) {
        if (pos + 4 + vector_bytes > raw.size()) throw std::runtime_error("truncated HALO HRR chunk entry");
        HrrEntry entry;
        entry.id = read_u32_be(raw, pos);
        entry.vector.assign(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + vector_bytes));
        pos += vector_bytes;
        out.chunk_entries.push_back(std::move(entry));
    }
    const auto minimum_file_bytes = compact ? 5 : 4 + vector_bytes;
    if (file_count > (raw.size() - pos) / minimum_file_bytes)
        throw std::runtime_error("invalid HALO HRR file count");

    out.file_entries.reserve(file_count);
    for (std::uint32_t i = 0; i < file_count; ++i) {
        if (pos + 4 > raw.size()) throw std::runtime_error("truncated HALO HRR file entry");
        HrrEntry entry;
        entry.id = read_u32_be(raw, pos);
        if (compact) {
            if (pos >= raw.size()) throw std::runtime_error("truncated HALO HRR compact file entry");
            const auto kind = raw[pos++];
            if (kind == 1) {
                const auto chunk_ref = read_u32_be(raw, pos);
                if (chunk_ref >= out.chunk_entries.size()) throw std::runtime_error("HALO HRR compact file entry references unknown chunk vector");
                entry.vector = out.chunk_entries[chunk_ref].vector;
            } else if (kind == 0) {
                if (pos + vector_bytes > raw.size()) throw std::runtime_error("truncated HALO HRR compact vector");
                entry.vector.assign(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + vector_bytes));
                pos += vector_bytes;
            } else {
                throw std::runtime_error("unknown HALO HRR compact file entry kind");
            }
        } else {
            if (pos + vector_bytes > raw.size()) throw std::runtime_error("truncated HALO HRR1 section");
            entry.vector.assign(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + vector_bytes));
            pos += vector_bytes;
        }
        out.file_entries.push_back(std::move(entry));
    }
    if (pos != raw.size()) throw std::runtime_error("HALO HRR section has trailing bytes");
    return out;
}

}  // namespace halo
