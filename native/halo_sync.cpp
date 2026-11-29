#include "halo_sync.hpp"

#include "halo_container.hpp"
#include "halo_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "halo_checksum.hpp"
#include "halo_crypto.hpp"
#include "halo_zstd.hpp"
#include <unistd.h>

namespace halo::sync {
namespace fs = std::filesystem;

namespace {

// Version 3 pins HALO's native encoder for reversible chunk transcoding.
// Version 2 envelopes and opaque extents remain readable.
constexpr std::string_view kSummaryMagic = "HSY1SUM3";
constexpr std::string_view kPatchMagic = "HSY1PAT3";
constexpr std::size_t kFrameLimit = 256ULL * 1024 * 1024;

using Key = std::array<std::uint8_t, 32>;

struct Cell {
    std::int64_t count = 0;
    Key key_sum{};
    std::uint64_t key_check = 0;
};

struct PeelResult {
    bool ok = false;
    std::vector<std::string> positive;
    std::vector<std::string> negative;
};

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}

std::uint64_t read_u64_le(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    if (pos > data.size() || data.size() - pos < 8) throw std::runtime_error("truncated HSY1 u64");
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 8) value |= static_cast<std::uint64_t>(data[pos++]) << shift;
    return value;
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::uint8_t> read_at(const fs::path& path, std::uint64_t offset, std::uint64_t size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + path.string());
    const auto file_size = fs::file_size(path);
    if (offset > file_size || size > file_size - offset || size > kFrameLimit ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("archive extent out of range");
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (in.gcount() != static_cast<std::streamsize>(out.size())) throw std::runtime_error("truncated archive read");
    return out;
}

void write_all(const fs::path& path, const std::vector<std::uint8_t>& data) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    out.close();
    if (!out) throw std::runtime_error("cannot write output: " + path.string());
}

std::string hex_of(const Key& key) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const auto b : key) {
        out.push_back(digits[b >> 4]);
        out.push_back(digits[b & 0xf]);
    }
    return out;
}

std::uint8_t hex_nibble(char c) {
    if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(10 + c - 'a');
    if (c >= 'A' && c <= 'F') return static_cast<std::uint8_t>(10 + c - 'A');
    throw std::runtime_error("invalid hex digest");
}

Key key_from_hex(const std::string& hex) {
    if (hex.size() != 64) throw std::runtime_error("HSY1 requires 32-byte hex chunk hashes");
    Key key{};
    for (std::size_t i = 0; i < key.size(); ++i) key[i] = static_cast<std::uint8_t>((hex_nibble(hex[2 * i]) << 4) | hex_nibble(hex[2 * i + 1]));
    return key;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t keyed_hash64(const Key& key, std::uint64_t seed) {
    std::uint64_t h = seed ^ 0x736f6d6570736575ULL;
    for (std::size_t i = 0; i < 4; ++i) {
        std::uint64_t word = 0;
        for (std::size_t j = 0; j < 8; ++j) word |= static_cast<std::uint64_t>(key[i * 8 + j]) << (8 * j);
        h = splitmix64(h ^ word ^ (0x9e3779b97f4a7c15ULL * (i + 1)));
    }
    return h;
}

std::uint64_t key_check(const Key& key) {
    return keyed_hash64(key, 0x484359315f636865ULL);
}

void xor_key(Key& into, const Key& key) {
    for (std::size_t i = 0; i < into.size(); ++i) into[i] ^= key[i];
}

std::array<std::size_t, 3> indexes_for(const Key& key, std::size_t cells) {
    if (cells == 0) throw std::runtime_error("IBLT has zero cells");
    return {
        static_cast<std::size_t>(keyed_hash64(key, 0x485359315f683031ULL) % cells),
        static_cast<std::size_t>(keyed_hash64(key, 0x485359315f683032ULL) % cells),
        static_cast<std::size_t>(keyed_hash64(key, 0x485359315f683033ULL) % cells),
    };
}

void iblt_add(std::vector<Cell>& cells, const Key& key, int sign) {
    const auto check = key_check(key);
    for (const auto idx : indexes_for(key, cells.size())) {
        cells[idx].count += sign;
        xor_key(cells[idx].key_sum, key);
        cells[idx].key_check ^= check;
    }
}

bool pure_cell(const Cell& cell) {
    if (cell.count != 1 && cell.count != -1) return false;
    Key zero{};
    if (cell.key_sum == zero) return false;
    return cell.key_check == key_check(cell.key_sum);
}

PeelResult peel(std::vector<Cell> cells) {
    PeelResult result;
    bool progressed = true;
    while (progressed) {
        progressed = false;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            if (!pure_cell(cells[i])) continue;
            progressed = true;
            const auto key = cells[i].key_sum;
            const int sign = cells[i].count > 0 ? 1 : -1;
            if (sign > 0) result.positive.push_back(hex_of(key)); else result.negative.push_back(hex_of(key));
            for (const auto idx : indexes_for(key, cells.size())) {
                cells[idx].count -= sign;
                xor_key(cells[idx].key_sum, key);
                cells[idx].key_check ^= key_check(key);
            }
        }
    }
    result.ok = std::all_of(cells.begin(), cells.end(), [](const Cell& cell) {
        return cell.count == 0 && cell.key_check == 0 && cell.key_sum == Key{};
    });
    std::sort(result.positive.begin(), result.positive.end());
    std::sort(result.negative.begin(), result.negative.end());
    return result;
}

std::set<std::string> payload_hash_set(const halo::json& metadata) {
    std::set<std::string> out;
    for (const auto& chunk : metadata.at("chunks")) {
        const auto hash = chunk.at("payload_sha256").get<std::string>();
        key_from_hex(hash);
        out.insert(hash);
    }
    return out;
}

std::string sha256(const std::vector<std::uint8_t>& bytes) {
    return hex_of(halo::crypto::sha256(bytes));
}

std::string file_sha256(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    halo::crypto::Sha256 hash;
    std::array<char, 65536> buffer{};
    while (in) {
        in.read(buffer.data(), buffer.size());
        if (in.gcount()) hash.update(buffer.data(), static_cast<std::size_t>(in.gcount()));
    }
    if (!in.eof()) throw std::runtime_error("cannot read input: " + path.string());
    return hex_of(hash.finish());
}

halo::json minwise_sketch(const std::set<std::string>& hashes) {
    std::vector<std::pair<std::uint64_t, std::string>> ranked;
    ranked.reserve(hashes.size());
    std::array<std::uint64_t, 65> strata{};
    for (const auto& hash : hashes) {
        const auto key = key_from_hex(hash);
        const auto h = keyed_hash64(key, 0x485359315f6d696eULL);
        ranked.push_back({h, hash});
        strata[std::countr_zero(h)]++;
    }
    std::sort(ranked.begin(), ranked.end());
    halo::json mins = halo::json::array();
    for (std::size_t i = 0; i < std::min<std::size_t>(128, ranked.size()); ++i) mins.push_back(ranked[i].second);
    halo::json s = halo::json::array();
    for (auto v : strata) s.push_back(v);
    return {{"minwise", mins}, {"strata", s}};
}

struct Blob {
    halo::json metadata;
    std::vector<std::uint8_t> payload;
};

std::vector<std::uint8_t> hash_dictionary(const std::set<std::string>& hashes) {
    // Both peers already possess these exact keys. Reuse their textual form in
    // patch metadata without transmitting a second copy of the inventory.
    constexpr std::size_t max_hashes = (1024 * 1024) / 65;
    std::vector<std::uint8_t> dictionary;
    dictionary.reserve(std::min(hashes.size(), max_hashes) * 65);
    auto it = hashes.begin();
    if (hashes.size() > max_hashes) std::advance(it, hashes.size() - max_hashes);
    for (; it != hashes.end(); ++it) {
        dictionary.insert(dictionary.end(), it->begin(), it->end());
        dictionary.push_back('\n');
    }
    return dictionary;
}

std::vector<std::uint8_t> compress_frame(const std::vector<std::uint8_t>& bytes, const std::vector<std::uint8_t>& dictionary = {}) {
    if (bytes.size() > kFrameLimit) throw std::runtime_error("HSY1 frame exceeds 256 MiB limit");
    return halo::zstd::compress(bytes, {.level = 19, .dictionary = dictionary});
}

std::vector<std::uint8_t> decompress_frame(const std::vector<std::uint8_t>& raw, std::size_t& pos, std::uint64_t decoded_size, std::uint64_t encoded_size, const std::vector<std::uint8_t>& dictionary = {}) {
    if (decoded_size > kFrameLimit || pos > raw.size() || encoded_size > raw.size() - pos) {
        throw std::runtime_error("invalid HSY1 frame size");
    }
    const auto frame = std::span<const std::uint8_t>(raw).subspan(pos, static_cast<std::size_t>(encoded_size));
    if (halo::zstd::frame_content_size(frame) != decoded_size ||
        halo::zstd::frame_compressed_size(frame) != encoded_size) throw std::runtime_error("invalid HSY1 frame boundary");
    auto out = halo::zstd::decompress(frame, {.max_output = static_cast<std::size_t>(decoded_size), .max_window = kFrameLimit, .dictionary = dictionary});
    if (out.size() != decoded_size) throw std::runtime_error("invalid HSY1 compressed frame");
    pos += static_cast<std::size_t>(encoded_size);
    return out;
}

// Select shared stored bytes, not sender-specific chunk metadata. Both peers
// reconstruct this dictionary from the bitmap and receipt-checked payloads.
std::vector<std::uint8_t> shared_dictionary(const fs::path& archive, const halo::json& metadata,
                                         const std::set<std::string>& inventory,
                                         const std::vector<std::uint8_t>& bitmap) {
    if (bitmap.size() != (inventory.size() + 7) / 8) throw std::runtime_error("invalid HSY1 dictionary bitmap");
    if (!inventory.empty() && inventory.size() % 8 != 0 &&
        (bitmap.back() >> (inventory.size() % 8)) != 0) throw std::runtime_error("invalid HSY1 dictionary padding");
    std::vector<std::string> selected;
    std::size_t index = 0;
    for (const auto& hash : inventory) {
        if ((bitmap[index / 8] >> (index % 8)) & 1) selected.push_back(hash);
        ++index;
    }
    if (selected.empty() || selected.size() > 4096) throw std::runtime_error("invalid HSY1 dictionary selection");
    std::map<std::string, const halo::json*> payloads;
    for (const auto& chunk : metadata.at("chunks")) payloads.emplace(chunk.at("payload_sha256").get<std::string>(), &chunk);
    constexpr std::size_t dictionary_limit = 1024 * 1024;
    constexpr std::string_view dictionary_prefix = "HSY1DICT";
    std::vector<std::uint8_t> fingerprints(selected.size() * 130);
    std::size_t remaining = dictionary_limit - dictionary_prefix.size() - fingerprints.size();
    std::vector<std::pair<std::vector<std::uint8_t>, std::size_t>> tails;
    std::size_t decode_budget = 64 * 1024 * 1024;
    for (std::size_t i = selected.size(); i-- > 0;) {
        const auto found = payloads.find(selected[i]);
        if (found == payloads.end()) throw std::runtime_error("HSY1 dictionary payload unavailable");
        const auto& chunk = *found->second;
        auto bytes = read_at(archive, chunk.at("offset").get<std::uint64_t>(), chunk.at("stored_size").get<std::uint64_t>());
        if (sha256(bytes) != selected[i]) throw std::runtime_error("HSY1 dictionary payload receipt mismatch");
        const auto decoded_size = halo::zstd::frame_content_size(bytes);
        if (decoded_size <= std::min<std::size_t>(8 * 1024 * 1024, decode_budget) &&
            halo::zstd::frame_compressed_size(bytes) == bytes.size()) {
            decode_budget -= static_cast<std::size_t>(decoded_size);
            // A raw member requiring an external dictionary remains opaque.
            try {
                auto decoded = halo::zstd::decompress(bytes, {.max_output = static_cast<std::size_t>(decoded_size), .max_window = kFrameLimit});
                if (decoded.size() == decoded_size) bytes = std::move(decoded);
            } catch (const std::runtime_error&) {}
        }
        const auto raw_hash = sha256(bytes);
        std::copy(raw_hash.begin(), raw_hash.end(), fingerprints.begin() + static_cast<std::ptrdiff_t>(130 * i));
        fingerprints[130 * i + 64] = '\n';
        std::copy(selected[i].begin(), selected[i].end(), fingerprints.begin() + static_cast<std::ptrdiff_t>(130 * i + 65));
        fingerprints[130 * i + 129] = '\n';
        const auto take = std::min(remaining, bytes.size());
        if (take != 0) {
            tails.emplace_back(std::move(bytes), take);
            remaining -= take;
        }
    }
    std::vector<std::uint8_t> dictionary;
    dictionary.reserve(dictionary_limit - remaining);
    // Keep arbitrary content from masquerading as a trained Zstd dictionary.
    dictionary.insert(dictionary.end(), dictionary_prefix.begin(), dictionary_prefix.end());
    for (auto it = tails.rbegin(); it != tails.rend(); ++it) {
        dictionary.insert(dictionary.end(), it->first.end() - static_cast<std::ptrdiff_t>(it->second), it->first.end());
    }
    dictionary.insert(dictionary.end(), fingerprints.begin(), fingerprints.end());
    return dictionary;
}

Blob read_hsy1(const fs::path& path, std::string_view magic,
               const fs::path* old_archive = nullptr, const halo::json* old_metadata = nullptr) {
    if (fs::file_size(path) > 2 * halo::zstd::compress_bound(kFrameLimit) + 48 + (kFrameLimit / 64)) throw std::runtime_error("HSY1 blob exceeds frame limits");
    const auto raw = read_file(path);
    if (raw.size() < magic.size() + 40 ||
        std::string_view(reinterpret_cast<const char*>(raw.data()), magic.size() - 1) != magic.substr(0, magic.size() - 1) ||
        (raw[magic.size() - 1] != '2' && raw[magic.size() - 1] != '3')) {
        throw std::runtime_error("invalid HSY1 version 2/3 magic: " + path.string());
    }
    const unsigned wire_version = raw[magic.size() - 1] - '0';
    std::size_t pos = magic.size();
    const auto meta_size = read_u64_le(raw, pos);
    const auto meta_encoded_size = read_u64_le(raw, pos);
    const auto payload_size = read_u64_le(raw, pos);
    const auto payload_encoded_size = read_u64_le(raw, pos);
    const auto bitmap_size = read_u64_le(raw, pos);
    const auto inventory = old_metadata ? payload_hash_set(*old_metadata) : std::set<std::string>{};
    if (bitmap_size > raw.size() - pos || (bitmap_size != 0 && (!old_archive || !old_metadata))) throw std::runtime_error("invalid HSY1 dictionary descriptor");
    std::vector<std::uint8_t> bitmap(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + bitmap_size));
    pos += static_cast<std::size_t>(bitmap_size);
    const auto dictionary = bitmap.empty() ? (old_metadata ? hash_dictionary(inventory) : std::vector<std::uint8_t>{}) :
        shared_dictionary(*old_archive, *old_metadata, inventory, bitmap);
    const auto text = decompress_frame(raw, pos, meta_size, meta_encoded_size, dictionary);
    const std::vector<std::uint8_t> no_dictionary;
    Blob blob{halo::json::parse(text.begin(), text.end()), decompress_frame(raw, pos, payload_size, payload_encoded_size,
        bitmap.empty() ? no_dictionary : dictionary)};
    if (pos != raw.size() || blob.metadata.at("magic") != "HSY1" || blob.metadata.at("version") != wire_version) throw std::runtime_error("invalid HSY1 envelope");
    return blob;
}

void write_hsy1(const fs::path& path, std::string_view magic, const halo::json& meta,
                const std::vector<std::uint8_t>& payload = {}, const std::vector<std::uint8_t>& dictionary = {},
                const std::vector<std::uint8_t>& bitmap = {}) {
    const auto text = meta.dump();
    const std::vector<std::uint8_t> no_dictionary;
    const auto encoded = compress_frame({text.begin(), text.end()}, dictionary);
    const auto encoded_payload = compress_frame(payload, bitmap.empty() ? no_dictionary : dictionary);
    std::vector<std::uint8_t> raw;
    raw.reserve(magic.size() + 40 + bitmap.size() + encoded.size() + encoded_payload.size());
    raw.insert(raw.end(), magic.begin(), magic.end());
    append_u64_le(raw, text.size());
    append_u64_le(raw, encoded.size());
    append_u64_le(raw, payload.size());
    append_u64_le(raw, encoded_payload.size());
    append_u64_le(raw, bitmap.size());
    raw.insert(raw.end(), bitmap.begin(), bitmap.end());
    raw.insert(raw.end(), encoded.begin(), encoded.end());
    raw.insert(raw.end(), encoded_payload.begin(), encoded_payload.end());
    write_all(path, raw);
}

std::uint32_t diff_crc32(const std::vector<std::string>& positive, const std::vector<std::string>& negative) {
    std::string text;
    for (const auto& h : positive) text += "+" + h + "\n";
    for (const auto& h : negative) text += "-" + h + "\n";
    return halo::crc32(text.data(), text.size());
}

std::vector<std::uint8_t> raw_extent(const fs::path& archive, const halo::json& extent) {
    return read_at(archive, extent.value("offset", 0ULL), extent.value("stored_size", 0ULL));
}


std::vector<Cell> build_iblt(const std::set<std::string>& lhs, const std::set<std::string>& rhs, std::size_t cells_count) {
    std::vector<Cell> cells(cells_count);
    for (const auto& h : lhs) iblt_add(cells, key_from_hex(h), +1);
    for (const auto& h : rhs) iblt_add(cells, key_from_hex(h), -1);
    return cells;
}

std::vector<std::string> sorted_difference(const std::set<std::string>& left, const std::set<std::string>& right) {
    std::vector<std::string> out;
    std::set_difference(left.begin(), left.end(), right.begin(), right.end(), std::back_inserter(out));
    return out;
}

// Keep original physical offsets and metadata: index aliases, signatures, model
// headers and parity receipts must not be invalidated by a sync-only relocation.
halo::json archive_extents(const halo::json& metadata) {
    halo::json extents = halo::json::array();
    auto add = [&](const std::string& kind, const halo::json& extent, std::size_t group = 0, bool q = false) {
        extents.push_back({{"kind", kind}, {"offset", extent.at("offset")}, {"stored_size", extent.at("stored_size")},
                           {"payload_sha256", extent.at("payload_sha256")}, {"group", group}, {"q", q}});
    };
    for (const auto& chunk : metadata.at("chunks")) add("chunk", chunk);
    const auto sections = metadata.value("layout", halo::json::object()).value("sections", halo::json::object());
    for (const auto& section : sections) add("section", section);
    const auto context = metadata.value("cross_modal_context", halo::json::object());
    if (context.value("enabled", false)) add("context", context);
    const auto recovery = metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object());
    const auto groups = recovery.value("groups", halo::json::array());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& group = groups.at(i);
        const bool regenerate = recovery.value("kind", std::string()) == "reed-solomon-gf256-v1" &&
                                group.at("chunks").size() <= 4;
        if (group.contains("parity")) add(regenerate ? "parity" : "section", group.at("parity"), i);
        if (group.contains("parity_q")) add(regenerate ? "parity" : "section", group.at("parity_q"), i, true);
    }
    std::sort(extents.begin(), extents.end(), [](const auto& a, const auto& b) {
        return a.at("offset").template get<std::uint64_t>() < b.at("offset").template get<std::uint64_t>();
    });
    return extents;
}

std::vector<std::uint8_t> regenerate_parity(const fs::path& archive, const halo::json& metadata, const halo::json& extent) {
    const auto& group = metadata.at("integrity").at("recovery").at("groups").at(extent.at("group").get<std::size_t>());
    const auto width = extent.at("stored_size").get<std::size_t>();
    if (width > kFrameLimit || group.at("chunks").size() > 4) throw std::runtime_error("invalid HSY1 parity dimensions");
    std::vector<std::vector<std::uint8_t>> payloads;
    std::size_t max_size = 0;
    for (const auto& hash : group.at("chunks")) {
        const auto& chunk = metadata.at("chunks").at(hash.get<std::string>());
        const auto size = chunk.at("stored_size").get<std::size_t>();
        if (size > width || group.at("payload_lengths").at(hash.get<std::string>()).get<std::size_t>() != size) {
            throw std::runtime_error("invalid HSY1 parity chunk length");
        }
        payloads.push_back(raw_extent(archive, chunk));
        max_size = std::max(max_size, size);
    }
    if (max_size != width) throw std::runtime_error("invalid HSY1 parity width");
    return extent.at("q").get<bool>() ? halo::weighted_padded(payloads, width) : halo::xor_padded(payloads, width);
}

}  // namespace

void write_summary(const fs::path& archive, const fs::path& summary_path) {
    const auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
    (void)metadata_offset;
    const auto hashes = payload_hash_set(metadata);
    const halo::json summary = {
        {"magic", "HSY1"}, {"version", 3}, {"key_kind", "stored-payload-sha256"},
        {"archive", {{"bytes", fs::file_size(archive)}, {"chunks", hashes.size()}}},
        {"sketch", minwise_sketch(hashes)}, {"exact_hashes", hashes}
    };
    write_hsy1(summary_path, kSummaryMagic, summary);
    std::cout << summary.dump(2) << "\n";
}

void write_patch(const fs::path& new_archive, const fs::path& summary_path, const fs::path& patch_path, std::size_t force_cells) {
    const auto summary_blob = read_hsy1(summary_path, kSummaryMagic);
    const auto& summary = summary_blob.metadata;
    if (!summary_blob.payload.empty() || summary.at("key_kind") != "stored-payload-sha256") throw std::runtime_error("invalid HSY1 summary");
    const auto old_hashes = summary.at("exact_hashes").get<std::set<std::string>>();
    for (const auto& hash : old_hashes) key_from_hex(hash);
    const auto [new_metadata, metadata_offset] = halo::read_footer_metadata(new_archive);
    const auto new_hashes = payload_hash_set(new_metadata);
    const auto missing = sorted_difference(new_hashes, old_hashes);
    const auto extra = sorted_difference(old_hashes, new_hashes);
    const auto d_hat = missing.size() + extra.size();
    const auto cells_count = force_cells != 0 ? force_cells : static_cast<std::size_t>(std::ceil(1.5 * static_cast<double>(std::max<std::size_t>(1, d_hat))) + 8.0);
    if (cells_count > kFrameLimit / sizeof(Cell)) throw std::runtime_error("HSY1 IBLT exceeds memory limit");
    const auto peeled = peel(build_iblt(new_hashes, old_hashes, cells_count));
    const bool fallback = !peeled.ok || peeled.positive != missing || peeled.negative != extra;

    std::vector<std::uint8_t> payload;
    halo::json wire_extents = halo::json::array();
    auto append = [&](halo::json extent, const std::vector<std::uint8_t>& bytes) {
        if (bytes.size() > kFrameLimit - payload.size()) throw std::runtime_error("HSY1 payload exceeds 256 MiB limit");
        extent["blob_offset"] = payload.size();
        extent["wire_size"] = bytes.size();
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        wire_extents.push_back(std::move(extent));
    };
    auto literal = [&](std::uint64_t offset, std::uint64_t size) {
        const auto bytes = read_at(new_archive, offset, size);
        append({{"kind", "literal"}, {"offset", offset}, {"stored_size", size}, {"payload_sha256", sha256(bytes)}}, bytes);
    };
    std::set<std::string> transcodable;
    for (const auto& chunk : new_metadata.at("chunks")) {
        if (chunk.value("codec", -1) == 1 && !chunk.value("encrypted", false)) {
            transcodable.insert(chunk.at("payload_sha256").get<std::string>());
        }
    }
    std::uint64_t cursor = halo::kHaloHeaderSize;
    const auto archive_size = fs::file_size(new_archive);
    for (auto extent : archive_extents(new_metadata)) {
        const auto offset = extent.at("offset").get<std::uint64_t>();
        const auto size = extent.at("stored_size").get<std::uint64_t>();
        if (offset < cursor || offset > metadata_offset || size > metadata_offset - offset) throw std::runtime_error("overlapping or invalid HSY1 archive extent");
        if (offset > cursor) literal(cursor, offset - cursor);
        const auto hash = extent.at("payload_sha256").get<std::string>();
        const auto kind = extent.at("kind").get<std::string>();
        if (kind == "chunk" && old_hashes.contains(hash)) {
            extent["source"] = "old";
            wire_extents.push_back(extent);
        } else if (kind == "parity") {
            const auto bytes = regenerate_parity(new_archive, new_metadata, extent);
            if (sha256(bytes) != hash) throw std::runtime_error("source parity receipt mismatch");
            extent["source"] = "regenerate";
            wire_extents.push_back(extent);
        } else {
            const auto bytes = raw_extent(new_archive, extent);
            if (sha256(bytes) != hash) throw std::runtime_error("source payload receipt mismatch");
            // Undo only the exact native zstd-19 encoding. The outer frame can
            // then exploit redundancy across missing chunks, unlike a bundle
            // of independently compressed frames. Noncanonical bytes stay opaque.
            bool transcoded = false;
            if (kind == "chunk" && transcodable.contains(hash)) {
                const auto decoded_size = halo::zstd::frame_content_size(bytes);
                const auto remaining_source_bytes = archive_size - offset - size;
                if (decoded_size <= kFrameLimit - payload.size() &&
                    remaining_source_bytes <= kFrameLimit - payload.size() - decoded_size &&
                    halo::zstd::frame_compressed_size(bytes) == bytes.size()) {
                    std::size_t pos = 0;
                    const auto decoded = decompress_frame(bytes, pos, decoded_size, bytes.size());
                    if (compress_frame(decoded) == bytes) {
                        extent["wire_codec"] = "recompress-halo-zstd19";
                        append(extent, decoded);
                        transcoded = true;
                    }
                }
            }
            if (!transcoded) append(extent, bytes);
        }
        cursor = offset + size;
    }
    if (cursor < metadata_offset) literal(cursor, metadata_offset - cursor);
    if (archive_size < metadata_offset + halo::kHaloFooterSize) throw std::runtime_error("invalid source metadata range");
    const auto original_metadata = read_at(new_archive, metadata_offset, archive_size - metadata_offset - halo::kHaloFooterSize);
    const auto metadata_codec = halo::metadata_encoding(original_metadata);
    const bool canonical_metadata = halo::encode_metadata(new_metadata, metadata_codec) == original_metadata;
    if (!canonical_metadata) literal(metadata_offset, original_metadata.size());
    const halo::json patch = {
        {"magic", "HSY1"}, {"version", 3}, {"key_kind", "stored-payload-sha256"},
        {"recompression_halo_zstd_version", halo::zstd::encoder_version},
        {"new_archive_bytes", archive_size}, {"new_archive_sha256", file_sha256(new_archive)},
        {"new_header", halo::base64_encode(read_at(new_archive, 0, halo::kHaloHeaderSize))},
        {"new_footer", halo::base64_encode(read_at(new_archive, archive_size - halo::kHaloFooterSize, halo::kHaloFooterSize))},
        {"new_metadata", new_metadata}, {"new_metadata_offset", metadata_offset}, {"canonical_metadata", canonical_metadata},
        {"metadata_codec", metadata_codec},
        {"iblt", {{"hash_functions", 3}, {"cell_count", cells_count}, {"cell_bytes", 48}, {"table_bytes", cells_count * 48}, {"wire_bytes", 0}, {"peeled", !fallback}}},
        {"fallback", fallback ? "full-sorted-list" : "none"},
        {"diff", {{"positive", missing}, {"negative", extra}, {"crc32", diff_crc32(missing, extra)}}},
        {"extents", wire_extents}
    };
    std::vector<std::uint8_t> bitmap((old_hashes.size() + 7) / 8);
    std::size_t selected = 0;
    std::size_t index = old_hashes.size();
    for (auto it = old_hashes.rbegin(); it != old_hashes.rend(); ++it) {
        --index;
        if (selected < 4096 && new_hashes.contains(*it)) {
            bitmap[index / 8] |= static_cast<std::uint8_t>(1U << (index % 8));
            ++selected;
        }
    }
    if (selected == 0) bitmap.clear();
    const auto dictionary = bitmap.empty() ? hash_dictionary(old_hashes) :
        shared_dictionary(new_archive, new_metadata, old_hashes, bitmap);
    write_hsy1(patch_path, kPatchMagic, patch, payload, dictionary, bitmap);
    std::cout << patch.dump(2) << "\n";
}

void apply_patch(const fs::path& old_archive, const fs::path& patch_path, const fs::path& out_archive) {
    const auto [old_metadata, old_metadata_offset] = halo::read_footer_metadata(old_archive);
    (void)old_metadata_offset;
    const auto old_hashes = payload_hash_set(old_metadata);
    const auto blob = read_hsy1(patch_path, kPatchMagic, &old_archive, &old_metadata);
    const auto& patch = blob.metadata;
    if (patch.at("key_kind") != "stored-payload-sha256") throw std::runtime_error("invalid HSY1 key kind");
    const auto& new_metadata = patch.at("new_metadata");
    const auto new_hashes = payload_hash_set(new_metadata);
    const auto positive = sorted_difference(new_hashes, old_hashes);
    const auto negative = sorted_difference(old_hashes, new_hashes);
    const auto crc = diff_crc32(positive, negative);
    if (positive != patch.at("diff").at("positive").get<std::vector<std::string>>() ||
        negative != patch.at("diff").at("negative").get<std::vector<std::string>>() ||
        crc != patch.at("diff").at("crc32").get<std::uint32_t>()) throw std::runtime_error("HSY1 diff receipt mismatch");
    std::map<std::string, halo::json> old_payloads;
    for (const auto& chunk : old_metadata.at("chunks")) old_payloads.emplace(chunk.at("payload_sha256").get<std::string>(), chunk);
    const auto metadata_offset = patch.at("new_metadata_offset").get<std::uint64_t>();
    const auto archive_size = patch.at("new_archive_bytes").get<std::uint64_t>();
    if (metadata_offset < halo::kHaloHeaderSize || archive_size < halo::kHaloFooterSize ||
        metadata_offset > archive_size - halo::kHaloFooterSize) throw std::runtime_error("invalid HSY1 target size");
    const auto header = halo::base64_decode(patch.at("new_header").get<std::string>());
    const auto footer = halo::base64_decode(patch.at("new_footer").get<std::string>());
    if (header.size() != halo::kHaloHeaderSize || footer.size() != halo::kHaloFooterSize ||
        halo::decode_header(header).block_map_offset != metadata_offset) throw std::runtime_error("invalid HSY1 target header");
    const auto same_path = [](const fs::path& a, const fs::path& b) {
        std::error_code ec;
        return fs::equivalent(a, b, ec) || fs::weakly_canonical(a) == fs::weakly_canonical(b);
    };
    if (same_path(old_archive, patch_path) || same_path(out_archive, old_archive) || same_path(out_archive, patch_path)) {
        throw std::runtime_error("HSY1 input and output paths must differ");
    }
    if (!out_archive.parent_path().empty()) fs::create_directories(out_archive.parent_path());
    auto pattern = out_archive.string() + ".tmp-XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = ::mkstemp(name.data());
    if (fd < 0) throw std::runtime_error("cannot create exclusive HSY1 temporary file");
    const fs::path tmp(name.data());
    try {
        const auto close_file = [](std::FILE* stream) { std::fclose(stream); };
        std::unique_ptr<std::FILE, decltype(close_file)> out(::fdopen(fd, "wb"), close_file);
        if (!out) {
            ::close(fd);
            throw std::runtime_error("cannot open HSY1 temporary stream");
        }
        const auto write = [&](const std::vector<std::uint8_t>& bytes) {
            if (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), out.get()) != bytes.size()) {
                throw std::runtime_error("cannot write HSY1 target extent");
            }
        };
        write(header);
        std::uint64_t cursor = header.size();
        std::size_t payload_cursor = 0;
        const bool canonical_metadata = patch.at("canonical_metadata").get<bool>();
        const auto extent_end = canonical_metadata ? metadata_offset : archive_size - halo::kHaloFooterSize;
        for (const auto& extent : patch.at("extents")) {
            const auto offset = extent.at("offset").get<std::uint64_t>();
            const auto size = extent.at("stored_size").get<std::uint64_t>();
            if (offset != cursor || offset > extent_end || size > extent_end - offset) throw std::runtime_error("invalid HSY1 target extent coverage");
            std::vector<std::uint8_t> bytes;
            const auto source = extent.value("source", std::string("patch"));
            if (source == "old") {
                const auto it = old_payloads.find(extent.at("payload_sha256").get<std::string>());
                if (extent.at("kind") != "chunk" || it == old_payloads.end()) throw std::runtime_error("HSY1 missing old payload");
                bytes = raw_extent(old_archive, it->second);
            } else if (source == "regenerate") {
                if (extent.at("kind") != "parity") throw std::runtime_error("invalid HSY1 regeneration kind");
                if (std::fflush(out.get()) != 0) throw std::runtime_error("cannot flush HSY1 target");
                bytes = regenerate_parity(tmp, new_metadata, extent);
            } else if (source == "patch") {
                const auto off = extent.at("blob_offset").get<std::uint64_t>();
                const auto wire_size = extent.at("wire_size").get<std::uint64_t>();
                if (off != payload_cursor || off > blob.payload.size() || wire_size > blob.payload.size() - off) throw std::runtime_error("invalid HSY1 patch extent");
                bytes.assign(blob.payload.begin() + static_cast<std::ptrdiff_t>(off), blob.payload.begin() + static_cast<std::ptrdiff_t>(off + wire_size));
                payload_cursor += static_cast<std::size_t>(wire_size);
                const auto codec = extent.value("wire_codec", std::string("opaque"));
                if (codec == "recompress-zstd19") {
                    throw std::runtime_error("HSY1 extent at offset " + std::to_string(offset) +
                        " was produced by a libzstd-pinned encoder that HALO no longer links; regenerate the patch from source using halo sync summary / halo sync patch (halo_sync_cli estimate / diff)");
                } else if (codec == "recompress-halo-zstd19") {
                    if (patch.at("version") != 3 ||
                        patch.at("recompression_halo_zstd_version").get<unsigned int>() != halo::zstd::encoder_version ||
                        extent.at("kind") != "chunk") throw std::runtime_error("HSY1 native Zstandard recompression version mismatch");
                    bytes = compress_frame(bytes);
                } else if (codec != "opaque") throw std::runtime_error("unknown HSY1 wire codec");
            } else throw std::runtime_error("unknown HSY1 extent source");
            if (bytes.size() != size || sha256(bytes) != extent.at("payload_sha256").get<std::string>()) throw std::runtime_error("HSY1 payload receipt mismatch");
            write(bytes);
            cursor += size;
        }
        if (cursor != extent_end || payload_cursor != blob.payload.size()) throw std::runtime_error("incomplete HSY1 target coverage");
        if (canonical_metadata) {
            const auto encoded = halo::encode_metadata(new_metadata, patch.at("metadata_codec").get<std::string>());
            if (encoded.size() != archive_size - halo::kHaloFooterSize - metadata_offset) throw std::runtime_error("HSY1 metadata size mismatch");
            write(encoded);
        }
        write(footer);
        if (std::fclose(out.release()) != 0 || fs::file_size(tmp) != archive_size || file_sha256(tmp) != patch.at("new_archive_sha256").get<std::string>()) throw std::runtime_error("HSY1 archive receipt mismatch");
        const auto [actual_metadata, actual_offset] = halo::read_footer_metadata(tmp);
        if (actual_offset != metadata_offset || actual_metadata != new_metadata) throw std::runtime_error("HSY1 reconstructed metadata mismatch");
        fs::rename(tmp, out_archive);
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw;
    }
    std::cout << halo::json({{"applied", out_archive.string()}, {"bytes", archive_size}, {"diff_crc32", crc},
                             {"archive_sha256", patch.at("new_archive_sha256")}}).dump(2) << "\n";
}

}  // namespace halo::sync
