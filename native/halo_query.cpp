#include "halo_query.hpp"

#include "halo_core.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace halo::query {
namespace {

std::map<std::string, std::map<std::string, int>> terms_index(const halo::json& metadata) {
    std::map<std::string, std::map<std::string, int>> out;
    const auto terms = metadata.value("trailing_index", halo::json::object()).value("terms", halo::json::object());
    if (!terms.is_object()) return out;
    for (const auto& [term, postings] : terms.items()) {
        if (!postings.is_object()) continue;
        for (const auto& [path, count] : postings.items()) out[term][path] = count.get<int>();
    }
    return out;
}

halo::json search_postings(
    const halo::json& metadata,
    const std::string& query,
    std::size_t limit,
    const std::map<std::string, std::map<std::string, int>>& postings
) {
    const auto terms = halo::query_terms(query);
    const auto scores = halo::score_postings(postings, terms);
    std::map<std::string, halo::json> files_by_path;
    for (const auto& entry : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        files_by_path[entry.value("path", "")] = entry;
    }
    std::vector<std::pair<std::string, int>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
        if (left.second != right.second) return left.second > right.second;
        return left.first < right.first;
    });
    halo::json results = halo::json::array();
    for (std::size_t i = 0; i < ranked.size() && i < limit; ++i) {
        const auto& [path, score] = ranked[i];
        halo::json matched = halo::json::array();
        for (const auto& term : terms) {
            const auto term_postings = postings.find(term);
            if (term_postings != postings.end() && term_postings->second.count(path) != 0) matched.push_back(term);
        }
        const auto file = files_by_path.count(path) != 0 ? files_by_path[path] : halo::json::object();
        results.push_back({
            {"path", path},
            {"score", score},
            {"size", file.contains("size") ? file["size"] : halo::json(nullptr)},
            {"sha256", file.contains("sha256") ? file["sha256"] : halo::json(nullptr)},
            {"matched_terms", matched},
        });
    }
    return results;
}

halo::json search_metadata(const halo::json& metadata, const std::string& query, std::size_t limit) {
    return search_postings(metadata, query, limit, terms_index(metadata));
}

const halo::json* hrr_section_ref(const halo::json& trailing_index) {
    const auto found = trailing_index.find("hrr_section");
    if (found == trailing_index.end() || found->is_null() || !found->is_object()) return nullptr;
    return &*found;
}

const halo::json* manifest_section_ref(const halo::json& metadata) {
    const auto manifest = metadata.find("manifest");
    if (manifest == metadata.end() || !manifest->is_object()) return nullptr;
    const auto found = manifest->find("files_section");
    if (found == manifest->end() || found->is_null() || !found->is_object()) return nullptr;
    return &*found;
}

std::map<std::uint32_t, int> score_doc_postings(const halo::HidxPostings& postings, const std::vector<std::string>& terms) {
    std::map<std::uint32_t, int> scores;
    for (const auto& term : terms) {
        const auto found = postings.find(term);
        if (found == postings.end()) continue;
        for (const auto& [doc_id, count] : found->second) scores[doc_id] += count;
    }
    return scores;
}

halo::json search_hidx_postings(
    const fs::path& archive,
    const halo::json& metadata,
    const std::string& query,
    std::size_t limit,
    const halo::HidxPostings& postings,
    halo::SectionReadStats* manifest_stats = nullptr
) {
    const auto terms = halo::query_terms(query);
    auto scores = score_doc_postings(postings, terms);
    std::vector<std::pair<std::uint32_t, int>> ranked(scores.begin(), scores.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
        if (left.second != right.second) return left.second > right.second;
        return left.first < right.first;
    });
    if (ranked.size() > limit) ranked.resize(limit);

    std::vector<std::uint32_t> doc_ids;
    doc_ids.reserve(ranked.size());
    for (const auto& [doc_id, _score] : ranked) doc_ids.push_back(doc_id);

    std::map<std::uint32_t, halo::ManifestEntry> entries;
    if (const auto* section = manifest_section_ref(metadata)) {
        entries = halo::manifest1_lookup(archive, *section, doc_ids, manifest_stats);
    } else {
        const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
        for (const auto doc_id : doc_ids) {
            if (doc_id >= files.size()) continue;
            entries[doc_id] = {doc_id, files[doc_id].value("path", std::string()), files[doc_id].value("size", 0ULL), files[doc_id].value("sha256", std::string())};
        }
    }

    halo::json results = halo::json::array();
    for (const auto& [doc_id, score] : ranked) {
        const auto entry = entries.find(doc_id);
        if (entry == entries.end()) continue;
        halo::json matched = halo::json::array();
        for (const auto& term : terms) {
            const auto term_postings = postings.find(term);
            if (term_postings != postings.end() && term_postings->second.count(doc_id) != 0) matched.push_back(term);
        }
        results.push_back({
            {"path", entry->second.path},
            {"score", score},
            {"size", entry->second.size},
            {"sha256", entry->second.sha256.empty() ? halo::json(nullptr) : halo::json(entry->second.sha256)},
            {"matched_terms", matched},
        });
    }
    return results;
}


std::string bytes_to_hex(const std::vector<std::uint8_t>& bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const auto byte : bytes) {
        out.push_back(digits[(byte >> 4) & 0x0f]);
        out.push_back(digits[byte & 0x0f]);
    }
    return out;
}

halo::json hrr_index_json(const halo::json& metadata, const halo::Hrr1Section& section) {
    halo::json chunks = halo::json::object();
    const auto chunk_order = metadata.value("chunk_order", halo::json::array());
    for (const auto& entry : section.chunk_entries) {
        if (entry.id >= chunk_order.size() || !chunk_order[entry.id].is_string()) continue;
        chunks[chunk_order[entry.id].get<std::string>()] = bytes_to_hex(entry.vector);
    }

    return {
        {"kind", "bipolar-hrr-routing-native-sha256"},
        {"dimensions", section.dimensions},
        {"chunks", chunks},
    };
}

halo::json search_hrr_section(
    const fs::path& archive,
    const halo::json& metadata,
    const halo::Hrr1Section& section,
    const std::string& query,
    std::size_t limit,
    halo::SectionReadStats* manifest_stats = nullptr
) {
    if (limit == 0) return halo::json::array();
    const auto hrr_index = hrr_index_json(metadata, section);
    const auto manifest = metadata.find("manifest");
    const bool inline_files = manifest != metadata.end() && manifest->is_object() &&
        manifest->contains("files") && manifest->at("files").is_array();
    if (!inline_files) {
        if (const auto* files_section = manifest_section_ref(metadata)) {
            const auto query_vector = halo::hrr_embed_text(query);
            std::map<std::string, double> chunk_scores;
            for (const auto& [hash, vector] : hrr_index.at("chunks").items()) {
                chunk_scores[hash] = halo::hrr_similarity(query_vector, vector.get<std::string>());
            }
            return halo::manifest1_hrr_search(archive, *files_section, chunk_scores, limit, manifest_stats);
        }
    }
    auto copy = metadata;
    copy["trailing_index"]["hrr"] = hrr_index;
    return halo::hrr_search(copy, query, limit);
}

}  // namespace

halo::json read_metadata(const fs::path& archive) {
    auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
    metadata["_metadata_offset"] = metadata_offset;
    return metadata;
}

halo::json metadata_with_trailing_index(const fs::path& archive, halo::json metadata) {
    const auto trailing_index = metadata.value("trailing_index", halo::json::object());
    if (trailing_index.contains("terms") || !trailing_index.contains("section")) return metadata;
    const auto section = trailing_index.value("section", halo::json::object());
    auto hydrated = halo::read_section_json(archive, section);
    metadata["trailing_index"] = hydrated;
    metadata["_trailing_index_section_bytes"] = section.value("stored_size", 0ULL);
    metadata["_trailing_index_section_offset"] = section.value("offset", 0ULL);
    return metadata;
}

halo::json metadata_with_manifest_files(const fs::path& archive, halo::json metadata, halo::SectionReadStats* stats) {
    auto manifest = metadata.value("manifest", halo::json::object());
    if (!manifest.contains("files") || !manifest["files"].is_array()) {
        const auto section = manifest.value("files_section", halo::json::object());
        if (section.is_object() && !section.empty()) {
            manifest["files"] = halo::manifest1_read_all(archive, section, stats);
            metadata["manifest"] = manifest;
        }
    }
    return metadata;
}

halo::json list_archive(const halo::json& metadata) {
    halo::json files = halo::json::array();
    std::uint64_t total = 0;
    for (const auto& entry : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        halo::json row = {
            {"path", entry.value("path", "")},
            {"size", entry.value("size", 0ULL)},
            {"sha256", entry.contains("sha256") ? entry["sha256"] : halo::json(nullptr)},
            {"fidelity", entry.value("fidelity", "")},
            {"modality", entry.contains("modality") ? entry["modality"] : halo::json(nullptr)},
            {"media_ladder", entry.contains("media_ladder") ? entry["media_ladder"] : halo::json(nullptr)},
        };
        total += row.value("size", 0ULL);
        files.push_back(row);
    }
    return {
        {"files", files},
        {"totals", {{"files", files.size()}, {"bytes", total}}},
        {"profiles", metadata.value("profiles", halo::json::array())},
    };
}

halo::json contract_archive(const fs::path& archive, const halo::json& metadata) {
    return {
        {"archive", archive.string()},
        {"profiles", metadata.value("profiles", halo::json::array())},
        {"contract", metadata.value("contract", halo::json::object())},
        {"verification", metadata.value("contract", halo::json::object()).value("verification", halo::json::object())},
        {"generative_layers", metadata.value("contract", halo::json::object()).contains("generative_layers") ? metadata.value("contract", halo::json::object())["generative_layers"] : halo::json(nullptr)},
        {"media_previews", metadata.value("contract", halo::json::object()).contains("media_previews") ? metadata.value("contract", halo::json::object())["media_previews"] : halo::json(nullptr)},
        {"encryption", metadata.value("contract", halo::json::object()).contains("encryption") ? metadata.value("contract", halo::json::object())["encryption"] : halo::json(nullptr)},
    };
}

halo::json context_archive(const fs::path& archive, const halo::json& metadata) {
    const auto context = metadata.value("cross_modal_context", halo::json::object());
    return {
        {"archive", archive.string()},
        {"enabled", context.value("enabled", false)},
        {"kind", context.contains("kind") ? context["kind"] : halo::json(nullptr)},
        {"sha256", context.contains("sha256") ? context["sha256"] : halo::json(nullptr)},
        {"text_file_count", context.value("text_file_count", 0)},
        {"media_caption_count", context.value("media_caption_count", 0)},
        {"encrypted", context.value("encrypted", false)},
        {"text", context.value("enabled", false) ? context.value("preview", std::string()) : std::string()},
    };
}

halo::json models_archive(const halo::json& metadata) {
    const auto model = metadata.value("model", halo::json::object());
    return halo::archive_model_status(model.value("hash", std::string()));
}

bool has_seekable_index(const halo::json& metadata) {
    const auto trailing_index = metadata.value("trailing_index", halo::json::object());
    return trailing_index.contains("postings_section") && trailing_index["postings_section"].is_object();
}

halo::json search_archive(const fs::path& archive, const halo::json& metadata, const std::string& query, const QueryOptions& options) {
    if (has_seekable_index(metadata)) {
        const auto trailing_index = metadata.value("trailing_index", halo::json::object());
        if (options.hrr_requested) {
            const auto* hrr_section = hrr_section_ref(trailing_index);
            if (hrr_section == nullptr) return halo::json::array();
            return search_hrr_section(archive, metadata, halo::read_hrr1_section(archive, *hrr_section), query, options.limit);
        }
        const auto postings = halo::hidx_lookup(archive, trailing_index["postings_section"], halo::query_terms(query));
        return search_hidx_postings(archive, metadata, query, options.limit, postings);
    }
    const auto indexed_metadata = metadata_with_trailing_index(archive, metadata);
    if (options.hrr_requested) return halo::hrr_search(indexed_metadata, query, options.limit);
    return search_metadata(indexed_metadata, query, options.limit);
}

halo::json query_archive(const fs::path& archive, const halo::json& raw_metadata, const std::string& query, const QueryOptions& options) {
    const auto metadata = has_seekable_index(raw_metadata) ? raw_metadata : metadata_with_trailing_index(archive, raw_metadata);
    const auto archive_size = fs::file_size(archive);
    const auto metadata_offset = metadata.value("_metadata_offset", archive_size);
    const auto metadata_tail_bytes = archive_size > metadata_offset ? archive_size - metadata_offset : 0;
    const auto trailing_index = metadata.value("trailing_index", halo::json::object());

    if (has_seekable_index(metadata)) {
        halo::SectionReadStats postings_stats;
        const auto terms = halo::query_terms(query);
        const auto postings = halo::hidx_lookup(archive, trailing_index["postings_section"], terms, &postings_stats);
        halo::SectionReadStats manifest_stats;
        const auto hrr_section = hrr_section_ref(trailing_index);
        const auto should_read_hrr = (options.hrr_requested || options.include_hrr) && hrr_section != nullptr;
        halo::SectionReadStats hrr_stats;
        halo::json hrr_results = halo::json::array();
        halo::json hrr_dimensions = halo::json(nullptr);
        if (should_read_hrr) {
            const auto hrr = halo::read_hrr1_section(archive, *hrr_section, &hrr_stats);
            hrr_dimensions = hrr.dimensions;
            hrr_results = search_hrr_section(archive, metadata, hrr, query, options.limit, &manifest_stats);
        }

        const auto results = search_hidx_postings(archive, metadata, query, options.limit, postings, &manifest_stats);
        const auto bytes_consulted = metadata_tail_bytes + postings_stats.bytes_read + manifest_stats.bytes_read + hrr_stats.bytes_read;
        auto response = halo::json{
            {"archive", archive.string()},
            {"query", query},
            {"extraction_required", false},
            {"bytes_consulted", {
                {"archive_size", archive_size},
                {"trailing_metadata_and_footer", metadata_tail_bytes},
                {"postings_index", postings_stats.bytes_read},
                {"manifest", manifest_stats.bytes_read},
                {"hrr_index", hrr_stats.bytes_read},
                {"total", bytes_consulted},
                {"ratio", archive_size == 0 ? 0.0 : static_cast<double>(bytes_consulted) / static_cast<double>(archive_size)},
            }},
            {"contract", metadata.value("contract", halo::json::object())},
            {"integrity", {
                {"merkle_root", metadata.value("integrity", halo::json::object()).contains("merkle_root") ? metadata.value("integrity", halo::json::object())["merkle_root"] : halo::json(nullptr)},
                {"model_hash", metadata.value("model", halo::json::object()).contains("hash") ? metadata.value("model", halo::json::object())["hash"] : halo::json(nullptr)},
                {"llm", metadata.value("model", halo::json::object()).value("llm", halo::json::object())},
                {"encrypted", metadata.value("encryption", halo::json::object()).value("enabled", false)},
                {"signature_count", metadata.value("integrity", halo::json::object()).value("signatures", halo::json::array()).size()},
            }},
            {"indexes", {
                {"kind", trailing_index.contains("kind") ? trailing_index["kind"] : halo::json(nullptr)},
                {"terms", postings_stats.term_count},
                {"hrr_enabled", hrr_section != nullptr},
                {"hrr_requested", options.hrr_requested},
                {"hrr_included", should_read_hrr},
                {"hrr_dimensions", hrr_dimensions},
            }},
            {"matched_terms", terms},
            {"results", results},
        };
        if (should_read_hrr) response["hrr_results"] = hrr_results;
        return response;
    }

    const auto index_section_bytes = metadata.value("_trailing_index_section_bytes", 0ULL);
    const auto bytes_consulted = metadata_tail_bytes + index_section_bytes;
    const auto hrr_index = trailing_index.value("hrr", halo::json::object());
    auto response = halo::json{
        {"archive", archive.string()},
        {"query", query},
        {"extraction_required", false},
        {"bytes_consulted", {
            {"archive_size", archive_size},
            {"trailing_metadata_and_footer", metadata_tail_bytes},
            {"index_section", index_section_bytes},
            {"total", bytes_consulted},
            {"ratio", archive_size == 0 ? 0.0 : static_cast<double>(bytes_consulted) / static_cast<double>(archive_size)},
        }},
        {"contract", metadata.value("contract", halo::json::object())},
        {"integrity", {
            {"merkle_root", metadata.value("integrity", halo::json::object()).contains("merkle_root") ? metadata.value("integrity", halo::json::object())["merkle_root"] : halo::json(nullptr)},
            {"model_hash", metadata.value("model", halo::json::object()).contains("hash") ? metadata.value("model", halo::json::object())["hash"] : halo::json(nullptr)},
            {"llm", metadata.value("model", halo::json::object()).value("llm", halo::json::object())},
            {"encrypted", metadata.value("encryption", halo::json::object()).value("enabled", false)},
            {"signature_count", metadata.value("integrity", halo::json::object()).value("signatures", halo::json::array()).size()},
        }},
        {"indexes", {
            {"kind", trailing_index.contains("kind") ? trailing_index["kind"] : halo::json(nullptr)},
            {"terms", trailing_index.value("terms", halo::json::object()).size()},
            {"hrr_enabled", hrr_index.value("chunks", halo::json::object()).size() != 0},
            {"hrr_requested", options.hrr_requested},
            {"hrr_included", options.include_hrr},
            {"hrr_dimensions", hrr_index.contains("dimensions") ? hrr_index["dimensions"] : halo::json(nullptr)},
        }},
        {"matched_terms", halo::query_terms(query)},
        {"results", search_metadata(metadata, query, options.limit)},
    };
    if (options.include_hrr) response["hrr_results"] = halo::hrr_search(metadata, query, options.limit);
    return response;
}

}  // namespace halo::query
