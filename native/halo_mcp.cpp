#include "halo_mcp.hpp"

#include "halo_core.hpp"
#include "halo_mover.hpp"
#include "halo_query.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include "halo_crypto.hpp"
#include <map>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;

namespace halo::mcp {
namespace {

constexpr std::string_view kResourcePrefix = "halo:///";
constexpr const char* kSupportedVersions[] = {"2025-06-18", "2025-03-26", "2024-11-05"};
constexpr std::size_t kResourcePage = 500;
constexpr std::size_t kMaxBase64Bytes = 1 << 20;
constexpr std::size_t kMaxRegexLine = 16 * 1024;
constexpr std::size_t kMaxReportedLine = 400;

// Tool argument / lookup failures: reported to the model as isError results, not protocol errors.
struct ToolError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RpcError : std::runtime_error {
    int code;
    RpcError(int rpc_code, const std::string& message) : std::runtime_error(message), code(rpc_code) {}
};

std::string serialize(const json& value, int indent = -1) {
    return value.dump(indent, ' ', false, json::error_handler_t::replace);
}

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// `*` and `?` stay within one path segment; `**` crosses segments; `**/` also matches zero segments.
bool glob_match(std::string_view pattern, std::string_view text) {
    if (pattern.empty()) return text.empty();
    if (pattern.substr(0, 2) == "**") {
        auto rest = pattern.substr(2);
        if (!rest.empty() && rest.front() == '/' && glob_match(rest.substr(1), text)) return true;
        for (std::size_t i = 0; i <= text.size(); ++i) {
            if (glob_match(rest, text.substr(i))) return true;
        }
        return false;
    }
    if (pattern.front() == '*') {
        for (std::size_t i = 0; i <= text.size(); ++i) {
            if (glob_match(pattern.substr(1), text.substr(i))) return true;
            if (i < text.size() && text[i] == '/') break;
        }
        return false;
    }
    if (text.empty()) return false;
    const bool head = pattern.front() == '?' ? text.front() != '/' : pattern.front() == text.front();
    return head && glob_match(pattern.substr(1), text.substr(1));
}

std::string percent_encode(std::string_view path) {
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : path) {
        if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(digits[c >> 4]);
            out.push_back(digits[c & 0x0f]);
        }
    }
    return out;
}

std::string percent_decode(std::string_view text) {
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()) {
            const int high = hex(text[i + 1]);
            const int low = hex(text[i + 2]);
            if (high >= 0 && low >= 0) {
                out.push_back(static_cast<char>(high * 16 + low));
                i += 2;
                continue;
            }
        }
        out.push_back(text[i]);
    }
    return out;
}

std::string mime_type(const std::string& path) {
    static const std::map<std::string, std::string> types = {
        {".md", "text/markdown"}, {".txt", "text/plain"}, {".json", "application/json"},
        {".jsonl", "application/jsonl"}, {".csv", "text/csv"}, {".html", "text/html"},
        {".css", "text/css"}, {".js", "text/javascript"}, {".ts", "text/x-typescript"},
        {".py", "text/x-python"}, {".c", "text/x-c"}, {".h", "text/x-c"},
        {".cpp", "text/x-c++"}, {".hpp", "text/x-c++"}, {".cc", "text/x-c++"},
        {".rs", "text/x-rust"}, {".go", "text/x-go"}, {".sh", "text/x-shellscript"},
        {".yaml", "application/yaml"}, {".yml", "application/yaml"}, {".toml", "application/toml"},
        {".tex", "text/x-tex"}, {".xml", "application/xml"}, {".svg", "image/svg+xml"},
        {".png", "image/png"}, {".jpg", "image/jpeg"}, {".jpeg", "image/jpeg"},
        {".webp", "image/webp"}, {".gif", "image/gif"}, {".pdf", "application/pdf"},
    };
    const auto found = types.find(lower(fs::path(path).extension().string()));
    return found == types.end() ? "application/octet-stream" : found->second;
}

std::vector<std::string_view> split_lines(std::string_view text, bool keep_endings = false) {
    std::vector<std::string_view> lines;
    std::size_t start = 0;
    while (start < text.size()) {
        auto end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        auto line = text.substr(start, end - start + (keep_endings && end < text.size() ? 1 : 0));
        if (!keep_endings && !line.empty() && line.back() == '\r') line.remove_suffix(1);
        lines.push_back(line);
        start = end + 1;
    }
    return lines;
}

// Metadata keys may be absent, null, or non-objects depending on writer version.
const json& object_at(const json& parent, const char* key) {
    static const json empty = json::object();
    if (!parent.is_object()) return empty;
    const auto found = parent.find(key);
    return found != parent.end() && found->is_object() ? *found : empty;
}

const json& require_object_args(const json& args) {
    if (!args.is_object()) throw ToolError("arguments must be an object");
    return args;
}

std::optional<std::string> opt_string(const json& args, const char* key) {
    const auto found = args.find(key);
    if (found == args.end() || found->is_null()) return std::nullopt;
    if (!found->is_string()) throw ToolError(std::string(key) + " must be a string");
    return found->get<std::string>();
}

std::string req_string(const json& args, const char* key) {
    auto value = opt_string(args, key);
    if (!value || value->empty()) throw ToolError(std::string(key) + " is required");
    return *value;
}

std::uint64_t opt_uint(const json& args, const char* key, std::uint64_t fallback, std::uint64_t minimum, std::uint64_t maximum) {
    const auto found = args.find(key);
    if (found == args.end() || found->is_null()) return fallback;
    if (!found->is_number_integer() || found->get<std::int64_t>() < 0) throw ToolError(std::string(key) + " must be a non-negative integer");
    const auto value = found->get<std::uint64_t>();
    if (value < minimum || value > maximum) {
        throw ToolError(std::string(key) + " must be between " + std::to_string(minimum) + " and " + std::to_string(maximum));
    }
    return value;
}

bool opt_bool(const json& args, const char* key, bool fallback) {
    const auto found = args.find(key);
    if (found == args.end() || found->is_null()) return fallback;
    if (!found->is_boolean()) throw ToolError(std::string(key) + " must be a boolean");
    return found->get<bool>();
}

json schema(json properties, json required = json::array()) {
    return {{"type", "object"}, {"properties", std::move(properties)}, {"required", std::move(required)}, {"additionalProperties", false}};
}

json tool_definitions(bool semantic, bool hybrid, bool substr_index, bool bio_query) {
    const json read_only = {{"readOnlyHint", true}, {"destructiveHint", false}, {"idempotentHint", true}, {"openWorldHint", false}};
    const json filter_props = {
        {"glob", {{"type", "string"}, {"description", "Path glob: * and ? stay in one segment, ** crosses segments (e.g. \"src/**/*.py\")."}}},
        {"prefix", {{"type", "string"}, {"description", "Only paths starting with this prefix."}}},
    };
    json list_props = filter_props;
    list_props["offset"] = {{"type", "integer"}, {"minimum", 0}, {"default", 0}};
    list_props["limit"] = {{"type", "integer"}, {"minimum", 1}, {"maximum", 5000}, {"default", 200}};
    json grep_props = filter_props;
    grep_props["pattern"] = {{"type", "string"}, {"description", "ECMAScript regex, or a literal string when literal=true."}};
    grep_props["literal"] = {{"type", "boolean"}, {"default", false}};
    grep_props["ignore_case"] = {{"type", "boolean"}, {"default", false}};
    grep_props["max_matches"] = {{"type", "integer"}, {"minimum", 1}, {"maximum", 5000}, {"default", 100}};

    json tools = json::array({
        {
            {"name", "archive_info"},
            {"title", "Archive overview"},
            {"description", "Start here. Summarizes the mounted .halo archive: file count, raw vs stored size, codec lanes, "
                            "available indexes (lexical/semantic), parity, encryption, signatures, model pin, Merkle root, and "
                            "the archive's packed context preview when present. max_decode_bytes is null when unlimited; "
                            "bytes_decoded charges uncached physical units against the session budget."},
            {"inputSchema", schema(json::object())},
            {"annotations", read_only},
        },
        {
            {"name", "list_files"},
            {"title", "List files"},
            {"description", "List archived files (path, size, sha256, modality, decode_unit) without decoding payloads. "
                            "decode_unit reports codec (mixed for multiple codecs), unit_raw_bytes including solid groups/donors, "
                            "and shared_with_files (other files sharing those units). Filter with glob/prefix; paginate with offset/limit."},
            {"inputSchema", schema(list_props)},
            {"annotations", read_only},
        },
        {
            {"name", "read_file"},
            {"title", "Read a file"},
            {"description", "Decode one file byte-exactly (hash-checked) and return it. Text is returned by line window "
                            "(start_line/max_lines, capped by max_bytes); responses say when they are truncated and where to continue. "
                            "Text receipts include decode_unit, span_sha256 of the exact returned bytes, and citation_uri "
                            "(halo:///<encoded-path>#L<a>-L<b>, accepted by resources/read). Line endings are preserved; "
                            "a line larger than max_bytes requires a higher limit or base64. Binary/non-UTF-8 files return "
                            "metadata, or a base64 byte range with encoding=\"base64\". Uncached units respect HALO_MCP_MAX_DECODE_BYTES."},
            {"inputSchema", schema({
                {"path", {{"type", "string"}, {"description", "Archive path exactly as shown by list_files."}}},
                {"start_line", {{"type", "integer"}, {"minimum", 1}, {"default", 1}}},
                {"max_lines", {{"type", "integer"}, {"minimum", 1}, {"maximum", 100000}, {"default", 2000}}},
                {"max_bytes", {{"type", "integer"}, {"minimum", 1024}, {"maximum", 4194304}, {"default", 131072}}},
                {"encoding", {{"type", "string"}, {"enum", {"text", "base64"}}, {"default", "text"}}},
                {"byte_offset", {{"type", "integer"}, {"minimum", 0}, {"default", 0}, {"description", "base64 mode only."}}},
                {"byte_length", {{"type", "integer"}, {"minimum", 1}, {"maximum", kMaxBase64Bytes}, {"default", 65536}, {"description", "base64 mode only."}}},
            }, {"path"})},
            {"annotations", read_only},
        },
        {
            {"name", "search"},
            {"title", "Search the archive"},
            {"description", "Rank files for a query. Uses the archive's in-place index when present (reads a small fraction of the "
                            "archive; semantic=true adds HRR similarity hits). Without an index, or when the index has no hits, falls "
                            "back to scanning decoded text. The response states which mode answered."},
            {"inputSchema", schema({
                {"query", {{"type", "string"}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 200}, {"default", 10}}},
                {"semantic", {{"type", "boolean"}, {"default", false}}},
            }, {"query"})},
            {"annotations", read_only},
        },
        {
            {"name", "grep"},
            {"title", "Grep file contents"},
            {"description", "Line-level pattern search over decoded text files. Returns path, 1-based line number and line text."},
            {"inputSchema", schema(grep_props, {"pattern"})},
            {"annotations", read_only},
        },
        {
            {"name", "verify"},
            {"title", "Verify integrity"},
            {"description", "Decode every file and check SHA-256/Merkle receipts, parity payloads and signatures. Cost scales with archive size."},
            {"inputSchema", schema(json::object())},
            {"annotations", read_only},
        },
    });
    if (semantic) {
        tools.push_back({
            {"name", "semantic_search"},
            {"title", "Semantic passage search (HSEM1)"},
            {"description", "Find passages by meaning, not keywords. The query is embedded with the archive's pinned HDET1 model and "
                            "compared (int8 cosine, brute force) against the per-passage vectors the HLN6/HLN7 pass wrote into the archive. "
                            "Each result is a line-aligned passage with citation_uri (halo:///<path>#L<a>-L<b>, accepted by resources/read) "
                            "and span_sha256 of exactly those lines (a receipt written at pack time: nothing is decoded unless verify=true; read_file or "
                            "resources/read on the citation returns the bytes that hash). Use search/grep for exact identifiers or hybrid_search for "
                            "fused lexical+semantic recall. Quality is measured, not guaranteed: check the cited text."},
            {"inputSchema", schema({
                {"query", {{"type", "string"}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 50}, {"default", 10}}},
                {"verify", {{"type", "boolean"}, {"default", false}, {"description", "Decode the cited files (hash-checked; O(1) byte-range on HLN7) and confirm every citation receipt against the bytes; adds a text preview."}}},
            }, {"query"})},
            {"annotations", read_only},
        });
    }
    if (hybrid) {
        tools.push_back({
            {"name", "hybrid_search"},
            {"title", "Hybrid lexical + semantic search (RRF)"},
            {"description", "Combine exact-identifier HIDX4 lexical recall and HSEM1 semantic passage recall using deterministic integer "
                            "Reciprocal Rank Fusion (1 / (60 + rank), fixed-point scale 1000000). Works when the archive carries both "
                            "indexes or either one, answering from pack-time indexes and receipts with bytes_decoded == 0 unless verify=true."},
            {"inputSchema", schema({
                {"query", {{"type", "string"}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 50}, {"default", 10}}},
                {"verify", {{"type", "boolean"}, {"default", false}, {"description", "Decode cited files (hash-checked; O(1) byte-range on HLN7) and confirm every HSEM1 citation receipt against the bytes; adds text previews."}}},
            }, {"query"})},
            {"annotations", read_only},
        });
    }
    if (substr_index) {
        tools.push_back({
            {"name", "substring_search"},
            {"title", "Zero-decode substring search (HMVR1 Move-r)"},
            {"description", "Exact arbitrary substring / DNA k-mer search (count + sorted {path, offset} locations) over the archive's Move-r RLBWT "
                            "index (HMVR1) with zero chunk decompression (bytes_decoded == 0). Finds arbitrary code infixes, punctuation, "
                            "hex literals, DNA k-mers in FASTQ/FASTA vaults, and multi-token substrings in O(|P| + occ) time."},
            {"inputSchema", schema({
                {"pattern", {{"type", "string"}, {"description", "Exact substring to search for."}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 5000}, {"default", 20}}},
            }, {"pattern"})},
            {"annotations", read_only},
        });
    }
    if (bio_query) {
        tools.push_back({
            {"name", "bio_query"},
            {"title", "Structured bio-AI query (VCF/BED/BAM/PDB/mmCIF/MTX/MSA)"},
            {"description", "Index-backed query over bio-AI files inside the archive without unpacking: HVC1 VCF/.vcf.gz, HBG1 BED/GFF3/GTF, HBM1 SAM/BAM, HPD1 PDB/mmCIF structures, HSC1 single-cell .mtx matrices, and HMS1 .a3m/.sto MSAs. "
                            "Set info_only=true for 0-byte-decode directory discovery; pass region (e.g. \"chr20:1000000-1005000\", \"A:100-150\", \"col:1-10\", \"row:23961\", \"seq:1-100\") and optional filter token to decode ONLY overlapping sub-blocks."},
            {"inputSchema", schema({
                {"path", {{"type", "string"}, {"description", "Archive path to a bio file (optional if archive has one queryable bio file)."}}},
                {"region", {{"type", "string"}, {"description", "Key/range interval such as \"chrY:2655000-2657000\", \"A:100-150\" (PDB chain:res), \"col:1-10\" or \"row:23961\" (MTX), or \"seq:1-100\" (MSA)."}}},
                {"rsid", {{"type", "string"}, {"description", "Optional variant rsID or exact token filter (e.g. \"rs2032652\")."}}},
                {"feature", {{"type", "string"}, {"description", "Optional feature/residue/ligand/seq_id substring filter (e.g. \"exon\", \"TRP\", \"UniRef100\")."}}},
                {"qname", {{"type", "string"}, {"description", "Optional SAM/BAM read QNAME exact/prefix filter."}}},
                {"samples", {{"type", "array"}, {"items", {{"type", "string"}}}, {"description", "Optional VCF sample names to project instead of returning all columns."}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 10000}, {"default", 100}}},
                {"include_header", {{"type", "boolean"}, {"default", false}}},
                {"info_only", {{"type", "boolean"}, {"default", false}, {"description", "Inspect embedded bio directory only (0 blocks decoded)."}}},
            })},
            {"annotations", read_only},
        });
    }
    return tools;
}

json text_result(const std::string& text, bool is_error = false) {
    return {{"content", json::array({{{"type", "text"}, {"text", text}}})}, {"isError", is_error}};
}

std::string span_sha256(std::string_view bytes) {
    const auto digest = halo::crypto::sha256({reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()});
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(digest.size() * 2, '0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 15];
    }
    return out;
}

std::string citation_uri(const std::string& path, std::uint64_t first, std::uint64_t last) {
    return std::string(kResourcePrefix) + percent_encode(path) + "#L" + std::to_string(first) + "-L" + std::to_string(last);
}

// JSON text must be UTF-8; never silently replace original bytes in a cited span.
bool is_exact_text(const std::vector<std::uint8_t>& bytes) {
    if (!halo::is_probably_text(bytes)) return false;
    for (std::size_t i = 0; i < bytes.size();) {
        const auto lead = bytes[i++];
        if (lead < 0x80) continue;
        unsigned count = 0;
        std::uint32_t value = 0, minimum = 0;
        if (lead >= 0xc2 && lead <= 0xdf) { count = 1; value = lead & 0x1f; minimum = 0x80; }
        else if (lead >= 0xe0 && lead <= 0xef) { count = 2; value = lead & 0x0f; minimum = 0x800; }
        else if (lead >= 0xf0 && lead <= 0xf4) { count = 3; value = lead & 0x07; minimum = 0x10000; }
        else return false;
        if (count > bytes.size() - i) return false;
        while (count-- != 0) {
            const auto next = bytes[i++];
            if ((next & 0xc0) != 0x80) return false;
            value = (value << 6) | (next & 0x3f);
        }
        if (value < minimum || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) return false;
    }
    return true;
}

class Server {
public:
    explicit Server(const ArchiveBackend& backend) : backend_(backend) {
        const auto& files = this->files();
        for (std::size_t i = 0; i < files.size(); ++i) by_path_.emplace(files[i].value("path", std::string()), i);
        if (const auto* value = std::getenv("HALO_MCP_MAX_DECODE_BYTES")) {
            const std::string_view text(value);
            std::uint64_t budget = 0;
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), budget);
            if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size()) {
                throw std::runtime_error("HALO_MCP_MAX_DECODE_BYTES must be a non-negative integer");
            }
            decode_budget_ = budget;
        }
    }

    // Returns the response for requests; std::nullopt for notifications.
    std::optional<json> handle(const json& message) {
        if (!message.is_object() || message.value("jsonrpc", std::string()) != "2.0" || !message.contains("method") || !message["method"].is_string()) {
            return error_response(message.is_object() && message.contains("id") ? message["id"] : json(nullptr), -32600, "invalid request");
        }
        const auto method = message["method"].get<std::string>();
        const bool notification = !message.contains("id");
        const json params = message.value("params", json::object());
        if (notification) return std::nullopt;
        const json id = message["id"];
        try {
            return json{{"jsonrpc", "2.0"}, {"id", id}, {"result", dispatch(method, params)}};
        } catch (const RpcError& exc) {
            return error_response(id, exc.code, exc.what());
        } catch (const std::exception& exc) {
            return error_response(id, -32603, exc.what());
        }
    }

private:
    const ArchiveBackend& backend_;
    std::map<std::string, std::size_t> by_path_;
    std::optional<std::uint64_t> decode_budget_;
    mutable std::optional<halo::mover::Index> mover_index_;

    std::optional<std::uint64_t> remaining_budget() const {
        if (!decode_budget_) return std::nullopt;
        return *decode_budget_ - std::min(*decode_budget_, backend_.bytes_decoded());
    }

    std::vector<std::uint8_t> decode_file(std::size_t index) const {
        return backend_.read_file(index, remaining_budget());
    }

    static json error_response(const json& id, int code, const std::string& message) {
        return {{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", message}}}};
    }

    const json& files() const {
        static const json empty = json::array();
        const auto manifest = backend_.metadata.find("manifest");
        if (manifest == backend_.metadata.end() || !manifest->is_object()) return empty;
        const auto found = manifest->find("files");
        return found != manifest->end() && found->is_array() ? *found : empty;
    }

    std::size_t file_index(const std::string& path) const {
        const auto found = by_path_.find(path);
        if (found == by_path_.end()) throw ToolError("no such file in archive: " + path + " (use list_files to see exact paths)");
        return found->second;
    }

    template <typename Fn>
    void for_each_matching(const std::optional<std::string>& glob, const std::optional<std::string>& prefix, Fn&& fn) const {
        const auto& all = files();
        for (std::size_t i = 0; i < all.size(); ++i) {
            const auto path = all[i].value("path", std::string());
            if (prefix && path.rfind(*prefix, 0) != 0) continue;
            if (glob && !glob_match(*glob, path)) continue;
            if (!fn(i, all[i], path)) return;
        }
    }

    bool has_lexical_index() const {
        const auto& metadata = backend_.metadata;
        const auto& trailing_index = object_at(metadata, "trailing_index");
        return halo::query::has_seekable_index(metadata) || trailing_index.contains("section") || trailing_index.contains("terms");
    }

    bool has_substr_index() const {
        const auto& sections = object_at(object_at(backend_.metadata, "layout"), "sections");
        return sections.contains("hmvr") && sections["hmvr"].is_object();
    }

    const halo::mover::Index& load_mover_index() const {
        if (mover_index_) return *mover_index_;
        const auto& sections = object_at(object_at(backend_.metadata, "layout"), "sections");
        if (!sections.contains("hmvr") || !sections["hmvr"].is_object()) {
            throw ToolError("this archive has no HMVR1 substring index (pack with --substr-index)");
        }
        const auto& ref = sections.at("hmvr");
        const auto offset = ref.value("offset", 0ULL);
        const auto stored_size = ref.value("stored_size", 0ULL);
        const auto file_size = fs::file_size(backend_.path);
        const auto metadata_limit = backend_.metadata.value("_metadata_offset", file_size);
        if (offset < halo::kHaloHeaderSize || stored_size == 0 || stored_size > metadata_limit - halo::kHaloHeaderSize ||
            offset > metadata_limit - stored_size) {
            throw ToolError("HMVR1 section extent is outside archive payload");
        }
        std::ifstream in(backend_.path, std::ios::binary);
        if (!in) throw ToolError("cannot open archive to read HMVR1 section");
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(stored_size));
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (in.gcount() != static_cast<std::streamsize>(bytes.size())) {
            throw ToolError("truncated HMVR1 section read");
        }
        const auto expected_sha = ref.value("payload_sha256", std::string());
        if (!expected_sha.empty() &&
            span_sha256(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size())) != expected_sha) {
            throw ToolError("HMVR1 section sha256 mismatch");
        }
        mover_index_ = halo::mover::decode_section(bytes);
        return *mover_index_;
    }

    json dispatch(const std::string& method, const json& params) {
        if (method == "initialize") return initialize(params);
        if (method == "ping") return json::object();
        if (method == "tools/list") {
            const bool has_sem = static_cast<bool>(backend_.semantic_search);
            const bool has_hybrid = has_lexical_index() || has_sem;
            const bool has_substr = has_substr_index();
            return {{"tools", tool_definitions(has_sem, has_hybrid, has_substr, static_cast<bool>(backend_.bio_query))}};
        }
        if (method == "tools/call") return call_tool(params);
        if (method == "resources/list") return resources_list(params);
        if (method == "resources/read") return resources_read(params);
        if (method == "resources/templates/list") return {{"resourceTemplates", json::array()}};
        if (method == "prompts/list") return {{"prompts", json::array()}};
        throw RpcError(-32601, "method not found: " + method);
    }

    json initialize(const json& params) const {
        std::string version = kSupportedVersions[0];
        const auto requested = params.value("protocolVersion", std::string());
        for (const auto* supported : kSupportedVersions) {
            if (requested == supported) version = requested;
        }
        const auto& all = files();
        std::uint64_t raw_bytes = 0;
        for (const auto& file : all) raw_bytes += file.value("size", 0ULL);
        const bool has_hybrid = has_lexical_index() || static_cast<bool>(backend_.semantic_search);
        const std::string instructions =
            "This server mounts the HALO archive '" + backend_.path.filename().string() + "' (" + std::to_string(all.size()) +
            " files, " + std::to_string(raw_bytes) + " raw bytes) as read-only memory. Call archive_info first, then list_files / " +
            (has_hybrid ? "hybrid_search / " : "") +
            "search / grep to locate content and read_file to read it. Content is decoded byte-exactly and hash-checked on every "
            "read; nothing is extracted to disk.";
        return {
            {"protocolVersion", version},
            {"capabilities", {{"tools", {{"listChanged", false}}}, {"resources", {{"listChanged", false}, {"subscribe", false}}}}},
            {"serverInfo", {{"name", "halo"}, {"title", "HALO archive"}, {"version", "1"}}},
            {"instructions", instructions},
        };
    }

    json call_tool(const json& params) {
        if (!params.is_object() || !params.contains("name") || !params["name"].is_string()) throw RpcError(-32602, "tools/call requires a tool name");
        const auto name = params["name"].get<std::string>();
        const json args = params.value("arguments", json::object());
        try {
            const auto& checked = require_object_args(args);
            if (name == "archive_info") return text_result(serialize(archive_info(), 1));
            if (name == "list_files") return text_result(serialize(list_files(checked), 1));
            if (name == "read_file") return read_file(checked);
            if (name == "search") return text_result(serialize(search(checked), 1));
            if (name == "grep") return text_result(serialize(grep(checked), 1));
            if (name == "semantic_search") return text_result(serialize(semantic_search(checked), 1));
            if (name == "hybrid_search") return text_result(serialize(hybrid_search(checked), 1));
            if (name == "substring_search") return text_result(serialize(substring_search(checked), 1));
            if (name == "bio_query") {
                if (!backend_.bio_query) throw ToolError("this archive has no indexed HVC1/HBG1 genomic files");
                return text_result(serialize(backend_.bio_query(checked, remaining_budget()), 1));
            }
            if (name == "verify") {
                const auto report = backend_.verify(remaining_budget());
                return text_result(serialize(report, 1), !report.value("ok", false));
            }
        } catch (const ToolError& exc) {
            return text_result(exc.what(), true);
        } catch (const std::exception& exc) {
            return text_result(std::string("archive error: ") + exc.what(), true);
        }
        throw RpcError(-32602, "unknown tool: " + name);
    }

    // Classical archives carry an all-zero model hash: no model is pinned.
    json model_pin() const {
        const auto& model = object_at(backend_.metadata, "model");
        if (!model.contains("hash") || !model["hash"].is_string()) return nullptr;
        const auto hash = model["hash"].get<std::string>();
        if (hash.find_first_not_of('0') == std::string::npos) return nullptr;
        return hash;
    }

    json archive_info() const {
        const auto& metadata = backend_.metadata;
        const auto& all = files();
        std::uint64_t raw_bytes = 0;
        std::map<std::string, std::uint64_t> modalities;
        for (const auto& file : all) {
            raw_bytes += file.value("size", 0ULL);
            const auto modality = file.contains("modality") && file["modality"].is_string() ? file["modality"].get<std::string>() : std::string("unknown");
            ++modalities[modality];
        }
        std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> lanes;  // codec -> (chunks, stored bytes)
        const auto& chunks = object_at(metadata, "chunks");
        for (const auto& [_hash, chunk] : chunks.items()) {
            auto& lane = lanes[backend_.codec_name(chunk.value("codec", 0))];
            ++lane.first;
            lane.second += chunk.value("stored_size", 0ULL);
        }
        json codec_lanes = json::array();
        for (const auto& [codec, lane] : lanes) codec_lanes.push_back({{"codec", codec}, {"chunks", lane.first}, {"stored_bytes", lane.second}});

        const auto archive_size = fs::file_size(backend_.path);
        const auto& trailing_index = object_at(metadata, "trailing_index");
        const bool lexical = halo::query::has_seekable_index(metadata) || trailing_index.contains("section") || trailing_index.contains("terms");
        const bool semantic = object_at(trailing_index, "hrr_section").size() != 0 ||
                              !object_at(object_at(trailing_index, "hrr"), "chunks").empty();
        const auto& integrity = object_at(metadata, "integrity");
        const auto& context = object_at(metadata, "cross_modal_context");
        auto context_preview = context.value("enabled", false) ? context.value("preview", std::string()) : std::string();
        if (context_preview.size() > 4000) context_preview = context_preview.substr(0, 4000) + "…";
        return {
            {"archive", backend_.path.string()},
            {"archive_bytes", archive_size},
            {"files", all.size()},
            {"raw_bytes", raw_bytes},
            {"max_decode_bytes", decode_budget_ ? json(*decode_budget_) : json(nullptr)},
            {"bytes_decoded", backend_.bytes_decoded()},
            {"compression_ratio", archive_size == 0 ? 0.0 : static_cast<double>(raw_bytes) / static_cast<double>(archive_size)},
            {"modalities", modalities},
            {"codec_lanes", codec_lanes},
            {"profiles", metadata.value("profiles", json::array())},
            {"capabilities", {
                {"lexical_index", lexical},
                {"semantic_index", semantic},
                {"hsem_index", static_cast<bool>(backend_.semantic_search)},
                {"hybrid_search", lexical || static_cast<bool>(backend_.semantic_search)},
                {"substring_index", has_substr_index()},
                {"bio_genomic_index", static_cast<bool>(backend_.bio_query)},
                {"parity_groups", object_at(integrity, "recovery").contains("groups") ? object_at(integrity, "recovery")["groups"].size() : 0},
                {"encrypted", object_at(metadata, "encryption").value("enabled", false)},
                {"signatures", integrity.contains("signatures") ? integrity["signatures"].size() : 0},
                {"model_pin", model_pin()},
            }},
            {"merkle_root", integrity.contains("merkle_root") ? integrity["merkle_root"] : json(nullptr)},
            {"context_preview", context_preview.empty() ? json(nullptr) : json(context_preview)},
        };
    }

    json list_files(const json& args) const {
        const auto glob = opt_string(args, "glob");
        const auto prefix = opt_string(args, "prefix");
        const auto offset = opt_uint(args, "offset", 0, 0, UINT64_MAX);
        const auto limit = opt_uint(args, "limit", 200, 1, 5000);
        json rows = json::array();
        std::uint64_t matched = 0;
        for_each_matching(glob, prefix, [&](std::size_t index, const json& file, const std::string& path) {
            if (matched >= offset && rows.size() < limit) {
                rows.push_back({
                    {"path", path},
                    {"size", file.value("size", 0ULL)},
                    // Compact solid manifests may omit per-file hashes; read_file reports the verified one.
                    {"sha256", file.contains("sha256") && file["sha256"].is_string() ? file["sha256"] : json(nullptr)},
                    {"modality", file.contains("modality") ? file["modality"] : json(nullptr)},
                    {"decode_unit", backend_.decode_unit(index)},
                });
            }
            ++matched;
            return true;
        });
        json out = {{"total_matched", matched}, {"offset", offset}, {"files", rows}};
        if (offset + rows.size() < matched) out["next_offset"] = offset + rows.size();
        return out;
    }

    json read_file(const json& args) const {
        const auto path = req_string(args, "path");
        const auto index = file_index(path);
        const auto encoding = opt_string(args, "encoding").value_or("text");
        if (encoding != "text" && encoding != "base64") throw ToolError("encoding must be \"text\" or \"base64\"");
        const auto bytes = decode_file(index);
        // Hash what was actually decoded; when the manifest pins a hash it must match.
        const auto sha256 = span_sha256(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        const auto& pinned = files()[index];
        if (pinned.contains("sha256") && pinned["sha256"].is_string() && pinned["sha256"].get<std::string>() != sha256) {
            throw ToolError("integrity failure: decoded " + path + " does not match its manifest sha256");
        }

        if (encoding == "base64") {
            const auto offset = opt_uint(args, "byte_offset", 0, 0, UINT64_MAX);
            const auto length = opt_uint(args, "byte_length", 65536, 1, kMaxBase64Bytes);
            if (offset > bytes.size()) throw ToolError("byte_offset is past end of file (" + std::to_string(bytes.size()) + " bytes)");
            const auto end = std::min<std::uint64_t>(bytes.size(), offset + length);
            const std::vector<std::uint8_t> slice(bytes.begin() + static_cast<std::ptrdiff_t>(offset), bytes.begin() + static_cast<std::ptrdiff_t>(end));
            json header = {{"path", path}, {"size", bytes.size()}, {"sha256", sha256}, {"byte_offset", offset}, {"byte_length", slice.size()}, {"encoding", "base64"}};
            header["decode_unit"] = backend_.decode_unit(index);
            if (end < bytes.size()) header["next_byte_offset"] = end;
            return {{"content", json::array({
                {{"type", "text"}, {"text", serialize(header)}},
                {{"type", "text"}, {"text", halo::base64_encode(slice)}},
            })}, {"isError", false}};
        }

        if (!is_exact_text(bytes)) {
            return text_result(serialize({
                {"path", path}, {"size", bytes.size()}, {"sha256", sha256}, {"mime_type", mime_type(path)}, {"binary", true},
                {"decode_unit", backend_.decode_unit(index)},
                {"hint", "binary file; call read_file with encoding=\"base64\" and byte_offset/byte_length for raw bytes"},
            }, 1));
        }

        const auto start_line = opt_uint(args, "start_line", 1, 1, UINT64_MAX);
        const auto max_lines = opt_uint(args, "max_lines", 2000, 1, 100000);
        const auto max_bytes = opt_uint(args, "max_bytes", 131072, 1024, 4194304);
        const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const auto lines = split_lines(text, true);
        if (start_line > lines.size() && !(lines.empty() && start_line == 1)) throw ToolError("start_line is past end of file (" + std::to_string(lines.size()) + " lines)");
        std::string body;
        std::uint64_t line = start_line;
        for (; line <= lines.size() && line - start_line < max_lines; ++line) {
            const auto& current = lines[line - 1];
            if (current.size() > max_bytes - body.size()) {
                if (body.empty()) throw ToolError("line exceeds max_bytes; increase max_bytes or use encoding=\"base64\"");
                break;
            }
            body.append(current);
        }
        const auto last = lines.empty() ? 0 : line - 1;
        std::string header = path + " · lines " + std::to_string(std::min<std::uint64_t>(start_line, lines.size())) + "-" +
                             std::to_string(last) + " of " + std::to_string(lines.size()) + " · " + std::to_string(bytes.size()) +
                             " bytes · sha256 " + sha256 + " (verified)";
        if (last < lines.size()) header += " · truncated, continue with start_line=" + std::to_string(last + 1);
        const json receipt = {
            {"path", path}, {"decode_unit", backend_.decode_unit(index)},
            {"start_line", lines.empty() ? 0 : start_line}, {"end_line", last},
            {"span_sha256", span_sha256(body)},
            {"citation_uri", citation_uri(path, lines.empty() ? 0 : start_line, last)},
        };
        auto result = text_result(header + "\n" + serialize(receipt) + "\n\n" + body);
        result["structuredContent"] = receipt;
        return result;
    }

    json search(const json& args) const {
        const auto query = req_string(args, "query");
        const auto limit = opt_uint(args, "limit", 10, 1, 200);
        const bool semantic = opt_bool(args, "semantic", false);
        const auto& metadata = backend_.metadata;
        const auto& trailing_index = object_at(metadata, "trailing_index");
        const bool indexed = halo::query::has_seekable_index(metadata) || trailing_index.contains("section") || trailing_index.contains("terms");
        std::string fallback_reason = "archive has no index (pack with --index for in-place search)";
        if (indexed) {
            halo::query::QueryOptions options;
            options.limit = limit;
            options.hrr_requested = semantic;
            options.include_hrr = semantic;
            auto response = halo::query::query_archive(backend_.path, metadata, query, options);
            const auto& results = response["results"];
            const bool hrr_hits = response.contains("hrr_results") && !response["hrr_results"].empty();
            if (!results.empty() || hrr_hits) {
                json out = {
                    {"mode", "index"},
                    {"query", query},
                    {"bytes_consulted", response["bytes_consulted"]},
                    {"results", results},
                };
                if (response.contains("hrr_results")) out["semantic_results"] = response["hrr_results"];
                return out;
            }
            fallback_reason = "index returned no hits (indexes are budgeted and may prune terms)";
        }
        return scan_search(query, limit, fallback_reason);
    }

    json scan_search(const std::string& query, std::size_t limit, const std::string& reason) const {
        const auto terms = halo::query_terms(query);
        if (terms.empty()) throw ToolError("query has no searchable terms");
        struct Hit {
            std::string path;
            std::uint64_t score;
            json matched;
        };
        std::vector<Hit> hits;
        std::uint64_t scanned = 0;
        std::uint64_t scanned_bytes = 0;
        const auto decoded_before = backend_.bytes_decoded();
        for_each_matching(std::nullopt, std::nullopt, [&](std::size_t index, const json&, const std::string& path) {
            const auto bytes = decode_file(index);
            if (!is_exact_text(bytes)) return true;
            ++scanned;
            scanned_bytes += bytes.size();
            const auto haystack = lower(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
            const auto lowered_path = lower(path);
            std::uint64_t score = 0;
            json matched = json::array();
            for (const auto& term : terms) {
                std::uint64_t count = 0;
                for (auto at = haystack.find(term); at != std::string::npos; at = haystack.find(term, at + term.size())) ++count;
                if (lowered_path.find(term) != std::string::npos) count += 1;
                if (count != 0) matched.push_back(term);
                score += count;
            }
            if (score != 0) hits.push_back({path, score, matched});
            return true;
        });
        std::sort(hits.begin(), hits.end(), [](const Hit& left, const Hit& right) {
            if (left.matched.size() != right.matched.size()) return left.matched.size() > right.matched.size();
            if (left.score != right.score) return left.score > right.score;
            return left.path < right.path;
        });
        if (hits.size() > limit) hits.resize(limit);
        json results = json::array();
        for (const auto& hit : hits) results.push_back({{"path", hit.path}, {"score", hit.score}, {"matched_terms", hit.matched}});
        return {
            {"mode", "scan"},
            {"reason", reason},
            {"query", query},
            {"terms", terms},
            {"text_files_scanned", scanned},
            {"bytes_decoded", backend_.bytes_decoded() - decoded_before},
            {"bytes_scanned", scanned_bytes},
            {"results", results},
        };
    }

    std::string verify_hsem_passage(
        std::size_t doc_id,
        const std::string& path,
        std::uint64_t start,
        std::uint64_t end,
        std::uint64_t first,
        std::uint64_t last,
        const std::string& receipt,
        std::map<std::size_t, std::vector<std::uint8_t>>& decoded
    ) const {
        const auto& all = files();
        auto found = decoded.find(doc_id);
        if (found == decoded.end()) {
            auto bytes = decode_file(doc_id);
            const auto sha256 = span_sha256(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
            const auto& pinned = all[doc_id];
            if (pinned.contains("sha256") && pinned["sha256"].is_string() && pinned["sha256"].get<std::string>() != sha256) {
                throw ToolError("integrity failure: decoded " + path + " does not match its manifest sha256");
            }
            found = decoded.emplace(doc_id, std::move(bytes)).first;
        }
        const auto& bytes = found->second;
        if (!is_exact_text(bytes)) throw ToolError("HSEM1 passage is in a non-text file: " + path);
        if (end > bytes.size()) throw ToolError("HSEM1 passage lies outside " + path + " (stale index)");
        const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        // Line numbers are 1 + the count of '\n' before a byte; the span is the whole lines holding `start` .. `end-1`.
        const auto first_check = static_cast<std::uint64_t>(std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(start), '\n')) + 1;
        const auto last_check = first_check + static_cast<std::uint64_t>(std::count(text.begin() + static_cast<std::ptrdiff_t>(start), text.begin() + static_cast<std::ptrdiff_t>(end - 1), '\n'));
        const auto previous_newline = start == 0 ? std::string_view::npos : text.rfind('\n', start - 1);
        const std::size_t line_begin = previous_newline == std::string_view::npos ? 0 : previous_newline + 1;
        const auto next_newline = text.find('\n', end - 1);
        const std::size_t line_end = next_newline == std::string_view::npos ? text.size() : next_newline + 1;
        if (first_check != first || last_check != last || span_sha256(text.substr(line_begin, line_end - line_begin)) != receipt) {
            throw ToolError("HSEM receipt for " + path + " does not match the decoded bytes (stale or tampered index)");
        }
        return std::string(text.substr(start, std::min<std::size_t>(end - start, 240)));
    }

    // HSEM hits -> line-aligned passages. Citations and span_sha256 come from the receipts written at pack time, so the
    // default answer decodes nothing; verify=true decodes the cited files and checks every receipt against the bytes.
    json semantic_search(const json& args) const {
        if (!backend_.semantic_search) throw ToolError("this archive has no HSEM semantic index (pack with --hsem)");
        const auto query = req_string(args, "query");
        const auto limit = opt_uint(args, "limit", 10, 1, 50);
        const bool verify = opt_bool(args, "verify", false);
        const auto hits = backend_.semantic_search(query, static_cast<std::size_t>(limit));
        json results = json::array();
        std::map<std::size_t, std::vector<std::uint8_t>> decoded;
        for (const auto& hit : hits) {
            const auto doc_id = hit.at("doc_id").get<std::size_t>();
            const auto& all = files();
            if (doc_id >= all.size()) throw ToolError("HSEM references a file outside the manifest (stale index)");
            const auto path = all[doc_id].value("path", std::string());
            const auto start = hit.at("start").get<std::uint64_t>();
            const auto end = hit.at("end").get<std::uint64_t>();
            const auto first = hit.at("first_line").get<std::uint64_t>();
            const auto last = hit.at("last_line").get<std::uint64_t>();
            const auto receipt = hit.at("span_sha256").get<std::string>();
            if (start >= end || first == 0 || last < first || (all[doc_id].contains("size") && end > all[doc_id].value("size", 0ULL))) {
                throw ToolError("HSEM passage lies outside " + path + " (stale index)");
            }
            json row = {
                {"rank", hit.at("rank")},
                {"path", path},
                {"start_line", first},
                {"end_line", last},
                {"citation_uri", citation_uri(path, first, last)},
                {"span_sha256", receipt},
                {"passage_bytes", {{"start", start}, {"end", end}}},
                {"cosine", hit.at("cosine")},
                {"verified", false},
            };
            if (verify) {
                row["preview"] = verify_hsem_passage(doc_id, path, start, end, first, last, receipt, decoded);
                row["verified"] = true;
            }
            results.push_back(std::move(row));
        }
        return {{"mode", "hsem1"}, {"query", query}, {"results", results}};
    }

    // Deterministic fixed-point integer Reciprocal Rank Fusion (1 / (60 + rank), scaled by 1_000_000)
    // combining HIDX4 exact lexical search and HSEM1 semantic passage search. Answers with
    // bytes_decoded == 0 unless verify=true (which checks HSEM1 receipts against decoded bytes).
    json hybrid_search(const json& args) const {
        constexpr std::uint64_t kRrfK = 60;
        constexpr std::uint64_t kRrfScale = 1000000ULL;
        const bool has_lex = has_lexical_index();
        const bool has_sem = static_cast<bool>(backend_.semantic_search);
        if (!has_lex && !has_sem) {
            throw ToolError("this archive has neither a lexical index (--index) nor an HSEM semantic index (--hsem)");
        }
        const auto query = req_string(args, "query");
        const auto limit = opt_uint(args, "limit", 10, 1, 50);
        const bool verify = opt_bool(args, "verify", false);
        const auto decoded_before = backend_.bytes_decoded();
        const std::size_t fetch_limit = std::min<std::size_t>(std::max<std::size_t>(static_cast<std::size_t>(limit) * 4, 20), 200);

        struct SemanticHit {
            std::size_t doc_id = 0;
            std::uint64_t file_rank = 0;
            std::uint64_t passage_rank = 0;
            std::uint64_t start = 0;
            std::uint64_t end = 0;
            std::uint64_t first_line = 0;
            std::uint64_t last_line = 0;
            std::string span_sha256;
            json cosine;
        };
        struct Candidate {
            std::string path;
            std::uint64_t rrf_score = 0;
            std::optional<std::uint64_t> lexical_rank;
            std::int64_t lexical_score = 0;
            json matched_terms = json::array();
            std::optional<SemanticHit> semantic;
        };

        std::map<std::string, Candidate> fused;
        json bytes_consulted = nullptr;

        if (has_lex) {
            halo::query::QueryOptions options;
            options.limit = fetch_limit;
            options.hrr_requested = false;
            options.include_hrr = false;
            auto response = halo::query::query_archive(backend_.path, backend_.metadata, query, options);
            bytes_consulted = response["bytes_consulted"];
            std::uint64_t lex_rank = 0;
            for (const auto& item : response["results"]) {
                const auto path = item.value("path", std::string());
                if (path.empty()) continue;
                ++lex_rank;
                auto& cand = fused[path];
                cand.path = path;
                if (!cand.lexical_rank) {
                    cand.lexical_rank = lex_rank;
                    cand.lexical_score = item.value("score", std::int64_t{0});
                    cand.matched_terms = item.contains("matched_terms") ? item["matched_terms"] : json::array();
                    cand.rrf_score += kRrfScale / (kRrfK + lex_rank);
                }
            }
        }

        if (has_sem) {
            const auto& all = files();
            const auto hits = backend_.semantic_search(query, fetch_limit);
            std::uint64_t sem_file_rank = 0;
            for (const auto& hit : hits) {
                const auto doc_id = hit.at("doc_id").get<std::size_t>();
                if (doc_id >= all.size()) throw ToolError("HSEM1 references a file outside the manifest (stale index)");
                const auto path = all[doc_id].value("path", std::string());
                const auto start = hit.at("start").get<std::uint64_t>();
                const auto end = hit.at("end").get<std::uint64_t>();
                const auto first = hit.at("first_line").get<std::uint64_t>();
                const auto last = hit.at("last_line").get<std::uint64_t>();
                const auto receipt = hit.at("span_sha256").get<std::string>();
                if (start >= end || first == 0 || last < first || (all[doc_id].contains("size") && end > all[doc_id].value("size", 0ULL))) {
                    throw ToolError("HSEM1 passage lies outside " + path + " (stale index)");
                }
                auto& cand = fused[path];
                cand.path = path;
                if (!cand.semantic) {
                    ++sem_file_rank;
                    cand.semantic = SemanticHit{
                        doc_id, sem_file_rank, hit.at("rank").get<std::uint64_t>(),
                        start, end, first, last, receipt, hit.at("cosine"),
                    };
                    cand.rrf_score += kRrfScale / (kRrfK + sem_file_rank);
                }
            }
        }

        std::vector<Candidate> ranked;
        ranked.reserve(fused.size());
        for (auto& [_path, cand] : fused) ranked.push_back(std::move(cand));
        std::sort(ranked.begin(), ranked.end(), [](const Candidate& a, const Candidate& b) {
            if (a.rrf_score != b.rrf_score) return a.rrf_score > b.rrf_score;
            const int a_src = (a.lexical_rank ? 1 : 0) + (a.semantic ? 1 : 0);
            const int b_src = (b.lexical_rank ? 1 : 0) + (b.semantic ? 1 : 0);
            if (a_src != b_src) return a_src > b_src;
            const auto a_lex = a.lexical_rank.value_or(UINT64_MAX);
            const auto b_lex = b.lexical_rank.value_or(UINT64_MAX);
            if (a_lex != b_lex) return a_lex < b_lex;
            const auto a_sem = a.semantic ? a.semantic->file_rank : UINT64_MAX;
            const auto b_sem = b.semantic ? b.semantic->file_rank : UINT64_MAX;
            if (a_sem != b_sem) return a_sem < b_sem;
            return a.path < b.path;
        });
        if (ranked.size() > limit) ranked.resize(static_cast<std::size_t>(limit));

        std::map<std::size_t, std::vector<std::uint8_t>> decoded;
        json results = json::array();
        std::uint64_t out_rank = 0;
        for (const auto& cand : ranked) {
            json sources = json::array();
            if (cand.lexical_rank) sources.push_back("lexical");
            if (cand.semantic) sources.push_back("semantic");
            json row = {
                {"rank", ++out_rank},
                {"path", cand.path},
                {"rrf_score", cand.rrf_score},
                {"sources", std::move(sources)},
                {"lexical", cand.lexical_rank ? json{
                    {"rank", *cand.lexical_rank},
                    {"score", cand.lexical_score},
                    {"matched_terms", cand.matched_terms},
                } : json(nullptr)},
                {"semantic", nullptr},
                {"verified", false},
            };
            if (cand.semantic) {
                const auto& sem = *cand.semantic;
                const auto uri = citation_uri(cand.path, sem.first_line, sem.last_line);
                json sem_obj = {
                    {"rank", sem.file_rank},
                    {"passage_rank", sem.passage_rank},
                    {"cosine", sem.cosine},
                    {"start_line", sem.first_line},
                    {"end_line", sem.last_line},
                    {"citation_uri", uri},
                    {"span_sha256", sem.span_sha256},
                    {"passage_bytes", {{"start", sem.start}, {"end", sem.end}}},
                    {"verified", false},
                };
                if (verify) {
                    const auto preview = verify_hsem_passage(sem.doc_id, cand.path, sem.start, sem.end, sem.first_line, sem.last_line, sem.span_sha256, decoded);
                    sem_obj["verified"] = true;
                    sem_obj["preview"] = preview;
                    row["verified"] = true;
                    row["preview"] = preview;
                }
                row["start_line"] = sem.first_line;
                row["end_line"] = sem.last_line;
                row["citation_uri"] = uri;
                row["span_sha256"] = sem.span_sha256;
                row["semantic"] = std::move(sem_obj);
            } else {
                row["citation_uri"] = std::string(kResourcePrefix) + percent_encode(cand.path);
            }
            results.push_back(std::move(row));
        }

        const char* mode = (has_lex && has_sem) ? "hybrid" : (has_lex ? "lexical_only" : "semantic_only");
        json out = {
            {"mode", mode},
            {"query", query},
            {"rrf_k", kRrfK},
            {"rrf_scale", kRrfScale},
            {"bytes_decoded", backend_.bytes_decoded() - decoded_before},
            {"results", std::move(results)},
        };
        if (!bytes_consulted.is_null()) out["bytes_consulted"] = std::move(bytes_consulted);
        return out;
    }

    json substring_search(const json& args) const {
        if (!has_substr_index()) {
            throw ToolError("this archive has no HMVR1 substring index (pack with --substr-index)");
        }
        const auto pattern = req_string(args, "pattern");
        const auto limit = opt_uint(args, "limit", 20, 1, 5000);
        const auto decoded_before = backend_.bytes_decoded();
        const auto& idx = load_mover_index();
        const auto& all = files();
        const auto total_matches = idx.count(pattern);
        const auto raw_hits = idx.locate(pattern, static_cast<std::size_t>(limit));
        json hits = json::array();
        for (const auto& h : raw_hits) {
            if (h.file_index >= all.size()) {
                throw ToolError("HMVR1 references a file outside the manifest (stale index)");
            }
            const auto& f = all[h.file_index];
            if (f.contains("size") && static_cast<std::uint64_t>(h.byte_offset) + pattern.size() > f.value("size", 0ULL)) {
                throw ToolError("HMVR1 hit lies outside " + f.value("path", std::string()) + " (stale index)");
            }
            hits.push_back({
                {"path", f.value("path", std::string())},
                {"offset", h.byte_offset},
                {"file_index", h.file_index},
            });
        }
        return {
            {"mode", "hmvr1"},
            {"pattern", pattern},
            {"zero_decode", true},
            {"bytes_decoded", backend_.bytes_decoded() - decoded_before},
            {"total_matches", total_matches},
            {"limit", limit},
            {"truncated", total_matches > hits.size()},
            {"hits", hits},
            {"results", hits},
        };
    }

    json grep(const json& args) const {
        const auto pattern = req_string(args, "pattern");
        const bool literal = opt_bool(args, "literal", false);
        const bool ignore_case = opt_bool(args, "ignore_case", false);
        const auto max_matches = opt_uint(args, "max_matches", 100, 1, 5000);
        const auto glob = opt_string(args, "glob");
        const auto prefix = opt_string(args, "prefix");
        std::optional<std::regex> regex;
        if (!literal) {
            try {
                auto flags = std::regex::ECMAScript | std::regex::optimize;
                if (ignore_case) flags |= std::regex::icase;
                regex.emplace(pattern, flags);
            } catch (const std::regex_error& exc) {
                throw ToolError(std::string("invalid regex: ") + exc.what());
            }
        }
        const auto needle = ignore_case ? lower(pattern) : pattern;
        json matches = json::array();
        std::uint64_t files_scanned = 0;
        std::uint64_t skipped_long_lines = 0;
        bool truncated = false;
        for_each_matching(glob, prefix, [&](std::size_t index, const json&, const std::string& path) {
            const auto bytes = decode_file(index);
            if (!is_exact_text(bytes)) return true;
            ++files_scanned;
            const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            const auto lines = split_lines(text);
            for (std::size_t i = 0; i < lines.size(); ++i) {
                const auto line = lines[i];
                bool hit = false;
                if (literal) {
                    hit = ignore_case ? lower(line).find(needle) != std::string::npos : line.find(needle) != std::string_view::npos;
                } else if (line.size() > kMaxRegexLine) {
                    ++skipped_long_lines;
                } else {
                    hit = std::regex_search(line.begin(), line.end(), *regex);
                }
                if (!hit) continue;
                if (matches.size() >= max_matches) {
                    truncated = true;
                    return false;
                }
                std::string shown(line.substr(0, kMaxReportedLine));
                if (line.size() > kMaxReportedLine) shown += "…";
                matches.push_back({{"path", path}, {"line", i + 1}, {"text", shown}, {"citation_uri", citation_uri(path, i + 1, i + 1)}});
            }
            return true;
        });
        json out = {{"pattern", pattern}, {"files_scanned", files_scanned}, {"matches", matches}, {"truncated", truncated}};
        if (skipped_long_lines != 0) out["skipped_long_lines"] = skipped_long_lines;
        return out;
    }

    json resources_list(const json& params) const {
        std::size_t offset = 0;
        if (params.is_object() && params.contains("cursor") && params["cursor"].is_string()) {
            try {
                offset = static_cast<std::size_t>(std::stoull(params["cursor"].get<std::string>()));
            } catch (const std::exception&) {
                throw RpcError(-32602, "invalid cursor");
            }
        }
        const auto& all = files();
        json resources = json::array();
        for (std::size_t i = offset; i < all.size() && resources.size() < kResourcePage; ++i) {
            const auto path = all[i].value("path", std::string());
            resources.push_back({
                {"uri", std::string(kResourcePrefix) + percent_encode(path)},
                {"name", path},
                {"mimeType", mime_type(path)},
                {"size", all[i].value("size", 0ULL)},
            });
        }
        json out = {{"resources", resources}};
        if (offset + resources.size() < all.size()) out["nextCursor"] = std::to_string(offset + resources.size());
        return out;
    }

    json resources_read(const json& params) const {
        if (!params.is_object() || !params.contains("uri") || !params["uri"].is_string()) throw RpcError(-32602, "resources/read requires a uri");
        const auto uri = params["uri"].get<std::string>();
        if (uri.rfind(kResourcePrefix, 0) != 0) throw RpcError(-32002, "resource not found: " + uri);
        const auto fragment = uri.find('#', kResourcePrefix.size());
        const auto path = percent_decode(std::string_view(uri).substr(kResourcePrefix.size(),
            fragment == std::string::npos ? std::string::npos : fragment - kResourcePrefix.size()));
        std::optional<std::pair<std::uint64_t, std::uint64_t>> window;
        if (fragment != std::string::npos) {
            const auto suffix = std::string_view(uri).substr(fragment + 1);
            const auto separator = suffix.find("-L");
            std::uint64_t first = 0, last = 0;
            const auto parse = [](std::string_view value, std::uint64_t& number) {
                const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
                return !value.empty() && result.ec == std::errc() && result.ptr == value.data() + value.size();
            };
            if (suffix.empty() || suffix.front() != 'L' || separator == std::string_view::npos ||
                !parse(suffix.substr(1, separator - 1), first) || !parse(suffix.substr(separator + 2), last) ||
                first > last || (first == 0 && last != 0)) {
                throw RpcError(-32602, "invalid line fragment; expected #L<a>-L<b>");
            }
            window = {first, last};
        }
        const auto found = by_path_.find(path);
        if (found == by_path_.end()) throw RpcError(-32002, "resource not found: " + uri);
        const auto bytes = decode_file(found->second);
        json content = {{"uri", uri}, {"mimeType", mime_type(path)}};
        if (is_exact_text(bytes)) {
            const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            if (window) {
                const auto lines = split_lines(text, true);
                const auto [first, last] = *window;
                if ((first == 0 && !lines.empty()) || (first != 0 && last > lines.size())) throw RpcError(-32602, "line fragment is past end of file");
                std::string body;
                for (auto line = first; line != 0 && line <= last; ++line) body.append(lines[line - 1]);
                content["text"] = std::move(body);
            } else content["text"] = std::string(text);
            content["span_sha256"] = span_sha256(content["text"].get_ref<const std::string&>());
        } else {
            if (window) throw RpcError(-32602, "line fragments require a text file");
            content["blob"] = halo::base64_encode(bytes);
        }
        return {{"contents", json::array({content})}};
    }
};

}  // namespace

void serve(std::istream& in, const std::function<void(const std::string&)>& send, const ArchiveBackend& backend) {
    Server server(backend);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        json message;
        try {
            message = json::parse(line);
        } catch (const json::parse_error&) {
            send(serialize({{"jsonrpc", "2.0"}, {"id", nullptr}, {"error", {{"code", -32700}, {"message", "parse error"}}}}));
            continue;
        }
        if (message.is_array()) {
            json batch = json::array();
            for (const auto& item : message) {
                if (auto response = server.handle(item)) batch.push_back(std::move(*response));
            }
            if (!batch.empty()) send(serialize(batch));
            continue;
        }
        if (auto response = server.handle(message)) send(serialize(*response));
    }
}

}  // namespace halo::mcp
