#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "halo_json.hpp"

namespace halo {

struct FileEntry {
    std::string path;
    std::uint64_t size = 0;
    std::string sha256;
    std::size_t chunk_count = 0;
    std::string fidelity = "L4";
};

struct EncryptionResult {
    std::vector<std::uint8_t> ciphertext;
    std::vector<std::uint8_t> nonce;
};

bool is_probably_text(const std::vector<std::uint8_t>& data);
std::vector<std::string> tokenize_text(const std::string& text);
std::vector<std::string> tokenize_bytes(const std::vector<std::uint8_t>& data);
std::vector<std::string> path_tokens(const std::string& path);
std::vector<std::string> query_terms(const std::string& query);
std::map<std::string, int> score_postings(
    const std::map<std::string, std::map<std::string, int>>& index_terms,
    const std::vector<std::string>& terms
);

std::uint8_t gf256_mul(std::uint8_t a, std::uint8_t b);
std::uint8_t gf256_div(std::uint8_t a, std::uint8_t b);
std::vector<std::uint8_t> xor_padded(const std::vector<std::vector<std::uint8_t>>& payloads, std::size_t width);
std::vector<std::uint8_t> weighted_padded(const std::vector<std::vector<std::uint8_t>>& payloads, std::size_t width);
std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> recover_two(
    const std::vector<std::uint8_t>& p_missing,
    const std::vector<std::uint8_t>& q_missing,
    std::size_t first_index,
    std::size_t second_index,
    std::size_t first_size,
    std::size_t second_size
);

// Systematic Maximally-Recoverable LRC(16, 12, r=6) over GF(256) (poly 0x11D).
// Supports k in [2..12] data chunks split into Local Group A (first (k+1)/2 chunks)
// and Local Group B (remaining chunks), producing 4 parity symbols:
//   L0 = XOR(A), L1 = XOR(B), G0 = sum alpha_i * d_i, G1 = sum alpha_i^2 * d_i.
// Orthogonal GF(2) subspace alphas guarantee 100% recovery of all 1-, 2-, and 3-erasure
// combinations (including parity erasures and 3-chunk contiguous bursts) plus all
// (2+2), (3+1), and (1+3) 4-data-erasure patterns, with local r<=6 single-chunk repair.
constexpr std::size_t kLrcMaxData = 12;
constexpr std::size_t kLrcMaxLocality = 6;
constexpr std::size_t kLrcMinAdaptiveChunks = 8;

struct LrcParities {
    std::vector<std::uint8_t> l0;
    std::vector<std::uint8_t> l1;
    std::vector<std::uint8_t> g0;
    std::vector<std::uint8_t> g1;
    std::size_t data_count = 0;
    std::size_t local_a_count = 0;
    std::size_t width = 0;
};

struct LrcRecoveryResult {
    std::map<std::size_t, std::vector<std::uint8_t>> recovered_data;
    std::size_t chunks_read = 0;
    bool used_local_repair = false;
};

std::size_t lrc_local_a_count(std::size_t data_count);
std::uint8_t lrc_alpha(std::size_t index, std::size_t data_count);
LrcParities lrc_encode(const std::vector<std::vector<std::uint8_t>>& payloads);
LrcRecoveryResult lrc_recover(
    const std::vector<std::optional<std::vector<std::uint8_t>>>& data_chunks,
    const std::optional<std::vector<std::uint8_t>>& l0,
    const std::optional<std::vector<std::uint8_t>>& l1,
    const std::optional<std::vector<std::uint8_t>>& g0,
    const std::optional<std::vector<std::uint8_t>>& g1,
    const std::vector<std::size_t>& expected_sizes
);

// 3-wise Binary Fuse Filter (Graf & Lemire, ACM JEA 2022) with 8-bit fingerprints.
// Pure-integer, deterministic, ~9.0-9.5 bits/key at scale, ~0.39% FPR, 0.00% FN.
std::uint64_t binary_fuse_hash_term(std::string_view term);

struct BinaryFuse8 {
    std::uint64_t seed = 0;
    std::uint32_t segment_length = 0;
    std::uint32_t segment_length_mask = 0;
    std::uint32_t segment_count = 0;
    std::uint32_t segment_count_length = 0;
    std::vector<std::uint8_t> fingerprints;

    bool empty() const { return fingerprints.empty(); }
    std::size_t size_bytes() const { return fingerprints.size(); }

    static BinaryFuse8 build(std::span<const std::uint64_t> keys);
    static BinaryFuse8 build_terms(const std::vector<std::string>& terms);

    bool contains_hash(std::uint64_t key) const;
    bool contains(std::string_view term) const { return contains_hash(binary_fuse_hash_term(term)); }

    std::vector<std::uint8_t> serialize() const;
    static BinaryFuse8 deserialize(std::span<const std::uint8_t> raw);
};

// 5-wise banded/fused ZOR Filter (Limasset, arXiv:2602.03525) with 8-bit fingerprints
// and deterministic peeling-front abandonment into a sorted exact-key overflow list.
// Pure-integer, 1-pass deterministic (0% build failure), ~8.5-9.3 bits/key at scale, ~0.39% FPR, 0.00% FN.
struct ZorFilter8 {
    std::uint64_t seed = 0;
    std::uint32_t segment_length = 0;
    std::uint32_t segment_length_mask = 0;
    std::uint32_t segment_count = 0;
    std::uint32_t segment_count_length = 0;
    std::vector<std::uint8_t> fingerprints;
    std::vector<std::uint64_t> overflow;

    bool empty() const { return fingerprints.empty(); }
    std::size_t size_bytes() const { return fingerprints.size() + overflow.size() * sizeof(std::uint64_t); }

    static ZorFilter8 build(std::span<const std::uint64_t> keys);
    static ZorFilter8 build_terms(const std::vector<std::string>& terms);

    bool contains_hash(std::uint64_t key) const;
    bool contains(std::string_view term) const { return contains_hash(binary_fuse_hash_term(term)); }

    std::vector<std::uint8_t> serialize() const;
    static ZorFilter8 deserialize(std::span<const std::uint8_t> raw);
};

json exact_archive_contract(int file_count, int chunk_count, const std::string& merkle_root, bool encrypted = false);
std::vector<std::string> validate_exact_contract(const json& metadata);

json build_dataset_manifest(const std::vector<FileEntry>& file_entries);
json build_checkpoint_manifest(const std::vector<FileEntry>& file_entries);

std::optional<json> build_context(const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& entries);

std::optional<std::string> hrr_embed_bytes(const std::vector<std::uint8_t>& data);
std::optional<std::string> hrr_bundle_vectors(const std::vector<std::string>& vectors);
std::string hrr_embed_text(const std::string& text);
std::optional<std::string> hrr_bundle_chunk_refs(
    const std::vector<std::string>& chunk_hashes,
    const std::map<std::string, std::string>& chunk_vectors
);
double hrr_similarity(const std::string& left_hex, const std::string& right_hex);
json hrr_search(const json& metadata, const std::string& query, std::size_t limit = 10);

json builtin_registry();
std::optional<json> find_model_by_hash(const std::string& model_hash);
json archive_model_status(const std::string& model_hash);

std::string base64_encode(const std::vector<std::uint8_t>& data);
std::vector<std::uint8_t> base64_decode(const std::string& text);
std::vector<std::uint8_t> pbkdf2_sha256_key(
    const std::string& password,
    const std::vector<std::uint8_t>& salt,
    int iterations = 200000,
    std::size_t key_bytes = 32
);
EncryptionResult aes_256_gcm_encrypt(
    const std::vector<std::uint8_t>& key,
    const std::vector<std::uint8_t>& payload,
    const std::vector<std::uint8_t>& aad,
    const std::vector<std::uint8_t>& nonce
);
std::vector<std::uint8_t> aes_256_gcm_decrypt(
    const std::vector<std::uint8_t>& key,
    const std::vector<std::uint8_t>& ciphertext,
    const std::vector<std::uint8_t>& aad,
    const std::vector<std::uint8_t>& nonce
);

std::vector<std::uint8_t> rans_encode(
    const std::vector<std::uint8_t>& data,
    const std::map<int, std::vector<int>>& cumulative_by_context,
    int start_context = 256,
    int scale_bits = 12
);
std::vector<std::uint8_t> rans_decode(
    const std::vector<std::uint8_t>& payload,
    std::size_t original_size,
    const std::map<int, std::vector<int>>& cumulative_by_context,
    int start_context = 256,
    int scale_bits = 12
);

}  // namespace halo
