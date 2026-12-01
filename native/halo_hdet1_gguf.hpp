#pragma once

#include "halo_hdet1_int.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace halo::hdet1::gguf {

constexpr std::int32_t kTypeF32 = 0;
constexpr std::int32_t kTypeF16 = 1;
constexpr std::int32_t kTypeQ4_0 = 2;
constexpr std::int32_t kTypeQ4_1 = 3;
constexpr std::int32_t kTypeQ8_0 = 8;
constexpr std::int32_t kTypeQ6_K = 14;

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::int32_t type = 0;
    std::uint64_t rel_offset = 0;
    std::uint64_t abs_offset = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t padded_nbytes = 0;
    std::uint64_t elements = 0;
};

struct TokenizerInfo {
    std::string model;
    std::string pre;
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::int64_t bos_id = -1;
    std::int64_t eos_id = -1;
    std::int64_t unk_id = -1;
    std::int64_t pad_id = -1;
    bool add_bos = false;
};

struct ModelConfig {
    std::string architecture;
    std::uint64_t block_count = 0;
    std::uint64_t embedding_length = 0;
    std::uint64_t feed_forward_length = 0;
    std::uint64_t head_count = 0;
    std::uint64_t head_count_kv = 0;
    std::uint64_t rope_dimension_count = 0;
    std::uint32_t rope_freq_base_f32_bits = 0;
    std::uint32_t rms_eps_f32_bits = 0;
    std::uint64_t context_length = 0;
    std::uint64_t vocab_size = 0;
};

struct ModelFile {
    std::string path;
    std::uint32_t version = 0;
    std::uint64_t kv_count = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t alignment = 32;
    std::uint64_t tensor_table_offset = 0;
    std::uint64_t data_offset = 0;
    std::uint64_t file_size = 0;
    ModelConfig config;
    TokenizerInfo tokenizer;
    std::vector<TensorInfo> tensors;
    std::map<std::string, std::size_t> tensor_index;
};

[[nodiscard]] ModelFile read_model_header(const std::string& path);
[[nodiscard]] ModelFile read_model_file(const std::string& path);

struct VocabRowDiff {
    std::string tensor_name;
    std::uint64_t row_id = 0;
    std::string token;
    std::uint64_t bytes_changed = 0;
    std::uint64_t scale_bytes_changed = 0;
    bool scale_only = false;
    bool has_fp16_scale = false;
    std::uint16_t base_scale_fp16 = 0;
    std::uint16_t cand_scale_fp16 = 0;
    std::int64_t scale_ratio_permille = 0;  // e.g. 1625 == 1.625x (pure integer, 0 floats)
};

struct TensorDiffSummary {
    std::string name;
    std::int32_t type = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t bytes_changed = 0;
    std::uint64_t scale_bytes_changed = 0;
    std::uint64_t rows_total = 0;
    std::uint64_t rows_changed = 0;
    bool is_vocab_table = false;
    bool missing_or_resized = false;
};

struct GgufAuditReport {
    std::string base_path;
    std::string cand_path;
    std::string architecture;
    std::uint64_t total_tensors = 0;
    std::uint64_t identical_tensors = 0;
    std::uint64_t modified_tensors = 0;
    std::uint64_t total_tensor_bytes = 0;
    std::uint64_t total_bytes_changed = 0;
    std::uint64_t vocab_bytes_changed = 0;
    std::uint64_t non_vocab_bytes_changed = 0;
    bool header_metadata_changed = false;
    bool tokenizer_changed = false;
    std::string verdict;  // IDENTICAL, SURGICAL_VOCAB_EDIT, SPARSE_LAYER_EDIT, FULL_DIFF
    std::vector<TensorDiffSummary> modified;
    std::vector<VocabRowDiff> vocab_rows;
    std::uint64_t vocab_rows_total_changed = 0;
};

[[nodiscard]] GgufAuditReport audit_gguf_pair(
    const std::string& base_path,
    const std::string& cand_path,
    std::size_t max_vocab_rows = 64
);
[[nodiscard]] const char* ggml_type_name(std::int32_t type) noexcept;
[[nodiscard]] const TensorInfo* find_tensor(const ModelFile& model, const std::string& name);
[[nodiscard]] const TensorInfo& require_tensor(const ModelFile& model, const std::string& name);
[[nodiscard]] intk::Q8_0_Block read_q8_0_block(const ModelFile& model, const TensorInfo& tensor, std::uint64_t block_index);
[[nodiscard]] std::vector<intk::Q8_0_Block> read_q8_0_row(const ModelFile& model, const TensorInfo& tensor, std::uint64_t row);
[[nodiscard]] std::vector<intk::Q8_0_Block> read_q8_0_tensor(const ModelFile& model, const TensorInfo& tensor);
[[nodiscard]] std::vector<std::int16_t> read_f32_tensor_q3_12(const ModelFile& model, const TensorInfo& tensor);
[[nodiscard]] std::vector<std::int32_t> read_f32_tensor_q19_12(const ModelFile& model, const TensorInfo& tensor);
[[nodiscard]] std::vector<std::int16_t> token_embedding_q3_12(const ModelFile& model, std::uint32_t token);
[[nodiscard]] bool has_tied_lm_head(const ModelFile& model);

}  // namespace halo::hdet1::gguf
