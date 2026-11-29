#pragma once

#include "halo_hdet1_gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace halo::hdet1::bpe {

class Tokenizer {
public:
    explicit Tokenizer(const gguf::TokenizerInfo& info);

    [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text, bool parse_special = true) const;
    [[nodiscard]] const std::string& pre_type() const { return pre_; }

private:
    std::string pre_;
    std::int32_t unk_id_ = -1;
    std::vector<std::string> byte_encoder_;
    std::unordered_map<std::string, std::int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_rank_;
    std::vector<std::pair<std::string, std::int32_t>> special_tokens_;
};

[[nodiscard]] std::vector<std::int32_t> encode(const gguf::TokenizerInfo& info, std::string_view text, bool parse_special = true);

// Provably-sound deterministic Canonical BPE Transition Mask (Vieira et al.
// ICML 2025 / Phan et al. ICLR 2025):
// - Level 1 (static_ban_): tokens that can never be produced by normal
//   byte-level BPE + pre-tokenization (special/control tokens, non-self-canonical
//   merge trees, or tokens whose invariant UTF-8 codepoint sequence is always
//   split across >= 2 chunks by the pre-tokenizer).
// - Level 2 (dynamic transition mask u -> v): adjacent token pairs (u, v) that
//   are either impossible across pre-tokenizer chunk boundaries or guaranteed
//   to lie within the same pre-tokenizer chunk while having a higher-priority
//   BPE merge across the (right_spine(u), left_spine(v)) boundary.
class BpeCanonMask {
public:
    struct SpineNode {
        std::uint32_t sym = 0;
        std::int32_t consumed_rank = 0;
    };

    struct ConflictEntry {
        std::int32_t rank = 0;
        std::uint32_t v_packed = 0;  // low 24 bits: token id v; high 8 bits: start-class bit
    };

    explicit BpeCanonMask(const gguf::TokenizerInfo& info);

    [[nodiscard]] std::uint32_t vocab_size() const { return vocab_size_; }
    [[nodiscard]] std::size_t static_banned_count() const { return static_banned_count_; }
    [[nodiscard]] std::size_t multi_space_banned_count() const { return multi_space_banned_count_; }
    [[nodiscard]] std::size_t conflict_entry_count() const { return lc_entries_.size(); }
    [[nodiscard]] const std::uint8_t* static_ban_data() const { return static_ban_.data(); }
    [[nodiscard]] const std::uint8_t* multi_space_ban_data() const { return multi_space_ban_.data(); }
    [[nodiscard]] const std::uint8_t* u_multi_space_end_data() const { return u_multi_space_end_.data(); }
    [[nodiscard]] const std::uint8_t* u_accept_v_mask_data() const { return u_accept_v_mask_.data(); }
    [[nodiscard]] const std::uint32_t* rsp_begin_data() const { return rsp_begin_.data(); }
    [[nodiscard]] std::size_t rsp_begin_size() const { return rsp_begin_.size(); }
    [[nodiscard]] const SpineNode* rsp_nodes_data() const { return rsp_nodes_.data(); }
    [[nodiscard]] std::size_t rsp_nodes_size() const { return rsp_nodes_.size(); }
    [[nodiscard]] const std::uint32_t* lc_begin_data() const { return lc_begin_.data(); }
    [[nodiscard]] std::size_t lc_begin_size() const { return lc_begin_.size(); }
    [[nodiscard]] const ConflictEntry* lc_entries_data() const { return lc_entries_.data(); }
    [[nodiscard]] std::size_t lc_entries_size() const { return lc_entries_.size(); }

    [[nodiscard]] bool is_static_banned(std::uint32_t v) const {
        return v >= vocab_size_ || static_ban_[v] != 0u;
    }

    // Fills `out_banned[0..n)` with 1 for tokens provably unreachable at the
    // current step given previous block token `prev_tok` (-1 at block start),
    // and 0 for reachable tokens. Returns the number of banned tokens in [0, n).
    std::size_t fill_banned(std::int32_t prev_tok, std::uint8_t* out_banned, std::size_t n) const;

    // Point query for testing and sequence verification.
    [[nodiscard]] bool is_banned(std::int32_t prev_tok, std::int32_t v) const;

    // Verifies that every token in `tokens` is unbanned under block-reset
    // transitions (resets prev_tok = -1 every `block_tokens` when > 0).
    [[nodiscard]] bool verify_sequence(const std::vector<std::int32_t>& tokens, std::size_t block_tokens = 0) const;

private:
    std::uint32_t vocab_size_ = 0;
    std::size_t static_banned_count_ = 0;
    std::size_t multi_space_banned_count_ = 0;
    std::vector<std::uint8_t> static_ban_;
    std::vector<std::uint8_t> multi_space_ban_;
    std::vector<std::uint8_t> u_multi_space_end_;
    std::vector<std::uint8_t> u_accept_v_mask_;
    std::vector<std::uint32_t> rsp_begin_;
    std::vector<SpineNode> rsp_nodes_;
    std::vector<std::uint32_t> lc_begin_;
    std::vector<ConflictEntry> lc_entries_;
};

void register_tokenizer_info(const gguf::TokenizerInfo& info);

[[nodiscard]] const BpeCanonMask* find_or_build_canon_mask(
    const std::vector<std::string>& vocab,
    const std::string& model_path = {});

}  // namespace halo::hdet1::bpe
