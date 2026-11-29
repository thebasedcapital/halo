#include "halo_hdet1_bpe.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace halo::hdet1::bpe {
namespace {

constexpr std::int32_t kInfRank = 0x3fffffff;
constexpr std::uint8_t kVStartLetter = 1u << 0;
constexpr std::uint8_t kVStartPunct = 1u << 1;
constexpr std::uint8_t kVStart2Space = 1u << 2;
constexpr std::uint8_t kVStartNumber = 1u << 3;

struct Codepoint {
    std::uint32_t value = 0;
    std::size_t begin = 0;
    std::size_t end = 0;
};

[[nodiscard]] std::string utf8(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ffu) {
        out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0xffffu) {
        out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else if (cp <= 0x10ffffu) {
        out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else {
        throw std::runtime_error("invalid Unicode codepoint");
    }
    return out;
}

[[nodiscard]] std::vector<std::string> make_byte_encoder() {
    std::array<bool, 256> direct{};
    for (int ch = 0x21; ch <= 0x7e; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xa1; ch <= 0xac; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xae; ch <= 0xff; ++ch) direct[static_cast<std::size_t>(ch)] = true;

    std::vector<std::string> out(256);
    std::uint32_t extra = 0;
    for (std::uint32_t ch = 0; ch < 256; ++ch) {
        out[ch] = direct[ch] ? utf8(ch) : utf8(256u + extra++);
    }
    return out;
}

[[nodiscard]] std::vector<Codepoint> decode_utf8(std::string_view text) {
    std::vector<Codepoint> out;
    for (std::size_t i = 0; i < text.size();) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        std::uint32_t cp = b0;
        std::size_t n = 1;
        if ((b0 & 0xe0u) == 0xc0u && i + 1 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            if ((b1 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x1fu) << 6u) | (b1 & 0x3fu);
                n = 2;
            }
        } else if ((b0 & 0xf0u) == 0xe0u && i + 2 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            if ((b1 & 0xc0u) == 0x80u && (b2 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x0fu) << 12u) | ((b1 & 0x3fu) << 6u) | (b2 & 0x3fu);
                n = 3;
            }
        } else if ((b0 & 0xf8u) == 0xf0u && i + 3 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            const auto b3 = static_cast<unsigned char>(text[i + 3]);
            if ((b1 & 0xc0u) == 0x80u && (b2 & 0xc0u) == 0x80u && (b3 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x07u) << 18u) | ((b1 & 0x3fu) << 12u) | ((b2 & 0x3fu) << 6u) | (b3 & 0x3fu);
                n = 4;
            }
        }
        out.push_back({cp, i, i + n});
        i += n;
    }
    return out;
}

[[nodiscard]] bool is_space(std::uint32_t cp) {
    return cp == ' ' || (cp >= 0x09u && cp <= 0x0du) || cp == 0x85u || cp == 0xa0u;
}

[[nodiscard]] bool is_number(std::uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

[[nodiscard]] bool is_letter(std::uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    return cp >= 0x80u && !is_space(cp) && !is_number(cp);
}

[[nodiscard]] bool is_punct(std::uint32_t cp) {
    return !is_space(cp) && !is_letter(cp) && !is_number(cp);
}

[[nodiscard]] std::size_t utf8_expected_len(unsigned char b0) {
    if ((b0 & 0x80u) == 0u) return 1u;
    if ((b0 & 0xe0u) == 0xc0u) return 2u;
    if ((b0 & 0xf0u) == 0xe0u) return 3u;
    if ((b0 & 0xf8u) == 0xf0u) return 4u;
    return 1u;
}

void push_span(std::vector<std::string_view>& out, std::string_view text, const std::vector<Codepoint>& cps, std::size_t begin, std::size_t end) {
    if (begin < end) out.emplace_back(text.data() + cps[begin].begin, cps[end - 1].end - cps[begin].begin);
}

void gpt2_split(std::vector<std::string_view>& out, std::string_view text, const std::vector<Codepoint>& cps, std::size_t begin, std::size_t end) {
    std::size_t token_begin = begin;
    auto add = [&](std::size_t pos) {
        push_span(out, text, cps, token_begin, pos);
        token_begin = pos;
    };

    for (std::size_t pos = begin; pos < end;) {
        const auto cp = cps[pos].value;
        if (cp == '\'' && pos + 1 < end) {
            const auto n1 = cps[pos + 1].value;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                add(pos + 2);
                pos = token_begin;
                continue;
            }
            if (pos + 2 < end) {
                const auto n2 = cps[pos + 2].value;
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    add(pos + 3);
                    pos = token_begin;
                    continue;
                }
            }
        }

        const bool has_space_prefix = cp == ' ' && pos + 1 < end;
        const auto next_cp = has_space_prefix ? cps[pos + 1].value : cp;
        if (is_letter(next_cp)) {
            pos += has_space_prefix ? 1u : 0u;
            while (pos < end && is_letter(cps[pos].value)) ++pos;
            add(pos);
            continue;
        }
        if (is_number(next_cp)) {
            pos += has_space_prefix ? 1u : 0u;
            while (pos < end && is_number(cps[pos].value)) ++pos;
            add(pos);
            continue;
        }
        if (!is_space(next_cp) && !is_letter(next_cp) && !is_number(next_cp)) {
            pos += has_space_prefix ? 1u : 0u;
            while (pos < end && !is_space(cps[pos].value) && !is_letter(cps[pos].value) && !is_number(cps[pos].value)) ++pos;
            add(pos);
            continue;
        }

        std::size_t spaces = 0;
        while (pos + spaces < end && is_space(cps[pos + spaces].value)) ++spaces;
        if (spaces > 1 && pos + spaces < end) {
            pos += spaces - 1;
            add(pos);
            continue;
        }
        if (spaces > 0) {
            pos += spaces;
            add(pos);
            continue;
        }
        add(++pos);
        pos = token_begin;
    }
}

[[nodiscard]] std::vector<std::string_view> pretokenize(std::string_view text, const std::string& pre) {
    const auto cps = decode_utf8(text);
    std::vector<std::string_view> out;
    if (cps.empty()) return out;

    const bool split_digits = (pre == "smollm" || pre == "qwen2");
    std::size_t run = 0;
    for (std::size_t i = 0; i < cps.size(); ++i) {
        if (!split_digits || !is_number(cps[i].value)) continue;
        gpt2_split(out, text, cps, run, i);
        push_span(out, text, cps, i, i + 1);
        run = i + 1;
    }
    gpt2_split(out, text, cps, run, cps.size());
    return out;
}

[[nodiscard]] std::string rank_key(const std::string& left, const std::string& right) {
    std::string key;
    key.reserve(left.size() + right.size() + 1);
    key += left;
    key.push_back('\0');
    key += right;
    return key;
}

[[nodiscard]] std::pair<std::string, std::string> split_merge(const std::string& merge) {
    const auto sep = merge.find(' ');
    if (sep == std::string::npos) throw std::runtime_error("BPE merge is missing separator");
    return {merge.substr(0, sep), merge.substr(sep + 1)};
}

void append_encoded_word(std::vector<std::int32_t>& out,
                         std::string_view word,
                         const std::vector<std::string>& byte_encoder,
                         const std::unordered_map<std::string, std::int32_t>& token_to_id,
                         const std::unordered_map<std::string, int>& merge_rank,
                         std::int32_t unk_id) {
    std::vector<std::string> symbols;
    symbols.reserve(word.size());
    for (const auto byte : word) symbols.push_back(byte_encoder[static_cast<unsigned char>(byte)]);

    // ponytail: O(n^2) merge scan is fine for bounded HDET1 smoke/golden text; heap it if enwik8 profiling says so.
    for (;;) {
        int best_rank = -1;
        std::size_t best = 0;
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto found = merge_rank.find(rank_key(symbols[i], symbols[i + 1]));
            if (found != merge_rank.end() && (best_rank < 0 || found->second < best_rank)) {
                best_rank = found->second;
                best = i;
            }
        }
        if (best_rank < 0) break;
        symbols[best] += symbols[best + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best + 1));
    }

    for (const auto& symbol : symbols) {
        const auto token = token_to_id.find(symbol);
        if (token != token_to_id.end()) {
            out.push_back(token->second);
            continue;
        }
        for (const auto byte : symbol) {
            const auto fallback = token_to_id.find(std::string(1, byte));
            if (fallback != token_to_id.end()) out.push_back(fallback->second);
            else if (unk_id >= 0) out.push_back(unk_id);
        }
    }
}

}  // namespace

Tokenizer::Tokenizer(const gguf::TokenizerInfo& info)
    : pre_(info.pre), unk_id_(static_cast<std::int32_t>(info.unk_id)), byte_encoder_(make_byte_encoder()) {
    if (info.model != "gpt2") throw std::runtime_error("HDET1 BPE expected tokenizer.ggml.model=gpt2");
    token_to_id_.reserve(info.tokens.size() * 2);
    for (std::size_t i = 0; i < info.tokens.size(); ++i) {
        token_to_id_.emplace(info.tokens[i], static_cast<std::int32_t>(i));
    }

    std::unordered_set<std::int32_t> byte_ids;
    for (const auto& piece : byte_encoder_) {
        const auto found = token_to_id_.find(piece);
        if (found != token_to_id_.end()) byte_ids.insert(found->second);
    }
    const auto first_byte = byte_ids.empty() ? 0 : *std::min_element(byte_ids.begin(), byte_ids.end());
    for (std::int32_t i = 0; i < first_byte; ++i) special_tokens_.push_back({info.tokens[static_cast<std::size_t>(i)], i});
    std::sort(special_tokens_.begin(), special_tokens_.end(), [](const auto& left, const auto& right) {
        return left.first.size() > right.first.size();
    });

    merge_rank_.reserve(info.merges.size() * 2);
    for (std::size_t i = 0; i < info.merges.size(); ++i) {
        const auto [left, right] = split_merge(info.merges[i]);
        merge_rank_.emplace(rank_key(left, right), static_cast<int>(i));
    }
    register_tokenizer_info(info);
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<std::int32_t> out;
    if (text.empty()) return out;

    auto append_text = [&](std::string_view part) {
        for (const auto word : pretokenize(part, pre_)) {
            append_encoded_word(out, word, byte_encoder_, token_to_id_, merge_rank_, unk_id_);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        append_text(text);
        return out;
    }

    std::size_t normal_begin = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto matched = std::find_if(special_tokens_.begin(), special_tokens_.end(), [&](const auto& special) {
            return special.first.size() <= text.size() - pos && text.substr(pos, special.first.size()) == special.first;
        });
        if (matched == special_tokens_.end()) {
            ++pos;
            continue;
        }
        append_text(text.substr(normal_begin, pos - normal_begin));
        out.push_back(matched->second);
        pos += matched->first.size();
        normal_begin = pos;
    }
    append_text(text.substr(normal_begin));
    return out;
}

std::vector<std::int32_t> encode(const gguf::TokenizerInfo& info, std::string_view text, bool parse_special) {
    return Tokenizer(info).encode(text, parse_special);
}

namespace {

// Open-addressed power-of-2 integer pair table mapping (left_id, right_id) -> (rank, merged_id).
class IntMergeTable {
public:
    struct Slot {
        std::uint64_t key = ~std::uint64_t{0};
        std::int32_t rank = -1;
        std::int32_t merged_id = -1;
    };

    explicit IntMergeTable(std::size_t expected) {
        std::size_t cap = 1024u;
        while (cap < expected * 2u) cap <<= 1u;
        mask_ = cap - 1u;
        slots_.resize(cap);
    }

    void insert(std::uint32_t left, std::uint32_t right, std::int32_t rank, std::int32_t merged_id) {
        const std::uint64_t key = (static_cast<std::uint64_t>(left) << 32u) | static_cast<std::uint64_t>(right);
        std::size_t idx = hash(key) & mask_;
        for (;;) {
            if (slots_[idx].key == ~std::uint64_t{0}) {
                slots_[idx] = Slot{key, rank, merged_id};
                return;
            }
            if (slots_[idx].key == key) return;
            idx = (idx + 1u) & mask_;
        }
    }

    [[nodiscard]] const Slot* find(std::uint32_t left, std::uint32_t right) const {
        const std::uint64_t key = (static_cast<std::uint64_t>(left) << 32u) | static_cast<std::uint64_t>(right);
        std::size_t idx = hash(key) & mask_;
        for (;;) {
            if (slots_[idx].key == key) return &slots_[idx];
            if (slots_[idx].key == ~std::uint64_t{0}) return nullptr;
            idx = (idx + 1u) & mask_;
        }
    }

private:
    static std::size_t hash(std::uint64_t k) {
        k ^= k >> 33u;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33u;
        return static_cast<std::size_t>(k);
    }

    std::size_t mask_ = 0;
    std::vector<Slot> slots_;
};

[[nodiscard]] std::array<std::int16_t, 512> make_cp_to_byte_table() {
    std::array<std::int16_t, 512> table{};
    table.fill(-1);
    std::array<bool, 256> direct{};
    for (int ch = 0x21; ch <= 0x7e; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xa1; ch <= 0xac; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xae; ch <= 0xff; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    std::uint32_t extra = 0;
    for (std::uint32_t ch = 0; ch < 256u; ++ch) {
        const std::uint32_t cp = direct[ch] ? ch : (256u + extra++);
        if (cp < table.size()) table[cp] = static_cast<std::int16_t>(ch);
    }
    return table;
}

[[nodiscard]] bool decode_byte_piece_fast(std::string_view piece,
                                          const std::array<std::int16_t, 512>& cp_to_byte,
                                          std::string& raw_out) {
    raw_out.clear();
    if (piece.empty()) return false;
    raw_out.reserve(piece.size());
    for (std::size_t pos = 0; pos < piece.size();) {
        const auto b0 = static_cast<unsigned char>(piece[pos]);
        std::uint32_t cp = b0;
        std::size_t n = 1u;
        if ((b0 & 0x80u) == 0u) {
            cp = b0;
            n = 1u;
        } else if ((b0 & 0xe0u) == 0xc0u && pos + 1u < piece.size()) {
            const auto b1 = static_cast<unsigned char>(piece[pos + 1u]);
            if ((b1 & 0xc0u) != 0x80u) return false;
            cp = ((static_cast<std::uint32_t>(b0) & 0x1fu) << 6u) | (static_cast<std::uint32_t>(b1) & 0x3fu);
            n = 2u;
        } else {
            return false;
        }
        if (cp >= cp_to_byte.size() || cp_to_byte[cp] < 0) return false;
        raw_out.push_back(static_cast<char>(static_cast<unsigned char>(cp_to_byte[cp])));
        pos += n;
    }
    return !raw_out.empty();
}

void decode_utf8_into(std::string_view text, std::vector<Codepoint>& out) {
    out.clear();
    for (std::size_t i = 0; i < text.size();) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        std::uint32_t cp = b0;
        std::size_t n = 1;
        if ((b0 & 0xe0u) == 0xc0u && i + 1 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            if ((b1 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x1fu) << 6u) | (b1 & 0x3fu);
                n = 2;
            }
        } else if ((b0 & 0xf0u) == 0xe0u && i + 2 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            if ((b1 & 0xc0u) == 0x80u && (b2 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x0fu) << 12u) | ((b1 & 0x3fu) << 6u) | (b2 & 0x3fu);
                n = 3;
            }
        } else if ((b0 & 0xf8u) == 0xf0u && i + 3 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            const auto b2 = static_cast<unsigned char>(text[i + 2]);
            const auto b3 = static_cast<unsigned char>(text[i + 3]);
            if ((b1 & 0xc0u) == 0x80u && (b2 & 0xc0u) == 0x80u && (b3 & 0xc0u) == 0x80u) {
                cp = ((b0 & 0x07u) << 18u) | ((b1 & 0x3fu) << 12u) | ((b2 & 0x3fu) << 6u) | (b3 & 0x3fu);
                n = 4;
            }
        }
        out.push_back({cp, i, i + n});
        i += n;
    }
}

[[nodiscard]] bool end_cp_invariant(const std::string& raw, const std::vector<Codepoint>& cps) {
    if (raw.empty() || cps.empty()) return false;
    const auto& last = cps.back();
    const auto b0 = static_cast<unsigned char>(raw[last.begin]);
    return ((b0 & 0xc0u) != 0x80u) && ((last.end - last.begin) == utf8_expected_len(b0));
}

[[nodiscard]] bool start_cp_invariant(const std::string& raw, const std::vector<Codepoint>& cps) {
    if (raw.empty() || cps.empty()) return false;
    const auto& first = cps.front();
    const auto b0 = static_cast<unsigned char>(raw[0]);
    const std::size_t exp = utf8_expected_len(b0);
    if ((first.end - first.begin) == exp) return true;
    for (std::size_t k = 1u; k < raw.size(); ++k) {
        if ((static_cast<unsigned char>(raw[k]) & 0xc0u) != 0x80u) return true;
    }
    return false;
}

[[nodiscard]] bool second_cp_invariant(const std::string& raw, const std::vector<Codepoint>& cps) {
    if (cps.size() < 2u) return false;
    const auto& sec = cps[1];
    const auto b1 = static_cast<unsigned char>(raw[sec.begin]);
    const std::size_t exp = utf8_expected_len(b1);
    if ((sec.end - sec.begin) == exp) return true;
    for (std::size_t k = sec.begin + 1u; k < raw.size(); ++k) {
        if ((static_cast<unsigned char>(raw[k]) & 0xc0u) != 0x80u) return true;
    }
    return false;
}

[[nodiscard]] bool all_cps_invariant(const std::string& raw, const std::vector<Codepoint>& cps) {
    if (raw.empty() || cps.empty()) return false;
    const auto b0 = static_cast<unsigned char>(raw[0]);
    return ((b0 & 0xc0u) != 0x80u) && end_cp_invariant(raw, cps);
}

[[nodiscard]] bool is_contraction_subslice(std::string_view raw) {
    static constexpr std::array<std::string_view, 7> kContractions = {
        "'s", "'t", "'m", "'d", "'re", "'ve", "'ll"
    };
    for (const auto c : kContractions) {
        if (c.find(raw) != std::string_view::npos) return true;
    }
    return false;
}

[[nodiscard]] bool can_fit_in_single_chunk(const std::string& raw,
                                           const std::vector<Codepoint>& cps,
                                           bool smollm) {
    if (!all_cps_invariant(raw, cps)) return true;
    if (is_contraction_subslice(raw)) return true;
    if (cps.size() <= 1u) return true;
    if (smollm) {
        for (const auto& cp : cps) {
            if (is_number(cp.value)) return false;
        }
    }
    const auto c0 = cps[0].value;
    if (c0 == ' ' || is_letter(c0)) {
        bool all_let = true;
        for (std::size_t i = 1u; i < cps.size(); ++i) {
            if (!is_letter(cps[i].value)) {
                all_let = false;
                break;
            }
        }
        if (all_let) return true;
    }
    if (!smollm && (c0 == ' ' || is_number(c0))) {
        bool all_num = true;
        for (std::size_t i = 1u; i < cps.size(); ++i) {
            if (!is_number(cps[i].value)) {
                all_num = false;
                break;
            }
        }
        if (all_num) return true;
    }
    if (c0 == ' ' || is_punct(c0)) {
        bool all_p = true;
        for (std::size_t i = 1u; i < cps.size(); ++i) {
            if (!is_punct(cps[i].value)) {
                all_p = false;
                break;
            }
        }
        if (all_p) return true;
    }
    bool all_sp = true;
    for (const auto& cp : cps) {
        if (!is_space(cp.value)) {
            all_sp = false;
            break;
        }
    }
    return all_sp;
}

[[nodiscard]] std::uint64_t vocab_fingerprint(const std::vector<std::string>& tokens) {
    std::uint64_t h = 14695981039346656037ULL ^ static_cast<std::uint64_t>(tokens.size());
    for (const auto& s : tokens) {
        h ^= static_cast<std::uint64_t>(s.size()) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
        for (unsigned char c : s) {
            h ^= static_cast<std::uint64_t>(c);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

std::mutex g_canon_mutex;
std::unordered_map<std::uint64_t, gguf::TokenizerInfo> g_registered_infos;
std::unordered_map<std::uint64_t, std::unique_ptr<BpeCanonMask>> g_cached_masks;
const std::string* g_fast_vocab_ptr = nullptr;
std::size_t g_fast_vocab_size = 0;
const BpeCanonMask* g_fast_mask_ptr = nullptr;

}  // namespace

BpeCanonMask::BpeCanonMask(const gguf::TokenizerInfo& info)
    : vocab_size_(static_cast<std::uint32_t>(info.tokens.size())),
      static_ban_(vocab_size_, 0u),
      multi_space_ban_(vocab_size_, 0u),
      u_multi_space_end_(vocab_size_, 0u),
      u_accept_v_mask_(vocab_size_, 0u),
      rsp_begin_(static_cast<std::size_t>(vocab_size_) + 1u, 0u),
      lc_begin_(static_cast<std::size_t>(vocab_size_) + 1u, 0u) {
    if (vocab_size_ == 0u) return;

    const bool smollm = (info.pre == "smollm");
    const auto cp_to_byte = make_cp_to_byte_table();

    // Decode all token strings to raw byte sequences in O(total_chars) with zero hash lookups,
    // and map raw byte sequences to token IDs using a flat open-addressed string_view table.
    std::vector<std::string> raw_toks(vocab_size_);
    std::vector<std::uint8_t> raw_valid(vocab_size_, 0u);
    std::size_t str_tab_cap = 1024u;
    while (str_tab_cap < static_cast<std::size_t>(vocab_size_) * 2u) str_tab_cap <<= 1u;
    const std::size_t str_tab_mask = str_tab_cap - 1u;
    std::vector<std::int32_t> raw_to_id_slots(str_tab_cap, -1);
    auto hash_sv = [](std::string_view sv) -> std::size_t {
        std::uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : sv) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return static_cast<std::size_t>(h);
    };
    auto find_raw_id = [&](std::string_view sv) -> std::int32_t {
        std::size_t idx = hash_sv(sv) & str_tab_mask;
        for (;;) {
            const std::int32_t id = raw_to_id_slots[idx];
            if (id < 0) return -1;
            if (raw_toks[static_cast<std::size_t>(id)] == sv) return id;
            idx = (idx + 1u) & str_tab_mask;
        }
    };

    std::array<std::int32_t, 256> byte_tok_id{};
    byte_tok_id.fill(-1);

    for (std::uint32_t u = 0; u < vocab_size_; ++u) {
        if (!decode_byte_piece_fast(info.tokens[u], cp_to_byte, raw_toks[u])) {
            static_ban_[u] = 1u;
            continue;
        }
        std::size_t idx = hash_sv(raw_toks[u]) & str_tab_mask;
        bool duplicate = false;
        for (;;) {
            const std::int32_t cur = raw_to_id_slots[idx];
            if (cur < 0) {
                raw_to_id_slots[idx] = static_cast<std::int32_t>(u);
                break;
            }
            if (raw_toks[static_cast<std::size_t>(cur)] == raw_toks[u]) {
                duplicate = true;
                break;
            }
            idx = (idx + 1u) & str_tab_mask;
        }
        if (duplicate) {
            static_ban_[u] = 1u;
            continue;
        }
        raw_valid[u] = 1u;
        if (raw_toks[u].size() == 1u) {
            byte_tok_id[static_cast<unsigned char>(raw_toks[u][0])] = static_cast<std::int32_t>(u);
        }
    }

    struct MergeTriplet {
        std::uint32_t left = 0;
        std::uint32_t right = 0;
        std::uint32_t merged = 0;
        std::int32_t rank = 0;
    };
    std::vector<MergeTriplet> valid_merges;
    valid_merges.reserve(info.merges.size());
    IntMergeTable merge_table(std::max<std::size_t>(16u, info.merges.size()));

    std::string l_raw;
    std::string r_raw;
    std::string m_raw;
    for (std::size_t r = 0; r < info.merges.size(); ++r) {
        const auto& m_str = info.merges[r];
        const auto sep = m_str.find(' ');
        if (sep == std::string::npos) throw std::runtime_error("BPE merge is missing separator");
        const std::string_view l_sv(m_str.data(), sep);
        const std::string_view r_sv(m_str.data() + sep + 1u, m_str.size() - sep - 1u);
        if (!decode_byte_piece_fast(l_sv, cp_to_byte, l_raw) ||
            !decode_byte_piece_fast(r_sv, cp_to_byte, r_raw)) {
            continue;
        }
        const std::int32_t lid_i = find_raw_id(l_raw);
        const std::int32_t rid_i = find_raw_id(r_raw);
        if (lid_i < 0 || rid_i < 0) continue;
        m_raw.clear();
        m_raw.reserve(l_raw.size() + r_raw.size());
        m_raw += l_raw;
        m_raw += r_raw;
        const std::int32_t mid_i = find_raw_id(m_raw);
        if (mid_i < 0) continue;
        const auto lid = static_cast<std::uint32_t>(lid_i);
        const auto rid = static_cast<std::uint32_t>(rid_i);
        const auto mid = static_cast<std::uint32_t>(mid_i);
        const auto rank = static_cast<std::int32_t>(r);
        merge_table.insert(lid, rid, rank, mid_i);
        valid_merges.push_back(MergeTriplet{lid, rid, mid, rank});
    }

    // Build exact left and right spines via O(V) merge-tree DP (with fallback
    // simulation for any non-topological token).
    static constexpr std::size_t kMaxSpine = 16u;
    struct FixedSpine {
        std::uint8_t len = 0;
        std::array<SpineNode, kMaxSpine> nodes{};
    };
    std::vector<FixedSpine> left_spines(vocab_size_);
    std::vector<FixedSpine> right_spines(vocab_size_);
    std::vector<std::uint8_t> tree_built(vocab_size_, 0u);

    for (std::size_t b = 0; b < 256u; ++b) {
        if (byte_tok_id[b] >= 0) {
            const auto uid = static_cast<std::uint32_t>(byte_tok_id[b]);
            left_spines[uid].len = 1u;
            left_spines[uid].nodes[0] = SpineNode{uid, kInfRank};
            right_spines[uid].len = 1u;
            right_spines[uid].nodes[0] = SpineNode{uid, kInfRank};
            tree_built[uid] = 1u;
        }
    }

    for (const auto& m : valid_merges) {
        if (tree_built[m.merged] != 0u) continue;
        if (tree_built[m.left] != 0u && tree_built[m.right] != 0u &&
            left_spines[m.left].len < kMaxSpine && right_spines[m.right].len < kMaxSpine) {
            // Verify no cross-boundary spine merge beats m.rank
            bool canonical = true;
            const auto& rs_l = right_spines[m.left];
            const auto& ls_r = left_spines[m.right];
            for (std::uint8_t i = 0; i < rs_l.len && canonical; ++i) {
                for (std::uint8_t j = 0; j < ls_r.len; ++j) {
                    if (i + 1u == rs_l.len && j + 1u == ls_r.len) continue;
                    const auto* slot = merge_table.find(rs_l.nodes[i].sym, ls_r.nodes[j].sym);
                    if (slot != nullptr && slot->rank < rs_l.nodes[i].consumed_rank &&
                        slot->rank <= ls_r.nodes[j].consumed_rank && slot->rank < m.rank) {
                        canonical = false;
                        break;
                    }
                }
            }
            if (canonical) {
                auto& dst_l = left_spines[m.merged];
                dst_l = left_spines[m.left];
                dst_l.nodes[dst_l.len - 1u].consumed_rank = m.rank;
                dst_l.nodes[dst_l.len++] = SpineNode{m.merged, kInfRank};

                auto& dst_r = right_spines[m.merged];
                dst_r = right_spines[m.right];
                dst_r.nodes[dst_r.len - 1u].consumed_rank = m.rank;
                dst_r.nodes[dst_r.len++] = SpineNode{m.merged, kInfRank};
                tree_built[m.merged] = 1u;
            }
        }
    }

    std::vector<std::uint32_t> syms;
    syms.reserve(64u);
    std::vector<Codepoint> cps;
    cps.reserve(32u);

    // Identify tokens that can end one of the 7 apostrophe contraction chunks.
    std::vector<std::uint8_t> is_contraction_end(vocab_size_, 0u);
    static constexpr std::array<std::string_view, 7> kContractions = {
        "'s", "'t", "'m", "'d", "'re", "'ve", "'ll"
    };
    for (const auto c_word : kContractions) {
        syms.clear();
        bool ok = true;
        for (unsigned char b : c_word) {
            if (byte_tok_id[b] < 0) {
                ok = false;
                break;
            }
            syms.push_back(static_cast<std::uint32_t>(byte_tok_id[b]));
        }
        if (!ok || syms.empty()) continue;
        while (syms.size() > 1u) {
            std::int32_t best_rank = -1;
            std::uint32_t best_merged = 0;
            std::size_t best_i = 0;
            for (std::size_t i = 0; i + 1u < syms.size(); ++i) {
                const auto* slot = merge_table.find(syms[i], syms[i + 1u]);
                if (slot != nullptr && (best_rank < 0 || slot->rank < best_rank)) {
                    best_rank = slot->rank;
                    best_merged = static_cast<std::uint32_t>(slot->merged_id);
                    best_i = i;
                }
            }
            if (best_rank < 0) break;
            syms[best_i] = best_merged;
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_i + 1u));
        }
        if (!syms.empty() && syms.back() < vocab_size_) {
            is_contraction_end[syms.back()] = 1u;
        }
    }

    std::vector<std::uint8_t> v_start_mask(vocab_size_, 0u);
    static_banned_count_ = 0;
    for (std::uint32_t u = 0; u < vocab_size_; ++u) {
        if (static_ban_[u] != 0u || tree_built[u] == 0u) {
            static_ban_[u] = 1u;
            ++static_banned_count_;
            continue;
        }
        const auto& raw = raw_toks[u];
        decode_utf8_into(raw, cps);
        if (!can_fit_in_single_chunk(raw, cps, smollm)) {
            static_ban_[u] = 1u;
            ++static_banned_count_;
            continue;
        }

        if (end_cp_invariant(raw, cps)) {
            const std::uint32_t last_cp = cps.back().value;
            if (is_letter(last_cp) && !is_contraction_end[u]) {
                u_accept_v_mask_[u] |= kVStartLetter;
            } else if (is_punct(last_cp)) {
                u_accept_v_mask_[u] |= kVStartPunct;
            } else if (!smollm && is_number(last_cp)) {
                u_accept_v_mask_[u] |= kVStartNumber;
            } else if (is_space(last_cp)) {
                u_accept_v_mask_[u] |= kVStart2Space;
                if (raw.size() == 1u && raw[0] == ' ') {
                    u_accept_v_mask_[u] |= kVStartLetter | kVStartPunct | (smollm ? 0u : kVStartNumber);
                } else if (cps.size() >= 2u && (static_cast<unsigned char>(raw[0]) & 0xc0u) != 0x80u) {
                    u_multi_space_end_[u] = 1u;
                }
            }
        }

        if (start_cp_invariant(raw, cps)) {
            const std::uint32_t first_cp = cps.front().value;
            if (is_letter(first_cp)) {
                v_start_mask[u] = kVStartLetter;
            } else if (is_punct(first_cp)) {
                v_start_mask[u] = kVStartPunct;
            } else if (!smollm && is_number(first_cp)) {
                v_start_mask[u] = kVStartNumber;
            } else if (is_space(first_cp) && cps.size() >= 2u &&
                       second_cp_invariant(raw, cps) && is_space(cps[1].value)) {
                v_start_mask[u] = kVStart2Space;
            }
        }
    }

    multi_space_banned_count_ = 0;
    for (std::uint32_t v = 0; v < vocab_size_; ++v) {
        if (static_ban_[v] != 0u || (v_start_mask[v] & (kVStartLetter | kVStartPunct)) != 0u) {
            multi_space_ban_[v] = 1u;
            ++multi_space_banned_count_;
        }
    }

    // Flatten right spines into CSR arrays.
    std::uint32_t total_rsp = 0;
    for (std::uint32_t u = 0; u < vocab_size_; ++u) {
        rsp_begin_[u] = total_rsp;
        if (static_ban_[u] == 0u) total_rsp += right_spines[u].len;
    }
    rsp_begin_[vocab_size_] = total_rsp;
    rsp_nodes_.resize(total_rsp);
    for (std::uint32_t u = 0; u < vocab_size_; ++u) {
        if (static_ban_[u] != 0u) continue;
        std::uint32_t pos = rsp_begin_[u];
        for (std::uint8_t i = 0; i < right_spines[u].len; ++i) {
            rsp_nodes_[pos++] = right_spines[u].nodes[i];
        }
    }

    // Build CSR left_occ[B] = list of (v, consumed_rank) for tokens v with v_start_mask[v] != 0.
    std::vector<std::uint32_t> lo_begin(static_cast<std::size_t>(vocab_size_) + 1u, 0u);
    for (std::uint32_t v = 0; v < vocab_size_; ++v) {
        if (static_ban_[v] != 0u || v_start_mask[v] == 0u) continue;
        for (std::uint8_t i = 0; i < left_spines[v].len; ++i) {
            ++lo_begin[left_spines[v].nodes[i].sym + 1u];
        }
    }
    for (std::uint32_t i = 0; i < vocab_size_; ++i) lo_begin[i + 1u] += lo_begin[i];
    std::vector<SpineNode> lo_nodes(lo_begin[vocab_size_]);
    std::vector<std::uint32_t> lo_write = lo_begin;
    for (std::uint32_t v = 0; v < vocab_size_; ++v) {
        if (static_ban_[v] != 0u || v_start_mask[v] == 0u) continue;
        for (std::uint8_t i = 0; i < left_spines[v].len; ++i) {
            const auto& node = left_spines[v].nodes[i];
            lo_nodes[lo_write[node.sym]++] = SpineNode{v, node.consumed_rank};
        }
    }

    // Pass 1 over valid_merges (in ascending rank order): count conflict entries per left symbol A.
    for (const auto& m : valid_merges) {
        if (static_ban_[m.left] != 0u) continue;
        const std::uint32_t b_beg = lo_begin[m.right];
        const std::uint32_t b_end = lo_begin[m.right + 1u];
        for (std::uint32_t idx = b_beg; idx < b_end; ++idx) {
            if (m.rank <= lo_nodes[idx].consumed_rank) {
                ++lc_begin_[m.left + 1u];
            }
        }
    }
    for (std::uint32_t i = 0; i < vocab_size_; ++i) lc_begin_[i + 1u] += lc_begin_[i];
    lc_entries_.resize(lc_begin_[vocab_size_]);
    std::vector<std::uint32_t> lc_write = lc_begin_;

    // Pass 2: populate lc_entries_ (already sorted by rank ascending because valid_merges is in rank order).
    for (const auto& m : valid_merges) {
        if (static_ban_[m.left] != 0u) continue;
        const std::uint32_t b_beg = lo_begin[m.right];
        const std::uint32_t b_end = lo_begin[m.right + 1u];
        for (std::uint32_t idx = b_beg; idx < b_end; ++idx) {
            if (m.rank <= lo_nodes[idx].consumed_rank) {
                const std::uint32_t v = lo_nodes[idx].sym;
                const std::uint32_t packed = (v & 0x00ffffffu) | (static_cast<std::uint32_t>(v_start_mask[v]) << 24u);
                lc_entries_[lc_write[m.left]++] = ConflictEntry{m.rank, packed};
            }
        }
    }
}

std::size_t BpeCanonMask::fill_banned(std::int32_t prev_tok, std::uint8_t* out_banned, std::size_t n) const {
    const std::size_t copy_n = std::min<std::size_t>(n, vocab_size_);
    if (prev_tok < 0 || static_cast<std::uint32_t>(prev_tok) >= vocab_size_ || static_ban_[static_cast<std::uint32_t>(prev_tok)] != 0u) {
        if (copy_n > 0u) std::memcpy(out_banned, static_ban_.data(), copy_n);
        if (n > copy_n) std::memset(out_banned + copy_n, 1, n - copy_n);
        return static_banned_count_ + (n - copy_n);
    }

    const auto u = static_cast<std::uint32_t>(prev_tok);
    std::size_t banned_count = 0;
    if (u_multi_space_end_[u] != 0u) {
        if (copy_n > 0u) std::memcpy(out_banned, multi_space_ban_.data(), copy_n);
        banned_count = multi_space_banned_count_;
    } else {
        if (copy_n > 0u) std::memcpy(out_banned, static_ban_.data(), copy_n);
        banned_count = static_banned_count_;
    }
    if (n > copy_n) {
        std::memset(out_banned + copy_n, 1, n - copy_n);
        banned_count += (n - copy_n);
    }

    const std::uint32_t mask_u = static_cast<std::uint32_t>(u_accept_v_mask_[u]) << 24u;
    if (mask_u == 0u) return banned_count;

    const std::uint32_t r_beg = rsp_begin_[u];
    const std::uint32_t r_end = rsp_begin_[u + 1u];
    for (std::uint32_t r_idx = r_beg; r_idx < r_end; ++r_idx) {
        const auto sp = rsp_nodes_[r_idx];
        const std::uint32_t c_beg = lc_begin_[sp.sym];
        const std::uint32_t c_end = lc_begin_[sp.sym + 1u];
        for (std::uint32_t c_idx = c_beg; c_idx < c_end; ++c_idx) {
            const auto entry = lc_entries_[c_idx];
            if (entry.rank >= sp.consumed_rank) break;
            if ((entry.v_packed & mask_u) != 0u) {
                const std::uint32_t v = entry.v_packed & 0x00ffffffu;
                if (v < copy_n && out_banned[v] == 0u) {
                    out_banned[v] = 1u;
                    ++banned_count;
                }
            }
        }
    }
    return banned_count;
}

bool BpeCanonMask::is_banned(std::int32_t prev_tok, std::int32_t v) const {
    if (v < 0 || static_cast<std::uint32_t>(v) >= vocab_size_) return true;
    const auto uv = static_cast<std::uint32_t>(v);
    if (static_ban_[uv] != 0u) return true;
    if (prev_tok < 0 || static_cast<std::uint32_t>(prev_tok) >= vocab_size_) return false;
    const auto u = static_cast<std::uint32_t>(prev_tok);
    if (static_ban_[u] != 0u) return false;
    if (u_multi_space_end_[u] != 0u && multi_space_ban_[uv] != 0u) return true;
    const std::uint32_t mask_u = static_cast<std::uint32_t>(u_accept_v_mask_[u]) << 24u;
    if (mask_u == 0u) return false;

    const std::uint32_t r_beg = rsp_begin_[u];
    const std::uint32_t r_end = rsp_begin_[u + 1u];
    for (std::uint32_t r_idx = r_beg; r_idx < r_end; ++r_idx) {
        const auto sp = rsp_nodes_[r_idx];
        const std::uint32_t c_beg = lc_begin_[sp.sym];
        const std::uint32_t c_end = lc_begin_[sp.sym + 1u];
        for (std::uint32_t c_idx = c_beg; c_idx < c_end; ++c_idx) {
            const auto entry = lc_entries_[c_idx];
            if (entry.rank >= sp.consumed_rank) break;
            if ((entry.v_packed & mask_u) != 0u && (entry.v_packed & 0x00ffffffu) == uv) {
                return true;
            }
        }
    }
    return false;
}

bool BpeCanonMask::verify_sequence(const std::vector<std::int32_t>& tokens, std::size_t block_tokens) const {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t prev = (i == 0u || (block_tokens > 0u && (i % block_tokens) == 0u)) ? -1 : tokens[i - 1u];
        if (is_banned(prev, tokens[i])) return false;
    }
    return true;
}

void register_tokenizer_info(const gguf::TokenizerInfo& info) {
    if (info.tokens.empty()) return;
    const std::uint64_t fp = vocab_fingerprint(info.tokens);
    std::lock_guard<std::mutex> lock(g_canon_mutex);
    if (g_registered_infos.find(fp) == g_registered_infos.end()) {
        g_registered_infos.emplace(fp, info);
    }
}

const BpeCanonMask* find_or_build_canon_mask(const std::vector<std::string>& vocab, const std::string& model_path) {
    if (vocab.empty()) return nullptr;
    {
        std::lock_guard<std::mutex> lock(g_canon_mutex);
        if (g_fast_vocab_ptr == vocab.data() && g_fast_vocab_size == vocab.size() && g_fast_mask_ptr != nullptr) {
            return g_fast_mask_ptr;
        }
    }
    const std::uint64_t fp = vocab_fingerprint(vocab);
    std::lock_guard<std::mutex> lock(g_canon_mutex);
    const auto found_mask = g_cached_masks.find(fp);
    if (found_mask != g_cached_masks.end()) {
        g_fast_vocab_ptr = vocab.data();
        g_fast_vocab_size = vocab.size();
        g_fast_mask_ptr = found_mask->second.get();
        return g_fast_mask_ptr;
    }
    auto found_info = g_registered_infos.find(fp);
    if (found_info == g_registered_infos.end() && !model_path.empty()) {
        auto model = gguf::read_model_file(model_path);
        found_info = g_registered_infos.emplace(fp, std::move(model.tokenizer)).first;
    }
    if (found_info == g_registered_infos.end()) return nullptr;
    auto mask = std::make_unique<BpeCanonMask>(found_info->second);
    const BpeCanonMask* ptr = mask.get();
    g_cached_masks.emplace(fp, std::move(mask));
    g_fast_vocab_ptr = vocab.data();
    g_fast_vocab_size = vocab.size();
    g_fast_mask_ptr = ptr;
    return ptr;
}

}  // namespace halo::hdet1::bpe
