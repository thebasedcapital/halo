#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace halo::vm {

// HVM1 is deliberately a bounded, fixed-topology context-mixing machine.
// New models change feature expressions and learning parameters, not host code.
enum class Op : std::uint8_t {
    constant, feature, add, multiply, bit_xor, bit_or, bit_and,
    shift_left, shift_right, minimum, less, equal, select, hash,
    store_hash, store_selector
};
enum class Feature : std::uint8_t {
    last8, hist2, hist3, position, word, previous_word, previous_word2,
    lower4, line_token, class_history, follow3, number_length, before_number,
    byte, column_before, column, above, indirect1, indirect2, depth, opener,
    in_string, indent, counting_indent, json_key, value_hash, alnum,
    c0, bit_position, match_set, c1, c2,
    count
};
enum class Entry : std::uint8_t { init, predict, update_bit, update_byte };
struct Instruction {
    Op op = Op::constant;
    std::uint64_t argument = 0;
    bool operator==(const Instruction&) const = default;
};
struct Table {
    std::uint64_t fixed_bytes = 0;
    std::uint32_t bytes_per_bucket = 0; // multiplied by 2^table_bits(raw_size)
    std::uint32_t bytes_per_input_byte = 0;
    std::uint32_t bytes_per_program_byte = 0;
    bool operator==(const Table&) const = default;
};
struct MixerParameters {
    std::uint32_t rate = 32;
    std::uint32_t gate = 896;
    std::int32_t initial_weight = 4096;
    bool operator==(const MixerParameters&) const = default;
};
struct Program {
    std::vector<Table> tables;
    std::array<MixerParameters, 9> mixers{};
    std::array<std::uint32_t, 6> blend{2, 1, 2, 3, 2, 2};
    std::uint32_t apm_rate = 5;
    std::array<std::uint32_t, 2> match_minimum{32, 5};
    std::uint32_t match_max_misses = 16;
    std::uint32_t match_verify_limit = 65535;
    std::array<std::vector<Instruction>, 4> code;
    bool operator==(const Program&) const = default;
};
struct Budgets {
    std::uint64_t memory_bytes = 1024ULL * 1024 * 1024;
    std::uint64_t work_per_byte = 16ULL * 1024 * 1024;
    std::uint64_t initialization_work = 16ULL * 1024 * 1024 * 1024;
    std::uint64_t program_bytes = 1024 * 1024;
    std::uint64_t output_bytes = (1ULL << 31) - 1;
};
struct Bounds {
    std::uint64_t memory_bytes;
    std::uint64_t work_per_byte;
    std::uint64_t initialization_work;
};

Program hcm1_program();
// Throws std::runtime_error before model/history allocation on invalid programs
// or exceeded budgets. The raw size is part of verification, never trusted.
Bounds verify(const Program&, std::uint64_t raw_size, const Budgets& = {});
std::vector<std::uint8_t> serialize(const Program&);
Program deserialize(std::span<const std::uint8_t>, const Budgets& = {});
// Standalone arithmetic framing is HCM1-compatible; model is supplied separately.
std::vector<std::uint8_t> encode(const Program&, std::span<const std::uint8_t>, const Budgets& = {});
std::vector<std::uint8_t> decode(const Program&, std::span<const std::uint8_t>, const Budgets& = {});

// Codec 17: a bound model reference followed by the unchanged arithmetic stream.
enum class ReferenceKind : std::uint8_t { builtin = 0, patch = 1, embedded = 2 };
using ProgramHash = std::array<std::uint8_t, 32>;
const ProgramHash& hcm1_hash();
std::vector<std::uint8_t> model_reference(const Program&, ReferenceKind, const Budgets& = {});
std::vector<std::uint8_t> encode_archive(const Program&, ReferenceKind,
    std::span<const std::uint8_t>, const Budgets& = {});
std::vector<std::uint8_t> decode_archive(std::span<const std::uint8_t>, const Budgets& = {});
} // namespace halo::vm
