#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "halo_det_infer.hpp"

namespace halo::hdet1 {

constexpr std::uint8_t kHln6DetSpecVersion = 2;
constexpr std::uint32_t kHln6RansBits = 18;
constexpr std::uint32_t kHln6FreqTotal = 1u << kHln6RansBits;

constexpr std::uint8_t kHln7DetSpecVersion = 3;
constexpr std::uint32_t kHln7RansBits = 22;
constexpr std::uint32_t kHln7FreqTotal = 1u << kHln7RansBits;
constexpr std::uint32_t kHln7RansBitsV4 = 24;
constexpr std::uint32_t kHln7FreqTotalV4 = 1u << kHln7RansBitsV4;
constexpr std::uint8_t kHln7FlagOnlineAdapt = 1u << 0;
constexpr std::uint8_t kHln7FlagByteIndex = 1u << 1;
constexpr std::uint8_t kHln7FlagV4 = 1u << 2;
constexpr std::uint8_t kHln7FlagCanonBpe = 1u << 4;
constexpr std::uint8_t kHln7FlagQuarotKv = 1u << 5;

// Read-only tap on the HLN6 encode pass. The encoder hands every hidden state it
// already computed to the observer; observers cannot influence coding, so the
// payload is byte-identical with or without one. Callbacks may arrive from
// several block-worker threads (distinct token indices), never concurrently
// for the same token; on_begin runs once, before any on_state.
class HiddenObserver {
public:
    virtual ~HiddenObserver() = default;
    // -1 = final normalised hidden only; >= 0 additionally exports the residual
    // stream after that transformer block (tap pointer is non-null then).
    [[nodiscard]] virtual int tap_layer() const { return -1; }
    virtual void on_begin(const std::vector<std::int32_t>& tokens, int block) = 0;
    // State that predicts token `token_index` (i.e. the hidden state after
    // tokens [block_start, token_index) of its block, or the block-start state
    // when token_index % block == 0).
    virtual void on_state(std::size_t token_index, const std::int32_t* final_hidden, const std::int32_t* tap_hidden) = 0;
};

[[nodiscard]] std::vector<std::uint8_t> hln6_encode_bytes(
    DetSession& session,
    const std::vector<std::uint8_t>& raw,
    int block,
    HiddenObserver* observer = nullptr);

[[nodiscard]] std::vector<std::uint8_t> hln6_decode_bytes(
    DetSession& session,
    const std::vector<std::uint8_t>& blob,
    int block);

// HLN7 (HDET2, det_spec_version=3): fixes the accidental T=1.4427 softmax and
// double-BOS of HLN6 v2, upgrades rANS to 2^22 precision (cutting vocab floor
// waste 18.75% -> 1.17%), frames every block with its own 4-byte size directory
// entry for B-way batched integer GEMM encode/decode and O(1) random-access
// single-block decode, and optionally enables zero-float int32 online token
// adaptation (flags & kHln7FlagOnlineAdapt).
[[nodiscard]] std::vector<std::uint8_t> hln7_encode_bytes(
    DetSession& session,
    const std::vector<std::uint8_t>& raw,
    int block = 1024,
    bool online_adapt = false,
    HiddenObserver* observer = nullptr,
    bool quarot_kv = false);

[[nodiscard]] std::vector<std::uint8_t> hln7_decode_bytes(
    DetSession& session,
    const std::vector<std::uint8_t>& blob);

// O(1) random-access decode of a single HLN7 block (returns exact decoded bytes
// for block_index without decoding any other block in the stream).
[[nodiscard]] std::vector<std::uint8_t> hln7_decode_block(
    DetSession& session,
    const std::vector<std::uint8_t>& blob,
    std::size_t block_index);

// Returns true when `blob` is an HLN7 stream carrying a per-block raw byte
// directory (kHln7FlagByteIndex), enabling O(1) byte-range random access.
[[nodiscard]] bool hln7_can_decode_byte_range(const std::vector<std::uint8_t>& blob);

// O(1) random-access decode of byte range [offset, offset + size) from an HLN7
// stream: decodes ONLY the block(s) overlapping the requested byte slice.
[[nodiscard]] std::vector<std::uint8_t> hln7_decode_byte_range(
    DetSession& session,
    const std::vector<std::uint8_t>& blob,
    std::uint64_t offset,
    std::uint64_t size);

[[nodiscard]] std::string hln6_blob_sha256(const std::vector<std::uint8_t>& blob);

}  // namespace halo::hdet1
