#pragma once

// HSEM1/HSEM2/HSEM3/HSEM4: semantic evidence index produced by the HDET1/HDET2 document pass.
//
// The HLN6/HLN7 encoder already computes a hidden state for every token. A read-only
// observer (halo::hdet1::HiddenObserver) pools those states per passage.
//   - HSEM1 (v1, legacy): stores one corpus-centred int8 vector (576 B) per passage.
//   - HSEM2 (v2, default): applies a deterministic, zero-float exact rational orthogonal
//     Walsh-Hadamard rotation P on R^576 (eliminating LLM outlier spikes) and stores
//     Extended RaBitQ B-bit bit-sliced codes (B=1: 76 B/passage, B=2: 148 B/passage)
//     with exact unbiased asymmetric POPCNT inner-product scoring.
//   - HSEM3 (v3): FlyHash / BioHash k-WTA sparse binary expansion (20 B/passage).
//   - HSEM4 (v4): Greedy Hadamard Alignment (GHA) signed-permutation preconditioner +
//     3-pass H_64/8 WHT rotation, followed by BlockQuant (p=2, B=2) 2D spherical Lloyd-Max
//     vector quantization (16 centroids/block -> 144 B codes + 4 B Q0.30 unbiased scale =
//     148 B/passage) with L1-resident asymmetric integer LUT scoring.
// Nothing here feeds back into HLN6/HLN7 coding, and decoding never reads HSEM.
//
// Everything that decides a ranking is strictly deterministic integer arithmetic
// (pooling, centring, orthogonal rotation, RaBitQ/BlockQuant quantisation, bit-sliced POPCNT
// or integer LUT inner products, exact integer comparison). Zero floating-point math is used
// anywhere in ranking; cosine_for_display() converts an exact fixed-point integer cosine to double.

#include "halo_det_codec.hpp"
#include "halo_det_infer.hpp"
#include "halo_pgm.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace halo::hsem {

constexpr std::uint32_t kDim = 576;
constexpr std::uint32_t kWords = kDim / 64;     // 9 uint64_t bit-words per bit-plane
constexpr std::uint32_t kVersionV1 = 1;
constexpr std::uint32_t kVersionV2 = 2;
constexpr std::uint32_t kVersionV3 = 3;
constexpr std::uint32_t kVersionV4 = 4;
constexpr std::uint32_t kVersion = kVersionV2;  // default wire version (override via HALO_HSEM_VERSION=1|2|3|4)
constexpr std::uint32_t kDefaultBits = 2;       // default Extended RaBitQ bits/dim (override via HALO_HSEM_BITS=1|2)
constexpr std::uint32_t kFlyExpansion = 1024;   // FlyHash Kenyon cells M
constexpr std::uint32_t kFlyFanIn = 48;         // sparse {+1,-1} inputs per Kenyon cell (~8.3% of 576, zero multiplies)
constexpr std::uint32_t kFlyTopK = 16;          // k-WTA winners stored per passage (16 * 10 bits = 20 B/passage)
constexpr std::uint32_t kFlyQueryTopK = 128;    // top query Kenyon cells scored via asymmetric integer accumulation
constexpr std::uint32_t kFlyBytes = (kFlyTopK * 10u) / 8u;
constexpr std::uint32_t kBqDim = 2;                     // HSEM4 BlockQuant block dimension p=2
constexpr std::uint32_t kBqBlocks = kDim / kBqDim;      // 288 2D blocks per 576-D vector
constexpr std::uint32_t kBqCentroids = 16;              // 4-bit centroid index per 2D block (B=2 bits/dim)
constexpr std::uint32_t kBqBytes = kBqBlocks / 2;       // 144 packed nibble bytes/passage (+ 4B f_scale = 148 B/passage)
constexpr std::uint32_t kBqBits = 2;                    // bits/dim for HSEM4 BlockQuant (p=2, B=2)
constexpr std::uint32_t kNoTap = 0xffffffffu;   // vectors come from the final normalised hidden state
constexpr std::size_t kMaxQueryTokens = 512;

// Passage plan parameters (mirrored by tools/hsem/passages.py).
constexpr std::size_t kPlanTarget = 800;
constexpr std::size_t kPlanMax = 1600;
constexpr std::size_t kPlanHard = 4000;
constexpr std::size_t kPlanTail = 200;

struct ByteRange {
    std::uint64_t start = 0;
    std::uint64_t end = 0;
};

// Deterministic passage plan of one document (ranges relative to `data`).
[[nodiscard]] std::vector<ByteRange> plan_passages(const std::uint8_t* data, std::size_t size);

// Citation receipt of a passage inside its file: the whole lines [first_line, last_line] (1-based) that
// contain the byte range, and the sha256 of exactly those bytes. This is what read_file / resources/read
// return for halo:///<path>#L<first>-L<last>, so semantic_search can cite without decoding anything.
struct Receipt {
    std::uint32_t first_line = 0;
    std::uint32_t last_line = 0;
    std::array<std::uint8_t, 32> span_sha256{};
};

struct PooledPassage {
    std::uint64_t start = 0;       // byte range inside the unit given to the Pooler
    std::uint64_t end = 0;
    std::uint32_t tokens = 0;      // states pooled
    std::vector<std::int32_t> mean;  // kDim, Q16.15 mean hidden state
    Receipt receipt;               // filled with make_receipt() once the passage is file-relative
};

// Computes the receipt of file-relative range [start, end) of `file`.
[[nodiscard]] Receipt make_receipt(const std::uint8_t* file, std::size_t size, std::uint64_t start, std::uint64_t end);
[[nodiscard]] std::string hex(const std::array<std::uint8_t, 32>& digest);

// Exact zero-float rational orthogonal rotation P on R^576:
//   P = (H_64 / 8) * D_3 * Pi * (H_64 / 8) * D_2 * Pi * (H_64 / 8) * D_1
// where H_64 is the 64-point Walsh-Hadamard transform applied to each of the 9 blocks,
// D_1, D_2, D_3 in {+-1}^576 are fixed deterministic sign masks, and Pi is the exact
// 9x64 -> 64x9 transpose bijection (64*b + k -> 9*k + b).
// rotate_exact_scaled(x) returns 512 * P(x) with zero intermediate rounding error
// (so <512*P(x), 512*P(y)> == 262144 * <x, y> identically in integer arithmetic).
// rotate(x) returns div_round(512 * P(x), 512).
[[nodiscard]] std::array<std::int64_t, kDim> rotate_exact_scaled(const std::int64_t* in);
[[nodiscard]] std::array<std::int64_t, kDim> rotate(const std::int64_t* in);

// Exact zero-float Greedy Hadamard Alignment (GHA) signed-permutation preconditioner
// followed by the 3-pass exact rational Walsh-Hadamard rotation on R^576:
//   P_gha = P * P_0
// where P_0 is an exact orthogonal signed permutation dispersing LLM outlier channels
// (including SmolLM2 outlier dims 199 and 507) into distinct 64-dim WHT blocks.
// rotate_gha_exact_scaled(x) returns 512 * P_gha(x) with zero intermediate rounding error
// (so <512*P_gha(x), 512*P_gha(y)> == 262144 * <x, y> identically in integer arithmetic).
// rotate_gha(x) returns div_round(512 * P_gha(x), 512).
[[nodiscard]] std::array<std::int64_t, kDim> rotate_gha_exact_scaled(const std::int64_t* in);
[[nodiscard]] std::array<std::int64_t, kDim> rotate_gha(const std::int64_t* in);

// HiddenObserver that mean-pools states per passage. `docs` are the byte ranges
// of the individual documents inside `raw` (a solid unit holds several); empty
// means "raw is one document". Attribution: the state delivered before token i
// is the state after token i-1, so it is pooled into the passage that holds
// token i-1 (block-start states, which only know BOS, are skipped).
class Pooler final : public hdet1::HiddenObserver {
public:
    Pooler(const hdet1::DetSession& session, const std::vector<std::uint8_t>& raw, std::vector<ByteRange> docs = {}, int tap_layer = -1);
    [[nodiscard]] int tap_layer() const override { return tap_layer_; }
    void on_begin(const std::vector<std::int32_t>& tokens, int block) override;
    void on_state(std::size_t token_index, const std::int32_t* final_hidden, const std::int32_t* tap_hidden) override;
    [[nodiscard]] std::vector<PooledPassage> finish() const;  // passages with at least one pooled state

private:
    const hdet1::DetSession& session_;
    std::vector<ByteRange> passages_;
    std::vector<std::uint64_t> passage_starts_;
    halo::pgm::PgmIndex passage_pgm_;
    std::vector<std::uint64_t> token_start_;
    std::vector<std::int64_t> sums_;
    std::vector<std::uint32_t> counts_;
    int tap_layer_;
    int block_ = 1024;
    std::mutex mu_;
};

struct DocInput {
    std::uint32_t doc_id = 0;  // file index in the archive manifest
    std::uint64_t size = 0;
    std::vector<PooledPassage> passages;  // starts/ends relative to the file
};

struct Passage {
    std::uint64_t start = 0;
    std::uint64_t end = 0;
    std::uint32_t tokens = 0;
    Receipt receipt;
};
struct Doc {
    std::uint32_t doc_id = 0;
    std::uint64_t size = 0;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

struct Section {
    std::uint32_t version = kVersion;  // 1 (HSEM1 int8), 2 (HSEM2 Extended RaBitQ), 3 (HSEM3 FlyHash), or 4 (HSEM4 BlockQuant2 + GHA)
    std::uint32_t bits = 0;            // 0 for v1; 1 or 2 for v2; kFlyTopK for v3; kBqBits (2) for v4
    std::uint32_t tap = kNoTap;
    std::array<std::uint8_t, 32> model_sha256{};
    std::vector<std::int32_t> mean;      // kDim, Q16.15 corpus mean (centring)
    std::vector<Doc> docs;
    std::vector<Passage> passages;
    // HSEM1 (v1) payload:
    std::vector<std::int8_t> vectors;    // v1: passages.size() * kDim; v2/v3/v4: empty
    std::vector<std::uint32_t> norm2;    // v1: derived on decode/build, not stored
    // HSEM2 (v2) Extended RaBitQ payload (f_scale also shared with HSEM4):
    std::vector<std::uint64_t> codes;    // v2: passages.size() * bits * kWords (bit-sliced planes)
    std::vector<std::uint32_t> f_scale;  // v2/v4: passages.size(), Q0.30 unbiased scale
    std::vector<std::int16_t> f_sum;     // v2: derived on decode/build, sum_j g_{i,j}
    // HSEM3 (v3) FlyHash / BioHash k-WTA sparse binary expansion payload (20 B/passage):
    std::vector<std::uint8_t> fly_codes;                  // v3: passages.size() * kFlyBytes
    std::vector<std::vector<std::uint32_t>> fly_postings; // v3: derived on decode/build (kFlyExpansion lists)
    // HSEM4 (v4) BlockQuant (p=2, B=2) + GHA payload (148 B/passage: 144 B packed nibbles + 4 B f_scale):
    std::vector<std::uint8_t> bq_codes;  // v4: passages.size() * kBqBytes
    // Derived PGM-Index over doc first-passage offsets (built once in finalize_norms() for O(1) doc_of):
    std::vector<std::uint64_t> doc_firsts;
    halo::pgm::PgmIndex doc_pgm;

    void finalize_norms();
};

[[nodiscard]] Section build_section(const std::vector<DocInput>& docs, int tap_layer, const std::string& model_sha256_hex);
[[nodiscard]] Section build_section_with_options(const std::vector<DocInput>& docs, int tap_layer, const std::string& model_sha256_hex,
                                                 std::uint32_t version, std::uint32_t bits);
[[nodiscard]] std::vector<std::uint8_t> encode_section(const Section& section);
// Throws std::runtime_error on any malformed/hostile input (bounded allocation).
// Transparently decodes HSEM1 (v1), HSEM2 (v2), HSEM3 (v3), and HSEM4 (v4) sections.
[[nodiscard]] Section decode_section(const std::uint8_t* data, std::size_t size);

// Centre by the section mean (and apply exact orthogonal rotation P for v2/v3 or P_gha for v4) and quantise to int8 (deterministic, integer only).
[[nodiscard]] std::vector<std::int8_t> quantize(const Section& section, const std::vector<std::int32_t>& mean_q16_15);
// Mean-pool the states after every query token (same pooling as the document pass).
[[nodiscard]] std::vector<std::int32_t> embed_text(hdet1::DetSession& session, std::string_view text);

struct Hit {
    std::uint32_t passage = 0;
    std::int32_t dot = 0;  // v1: raw int8 dot product; v2/v3/v4: Q28 fixed-point estimated cosine
};
// Top-k by cosine (exact integer comparison), ties broken by passage index.
[[nodiscard]] std::vector<Hit> search(const Section& section, const std::vector<std::int8_t>& query, std::size_t k);
[[nodiscard]] double cosine_for_display(const Section& section, const std::vector<std::int8_t>& query, const Hit& hit);
// Doc owning a passage.
[[nodiscard]] const Doc& doc_of(const Section& section, std::uint32_t passage);

}  // namespace halo::hsem
