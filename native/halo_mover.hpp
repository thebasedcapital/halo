#pragma once

// Gem #12: Zero-Decode Move-r RLBWT Substring Index (HMVR1)
// References:
//   - Nishimoto & Tabei (ICALP 2021): "Optimal-Time Text Indexing Using BWT-Runs Bounded Space"
//   - Bertram, Fischer & Nalbach (SEA 2024): "Move-r: Optimizing the r-index"
//   - Brown & Langmead (arXiv:2602.11029, Feb 2026): Length-Capped Move-r RLBWT
//   - Nong, Zhang & Chan (DCC 2009): "Linear Suffix Array Construction by Almost Pure Induced-Sorting" (SA-IS)
//
// Pure C++20, zero third-party dependencies, strictly deterministic.
// Supports arbitrary binary bytes [0..255] (including embedded 0x00 bytes) via internal alphabet:
//   0 = unique EOF sentinel at T[n-1]
//   1 = inter-file separator sentinel (cannot appear in any query pattern)
//   2..257 = byte value b in [0..255] mapped to uint16_t(b) + 2

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace halo::mover {

inline constexpr std::string_view kMagic = std::string_view("HMVR1\0\0\0", 8);
inline constexpr std::uint32_t kVersion = 1;
inline constexpr std::uint32_t kBalanceA = 8;        // a-balancing invariant parameter (a = 8)
inline constexpr std::size_t kAlphabetSize = 258;    // 0=EOF, 1=file_sep, 2..257=byte+2
inline constexpr std::uint32_t kMaxTextBytes = 256U << 20; // 256 MiB hostile-input cap

enum class BuildMode : std::uint8_t {
    Balanced = 0,
    LengthCapped = 1,
};

[[nodiscard]] inline constexpr std::uint32_t compute_length_cap(
    std::uint32_t n,
    std::uint32_t r_raw
) noexcept {
    if (n == 0U) return 64U;
    const std::uint64_t denom = std::max<std::uint32_t>(1U, r_raw);
    const std::uint64_t raw_cap = (4ULL * static_cast<std::uint64_t>(n) + denom - 1ULL) / denom;
    const std::uint64_t clamped = std::min<std::uint64_t>(raw_cap, 0xffffffffULL);
    return std::max<std::uint32_t>(64U, static_cast<std::uint32_t>(clamped));
}

struct FileSpan {
    std::uint32_t file_index = 0;
    std::uint32_t start_offset = 0;
    std::uint32_t byte_length = 0;
};

struct DocInput {
    std::uint32_t file_index = 0;
    std::span<const std::uint8_t> bytes;
};

struct Hit {
    std::uint32_t file_index = 0;
    std::uint32_t byte_offset = 0;

    bool operator==(const Hit& other) const noexcept {
        return file_index == other.file_index && byte_offset == other.byte_offset;
    }
    bool operator<(const Hit& other) const noexcept {
        if (file_index != other.file_index) return file_index < other.file_index;
        return byte_offset < other.byte_offset;
    }
};

struct MoveLfRow {
    std::uint32_t p = 0;   // run start position in BWT [0..n-1]
    std::uint32_t pi = 0;  // LF(p) destination in [0..n-1]
    std::uint32_t d = 0;   // target run index in m_lf containing pi
    std::uint16_t l = 0;   // run character in [0..257]
};

struct MovePhiRow {
    std::uint32_t q = 0;   // interval start position in text [0..n-1]
    std::uint32_t pi = 0;  // Phi(q) destination in [0..n-1]
    std::uint32_t d = 0;   // target interval index in m_phi containing pi
};

struct Index {
    std::uint32_t n = 0;         // total concatenated length including sentinels
    std::uint32_t raw_bytes = 0; // sum of indexed file payload byte_lengths
    std::uint32_t r_raw = 0;     // original unsplit BWT run count r
    bool length_capped = false;
    std::uint32_t length_cap = 0;
    std::vector<FileSpan> files;

    // Move-LF structure M_LF[0..r'-1]
    std::vector<MoveLfRow> m_lf;
    std::vector<std::uint32_t> sa_start; // sa_start[i] = SA[m_lf[i].p]
    std::vector<std::uint32_t> sa_end;   // sa_end[i]   = SA[m_lf[i+1].p - 1]
    std::array<std::uint32_t, kAlphabetSize + 1> C{};
    std::array<std::vector<std::uint32_t>, kAlphabetSize> char_runs{};

    // Move-Phi structure M_Phi[0..r''_phi-1] for O(1) SA[i] -> SA[i-1]
    std::vector<MovePhiRow> m_phi;
    std::vector<std::uint8_t> phi_is_split; // 0 = original BWT run head, 1 = split continuation
    std::vector<std::uint32_t> head_rank;   // head_rank[k] in [0..r'-1]: rank of sa_start[k]

    // Exact total occurrence count in O(|P|) worst-case time (zero archive decompression).
    [[nodiscard]] std::uint64_t count(std::span<const std::uint8_t> pattern) const;
    [[nodiscard]] std::uint64_t count(std::string_view pattern) const {
        return count(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(pattern.data()), pattern.size()));
    }

    // Exact sorted {file_index, byte_offset} hits in O(|P| + occ) time (zero archive decompression).
    // max_hits == 0 returns all occurrences in deterministic sorted order.
    [[nodiscard]] std::vector<Hit> locate(std::span<const std::uint8_t> pattern, std::size_t max_hits = 0) const;
    [[nodiscard]] std::vector<Hit> locate(std::string_view pattern, std::size_t max_hits = 0) const {
        return locate(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(pattern.data()), pattern.size()), max_hits);
    }

    // Verify internal Move-r balancing/length-capping and bijection invariants (throws std::runtime_error on violation).
    void verify_invariants() const;
};

// Pure-C++20 O(N) SA-IS suffix array construction over integer alphabet [0..alphabet_size-1].
// Requires T.back() == 0 to be the unique smallest sentinel in T.
[[nodiscard]] std::vector<std::int32_t> sais_suffix_array(std::span<const std::int32_t> T, std::int32_t alphabet_size);

// Build Move-r RLBWT index over a sequence of files.
[[nodiscard]] Index build_index(std::span<const DocInput> docs, BuildMode mode = BuildMode::LengthCapped);

// Serialize Index into compact Zstd-compressed HMVR1 binary section.
[[nodiscard]] std::vector<std::uint8_t> encode_section(const Index& index);

// Deserialize and validate HMVR1 binary section (hostile-input bounds checked).
[[nodiscard]] Index decode_section(std::span<const std::uint8_t> bytes);
[[nodiscard]] inline Index decode_section(const std::uint8_t* data, std::size_t size) {
    return decode_section(std::span<const std::uint8_t>(data, size));
}

} // namespace halo::mover
