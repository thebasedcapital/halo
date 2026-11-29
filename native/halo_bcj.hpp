#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Reversible executable filters (branch-target normalisation).
//
// A call/jump stores a displacement relative to its own address, so repeated
// calls to one function produce different bytes. The filters rewrite
// displacements as absolute positions, making equal targets byte-identical;
// the inverse subtracts the same position again. Both directions are pure
// integer functions of (bytes, regions): the decoder needs nothing but the
// region list that travels with the payload, so any byte string round-trips
// exactly whether or not it really is code.
//
//   x86  : E8/E9 CALL/JMP rel32, FF 15/FF 25 indirect through [rip+disp32], and the
//          common RIP-relative load/store/LEA/ALU/SSE forms; the 32-bit displacement
//          becomes an absolute position when it lies in the region's signed window.
//   arm64: BL imm26 word offsets and ADRP page offsets that fit 18 signed bits.
namespace halo::bcj {

enum class Arch : std::uint8_t {
    x86 = 1,   // x86 / x86-64
    arm64 = 2, // AArch64 BL + ADRP
};

struct Region {
    std::uint64_t offset = 0; // first byte inside the buffer
    std::uint64_t size = 0;
    std::uint64_t ip = 0;     // virtual address of the first byte (low bits are used)
    Arch arch = Arch::x86;
    bool operator==(const Region&) const = default;
};

inline constexpr std::size_t kMaxRegions = 1u << 20;

// Executable regions of a complete ELF or PE image (LE x86/x86-64/AArch64).
// Uses the section table (SHF_EXECINSTR / IMAGE_SCN_MEM_EXECUTE), else the ELF
// program headers, else the whole file when the headers name a supported
// machine but cannot be parsed. Returns {} for anything else or when the image
// has no code. Regions are sorted, non-overlapping and inside `file`.
std::vector<Region> detect(std::span<const std::uint8_t> file);

// Restrict file-level regions to file bytes [begin, begin + size); the result
// is relative to that slice (ip keeps pointing at the same virtual address).
std::vector<Region> slice(const std::vector<Region>& regions, std::uint64_t begin, std::uint64_t size);

// Append `src` (relative to some buffer B) to `dst` where B starts at `shift`
// in the destination buffer. Adjacent compatible regions are merged.
void append_shifted(std::vector<Region>& dst, const std::vector<Region>& src, std::uint64_t shift);

// True when regions are ordered, non-overlapping, non-empty and inside a
// buffer of `buffer_size` bytes with known architectures.
bool valid(const std::vector<Region>& regions, std::uint64_t buffer_size) noexcept;

// In-place transform. Throws std::runtime_error when !valid(regions, data.size()).
void encode(std::span<std::uint8_t> data, const std::vector<Region>& regions);
void decode(std::span<std::uint8_t> data, const std::vector<Region>& regions);

// Payload prefix: version byte, region count, then per region
// arch, gap-from-previous-end, size, ip (varints). Parsing is bounded and throws
// std::runtime_error on malformed input; `pos` advances past the header.
std::vector<std::uint8_t> serialize_header(const std::vector<Region>& regions);
std::vector<Region> parse_header(std::span<const std::uint8_t> payload, std::size_t& pos);

} // namespace halo::bcj
