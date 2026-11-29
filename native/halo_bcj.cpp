#include "halo_bcj.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace halo::bcj {
namespace {

constexpr std::uint8_t kHeaderVersion = 1;

std::uint16_t rd16(std::span<const std::uint8_t> d, std::uint64_t at) {
    return static_cast<std::uint16_t>(d[at] | (d[at + 1] << 8));
}
std::uint32_t rd32(std::span<const std::uint8_t> d, std::uint64_t at) {
    return static_cast<std::uint32_t>(d[at]) | (static_cast<std::uint32_t>(d[at + 1]) << 8) |
           (static_cast<std::uint32_t>(d[at + 2]) << 16) | (static_cast<std::uint32_t>(d[at + 3]) << 24);
}
std::uint64_t rd64(std::span<const std::uint8_t> d, std::uint64_t at) {
    return static_cast<std::uint64_t>(rd32(d, at)) | (static_cast<std::uint64_t>(rd32(d, at + 4)) << 32);
}
void wr32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
    p[2] = static_cast<std::uint8_t>(v >> 16);
    p[3] = static_cast<std::uint8_t>(v >> 24);
}
std::uint32_t ld32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

bool in_range(std::uint64_t offset, std::uint64_t size, std::uint64_t total) {
    return offset <= total && size <= total - offset;
}

// Displacements are converted only inside a signed 25-bit window (+-16 MiB). Narrower windows
// (sized to the code extent) and wider ones both measured worse on real x86-64 libraries.
constexpr unsigned kWindowBits = 25;

// ---- filters --------------------------------------------------------------

// x86 / x86-64. Each pattern is a short fixed prefix followed by a 4-byte displacement that is
// relative to the end of the instruction:
//   E8 / E9                       CALL / JMP rel32
//   FF 15 / FF 25                 CALL / JMP [rip+disp32]
//   [REX] op modrm(00,x,101)      RIP-relative ALU / MOV / LEA / TEST / MOVSXD
//   [REX] 0F op modrm(00,x,101)   RIP-relative SSE moves/arithmetic, CMOVcc, MOVZX/MOVSX, IMUL
// The displacement becomes an absolute position (+ the instruction end), so references to one
// function or global become identical bytes. A displacement is converted only when it lies in
// a signed `window`-bit range (bits window..31 all equal to the sign bit); converted values stay
// in that range, so the test is symmetric.
//
// Decoder and encoder must reach identical decisions although the decoder sees converted bytes.
// That holds because (a) conversions rewrite only displacement bytes, which start at least one
// byte after the pattern start, (b) every prefix byte read at position i is outside any
// displacement a later pattern can rewrite (patterns of three or four prefix bytes never contain
// E8/E9/FF/8B/8D/89 where a shorter pattern could start and overlap them), and (c) after a
// pattern rejected by the window test, scanning resumes after its displacement.
inline bool op_class1(std::uint8_t op) {
    return op == 0x8B || op == 0x8D || op == 0x89 || (op < 0x3C && (op & 7) < 4) || op == 0x63 || op == 0x84 ||
           op == 0x85;
}
inline bool op_class2(std::uint8_t op) {
    return (op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F) || (op >= 0x40 && op <= 0x4F) ||
           (op >= 0x51 && op <= 0x5F) || op == 0xAF || op == 0xB6 || op == 0xB7 || op == 0xBE || op == 0xBF;
}

// Offset (from the pattern start) of the displacement, or 0 when no pattern starts at p[i].
// Bytes past the end read as 0, which matches no prefix; callers still check the displacement fits.
inline unsigned x86_pattern(const std::uint8_t* p, std::uint64_t remaining) {
    const auto at = [&](unsigned d) -> std::uint8_t { return d < remaining ? p[d] : 0; };
    const std::uint8_t a = at(0);
    if ((a & 0xFE) == 0xE8) return 1;
    if (a == 0xFF) return (at(1) == 0x15 || at(1) == 0x25) ? 2 : 0;
    unsigned j = (a & 0xF0) == 0x40 ? 1 : 0;
    if (at(j) == 0x0F) {
        if (op_class2(at(j + 1)) && (at(j + 2) & 0xC7) == 0x05) return j + 3;
        return 0;
    }
    if (op_class1(at(j)) && (at(j + 1) & 0xC7) == 0x05) return j + 2;
    return 0;
}

template <bool Encode>
void x86_filter(std::uint8_t* p, std::uint64_t n, std::uint32_t ip) {
    constexpr std::uint32_t mask = (1u << kWindowBits) - 1u;
    constexpr std::uint32_t half = 1u << (kWindowBits - 1);
    std::uint64_t i = 0;
    while (i + 5 <= n) {
        const unsigned k = x86_pattern(p + i, n - i);
        if (k == 0 || i + k + 4 > n) {
            ++i;
            continue;
        }
        const std::uint32_t src = ld32(p + i + k);
        if (((src + half) & ~mask) != 0u) {
            i += k + 3;
            continue;
        }
        const std::uint32_t pos = ip + static_cast<std::uint32_t>(i + k + 4);
        std::uint32_t dest = (Encode ? src + pos : src - pos) & mask;
        if (dest & half) dest |= ~mask;
        wr32(p + i + k, dest);
        i += k + 4;
    }
}

// arm64: BL (opcode 0x25) and ADRP. Unconditional B is left alone: measured worse on real
// AArch64 libraries because most B targets are short intra-function jumps.
template <bool Encode>
void arm64_filter(std::uint8_t* p, std::uint64_t n, std::uint32_t ip) {
    std::uint64_t i = (4 - (ip & 3u)) & 3u;
    for (; i + 4 <= n; i += 4) {
        std::uint32_t w = ld32(p + i);
        const std::uint32_t pos = ip + static_cast<std::uint32_t>(i);
        const std::uint32_t op = w >> 26;
        if (op == 0x25u) {
            const std::uint32_t pc = pos >> 2;
            const std::uint32_t imm = (w & 0x03FFFFFFu);
            const std::uint32_t out = (Encode ? imm + pc : imm - pc) & 0x03FFFFFFu;
            wr32(p + i, (w & 0xFC000000u) | out);
        } else if ((w & 0x9F000000u) == 0x90000000u) {
            const std::uint32_t imm = ((w >> 29) & 3u) | (((w >> 5) & 0x7FFFFu) << 2); // 21 bits
            // Only page offsets within +-2^17 pages (signed 18 bit): bits 17..20 all equal.
            if (((imm + 0x20000u) & 0x1C0000u) != 0u) continue;
            const std::uint32_t page = pos >> 12;
            const std::uint32_t d = (Encode ? imm + page : imm - page) & 0x3FFFFu;
            const std::uint32_t folded = d | ((d & 0x20000u) ? 0x1C0000u : 0u);
            w = (w & 0x9F00001Fu) | ((folded & 3u) << 29) | (((folded >> 2) & 0x7FFFFu) << 5);
            wr32(p + i, w);
        }
    }
}

void run_filter(std::span<std::uint8_t> data, const Region& r, bool enc) {
    std::uint8_t* p = data.data() + r.offset;
    const std::uint32_t ip = static_cast<std::uint32_t>(r.ip);
    switch (r.arch) {
        case Arch::x86:
            enc ? x86_filter<true>(p, r.size, ip) : x86_filter<false>(p, r.size, ip);
            break;
        case Arch::arm64:
            enc ? arm64_filter<true>(p, r.size, ip) : arm64_filter<false>(p, r.size, ip);
            break;
    }
}

bool arch_known(Arch a) {
    return a == Arch::x86 || a == Arch::arm64;
}

// ---- detection ------------------------------------------------------------

struct Found {
    Arch arch = Arch::x86;
    std::vector<Region> regions;
    bool recognised = false; // machine supported (whole-file fallback allowed)
};

// Sort, clip overlaps, drop empties, merge file+ip-contiguous neighbours.
std::vector<Region> normalise(std::vector<Region> in) {
    std::stable_sort(in.begin(), in.end(), [](const Region& a, const Region& b) { return a.offset < b.offset; });
    std::vector<Region> out;
    for (auto r : in) {
        if (r.size == 0) continue;
        if (!out.empty()) {
            auto& last = out.back();
            const std::uint64_t end = last.offset + last.size;
            if (r.offset < end) {
                const std::uint64_t cut = end - r.offset;
                if (cut >= r.size) continue;
                r.offset += cut;
                r.ip += cut;
                r.size -= cut;
            }
            if (r.offset == end && r.arch == last.arch && r.ip == last.ip + last.size) {
                last.size += r.size;
                continue;
            }
        }
        out.push_back(r);
    }
    return out;
}

Found detect_elf(std::span<const std::uint8_t> f) {
    Found found;
    const std::uint64_t n = f.size();
    if (n < 20 || f[0] != 0x7F || f[1] != 'E' || f[2] != 'L' || f[3] != 'F') return found;
    const std::uint8_t cls = f[4];
    if ((cls != 1 && cls != 2) || f[5] != 1) return found; // little-endian only
    const bool is64 = cls == 2;
    const std::uint16_t machine = rd16(f, 18);
    if (machine == 3 || machine == 62) found.arch = Arch::x86;
    else if (machine == 183) found.arch = Arch::arm64;
    else return found;
    found.recognised = true;

    const std::uint64_t ehsize = is64 ? 64 : 52;
    if (n < ehsize) return found;
    std::vector<Region> regions;
    bool ok = false;

    // Section table.
    {
        const std::uint64_t shoff = is64 ? rd64(f, 0x28) : rd32(f, 0x20);
        const std::uint64_t shentsize = is64 ? rd16(f, 0x3A) : rd16(f, 0x2E);
        std::uint64_t shnum = is64 ? rd16(f, 0x3C) : rd16(f, 0x30);
        const std::uint64_t min_entry = is64 ? 64 : 40;
        if (shoff != 0 && shentsize >= min_entry && in_range(shoff, shentsize, n)) {
            if (shnum == 0) shnum = is64 ? rd64(f, shoff + 32) : rd32(f, shoff + 20); // extended count
            if (shnum != 0 && shnum <= (n - shoff) / shentsize) {
                ok = true;
                for (std::uint64_t s = 0; s < shnum; ++s) {
                    const std::uint64_t at = shoff + s * shentsize;
                    const std::uint32_t type = rd32(f, at + 4);
                    const std::uint64_t flags = is64 ? rd64(f, at + 8) : rd32(f, at + 8);
                    const std::uint64_t addr = is64 ? rd64(f, at + 16) : rd32(f, at + 12);
                    const std::uint64_t off = is64 ? rd64(f, at + 24) : rd32(f, at + 16);
                    const std::uint64_t size = is64 ? rd64(f, at + 32) : rd32(f, at + 20);
                    if (type == 8 /*NOBITS*/ || type == 0 || !(flags & 4) /*EXECINSTR*/) continue;
                    if (off > n) continue;
                    regions.push_back({off, std::min(size, n - off), addr, found.arch});
                }
            }
        }
    }
    // Program headers when the section table is missing/stripped.
    if (!ok) {
        const std::uint64_t phoff = is64 ? rd64(f, 0x20) : rd32(f, 0x1C);
        const std::uint64_t phentsize = is64 ? rd16(f, 0x36) : rd16(f, 0x2A);
        const std::uint64_t phnum = is64 ? rd16(f, 0x38) : rd16(f, 0x2C);
        const std::uint64_t min_entry = is64 ? 56 : 32;
        if (phoff != 0 && phnum != 0 && phentsize >= min_entry && in_range(phoff, phentsize, n) &&
            phnum <= (n - phoff) / phentsize) {
            ok = true;
            for (std::uint64_t s = 0; s < phnum; ++s) {
                const std::uint64_t at = phoff + s * phentsize;
                if (rd32(f, at) != 1 /*PT_LOAD*/) continue;
                const std::uint32_t pflags = is64 ? rd32(f, at + 4) : rd32(f, at + 24);
                if (!(pflags & 1)) continue;
                const std::uint64_t off = is64 ? rd64(f, at + 8) : rd32(f, at + 4);
                const std::uint64_t vaddr = is64 ? rd64(f, at + 16) : rd32(f, at + 8);
                const std::uint64_t filesz = is64 ? rd64(f, at + 32) : rd32(f, at + 16);
                if (off > n) continue;
                regions.push_back({off, std::min(filesz, n - off), vaddr, found.arch});
            }
        }
    }
    if (!ok) {
        found.regions = {{0, n, 0, found.arch}}; // headers unreadable: filter everything
        return found;
    }
    found.regions = normalise(std::move(regions));
    return found;
}

Found detect_pe(std::span<const std::uint8_t> f) {
    Found found;
    const std::uint64_t n = f.size();
    if (n < 0x40 || f[0] != 'M' || f[1] != 'Z') return found;
    const std::uint64_t pe = rd32(f, 0x3C);
    if (!in_range(pe, 24, n) || f[pe] != 'P' || f[pe + 1] != 'E' || f[pe + 2] != 0 || f[pe + 3] != 0) return found;
    const std::uint16_t machine = rd16(f, pe + 4);
    if (machine == 0x14C || machine == 0x8664) found.arch = Arch::x86;
    else if (machine == 0xAA64) found.arch = Arch::arm64;
    else return found;
    found.recognised = true;
    const std::uint64_t nsec = rd16(f, pe + 6);
    const std::uint64_t opt = rd16(f, pe + 20);
    const std::uint64_t table = pe + 24 + opt;
    if (nsec == 0 || !in_range(table, nsec * 40, n)) {
        found.regions = {{0, n, 0, found.arch}};
        return found;
    }
    std::vector<Region> regions;
    for (std::uint64_t s = 0; s < nsec; ++s) {
        const std::uint64_t at = table + s * 40;
        const std::uint32_t chars = rd32(f, at + 36);
        if (!(chars & 0x20000020u)) continue; // MEM_EXECUTE | CNT_CODE
        const std::uint64_t va = rd32(f, at + 12);
        const std::uint64_t raw_size = rd32(f, at + 16);
        const std::uint64_t raw_ptr = rd32(f, at + 20);
        if (raw_ptr > n) continue;
        regions.push_back({raw_ptr, std::min(raw_size, n - raw_ptr), va, found.arch});
    }
    found.regions = normalise(std::move(regions));
    return found;
}

} // namespace

std::vector<Region> detect(std::span<const std::uint8_t> file) {
    auto found = detect_elf(file);
    if (!found.recognised) found = detect_pe(file);
    return std::move(found.regions);
}

std::vector<Region> slice(const std::vector<Region>& regions, std::uint64_t begin, std::uint64_t size) {
    std::vector<Region> out;
    const std::uint64_t end = begin + size;
    for (const auto& r : regions) {
        const std::uint64_t r_end = r.offset + r.size;
        const std::uint64_t lo = std::max(r.offset, begin);
        const std::uint64_t hi = std::min(r_end, end);
        if (lo >= hi) continue;
        out.push_back({lo - begin, hi - lo, r.ip + (lo - r.offset), r.arch});
    }
    return out;
}

void append_shifted(std::vector<Region>& dst, const std::vector<Region>& src, std::uint64_t shift) {
    for (auto r : src) {
        r.offset += shift;
        if (!dst.empty()) {
            auto& last = dst.back();
            if (last.offset + last.size == r.offset && last.arch == r.arch && last.ip + last.size == r.ip) {
                last.size += r.size;
                continue;
            }
        }
        dst.push_back(r);
    }
}

bool valid(const std::vector<Region>& regions, std::uint64_t buffer_size) noexcept {
    if (regions.size() > kMaxRegions) return false;
    std::uint64_t cursor = 0;
    for (const auto& r : regions) {
        if (r.size == 0 || !arch_known(r.arch)) return false;
        if (r.offset < cursor || !in_range(r.offset, r.size, buffer_size)) return false;
        cursor = r.offset + r.size;
    }
    return true;
}

void encode(std::span<std::uint8_t> data, const std::vector<Region>& regions) {
    if (!valid(regions, data.size())) throw std::runtime_error("bcj: invalid region list");
    for (const auto& r : regions) run_filter(data, r, true);
}

void decode(std::span<std::uint8_t> data, const std::vector<Region>& regions) {
    if (!valid(regions, data.size())) throw std::runtime_error("bcj: invalid region list");
    for (const auto& r : regions) run_filter(data, r, false);
}

namespace {
void put_varint(std::vector<std::uint8_t>& out, std::uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(v | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(v));
}
std::uint64_t get_varint(std::span<const std::uint8_t> in, std::size_t& pos) {
    std::uint64_t v = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        if (pos >= in.size()) throw std::runtime_error("bcj: truncated header");
        const std::uint8_t b = in[pos++];
        if (shift == 63 && b > 1) throw std::runtime_error("bcj: varint overflow");
        v |= static_cast<std::uint64_t>(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
    }
    throw std::runtime_error("bcj: varint overflow");
}
} // namespace

std::vector<std::uint8_t> serialize_header(const std::vector<Region>& regions) {
    if (regions.size() > kMaxRegions) throw std::runtime_error("bcj: too many regions");
    std::vector<std::uint8_t> out;
    out.push_back(kHeaderVersion);
    put_varint(out, regions.size());
    std::uint64_t cursor = 0;
    for (const auto& r : regions) {
        if (r.offset < cursor || !arch_known(r.arch)) throw std::runtime_error("bcj: unordered regions");
        out.push_back(static_cast<std::uint8_t>(r.arch));
        put_varint(out, r.offset - cursor);
        put_varint(out, r.size);
        put_varint(out, r.ip);
        cursor = r.offset + r.size;
    }
    return out;
}

std::vector<Region> parse_header(std::span<const std::uint8_t> payload, std::size_t& pos) {
    if (pos >= payload.size() || payload[pos] != kHeaderVersion) throw std::runtime_error("bcj: unsupported header version");
    ++pos;
    const std::uint64_t count = get_varint(payload, pos);
    // Every region needs at least four header bytes; bound the allocation by the input.
    if (count > kMaxRegions || count > (payload.size() - pos) / 4) throw std::runtime_error("bcj: bad region count");
    std::vector<Region> regions;
    regions.reserve(static_cast<std::size_t>(count));
    std::uint64_t cursor = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (pos >= payload.size()) throw std::runtime_error("bcj: truncated header");
        Region r;
        r.arch = static_cast<Arch>(payload[pos++]);
        if (!arch_known(r.arch)) throw std::runtime_error("bcj: unknown architecture");
        const std::uint64_t gap = get_varint(payload, pos);
        r.size = get_varint(payload, pos);
        r.ip = get_varint(payload, pos);
        if (gap > UINT64_MAX - cursor) throw std::runtime_error("bcj: region overflow");
        r.offset = cursor + gap;
        if (r.size == 0 || r.size > UINT64_MAX - r.offset) throw std::runtime_error("bcj: bad region");
        cursor = r.offset + r.size;
        regions.push_back(r);
    }
    return regions;
}

} // namespace halo::bcj
