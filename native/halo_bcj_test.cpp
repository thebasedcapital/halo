// Round-trip, structure and hostile-input tests for the executable filters.
//   halo_bcj_test            filter-level tests + 5,000-case fuzz
//   halo_bcj_test CLI        also packs/unpacks executable-like trees with the archive CLI
//   halo_bcj_test - SEED     filter-level only, using SEED (an x86-64 ELF) instead of this binary
#include "halo_bcj.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using Bytes = std::vector<std::uint8_t>;
namespace fs = std::filesystem;
using namespace halo::bcj;

void require(bool ok, const std::string& text) {
    if (!ok) throw std::runtime_error("FAILED: " + text);
}

Bytes read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void write(const fs::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(std::uint64_t seed) : gen(seed) {}
    std::uint64_t below(std::uint64_t n) { return n == 0 ? 0 : gen() % n; }
    std::uint8_t byte() { return static_cast<std::uint8_t>(gen()); }
};

void put32(Bytes& b, std::size_t at, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b[at + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
std::uint32_t get32(const Bytes& b, std::size_t at) {
    return static_cast<std::uint32_t>(b[at]) | (static_cast<std::uint32_t>(b[at + 1]) << 8) |
           (static_cast<std::uint32_t>(b[at + 2]) << 16) | (static_cast<std::uint32_t>(b[at + 3]) << 24);
}

void roundtrip(const Bytes& original, const std::vector<Region>& regions, const std::string& label) {
    require(valid(regions, original.size()), label + ": regions valid");
    Bytes work = original;
    encode(work, regions);
    // Bytes outside every region must be untouched.
    std::size_t cursor = 0;
    for (const auto& r : regions) {
        for (; cursor < r.offset; ++cursor) require(work[cursor] == original[cursor], label + ": outside region changed");
        cursor = static_cast<std::size_t>(r.offset + r.size);
    }
    for (; cursor < original.size(); ++cursor) require(work[cursor] == original[cursor], label + ": tail changed");
    decode(work, regions);
    require(work == original, label + ": round trip");
}

// Synthetic code-like buffers.
Bytes x86_like(Rng& rng, std::size_t n) {
    // Dense, deliberately overlapping instruction patterns plus "interesting" filler bytes, so
    // converted displacements land next to other patterns' prefixes.
    static const std::uint8_t kInteresting[] = {0xE8, 0xE9, 0xFF, 0x0F, 0x48, 0x4C, 0x40, 0x8B, 0x8D, 0x89,
                                                0x05, 0x0D, 0x15, 0x25, 0x00, 0x01, 0x28, 0x10, 0x63, 0x85};
    Bytes b(n);
    for (auto& v : b) v = rng.below(3) == 0 ? rng.byte() : kInteresting[rng.below(sizeof(kInteresting))];
    for (std::size_t i = 0; i < n; i += 1 + rng.below(9)) {
        Bytes prefix;
        switch (rng.below(6)) {
            case 0: prefix = {0xE8}; break;
            case 1: prefix = {0xE9}; break;
            case 2: prefix = {0xFF, static_cast<std::uint8_t>(rng.below(2) ? 0x15 : 0x25)}; break;
            case 3: prefix = {static_cast<std::uint8_t>(0x48 + rng.below(8)), static_cast<std::uint8_t>(0x8B + 2 * rng.below(2)), static_cast<std::uint8_t>(0x05 + 8 * rng.below(8))}; break;
            case 4: prefix = {0x0F, static_cast<std::uint8_t>(0x10 + rng.below(8)), static_cast<std::uint8_t>(0x05 + 8 * rng.below(8))}; break;
            default: prefix = {static_cast<std::uint8_t>(0x40 + rng.below(16)), 0x0F, static_cast<std::uint8_t>(0x28 + rng.below(8)), static_cast<std::uint8_t>(0x05 + 8 * rng.below(8))}; break;
        }
        if (i + prefix.size() + 4 > n) break;
        for (std::size_t k = 0; k < prefix.size(); ++k) b[i + k] = prefix[k];
        const std::uint32_t disp = rng.below(4) == 0 ? static_cast<std::uint32_t>(rng.gen())
                                                     : static_cast<std::uint32_t>(static_cast<std::int32_t>(rng.below(1u << 20)) - (1 << 19));
        for (int k = 0; k < 4; ++k) b[i + prefix.size() + k] = static_cast<std::uint8_t>(disp >> (8 * k));
    }
    return b;
}
Bytes arm64_like(Rng& rng, std::size_t n) {
    Bytes b(n);
    for (auto& v : b) v = rng.byte();
    for (std::size_t i = 0; i + 4 <= n; i += 4) {
        std::uint32_t w = static_cast<std::uint32_t>(rng.gen());
        switch (rng.below(4)) {
            case 0: w = 0x94000000u | (w & 0x03FFFFFFu); break;                 // BL
            case 1: w = 0x14000000u | (w & 0x03FFFFFFu); break;                 // B
            case 2: w = (w & 0x60FFFFFFu) | 0x90000000u; break;                 // ADRP (random immhi)
            default: break;
        }
        put32(b, i, w);
    }
    return b;
}

std::vector<Region> random_regions(Rng& rng, std::size_t size) {
    std::vector<Region> out;
    std::uint64_t cursor = 0;
    while (cursor < size && out.size() < 12) {
        const std::uint64_t gap = rng.below(64);
        const std::uint64_t off = cursor + gap;
        if (off >= size) break;
        const std::uint64_t len = 1 + rng.below(size - off);
        const std::uint64_t cut = std::min<std::uint64_t>(len, size - off);
        Region r;
        r.offset = off;
        r.size = cut;
        r.ip = rng.gen();
        r.arch = static_cast<Arch>(1 + rng.below(2));
        out.push_back(r);
        cursor = off + cut;
        if (rng.below(3) == 0) break;
    }
    return out;
}

void test_vectors() {
    // x86: CALL +0x100 at offset 0 with ip=0x1000 becomes absolute 0x1000 + 5 + 0x100.
    Bytes code = {0xE8, 0x00, 0x01, 0x00, 0x00, 0x90};
    std::vector<Region> regions = {{0, code.size(), 0x1000, Arch::x86}};
    encode(code, regions);
    require(get32(code, 1) == 0x1105, "x86 absolute target");
    decode(code, regions);
    require(code == Bytes({0xE8, 0x00, 0x01, 0x00, 0x00, 0x90}), "x86 decode");
    // Two calls to the same target from different sites become identical bytes.
    Bytes two = {0xE8, 0x10, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0xE8, 0x08, 0x00, 0x00, 0x00};
    regions = {{0, two.size(), 0, Arch::x86}};
    encode(two, regions);
    require(get32(two, 1) == get32(two, 9), "same target, same bytes");
    // Displacement outside the 25-bit window is left alone.
    Bytes far = {0xE8, 0x00, 0x00, 0x00, 0x40};
    regions = {{0, far.size(), 0, Arch::x86}};
    encode(far, regions);
    require(far == Bytes({0xE8, 0x00, 0x00, 0x00, 0x40}), "far call untouched");
    // arm64 BL at pc 0x400 with imm26 = 0x10 -> absolute word index 0x100 + 0x10.
    Bytes bl(4);
    put32(bl, 0, 0x94000010u);
    regions = {{0, 4, 0x400, Arch::arm64}};
    encode(bl, regions);
    require(get32(bl, 0) == 0x94000110u, "arm64 BL absolute");
    decode(bl, regions);
    require(get32(bl, 0) == 0x94000010u, "arm64 BL decode");
    // x86 RIP-relative mov: 48 8B 05 disp32 at ip 0x2000 -> absolute disp + 0x2000 + 7.
    Bytes rip = {0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00};
    regions = {{0, rip.size(), 0x2000, Arch::x86}};
    encode(rip, regions);
    require(get32(rip, 3) == 0x2017, "rip-relative absolute");
    decode(rip, regions);
    require(rip == Bytes({0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00}), "rip-relative decode");
    // The same global from two sites becomes identical bytes (FF 15 call [rip+x]).
    Bytes got = {0xFF, 0x15, 0x20, 0x00, 0x00, 0x00, 0x90, 0xFF, 0x15, 0x19, 0x00, 0x00, 0x00};
    regions = {{0, got.size(), 0, Arch::x86}};
    encode(got, regions);
    require(get32(got, 2) == get32(got, 9), "GOT slot, same bytes");
    // Unconditional B is left alone.
    put32(bl, 0, 0x14000010u);
    regions = {{0, 4, 0x400, Arch::arm64}};
    encode(bl, regions);
    require(get32(bl, 0) == 0x14000010u, "arm64 leaves B");
    // Invalid regions are rejected.
    Bytes tiny(8);
    bool threw = false;
    try { encode(tiny, {{4, 8, 0, Arch::x86}}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "out-of-range region rejected");
    threw = false;
    try { encode(tiny, {{0, 4, 0, Arch::x86}, {2, 2, 0, Arch::x86}}); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "overlapping regions rejected");
    std::printf("ok vectors\n");
}

void test_elf_detect(const Bytes& self) {
    const auto regions = detect(self);
    require(!regions.empty(), "self ELF has executable regions");
    require(valid(regions, self.size()), "self regions valid");
    std::uint64_t code = 0;
    for (const auto& r : regions) {
        require(r.arch == Arch::x86 || r.arch == Arch::arm64, "arch from e_machine");
        code += r.size;
    }
    require(code < self.size(), "executable sections are a strict subset of the file");
    roundtrip(self, regions, "self ELF");
    // Whole-file fallback for an unreadable section table.
    Bytes broken = self;
    put32(broken, 0x28, 0xFFFFFFFFu);
    put32(broken, 0x2C, 0x7FFFFFFFu); // e_shoff far beyond EOF
    const auto program_headers = detect(broken);
    require(!program_headers.empty() && valid(program_headers, broken.size()), "PT_LOAD fallback");
    broken[0x20] = broken[0x21] = broken[0x22] = broken[0x23] = 0xFF;
    broken[0x24] = broken[0x25] = broken[0x26] = broken[0x27] = 0x7F; // e_phoff beyond EOF too
    const auto whole = detect(broken);
    require(whole.size() == 1 && whole[0].offset == 0 && whole[0].size == broken.size(), "whole-file fallback");
    // Non-executables.
    require(detect(Bytes(1000, 'a')).empty(), "plain data");
    require(detect(Bytes{0x7F, 'E', 'L', 'F'}).empty(), "truncated header");
    std::printf("ok elf detect\n");
}

void test_pe_detect() {
    Bytes pe(0x400, 0);
    pe[0] = 'M'; pe[1] = 'Z';
    put32(pe, 0x3C, 0x80);
    pe[0x80] = 'P'; pe[0x81] = 'E';
    pe[0x84] = 0x64; pe[0x85] = 0x86;         // x86-64
    pe[0x86] = 2;                              // two sections
    pe[0x94] = 0xE0; pe[0x95] = 0x00;          // optional header size 0xE0
    const std::size_t table = 0x80 + 24 + 0xE0;
    // .text: va 0x1000, raw 0x200..0x300, code+execute
    put32(pe, table + 12, 0x1000); put32(pe, table + 16, 0x100); put32(pe, table + 20, 0x200);
    put32(pe, table + 36, 0x60000020u);
    // .data: not executable
    put32(pe, table + 40 + 12, 0x2000); put32(pe, table + 40 + 16, 0x80); put32(pe, table + 40 + 20, 0x300);
    put32(pe, table + 40 + 36, 0xC0000040u);
    const auto regions = detect(pe);
    require(regions.size() == 1 && regions[0].offset == 0x200 && regions[0].size == 0x100 && regions[0].ip == 0x1000 &&
            regions[0].arch == Arch::x86, "PE .text region");
    std::printf("ok pe detect\n");
}

void test_slice_append() {
    std::vector<Region> file = {{100, 50, 0x1000, Arch::x86}, {200, 100, 0x2000, Arch::x86}};
    auto part = slice(file, 120, 100); // covers 120..220
    require(part.size() == 2, "slice count");
    require(part[0].offset == 0 && part[0].size == 30 && part[0].ip == 0x1014, "slice head");
    require(part[1].offset == 80 && part[1].size == 20 && part[1].ip == 0x2000, "slice tail");
    std::vector<Region> joined;
    append_shifted(joined, slice(file, 0, 160), 0);
    append_shifted(joined, slice(file, 160, 140), 160);
    // Splitting then re-joining a contiguous region merges it back.
    require(joined.size() == 2 && joined[0] == file[0] && joined[1] == file[1], "slice/append identity");
    std::printf("ok slice/append\n");
}

void test_header() {
    Rng rng(7);
    for (int i = 0; i < 300; ++i) {
        const std::size_t size = 1 + rng.below(4096);
        const auto regions = random_regions(rng, size);
        const auto header = serialize_header(regions);
        std::size_t pos = 0;
        const auto back = parse_header(header, pos);
        require(back == regions && pos == header.size(), "header round trip");
    }
    // Hostile headers: random bytes must throw or yield bounded output, never crash.
    for (int i = 0; i < 2000; ++i) {
        Bytes junk(rng.below(64));
        for (auto& b : junk) b = rng.byte();
        if (!junk.empty() && rng.below(2)) junk[0] = 1;
        std::size_t pos = 0;
        try {
            const auto regions = parse_header(junk, pos);
            require(regions.size() <= kMaxRegions && pos <= junk.size(), "parsed header bounded");
        } catch (const std::runtime_error&) {
        }
    }
    // Huge claimed count with no data.
    Bytes huge = {1, 0xFF, 0xFF, 0xFF, 0x7F};
    std::size_t pos = 0;
    bool threw = false;
    try { (void)parse_header(huge, pos); } catch (const std::runtime_error&) { threw = true; }
    require(threw, "huge region count rejected");
    std::printf("ok header\n");
}

void fuzz(const Bytes& elf_seed, int cases) {
    Rng rng(0xB1C0DE);
    int detected = 0;
    for (int c = 0; c < cases; ++c) {
        Bytes data;
        const auto kind = rng.below(6);
        if (kind == 0) {
            data.resize(rng.below(2048));
            for (auto& b : data) b = rng.byte();
        } else if (kind == 1) {
            data = x86_like(rng, rng.below(4096));
        } else if (kind == 2) {
            data = arm64_like(rng, rng.below(4096));
        } else {
            // Mutated / truncated ELF image, including cut-off headers.
            const std::size_t cut = kind == 3 ? rng.below(160) : rng.below(elf_seed.size() + 1);
            data.assign(elf_seed.begin(), elf_seed.begin() + static_cast<std::ptrdiff_t>(std::min(cut, elf_seed.size())));
            const auto flips = rng.below(8);
            for (std::uint64_t f = 0; f < flips && !data.empty(); ++f) {
                const std::size_t at = kind == 5 ? rng.below(data.size()) : rng.below(std::min<std::size_t>(data.size(), 0x80));
                data[at] = rng.byte();
            }
            if (kind == 5 && rng.below(2)) {
                // Corrupt a section-header field with a wild 64-bit value.
                if (data.size() > 0x40) put32(data, 0x28 + 4 * rng.below(2), static_cast<std::uint32_t>(rng.gen()));
            }
        }
        const auto found = detect(data);
        require(valid(found, data.size()), "detect() output valid for case " + std::to_string(c));
        if (!found.empty()) ++detected;
        roundtrip(data, found, "detected case " + std::to_string(c));
        if ((kind == 1 || kind == 2) && !data.empty()) {
            const Arch arch = kind == 1 ? Arch::x86 : Arch::arm64;
            roundtrip(data, {{0, data.size(), rng.gen() & 0xFFFFF, arch}}, "whole synthetic case " + std::to_string(c));
        }
        // Arbitrary region lists (misaligned ip, odd lengths, random arch).
        if (!data.empty()) roundtrip(data, random_regions(rng, data.size()), "random regions case " + std::to_string(c));
        // Header serialisation of whatever we found.
        const auto header = serialize_header(found);
        std::size_t pos = 0;
        require(parse_header(header, pos) == found, "header mirrors regions");
    }
    require(detected > cases / 10, "fuzz produced detectable inputs");
    std::printf("ok fuzz %d cases (%d with regions)\n", cases, detected);
}

// ---- optional CLI end-to-end ----------------------------------------------

void run(const std::string& command) {
    if (std::system(command.c_str()) != 0) throw std::runtime_error("command failed: " + command);
}
std::string quote(const fs::path& path) { return "'" + path.string() + "'"; }

void test_cli(const fs::path& cli, const Bytes& elf_seed) {
    std::string pattern = (fs::temp_directory_path() / "halo-bcj-test-XXXXXX").string();
    if (!::mkdtemp(pattern.data())) throw std::runtime_error("mkdtemp failed");
    const fs::path root = pattern;
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code e; fs::remove_all(p, e); } } cleanup{root};
    const auto src = root / "src";
    fs::create_directories(src);
    Rng rng(99);
    write(src / "self.elf", elf_seed);
    write(src / "truncated.elf", Bytes(elf_seed.begin(), elf_seed.begin() + 70));
    write(src / "empty.bin", {});
    Bytes junk(70000);
    for (auto& b : junk) b = rng.byte();
    write(src / "junk.bin", junk);
    write(src / "calls.bin", x86_like(rng, 300000));
    Bytes mangled = elf_seed;
    for (int i = 0; i < 40; ++i) mangled[0x20 + rng.below(0x30)] = rng.byte();
    write(src / "mangled.elf", mangled);
    for (const std::string codec : {"bcj-zstd", "bcj-xz", "bcj-cm3", "auto"}) {
        for (const std::string profile : {"hot", "archive"}) {
            const auto archive = root / (codec + "-" + profile + ".halo");
            const auto out = root / ("out-" + codec + "-" + profile);
            run(quote(cli) + " pack " + quote(src) + " " + quote(archive) + " --profile " + profile + " --codec " + codec +
                " --no-index --no-context --parity off >/dev/null");
            run(quote(cli) + " verify " + quote(archive) + " >/dev/null");
            run(quote(cli) + " unpack " + quote(archive) + " " + quote(out) + " >/dev/null");
            run("diff -r " + quote(src) + " " + quote(out));
            std::printf("ok cli %s/%s %llu bytes\n", codec.c_str(), profile.c_str(),
                        static_cast<unsigned long long>(fs::file_size(archive)));
        }
    }
}
#if !defined(__linux__)
Bytes synthetic_elf64() {
    Bytes elf(0x400, 0);
    elf[0] = 0x7F; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 2; elf[5] = 1; elf[6] = 1;            // ELF64, little-endian, v1
    elf[16] = 2;                                   // ET_EXEC
    elf[18] = 62;                                  // EM_X86_64
    put32(elf, 20, 1);                             // EV_CURRENT
    put32(elf, 32, 0x40);                          // e_phoff = 0x40
    put32(elf, 40, 0x300);                         // e_shoff = 0x300
    elf[52] = 64;                                  // e_ehsize
    elf[54] = 56; elf[56] = 1;                     // e_phentsize = 56, e_phnum = 1
    elf[58] = 64; elf[60] = 2;                     // e_shentsize = 64, e_shnum = 2
    // Program header 0: PT_LOAD (1), PF_R|PF_X (5), offset=0x100, vaddr=0x401000, filesz=0x180
    put32(elf, 0x40 + 0, 1);
    put32(elf, 0x40 + 4, 5);
    put32(elf, 0x40 + 8, 0x100);
    put32(elf, 0x40 + 16, 0x401000);
    put32(elf, 0x40 + 32, 0x180);
    put32(elf, 0x40 + 40, 0x180);
    // Section header 1: SHT_PROGBITS (1), SHF_ALLOC|SHF_EXECINSTR (6), addr=0x401000, offset=0x100, size=0x180
    const std::size_t sh1 = 0x300 + 64;
    put32(elf, sh1 + 4, 1);
    put32(elf, sh1 + 8, 6);
    put32(elf, sh1 + 16, 0x401000);
    put32(elf, sh1 + 24, 0x100);
    put32(elf, sh1 + 32, 0x180);
    // Populate executable section with sample x86-64 CALL/JMP instructions.
    for (std::size_t off = 0x100; off + 5 <= 0x280; off += 8) {
        elf[off] = (off & 8) ? 0xE8 : 0xE9;
        put32(elf, off + 1, static_cast<std::uint32_t>(0x40 - (off - 0x100)));
    }
    return elf;
}
#endif

} // namespace

int main(int argc, char** argv) {
    try {
        test_vectors();
#if defined(__linux__)
        const auto self = read(argc > 2 ? argv[2] : "/proc/self/exe");
#else
        const auto self = (argc > 2) ? read(argv[2]) : synthetic_elf64();
#endif
        test_elf_detect(self);
        test_pe_detect();
        test_slice_append();
        test_header();
        // (self is the ELF seed for the structure tests and the fuzzer)
        fuzz(self, 5000);
        if (argc > 1 && std::string(argv[1]) != "-") test_cli(argv[1], self);
        std::printf("halo_bcj_test passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
