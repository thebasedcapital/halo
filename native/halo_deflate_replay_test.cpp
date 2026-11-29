#include "halo_deflate_replay.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
Bytes load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "opening input");
    return Bytes(std::istreambuf_iterator<char>(in), {});
}
std::uint32_t number(std::istream& in) {
    std::uint32_t n = 0;
    for (unsigned i = 0; i < 4; ++i) { const auto b = in.get(); check(b >= 0, "truncated vector"); n |= std::uint32_t(b) << (8 * i); }
    return n;
}
Bytes take(std::istream& in, std::size_t size) {
    check(size <= 16u * 1024u * 1024u, "oversize test vector");
    Bytes data(size);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    check(std::size_t(in.gcount()) == size, "truncated payload");
    return data;
}
halo::deflate_replay::Analysis exact(const Bytes& raw, const Bytes& compressed, bool compact) {
    const auto inflated = halo::deflate_replay::inflate(compressed, raw.size());
    check(inflated && inflated->bytes == raw && inflated->consumed == compressed.size(), "inflate mismatch");
    auto a = halo::deflate_replay::analyze(compressed, raw.size(), 16u * 1024u * 1024u);
    check(a && a->inflated == raw && a->consumed == compressed.size(), "analyze mismatch");
    check(halo::deflate_replay::reconstruct(a->inflated, a->recipe) == compressed, "reconstruct mismatch");
    if (compact) check(a->recipe.size() <= 16, "parameter recipe exceeds 16 bytes");
    return std::move(*a);
}
void vectors(const std::string& path, bool require_compact = true) {
    std::ifstream in(path, std::ios::binary);
    check(bool(in), "opening vectors");
    std::size_t count = 0, parameter = 0, structural = 0, large = 0, largest = 0;
    while (in.peek() != std::char_traits<char>::eof()) {
        const auto id = number(in), raw_size = number(in), compressed_size = number(in);
        const auto raw = take(in, raw_size), compressed = take(in, compressed_size);
        try {
            const auto a = exact(raw, compressed, false);
            if (a.recipe[0] == 1) ++parameter; else ++structural;
            largest = std::max(largest, a.recipe.size());
            if (a.recipe.size() > 16) {
                ++large;
                if (large <= 20) std::cout << "NONCOMPACT id=" << id << " recipe=" << a.recipe.size() << " compressed=" << compressed.size() << '\n';
            }
            ++count;
        } catch (const std::exception& e) { throw std::runtime_error("vector " + std::to_string(id) + ": " + e.what()); }
    }
    std::cout << "VECTORS count=" << count << " parameter=" << parameter << " structural=" << structural
              << " over16=" << large << " largest_recipe=" << largest << '\n';
    if (require_compact) check(!large, "zlib matrix has noncompact recipes");
}
void probe(const std::string& path) {
    const auto data = load(path);
    const auto start = std::chrono::steady_clock::now();
    const auto a = halo::deflate_replay::analyze(data, 256u * 1024u * 1024u, 256u * 1024u * 1024u);
    const auto analyzed = std::chrono::steady_clock::now();
    check(bool(a), "probe analyze failed");
    const auto reconstructed = halo::deflate_replay::reconstruct(a->inflated, a->recipe);
    const auto end = std::chrono::steady_clock::now();
    check(reconstructed.size() == a->consumed && std::equal(reconstructed.begin(), reconstructed.end(), data.begin()), "probe reconstruct mismatch");
    const auto mb = double(a->inflated.size()) / 1000000;
    std::cout << "PROBE path=" << path << " raw=" << a->inflated.size() << " compressed=" << a->consumed
              << " recipe=" << a->recipe.size() << " mode=" << (a->recipe[0] == 1 ? "parameter" : a->recipe[0] == 3 ? "predictive" : "structural")
              << " predictor=" << (a->recipe[0] == 3 ? "native" : a->recipe[0] != 1 ? "none" : a->recipe[1] & 128 ? "gnu" : "native")
              << " exact=1 analyze_MBps=" << mb / std::chrono::duration<double>(analyzed - start).count()
              << " reconstruct_MBps=" << mb / std::chrono::duration<double>(end - analyzed).count() << '\n';
}
void large_bound() {
    Bytes raw(257u * 1024u * 1024u, 0);
    const auto compressed = halo::deflate_replay::compress(raw, 1);
    const auto inflated = halo::deflate_replay::inflate(compressed, raw.size());
    check(inflated && inflated->bytes == raw && inflated->consumed == compressed.size(),
          "generic inflater retained replay-specific size clamp");
    check(!halo::deflate_replay::inflate(compressed, 1024), "generic caller bound ignored");
    std::cout << "LARGE_BOUND raw=" << raw.size() << " compressed=" << compressed.size() << " exact=1 caller_budget=pass\n";
}
void recipe_versions() {
    using halo::deflate_replay::compress;
    using halo::deflate_replay::reconstruct;
    check(reconstruct({}, Bytes{1,6,62}) == Bytes({3,0}), "legacy parameter recipe");
    check(reconstruct({}, Bytes{2,0,2,5,3,3,0,0,63}) == Bytes({3,252}),
          "legacy structural recipe");
    const auto packed = compress(Bytes{3,3,0,0,63});
    Bytes legacy{2,1,2,5};
    legacy.insert(legacy.end(), packed.begin(), packed.end());
    check(reconstruct({}, legacy) == Bytes({3,252}), "packed legacy structural recipe");
    // A native empty block, with a terminal-padding correction. This tests
    // mode 3 even if size selection quite correctly prefers mode 2 here.
    const auto delta = compress(Bytes{0,0,0,63});
    Bytes predictive{3,6,2,5,4};
    predictive.insert(predictive.end(), delta.begin(), delta.end());
    check(reconstruct({}, predictive) == Bytes({3,252}), "predictive terminal padding");
    // Force a literal and the alternate length-258 tag instead of copying any
    // predictor decisions. Native prediction uses distance 1 for this run.
    const auto edits = compress(Bytes{0,131,2,0,0,1,0,28,31,0,0,15});
    Bytes alternate{3,6,5,9,12};
    alternate.insert(alternate.end(), edits.begin(), edits.end());
    check(reconstruct(Bytes(259,65), alternate) == Bytes({115,28,249,0,240}),
          "predictive literal/match and alternate length258");
    for (std::size_t n = 0; n < predictive.size(); ++n) {
        bool rejected = false;
        try { (void)reconstruct({}, std::span(predictive).first(n)); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "truncated predictive recipe accepted");
    }
    for (const auto& invalid : {
            Bytes{3,6,1,128,128,128,128,1,0},
            Bytes{3,6,2,5,128,128,128,128,1},
            Bytes{3,5,2,5,4}}) {
        bool rejected = false;
        try { (void)reconstruct({}, invalid); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "invalid predictive budget or parameters accepted");
    }
    bool rejected = false;
    try { (void)reconstruct({}, predictive, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "predictive compressed budget ignored");
}
void self_test() {
    recipe_versions();
    std::mt19937 rng(0x48445231);
    Bytes text, binary(2048), empty, one{255};
    const std::string line = "HALO byte-exact native deflate replay: repeated text and numbers 0123456789.\n";
    for (unsigned i = 0; i < 40; ++i) text.insert(text.end(), line.begin(), line.end());
    for (auto& b : binary) b = static_cast<std::uint8_t>(rng());
    std::size_t matrix = 0;
    for (unsigned level = 0; level <= 9; ++level)
        for (auto window : {9u,12u,15u}) for (auto memory : {1u,8u,9u})
            for (unsigned strategy = 0; strategy <= 4; ++strategy)
                for (const auto* raw : {&text,&binary,&empty,&one}) {
                    const auto compressed = halo::deflate_replay::compress(*raw, level, window, memory, strategy);
                    exact(*raw, compressed, true);
                    ++matrix;
                }
    const auto seed = halo::deflate_replay::compress(text);
    std::size_t accepted = 0;
    for (unsigned iteration = 0; iteration < 5000; ++iteration) {
        Bytes candidate;
        if (iteration % 3 == 0) {
            candidate = seed;
            const auto edits = 1 + rng() % 4;
            for (unsigned j = 0; j < edits; ++j) candidate[rng() % candidate.size()] ^= static_cast<std::uint8_t>(1u << (rng() % 8));
            if (iteration % 5 == 0) candidate.resize(rng() % candidate.size());
        } else {
            candidate.resize(rng() % 128);
            for (auto& b : candidate) b = static_cast<std::uint8_t>(rng());
        }
        const auto a = halo::deflate_replay::analyze(candidate, 8192, 65536);
        if (a) {
            const auto rebuilt = halo::deflate_replay::reconstruct(a->inflated, a->recipe);
            check(rebuilt.size() == a->consumed && std::equal(rebuilt.begin(), rebuilt.end(), candidate.begin()), "fuzz replay mismatch");
            ++accepted;
        }
        Bytes recipe(rng() % 64);
        for (auto& b : recipe) b = static_cast<std::uint8_t>(rng());
        try { (void)halo::deflate_replay::reconstruct(one, recipe); }
        catch (const std::runtime_error&) {}
    }
    Bytes expansion(4u * 1024u * 1024u, 0);
    const auto bomb = halo::deflate_replay::compress(expansion);
    check(!halo::deflate_replay::analyze(bomb, 1024, 65536), "inflated budget not enforced");
    check(!halo::deflate_replay::inflate(bomb, 0), "zero inflate budget not enforced");
    check(!halo::deflate_replay::analyze(seed, text.size(), 1), "recipe budget not enforced");
    const auto with_trailer = [&] { auto data = seed; data.insert(data.end(), {0,255,7}); return data; }();
    const auto a = halo::deflate_replay::analyze(with_trailer, text.size(), 65536);
    check(a && a->consumed == seed.size(), "trailing bytes consumed");
    exact({}, Bytes{3,252}, false); // Nonzero terminal padding.
    exact({}, Bytes{249,0,0,255,255}, false); // Nonzero stored alignment.
    exact(Bytes(259,65), Bytes{115,28,249,0,240}, false); // Length 258 via code 284.
    const auto dictionary = Bytes(32768, 65);
    const auto dictionary_match = halo::deflate_replay::inflate(Bytes{3,2,0}, 3, dictionary);
    check(dictionary_match && dictionary_match->bytes == Bytes(3,65), "preset dictionary mismatch");
    const auto generic = halo::deflate_replay::inflate(seed, 1024ull * 1024ull * 1024ull);
    check(generic && generic->bytes == text, "generic caller bound failed");
    const auto unlimited = halo::deflate_replay::inflate(seed, std::numeric_limits<std::size_t>::max());
    check(unlimited && unlimited->bytes == text, "maximum caller byte budget overflowed");
    bool rejected = false;
    try { (void)halo::deflate_replay::reconstruct(a->inflated, a->recipe, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "compressed output budget ignored");
    rejected = false;
    try {
        // One compressed byte cannot authorize a 256 MiB replay program.
        (void)halo::deflate_replay::reconstruct(one, Bytes{2,1,1,128,128,128,128,1}, 1);
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "huge program accepted before output budget check");
    std::cout << "SELFTEST matrix=" << matrix << " fuzz=5000 accepted=" << accepted << " budgets=pass trailing=pass\n";
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--vectors") vectors(argv[2]);
        else if (argc == 3 && std::string(argv[1]) == "--replay-vectors") vectors(argv[2], false);
        else if (argc == 3 && std::string(argv[1]) == "--probe") probe(argv[2]);
        else if (argc == 2 && std::string(argv[1]) == "--large-bound") large_bound();
        else if (argc == 5 && std::string(argv[1]) == "--gnu-fixture") {
            const auto raw = load(argv[2]), compressed = load(argv[3]);
            const auto level = static_cast<unsigned>(std::stoul(argv[4]));
            check(level >= 1 && level <= 9, "GNU fixture level");
            const Bytes recipe{1, static_cast<std::uint8_t>(level | 128), 62};
            check(halo::deflate_replay::reconstruct(raw, recipe, compressed.size()) == compressed,
                  "GNU flavor does not reproduce fixture");
            std::cout << "GNU_FIXTURE raw=" << raw.size() << " compressed=" << compressed.size() << " level=" << level << " exact=1\n";
        }
        else if ((argc == 4 || argc == 5) && std::string(argv[1]) == "--encode") {
            const auto dictionary = argc == 5 ? load(argv[4]) : Bytes{};
            const auto data = halo::deflate_replay::compress(load(argv[2]), dictionary.empty() ? 6 : 9, 15, 8, 0, dictionary);
            std::ofstream out(argv[3], std::ios::binary);
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            check(bool(out), "writing encoded file");
        } else if (argc == 1) self_test();
        else throw std::runtime_error("usage: halo_deflate_replay_test [--vectors FILE | --replay-vectors FILE | --probe RAW_DEFLATE | --large-bound | --encode INPUT OUTPUT [DICTIONARY] | --gnu-fixture RAW DEFLATE LEVEL]");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
