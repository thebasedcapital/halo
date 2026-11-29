#include "halo_sketch.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("halo_sketch_test FAILED: " + msg);
}

// Replicate the legacy non-overlapping 8-byte stride hash extraction from halo_archive_cli.cpp
// (exact 64-bit FNV-1a hash Jaccard without 256-bit bloom saturation).
double legacy_stride8_jaccard(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    auto make_set = [](const std::vector<std::uint8_t>& raw) {
        std::set<std::uint64_t> hashes;
        const std::size_t limit = std::min<std::size_t>(raw.size(), 4096);
        for (std::size_t p = 0; p + 8 <= limit; p += 8) {
            std::uint64_t hash = 14695981039346656037ULL;
            for (std::size_t k = 0; k < 8; ++k) hash = (hash ^ raw[p + k]) * 1099511628211ULL;
            hashes.insert(hash);
        }
        return hashes;
    };
    const auto sa = make_set(a);
    const auto sb = make_set(b);
    std::size_t inter = 0;
    for (const auto h : sa) {
        if (sb.count(h) != 0) ++inter;
    }
    const std::size_t uni = sa.size() + sb.size() - inter;
    return uni == 0 ? 0.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

std::vector<std::uint8_t> make_prose(std::size_t target_bytes, std::uint32_t seed) {
    static const std::array<const char*, 16> sentences = {
        "The open syncmer scheme selects k-mers whose smallest constituent s-mer appears at offset t. ",
        "Linking consecutive syncmers into randstrobes preserves sequence similarity across indels. ",
        "Deterministic archival compression benefits from grouping closely related source documents. ",
        "Piecewise linear convex envelopes detect distribution shifts in amortized constant time. ",
        "Natural language prose exhibits moderate character entropy and frequent word delimiters. ",
        "Modern software repositories mix documentation, build scripts, headers, and test fixtures. ",
        "Content-defined chunking aligns deduplication boundaries without fixed block fragility. ",
        "Exact integer arithmetic ensures reproducible output across x86-64 and aarch64 CPUs. ",
        "Embedded images or compressed tensors inside notebooks behave differently from plain text. ",
        "Minimum description length gating prevents spurious splits inside homogeneous streams. ",
        "Sparse nearest-neighbor ordering maximizes dictionary reuse inside solid archive blocks. ",
        "Branchless sorted-array merging evaluates Jaccard overlap in under one hundred nanoseconds. ",
        "Delta donor selection pairs mutated revisions even after leading header insertions. ",
        "Verification checks every chunk digest and canonical logical merkle root end to end. ",
        "Seekable neural coding accelerates random access into large archival knowledge stores. ",
        "Zero third-party dependencies keep the native toolchain self-contained and auditable. ",
    };
    std::mt19937 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(target_bytes + 128);
    std::size_t line = 0;
    while (out.size() < target_bytes) {
        const char* s = sentences[rng() % sentences.size()];
        for (const char* p = s; *p != '\0'; ++p) out.push_back(static_cast<std::uint8_t>(*p));
        if (++line % 3 == 0) {
            const std::string tag = "[sec-" + std::to_string(line) + "]\n";
            out.insert(out.end(), tag.begin(), tag.end());
        }
    }
    out.resize(target_bytes);
    return out;
}

std::vector<std::uint8_t> make_random_bytes(std::size_t n, std::uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::uint8_t> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
    return out;
}

std::vector<std::uint8_t> make_base64_bytes(std::size_t n, std::uint32_t seed) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::mt19937_64 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(n);
    std::size_t col = 0;
    while (out.size() < n) {
        if (col == 76) {
            out.push_back('\n');
            col = 0;
        } else {
            out.push_back(static_cast<std::uint8_t>(kAlphabet[rng() & 63U]));
            ++col;
        }
    }
    out.resize(n);
    return out;
}

void test_syncmer_indel_invariance() {
    // Non-repeating 10 KB unique-line log/code file: a 1-byte insertion at byte 0
    // destroys 100% of legacy non-overlapping 8-byte stride hashes!
    std::vector<std::uint8_t> base;
    base.reserve(10 * 1024);
    std::mt19937_64 rng(777);
    for (int line = 0; base.size() < 10 * 1024; ++line) {
        const std::string row = "rec_" + std::to_string(line) + "_val_" +
                                std::to_string(rng() % 99999999ULL) + "_tag_" +
                                std::to_string(rng() % 99999999ULL) + "\n";
        base.insert(base.end(), row.begin(), row.end());
    }
    base.resize(10 * 1024);

    std::vector<std::uint8_t> shifted;
    shifted.reserve(base.size() + 1);
    shifted.push_back('X');  // 1-byte insertion at byte 0!
    shifted.insert(shifted.end(), base.begin(), base.end());

    const double old_j = legacy_stride8_jaccard(base, shifted);
    const auto sk_base = halo::sketch::compute_syncmer_sketch(base);
    const auto sk_shifted = halo::sketch::compute_syncmer_sketch(shifted);
    const double new_j = halo::sketch::syncmer_jaccard(sk_base, sk_shifted);

    require(old_j < 0.01, "expected legacy stride-8 Jaccard ~0.00 after byte-0 insertion, got " + std::to_string(old_j));
    require(sk_base.count == 64 && sk_shifted.count == 64, "expected full 64-hash sketches on 10 KB file");
    // Verify strictly ascending distinct hashes
    for (std::uint8_t i = 1; i < sk_base.count; ++i) {
        require(sk_base.hashes[i - 1] < sk_base.hashes[i], "sketch hashes must be strictly sorted & distinct");
    }
    require(new_j > 0.90, "expected Open-Syncmer Randstrobe Jaccard > 0.90 after byte-0 insertion, got " + std::to_string(new_j));

    // Also test deletion at byte 0 + middle edit
    std::vector<std::uint8_t> edited(base.begin() + 1, base.end());
    edited[5000] ^= 0x1F;
    const auto sk_edited = halo::sketch::compute_syncmer_sketch(edited);
    const double edit_j = halo::sketch::syncmer_jaccard(sk_base, sk_edited);
    require(edit_j > 0.85, "expected Jaccard > 0.85 after byte-0 deletion + mid edit, got " + std::to_string(edit_j));

    // Unrelated data should have near-zero Jaccard
    const auto noise = make_random_bytes(10 * 1024, 999);
    const auto sk_noise = halo::sketch::compute_syncmer_sketch(noise);
    const double noise_j = halo::sketch::syncmer_jaccard(sk_base, sk_noise);
    require(noise_j < 0.05, "unrelated files should have Jaccard < 0.05, got " + std::to_string(noise_j));

    // Tiny files & empty file edge cases
    const auto sk_empty = halo::sketch::compute_syncmer_sketch({});
    require(sk_empty.count == 0 && halo::sketch::syncmer_jaccard(sk_empty, sk_base) == 0.0, "empty sketch mismatch");
    const std::vector<std::uint8_t> tiny = {'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd'};
    const auto sk_tiny = halo::sketch::compute_syncmer_sketch(tiny);
    require(sk_tiny.count > 0 && halo::sketch::syncmer_jaccard(sk_tiny, sk_tiny) == 1.0, "tiny sketch self-jaccard != 1");

    std::cout << "PASS syncmer_indel_invariance: byte-0 insert old_stride8_jaccard="
              << std::fixed << std::setprecision(4) << old_j
              << " new_syncmer_jaccard=" << new_j
              << " del+mid_edit_jaccard=" << edit_j
              << " unrelated_jaccard=" << noise_j << "\n";
}

void test_open_closed_repetitive_coverage() {
    // 1. Pure constant & short-period (periods 1, 2, 3, 4) 4 KiB payloads:
    //    Pure open syncmer (t = 4) mathematically emits 0 syncmers on all of these,
    //    whereas open-closed coverage samples content-defined closed syncmers.
    const std::vector<std::uint8_t> zeros(4096, 0x00);
    std::vector<std::uint8_t> per2(4096);
    std::vector<std::uint8_t> per3(4096);
    std::vector<std::uint8_t> per4(4096);
    for (std::size_t i = 0; i < 4096; ++i) {
        per2[i] = static_cast<std::uint8_t>((i & 1U) == 0 ? 0x12 : 0x34);
        per3[i] = static_cast<std::uint8_t>("XYZ"[i % 3]);
        per4[i] = static_cast<std::uint8_t>("ABCD"[i & 3U]);
    }

    const auto sk_zero = halo::sketch::compute_syncmer_sketch(zeros);
    const auto sk_per2 = halo::sketch::compute_syncmer_sketch(per2);
    const auto sk_per3 = halo::sketch::compute_syncmer_sketch(per3);
    const auto sk_per4 = halo::sketch::compute_syncmer_sketch(per4);

    require(sk_zero.count > 0 && halo::sketch::syncmer_jaccard(sk_zero, sk_zero) == 1.0,
            "open-closed coverage must produce non-empty sketch on 4 KiB all-zero run");
    require(sk_per2.count > 0 && halo::sketch::syncmer_jaccard(sk_per2, sk_per2) == 1.0,
            "open-closed coverage must produce non-empty sketch on 4 KiB period-2 run");
    require(sk_per3.count > 0 && halo::sketch::syncmer_jaccard(sk_per3, sk_per3) == 1.0,
            "open-closed coverage must produce non-empty sketch on 4 KiB period-3 run");
    require(sk_per4.count > 0 && halo::sketch::syncmer_jaccard(sk_per4, sk_per4) == 1.0,
            "open-closed coverage must produce non-empty sketch on 4 KiB period-4 run");
    require(halo::sketch::syncmer_jaccard(sk_zero, sk_per4) == 0.0 &&
            halo::sketch::syncmer_jaccard(sk_per3, sk_per4) == 0.0,
            "distinct periodic patterns should not collide in sketch hashes");

    // Short constant payload (13 <= len < 22) should also yield a valid non-empty sketch.
    const std::vector<std::uint8_t> short_zeros(16, 0x00);
    const auto sk_short_zero = halo::sketch::compute_syncmer_sketch(short_zeros);
    require(sk_short_zero.count > 0 && halo::sketch::syncmer_jaccard(sk_short_zero, sk_short_zero) == 1.0,
            "short 16-byte constant payload must produce non-empty deterministic sketch");

    // 2. 8 KiB zero-padded + period-4 structured payload (128 x 64B records:
    //    48B zero padding + 16B period-4 pattern repeated 4x):
    //    Verify full 64-hash sketch and strong shift + edit invariance.
    std::vector<std::uint8_t> payload;
    payload.reserve(128 * 64);
    std::mt19937_64 rng(1337);
    for (int rec = 0; rec < 128; ++rec) {
        payload.insert(payload.end(), 48, 0x00);
        std::array<std::uint8_t, 4> pat{};
        for (auto& b : pat) {
            b = static_cast<std::uint8_t>(1U + (rng() % 255U));
        }
        for (int rep = 0; rep < 4; ++rep) {
            payload.insert(payload.end(), pat.begin(), pat.end());
        }
    }

    std::vector<std::uint8_t> shifted;
    shifted.reserve(payload.size() + 1);
    shifted.push_back('X');  // 1-byte shift at byte 0
    shifted.insert(shifted.end(), payload.begin(), payload.end());

    std::vector<std::uint8_t> shifted_edited = shifted;
    shifted_edited[4096 + 50] ^= 0x5A;  // mid-file payload mutation

    const auto sk_base = halo::sketch::compute_syncmer_sketch(payload);
    const auto sk_shifted = halo::sketch::compute_syncmer_sketch(shifted);
    const auto sk_edited = halo::sketch::compute_syncmer_sketch(shifted_edited);

    require(sk_base.count == 64 && sk_shifted.count == 64 && sk_edited.count == 64,
            "expected full 64-hash sketches on 8 KiB zero-padded periodic payload");
    for (std::uint8_t i = 1; i < sk_base.count; ++i) {
        require(sk_base.hashes[i - 1] < sk_base.hashes[i],
                "repetitive payload sketch hashes must be strictly sorted & distinct");
    }

    const double shift_j = halo::sketch::syncmer_jaccard(sk_base, sk_shifted);
    const double edit_j = halo::sketch::syncmer_jaccard(sk_base, sk_edited);
    require(shift_j > 0.85,
            "expected Open-Closed Jaccard > 0.85 on shifted repetitive payload, got " + std::to_string(shift_j));
    require(edit_j > 0.80,
            "expected Open-Closed Jaccard > 0.80 on shifted+edited repetitive payload, got " + std::to_string(edit_j));

    const auto noise = make_random_bytes(payload.size(), 1338);
    const auto sk_noise = halo::sketch::compute_syncmer_sketch(noise);
    const double noise_j = halo::sketch::syncmer_jaccard(sk_base, sk_noise);
    require(noise_j < 0.05,
            "repetitive payload vs unrelated random should have Jaccard < 0.05, got " + std::to_string(noise_j));

    std::cout << "PASS open_closed_repetitive_coverage: zero_cnt=" << static_cast<int>(sk_zero.count)
              << " per4_cnt=" << static_cast<int>(sk_per4.count)
              << " struct_cnt=" << static_cast<int>(sk_base.count)
              << " shift_jaccard=" << std::fixed << std::setprecision(4) << shift_j
              << " shift+edit_jaccard=" << edit_j
              << " unrelated_jaccard=" << noise_j << "\n";
}

void test_syncmer_throughput_and_jaccard_ns() {
    const auto buf1m = make_prose(1024 * 1024, 202);
    const auto buf256k = make_prose(256 * 1024, 203);

    // Warmup
    volatile std::uint64_t sink = 0;
    sink ^= halo::sketch::compute_syncmer_sketch(buf1m).hashes[0];

    constexpr int kItersStrided = 40;
    double ms_per_mb_strided = 1e9;
    for (int round = 0; round < 3; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kItersStrided; ++i) {
            const auto sk = halo::sketch::compute_syncmer_sketch(buf1m);
            sink ^= sk.hashes[0];
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double cur =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kItersStrided);
        if (cur < ms_per_mb_strided) ms_per_mb_strided = cur;
    }

    constexpr int kItersFull = 20;
    const auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kItersFull; ++i) {
        const auto sk = halo::sketch::compute_syncmer_sketch_full(buf256k);
        sink ^= sk.hashes[0];
    }
    const auto t3 = std::chrono::steady_clock::now();
    // 256 KiB = 0.25 MiB -> multiply by 4 to get ms/MiB full-scan rate
    const double ms_per_mb_full =
        (std::chrono::duration<double, std::milli>(t3 - t2).count() / static_cast<double>(kItersFull)) * 4.0;

    // Benchmark Jaccard latency (ns/call)
    const auto sk_a = halo::sketch::compute_syncmer_sketch(buf1m);
    const auto sk_b = halo::sketch::compute_syncmer_sketch(buf256k);
    constexpr int kJaccardIters = 100000;
    const auto t4 = std::chrono::steady_clock::now();
    std::uint32_t acc = 0;
    for (int i = 0; i < kJaccardIters; ++i) {
        acc += halo::sketch::syncmer_intersection(sk_a, sk_b);
    }
    const auto t5 = std::chrono::steady_clock::now();
    sink ^= acc;
    const double ns_per_jaccard =
        std::chrono::duration<double, std::nano>(t5 - t4).count() / static_cast<double>(kJaccardIters);

    // Guard against algorithmic regressions across both Release (~0.7 ms/MB) and sanitizer/loaded builds (~2.8 ms/MB).
    constexpr double kMaxStridedMsPerMb = 5.0;
    require(ms_per_mb_strided < kMaxStridedMsPerMb,
            "strided sketch throughput too slow: " + std::to_string(ms_per_mb_strided) +
                " ms/MB (target < " + std::to_string(kMaxStridedMsPerMb) + ")");
    std::cout << "PASS syncmer_throughput: strided_1MB=" << std::fixed << std::setprecision(3)
              << ms_per_mb_strided << " ms/MB full_scan_rate=" << ms_per_mb_full
              << " ms/MB jaccard=" << std::setprecision(1) << ns_per_jaccard
              << " ns/call (sink=" << (sink & 1U) << ")\n";
}

void test_syncmer_tsp_ordering() {
    // Interleave 3 distinct document families x 3 shifted revisions each: [A0, B0, C0, A1, B1, C1, A2, B2, C2]
    std::vector<halo::sketch::SyncmerSketch> sketches;
    std::vector<int> family_id;
    const std::array<std::vector<std::uint8_t>, 3> bases = {
        make_prose(16 * 1024, 301),
        make_prose(16 * 1024, 302),
        make_prose(16 * 1024, 303),
    };
    for (int rev = 0; rev < 3; ++rev) {
        for (int fam = 0; fam < 3; ++fam) {
            std::vector<std::uint8_t> doc;
            for (int pad = 0; pad < rev; ++pad) doc.push_back(static_cast<std::uint8_t>('A' + pad));
            doc.insert(doc.end(), bases[fam].begin(), bases[fam].end());
            sketches.push_back(halo::sketch::compute_syncmer_sketch(doc));
            family_id.push_back(fam);
        }
    }
    const auto res = halo::sketch::order_by_syncmer_tsp(sketches, [](std::size_t a, std::size_t b) { return a < b; });
    require(res.permutation.size() == sketches.size(), "TSP permutation size mismatch");
    require(res.ordered_adj_milli > res.original_adj_milli + 3000,
            "TSP should dramatically improve adjacent locality on interleaved shifted families");
    // Count family transitions: interleaved has 8 transitions; optimal has exactly 2!
    int transitions = 0;
    for (std::size_t i = 0; i + 1 < res.permutation.size(); ++i) {
        if (family_id[res.permutation[i]] != family_id[res.permutation[i + 1]]) ++transitions;
    }
    require(transitions == 2, "expected 2 family transitions in TSP order, got " + std::to_string(transitions));
    std::cout << "PASS syncmer_tsp_ordering: orig_adj_milli=" << res.original_adj_milli
              << " tsp_adj_milli=" << res.ordered_adj_milli
              << " family_transitions=" << transitions << " (down from 8)\n";
}

void test_exfocus_homogeneous() {
    // 1. Pure prose (100 KB) -> 0 splits
    const auto prose = make_prose(100 * 1024, 401);
    const auto s_prose = halo::sketch::segment_polyglot(prose);
    require(s_prose.size() == 1 && s_prose[0].offset == 0 && s_prose[0].size == prose.size() &&
            s_prose[0].regime == halo::sketch::Regime::Text,
            "pure prose must have 0 splits (got " + std::to_string(s_prose.size()) + ")");

    // 2. Pure random binary (100 KB) -> 0 splits
    const auto rnd = make_random_bytes(100 * 1024, 402);
    const auto s_rnd = halo::sketch::segment_polyglot(rnd);
    require(s_rnd.size() == 1 && s_rnd[0].offset == 0 && s_rnd[0].size == rnd.size() &&
            s_rnd[0].regime == halo::sketch::Regime::Binary,
            "pure random binary must have 0 splits (got " + std::to_string(s_rnd.size()) + ")");

    // 3. Pure base64 (64 KB) -> 0 splits
    const auto b64 = make_base64_bytes(64 * 1024, 403);
    const auto s_b64 = halo::sketch::segment_polyglot(b64);
    require(s_b64.size() == 1 && s_b64[0].regime == halo::sketch::Regime::Base64,
            "pure base64 must have 0 splits (got " + std::to_string(s_b64.size()) + ")");

    // 4. Pure zero padding (64 KB) -> 0 splits
    const std::vector<std::uint8_t> zeros(64 * 1024, 0);
    const auto s_zero = halo::sketch::segment_polyglot(zeros);
    require(s_zero.size() == 1 && s_zero[0].regime == halo::sketch::Regime::Padding,
            "pure zeros must have 0 splits");

    // 5. Tar-like prose with brief 512-byte zero headers every 32 KB -> 0 splits (headers < 8 KiB)
    std::vector<std::uint8_t> tar_like;
    for (int i = 0; i < 4; ++i) {
        tar_like.insert(tar_like.end(), 512, 0);
        const auto chunk = make_prose(32 * 1024, 410 + static_cast<std::uint32_t>(i));
        tar_like.insert(tar_like.end(), chunk.begin(), chunk.end());
    }
    const auto s_tar = halo::sketch::segment_polyglot(tar_like);
    require(s_tar.size() == 1, "brief 512B tar headers must not cause splits (got " + std::to_string(s_tar.size()) + ")");

    std::cout << "PASS exfocus_homogeneous: prose=1 binary=1 base64=1 zeros=1 tar_512B_headers=1 (0 false splits)\n";
}

void test_exfocus_polyglot_boundaries() {
    // 1. Prose (32 KB) + Random Binary (16 KB) + Prose (32 KB)
    const std::size_t b1 = 32 * 1024;
    const std::size_t b2 = b1 + 16 * 1024;
    const auto p1 = make_prose(32 * 1024, 501);
    const auto bin = make_random_bytes(16 * 1024, 502);
    const auto p2 = make_prose(32 * 1024, 503);
    std::vector<std::uint8_t> poly_bin;
    poly_bin.insert(poly_bin.end(), p1.begin(), p1.end());
    poly_bin.insert(poly_bin.end(), bin.begin(), bin.end());
    poly_bin.insert(poly_bin.end(), p2.begin(), p2.end());

    const auto segs_bin = halo::sketch::segment_polyglot(poly_bin);
    require(segs_bin.size() == 3,
            "prose+16KB_bin+prose expected 3 segments, got " + std::to_string(segs_bin.size()));
    require(segs_bin[0].regime == halo::sketch::Regime::Text &&
            segs_bin[1].regime == halo::sketch::Regime::Binary &&
            segs_bin[2].regime == halo::sketch::Regime::Text,
            "prose+16KB_bin+prose regimes mismatch");
    const std::ptrdiff_t err1 = static_cast<std::ptrdiff_t>(segs_bin[1].offset) - static_cast<std::ptrdiff_t>(b1);
    const std::ptrdiff_t err2 = static_cast<std::ptrdiff_t>(segs_bin[2].offset) - static_cast<std::ptrdiff_t>(b2);
    require(std::abs(err1) <= 128 && std::abs(err2) <= 128,
            "prose+16KB_bin+prose boundary error exceeded +-128B: err1=" + std::to_string(err1) +
            " err2=" + std::to_string(err2));
    require(segs_bin[0].offset == 0 &&
            segs_bin[0].size + segs_bin[1].size + segs_bin[2].size == poly_bin.size(),
            "segments must form exact partition");

    // 2. Prose (32 KB) + Base64 (16 KB) + Prose (32 KB)
    const auto b64 = make_base64_bytes(16 * 1024, 504);
    std::vector<std::uint8_t> poly_b64;
    poly_b64.insert(poly_b64.end(), p1.begin(), p1.end());
    poly_b64.insert(poly_b64.end(), b64.begin(), b64.end());
    poly_b64.insert(poly_b64.end(), p2.begin(), p2.end());

    const auto segs_b64 = halo::sketch::segment_polyglot(poly_b64);
    require(segs_b64.size() == 3,
            "prose+16KB_b64+prose expected 3 segments, got " + std::to_string(segs_b64.size()));
    require(segs_b64[0].regime == halo::sketch::Regime::Text &&
            segs_b64[1].regime == halo::sketch::Regime::Base64 &&
            segs_b64[2].regime == halo::sketch::Regime::Text,
            "prose+16KB_b64+prose regimes mismatch");
    const std::ptrdiff_t berr1 = static_cast<std::ptrdiff_t>(segs_b64[1].offset) - static_cast<std::ptrdiff_t>(b1);
    const std::ptrdiff_t berr2 = static_cast<std::ptrdiff_t>(segs_b64[2].offset) - static_cast<std::ptrdiff_t>(b2);
    require(std::abs(berr1) <= 128 && std::abs(berr2) <= 128,
            "prose+16KB_b64+prose boundary error exceeded +-128B: err1=" + std::to_string(berr1) +
            " err2=" + std::to_string(berr2));
    require(segs_b64[0].size + segs_b64[1].size + segs_b64[2].size == poly_b64.size(),
            "base64 polyglot segments must form exact partition");

    // 3. Throughput check on 1 MB polyglot buffer
    std::vector<std::uint8_t> big;
    big.reserve(1024 * 1024);
    const auto p256 = make_prose(256 * 1024, 601);
    const auto r256 = make_random_bytes(256 * 1024, 602);
    const auto b256 = make_base64_bytes(256 * 1024, 603);
    const auto p256b = make_prose(256 * 1024, 604);
    big.insert(big.end(), p256.begin(), p256.end());
    big.insert(big.end(), r256.begin(), r256.end());
    big.insert(big.end(), b256.begin(), b256.end());
    big.insert(big.end(), p256b.begin(), p256b.end());

    const auto t0 = std::chrono::steady_clock::now();
    std::size_t seg_cnt = 0;
    for (int i = 0; i < 20; ++i) {
        seg_cnt = halo::sketch::segment_polyglot(big).size();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double focus_ms_per_mb = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    require(seg_cnt == 4, "1MB 4-regime polyglot expected 4 segments, got " + std::to_string(seg_cnt));

    std::cout << "PASS exfocus_polyglot: bin_err=(" << err1 << "B," << err2 << "B) "
              << "b64_err=(" << berr1 << "B," << berr2 << "B) "
              << "1MB_4regime_speed=" << std::fixed << std::setprecision(3) << focus_ms_per_mb << " ms/MB\n";
}

}  // namespace

int main() {
    try {
        test_syncmer_indel_invariance();
        test_open_closed_repetitive_coverage();
        test_syncmer_throughput_and_jaccard_ns();
        test_syncmer_tsp_ordering();
        test_exfocus_homogeneous();
        test_exfocus_polyglot_boundaries();
        std::cout << "ALL halo_sketch_test checks PASSED\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
}
