// Model-free unit tests & synthetic benchmark for HSEM1/HSEM2/HSEM3/HSEM4
// (exact orthogonal rotation + GHA preconditioner, Extended RaBitQ / FlyHash / BlockQuant2 codecs,
//  legacy v1 compatibility, hostile input rejection, integer ranking, passage plan).
//   halo_hsem_test              run all checks
//   halo_hsem_test plan FILE    print the passage plan of FILE as "start end" lines (compared with tools/hsem/passages.py)
//   halo_hsem_test bench        run 10K-passage synthetic recall/throughput/size benchmark
#include "halo_hsem.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace halo::hsem;

namespace {

__extension__ typedef __int128 int128;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

bool throws(const std::vector<std::uint8_t>& bytes) {
    try {
        (void)decode_section(bytes.data(), bytes.size());
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

std::vector<std::int32_t> mean_of(int seed) {
    std::vector<std::int32_t> v(kDim);
    std::uint32_t x = 2654435761u * static_cast<std::uint32_t>(seed + 1);
    for (auto& e : v) {
        x = x * 1664525u + 1013904223u;
        e = static_cast<std::int32_t>(x >> 12) - (1 << 19);
    }
    return v;
}

std::vector<DocInput> sample_docs() {
    std::vector<DocInput> docs(2);
    docs[0].doc_id = 3;
    docs[0].size = 5000;
    docs[1].doc_id = 7;
    docs[1].size = 900;
    for (int i = 0; i < 4; ++i) {
        docs[0].passages.push_back({static_cast<std::uint64_t>(i) * 1000, static_cast<std::uint64_t>(i) * 1000 + 900,
                                    200u + i, mean_of(i), {static_cast<std::uint32_t>(i * 10 + 1), static_cast<std::uint32_t>(i * 10 + 9), {}}});
    }
    docs[1].passages.push_back({0, 900, 150, mean_of(9), {1, 3, {}}});
    return docs;
}

Section sample_section(std::uint32_t version = kVersion, std::uint32_t bits = kDefaultBits) {
    return build_section_with_options(sample_docs(), -1, std::string(64, 'a'), version, bits);
}

void test_section_codec_and_search(std::uint32_t version, std::uint32_t bits, const char* label) {
    const auto sec = sample_section(version, bits);
    const auto bytes = encode_section(sec);
    const auto back = decode_section(bytes.data(), bytes.size());
    check(back.version == version, label);
    const std::uint32_t expected_bits = version == kVersionV2 ? bits
                                      : (version == kVersionV3 ? kFlyTopK
                                      : (version == kVersionV4 ? kBqBits : 0u));
    check(back.bits == expected_bits, "round trip bits");
    check(back.passages.size() == 5 && back.docs.size() == 2, "round trip counts");
    check(back.mean == sec.mean && back.model_sha256 == sec.model_sha256, "round trip header/mean");
    if (version == kVersionV1) {
        check(back.vectors == sec.vectors && back.norm2 == sec.norm2, "v1 round trip payload & norms");
    } else if (version == kVersionV3) {
        check(back.fly_codes == sec.fly_codes && back.fly_postings == sec.fly_postings, "v3 round trip fly_codes & postings");
    } else if (version == kVersionV4) {
        check(back.bq_codes == sec.bq_codes && back.f_scale == sec.f_scale, "v4 round trip bq_codes & f_scale");
    } else {
        check(back.codes == sec.codes && back.f_scale == sec.f_scale && back.f_sum == sec.f_sum, "v2 round trip payload & derived f_sum");
    }
    check(encode_section(back) == bytes, "re-encode identical");

    // Every strict prefix and a battery of single-field corruptions are rejected without crashing.
    bool all_prefixes_rejected = true;
    for (std::size_t n = 0; n < bytes.size(); n += (n < 400 ? 1 : 97)) {
        if (!throws(std::vector<std::uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(n)))) all_prefixes_rejected = false;
    }
    check(all_prefixes_rejected, "truncated sections rejected");
    auto corrupt = [&](std::size_t at, std::uint8_t value) {
        auto b = bytes;
        b[at] = value;
        return b;
    };
    check(throws(corrupt(0, 'X')), "bad magic rejected");
    check(throws(corrupt(8, 9)), "bad version rejected");
    check(throws(corrupt(12, 5)), "bad dimension rejected");
    check(throws(corrupt(20, 1)), "bad plan target rejected");
    check(throws(corrupt(24, 1)), "bad flags rejected");
    check(throws(corrupt(60, 0xff)), "huge doc count rejected");
    check(throws(corrupt(64, 0xff)), "huge passage count rejected");
    auto trailing = bytes;
    trailing.push_back(0);
    check(throws(trailing), "trailing garbage rejected");
    // Passage range beyond its document.
    {
        auto b = bytes;
        const std::size_t passages_at = 68 + kDim * 4 + 2 * 20;  // header + mean + doc records
        b[passages_at + 8] = 0xff;                                // end of passage 0 -> huge
        b[passages_at + 9] = 0xff;
        check(throws(b), "passage beyond document rejected");
    }
    if (version == kVersionV2) {
        // Corrupt f_scale of passage 0 to exceed 2^30 -> rejected.
        auto b = bytes;
        const std::size_t vec_at = 68 + kDim * 4 + 2 * 20 + 5 * 60;
        const std::size_t scale_at = vec_at + static_cast<std::size_t>(bits) * kWords * 8;
        b[scale_at + 3] = 0x80;  // 0x80xxxxxx > 0x40000000
        check(throws(b), "v2 out-of-range f_scale rejected");
    }
    if (version == kVersionV4) {
        // Corrupt f_scale of passage 0 to exceed 2^30 -> rejected.
        auto b = bytes;
        const std::size_t vec_at = 68 + kDim * 4 + 2 * 20 + 5 * 60;
        const std::size_t scale_at = vec_at + kBqBytes;
        b[scale_at + 3] = 0x80;  // 0x80xxxxxx > 0x40000000
        check(throws(b), "v4 out-of-range f_scale rejected");
    }
    if (version == kVersionV3) {
        // Hostile HSEM3 fly_codes: duplicate winners (all 0s) and descending winners must be rejected.
        const std::size_t fly_at = 68 + kDim * 4 + 2 * 20 + 5 * 60;
        {
            auto b = bytes;
            std::fill(b.begin() + static_cast<std::ptrdiff_t>(fly_at),
                      b.begin() + static_cast<std::ptrdiff_t>(fly_at + kFlyBytes), std::uint8_t{0});
            check(throws(b), "v3 duplicate winners rejected");
        }
        {
            // Pack winner 0 = 5, winner 1 = 3 (descending), remaining 10..23
            auto b = bytes;
            std::fill(b.begin() + static_cast<std::ptrdiff_t>(fly_at),
                      b.begin() + static_cast<std::ptrdiff_t>(fly_at + kFlyBytes), std::uint8_t{0});
            std::array<std::uint16_t, kFlyTopK> bad_w{};
            bad_w[0] = 5;
            bad_w[1] = 3;
            for (std::uint32_t i = 2; i < kFlyTopK; ++i) bad_w[i] = static_cast<std::uint16_t>(10 + i);
            for (std::uint32_t i = 0; i < kFlyTopK; ++i) {
                const std::uint32_t bit = i * 10u;
                const std::uint32_t byte = bit / 8u;
                const std::uint32_t shift = bit % 8u;
                const std::uint32_t w = bad_w[i] & 0x3ffu;
                b[fly_at + byte] |= static_cast<std::uint8_t>((w << shift) & 0xffu);
                b[fly_at + byte + 1] |= static_cast<std::uint8_t>((w >> (8u - shift)) & 0xffu);
                if (shift > 6u) b[fly_at + byte + 2] |= static_cast<std::uint8_t>((w >> (16u - shift)) & 0xffu);
            }
            check(throws(b), "v3 unsorted winners rejected");
        }
    }

    // Quantisation: centred, symmetric, |q| <= 127; zero vector stays zero.
    {
        const auto q = quantize(sec, mean_of(0));
        int maxabs = 0;
        for (auto v : q) maxabs = std::max(maxabs, std::abs(static_cast<int>(v)));
        check(maxabs == 127, "quantised peak is 127");
        check(quantize(sec, sec.mean) == std::vector<std::int8_t>(kDim, 0), "mean quantises to zero vector");
    }

    // Ranking: a passage's own vector retrieves itself first; order is deterministic and exact.
    {
        const auto q = quantize(sec, mean_of(2));
        const auto hits = search(sec, q, 5);
        check(hits.size() == 5 && hits[0].passage == 2, "self retrieval");
        check(search(sec, q, 5)[1].passage == hits[1].passage, "ranking repeatable");
        check(cosine_for_display(sec, q, hits[0]) > 0.99, "self cosine near 1");
        check(search(sec, q, 99).size() == 5, "k clamps to passage count");
        const auto& d = doc_of(sec, 4);
        check(d.doc_id == 7, "doc_of maps passage to document");
    }
}

void test_orthogonal_rotation() {
    // 1. Exact algebraic orthogonality: <512*P(x), 512*P(y)> == 512^2 * <x, y> identically!
    bool exact_ip_ok = true;
    bool rounded_rel_ok = true;
    for (int t = 0; t < 20; ++t) {
        const auto vx = mean_of(100 + t * 2);
        const auto vy = mean_of(101 + t * 2);
        std::array<std::int64_t, kDim> x{}, y{};
        int128 dot_xy = 0, norm_x2 = 0, norm_y2 = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            x[j] = vx[j];
            y[j] = vy[j];
            dot_xy += static_cast<int128>(x[j]) * y[j];
            norm_x2 += static_cast<int128>(x[j]) * x[j];
            norm_y2 += static_cast<int128>(y[j]) * y[j];
        }
        const auto px_s = rotate_exact_scaled(x.data());
        const auto py_s = rotate_exact_scaled(y.data());
        int128 dot_ps = 0, norm_px2 = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            dot_ps += static_cast<int128>(px_s[j]) * py_s[j];
            norm_px2 += static_cast<int128>(px_s[j]) * px_s[j];
        }
        if (dot_ps != dot_xy * 262144 || norm_px2 != norm_x2 * 262144) exact_ip_ok = false;

        const auto px = rotate(x.data());
        const auto py = rotate(y.data());
        double dot_p = 0.0, norm_p = 0.0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            dot_p += static_cast<double>(px[j]) * static_cast<double>(py[j]);
            norm_p += static_cast<double>(px[j]) * static_cast<double>(px[j]);
        }
        const double denom = std::sqrt(static_cast<double>(norm_x2) * static_cast<double>(norm_y2));
        if (std::abs(dot_p - static_cast<double>(dot_xy)) / denom > 1e-4) rounded_rel_ok = false;
        if (std::abs(norm_p - static_cast<double>(norm_x2)) / static_cast<double>(norm_x2) > 1e-4) rounded_rel_ok = false;
    }
    check(exact_ip_ok, "rotate_exact_scaled preserves inner products and norms bit-exactly (512^2 scale)");
    check(rounded_rel_ok, "rotate preserves inner products and norms within < 1e-4");

    // 2. Spiky outlier dispersion (LLM outlier dimensions 507 and 199):
    // A single unit spike of magnitude 1,000,000 must spread across all 576 coordinates with massive peak reduction.
    for (std::uint32_t spike_dim : {199u, 507u, 0u, 575u}) {
        std::array<std::int64_t, kDim> spike{};
        spike[spike_dim] = 1000000;
        const auto rot = rotate(spike.data());
        std::int64_t peak = 0;
        int128 norm2 = 0;
        for (auto v : rot) {
            peak = std::max(peak, std::abs(v));
            norm2 += static_cast<int128>(v) * v;
        }
        // Ideal uniform spread is 1,000,000 / 24 = 41,667; peak should be << 200,000 (>5x peak reduction).
        check(peak < 200000, "outlier spike peak reduced > 5x across 576 dims");
        const double rel_norm = std::abs(static_cast<double>(norm2) - 1e12) / 1e12;
        check(rel_norm < 1e-4, "outlier spike norm preserved < 1e-4");
    }

    // 3. Outlier-crushed retrieval test:
    // Build a 64-passage corpus where every vector has realistic LLM outlier spikes on dim 507 & dim 199
    // (~30x larger than a typical single coordinate, crushing unrotated int8 dynamic range of the other 574 dims
    // down to [-4, +4] while the semantic signal still spans the 574 dims). HSEM2 rotates those spikes evenly
    // across all 576 coordinates and retrieves 16/16 queries at rank 1!
    {
        std::vector<DocInput> docs(1);
        docs[0].doc_id = 0;
        docs[0].size = 64 * 100;
        std::vector<std::vector<std::int32_t>> raw(64);
        for (int i = 0; i < 64; ++i) {
            auto v = mean_of(500 + i);
            for (auto& e : v) e /= 512;  // semantic signal amplitude ~1000 (574-dim L2 norm ~13,800)
            // Giant constant+small-varying outlier spikes on dim 507 & dim 199 (~30,000 amplitude, 30x per-dim!)
            v[507] = 500000 + ((i % 7) - 3) * 8000;
            v[199] = -450000 + ((i % 5) - 2) * 7000;
            raw[i] = v;
            docs[0].passages.push_back({static_cast<std::uint64_t>(i * 100), static_cast<std::uint64_t>((i + 1) * 100),
                                        50, v, {static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 1), {}}});
        }
        const auto sec_b2 = build_section_with_options(docs, -1, std::string(64, 'b'), kVersionV2, 2);
        const auto sec_b1 = build_section_with_options(docs, -1, std::string(64, 'b'), kVersionV2, 1);
        int top1_b2 = 0, top1_b1 = 0;
        for (int i = 0; i < 16; ++i) {
            // Query = passage i + tiny noise in semantic dims, same outlier regime.
            auto qv = raw[i];
            auto noise = mean_of(900 + i);
            for (std::uint32_t j = 0; j < kDim; ++j) {
                if (j != 507 && j != 199) qv[j] += noise[j] / 4096;
            }
            if (search(sec_b2, quantize(sec_b2, qv), 1)[0].passage == static_cast<std::uint32_t>(i)) ++top1_b2;
            if (search(sec_b1, quantize(sec_b1, qv), 1)[0].passage == static_cast<std::uint32_t>(i)) ++top1_b1;
        }
        check(top1_b2 == 16, "HSEM2 B=2 retrieves 16/16 outlier-spiky queries at rank 1");
        check(top1_b1 >= 15, "HSEM2 B=1 retrieves >=15/16 outlier-spiky queries at rank 1");
    }
}

void test_gha_rotation_and_blockquant() {
    // 1. Exact algebraic orthogonality of GHA preconditioner + 3-pass H_64/8 WHT:
    //    <512 * P_gha(x), 512 * P_gha(y)> == 262144 * <x, y> identically in exact integer arithmetic!
    bool exact_ip_ok = true;
    bool rounded_rel_ok = true;
    for (int t = 0; t < 20; ++t) {
        const auto vx = mean_of(300 + t * 2);
        const auto vy = mean_of(301 + t * 2);
        std::array<std::int64_t, kDim> x{}, y{};
        int128 dot_xy = 0, norm_x2 = 0, norm_y2 = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            x[j] = vx[j];
            y[j] = vy[j];
            dot_xy += static_cast<int128>(x[j]) * y[j];
            norm_x2 += static_cast<int128>(x[j]) * x[j];
            norm_y2 += static_cast<int128>(y[j]) * y[j];
        }
        const auto px_s = rotate_gha_exact_scaled(x.data());
        const auto py_s = rotate_gha_exact_scaled(y.data());
        int128 dot_ps = 0, norm_px2 = 0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            dot_ps += static_cast<int128>(px_s[j]) * py_s[j];
            norm_px2 += static_cast<int128>(px_s[j]) * px_s[j];
        }
        if (dot_ps != dot_xy * 262144 || norm_px2 != norm_x2 * 262144) exact_ip_ok = false;

        const auto px = rotate_gha(x.data());
        const auto py = rotate_gha(y.data());
        double dot_p = 0.0, norm_p = 0.0;
        for (std::uint32_t j = 0; j < kDim; ++j) {
            dot_p += static_cast<double>(px[j]) * static_cast<double>(py[j]);
            norm_p += static_cast<double>(px[j]) * static_cast<double>(px[j]);
        }
        const double denom = std::sqrt(static_cast<double>(norm_x2) * static_cast<double>(norm_y2));
        if (std::abs(dot_p - static_cast<double>(dot_xy)) / denom > 1e-4) rounded_rel_ok = false;
        if (std::abs(norm_p - static_cast<double>(norm_x2)) / static_cast<double>(norm_x2) > 1e-4) rounded_rel_ok = false;
    }
    check(exact_ip_ok, "rotate_gha_exact_scaled preserves inner products and norms bit-exactly (512^2 scale)");
    check(rounded_rel_ok, "rotate_gha preserves inner products and norms within < 1e-4");

    // 2. Spiky outlier dispersion (SmolLM2 outlier dims 199 & 507 individually and jointly):
    for (std::uint32_t spike_dim : {199u, 507u, 0u, 575u}) {
        std::array<std::int64_t, kDim> spike{};
        spike[spike_dim] = 1000000;
        const auto rot = rotate_gha(spike.data());
        std::int64_t peak = 0;
        int128 norm2 = 0;
        for (auto v : rot) {
            peak = std::max(peak, std::abs(v));
            norm2 += static_cast<int128>(v) * v;
        }
        check(peak < 200000, "GHA outlier spike peak reduced > 5x across 576 dims");
        const double rel_norm = std::abs(static_cast<double>(norm2) - 1e12) / 1e12;
        check(rel_norm < 1e-4, "GHA outlier spike norm preserved < 1e-4");
    }
    {
        std::array<std::int64_t, kDim> dual{};
        dual[199] = 1000000;
        dual[507] = 1000000;
        const auto rot = rotate_gha(dual.data());
        std::int64_t peak = 0;
        int128 norm2 = 0;
        for (auto v : rot) {
            peak = std::max(peak, std::abs(v));
            norm2 += static_cast<int128>(v) * v;
        }
        check(peak < 260000, "GHA dual-outlier (199 & 507) peak dispersed cleanly");
        const double rel_norm = std::abs(static_cast<double>(norm2) - 2e12) / 2e12;
        check(rel_norm < 1e-4, "GHA dual-outlier norm preserved < 1e-4");
    }

    // 3. Outlier-crushed 64-passage retrieval test for HSEM4 (16/16 rank-1):
    {
        std::vector<DocInput> docs(1);
        docs[0].doc_id = 0;
        docs[0].size = 64 * 100;
        std::vector<std::vector<std::int32_t>> raw(64);
        for (int i = 0; i < 64; ++i) {
            auto v = mean_of(500 + i);
            for (auto& e : v) e /= 512;
            v[507] = 500000 + ((i % 7) - 3) * 8000;
            v[199] = -450000 + ((i % 5) - 2) * 7000;
            raw[i] = v;
            docs[0].passages.push_back({static_cast<std::uint64_t>(i * 100), static_cast<std::uint64_t>((i + 1) * 100),
                                        50, v, {static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 1), {}}});
        }
        const auto sec_v4 = build_section_with_options(docs, -1, std::string(64, 'd'), kVersionV4, kBqBits);
        int top1_v4 = 0;
        for (int i = 0; i < 16; ++i) {
            auto qv = raw[i];
            auto noise = mean_of(900 + i);
            for (std::uint32_t j = 0; j < kDim; ++j) {
                if (j != 507 && j != 199) qv[j] += noise[j] / 4096;
            }
            if (search(sec_v4, quantize(sec_v4, qv), 1)[0].passage == static_cast<std::uint32_t>(i)) ++top1_v4;
        }
        check(top1_v4 == 16, "HSEM4 BlockQuant2 retrieves 16/16 outlier-spiky queries at rank 1");
    }

    // 4. Direct head-to-head synthetic benchmark: HSEM4 (blockquant2, 148 B/p) vs HSEM2 (rabitq2, 148 B/p)
    //    on 500 synthetic 576-D vectors with realistic SmolLM2 outlier spikes in dims 199 & 507.
    {
        constexpr std::size_t kN = 500;
        constexpr std::size_t kQ = 100;
        constexpr std::size_t kTopK = 10;
        std::vector<std::array<std::int32_t, kDim>> topics(40);
        std::uint64_t rng = 0x202611284853454dULL;
        auto next_i32 = [&]() -> std::int32_t {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<std::int32_t>(static_cast<std::int64_t>(rng >> 46) - (1 << 17));
        };
        for (auto& tp : topics) {
            for (auto& e : tp) e = next_i32() / 16;
        }
        std::vector<DocInput> docs(1);
        docs[0].doc_id = 0;
        docs[0].size = kN * 100;
        docs[0].passages.reserve(kN);
        for (std::size_t i = 0; i < kN; ++i) {
            const auto& tp = topics[i % topics.size()];
            std::vector<std::int32_t> v(kDim);
            for (std::uint32_t j = 0; j < kDim; ++j) v[j] = tp[j] + next_i32() / 12;
            v[199] += (next_i32() / 12) * 20;
            v[507] += (next_i32() / 12) * 16;
            docs[0].passages.push_back({static_cast<std::uint64_t>(i * 100), static_cast<std::uint64_t>((i + 1) * 100),
                                        100, std::move(v), {static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 1), {}}});
        }
        std::vector<std::vector<std::int32_t>> queries(kQ, std::vector<std::int32_t>(kDim));
        for (std::size_t qi = 0; qi < kQ; ++qi) {
            const auto& base = docs[0].passages[(qi * 7) % kN].mean;
            for (std::uint32_t j = 0; j < kDim; ++j) queries[qi][j] = base[j] + next_i32() / 14;
            queries[qi][199] += (next_i32() / 14) * 20;
            queries[qi][507] += (next_i32() / 14) * 16;
        }

        const auto sec_v2 = build_section_with_options(docs, -1, std::string(64, 'e'), kVersionV2, 2);
        const auto sec_v4 = build_section_with_options(docs, -1, std::string(64, 'e'), kVersionV4, kBqBits);
        const auto enc_v2 = encode_section(sec_v2);
        const auto enc_v4 = encode_section(sec_v4);
        check(enc_v4.size() == enc_v2.size(), "HSEM4 wire size matches HSEM2 B=2 exactly (148 B/passage)");

        // Exact float64 ground-truth centered cosines across all kQ x kN pairs.
        std::vector<std::vector<double>> pc(kN, std::vector<double>(kDim));
        std::vector<double> pn(kN);
        for (std::size_t p = 0; p < kN; ++p) {
            double n2 = 0.0;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                pc[p][j] = static_cast<double>(docs[0].passages[p].mean[j]) - static_cast<double>(sec_v2.mean[j]);
                n2 += pc[p][j] * pc[p][j];
            }
            pn[p] = std::sqrt(n2);
        }
        std::vector<std::vector<double>> gt_cos(kQ, std::vector<double>(kN));
        std::vector<std::unordered_set<std::uint32_t>> gt_top10(kQ);
        for (std::size_t qi = 0; qi < kQ; ++qi) {
            std::vector<double> qv(kDim);
            double qn2 = 0.0;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                qv[j] = static_cast<double>(queries[qi][j]) - static_cast<double>(sec_v2.mean[j]);
                qn2 += qv[j] * qv[j];
            }
            const double qn = std::sqrt(qn2);
            std::vector<std::pair<double, std::uint32_t>> sc(kN);
            for (std::size_t p = 0; p < kN; ++p) {
                double dot = 0.0;
                for (std::uint32_t j = 0; j < kDim; ++j) dot += pc[p][j] * qv[j];
                gt_cos[qi][p] = dot / (pn[p] * qn);
                sc[p] = {gt_cos[qi][p], static_cast<std::uint32_t>(p)};
            }
            std::partial_sort(sc.begin(), sc.begin() + kTopK, sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (std::size_t r = 0; r < kTopK; ++r) gt_top10[qi].insert(sc[r].second);
        }

        struct EvalRes {
            double mse = 0.0;
            double r10 = 0.0;
            double mpps = 0.0;
        };
        auto eval_h2h = [&](const char* name, const Section& sec, const char* bq_env) -> EvalRes {
            if (bq_env) setenv("HALO_HSEM_BQ", bq_env, 1);
            else unsetenv("HALO_HSEM_BQ");
            std::vector<std::vector<std::int8_t>> qs(kQ);
            for (std::size_t qi = 0; qi < kQ; ++qi) qs[qi] = quantize(sec, queries[qi]);

            double sq_err = 0.0;
            double r10 = 0.0;
            for (std::size_t qi = 0; qi < kQ; ++qi) {
                const auto all_hits = search(sec, qs[qi], kN);
                int h10 = 0;
                for (std::size_t r = 0; r < kTopK; ++r) {
                    if (gt_top10[qi].count(all_hits[r].passage)) ++h10;
                }
                r10 += static_cast<double>(h10) / static_cast<double>(kTopK);
                for (const auto& h : all_hits) {
                    const double est = cosine_for_display(sec, qs[qi], h);
                    const double diff = est - gt_cos[qi][h.passage];
                    sq_err += diff * diff;
                }
            }
            // Timed top-10 throughput loop (5 passes over kQ queries for stable timing).
            constexpr int kReps = 5;
            for (std::size_t qi = 0; qi < 5; ++qi) (void)search(sec, qs[qi], kTopK);
            const auto t0 = std::chrono::steady_clock::now();
            volatile std::uint32_t sink = 0;
            for (int rep = 0; rep < kReps; ++rep) {
                for (std::size_t qi = 0; qi < kQ; ++qi) {
                    const auto hits = search(sec, qs[qi], kTopK);
                    sink = sink + hits[0].passage;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            (void)sink;
            const double sec_elapsed = std::chrono::duration<double>(t1 - t0).count();
            const double mpps = (static_cast<double>(kReps) * static_cast<double>(kQ) * static_cast<double>(kN)) / (sec_elapsed * 1e6);
            const EvalRes res{sq_err / static_cast<double>(kQ * kN), r10 / static_cast<double>(kQ), mpps};
            std::printf("H2H %-24s | %zu B (148 B/p) | MSE=%.7f | R@10=%5.1f%% | %6.2f M p/s\n",
                        name, encode_section(sec).size(), res.mse, res.r10 * 100.0, res.mpps);
            return res;
        };

        const auto res_v2_bq4 = eval_h2h("HSEM2 rabitq2 (Bq=4)", sec_v2, "4");
        const auto res_v2_bq8 = eval_h2h("HSEM2 rabitq2 (Bq=8)", sec_v2, "8");
        const auto res_v4 = eval_h2h("HSEM4 blockquant2+GHA", sec_v4, nullptr);
        unsetenv("HALO_HSEM_BQ");

        check(res_v4.mse < res_v2_bq4.mse, "HSEM4 achieves strictly lower cosine MSE than HSEM2 rabitq2 (Bq=4)");
        check(res_v4.mse < res_v2_bq8.mse, "HSEM4 achieves strictly lower cosine MSE than HSEM2 rabitq2 (Bq=8)");
        check(res_v4.r10 >= res_v2_bq4.r10, "HSEM4 achieves >= Recall@10 vs HSEM2 rabitq2 (Bq=4) at identical 148 B/p");
    }
}

int run_benchmark() {
    constexpr std::size_t kNumPassages = 10000;
    constexpr std::size_t kNumQueries = 100;
    constexpr std::size_t kTopK = 10;

    auto gen_corpus = [](bool with_outliers) {
        // Generate kNumPassages clustered vectors (200 latent topics + per-passage variation)
        // so nearest neighbors have realistic cosine similarities ~0.4..0.85!
        std::vector<std::array<std::int32_t, kDim>> topics(200);
        std::uint64_t rng = with_outliers ? 0x123456789abcdef0ULL : 0xfedcba9876543210ULL;
        auto next_i32 = [&]() -> std::int32_t {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<std::int32_t>(static_cast<std::int64_t>(rng >> 46) - (1 << 17));
        };
        for (auto& t : topics) {
            for (auto& e : t) e = next_i32() / 16;
        }
        std::vector<DocInput> docs(1);
        docs[0].doc_id = 0;
        docs[0].size = kNumPassages * 100;
        docs[0].passages.reserve(kNumPassages);
        for (std::size_t i = 0; i < kNumPassages; ++i) {
            const auto& topic = topics[i % topics.size()];
            std::vector<std::int32_t> v(kDim);
            for (std::uint32_t j = 0; j < kDim; ++j) {
                v[j] = topic[j] + next_i32() / 12;
            }
            if (with_outliers) {
                // Realistic SmolLM2-135M outlier dimensions (dims 199, 507 ~20x median coordinate,
                // raw crest factor ~10.7, matching measured SmolLM2-135M centered hidden states).
                v[199] += (next_i32() / 12) * 20;
                v[507] += (next_i32() / 12) * 16;
            }
            docs[0].passages.push_back({static_cast<std::uint64_t>(i * 100), static_cast<std::uint64_t>((i + 1) * 100),
                                        100, std::move(v), {static_cast<std::uint32_t>(i + 1), static_cast<std::uint32_t>(i + 1), {}}});
        }
        std::vector<std::vector<std::int32_t>> queries(kNumQueries, std::vector<std::int32_t>(kDim));
        for (std::size_t qi = 0; qi < kNumQueries; ++qi) {
            const auto& base = docs[0].passages[(qi * 97) % kNumPassages].mean;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                queries[qi][j] = base[j] + next_i32() / 14;
            }
            if (with_outliers) {
                queries[qi][199] += (next_i32() / 14) * 20;
                queries[qi][507] += (next_i32() / 14) * 16;
            }
        }
        return std::make_pair(std::move(docs), std::move(queries));
    };

    for (bool with_outliers : {false, true}) {
        std::printf("\n=== Synthetic 10K-passage benchmark (%s) ===\n",
                    with_outliers ? "LLM-outlier spiky (dims 507, 199)" : "isotropic clustered");
        auto [docs, queries] = gen_corpus(with_outliers);
        const auto sec_v1 = build_section_with_options(docs, -1, std::string(64, 'a'), kVersionV1, 0);
        const auto sec_b1 = build_section_with_options(docs, -1, std::string(64, 'a'), kVersionV2, 1);
        const auto sec_b2 = build_section_with_options(docs, -1, std::string(64, 'a'), kVersionV2, 2);
        const auto sec_v3 = build_section_with_options(docs, -1, std::string(64, 'a'), kVersionV3, kFlyTopK);
        const auto sec_v4 = build_section_with_options(docs, -1, std::string(64, 'a'), kVersionV4, kBqBits);

        // Compute exact float64 ground-truth top-10 centered cosine for each query.
        std::vector<std::vector<double>> centered(kNumPassages, std::vector<double>(kDim));
        std::vector<double> norms(kNumPassages);
        for (std::size_t p = 0; p < kNumPassages; ++p) {
            double n2 = 0.0;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                const double c = static_cast<double>(docs[0].passages[p].mean[j]) - static_cast<double>(sec_v1.mean[j]);
                centered[p][j] = c;
                n2 += c * c;
            }
            norms[p] = std::sqrt(n2);
        }
        std::vector<std::vector<std::uint32_t>> gt(kNumQueries);
        for (std::size_t qi = 0; qi < kNumQueries; ++qi) {
            std::vector<double> q(kDim);
            double qn2 = 0.0;
            for (std::uint32_t j = 0; j < kDim; ++j) {
                q[j] = static_cast<double>(queries[qi][j]) - static_cast<double>(sec_v1.mean[j]);
                qn2 += q[j] * q[j];
            }
            const double qn = std::sqrt(qn2);
            std::vector<std::pair<double, std::uint32_t>> sc(kNumPassages);
            for (std::size_t p = 0; p < kNumPassages; ++p) {
                double dot = 0.0;
                for (std::uint32_t j = 0; j < kDim; ++j) dot += centered[p][j] * q[j];
                sc[p] = {dot / (norms[p] * qn), static_cast<std::uint32_t>(p)};
            }
            std::partial_sort(sc.begin(), sc.begin() + kTopK, sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            gt[qi].resize(kTopK);
            for (std::size_t r = 0; r < kTopK; ++r) gt[qi][r] = sc[r].second;
        }

        auto eval_sec = [&](const char* name, const Section& sec, const char* bq_env) {
            if (bq_env) setenv("HALO_HSEM_BQ", bq_env, 1);
            else unsetenv("HALO_HSEM_BQ");
            const auto enc = encode_section(sec);
            std::vector<std::vector<std::int8_t>> qs(kNumQueries);
            for (std::size_t qi = 0; qi < kNumQueries; ++qi) qs[qi] = quantize(sec, queries[qi]);

            // Warmup + timed scan
            for (std::size_t qi = 0; qi < 5; ++qi) (void)search(sec, qs[qi], kTopK);
            const auto t0 = std::chrono::steady_clock::now();
            double r1 = 0.0, r5 = 0.0, r10 = 0.0;
            for (std::size_t qi = 0; qi < kNumQueries; ++qi) {
                const auto hits = search(sec, qs[qi], kTopK);
                if (hits[0].passage == gt[qi][0]) r1 += 1.0;
                std::unordered_set<std::uint32_t> gt5(gt[qi].begin(), gt[qi].begin() + 5);
                std::unordered_set<std::uint32_t> gt10(gt[qi].begin(), gt[qi].begin() + 10);
                int h5 = 0, h10 = 0;
                for (std::size_t r = 0; r < 5; ++r) h5 += gt5.count(hits[r].passage) ? 1 : 0;
                for (std::size_t r = 0; r < 10; ++r) h10 += gt10.count(hits[r].passage) ? 1 : 0;
                r5 += static_cast<double>(h5) / 5.0;
                r10 += static_cast<double>(h10) / 10.0;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us_per_q = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kNumQueries);
            const double pps = static_cast<double>(kNumPassages) / (us_per_q * 1e-6);
            std::printf("%-18s | bytes=%8zu | %7.1f us/q (%6.2fM p/s) | R@1=%5.1f%% R@5=%5.1f%% R@10=%5.1f%%\n",
                        name, enc.size(), us_per_q, pps / 1e6,
                        r1 / kNumQueries * 100.0, r5 / kNumQueries * 100.0, r10 / kNumQueries * 100.0);
        };

        eval_sec("HSEM1 (v1 int8)", sec_v1, nullptr);
        eval_sec("HSEM2 B=1 Bq=4", sec_b1, "4");
        eval_sec("HSEM2 B=1 Bq=8", sec_b1, "8");
        eval_sec("HSEM2 B=2 Bq=4", sec_b2, "4");
        eval_sec("HSEM2 B=2 Bq=8", sec_b2, "8");
        eval_sec("HSEM3 FlyHash-16", sec_v3, nullptr);
        eval_sec("HSEM4 BlockQuant2", sec_v4, nullptr);
        unsetenv("HALO_HSEM_BQ");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "plan") {
        std::ifstream in(argv[2], std::ios::binary);
        std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (const auto& r : plan_passages(data.data(), data.size())) {
            std::printf("%llu %llu\n", static_cast<unsigned long long>(r.start), static_cast<unsigned long long>(r.end));
        }
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "bench") {
        return run_benchmark();
    }

    // Test legacy HSEM1 (v1), HSEM2 (v2, B=1 and B=2), HSEM3 (v3 FlyHash), and HSEM4 (v4 BlockQuant2 + GHA) codecs, hostile inputs, and search!
    test_section_codec_and_search(kVersionV1, 0, "v1 round trip version");
    test_section_codec_and_search(kVersionV2, 1, "v2 B=1 round trip version");
    test_section_codec_and_search(kVersionV2, 2, "v2 B=2 round trip version");
    test_section_codec_and_search(kVersionV3, kFlyTopK, "v3 FlyHash round trip version");
    test_section_codec_and_search(kVersionV4, kBqBits, "v4 BlockQuant2 round trip version");

    // Also test Bq=8 query path explicitly on both B=1 and B=2.
    {
        setenv("HALO_HSEM_BQ", "8", 1);
        for (std::uint32_t bits : {1u, 2u}) {
            const auto sec = sample_section(kVersionV2, bits);
            const auto q = quantize(sec, mean_of(2));
            const auto hits = search(sec, q, 5);
            check(hits.size() == 5 && hits[0].passage == 2, "v2 Bq=8 self retrieval");
            check(cosine_for_display(sec, q, hits[0]) > 0.99, "v2 Bq=8 self cosine near 1");
        }
        unsetenv("HALO_HSEM_BQ");
    }

    // Verify HALO_HSEM_VERSION / HALO_HSEM_BITS env overrides on build_section().
    {
        setenv("HALO_HSEM_VERSION", "1", 1);
        check(build_section(sample_docs(), -1, std::string(64, 'a')).version == kVersionV1, "env HALO_HSEM_VERSION=1");
        setenv("HALO_HSEM_VERSION", "2", 1);
        setenv("HALO_HSEM_BITS", "1", 1);
        const auto s1 = build_section(sample_docs(), -1, std::string(64, 'a'));
        check(s1.version == kVersionV2 && s1.bits == 1, "env HALO_HSEM_VERSION=2 HALO_HSEM_BITS=1");
        setenv("HALO_HSEM_BITS", "2", 1);
        const auto s2 = build_section(sample_docs(), -1, std::string(64, 'a'));
        check(s2.version == kVersionV2 && s2.bits == 2, "env HALO_HSEM_VERSION=2 HALO_HSEM_BITS=2");
        setenv("HALO_HSEM_VERSION", "3", 1);
        const auto s3 = build_section(sample_docs(), -1, std::string(64, 'a'));
        check(s3.version == kVersionV3 && s3.bits == kFlyTopK, "env HALO_HSEM_VERSION=3");
        setenv("HALO_HSEM_VERSION", "4", 1);
        const auto s4 = build_section(sample_docs(), -1, std::string(64, 'a'));
        check(s4.version == kVersionV4 && s4.bits == kBqBits, "env HALO_HSEM_VERSION=4");
        unsetenv("HALO_HSEM_VERSION");
        unsetenv("HALO_HSEM_BITS");
    }

    // Exact orthogonal rotation & outlier dispersion tests (v2/v3 WHT and v4 GHA + BlockQuant2).
    test_orthogonal_rotation();
    test_gha_rotation_and_blockquant();

    // Multi-document PGM-Index doc_of exactness test (>= 16 docs engages PgmIndex).
    {
        std::vector<DocInput> many_docs;
        many_docs.reserve(40);
        std::uint32_t total_p = 0;
        for (std::uint32_t d = 0; d < 40; ++d) {
            DocInput di;
            di.doc_id = 100 + d;
            const std::uint32_t cnt = 1u + (d % 5u);
            di.size = static_cast<std::uint64_t>(cnt) * 200u;
            for (std::uint32_t j = 0; j < cnt; ++j) {
                di.passages.push_back({static_cast<std::uint64_t>(j) * 200u, static_cast<std::uint64_t>(j + 1) * 200u,
                                       50u, mean_of(static_cast<int>(total_p)), {j + 1u, j + 1u, {}}});
                ++total_p;
            }
            many_docs.push_back(std::move(di));
        }
        const auto sec = build_section_with_options(many_docs, -1, std::string(64, 'c'), kVersionV3, kFlyTopK);
        const auto enc = encode_section(sec);
        const auto dec = decode_section(enc.data(), enc.size());
        check(!dec.doc_pgm.empty(), "doc_pgm built for 40 docs");
        bool all_match = true;
        std::uint32_t idx = 0;
        for (std::uint32_t d = 0; d < 40; ++d) {
            const std::uint32_t cnt = 1u + (d % 5u);
            for (std::uint32_t j = 0; j < cnt; ++j) {
                if (doc_of(dec, idx).doc_id != 100u + d) all_match = false;
                ++idx;
            }
        }
        check(all_match, "PGM-backed doc_of exact across 40 docs");
        bool oob_threw = false;
        try {
            (void)doc_of(dec, total_p);
        } catch (const std::runtime_error&) {
            oob_threw = true;
        }
        check(oob_threw, "PGM-backed doc_of rejects out-of-range passage");
    }

    // Receipts: whole lines holding the range, sha256 of exactly those bytes (what read_file returns for the citation).
    {
        const std::string file = "alpha\nbravo charlie\ndelta\necho";
        const auto* f = reinterpret_cast<const std::uint8_t*>(file.data());
        const auto r = make_receipt(f, file.size(), 8, 14);  // inside line 2
        check(r.first_line == 2 && r.last_line == 2, "receipt single line");
        const auto r2 = make_receipt(f, file.size(), 3, 22);  // lines 1..3
        check(r2.first_line == 1 && r2.last_line == 3, "receipt line span");
        const auto r3 = make_receipt(f, file.size(), 26, 30);  // last line without newline
        check(r3.first_line == 4 && r3.last_line == 4, "receipt final unterminated line");
        check(hex(r.span_sha256) == "216a7dca9aa195c567b2ee6702e09e41b94115eae4104a729ddfc93c8ab1633d", "receipt hash is sha256 of the whole line incl. newline");
        bool threw = false;
        try {
            (void)make_receipt(f, file.size(), 5, 99);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "receipt rejects range outside file");
        auto bad = sample_section();
        bad.passages[0].receipt.first_line = 0;
        check(throws(encode_section(bad)), "zero first_line rejected on decode");
    }

    // Passage plan sanity on a synthetic document (parity with the Python reference is tested by test_hsem.py).
    {
        std::string text;
        for (int i = 0; i < 60; ++i) text += "line " + std::to_string(i) + " lorem ipsum dolor sit amet consectetur adipiscing elit\n";
        const auto plan = plan_passages(reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
        std::uint64_t at = 0;
        bool contiguous = !plan.empty();
        for (const auto& r : plan) {
            if (r.start != at || r.end <= r.start) contiguous = false;
            at = r.end;
        }
        check(contiguous && at == text.size(), "plan covers the document exactly");
        check(plan_passages(nullptr, 0).empty(), "empty document has no passages");
    }

    if (g_failures == 0) std::cout << "halo_hsem_test: all checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
