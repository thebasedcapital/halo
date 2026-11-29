#include "halo_pgm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

bool lavector_throws(const std::vector<std::uint8_t>& bytes) {
    try {
        (void)halo::pgm::LaVector::deserialize(bytes);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void verify_array_exact(const std::vector<std::uint64_t>& keys, const char* label) {
    for (std::size_t eps : {1u, 2u, 4u, 16u, 64u}) {
        const auto idx = halo::pgm::PgmIndex::build(keys, eps);
        check(idx.size() == keys.size(), label);
        // Verify segment keys are strictly increasing.
        if (!keys.empty()) {
            const auto& segs = idx.base_segments();
            for (std::size_t s = 1; s < segs.size(); ++s) {
                check(segs[s].key > segs[s - 1].key, "PgmIndex segment keys strictly increasing");
            }
        }
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto k = keys[i];
            const auto exp_l = static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), k) - keys.begin());
            const auto exp_u = static_cast<std::size_t>(std::upper_bound(keys.begin(), keys.end(), k) - keys.begin());
            check(idx.lower_bound(keys, k) == exp_l, label);
            check(idx.upper_bound(keys, k) == exp_u, label);
            if (k > 0) {
                const auto exp_m = static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), k - 1) - keys.begin());
                check(idx.lower_bound(keys, k - 1) == exp_m, label);
            }
            if (k < UINT64_MAX) {
                const auto exp_p = static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), k + 1) - keys.begin());
                check(idx.lower_bound(keys, k + 1) == exp_p, label);
            }
        }
        check(idx.lower_bound(keys, 0ULL) == static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), 0ULL) - keys.begin()), label);
        check(idx.lower_bound(keys, UINT64_MAX) == static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), UINT64_MAX) - keys.begin()), label);
        check(idx.upper_bound(keys, UINT64_MAX) == keys.size(), label);
    }
}

void test_adversarial_duplicates_and_boundaries() {
    // 1. Huge duplicate runs at start, middle, end, and UINT64_MAX.
    std::vector<std::uint64_t> dup_start(100, 10ULL);
    for (int i = 0; i < 60; ++i) dup_start.push_back(20ULL + static_cast<std::uint64_t>(i));
    for (int i = 0; i < 120; ++i) dup_start.push_back(500ULL);
    dup_start.push_back(UINT64_MAX - 1);
    for (int i = 0; i < 40; ++i) dup_start.push_back(UINT64_MAX);
    verify_array_exact(dup_start, "adversarial duplicate runs + UINT64_MAX");

    // 2. All-equal array.
    verify_array_exact(std::vector<std::uint64_t>(200, 42ULL), "all-equal array");

    // 3. Single element & empty array.
    verify_array_exact({}, "empty array");
    verify_array_exact({0ULL}, "single-zero array");
    verify_array_exact({UINT64_MAX}, "single-max array");

    // 4. Huge 64-bit jumps (exponential spacing).
    std::vector<std::uint64_t> exp_keys;
    for (unsigned b = 0; b < 63; ++b) {
        exp_keys.push_back(1ULL << b);
        exp_keys.push_back((1ULL << b) + 1);
    }
    verify_array_exact(exp_keys, "exponential 64-bit spacing");

    // 5. LaVector on duplicate-heavy array + serialization + hostile inputs.
    const auto lv_dup = halo::pgm::LaVector::build(dup_start, 4);
    const auto blob = lv_dup.serialize();
    const auto lv_back = halo::pgm::LaVector::deserialize(blob);
    check(lv_back.size() == dup_start.size(), "LaVector roundtrip size");
    for (std::size_t i = 0; i < dup_start.size(); ++i) {
        check(lv_back.select(i) == dup_start[i], "LaVector roundtrip select exact on duplicates");
        const auto k = dup_start[i];
        const auto exp_l = static_cast<std::size_t>(std::lower_bound(dup_start.begin(), dup_start.end(), k) - dup_start.begin());
        const auto exp_u = static_cast<std::size_t>(std::upper_bound(dup_start.begin(), dup_start.end(), k) - dup_start.begin());
        check(lv_back.lower_bound(k) == exp_l, "LaVector lower_bound exact on duplicates");
        check(lv_back.upper_bound(k) == exp_u, "LaVector upper_bound exact on duplicates");
    }
    check(lv_back.serialize() == blob, "LaVector re-serialize byte-identical");

    // Hostile input rejection on LaVector::deserialize.
    for (std::size_t cut = 0; cut < blob.size(); cut += (cut < 64 ? 1 : 37)) {
        check(lavector_throws(std::vector<std::uint8_t>(blob.begin(), blob.begin() + static_cast<std::ptrdiff_t>(cut))),
              "LaVector rejects truncated input");
    }
    auto bad_magic = blob;
    bad_magic[0] = 'X';
    check(lavector_throws(bad_magic), "LaVector rejects bad magic");
    auto bad_bits = blob;
    bad_bits[16] = 65;
    check(lavector_throws(bad_bits), "LaVector rejects bits > 64");
    auto bad_zero_den = blob;
    std::fill(bad_zero_den.begin() + 24 + 24, bad_zero_den.begin() + 24 + 32, 0);
    check(lavector_throws(bad_zero_den), "LaVector rejects zero denominator");
    auto trailing = blob;
    trailing.push_back(0);
    check(lavector_throws(trailing), "LaVector rejects trailing bytes");
    std::cout << "PASS adversarial_duplicates_and_serialization\n";
}

void test_pgm_exactness() {
    std::vector<std::uint64_t> keys;
    std::mt19937_64 rng(0x5eed1234ULL);
    std::uint64_t cur = 100;
    for (int i = 0; i < 20000; ++i) {
        if (i % 5000 == 0) cur += 1'000'000'000ULL;
        else if (i % 7 == 0) cur += 0;
        else cur += (rng() % 256ULL) + 1ULL;
        keys.push_back(cur);
    }

    for (std::size_t eps : {1u, 4u, 16u, 64u}) {
        const auto idx = halo::pgm::PgmIndex::build(keys, eps);
        check(idx.size() == keys.size(), "PgmIndex size matches");
        check(idx.segment_count() < keys.size() / 4 + 16, "PgmIndex achieves significant segment reduction");
        for (std::size_t i = 0; i < keys.size(); i += 13) {
            const auto got = idx.lower_bound(keys, keys[i]);
            const auto exp = static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), keys[i]) - keys.begin());
            check(got == exp, "PgmIndex lower_bound matches std::lower_bound on existing keys");
            const auto got_u = idx.upper_bound(keys, keys[i]);
            const auto exp_u = static_cast<std::size_t>(std::upper_bound(keys.begin(), keys.end(), keys[i]) - keys.begin());
            check(got_u == exp_u, "PgmIndex upper_bound matches std::upper_bound on existing keys");
        }
        for (int q = 0; q < 2000; ++q) {
            const std::uint64_t k = (q == 0) ? 0ULL : (q == 1 ? UINT64_MAX : keys[rng() % keys.size()] + (rng() % 300ULL));
            const auto got = idx.lower_bound(keys, k);
            const auto exp = static_cast<std::size_t>(std::lower_bound(keys.begin(), keys.end(), k) - keys.begin());
            check(got == exp, "PgmIndex lower_bound matches std::lower_bound on arbitrary probes");
        }
    }
    std::cout << "PASS pgm_exactness (20,000 keys across eps={1,4,16,64})\n";
}

void test_lavector_compression_and_queries() {
    std::vector<std::uint64_t> offsets;
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
    std::uint64_t pos = 0;
    for (int i = 0; i < 100000; ++i) {
        offsets.push_back(pos);
        pos += 980ULL + (rng() % 90ULL);
    }

    const auto lv = halo::pgm::LaVector::build(offsets, 256);
    const auto ser = lv.serialize();
    const auto lv2 = halo::pgm::LaVector::deserialize(ser);
    const std::size_t raw_bytes = offsets.size() * sizeof(std::uint64_t);
    const double ratio = static_cast<double>(raw_bytes) / static_cast<double>(ser.size());
    check(ratio >= 4.0, "LaVector serialized size achieves >= 4.0x compression on monotone offsets");

    for (std::size_t i = 0; i < offsets.size(); i += 17) {
        check(lv2.select(i) == offsets[i], "LaVector select exact");
    }
    for (int q = 0; q < 5000; ++q) {
        const std::uint64_t k = (q == 0) ? 0ULL : (q == 1 ? pos + 100ULL : offsets[rng() % offsets.size()] + (rng() % 50ULL));
        const auto got = lv2.lower_bound(k);
        const auto exp = static_cast<std::size_t>(std::lower_bound(offsets.begin(), offsets.end(), k) - offsets.begin());
        check(got == exp, "LaVector lower_bound exact");
    }

    const auto pgm = halo::pgm::PgmIndex::build(offsets, 16);
    std::vector<std::uint64_t> queries(50000);
    for (auto& q : queries) q = offsets[rng() % offsets.size()];

    volatile std::size_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto q : queries) sink += pgm.lower_bound(offsets, q);
    const auto t1 = std::chrono::steady_clock::now();
    for (auto q : queries) sink += static_cast<std::size_t>(std::lower_bound(offsets.begin(), offsets.end(), q) - offsets.begin());
    const auto t2 = std::chrono::steady_clock::now();

    const double pgm_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / queries.size();
    const double std_ns = std::chrono::duration<double, std::nano>(t2 - t1).count() / queries.size();
    std::cout << "PASS lavector_and_pgm_bench: raw=" << raw_bytes << " B -> la_vector=" << ser.size()
              << " B (" << ratio << "x smaller, " << lv2.bits_per_element() << " bits/elem, "
              << lv2.segment_count() << " segs); pgm=" << pgm_ns << " ns/q vs std::lower_bound=" << std_ns
              << " ns/q (sink=" << sink << ")\n";
}

}  // namespace

int main() {
    test_adversarial_duplicates_and_boundaries();
    test_pgm_exactness();
    test_lavector_compression_and_queries();
    if (g_failures == 0) {
        std::cout << "ALL halo_pgm_test checks PASSED\n";
        return 0;
    }
    return 1;
}
