#include "halo_mover.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

std::vector<halo::mover::Hit> brute_force_locate(
    const std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>>& corpus,
    std::span<const std::uint8_t> pattern,
    std::size_t max_hits = 0
) {
    if (pattern.empty()) return {};
    std::vector<halo::mover::Hit> hits;
    for (const auto& [file_idx, data] : corpus) {
        if (data.size() < pattern.size()) continue;
        const std::size_t limit = data.size() - pattern.size();
        for (std::size_t pos = 0; pos <= limit; ++pos) {
            if (std::memcmp(data.data() + pos, pattern.data(), pattern.size()) == 0) {
                hits.push_back(halo::mover::Hit{file_idx, static_cast<std::uint32_t>(pos)});
                if (max_hits != 0 && hits.size() >= max_hits) return hits;
            }
        }
    }
    return hits;
}

void verify_corpus_queries(
    const std::string& label,
    const std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>>& corpus,
    const std::vector<std::vector<std::uint8_t>>& queries,
    bool test_serialization = true
) {
    std::vector<halo::mover::DocInput> docs;
    docs.reserve(corpus.size());
    for (const auto& [file_idx, bytes] : corpus) {
        docs.push_back(halo::mover::DocInput{file_idx, bytes});
    }

    const auto built = halo::mover::build_index(docs);
    built.verify_invariants();

    halo::mover::Index idx = built;
    if (test_serialization) {
        const auto encoded = halo::mover::encode_section(built);
        const auto encoded2 = halo::mover::encode_section(built);
        require(encoded == encoded2, label + ": HMVR1 serialization must be deterministic");
        idx = halo::mover::decode_section(encoded);
        idx.verify_invariants();
    }

    for (const auto& q : queries) {
        const auto expected_all = brute_force_locate(corpus, q, 0);
        const auto got_count = idx.count(q);
        require(got_count == expected_all.size(),
                label + ": count mismatch (got " + std::to_string(got_count) +
                ", expected " + std::to_string(expected_all.size()) + ")");

        const auto got_all = idx.locate(q, 0);
        require(got_all == expected_all, label + ": full locate mismatch");

        if (expected_all.size() > 3) {
            const auto expected_lim = brute_force_locate(corpus, q, 3);
            const auto got_lim = idx.locate(q, 3);
            require(got_lim == expected_lim, label + ": limited locate(3) mismatch");
        }
    }
}

void test_empty_and_tiny() {
    // 1. Zero files
    {
        std::vector<halo::mover::DocInput> empty_docs;
        const auto idx = halo::mover::build_index(empty_docs);
        idx.verify_invariants();
        const auto bytes = halo::mover::encode_section(idx);
        const auto dec = halo::mover::decode_section(bytes);
        require(dec.count("a") == 0, "empty archive count('a') == 0");
        require(dec.locate("a").empty(), "empty archive locate('a') empty");
        require(dec.count("") == 0, "empty pattern count == 0");
        require(dec.locate("").empty(), "empty pattern locate empty");
    }

    // 2. Empty files mixed with 1-byte and tiny files
    std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus = {
        {0, {}},
        {1, {'a'}},
        {2, {}},
        {3, {'b', 'a', 'n', 'a', 'n', 'a'}},
        {4, {}},
        {5, {'a', 'b', 'a'}},
        {6, {}},
    };
    std::vector<std::vector<std::uint8_t>> queries = {
        {},
        {'a'},
        {'b'},
        {'n'},
        {'z'},
        {'a', 'n'},
        {'n', 'a'},
        {'a', 'n', 'a'},
        {'b', 'a', 'n', 'a', 'n', 'a'},
        {'a', 'b'},
        {'b', 'a'},
        {'a', 'a'}, // must NOT match across file 1 ('a') and file 3 ('b'...) or file 3 (...'a') and file 5 ('a'...)
    };
    verify_corpus_queries("empty_and_tiny", corpus, queries);
    std::cout << "ok empty_and_tiny\n";
}

void test_highly_repetitive() {
    // 1. a^10000
    {
        std::vector<std::uint8_t> a10k(10000, 'a');
        std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus = {
            {0, a10k},
        };
        std::vector<halo::mover::DocInput> docs = {{0, a10k}};
        const auto idx = halo::mover::build_index(docs);
        require(idx.r_raw == 2, "a^10000 must have exactly 2 BWT runs");
        require(idx.n / idx.r_raw >= 5000, "a^10000 n/r ratio >= 5000");

        std::vector<std::vector<std::uint8_t>> queries = {
            {'a'},
            std::vector<std::uint8_t>(5, 'a'),
            std::vector<std::uint8_t>(100, 'a'),
            std::vector<std::uint8_t>(9999, 'a'),
            std::vector<std::uint8_t>(10000, 'a'),
            std::vector<std::uint8_t>(10001, 'a'),
            {'b'},
        };
        verify_corpus_queries("a^10000", corpus, queries);
    }

    // 2. Repeated source code / log corpus with n/r > 50
    {
        const std::string line_tpl =
            "2026-11-21T08:00:00Z [INFO] halo::mover::Index::locate(pattern=\"_q16_15\", max_hits=20) -> status=0x11d;\n";
        std::string big;
        for (int i = 0; i < 400; ++i) {
            big += line_tpl;
            if (i % 50 == 0) big += "// checkpoint marker_" + std::to_string(i / 50) + " ::encode(buf)\n";
        }
        std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus;
        for (std::uint32_t f = 0; f < 4; ++f) {
            std::string file_str = big + "// file_footer_" + std::to_string(f) + "\n";
            corpus.push_back({f, std::vector<std::uint8_t>(file_str.begin(), file_str.end())});
        }
        std::vector<halo::mover::DocInput> docs;
        for (const auto& [f, b] : corpus) docs.push_back({f, b});
        const auto idx = halo::mover::build_index(docs);
        const double nr = static_cast<double>(idx.n) / static_cast<double>(idx.r_raw);
        require(nr > 50.0, "repetitive code/logs expected n/r > 50, got " + std::to_string(nr));

        const std::vector<std::string> str_queries = {
            "_q16_15", "::encode(", "0x11d", "halo::mover::Index", "status=0x11d;\n2026",
            "marker_3", "file_footer_2", "absent_token_xyz", "[", "]", "()", "\n"
        };
        std::vector<std::vector<std::uint8_t>> queries;
        for (const auto& s : str_queries) {
            queries.emplace_back(s.begin(), s.end());
        }
        verify_corpus_queries("repetitive_logs", corpus, queries);
    }
    std::cout << "ok highly_repetitive\n";
}

void test_binary_with_nulls() {
    std::mt19937 rng(0x12345678U);
    std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus;
    for (std::uint32_t f = 0; f < 8; ++f) {
        std::vector<std::uint8_t> data(1024);
        // Start and end every file with 0x00 to ensure 0x00 never matches across file separators.
        data.front() = 0x00;
        data.back() = 0x00;
        for (std::size_t i = 1; i + 1 < data.size(); ++i) {
            const auto r = rng() % 16;
            if (r < 4) data[i] = 0x00;
            else if (r < 8) data[i] = 0xff;
            else if (r < 12) data[i] = static_cast<std::uint8_t>(r);
            else data[i] = static_cast<std::uint8_t>(rng() & 0xffU);
        }
        corpus.push_back({f, std::move(data)});
    }

    std::vector<std::vector<std::uint8_t>> queries = {
        {0x00},
        {0x00, 0x00},
        {0x00, 0x00, 0x00},
        {0xff, 0x00, 0xff},
        {0x00, 0xff, 0x00},
        {0x00, 0x01, 0x00},
    };
    // Add 100 random binary slices (including embedded 0x00 bytes) from the files.
    for (int i = 0; i < 100; ++i) {
        const auto& file_data = corpus[static_cast<std::size_t>(rng()) % corpus.size()].second;
        const std::size_t len = 1 + (rng() % 16);
        const std::size_t start = rng() % (file_data.size() - len);
        queries.emplace_back(file_data.begin() + static_cast<std::ptrdiff_t>(start),
                             file_data.begin() + static_cast<std::ptrdiff_t>(start + len));
    }
    verify_corpus_queries("binary_with_nulls", corpus, queries);
    std::cout << "ok binary_with_nulls\n";
}

void test_hostile_inputs() {
    std::string text = "alpha beta gamma delta _q16_15 ::encode( 0x11d epsilon zeta\n";
    std::vector<std::uint8_t> raw(text.begin(), text.end());
    std::vector<halo::mover::DocInput> docs = {{0, raw}, {1, raw}};
    const auto idx = halo::mover::build_index(docs);
    const auto valid = halo::mover::encode_section(idx);

    auto expect_throw = [](std::span<const std::uint8_t> bytes, const std::string& reason) {
        bool threw = false;
        try {
            (void)halo::mover::decode_section(bytes);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "hostile input should have been rejected: " + reason);
    };

    // 1. Every truncated prefix of the valid section
    for (std::size_t len = 0; len < valid.size(); ++len) {
        expect_throw(std::span<const std::uint8_t>(valid.data(), len), "truncated len=" + std::to_string(len));
    }

    // 2. Bad magic
    {
        auto bad = valid;
        bad[0] = 'X';
        expect_throw(bad, "bad magic");
    }

    // 3. Bad version
    {
        auto bad = valid;
        bad[8] = 2;
        expect_throw(bad, "bad version");
    }

    // 4. Bad flags
    {
        auto bad = valid;
        bad[12] = 99;
        expect_throw(bad, "bad flags");
    }

    // 5. Excessive n (> 256 MiB)
    {
        auto bad = valid;
        const std::uint32_t huge_n = 512U << 20;
        std::memcpy(bad.data() + 16, &huge_n, 4);
        expect_throw(bad, "excessive n");
    }

    // 6. Invalid run count ordering (r_raw > r_lf)
    {
        auto bad = valid;
        const std::uint32_t huge_r = 999999U;
        std::memcpy(bad.data() + 24, &huge_r, 4);
        expect_throw(bad, "r_raw > r_lf");
    }

    // 7. Declared uncompressed size mismatch with Zstd frame
    {
        auto bad = valid;
        bad[40] ^= 1U;
        expect_throw(bad, "uncompressed size mismatch");
    }

    // 8. Corrupted compressed payload bytes
    for (std::size_t pos = 44; pos < valid.size(); pos += std::max<std::size_t>(1, (valid.size() - 44) / 16)) {
        auto bad = valid;
        bad[pos] ^= 0xffU;
        expect_throw(bad, "corrupted zstd byte at " + std::to_string(pos));
    }

    std::cout << "ok hostile_inputs\n";
}

void test_length_capped_vs_balanced() {
    // Verify compute_length_cap edge cases and exact ceiling formula.
    require(halo::mover::compute_length_cap(0U, 0U) == 64U, "compute_length_cap(0, 0) == 64");
    require(halo::mover::compute_length_cap(0U, 10U) == 64U, "compute_length_cap(0, 10) == 64");
    require(halo::mover::compute_length_cap(100U, 100U) == 64U, "compute_length_cap min clamp to 64");
    require(halo::mover::compute_length_cap(1000U, 10U) == 400U, "compute_length_cap exact division");
    require(halo::mover::compute_length_cap(1001U, 10U) == 401U, "compute_length_cap ceil rounding");

    // Repetitive multi-file corpus with both long identical blocks and per-file/per-record diversity
    // so both LengthCapped and Balanced modes perform interval splits.
    const std::string line_tpl =
        "2026-11-28T20:30:00Z [INFO] halo::mover::step_move_lf(pattern=\"_q16_15\", cap=4n/r) -> ok=0x11d;\n";
    std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus;
    corpus.reserve(16);
    for (std::uint32_t f = 0; f < 16U; ++f) {
        std::string content;
        content.reserve(24576);
        for (std::uint32_t i = 0; i < 180U; ++i) {
            content += line_tpl;
            if (i % 3U == 0U) {
                content += "// rec_" + std::to_string(f) + "_" + std::to_string(i) +
                           " tag=shard_" + std::to_string((f * 37U + i * 13U) % 251U) +
                           " ::encode(buf_" + std::to_string(i) + ")\n";
            }
        }
        content += "// end_of_file_" + std::to_string(f) + "\n";
        corpus.emplace_back(f, std::vector<std::uint8_t>(content.begin(), content.end()));
    }

    std::vector<halo::mover::DocInput> docs;
    docs.reserve(corpus.size());
    for (const auto& [f, b] : corpus) docs.push_back({f, b});

    const auto t_lc0 = std::chrono::steady_clock::now();
    const auto lc_built = halo::mover::build_index(docs, halo::mover::BuildMode::LengthCapped);
    const auto t_lc1 = std::chrono::steady_clock::now();

    const auto t_bal0 = std::chrono::steady_clock::now();
    const auto bal_built = halo::mover::build_index(docs, halo::mover::BuildMode::Balanced);
    const auto t_bal1 = std::chrono::steady_clock::now();

    require(lc_built.length_capped, "LengthCapped build must set length_capped=true");
    require(lc_built.length_cap == halo::mover::compute_length_cap(lc_built.n, lc_built.r_raw),
            "LengthCapped build must set exact length_cap");
    require(!bal_built.length_capped && bal_built.length_cap == 0U,
            "Balanced build must set length_capped=false and length_cap=0");
    require(lc_built.n == bal_built.n && lc_built.raw_bytes == bal_built.raw_bytes && lc_built.r_raw == bal_built.r_raw,
            "LengthCapped and Balanced must agree on n, raw_bytes, r_raw");
    require(lc_built.m_lf.size() > lc_built.r_raw,
            "Repetitive corpus should trigger length-capping splits in M_LF");

    lc_built.verify_invariants();
    bal_built.verify_invariants();

    const auto lc_bytes = halo::mover::encode_section(lc_built);
    const auto bal_bytes = halo::mover::encode_section(bal_built);
    require(lc_bytes.size() >= 44U && bal_bytes.size() >= 44U, "Encoded sections must include 44-byte header");

    auto read_header_flags = [](const std::vector<std::uint8_t>& buf) -> std::uint32_t {
        return static_cast<std::uint32_t>(buf[12]) |
               (static_cast<std::uint32_t>(buf[13]) << 8U) |
               (static_cast<std::uint32_t>(buf[14]) << 16U) |
               (static_cast<std::uint32_t>(buf[15]) << 24U);
    };
    require(read_header_flags(lc_bytes) == 3U, "LengthCapped HMVR1 must encode flags=3");
    require(read_header_flags(bal_bytes) == 1U, "Balanced HMVR1 must encode legacy flags=1");

    const auto lc_dec = halo::mover::decode_section(lc_bytes);
    const auto bal_dec = halo::mover::decode_section(bal_bytes);
    require(lc_dec.length_capped && lc_dec.length_cap == lc_built.length_cap,
            "Decoded LengthCapped index must preserve length_capped and length_cap");
    require(!bal_dec.length_capped && bal_dec.length_cap == 0U,
            "Decoded legacy flags=1 Balanced index must preserve length_capped=false");
    lc_dec.verify_invariants();
    bal_dec.verify_invariants();

    std::vector<std::vector<std::uint8_t>> queries;
    const std::vector<std::string> fixed_queries = {
        "_q16_15",
        "::encode(",
        "ok=0x11d;",
        "halo::mover::step_move_lf",
        "cap=4n/r) -> ok=0x11d;\n",
        "rec_7_42",
        "tag=shard_100",
        "end_of_file_15",
        "end_of_file_0",
        "buf_177)",
        "___absent_query___",
        "[INFO]",
        "\n",
        ";",
    };
    for (const auto& s : fixed_queries) {
        queries.emplace_back(s.begin(), s.end());
    }
    std::mt19937 rng(0x26021102U);
    for (std::size_t q = 0; q < 48U; ++q) {
        const auto& file_data = corpus[static_cast<std::size_t>(rng()) % corpus.size()].second;
        const std::size_t len = 2U + (static_cast<std::size_t>(rng()) % 40U);
        const std::size_t start = static_cast<std::size_t>(rng()) % (file_data.size() - len + 1U);
        std::vector<std::uint8_t> sub(
            file_data.begin() + static_cast<std::ptrdiff_t>(start),
            file_data.begin() + static_cast<std::ptrdiff_t>(start + len)
        );
        if (q % 8U == 0U) {
            sub[sub.size() / 2U] ^= 0x55U;
        }
        queries.push_back(std::move(sub));
    }

    for (const auto& q : queries) {
        const auto lc_count = lc_dec.count(q);
        const auto bal_count = bal_dec.count(q);
        require(lc_count == bal_count, "LengthCapped vs Balanced count mismatch");

        const auto lc_hits = lc_dec.locate(q, 0);
        const auto bal_hits = bal_dec.locate(q, 0);
        require(lc_hits == bal_hits, "LengthCapped vs Balanced full locate mismatch");

        const auto expected = brute_force_locate(corpus, q, 0);
        require(lc_count == expected.size(), "LengthCapped count vs brute force mismatch");
        require(lc_hits == expected, "LengthCapped locate vs brute force mismatch");

        if (expected.size() > 15U) {
            require(lc_dec.locate(q, 15U) == bal_dec.locate(q, 15U),
                    "LengthCapped vs Balanced limited locate(15) mismatch");
        }
    }

    auto format_ms = [](std::int64_t us) -> std::string {
        const std::int64_t ms = us / 1000;
        const std::int64_t frac = us % 1000;
        std::string s = std::to_string(ms) + ".";
        if (frac < 100) s += '0';
        if (frac < 10) s += '0';
        s += std::to_string(frac);
        return s;
    };
    const std::int64_t lc_us = std::chrono::duration_cast<std::chrono::microseconds>(t_lc1 - t_lc0).count();
    const std::int64_t bal_us = std::chrono::duration_cast<std::chrono::microseconds>(t_bal1 - t_bal0).count();

    std::cout << "ok length_capped_vs_balanced"
              << " n=" << lc_dec.n
              << " r_raw=" << lc_dec.r_raw
              << " cap=" << lc_dec.length_cap
              << " | LengthCapped: r_lf=" << lc_dec.m_lf.size()
              << " r_phi=" << lc_dec.m_phi.size()
              << " bytes=" << lc_bytes.size()
              << " build_ms=" << format_ms(lc_us)
              << " | Balanced: r_lf=" << bal_dec.m_lf.size()
              << " r_phi=" << bal_dec.m_phi.size()
              << " bytes=" << bal_bytes.size()
              << " build_ms=" << format_ms(bal_us) << "\n";
}

void test_real_corpus_if_present(const fs::path& dir_path, const std::string& label, std::uint32_t seed) {
    if (!fs::exists(dir_path)) {
        std::cout << "skip " << label << " (not present at " << dir_path.string() << ")\n";
        return;
    }
    std::vector<fs::path> paths;
    for (const auto& entry : fs::recursive_directory_iterator(dir_path)) {
        if (entry.is_regular_file()) paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());

    std::vector<std::pair<std::uint32_t, std::vector<std::uint8_t>>> corpus;
    corpus.reserve(paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
        std::ifstream in(paths[i], std::ios::binary);
        std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        corpus.emplace_back(static_cast<std::uint32_t>(i), std::move(data));
    }

    std::vector<halo::mover::DocInput> docs;
    docs.reserve(corpus.size());
    for (const auto& [f, b] : corpus) docs.push_back({f, b});

    const auto t0 = std::chrono::steady_clock::now();
    const auto built = halo::mover::build_index(docs);
    const auto encoded = halo::mover::encode_section(built);
    const auto t1 = std::chrono::steady_clock::now();
    const auto idx = halo::mover::decode_section(encoded);
    idx.verify_invariants();

    // Build 500+ random & edge-case substrings (infixes, punctuation, absent patterns)
    std::mt19937 rng(seed);
    std::vector<std::vector<std::uint8_t>> queries;
    const std::vector<std::string> edge_cases = {
        "_q16_15", "::encode(", "0x11d", "\":\"", "\", \"", "{\"", "\"}", "http",
        "the", "and", "for", "100", "202", "___absent_substring_999___", ";", "()", "[]"
    };
    for (const auto& s : edge_cases) {
        queries.emplace_back(s.begin(), s.end());
    }
    while (queries.size() < 520) {
        const auto& file_data = corpus[rng() % corpus.size()].second;
        if (file_data.empty()) continue;
        const std::size_t max_len = std::min<std::size_t>(64, file_data.size());
        const std::size_t len = 2 + (rng() % (max_len >= 2 ? max_len - 1 : 1));
        if (len > file_data.size()) continue;
        const std::size_t start = rng() % (file_data.size() - len + 1);
        std::vector<std::uint8_t> sub(
            file_data.begin() + static_cast<std::ptrdiff_t>(start),
            file_data.begin() + static_cast<std::ptrdiff_t>(start + len)
        );
        // Every 10th query, mutate a byte to create realistic near-miss / absent patterns.
        if (queries.size() % 10 == 0) {
            sub[sub.size() / 2] ^= 0x7fU;
        }
        queries.push_back(std::move(sub));
    }

    std::size_t total_count = 0;
    const auto c0 = std::chrono::steady_clock::now();
    for (const auto& q : queries) {
        total_count += static_cast<std::size_t>(idx.count(q));
    }
    const auto c1 = std::chrono::steady_clock::now();

    std::size_t total_hits = 0;
    const auto q0 = std::chrono::steady_clock::now();
    for (const auto& q : queries) {
        total_hits += idx.locate(q, 20).size();
    }
    const auto q1 = std::chrono::steady_clock::now();

    // Verify 100% exact parity against brute-force across all 520 queries!
    for (const auto& q : queries) {
        const auto expected_all = brute_force_locate(corpus, q, 0);
        require(idx.count(q) == expected_all.size(), label + ": count parity failed");
        require(idx.locate(q, 20) == brute_force_locate(corpus, q, 20), label + ": locate(20) parity failed");
    }

    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double count_us_per_query = std::chrono::duration<double, std::micro>(c1 - c0).count() / static_cast<double>(queries.size());
    const double us_per_query = std::chrono::duration<double, std::micro>(q1 - q0).count() / static_cast<double>(queries.size());
    const double nr = static_cast<double>(idx.n) / static_cast<double>(idx.r_raw);
    std::cout << "ok " << label
              << " files=" << corpus.size()
              << " raw_bytes=" << idx.raw_bytes
              << " r=" << idx.r_raw
              << " r_lf=" << idx.m_lf.size()
              << " n/r=" << nr
              << " hmvr1_bytes=" << encoded.size()
              << " build_ms=" << build_ms
              << " queries=" << queries.size()
              << " count_us_per_query=" << count_us_per_query
              << " locate20_us_per_query=" << us_per_query
              << " total_count=" << total_count
              << " total_hits=" << total_hits << "\n";
}

} // namespace

int main() {
    try {
        test_empty_and_tiny();
        test_highly_repetitive();
        test_binary_with_nulls();
        test_hostile_inputs();
        test_length_capped_vs_balanced();
        test_real_corpus_if_present("/home/dell/scratch/halo-eval/passages101", "passages101", 101U);
        test_real_corpus_if_present("/home/dell/scratch/halo-eval/b4_tree", "b4_tree", 404U);
        std::cout << "all halo_mover_test checks passed\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
}
