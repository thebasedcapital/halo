#include "halo_container.hpp"
#include "halo_core.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

std::vector<std::vector<std::uint8_t>> make_test_chunks(std::size_t k) {
    std::vector<std::vector<std::uint8_t>> chunks(k);
    std::uint64_t state = 0x123456789abcdef0ULL ^ (k * 0x9e3779b97f4a7c15ULL);
    for (std::size_t i = 0; i < k; ++i) {
        // Non-uniform sizes including small/prime lengths to exercise padding/truncation.
        const std::size_t len = 193 + (i * 53) % 211;
        chunks[i].resize(len);
        for (std::size_t j = 0; j < len; ++j) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunks[i][j] = static_cast<std::uint8_t>(state & 0xffU);
        }
    }
    return chunks;
}

void verify_erasure_set(
    const std::vector<std::vector<std::uint8_t>>& chunks,
    const halo::LrcParities& parities,
    const std::vector<std::size_t>& erased_slots,
    bool check_local_repair = false
) {
    const std::size_t k = chunks.size();
    std::vector<bool> erased(k + 4, false);
    for (std::size_t s : erased_slots) erased[s] = true;

    std::vector<std::optional<std::vector<std::uint8_t>>> data(k);
    std::vector<std::size_t> expected_sizes(k);
    for (std::size_t i = 0; i < k; ++i) {
        expected_sizes[i] = chunks[i].size();
        if (!erased[i]) data[i] = chunks[i];
    }
    std::optional<std::vector<std::uint8_t>> l0 = erased[k + 0] ? std::nullopt : std::optional(parities.l0);
    std::optional<std::vector<std::uint8_t>> l1 = erased[k + 1] ? std::nullopt : std::optional(parities.l1);
    std::optional<std::vector<std::uint8_t>> g0 = erased[k + 2] ? std::nullopt : std::optional(parities.g0);
    std::optional<std::vector<std::uint8_t>> g1 = erased[k + 3] ? std::nullopt : std::optional(parities.g1);

    const auto res = halo::lrc_recover(data, l0, l1, g0, g1, expected_sizes);

    std::vector<std::vector<std::uint8_t>> restored = chunks;
    std::size_t data_erased_count = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (erased[i]) {
            ++data_erased_count;
            const auto it = res.recovered_data.find(i);
            require(it != res.recovered_data.end(), "missing recovered chunk " + std::to_string(i));
            require(it->second == chunks[i], "byte mismatch on recovered chunk " + std::to_string(i));
            restored[i] = it->second;
        }
    }
    require(res.recovered_data.size() == data_erased_count, "unexpected recovered_data count");

    if (check_local_repair && data_erased_count == 1 && erased_slots.size() == 1) {
        const std::size_t idx = erased_slots[0];
        const std::size_t a = parities.local_a_count;
        const std::size_t expected_local_reads = (idx < a) ? a : (k - a);
        require(res.used_local_repair, "expected local repair fast path for single data erasure");
        require(res.chunks_read == expected_local_reads,
                "local repair read " + std::to_string(res.chunks_read) + " chunks, expected " + std::to_string(expected_local_reads));
    }

    // Recompute parities from restored data to confirm parity regeneration is exact too.
    const auto regen = halo::lrc_encode(restored);
    require(regen.l0 == parities.l0 && regen.l1 == parities.l1 &&
            regen.g0 == parities.g0 && regen.g1 == parities.g1,
            "regenerated parity mismatch");
}

void test_lrc_exhaustive() {
    std::cout << "[LRC] Exhaustive erasure tests on LRC(16, 12, r=6)...\n";
    const auto chunks = make_test_chunks(12);
    const auto parities = halo::lrc_encode(chunks);
    require(parities.data_count == 12 && parities.local_a_count == 6, "LRC(16,12,6) geometry");

    // 1. All C(16, 1) = 16 single-chunk erasures (data + parity) + local r=6 read count check.
    std::size_t c1 = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        verify_erasure_set(chunks, parities, {i}, i < 12);
        ++c1;
    }
    require(c1 == 16, "C(16,1) count");

    // 2. All C(16, 2) = 120 double-chunk erasures.
    std::size_t c2 = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        for (std::size_t j = i + 1; j < 16; ++j) {
            verify_erasure_set(chunks, parities, {i, j});
            ++c2;
        }
    }
    require(c2 == 120, "C(16,2) count");

    // 3. All C(16, 3) = 560 triple-chunk erasures (includes all parity-loss combos and all 3-contiguous bursts).
    std::size_t c3 = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        for (std::size_t j = i + 1; j < 16; ++j) {
            for (std::size_t l = j + 1; l < 16; ++l) {
                verify_erasure_set(chunks, parities, {i, j, l});
                ++c3;
            }
        }
    }
    require(c3 == 560, "C(16,3) count");

    // 4. All 4-data-erasure patterns: 225 (2+2) + 120 (3+1) + 120 (1+3) = 465 recoverable; 30 (4+0 / 0+4) unrecoverable.
    std::size_t c4_recovered = 0;
    std::size_t c4_2plus2 = 0;
    std::size_t c4_unrecoverable = 0;
    for (std::size_t a0 = 0; a0 < 12; ++a0) {
        for (std::size_t a1 = a0 + 1; a1 < 12; ++a1) {
            for (std::size_t a2 = a1 + 1; a2 < 12; ++a2) {
                for (std::size_t a3 = a2 + 1; a3 < 12; ++a3) {
                    const std::size_t in_a = (a0 < 6) + (a1 < 6) + (a2 < 6) + (a3 < 6);
                    if (in_a == 4 || in_a == 0) {
                        bool threw = false;
                        try {
                            verify_erasure_set(chunks, parities, {a0, a1, a2, a3});
                        } catch (const std::exception&) {
                            threw = true;
                        }
                        require(threw, "4 erasures in single local group must throw");
                        ++c4_unrecoverable;
                    } else {
                        verify_erasure_set(chunks, parities, {a0, a1, a2, a3});
                        ++c4_recovered;
                        if (in_a == 2) ++c4_2plus2;
                    }
                }
            }
        }
    }
    require(c4_2plus2 == 225, "all 225 (2+2) 4-erasure patterns must succeed");
    require(c4_recovered == 465 && c4_unrecoverable == 30, "4-data-erasure classification");

    // 5. Partial groups k = 6..11: exhaustive 1-, 2-, and 3-erasure tests.
    for (std::size_t k = 6; k <= 11; ++k) {
        const auto pchunks = make_test_chunks(k);
        const auto ppar = halo::lrc_encode(pchunks);
        const std::size_t n = k + 4;
        for (std::size_t i = 0; i < n; ++i) {
            verify_erasure_set(pchunks, ppar, {i}, i < k);
            for (std::size_t j = i + 1; j < n; ++j) {
                verify_erasure_set(pchunks, ppar, {i, j});
                for (std::size_t l = j + 1; l < n; ++l) {
                    verify_erasure_set(pchunks, ppar, {i, j, l});
                }
            }
        }
    }

    // 6. Edge case: empty chunks & single-byte chunks.
    {
        std::vector<std::vector<std::uint8_t>> edge(8);
        edge[0] = {};
        edge[1] = {0x42};
        edge[2] = {0x00, 0xff};
        edge[3] = {1, 2, 3, 4, 5};
        edge[4] = {};
        edge[5] = {0xaa, 0xbb, 0xcc};
        edge[6] = {0x11};
        edge[7] = {0xde, 0xad, 0xbe, 0xef, 0x01, 0x02};
        const auto ep = halo::lrc_encode(edge);
        verify_erasure_set(edge, ep, {0, 1, 2});
        verify_erasure_set(edge, ep, {0, 4, 7});
        verify_erasure_set(edge, ep, {1, 2, 5, 6});
    }

    std::cout << "  PASS: C(16,1)=16 (local r=6 verified), C(16,2)=120, C(16,3)=560, "
              << "4-erasure 465/465 recoverable (incl. 225/225 2+2), partial k=6..11 exhaustive!\n";
}

void test_binary_fuse_scale() {
    std::cout << "[BinaryFuse8] Scale, FPR, speed & serialization tests...\n";
    for (const std::size_t n : {64ULL, 1000ULL, 10000ULL, 100000ULL}) {
        std::vector<std::string> keys;
        keys.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            keys.push_back("term_" + std::to_string(i) + "_halo_vocab");
        }
        std::vector<std::uint64_t> hashes;
        hashes.reserve(n);
        for (const auto& k : keys) hashes.push_back(halo::binary_fuse_hash_term(k));

        const auto t0 = std::chrono::steady_clock::now();
        const auto filter = halo::BinaryFuse8::build(hashes);
        const auto t1 = std::chrono::steady_clock::now();
        const double build_sec = std::chrono::duration<double>(t1 - t0).count();
        const double mkeys_per_sec = (static_cast<double>(n) / 1e6) / std::max(build_sec, 1e-9);
        const double bits_per_key = (static_cast<double>(filter.size_bytes()) * 8.0) / static_cast<double>(n);

        // Verify 0 false negatives across ALL keys.
        for (std::size_t i = 0; i < n; ++i) {
            require(filter.contains_hash(hashes[i]), "false negative on hash key " + std::to_string(i));
            require(filter.contains(keys[i]), "false negative on string key " + std::to_string(i));
        }

        // Verify serialize / deserialize roundtrip.
        const auto serialized = filter.serialize();
        const auto roundtrip = halo::BinaryFuse8::deserialize(serialized);
        require(roundtrip.seed == filter.seed &&
                roundtrip.segment_length == filter.segment_length &&
                roundtrip.segment_count == filter.segment_count &&
                roundtrip.fingerprints == filter.fingerprints,
                "BinaryFuse8 serialize/deserialize mismatch");

        // Measure FPR & lookup latency on 100,000 absent keys.
        constexpr std::size_t kProbes = 100000;
        std::vector<std::uint64_t> absent(kProbes);
        for (std::size_t i = 0; i < kProbes; ++i) {
            absent[i] = halo::binary_fuse_hash_term("absent_probe_" + std::to_string(n) + "_" + std::to_string(i));
        }
        std::size_t fps = 0;
        const auto q0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kProbes; ++i) {
            if (roundtrip.contains_hash(absent[i])) ++fps;
        }
        const auto q1 = std::chrono::steady_clock::now();
        const double ns_per_query = std::chrono::duration<double, std::nano>(q1 - q0).count() / static_cast<double>(kProbes);
        const double fpr_pct = 100.0 * static_cast<double>(fps) / static_cast<double>(kProbes);

        require(fpr_pct < 0.70, "FPR unexpectedly high: " + std::to_string(fpr_pct) + "%");
        if (n == 100000) {
            require(bits_per_key <= 9.6, "bits/key at 100k too high: " + std::to_string(bits_per_key));
        }
        std::cout << "  N=" << std::setw(6) << n
                  << " | bytes=" << std::setw(6) << filter.size_bytes()
                  << " | bits/key=" << std::fixed << std::setprecision(2) << bits_per_key
                  << " | FN=0"
                  << " | FPR=" << std::setprecision(3) << fpr_pct << "%"
                  << " | build=" << std::setprecision(2) << mkeys_per_sec << " Mkeys/s"
                  << " | neg_lookup=" << std::setprecision(1) << ns_per_query << " ns/q\n";
    }

    // Corrupted serialization rejection.
    {
        std::vector<std::string> keys;
        for (int i = 0; i < 128; ++i) keys.push_back("k" + std::to_string(i));
        const auto raw = halo::BinaryFuse8::build_terms(keys).serialize();
        auto bad_magic = raw;
        bad_magic[0] ^= 1;
        bool threw = false;
        try { (void)halo::BinaryFuse8::deserialize(bad_magic); } catch (const std::exception&) { threw = true; }
        require(threw, "corrupted start magic must throw");

        auto bad_end = raw;
        bad_end.back() ^= 1;
        threw = false;
        try { (void)halo::BinaryFuse8::deserialize(bad_end); } catch (const std::exception&) { threw = true; }
        require(threw, "corrupted end magic must throw");

        auto truncated = raw;
        truncated.pop_back();
        threw = false;
        try { (void)halo::BinaryFuse8::deserialize(truncated); } catch (const std::exception&) { threw = true; }
        require(threw, "truncated fuse payload must throw");
    }
}

halo::json write_hidx_test_archive(const fs::path& path, const std::vector<std::uint8_t>& section) {
    halo::HaloHeader header;
    header.block_map_offset = halo::kHaloHeaderSize + section.size();
    const auto hdr = halo::encode_header(header);
    const auto metadata = halo::encode_metadata(halo::json::object());
    const auto footer = halo::encode_footer(metadata.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    for (const auto* part : {&hdr, &section, &metadata, &footer}) {
        out.write(reinterpret_cast<const char*>(part->data()), static_cast<std::streamsize>(part->size()));
    }
    require(static_cast<bool>(out), "write_hidx_test_archive failed");
    return {{"codec", "halo-hidx4"}, {"offset", halo::kHaloHeaderSize}, {"stored_size", section.size()}};
}

void test_hidx4_fuse_integration() {
    std::cout << "[HIDX4+Fuse] Embedded filter, legacy compat, zero-inflation negative lookup...\n";
    const auto temp = fs::temp_directory_path() /
        ("halo-lrc-fuse-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{temp};

    // 1. Small vocab (< 64 terms): no filter trailer, exact lookup.
    {
        halo::HidxPostings small;
        for (int i = 0; i < 40; ++i) small["smallterm" + std::to_string(i)][static_cast<std::uint32_t>(i % 5)] = i + 1;
        const auto sec = halo::encode_hidx_section(small, 5);
        require(sec.size() >= 4, "small HIDX4 section too small");
        const std::string_view tail_magic(reinterpret_cast<const char*>(sec.data() + sec.size() - 4), 4);
        require(tail_magic != "3FBH" && tail_magic != "1RZH",
                "vocab < 64 should omit filter trailer");
        const auto arc = temp / "small.halo";
        const auto ref = write_hidx_test_archive(arc, sec);
        const auto hit = halo::hidx_lookup(arc, ref, {"smallterm17", "missingterm"});
        require(hit.size() == 1 && hit.at("smallterm17").at(2) == 18, "small HIDX4 lookup");
    }

    // 2. Large vocab (5000 terms): embedded filter skips >99% of Zstd block decompressions on absent queries.
    {
        halo::HidxPostings big;
        std::vector<std::string> vocab;
        vocab.reserve(5000);
        for (int i = 0; i < 5000; ++i) {
            const std::string tok = "vocab_token_" + std::to_string(i);
            big[tok][static_cast<std::uint32_t>(i % 100)] = 1 + (i % 7);
            vocab.push_back(tok);
        }
        const auto sec = halo::encode_hidx_section(big, 100);
        require(sec.size() >= 4, "HIDX4 section too small");
        const std::string_view trailer_magic(reinterpret_cast<const char*>(sec.data() + sec.size() - 4), 4);
        require(trailer_magic == "1RZH" || trailer_magic == "3FBH",
                "vocab >= 64 must include HZR1 or HBF3 filter trailer");
        const auto arc = temp / "big.halo";
        const auto ref = write_hidx_test_archive(arc, sec);

        // Positive queries: 100% recall, 0 false negatives.
        for (int i = 0; i < 5000; i += 25) {
            const std::string term = "vocab_token_" + std::to_string(i);
            const auto hit = halo::hidx_lookup(arc, ref, {term});
            require(hit.size() == 1 && hit.at(term).at(static_cast<std::uint32_t>(i % 100)) == 1 + (i % 7),
                    "positive recall failed on " + term);
        }

        // Negative queries: 1000 in-range absent terms (lexicographically inside vocab_token_*),
        // comparing Zstd block inflations WITH filter vs WITHOUT filter (legacy HIDX4).
        std::uint64_t total_blocks_decompressed = 0;
        std::uint64_t total_fuse_filtered = 0;
        for (int i = 0; i < 1000; ++i) {
            halo::SectionReadStats stats;
            const auto hit = halo::hidx_lookup(arc, ref, {"vocab_token_9absent_" + std::to_string(i)}, &stats);
            require(hit.empty(), "absent term returned hit");
            total_blocks_decompressed += stats.blocks_decompressed;
            total_fuse_filtered += stats.fuse_filtered_terms;
        }
        require(total_fuse_filtered >= 990, "filter rejected too few absent terms: " + std::to_string(total_fuse_filtered));
        require(total_blocks_decompressed <= 10, "too many Zstd block inflations on absent terms: " + std::to_string(total_blocks_decompressed));

        // 3. Backward compatibility: strip the filter trailer to simulate a legacy filterless HIDX4 section.
        std::uint32_t trailer_size = 0;
        for (int b = 0; b < 4; ++b) {
            trailer_size = (trailer_size << 8) | sec[sec.size() - 8 + static_cast<std::size_t>(b)];
        }
        std::vector<std::uint8_t> legacy_sec(sec.begin(), sec.end() - static_cast<std::ptrdiff_t>(trailer_size));
        const auto legacy_arc = temp / "legacy_hidx4.halo";
        const auto legacy_ref = write_hidx_test_archive(legacy_arc, legacy_sec);
        const auto legacy_hit = halo::hidx_lookup(legacy_arc, legacy_ref, {"vocab_token_1234", "vocab_token_9absent_0"});
        require(legacy_hit.size() == 1 && legacy_hit.at("vocab_token_1234").at(34) == 1 + (1234 % 7),
                "legacy filterless HIDX4 read failed");

        std::uint64_t legacy_blocks_decompressed = 0;
        for (int i = 0; i < 1000; ++i) {
            halo::SectionReadStats stats;
            const auto hit = halo::hidx_lookup(legacy_arc, legacy_ref, {"vocab_token_9absent_" + std::to_string(i)}, &stats);
            require(hit.empty(), "legacy absent term returned hit");
            legacy_blocks_decompressed += stats.blocks_decompressed;
        }
        require(legacy_blocks_decompressed == 1000, "legacy filterless HIDX4 should inflate 1000/1000 blocks for in-range absent terms");

        // 3b. Backward compatibility with an explicit legacy "HBF3" BinaryFuse8 trailer in HIDX4.
        {
            const auto bf_trailer = halo::BinaryFuse8::build_terms(vocab).serialize();
            require(bf_trailer.size() >= 4 &&
                    std::string_view(reinterpret_cast<const char*>(bf_trailer.data()), 4) == "HBF3",
                    "BinaryFuse8 trailer magic check");
            std::vector<std::uint8_t> hbf3_sec = legacy_sec;
            hbf3_sec.insert(hbf3_sec.end(), bf_trailer.begin(), bf_trailer.end());
            const auto hbf3_arc = temp / "legacy_hbf3_hidx4.halo";
            const auto hbf3_ref = write_hidx_test_archive(hbf3_arc, hbf3_sec);
            for (int i = 0; i < 5000; i += 100) {
                const std::string term = "vocab_token_" + std::to_string(i);
                const auto hit = halo::hidx_lookup(hbf3_arc, hbf3_ref, {term});
                require(hit.size() == 1 && hit.at(term).at(static_cast<std::uint32_t>(i % 100)) == 1 + (i % 7),
                        "legacy HBF3 HIDX4 positive recall failed on " + term);
            }
            std::uint64_t hbf3_blocks = 0;
            std::uint64_t hbf3_filtered = 0;
            for (int i = 0; i < 1000; ++i) {
                halo::SectionReadStats stats;
                const auto hit = halo::hidx_lookup(hbf3_arc, hbf3_ref, {"vocab_token_9absent_" + std::to_string(i)}, &stats);
                require(hit.empty(), "legacy HBF3 absent term returned hit");
                hbf3_blocks += stats.blocks_decompressed;
                hbf3_filtered += stats.fuse_filtered_terms;
            }
            require(hbf3_filtered >= 990 && hbf3_blocks <= 10,
                    "legacy HBF3 HIDX4 negative filtering failed");
        }

        std::cout << "  PASS: 5000-term HIDX4 (" << trailer_magic << "): 100% positive recall, "
                  << total_fuse_filtered << "/1000 absent terms rejected by filter, "
                  << "Zstd block inflations: " << legacy_blocks_decompressed << " -> " << total_blocks_decompressed
                  << " (-" << std::fixed << std::setprecision(1)
                  << (100.0 * static_cast<double>(legacy_blocks_decompressed - total_blocks_decompressed) / static_cast<double>(legacy_blocks_decompressed))
                  << "%), legacy filterless + HBF3 compat verified\n";

        // 4. Malformed filter trailer must be rejected cleanly.
        auto bad_sec = sec;
        bad_sec[bad_sec.size() - 1] ^= 0xff;
        const auto bad_arc = temp / "bad_fuse.halo";
        const auto bad_ref = write_hidx_test_archive(bad_arc, bad_sec);
        bool threw = false;
        try {
            (void)halo::hidx_lookup(bad_arc, bad_ref, {"vocab_token_1234"});
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "malformed HIDX4 filter trailer must throw");
    }
}

void test_zor_filter8() {
    std::cout << "[ZorFilter8] Scale, determinism, FPR, size vs BinaryFuse8 & hostile serialization tests...\n";

    // Empty filter edge case.
    {
        const auto empty_zor = halo::ZorFilter8::build({});
        require(empty_zor.empty(), "empty ZorFilter8 must report empty()");
        require(empty_zor.size_bytes() == 0, "empty ZorFilter8 size_bytes must be 0");
        require(empty_zor.serialize().empty(), "empty ZorFilter8 serialize must be empty");
        require(!empty_zor.contains_hash(0) && !empty_zor.contains("anything"), "empty ZorFilter8 must return false");
    }

    for (const std::size_t n : {1ULL, 10ULL, 64ULL, 1000ULL, 10000ULL, 100000ULL}) {
        std::vector<std::string> keys;
        keys.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            keys.push_back("term_" + std::to_string(i) + "_halo_vocab");
        }
        std::vector<std::uint64_t> hashes;
        hashes.reserve(n);
        for (const auto& k : keys) hashes.push_back(halo::binary_fuse_hash_term(k));

        const auto t0 = std::chrono::steady_clock::now();
        const auto zor = halo::ZorFilter8::build(hashes);
        const auto t1 = std::chrono::steady_clock::now();
        const double build_sec = std::chrono::duration<double>(t1 - t0).count();
        const double mkeys_per_sec = (static_cast<double>(n) / 1e6) / std::max(build_sec, 1e-9);

        const auto bf = halo::BinaryFuse8::build(hashes);
        const auto zor_raw = zor.serialize();
        const auto bf_raw = bf.serialize();

        const double zor_bits_per_key = (static_cast<double>(zor_raw.size()) * 8.0) / static_cast<double>(n);
        const double bf_bits_per_key = (static_cast<double>(bf_raw.size()) * 8.0) / static_cast<double>(n);

        // Determinism check: reversed input with duplicates produces byte-identical serialized output.
        if (n <= 10000) {
            std::vector<std::uint64_t> dup_rev(hashes.rbegin(), hashes.rend());
            dup_rev.push_back(hashes.front());
            const auto zor2_raw = halo::ZorFilter8::build(dup_rev).serialize();
            require(zor2_raw == zor_raw, "ZorFilter8 must be deterministic across key order and duplicates");
        }

        // Verify 0% false negatives across ALL keys.
        for (std::size_t i = 0; i < n; ++i) {
            require(zor.contains_hash(hashes[i]), "ZorFilter8 false negative on hash key " + std::to_string(i));
            require(zor.contains(keys[i]), "ZorFilter8 false negative on string key " + std::to_string(i));
        }

        // Verify serialize / deserialize roundtrip.
        const auto roundtrip = halo::ZorFilter8::deserialize(zor_raw);
        require(roundtrip.seed == zor.seed &&
                roundtrip.segment_length == zor.segment_length &&
                roundtrip.segment_count == zor.segment_count &&
                roundtrip.fingerprints == zor.fingerprints &&
                roundtrip.overflow == zor.overflow,
                "ZorFilter8 serialize/deserialize mismatch");
        for (std::size_t i = 0; i < n; ++i) {
            require(roundtrip.contains_hash(hashes[i]), "ZorFilter8 roundtrip false negative on key " + std::to_string(i));
        }

        // Measure FPR & lookup latency on 100,000 absent keys.
        constexpr std::size_t kProbes = 100000;
        std::vector<std::uint64_t> absent(kProbes);
        for (std::size_t i = 0; i < kProbes; ++i) {
            absent[i] = halo::binary_fuse_hash_term("zor_absent_probe_" + std::to_string(n) + "_" + std::to_string(i));
        }
        std::size_t fps = 0;
        const auto q0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kProbes; ++i) {
            if (roundtrip.contains_hash(absent[i])) ++fps;
        }
        const auto q1 = std::chrono::steady_clock::now();
        const double ns_per_query = std::chrono::duration<double, std::nano>(q1 - q0).count() / static_cast<double>(kProbes);
        const double fpr_pct = 100.0 * static_cast<double>(fps) / static_cast<double>(kProbes);

        require(fpr_pct < 0.55, "ZorFilter8 FPR unexpectedly high: " + std::to_string(fpr_pct) + "%");
        if (n >= 10000) {
            require(zor_raw.size() < bf_raw.size(),
                    "ZorFilter8 wire size must be strictly smaller than BinaryFuse8 at N=" + std::to_string(n));
            require(zor.size_bytes() < bf.size_bytes(),
                    "ZorFilter8 size_bytes must be strictly smaller than BinaryFuse8 at N=" + std::to_string(n));
        }

        std::cout << "  N=" << std::setw(6) << n
                  << " | ZOR=" << std::setw(6) << zor_raw.size() << "B (" << std::fixed << std::setprecision(2) << zor_bits_per_key << " b/k)"
                  << " | BF8=" << std::setw(6) << bf_raw.size() << "B (" << std::setprecision(2) << bf_bits_per_key << " b/k)"
                  << " | ov=" << std::setw(3) << zor.overflow.size()
                  << " | FN=0"
                  << " | FPR=" << std::setprecision(3) << fpr_pct << "%"
                  << " | build=" << std::setprecision(2) << mkeys_per_sec << " Mkeys/s"
                  << " | neg=" << std::setprecision(1) << ns_per_query << " ns/q\n";
    }

    // Hostile / corrupt serialization rejection.
    {
        std::vector<std::string> keys;
        for (int i = 0; i < 128; ++i) keys.push_back("zor_k_" + std::to_string(i));
        const auto zor = halo::ZorFilter8::build_terms(keys);
        const auto raw = zor.serialize();

        const auto expect_throw = [](const std::vector<std::uint8_t>& buf, const std::string& label) {
            bool threw = false;
            try {
                (void)halo::ZorFilter8::deserialize(buf);
            } catch (const std::exception&) {
                threw = true;
            }
            require(threw, label + " must throw");
        };

        auto bad_magic = raw;
        bad_magic[0] ^= 1;
        expect_throw(bad_magic, "corrupted HZR1 start magic");

        auto bad_end = raw;
        bad_end.back() ^= 1;
        expect_throw(bad_end, "corrupted 1RZH end magic");

        auto truncated = raw;
        truncated.pop_back();
        expect_throw(truncated, "truncated ZorFilter8 payload");

        auto too_short = std::vector<std::uint8_t>(raw.begin(), raw.begin() + 20);
        expect_throw(too_short, "short ZorFilter8 payload");

        auto bad_version = raw;
        bad_version[4] = 2;
        expect_throw(bad_version, "unsupported ZorFilter8 version");

        auto bad_total = raw;
        bad_total[bad_total.size() - 5] ^= 1;
        expect_throw(bad_total, "mismatched ZorFilter8 total_size");

        auto huge_overflow = raw;
        // overflow_count lives at bytes [25..28]
        huge_overflow[25] = 0x7f;
        huge_overflow[26] = 0xff;
        huge_overflow[27] = 0xff;
        huge_overflow[28] = 0xff;
        expect_throw(huge_overflow, "hostile huge overflow_count");

        auto bad_seg_len = raw;
        // segment_length lives at bytes [13..16]; set to 6 (non-power-of-two)
        bad_seg_len[13] = 0; bad_seg_len[14] = 0; bad_seg_len[15] = 0; bad_seg_len[16] = 6;
        expect_throw(bad_seg_len, "non-power-of-two segment_length");

        // Unsorted overflow keys must be rejected.
        halo::ZorFilter8 crafted = zor;
        crafted.overflow = {0x2000ULL, 0x1000ULL};
        const auto unsorted_raw = crafted.serialize();
        expect_throw(unsorted_raw, "unsorted ZorFilter8 overflow list");

        // Duplicate overflow keys must be rejected.
        crafted.overflow = {0x1000ULL, 0x1000ULL};
        const auto dup_ov_raw = crafted.serialize();
        expect_throw(dup_ov_raw, "duplicate ZorFilter8 overflow keys");
    }
}

}  // namespace

int main() {
    try {
        test_lrc_exhaustive();
        test_binary_fuse_scale();
        test_zor_filter8();
        test_hidx4_fuse_integration();
        std::cout << "ALL LRC(16,12,6) + BinaryFuse8 + ZorFilter8 + HIDX4 TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_lrc_fuse_test error: " << exc.what() << "\n";
        return 1;
    }
}
