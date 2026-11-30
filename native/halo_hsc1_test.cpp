#include "halo_sc_codec.hpp"

#include "halo_checksum.hpp"
#include "halo_crypto.hpp"
#include "halo_deflate_replay.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

Bytes read_file_bytes(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error(std::string("failed to open ") + path);
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    Bytes out(static_cast<std::size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error(std::string("failed to read ") + path);
    }
    return out;
}

Bytes inflate_gzip_all(std::span<const std::uint8_t> gz) {
    const auto analyzed = halo::bio_common::GzipReplayEnvelope::analyze_all(gz);
    return analyzed.inflated;
}

Bytes to_bytes(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

void assert_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void assert_sha256_eq(const Bytes& a, const Bytes& b, const std::string& label) {
    assert_true(a.size() == b.size(), label + " size mismatch");
    const auto da = halo::crypto::sha256(a);
    const auto db = halo::crypto::sha256(b);
    assert_true(da == db, label + " SHA-256 mismatch");
    assert_true(a == b, label + " byte mismatch");
}

Bytes make_bgzf_member(const Bytes& raw) {
    Bytes comp = halo::deflate_replay::compress(raw, 6U);
    Bytes out;
    const std::uint16_t bsize = static_cast<std::uint16_t>(18U + comp.size() + 8U - 1U);
    out.insert(out.end(), {0x1FU, 0x8BU, 0x08U, 0x04U, 0U, 0U, 0U, 0U, 0U, 0x03U});
    out.push_back(6U);
    out.push_back(0U);
    out.push_back('B');
    out.push_back('C');
    out.push_back(2U);
    out.push_back(0U);
    out.push_back(static_cast<std::uint8_t>(bsize & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((bsize >> 8U) & 0xFFU));
    out.insert(out.end(), comp.begin(), comp.end());
    const std::uint32_t crc = halo::crc32(raw.data(), raw.size());
    const std::uint32_t isz = static_cast<std::uint32_t>(raw.size());
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((crc >> (8 * i)) & 0xFFU));
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((isz >> (8 * i)) & 0xFFU));
    return out;
}

void test_hgmm_100() {
    const Bytes raw = read_file_bytes("/home/dell/scratch/bio_ai_fixtures/hgmm_100_hg19_matrix.mtx");
    assert_true(halo::sc::is_sc_candidate(raw), "hgmm_100 candidate");
    assert_true(halo::sc::is_sc_stream(std::span<const std::uint8_t>(raw.data(), 4096U)), "hgmm_100 stream prefix");

    halo::sc::EncodeStats st{};
    const Bytes enc = halo::sc::encode_sc(raw, &st);
    const Bytes dec = halo::sc::decode_sc(enc);
    assert_sha256_eq(dec, raw, "hgmm_100 roundtrip");

    assert_true(!st.is_gzip, "hgmm_100 not gzip");
    assert_true(st.num_rows == 32738U && st.num_cols == 50U && st.nnz == 275885U, "hgmm_100 dims");
    // Must beat both gzip -9 (846,869 B) and zstd -19 (535,612 B)
    assert_true(enc.size() < 535612U, "hgmm_100 must beat zstd -19");

    const auto idx = halo::sc::inspect_sc_index(enc);
    assert_true(idx.indexed && !idx.is_gzip_wrapped, "hgmm_100 index flags");
    assert_true(idx.total_records == 275885U && idx.num_blocks == 3U, "hgmm_100 block count");
    assert_true(idx.raw_bytes == raw.size(), "hgmm_100 raw_bytes");

    // Cell query: column 1 only -> should decode 1 of 3 blocks
    halo::bio_common::BioQuerySpec qcol{};
    qcol.key = "col";
    qcol.pos_start = 1U;
    qcol.pos_end = 1U;
    qcol.limit = 50000U;
    qcol.include_header = true;
    const auto rcol = halo::sc::query_sc_payload(enc, qcol);
    assert_true(rcol.blocks_decoded == 1U, "hgmm_100 col 1 blocks_decoded == 1");
    assert_true(rcol.records_matched > 0U && !rcol.truncated, "hgmm_100 col 1 matched");
    assert_true(rcol.header_lines.size() == 3U, "hgmm_100 header_lines == 3");
    assert_true(rcol.matched_lines[0] == "32718 1 1", "hgmm_100 first record");

    // Gene/row query for a mouse-specific or narrow row range
    // Scan which blocks contain row 1..100 or a specific row that misses at least 1 block
    halo::bio_common::BioQuerySpec qrow{};
    qrow.key = "row";
    qrow.pos_start = 1U;
    qrow.pos_end = 10U;
    qrow.limit = 1000U;
    const auto rrow = halo::sc::query_sc_payload(enc, qrow);
    assert_true(rrow.blocks_decoded <= idx.num_blocks && rrow.records_matched > 0U, "hgmm_100 row 1..10");

    // Query with min_count filter
    halo::bio_common::BioQuerySpec qmc{};
    qmc.key = "cell";
    qmc.pos_start = 1U;
    qmc.pos_end = 1U;
    qmc.filter_token = "min_count=200";
    qmc.limit = 1000U;
    const auto rmc = halo::sc::query_sc_payload(enc, qmc);
    assert_true(rmc.blocks_decoded == 1U && rmc.records_matched > 0U && rmc.records_matched < rcol.records_matched,
                "hgmm_100 min_count=200");

    // info_only query decodes 0 blocks
    halo::bio_common::BioQuerySpec qinfo{};
    qinfo.info_only = true;
    qinfo.include_header = true;
    const auto rinfo = halo::sc::query_sc_payload(enc, qinfo);
    assert_true(rinfo.blocks_decoded == 0U && rinfo.header_lines.size() == 3U, "hgmm_100 info_only");

    std::cout << "PASS hgmm_100: raw=" << raw.size()
              << " hsc1=" << enc.size()
              << " (vs gzip-9=846869, zstd-19=535612)"
              << " blocks=" << idx.num_blocks
              << " col1_decoded=" << rcol.blocks_decoded
              << " row1_10_decoded=" << rrow.blocks_decoded << "\n";
}

void test_pbmc_1k() {
    const Bytes gz = read_file_bytes("/home/dell/scratch/bio_ai_fixtures/pbmc_1k_v3_matrix.mtx.gz");
    const Bytes raw = inflate_gzip_all(gz);

    assert_true(halo::sc::is_sc_candidate(raw), "pbmc_1k raw candidate");
    assert_true(halo::sc::is_sc_stream(std::span<const std::uint8_t>(raw.data(), 4096U)), "pbmc_1k raw stream");
    assert_true(halo::sc::is_sc_candidate(gz), "pbmc_1k gz candidate");
    assert_true(halo::sc::is_sc_stream(std::span<const std::uint8_t>(gz.data(), std::min<std::size_t>(gz.size(), 65536U))),
                "pbmc_1k gz stream");

    // 1. Raw inflated .mtx
    halo::sc::EncodeStats st_raw{};
    const Bytes enc_raw = halo::sc::encode_sc(raw, &st_raw);
    const Bytes dec_raw = halo::sc::decode_sc(enc_raw);
    assert_sha256_eq(dec_raw, raw, "pbmc_1k raw roundtrip");
    assert_true(!st_raw.is_gzip, "pbmc_1k raw not gzip");
    assert_true(st_raw.num_rows == 33538U && st_raw.num_cols == 1222U && st_raw.nnz == 2498225U, "pbmc_1k dims");
    // Must beat both gzip -9 (7,695,526 B) and zstd -19 (5,599,370 B)
    assert_true(enc_raw.size() < 5599370U, "pbmc_1k raw must beat zstd -19");

    const auto idx_raw = halo::sc::inspect_sc_index(enc_raw);
    assert_true(idx_raw.indexed && !idx_raw.is_gzip_wrapped && idx_raw.num_blocks >= 15U, "pbmc_1k raw index");

    // Cell query: col 1..5 -> should decode 1 block out of ~19
    halo::bio_common::BioQuerySpec qcol{};
    qcol.key = "col";
    qcol.pos_start = 1U;
    qcol.pos_end = 5U;
    qcol.limit = 50000U;
    const auto rcol = halo::sc::query_sc_payload(enc_raw, qcol);
    assert_true(rcol.blocks_decoded == 1U && rcol.blocks_decoded < idx_raw.num_blocks,
                "pbmc_1k col 1..5 blocks_decoded == 1");
    assert_true(rcol.records_matched > 0U, "pbmc_1k col 1..5 matched");

    // Gene/row query: row 23961 (sparse bucket -> skips 12 of 19 blocks!)
    halo::bio_common::BioQuerySpec qgene{};
    qgene.key = "gene";
    qgene.pos_start = 23961U;
    qgene.pos_end = 23961U;
    qgene.limit = 10000U;
    const auto rgene = halo::sc::query_sc_payload(enc_raw, qgene);
    assert_true(rgene.records_matched > 0U && rgene.blocks_decoded < idx_raw.num_blocks,
                "pbmc_1k gene 23961 skips blocks");

    // 2. Original .mtx.gz byte-exact GzipReplayEnvelope
    halo::sc::EncodeStats st_gz{};
    const Bytes enc_gz = halo::sc::encode_sc(gz, &st_gz);
    const Bytes dec_gz = halo::sc::decode_sc(enc_gz);
    assert_sha256_eq(dec_gz, gz, "pbmc_1k gz roundtrip");
    assert_true(st_gz.is_gzip && st_gz.nnz == 2498225U, "pbmc_1k gz stats");

    const auto idx_gz = halo::sc::inspect_sc_index(enc_gz);
    assert_true(idx_gz.indexed && idx_gz.is_gzip_wrapped && idx_gz.num_blocks == idx_raw.num_blocks,
                "pbmc_1k gz zero-decode inspect");

    // Query directly on .mtx.gz HSC1 payload without decompressing gzip replay meta
    halo::bio_common::BioQuerySpec qgz_col{};
    qgz_col.key = "col";
    qgz_col.pos_start = 1200U;
    qgz_col.pos_end = 1222U;
    qgz_col.limit = 100000U;
    qgz_col.include_header = true;
    const auto rgz_col = halo::sc::query_sc_payload(enc_gz, qgz_col);
    assert_true(rgz_col.blocks_decoded == 1U && rgz_col.blocks_decoded < idx_gz.num_blocks,
                "pbmc_1k gz col query blocks_decoded == 1");
    assert_true(rgz_col.header_lines.size() == 3U && rgz_col.records_matched > 0U,
                "pbmc_1k gz col query records");

    std::cout << "PASS pbmc_1k: raw=" << raw.size()
              << " hsc1_raw=" << enc_raw.size()
              << " (vs gzip-9=7695526, zstd-19=5599370)"
              << " orig_gz=" << gz.size()
              << " hsc1_gz=" << enc_gz.size()
              << " blocks=" << idx_raw.num_blocks
              << " col_decoded=" << rcol.blocks_decoded
              << " gene23961_decoded=" << rgene.blocks_decoded
              << " gz_col_decoded=" << rgz_col.blocks_decoded << "\n";
}

void test_synthetic_variants_and_errors() {
    // 1. Ascending rows + CRLF + no trailing newline + negative/zero/huge values + non-canonical lines
    {
        std::string s;
        s += "%%MatrixMarket matrix coordinate integer symmetric\r\n";
        s += "% synthetic test\r\n";
        s += "100  20  7\r\n";
        s += "1 1 5\r\n";
        s += "10 1 0\r\n";
        s += "25 1 -42\r\n";
        s += "300 1 9223372036854775807\r\n";
        s += "2  2\t+7\r\n";
        s += "005 2 -9223372036854775808\r\n";
        s += "99 2 -0";  // no trailing newline + -0
        const Bytes raw = to_bytes(s);
        assert_true(halo::sc::is_sc_candidate(raw), "synthetic ascending CRLF candidate");
        const Bytes enc = halo::sc::encode_sc(raw);
        const Bytes dec = halo::sc::decode_sc(enc);
        assert_sha256_eq(dec, raw, "synthetic ascending CRLF no-nl");

        const auto idx = halo::sc::inspect_sc_index(enc);
        assert_true(idx.subformat == 1U && idx.total_records == 7U, "symmetric subformat");

        halo::bio_common::BioQuerySpec q{};
        q.filter_token = "300";
        const auto qr = halo::sc::query_sc_payload(enc, q);
        assert_true(qr.records_matched == 1U && qr.matched_lines[0] == "300 1 9223372036854775807",
                    "synthetic exact row 300 query");
    }

    // 2. Unordered columns and arbitrary row order + large multi-block synthetic
    {
        std::string s = "%%MatrixMarket matrix coordinate integer general\n1000 500 8\n";
        s += "50 10 1\n";
        s += "10 3 2\n";
        s += "200 3 3\n";
        s += "5 3 4\n";
        s += "999 100 -5\n";
        s += "1 1 0\n";
        s += "1 1 1\n";  // duplicate coord
        s += "800 500 300\n";
        const Bytes raw = to_bytes(s);
        assert_true(halo::sc::is_sc_candidate(raw), "unordered candidate");
        const Bytes enc = halo::sc::encode_sc(raw);
        const Bytes dec = halo::sc::decode_sc(enc);
        assert_sha256_eq(dec, raw, "unordered roundtrip");
    }

    // 3. Empty nnz == 0 matrix
    {
        const Bytes raw = to_bytes("%%MatrixMarket matrix coordinate integer skew-symmetric\n10 10 0\n");
        assert_true(halo::sc::is_sc_candidate(raw), "empty mtx candidate");
        const Bytes enc = halo::sc::encode_sc(raw);
        const Bytes dec = halo::sc::decode_sc(enc);
        assert_sha256_eq(dec, raw, "empty mtx roundtrip");
        const auto idx = halo::sc::inspect_sc_index(enc);
        assert_true(idx.num_blocks == 0U && idx.total_records == 0U && idx.subformat == 2U, "empty mtx index");
    }

    // 4. Multi-member BGZF .mtx.gz replay + row-bucket bitset skip across multiple blocks
    {
        std::string part1 = "%%MatrixMarket matrix coordinate integer general\n40000 300 200000\n";
        std::string part2;
        for (int c = 1; c <= 200; ++c) {
            for (int k = 0; k < 1000; ++k) {
                const int r = (c <= 140) ? (10000 - k * 5) : (39000 - k * 5);
                std::string& dst = (c <= 140) ? part1 : part2;
                dst += std::to_string(r) + " " + std::to_string(c) + " " + std::to_string((k % 3) + 1) + "\n";
            }
        }
        Bytes bgzf = make_bgzf_member(to_bytes(part1));
        const Bytes m2 = make_bgzf_member(to_bytes(part2));
        bgzf.insert(bgzf.end(), m2.begin(), m2.end());

        assert_true(halo::sc::is_sc_candidate(bgzf), "bgzf mtx candidate");
        const Bytes enc = halo::sc::encode_sc(bgzf);
        const Bytes dec = halo::sc::decode_sc(enc);
        assert_sha256_eq(dec, bgzf, "bgzf mtx roundtrip");

        const auto idx = halo::sc::inspect_sc_index(enc);
        assert_true(idx.is_gzip_wrapped && idx.num_blocks >= 2U, "bgzf multi-block index");

        // Query row 39000 -> only block 1 (cols 141..200) has rows in 34005..39000!
        halo::bio_common::BioQuerySpec q{};
        q.key = "row";
        q.pos_start = 38990U;
        q.pos_end = 39000U;
        q.limit = 1000U;
        const auto qr = halo::sc::query_sc_payload(enc, q);
        assert_true(qr.records_matched == 180U && qr.blocks_decoded == 1U,
                    "bgzf row bitset skips block 0");
    }

    // 5. Reject non-MTX and non-integer MatrixMarket
    {
        const std::vector<std::string> bad_inputs = {
            ">seq1\nACGTACGT\n",
            "chr1\t100\t200\tpeak1\n",
            "%%MatrixMarket matrix coordinate real general\n3 3 1\n1 1 1.5\n",
            "%%MatrixMarket matrix array integer general\n2 2\n1\n2\n3\n4\n",
            "%%MatrixMarket matrix coordinate pattern general\n3 3 1\n1 1\n",
            "%%MatrixMarket matrix coordinate integer general\n3 3 1\n1 1 1.25\n",
            "%%MatrixMarket matrix coordinate integer general\n3 3 2\n1 1 1\n",  // truncated
        };
        for (const auto& s : bad_inputs) {
            const Bytes b = to_bytes(s);
            assert_true(!halo::sc::is_sc_candidate(b), "reject non-sc candidate: " + s.substr(0, 32));
            bool threw = false;
            try {
                (void)halo::sc::encode_sc(b);
            } catch (const std::exception&) {
                threw = true;
            }
            assert_true(threw, "encode_sc must throw on invalid input");
        }
    }

    // 6. Reject truncated / corrupt HSC1 payloads cleanly
    {
        const Bytes valid_raw = to_bytes(
            "%%MatrixMarket matrix coordinate integer general\n10 10 2\n5 1 1\n2 1 3\n");
        const Bytes enc = halo::sc::encode_sc(valid_raw);
        for (std::size_t cut : {std::size_t{0}, std::size_t{4}, std::size_t{5}, enc.size() / 2U, enc.size() - 1U}) {
            Bytes trunc(enc.begin(), enc.begin() + static_cast<std::ptrdiff_t>(cut));
            bool threw = false;
            try {
                (void)halo::sc::decode_sc(trunc);
            } catch (const std::exception&) {
                threw = true;
            }
            assert_true(threw, "decode_sc must throw on truncated payload");
        }
        Bytes bad_magic = enc;
        bad_magic[0] = 'X';
        bool threw_magic = false;
        try {
            (void)halo::sc::inspect_sc_index(bad_magic);
        } catch (const std::exception&) {
            threw_magic = true;
        }
        assert_true(threw_magic, "inspect_sc_index must throw on bad magic");

        Bytes trailing = enc;
        trailing.push_back(0U);
        bool threw_trail = false;
        try {
            (void)halo::sc::decode_sc(trailing);
        } catch (const std::exception&) {
            threw_trail = true;
        }
        assert_true(threw_trail, "decode_sc must throw on trailing byte");
    }

    std::cout << "PASS synthetic variants, BGZF replay, non-MTX rejections, and corruption checks\n";
}

}  // namespace

int main() {
    test_hgmm_100();
    test_pbmc_1k();
    test_synthetic_variants_and_errors();
    std::cout << "ALL HSC1 TESTS PASSED\n";
    return 0;
}
