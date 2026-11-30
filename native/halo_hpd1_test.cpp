#include "halo_pdb_codec.hpp"

#include "halo_crypto.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using halo::bio_common::BioIndexSummary;
using halo::bio_common::BioQueryResult;
using halo::bio_common::BioQuerySpec;
using halo::bio_common::Bytes;
using halo::bio_common::View;

Bytes read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("failed to open: " + path);
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) throw std::runtime_error("tellg failed: " + path);
    Bytes buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("read failed: " + path);
    }
    return buf;
}

std::string hex_sha256(View data) {
    const auto d = halo::crypto::sha256(data);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = kHex[(d[i] >> 4) & 0x0F];
        out[2 * i + 1] = kHex[d[i] & 0x0F];
    }
    return out;
}

std::size_t measure_cmd_stdout_size(const std::string& cmd) {
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) throw std::runtime_error("popen failed: " + cmd);
    std::size_t val = 0;
    if (std::fscanf(fp, "%zu", &val) != 1) {
        pclose(fp);
        throw std::runtime_error("failed to read size from: " + cmd);
    }
    pclose(fp);
    return val;
}

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond "\n"; \
            std::exit(1); \
        } \
    } while (0)

template <typename Fn>
void expect_throws(Fn&& fn, const char* label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "EXPECTED THROW FAILED: " << label << "\n";
        std::exit(1);
    }
}

void test_fixtures() {
    struct FixtureSpec {
        const char* name;
        std::uint8_t expect_sub;
        bool expect_gz;
    };
    static constexpr FixtureSpec kFixtures[] = {
        {"1a3n.cif", 1, false},
        {"6lu7.cif", 1, false},
        {"6lu7.pdb", 2, false},
        {"7b3b.cif", 1, false},
        {"7b3b.cif.gz", 1, true},
        {"AF-P04637-F1-model_v6.cif", 1, false},
        {"AF-P04637-F1-model_v6.cif.gz", 1, true},
        {"AF-P04637-F1-model_v6.pdb", 2, false},
        {"AF-P38398-F1-model_v6.cif", 1, false},
    };

    const std::string dir = "/home/dell/scratch/bio_ai_fixtures/";
    std::cout << "Fixture                        Raw       HPD1    gzip-9   zstd-19   Atoms  SHA256\n";
    std::cout << "----------------------------------------------------------------------------------\n";

    for (const auto& fx : kFixtures) {
        const std::string path = dir + fx.name;
        const Bytes raw = read_file_bytes(path);

        CHECK(halo::pdb::is_pdb_candidate(raw));
        const std::size_t pref_len = std::min<std::size_t>(raw.size(), fx.expect_gz ? raw.size() : 4096U);
        CHECK(halo::pdb::is_pdb_stream(View(raw).subspan(0, pref_len)));

        halo::pdb::EncodeStats stats{};
        const Bytes enc = halo::pdb::encode_pdb(raw, &stats);
        CHECK(stats.raw_bytes == raw.size());
        CHECK(stats.encoded_bytes == enc.size());
        CHECK(stats.subformat == fx.expect_sub);
        CHECK(stats.is_gzip == fx.expect_gz);
        CHECK(stats.atom_count > 0U);
        CHECK(enc.size() >= 5U && std::memcmp(enc.data(), "HPD1", 4U) == 0);

        const Bytes dec = halo::pdb::decode_pdb(enc);
        CHECK(dec.size() == raw.size());
        const std::string h_raw = hex_sha256(raw);
        const std::string h_dec = hex_sha256(dec);
        CHECK(h_raw == h_dec);
        CHECK(dec == raw);

        const BioIndexSummary idx = halo::pdb::inspect_pdb_index(enc);
        CHECK(idx.indexed);
        CHECK(idx.is_gzip_wrapped == fx.expect_gz);
        CHECK(idx.subformat == fx.expect_sub);
        CHECK(idx.compressed_bytes == enc.size());
        CHECK(idx.total_records == stats.atom_count);
        CHECK(idx.num_blocks >= 1U);
        if (!fx.expect_gz) {
            CHECK(idx.raw_bytes == raw.size());
        } else {
            CHECK(idx.raw_bytes > raw.size());
        }

        const std::size_t gz9 = measure_cmd_stdout_size("gzip -9 -c '" + path + "' | wc -c");
        const std::size_t zs19 = measure_cmd_stdout_size("zstd -19 -q -c '" + path + "' | wc -c");
        CHECK(enc.size() < gz9);
        CHECK(enc.size() < zs19);

        std::printf("%-28s %7zu  %7zu   %7zu   %7zu  %6llu  OK(%s)\n",
                    fx.name, raw.size(), enc.size(), gz9, zs19,
                    static_cast<unsigned long long>(stats.atom_count),
                    h_dec.substr(0, 12).c_str());
        std::fflush(stdout);
    }
}

void test_queries() {
    const std::string dir = "/home/dell/scratch/bio_ai_fixtures/";

    // 1. Multi-block mmCIF query on AF-P38398-F1-model_v6.cif (14,550 atoms -> 4 blocks)
    {
        const Bytes raw = read_file_bytes(dir + "AF-P38398-F1-model_v6.cif");
        const Bytes enc = halo::pdb::encode_pdb(raw);

        BioQuerySpec q_info;
        q_info.info_only = true;
        const BioQueryResult r_info = halo::pdb::query_pdb_payload(enc, q_info);
        CHECK(r_info.index.num_blocks == 4U);
        CHECK(r_info.blocks_decoded == 0U);
        CHECK(r_info.matched_lines.empty());

        BioQuerySpec q_reg;
        q_reg.key = "A";
        q_reg.pos_start = 100;
        q_reg.pos_end = 150;
        q_reg.limit = 1000;
        const BioQueryResult r_reg = halo::pdb::query_pdb_payload(enc, q_reg);
        CHECK(r_reg.blocks_decoded == 1U);
        CHECK(r_reg.blocks_decoded < r_reg.index.num_blocks);
        CHECK(r_reg.records_matched > 0U);
        CHECK(!r_reg.truncated);
        for (const auto& line : r_reg.matched_lines) {
            CHECK(line.find(" A ") != std::string::npos);
        }

        BioQuerySpec q_late;
        q_late.key = "A";
        q_late.pos_start = 1700;
        q_late.pos_end = 1750;
        q_late.limit = 1000;
        const BioQueryResult r_late = halo::pdb::query_pdb_payload(enc, q_late);
        CHECK(r_late.blocks_decoded == 1U);
        CHECK(r_late.blocks_decoded < r_late.index.num_blocks);
        CHECK(r_late.records_matched > 0U);

        BioQuerySpec q_tok;
        q_tok.filter_token = "TRP";
        q_tok.include_header = true;
        q_tok.limit = 15;
        const BioQueryResult r_tok = halo::pdb::query_pdb_payload(enc, q_tok);
        CHECK(!r_tok.header_lines.empty());
        CHECK(r_tok.matched_lines.size() == 15U);
        CHECK(r_tok.truncated);
        for (const auto& line : r_tok.matched_lines) {
            CHECK(line.find("TRP") != std::string::npos);
        }
    }

    // 2. Gzip-wrapped mmCIF query on 7b3b.cif.gz
    {
        const Bytes raw = read_file_bytes(dir + "7b3b.cif.gz");
        const Bytes enc = halo::pdb::encode_pdb(raw);
        BioQuerySpec q;
        q.key = "A";
        q.pos_start = 34;
        q.pos_end = 40;
        q.limit = 500;
        const BioQueryResult res = halo::pdb::query_pdb_payload(enc, q);
        CHECK(res.index.is_gzip_wrapped);
        CHECK(res.blocks_decoded == 1U);
        CHECK(res.blocks_decoded < res.index.num_blocks);
        CHECK(res.records_matched > 0U);
    }

    // 3. PDB query on 6lu7.pdb
    {
        const Bytes raw = read_file_bytes(dir + "6lu7.pdb");
        const Bytes enc = halo::pdb::encode_pdb(raw);
        BioQuerySpec q;
        q.key = "A";
        q.pos_start = 1;
        q.pos_end = 3;
        q.include_header = true;
        q.limit = 500;
        const BioQueryResult res = halo::pdb::query_pdb_payload(enc, q);
        CHECK(res.index.subformat == 2U);
        CHECK(!res.header_lines.empty());
        CHECK(res.blocks_decoded == 1U);
        CHECK(res.records_matched > 0U);
    }
}

void test_rejections_and_edge_cases() {
    // 1. Non-PDB / non-mmCIF rejections
    CHECK(!halo::pdb::is_pdb_candidate({}));
    CHECK(!halo::pdb::is_pdb_stream({}));

    const std::string non_pdb_str = "hello world\nnot a protein\n";
    const Bytes non_pdb(non_pdb_str.begin(), non_pdb_str.end());
    CHECK(!halo::pdb::is_pdb_candidate(non_pdb));
    expect_throws([&]() { (void)halo::pdb::encode_pdb(non_pdb); }, "non_pdb encode");

    for (const char* other : {
             "/home/dell/scratch/bio_ai_fixtures/hgmm_100_hg19_matrix.mtx",
             "/home/dell/scratch/bio_ai_fixtures/openfold_6KWC_1_bfd_uniref_hits.a3m",
             "/home/dell/scratch/bio_ai_fixtures/openfold_6KWC_1_uniref90_hits.sto",
         }) {
        const Bytes b = read_file_bytes(other);
        CHECK(!halo::pdb::is_pdb_candidate(b));
        CHECK(!halo::pdb::is_pdb_stream(View(b).subspan(0, std::min<std::size_t>(b.size(), 4096U))));
    }

    // 2. Corrupt / truncated payload rejections
    const Bytes cif_raw = read_file_bytes("/home/dell/scratch/bio_ai_fixtures/6lu7.cif");
    const Bytes cif_enc = halo::pdb::encode_pdb(cif_raw);

    const std::size_t cuts[] = {0U, 3U, 4U, 5U, 12U, cif_enc.size() / 2U, cif_enc.size() - 1U};
    for (std::size_t cut : cuts) {
        Bytes trunc(cif_enc.begin(), cif_enc.begin() + static_cast<std::ptrdiff_t>(cut));
        expect_throws([&]() { (void)halo::pdb::decode_pdb(trunc); }, "trunc decode");
        expect_throws([&]() { (void)halo::pdb::inspect_pdb_index(trunc); }, "trunc inspect");
    }

    {
        Bytes bad_magic = cif_enc;
        bad_magic[0] = 'X';
        expect_throws([&]() { (void)halo::pdb::decode_pdb(bad_magic); }, "bad magic");
        expect_throws([&]() { (void)halo::pdb::inspect_pdb_index(bad_magic); }, "bad magic inspect");
    }
    {
        Bytes bad_mode = cif_enc;
        bad_mode[4] = 9;
        expect_throws([&]() { (void)halo::pdb::decode_pdb(bad_mode); }, "bad mode");
    }
    {
        Bytes trailing = cif_enc;
        trailing.push_back(0);
        expect_throws([&]() { (void)halo::pdb::decode_pdb(trailing); }, "trailing byte");
    }

    // 3. Synthetic tricky mmCIF (CRLF, tabs, quoted tokens, extra col, -0.000, no final LF)
    {
        const std::string weird_cif =
            "data_TEST\r\n"
            "loop_\r\n"
            "_atom_site.group_PDB\r\n"
            "_atom_site.id\r\n"
            "_atom_site.label_atom_id\r\n"
            "_atom_site.label_asym_id\r\n"
            "_atom_site.label_seq_id\r\n"
            "_atom_site.Cartn_x\r\n"
            "_atom_site.Cartn_y\r\n"
            "_atom_site.Cartn_z\r\n"
            "_atom_site.B_iso_or_equiv\r\n"
            "_atom_site.custom_note\r\n"
            "ATOM 1 \"O5'\" A 1 -0.000 1.23 12.345 45.67 'alpha beta'\r\n"
            "ATOM\t2\tCA\tA\t1\t1.000\t2.000\t3.000\t?\tnone";
        const Bytes raw(weird_cif.begin(), weird_cif.end());
        CHECK(halo::pdb::is_pdb_candidate(raw));
        const Bytes enc = halo::pdb::encode_pdb(raw);
        const Bytes dec = halo::pdb::decode_pdb(enc);
        CHECK(dec == raw);
    }

    // 4. Synthetic tricky PDB (CRLF, unusual spacing, no final LF, interleaved TER)
    {
        const std::string weird_pdb =
            "HEADER    TEST                                    01-JAN-26   TEST              \r\n"
            "ATOM      1  N   MET A   1      10.000  20.000  30.000  1.00 50.00           N  \r\n"
            "TER       2      MET A   1                                                      \r\n"
            "HETATM    3  O   HOH B   1      -0.000   1.5     2.250  1.00 12.34           O  ";
        const Bytes raw(weird_pdb.begin(), weird_pdb.end());
        CHECK(halo::pdb::is_pdb_candidate(raw));
        const Bytes enc = halo::pdb::encode_pdb(raw);
        const Bytes dec = halo::pdb::decode_pdb(enc);
        CHECK(dec == raw);
    }

    // 5. Header-only mmCIF (0 atom rows)
    {
        const std::string hdr_only = "data_EMPTY\n_entry.id EMPTY\n";
        const Bytes raw(hdr_only.begin(), hdr_only.end());
        CHECK(halo::pdb::is_pdb_candidate(raw));
        const Bytes enc = halo::pdb::encode_pdb(raw);
        const Bytes dec = halo::pdb::decode_pdb(enc);
        CHECK(dec == raw);
    }
}

}  // namespace

int main() {
    test_fixtures();
    test_queries();
    test_rejections_and_edge_cases();
    std::cout << "\nALL HPD1 TESTS PASSED!\n";
    return 0;
}
