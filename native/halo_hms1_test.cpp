#include "halo_msa_codec.hpp"

#include "halo_checksum.hpp"
#include "halo_crypto.hpp"
#include "halo_deflate_replay.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

Bytes read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("tellg failed: " + path);
    f.seekg(0, std::ios::beg);
    Bytes buf(static_cast<std::size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("read failed: " + path);
    }
    return buf;
}

Bytes to_bytes(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

std::string hex_sha256(const Bytes& data) {
    const auto d = halo::crypto::sha256(data);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64U);
    for (std::uint8_t b : d) {
        out.push_back(kHex[b >> 4U]);
        out.push_back(kHex[b & 0x0FU]);
    }
    return out;
}

void put_u32le(Bytes& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
    }
}

Bytes make_gzip(const Bytes& raw) {
    const Bytes comp = halo::deflate_replay::compress(raw, 6U);
    Bytes gz = {0x1FU, 0x8BU, 0x08U, 0x00U, 0U, 0U, 0U, 0U, 0U, 0x03U};
    gz.insert(gz.end(), comp.begin(), comp.end());
    put_u32le(gz, halo::crc32(raw.data(), raw.size()));
    put_u32le(gz, static_cast<std::uint32_t>(raw.size() & 0xFFFFFFFFULL));
    return gz;
}

void assert_sha256_eq(const Bytes& a, const Bytes& b, const char* label) {
    const auto ha = hex_sha256(a);
    const auto hb = hex_sha256(b);
    if (ha != hb || a != b) {
        throw std::runtime_error(std::string("FAIL byte/SHA-256 mismatch on ") + label +
                                 ": dec=" + ha + " raw=" + hb);
    }
}

struct FixtureCase {
    const char* name;
    const char* path;
    std::uint8_t expected_subformat;
    bool expected_gzip;
    std::size_t gzip9_bytes;
    std::size_t zstd19_bytes;
};

void test_real_fixtures() {
    const std::string base = "/home/dell/scratch/bio_ai_fixtures/";
    const FixtureCase cases[] = {
        {"openfold_6KWC_1_bfd_uniref_hits.a3m", "openfold_6KWC_1_bfd_uniref_hits.a3m", 1U, false, 149456U, 125852U},
        {"protenix_7st3_pairing.a3m", "protenix_7st3_pairing.a3m", 1U, false, 1089067U, 672719U},
        {"openfold_6KWC_1_uniref90_hits.sto", "openfold_6KWC_1_uniref90_hits.sto", 2U, false, 468284U, 272498U},
        {"PF00397_full.sto.gz", "PF00397_full.sto.gz", 2U, true, 2710218U, 1192316U},
    };

    for (const auto& fc : cases) {
        const Bytes raw = read_file_bytes(base + fc.path);
        if (!halo::msa::is_msa_candidate(raw)) {
            throw std::runtime_error(std::string("is_msa_candidate returned false: ") + fc.name);
        }
        const std::size_t pref_len = std::min<std::size_t>(raw.size(), 65536U);
        if (!halo::msa::is_msa_stream(std::span<const std::uint8_t>(raw.data(), pref_len))) {
            throw std::runtime_error(std::string("is_msa_stream returned false: ") + fc.name);
        }

        halo::msa::EncodeStats st{};
        const Bytes enc = halo::msa::encode_msa(raw, &st);
        const Bytes dec = halo::msa::decode_msa(enc);
        assert_sha256_eq(dec, raw, fc.name);

        if (st.subformat != fc.expected_subformat || st.is_gzip != fc.expected_gzip) {
            throw std::runtime_error(std::string("unexpected stats subformat/gzip for ") + fc.name);
        }
        if (enc.size() >= fc.gzip9_bytes || enc.size() >= fc.zstd19_bytes) {
            throw std::runtime_error(std::string("HMS1 did not beat gzip -9 and zstd -19 on ") + fc.name +
                                     ": hms1=" + std::to_string(enc.size()) +
                                     " gzip9=" + std::to_string(fc.gzip9_bytes) +
                                     " zstd19=" + std::to_string(fc.zstd19_bytes));
        }

        const auto idx = halo::msa::inspect_msa_index(enc);
        if (!idx.indexed || idx.subformat != fc.expected_subformat ||
            idx.is_gzip_wrapped != fc.expected_gzip || idx.num_blocks < 2U) {
            throw std::runtime_error(std::string("inspect_msa_index invalid for ") + fc.name);
        }

        halo::bio_common::BioQuerySpec q{};
        q.key = "seq";
        q.pos_start = 1U;
        q.pos_end = 100U;
        q.limit = 100U;
        q.include_header = true;
        const auto qr = halo::msa::query_msa_payload(enc, q);
        if (qr.blocks_decoded == 0U || qr.blocks_decoded >= idx.num_blocks) {
            throw std::runtime_error(std::string("query did not skip non-overlapping blocks on ") + fc.name +
                                     " decoded=" + std::to_string(qr.blocks_decoded) +
                                     "/" + std::to_string(idx.num_blocks));
        }
        if (qr.records_matched == 0U || qr.matched_lines.empty()) {
            throw std::runtime_error(std::string("query matched 0 records on ") + fc.name);
        }

        std::cout << "ok " << fc.name
                  << " raw=" << raw.size()
                  << " hms1=" << enc.size()
                  << " (vs gzip9=" << fc.gzip9_bytes << ", zstd19=" << fc.zstd19_bytes << ")"
                  << " seqs=" << st.num_seqs
                  << " width=" << st.align_width
                  << " blocks_decoded=" << qr.blocks_decoded << "/" << idx.num_blocks
                  << " sha256=" << hex_sha256(dec).substr(0, 16) << "...\n";
    }

    // Also test inflated PF00397_full.sto directly (mode=0)!
    const Bytes pf_gz = read_file_bytes(base + "PF00397_full.sto.gz");
    const auto parsed_gz = halo::bio_common::GzipReplayEnvelope::analyze_all(pf_gz);
    const Bytes& pf_sto = parsed_gz.inflated;
    if (!halo::msa::is_msa_candidate(pf_sto)) {
        throw std::runtime_error("inflated PF00397_full.sto not detected");
    }
    halo::msa::EncodeStats pf_st{};
    const Bytes pf_enc = halo::msa::encode_msa(pf_sto, &pf_st);
    const Bytes pf_dec = halo::msa::decode_msa(pf_enc);
    assert_sha256_eq(pf_dec, pf_sto, "PF00397_full.sto (inflated)");
    if (pf_enc.size() >= 2710218U || pf_enc.size() >= 1192316U) {
        throw std::runtime_error("HMS1 did not beat gzip -9 and zstd -19 on inflated PF00397_full.sto");
    }
    halo::bio_common::BioQuerySpec q_tok{};
    q_tok.key = "seq";
    q_tok.pos_start = 1U;
    q_tok.pos_end = 500U;
    q_tok.filter_token = "A0A";
    q_tok.limit = 10U;
    q_tok.include_header = true;
    const auto qr_tok = halo::msa::query_msa_payload(pf_enc, q_tok);
    if (qr_tok.blocks_decoded != 1U || qr_tok.records_matched != 10U || qr_tok.header_lines.empty()) {
        throw std::runtime_error("filter_token / include_header query failed on PF00397_full.sto");
    }
    std::cout << "ok PF00397_full.sto (inflated) raw=" << pf_sto.size()
              << " hms1=" << pf_enc.size()
              << " (vs gzip9=2710218, zstd19=1192316)"
              << " blocks_decoded=" << qr_tok.blocks_decoded << "/" << qr_tok.index.num_blocks
              << " sha256=" << hex_sha256(pf_dec).substr(0, 16) << "...\n";
}

void test_synthetic_edge_cases() {
    // 1. Plain unaligned DNA FASTA MUST be rejected (even with >= 4 equal-length sequences!)
    const Bytes plain_fasta = to_bytes(
        ">read1\nACGTACGTACGTACGTACGTACGT\n"
        ">read2\nTGCATGCATGCATGCATGCATGCA\n"
        ">read3\nAAAACCCCGGGGTTTTAAAACCCC\n"
        ">read4\nGGGGTTTTAAAACCCCGGGGTTTT\n");
    if (halo::msa::is_msa_candidate(plain_fasta) || halo::msa::is_msa_stream(plain_fasta)) {
        throw std::runtime_error("plain unaligned DNA FASTA falsely detected as MSA");
    }
    const Bytes plain_fasta_gz = make_gzip(plain_fasta);
    if (halo::msa::is_msa_candidate(plain_fasta_gz) || halo::msa::is_msa_stream(plain_fasta_gz)) {
        throw std::runtime_error("gzipped plain unaligned DNA FASTA falsely detected as MSA");
    }

    // 2. Plain FASTQ, VCF, random bytes rejected
    if (halo::msa::is_msa_candidate(to_bytes("@r1\nACGT\n+\nIIII\n"))) {
        throw std::runtime_error("FASTQ falsely detected as MSA");
    }
    if (halo::msa::is_msa_candidate(to_bytes("##fileformat=VCFv4.2\n"))) {
        throw std::runtime_error("VCF falsely detected as MSA");
    }

    // 3. Synthetic A3M with leading # comments, CRLF, wrapped multiline seqs,
    //    insertions before pos 0, mid, and after pos L-1, missing trailing newline, and trailing blanks
    const Bytes tricky_a3m = to_bytes(
        "#16\t1\r\n"
        ">q1\r\n"
        "abACDEFGHIKLMNPQRS\r\n"
        "tvw\r\n"
        ">s2 \r\n"
        "ACDEFGHIKL\r\n"
        "mnMNPQRS\r\n"
        ">s3\r\n"
        "--DEFGHIKLMNPQRS\r\n"
        ">s4\r\n"
        "ACDEFGHIKLMNPQ--\r\n"
        ">s5\r\n"
        "ACDEFGxyzHIKLMNPQRS");  // no trailing newline!
    if (!halo::msa::is_msa_candidate(tricky_a3m)) {
        throw std::runtime_error("tricky A3M not detected");
    }
    const Bytes ta_enc = halo::msa::encode_msa(tricky_a3m);
    const Bytes ta_dec = halo::msa::decode_msa(ta_enc);
    assert_sha256_eq(ta_dec, tricky_a3m, "tricky A3M");

    // 4. Gzipped tricky A3M (.a3m.gz replay!)
    const Bytes ta_gz = make_gzip(tricky_a3m);
    if (!halo::msa::is_msa_candidate(ta_gz)) {
        throw std::runtime_error("gzipped tricky A3M not detected");
    }
    const Bytes tagz_enc = halo::msa::encode_msa(ta_gz);
    const Bytes tagz_dec = halo::msa::decode_msa(tagz_enc);
    assert_sha256_eq(tagz_dec, ta_gz, "tricky A3M .gz replay");

    // Query with 1-100 style key (without "seq:") and filter_token
    halo::bio_common::BioQuerySpec q_tricky{};
    q_tricky.key = "2-4";
    q_tricky.filter_token = "s3";
    q_tricky.include_header = true;
    const auto qr_t = halo::msa::query_msa_payload(tagz_enc, q_tricky);
    if (qr_t.records_matched != 1U || qr_t.header_lines.size() != 1U || qr_t.matched_lines[0] != ">s3") {
        throw std::runtime_error("tricky A3M query failed");
    }

    // 5. Tricky Stockholm with CRLF, #=GR, tabs, missing final newline
    const Bytes tricky_sto = to_bytes(
        "# STOCKHOLM 1.0\r\n"
        "#=GF ID TEST\r\n"
        "#=GS s1   AC P12345.1\r\n"
        "s1\t\tACDEFGHIKLMNPQRS\r\n"
        "s2        --DEFGHIKLMNPQRS\r\n"
        "#=GR s1   SS HHHHHEEEEEHHHHHH\r\n"
        "#=GC RF   xxxxxxxxxxxxxxxx\r\n"
        "//");
    if (!halo::msa::is_msa_candidate(tricky_sto)) {
        throw std::runtime_error("tricky STO not detected");
    }
    const Bytes ts_enc = halo::msa::encode_msa(tricky_sto);
    const Bytes ts_dec = halo::msa::decode_msa(ts_enc);
    assert_sha256_eq(ts_dec, tricky_sto, "tricky STO");

    // 6. Truncated/hostile payload rejection
    const std::vector<Bytes> bad = {
        {},
        to_bytes("HMS1"),
        to_bytes("HMS1\x00"),
        to_bytes("HMS1\x05\x01\x00"),
        to_bytes("HMS1\x00\x09\x10\x04\x10"),
        to_bytes("HMS1\x00\x01\xff\xff\xff\xff\xff\xff\xff\xff\x01"),
        Bytes(ta_enc.begin(), ta_enc.end() - 1),
    };
    for (const auto& b : bad) {
        bool threw = false;
        try {
            (void)halo::msa::decode_msa(b);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error("hostile/truncated HMS1 payload was not rejected");
    }

    // 7. Truncated Stockholm (missing //) must not be candidate
    const Bytes trunc_sto = to_bytes("# STOCKHOLM 1.0\ns1   ACDEFGHIKLMNPQRS\n");
    if (halo::msa::is_msa_candidate(trunc_sto)) {
        throw std::runtime_error("truncated Stockholm falsely accepted by is_msa_candidate");
    }

    std::cout << "ok synthetic edge cases + non-MSA rejection + hostile payload rejection\n";
}

}  // namespace

int main() {
    test_real_fixtures();
    test_synthetic_edge_cases();
    std::cout << "ALL HMS1 TESTS PASSED\n";
    return 0;
}
