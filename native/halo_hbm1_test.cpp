#include "halo_bam_codec.hpp"
#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

void put_u8(Bytes& out, std::uint8_t v) { out.push_back(v); }
void put_u16le(Bytes& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}
void put_u32le(Bytes& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}

Bytes to_bytes(const std::string& s) { return Bytes(s.begin(), s.end()); }

Bytes make_bgzf_member(const Bytes& raw) {
    Bytes comp = halo::deflate_replay::compress(raw, 6U);
    const std::uint16_t bsize = static_cast<std::uint16_t>(18U + 8U + comp.size() - 1U);
    Bytes gz;
    gz.insert(gz.end(), {0x1FU, 0x8BU, 0x08U, 0x04U, 0U, 0U, 0U, 0U, 0U, 0xFFU});
    put_u16le(gz, 6U);
    gz.insert(gz.end(), {'B', 'C', 2U, 0U});
    put_u16le(gz, bsize);
    gz.insert(gz.end(), comp.begin(), comp.end());
    const std::uint32_t crc = halo::crc32(raw.data(), raw.size());
    const std::uint32_t isz = static_cast<std::uint32_t>(raw.size());
    put_u32le(gz, crc);
    put_u32le(gz, isz);
    return gz;
}

void assert_eq(const Bytes& a, const Bytes& b, const char* label) {
    if (a != b) throw std::runtime_error(std::string("FAIL byte mismatch: ") + label);
}

void test_sam_pileup_and_query() {
    std::string ref = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    while (ref.size() < 4000U) ref += "ACGTATGCTAGCATCGATCG";

    std::string sam;
    sam += "@HD\tVN:1.6\tSO:coordinate\n";
    sam += "@SQ\tSN:chr20\tLN:64444167\n";
    sam += "@RG\tID:RG1\tSM:HG00105\n";
    for (int i = 0; i < 600; ++i) {
        const std::size_t p0 = static_cast<std::size_t>(i * 3);
        std::string seq = ref.substr(p0, 100U);
        if (i % 13 == 0) seq[40] = (seq[40] == 'A') ? 'G' : 'A';  // 1 SNP/error
        std::string qual(100U, 'I');
        sam += "ERR016155." + std::to_string(100000 + i) + "\t99\tchr20\t" +
               std::to_string(10000 + p0) + "\t60\t100M\t=\t" +
               std::to_string(10200 + p0) + "\t300\t" + seq + "\t" + qual +
               "\tRG:Z:RG1\tNM:i:" + std::to_string(i % 13 == 0 ? 1 : 0) + "\tMD:Z:100\n";
    }
    const Bytes raw = to_bytes(sam);
    if (!halo::bam::is_bam_candidate(raw)) throw std::runtime_error("SAM not detected");
    halo::bam::EncodeStats st{};
    const Bytes enc = halo::bam::encode_payload_with_stats(raw, &st);
    const Bytes dec = halo::bam::decode_payload(enc);
    assert_eq(dec, raw, "SAM roundtrip");
    if (enc.size() * 20U >= raw.size()) {
        throw std::runtime_error("SAM pileup compression weaker than expected: " + std::to_string(enc.size()));
    }

    const auto idx = halo::bam::inspect_bam_index(enc);
    if (!idx.indexed || idx.total_reads != 600U) throw std::runtime_error("SAM index invalid");
    halo::bam::BamQuery q;
    q.chrom = "20";  // test chr20 <-> 20 alias
    q.pos_start = 10500ULL;
    q.pos_end = 10520ULL;
    q.include_header = true;
    const auto qr = halo::bam::query_bam_payload(enc, q);
    if (qr.reads_matched == 0U || qr.header_lines.size() != 3U) {
        throw std::runtime_error("SAM region query mismatch");
    }
    std::cout << "ok HBM1 SAM pileup + indexed query: raw=" << raw.size()
              << " enc=" << enc.size() << " (ratio=" << (raw.size() / enc.size())
              << "x, seq=" << st.seq_bytes << " B, aux=" << st.aux_bytes << " B)\n";
}

void test_bam_bgzf_roundtrip_and_query() {
    // Construct authentic binary BAM\x01 + multi-block BGZF!
    Bytes bam;
    bam.insert(bam.end(), {'B', 'A', 'M', 1U});
    const std::string hdr = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr20\tLN:64444167\n";
    put_u32le(bam, static_cast<std::uint32_t>(hdr.size()));
    bam.insert(bam.end(), hdr.begin(), hdr.end());
    put_u32le(bam, 1U);  // n_ref
    const std::string rname = "chr20";
    put_u32le(bam, static_cast<std::uint32_t>(rname.size() + 1U));
    bam.insert(bam.end(), rname.begin(), rname.end());
    put_u8(bam, 0U);
    put_u32le(bam, 64444167U);

    // 400 overlapping coordinate-sorted binary BAM records (odd length 101 bp to test odd nibble padding!)
    static constexpr std::uint8_t kCode[4] = {1U, 2U, 4U, 8U};
    for (int i = 0; i < 400; ++i) {
        const std::int32_t pos = 50000 + i * 2;
        const std::string qn = "ILLUMINA:1:FC1:1:1101:" + std::to_string(1000 + i);
        const std::int32_t l_seq = 101;
        const std::uint32_t cigar = (static_cast<std::uint32_t>(l_seq) << 4U) | 0U;  // 101M
        Bytes aux;
        // RG:Z:RG1\0 + NM:C:0
        aux.insert(aux.end(), {'R', 'G', 'Z', 'R', 'G', '1', 0U});
        aux.insert(aux.end(), {'N', 'M', 'C', static_cast<std::uint8_t>(i % 10 == 0 ? 1U : 0U)});

        const std::size_t seq_bytes = static_cast<std::size_t>((l_seq + 1) / 2);
        const std::uint32_t bsz = static_cast<std::uint32_t>(32U + (qn.size() + 1U) + 4U + seq_bytes + l_seq + aux.size());
        put_u32le(bam, bsz);
        put_u32le(bam, 0U);  // refID
        put_u32le(bam, static_cast<std::uint32_t>(pos));
        put_u8(bam, static_cast<std::uint8_t>(qn.size() + 1U));
        put_u8(bam, 60U);    // mapq
        put_u16le(bam, 4684U);  // bin
        put_u16le(bam, 1U);  // n_cigar
        put_u16le(bam, 99U); // flag
        put_u32le(bam, static_cast<std::uint32_t>(l_seq));
        put_u32le(bam, 0U);
        put_u32le(bam, static_cast<std::uint32_t>(pos + 200));
        put_u32le(bam, 301U);
        bam.insert(bam.end(), qn.begin(), qn.end());
        put_u8(bam, 0U);
        put_u32le(bam, cigar);
        for (int b = 0; b < l_seq; b += 2) {
            const std::uint8_t hi = kCode[(pos + b) & 3];
            const std::uint8_t lo = (b + 1 < l_seq) ? kCode[(pos + b + 1) & 3] : 0U;
            put_u8(bam, static_cast<std::uint8_t>((hi << 4U) | lo));
        }
        for (int b = 0; b < l_seq; ++b) put_u8(bam, 37U);  // Phred 37 ('F')
        bam.insert(bam.end(), aux.begin(), aux.end());
    }

    // Wrap into multi-block BGZF + 28-byte EOF block
    const std::size_t mid = bam.size() / 2U;
    Bytes bgzf = make_bgzf_member(Bytes(bam.begin(), bam.begin() + static_cast<std::ptrdiff_t>(mid)));
    const Bytes b2 = make_bgzf_member(Bytes(bam.begin() + static_cast<std::ptrdiff_t>(mid), bam.end()));
    const Bytes eof = make_bgzf_member(Bytes{});
    bgzf.insert(bgzf.end(), b2.begin(), b2.end());
    bgzf.insert(bgzf.end(), eof.begin(), eof.end());

    if (!halo::bam::is_gzip_bam_candidate(bgzf)) throw std::runtime_error("BGZF BAM not detected");
    halo::bam::EncodeStats st{};
    const Bytes enc = halo::bam::encode_payload_with_stats(bgzf, &st);
    const Bytes dec = halo::bam::decode_payload(enc);
    assert_eq(dec, bgzf, "BGZF BAM byte-exact replay");

    // Zero-decode index + binary BAM -> SAM region query!
    const auto idx = halo::bam::inspect_bam_index(enc);
    if (!idx.indexed || !idx.is_bam || !idx.is_gzip_wrapped || idx.total_reads != 400U) {
        throw std::runtime_error("BGZF BAM index invalid");
    }
    halo::bam::BamQuery q;
    q.chrom = "20";
    q.pos_start = 50200ULL;
    q.pos_end = 50210ULL;
    q.include_header = true;
    const auto qr = halo::bam::query_bam_payload(enc, q);
    if (qr.reads_matched == 0U || qr.header_lines.size() != 2U || qr.matched_lines[0].find("101M") == std::string::npos) {
        throw std::runtime_error("BGZF BAM->SAM region query failed");
    }
    std::cout << "ok HBM1 BGZF BAM byte-exact replay + BAM->SAM query: bgzf=" << bgzf.size()
              << " -> HBM1=" << enc.size() << " B (replay=" << st.gzip_replay_bytes << " B)\n";
}

void test_reject_non_sam_and_hostile() {
    const Bytes fq = to_bytes("@read1\nACGTACGT\n+\nIIIIIIII\n");
    if (halo::bam::is_bam_candidate(fq)) throw std::runtime_error("FASTQ falsely detected as SAM");
    const Bytes vcf = to_bytes("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t100\t.\tA\tG\t.\tPASS\t.\n");
    if (halo::bam::is_bam_candidate(vcf)) throw std::runtime_error("VCF falsely detected as SAM");

    const std::vector<Bytes> bad = {
        {},
        to_bytes("HBM1"),
        to_bytes("HBM1\x09"),
        to_bytes("HBM1\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"),
        to_bytes("HBM1\x02\x20\x01\x05"),
        to_bytes("HBM1\x03\x20\x05\x05"),
    };
    for (const auto& b : bad) {
        bool threw = false;
        try { (void)halo::bam::decode_payload(b); }
        catch (const std::exception&) { threw = true; }
        if (!threw) throw std::runtime_error("hostile HBM1 payload accepted");
    }
    std::cout << "ok HBM1 non-SAM rejection + hostile/fuzzed input rejection\n";
}

}  // namespace

int main() {
    test_sam_pileup_and_query();
    test_bam_bgzf_roundtrip_and_query();
    test_reject_non_sam_and_hostile();
    std::cout << "halo_hbm1_test: ALL PASSED\n";
    return 0;
}
