#include "halo_bed_codec.hpp"
#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

Bytes to_bytes(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

Bytes make_gzip_member(const Bytes& raw) {
    Bytes comp = halo::deflate_replay::compress(raw, 6U);
    Bytes gz;
    gz.insert(gz.end(), {0x1FU, 0x8BU, 0x08U, 0x00U, 0U, 0U, 0U, 0U, 0U, 0x03U});
    gz.insert(gz.end(), comp.begin(), comp.end());
    const std::uint32_t crc = halo::crc32(raw.data(), raw.size());
    const std::uint32_t isz = static_cast<std::uint32_t>(raw.size());
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((crc >> (8 * i)) & 0xFFU));
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((isz >> (8 * i)) & 0xFFU));
    return gz;
}

void assert_eq(const Bytes& a, const Bytes& b, const char* label) {
    if (a != b) {
        throw std::runtime_error(std::string("FAIL byte mismatch: ") + label);
    }
}

void test_gtf_carryover_and_query() {
    std::string gtf;
    gtf += "##description: evidence-based annotation of the human genome (GRCh38), version 47\n";
    gtf += "##provider: GENCODE\n";
    for (int g = 0; g < 60; ++g) {
        const std::string chrom = (g < 30) ? "chr1" : "chr22";
        const std::uint64_t gstart = 10000ULL + static_cast<std::uint64_t>(g % 30) * 50000ULL;
        const std::uint64_t gend = gstart + 25000ULL;
        const std::string gid = "\"ENSG00000" + std::to_string(100000 + g) + ".1\"";
        const std::string gname = "\"GENE" + std::to_string(g) + "\"";
        const char strand = (g % 2 == 0) ? '+' : '-';
        gtf += chrom + "\tHAVANA\tgene\t" + std::to_string(gstart) + "\t" + std::to_string(gend) +
               "\t.\t" + strand + "\t.\tgene_id " + gid + "; gene_type \"protein_coding\"; gene_name " + gname + "; level 2;\n";
        for (int e = 1; e <= 12; ++e) {
            const std::uint64_t est = gstart + static_cast<std::uint64_t>(e - 1) * 1800ULL;
            const std::uint64_t een = est + 250ULL;
            gtf += chrom + "\tHAVANA\texon\t" + std::to_string(est) + "\t" + std::to_string(een) +
                   "\t.\t" + strand + "\t.\tgene_id " + gid + "; transcript_id \"ENST00000" +
                   std::to_string(200000 + g) + ".1\"; gene_type \"protein_coding\"; gene_name " + gname +
                   "; exon_number " + std::to_string(e) + "; level 2; tag \"basic\";\n";
        }
    }
    const Bytes raw = to_bytes(gtf);
    if (!halo::bed::is_bed_candidate(raw)) throw std::runtime_error("GTF not detected");
    halo::bed::EncodeStats st{};
    const Bytes enc = halo::bed::encode_payload_with_stats(raw, &st);
    const Bytes dec = halo::bed::decode_payload(enc);
    assert_eq(dec, raw, "GTF roundtrip");
    if (enc.size() * 15U >= raw.size()) {
        throw std::runtime_error("GTF compression weaker than expected: " + std::to_string(enc.size()));
    }

    // Zero-decode directory + region query
    const auto idx = halo::bed::inspect_bed_index(enc);
    if (!idx.indexed || idx.chrom_ranges.size() != 2U) {
        throw std::runtime_error("GTF indexed directory invalid");
    }
    halo::bed::BedQuery q;
    q.chrom = "22";  // tests chr22 <-> 22 alias!
    q.pos_start = 60000ULL;
    q.pos_end = 90000ULL;
    q.feature = "gene";
    q.include_header = true;
    const auto qr = halo::bed::query_bed_payload(enc, q);
    if (qr.records_matched != 1U || qr.header_lines.size() != 2U) {
        throw std::runtime_error("GTF region query count mismatch");
    }
    std::cout << "ok HBG1 GTF carryover + indexed query: raw=" << raw.size()
              << " enc=" << enc.size() << " (ratio=" << (raw.size() / enc.size()) << "x)\n";
}

void test_gff3_crlf_and_fasta_tail() {
    std::string gff;
    gff += "##gff-version 3\r\n";
    gff += "chrX\tENSEMBL\tgene\t100\t900\t12.5\t+\t.\tID=gene1;Name=ALPHA\r\n";
    gff += "chrX\tENSEMBL\tmRNA\t100\t900\t.\t+\t.\tID=mrna1;Parent=gene1;Name=ALPHA-1\r\n";
    gff += "chrX\tENSEMBL\tCDS\t150\t400\t.\t+\t0\tID=cds1;Parent=mrna1\r\n";
    gff += "chrX\tENSEMBL\tCDS\t500\t850\t.\t+\t2\tID=cds2;Parent=mrna1\r\n";
    gff += "##FASTA\r\n";
    gff += ">chrX\r\nACGTACGTACGT\r\n";
    const Bytes raw = to_bytes(gff);
    if (!halo::bed::is_bed_candidate(raw)) throw std::runtime_error("GFF3 not detected");
    const Bytes enc = halo::bed::encode_payload(raw);
    const Bytes dec = halo::bed::decode_payload(enc);
    assert_eq(dec, raw, "GFF3 CRLF + ##FASTA tail");
    std::cout << "ok HBG1 GFF3 CRLF + ##FASTA tail exact\n";
}

void test_bed_and_paf_and_gz() {
    std::string bed;
    bed += "browser position chr1:1000-5000\n";
    bed += "track name=peaks description=\"ChIP peaks\"\n";
    for (int i = 0; i < 400; ++i) {
        const std::uint64_t s = 1000ULL + static_cast<std::uint64_t>(i) * 350ULL;
        bed += "chr1\t" + std::to_string(s) + "\t" + std::to_string(s + 180ULL) +
               "\tpeak_" + std::to_string(i) + "\t" + std::to_string((i * 17) % 1000) +
               "\t" + ((i % 2 == 0) ? "+" : "-") + "\n";
    }
    const Bytes bed_raw = to_bytes(bed);
    if (!halo::bed::is_bed_candidate(bed_raw)) throw std::runtime_error("BED6 not detected");
    const Bytes bed_enc = halo::bed::encode_payload(bed_raw);
    assert_eq(halo::bed::decode_payload(bed_enc), bed_raw, "BED6 roundtrip");

    // Multi-member .bed.gz byte-exact DEFLATE replay
    const std::size_t mid = bed_raw.size() / 2U;
    Bytes gz = make_gzip_member(Bytes(bed_raw.begin(), bed_raw.begin() + static_cast<std::ptrdiff_t>(mid)));
    const Bytes gz2 = make_gzip_member(Bytes(bed_raw.begin() + static_cast<std::ptrdiff_t>(mid), bed_raw.end()));
    gz.insert(gz.end(), gz2.begin(), gz2.end());
    if (!halo::bed::is_gzip_bed_candidate(gz)) throw std::runtime_error("BED.gz not detected");
    const Bytes gz_enc = halo::bed::encode_payload(gz);
    assert_eq(halo::bed::decode_payload(gz_enc), gz, "BED.gz replay roundtrip");

    // PAF minimap2 alignments
    std::string paf;
    for (int i = 0; i < 200; ++i) {
        const std::uint64_t ts = 50000ULL + static_cast<std::uint64_t>(i) * 500ULL;
        paf += "read_" + std::to_string(i) + "\t15000\t10\t14990\t+\tchr2\t242193529\t" +
               std::to_string(ts) + "\t" + std::to_string(ts + 14980ULL) +
               "\t14800\t14980\t60\ttp:A:P\tcm:i:2800\tcg:Z:14980M\n";
    }
    const Bytes paf_raw = to_bytes(paf);
    if (!halo::bed::is_bed_candidate(paf_raw)) throw std::runtime_error("PAF not detected");
    assert_eq(halo::bed::decode_payload(halo::bed::encode_payload(paf_raw)), paf_raw, "PAF roundtrip");

    std::cout << "ok HBG1 BED6, .bed.gz replay (" << gz.size() << " -> " << gz_enc.size() << " B), and PAF exact\n";
}

void test_reject_non_genomic_and_hostile() {
    // Plain CSV / prose / VCF / FASTQ must NOT be misdetected as HBG1
    const Bytes vcf = to_bytes("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t100\t.\tA\tG\t.\tPASS\t.\n");
    if (halo::bed::is_bed_candidate(vcf)) throw std::runtime_error("VCF falsely detected as HBG1");
    const Bytes fq = to_bytes("@r1\nACGTACGT\n+\nIIIIIIII\n");
    if (halo::bed::is_bed_candidate(fq)) throw std::runtime_error("FASTQ falsely detected as HBG1");
    const Bytes prose = to_bytes("Hello world\tthis is not\ta bed file\nline 2\twith tabs\there\n");
    if (halo::bed::is_bed_candidate(prose)) throw std::runtime_error("prose falsely detected as HBG1");

    const std::vector<Bytes> bad_payloads = {
        {},
        to_bytes("HBG1"),
        to_bytes("HBG1\x09"),
        to_bytes("HBG1\x00\x01\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"),
        to_bytes("HBG1\x02\x01\x10\x01\x05"),
    };
    for (const auto& bp : bad_payloads) {
        bool threw = false;
        try {
            (void)halo::bed::decode_payload(bp);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error("hostile HBG1 payload accepted");
    }
    std::cout << "ok HBG1 non-genomic rejection + hostile/fuzzed input rejection\n";
}

}  // namespace

int main() {
    test_gtf_carryover_and_query();
    test_gff3_crlf_and_fasta_tail();
    test_bed_and_paf_and_gz();
    test_reject_non_genomic_and_hostile();
    std::cout << "halo_hbg1_test: ALL PASSED\n";
    return 0;
}
