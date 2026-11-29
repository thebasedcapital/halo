#include "halo_vcf_codec.hpp"
#include "halo_checksum.hpp"
#include "halo_crypto.hpp"
#include "halo_zstd.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<std::uint8_t>;

Bytes to_bytes(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Build a synthetic realistic multi-sample phased VCF with LD haplotype blocks,
// rare variants, multiallelic/missing exceptions, and optional extra FORMAT subfields.
std::string make_ld_vcf(std::size_t num_vars, std::size_t num_samples, bool phased, bool haploid, bool with_extra, bool crlf, bool trailing_nl) {
    const std::string nl = crlf ? "\r\n" : "\n";
    std::string out;
    out += "##fileformat=VCFv4.2" + nl;
    out += "##contig=<ID=chr22,length=50818468>" + nl;
    out += "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">" + nl;
    if (with_extra) {
        out += "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Read Depth\">" + nl;
        out += "##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">" + nl;
    }
    out += "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";
    for (std::size_t s = 0; s < num_samples; ++s) {
        out += "\tHG" + std::to_string(1000 + s);
    }
    out += nl;

    // 8 founder haplotypes with strong linkage disequilibrium + occasional recombination
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() -> std::uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };

    const std::size_t ploidy = haploid ? 1U : 2U;
    std::vector<std::uint8_t> hap_cluster(num_samples * ploidy);
    for (std::size_t h = 0; h < hap_cluster.size(); ++h) {
        hap_cluster[h] = static_cast<std::uint8_t>(next_u64() % 8U);
    }

    static constexpr char kBases[4] = {'A', 'C', 'G', 'T'};
    std::uint64_t pos = 16050000;
    std::uint64_t rsid = 5000000;
    const char sep = phased ? '|' : '/';

    for (std::size_t v = 0; v < num_vars; ++v) {
        // Occasional recombination event
        if ((v % 64U) == 32U) {
            const std::size_t who = static_cast<std::size_t>(next_u64() % hap_cluster.size());
            hap_cluster[who] = static_cast<std::uint8_t>(next_u64() % 8U);
        }
        pos += 100U + (next_u64() % 900U);
        rsid += 1U + (next_u64() % 50U);

        // Which founder clusters carry ALT allele at this site (sparse realistic MAF)
        std::uint8_t mask = 0;
        const std::uint64_t r = next_u64() % 100U;
        if (r < 50U) mask = static_cast<std::uint8_t>(1U << (next_u64() % 8U));
        else if (r < 85U) mask = static_cast<std::uint8_t>((1U << (next_u64() % 8U)) | (1U << (next_u64() % 8U)));
        else mask = static_cast<std::uint8_t>(next_u64() & 0xFFU);

        out += (v < num_vars / 2U) ? "chr22\t" : "chr21\t";
        out += std::to_string(pos) + "\t";
        if ((v % 5U) == 0U) out += ".\t";
        else out += "rs" + std::to_string(rsid) + "\t";
        const char ref = kBases[v & 3U];
        const char alt = kBases[(v + 1U) & 3U];
        out.push_back(ref); out += "\t";
        out.push_back(alt); out += "\t100\tPASS\tAF=0.12;AC=42\t";
        out += with_extra ? "GT:DP:GQ" : "GT";

        for (std::size_t s = 0; s < num_samples; ++s) {
            out.push_back('\t');
            // Inject occasional missing or multiallelic exceptions
            if (v == 7U && s == 3U) {
                out += haploid ? "." : (phased ? ".|." : "./.");
            } else if (v == 13U && s == 5U && !haploid) {
                out += phased ? "2|0" : "0/2";
            } else if (haploid) {
                const std::uint8_t bit = (mask >> hap_cluster[s]) & 1U;
                out.push_back(static_cast<char>('0' + bit));
            } else {
                const std::uint8_t b0 = (mask >> hap_cluster[2U * s]) & 1U;
                const std::uint8_t b1 = (mask >> hap_cluster[2U * s + 1U]) & 1U;
                out.push_back(static_cast<char>('0' + b0));
                out.push_back(sep);
                out.push_back(static_cast<char>('0' + b1));
            }
            if (with_extra) {
                out += ":" + std::to_string(20U + ((v + s) % 15U)) + ":99";
            }
        }
        if (v + 1U < num_vars || trailing_nl) out += nl;
    }
    return out;
}

// Wrap arbitrary bytes in a valid uncompressed (stored-block) gzip member so we can test
// byte-exact .vcf.gz DEFLATE replay without external zlib.
Bytes wrap_stored_gzip(const Bytes& payload) {
    Bytes gz;
    // Standard 10-byte gzip header
    gz.insert(gz.end(), {0x1FU, 0x8BU, 0x08U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x03U});
    std::size_t off = 0;
    while (off < payload.size()) {
        const std::size_t n = std::min<std::size_t>(65535U, payload.size() - off);
        const bool last = (off + n == payload.size());
        gz.push_back(last ? 0x01U : 0x00U);  // BFINAL | BTYPE=00 (stored)
        const std::uint16_t len = static_cast<std::uint16_t>(n);
        const std::uint16_t nlen = static_cast<std::uint16_t>(~len);
        gz.push_back(static_cast<std::uint8_t>(len & 0xFFU));
        gz.push_back(static_cast<std::uint8_t>(len >> 8U));
        gz.push_back(static_cast<std::uint8_t>(nlen & 0xFFU));
        gz.push_back(static_cast<std::uint8_t>(nlen >> 8U));
        gz.insert(gz.end(), payload.begin() + static_cast<std::ptrdiff_t>(off),
                  payload.begin() + static_cast<std::ptrdiff_t>(off + n));
        off += n;
    }
    const std::uint32_t crc = halo::crc32(payload.data(), payload.size());
    const std::uint32_t isz = static_cast<std::uint32_t>(payload.size());
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((crc >> (8 * i)) & 0xFFU));
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((isz >> (8 * i)) & 0xFFU));
    return gz;
}

}  // namespace

int main() {
    // 1. Diploid phased LD VCF: PBWT must beat plain zstd significantly and roundtrip SHA-256 exact!
    {
        const Bytes raw = to_bytes(make_ld_vcf(400U, 256U, true, false, false, false, true));
        check(halo::vcf::is_vcf_candidate(raw), "detect phased diploid VCF");
        halo::vcf::EncodeStats st{};
        const Bytes enc = halo::vcf::encode_payload_with_stats(raw, &st);
        check(st.used_pbwt && !st.pbwt_haploid, "PBWT engaged in diploid mode");
        check(st.num_variants == 400U && st.num_samples == 256U, "counts exact");
        const Bytes dec = halo::vcf::decode_payload(enc);
        check(dec == raw, "diploid phased VCF roundtrip exact");

        halo::zstd::EncodeOptions zopt{};
        zopt.level = 9;
        const Bytes zcomp = halo::zstd::compress(raw, zopt);
        check(enc.size() * 2U < zcomp.size(), "PBWT beats zstd -9 by >2x on LD cohort VCF");
        std::cout << "ok HVC1 diploid phased LD VCF (400x256): raw=" << raw.size()
                  << " zstd9=" << zcomp.size() << " HVC1=" << enc.size()
                  << " (pbwt=" << st.gt_pbwt_bytes << " B)\n";
    }

    // 2. Unphased diploid + extra FORMAT subfields (:DP:GQ) + CRLF + no trailing NL
    {
        const Bytes raw = to_bytes(make_ld_vcf(120U, 64U, false, false, true, true, false));
        check(halo::vcf::is_vcf_candidate(raw), "detect unphased CRLF VCF");
        const Bytes enc = halo::vcf::encode_payload(raw);
        const Bytes dec = halo::vcf::decode_payload(enc);
        check(dec == raw, "unphased CRLF+extra+no-trailing-nl roundtrip exact");
        std::cout << "ok HVC1 unphased diploid + DP:GQ + CRLF exact\n";
    }

    // 3. Haploid chrY-style VCF
    {
        const Bytes raw = to_bytes(make_ld_vcf(150U, 128U, false, true, false, false, true));
        halo::vcf::EncodeStats st{};
        const Bytes enc = halo::vcf::encode_payload_with_stats(raw, &st);
        check(st.used_pbwt && st.pbwt_haploid, "PBWT engaged in haploid mode");
        const Bytes dec = halo::vcf::decode_payload(enc);
        check(dec == raw, "haploid chrY VCF roundtrip exact");
        std::cout << "ok HVC1 haploid chrY PBWT exact (raw=" << raw.size() << " -> " << enc.size() << " B)\n";
    }

    // 4. Sites-only 8-column VCF (no FORMAT/samples)
    {
        const Bytes raw = to_bytes(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "chr1\t10177\trs367896724\tA\tAC\t100\tPASS\tAC=2130;AF=0.425319\n"
            "chr1\t10235\t.\tT\tTA\t100\tPASS\tAC=6;AF=0.00119808\n");
        check(halo::vcf::is_vcf_candidate(raw), "detect 8-col sites-only VCF");
        const Bytes enc = halo::vcf::encode_payload(raw);
        const Bytes dec = halo::vcf::decode_payload(enc);
        check(dec == raw, "8-col sites-only VCF exact");
        std::cout << "ok HVC1 8-column sites-only VCF exact\n";
    }

    // 5. Byte-exact .vcf.gz (gzip + multi-member BGZF-style concatenation) replay
    {
        const Bytes raw = to_bytes(make_ld_vcf(200U, 64U, true, false, false, false, true));
        // Split into 2 concatenated gzip members like BGZF
        const std::size_t mid = raw.size() / 2U;
        Bytes gz1 = wrap_stored_gzip(Bytes(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(mid)));
        Bytes gz2 = wrap_stored_gzip(Bytes(raw.begin() + static_cast<std::ptrdiff_t>(mid), raw.end()));
        gz1.insert(gz1.end(), gz2.begin(), gz2.end());

        check(halo::vcf::is_gzip_vcf_candidate(gz1), "detect multi-member .vcf.gz");
        const Bytes enc = halo::vcf::encode_payload(gz1);
        const Bytes dec = halo::vcf::decode_payload(enc);
        check(dec == gz1, "byte-exact multi-member .vcf.gz replay");
        std::cout << "ok HVC1 byte-exact multi-member .vcf.gz replay (" << gz1.size() << " -> " << enc.size() << " B)\n";
    }

    // 6. Line-aligned multi-chunk splitting (chunk 0 with header, chunks 1..N headerless)
    {
        const Bytes raw = to_bytes(make_ld_vcf(300U, 64U, true, false, false, false, true));
        const auto spans = halo::vcf::plan_vcf_chunks(raw, 16384U);
        check(spans.size() >= 3U, "plan_vcf_chunks splits into >=3 chunks");
        Bytes rebuilt;
        for (const auto& [off, len] : spans) {
            const Bytes slice(raw.begin() + static_cast<std::ptrdiff_t>(off),
                              raw.begin() + static_cast<std::ptrdiff_t>(off + len));
            const Bytes enc = halo::vcf::encode_payload(slice);
            const Bytes dec = halo::vcf::decode_payload(enc);
            check(dec == slice, "headerless/chunked VCF slice roundtrip exact");
            rebuilt.insert(rebuilt.end(), dec.begin(), dec.end());
        }
        check(rebuilt == raw, "recombined multi-chunk VCF matches original byte-for-byte");
        std::cout << "ok HVC1 line-aligned multi-chunk streaming (" << spans.size() << " chunks) exact\n";
    }

    // 7. Hostile / fuzzed payloads must throw cleanly without crashing
    {
        const std::vector<Bytes> bad = {
            {},
            {'H', 'V', 'C'},
            {'H', 'V', 'C', '2', 0},
            {'H', 'V', 'C', '1', 99},
            {'H', 'V', 'C', '1', 0, 0xFF},
            {'H', 'V', 'C', '1', 0, 8, 1, 2},
            {'H', 'V', 'C', '1', 1, 100, 100, 1, 0, 0},
            {'H', 'V', 'C', '1', 2, 100, 1, 100, 5, 'H', 'V', 'C', '1', 2},
        };
        for (const auto& b : bad) {
            bool threw = false;
            try {
                (void)halo::vcf::decode_payload(b);
            } catch (const std::exception&) {
                threw = true;
            }
            check(threw, "hostile HVC1 input rejected cleanly");
        }
        std::cout << "ok HVC1 hostile/fuzzed input rejection\n";
    }

    std::cout << "halo_hvc1_test: ALL PASSED\n";
    return 0;
}
