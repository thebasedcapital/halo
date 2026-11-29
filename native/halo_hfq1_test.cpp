#include "halo_checksum.hpp"
#include "halo_crypto.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_fastq_codec.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using Bytes = std::vector<std::uint8_t>;

std::string sha256_hex(std::span<const std::uint8_t> data) {
    const auto d = halo::crypto::sha256(data);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = kHex[(d[i] >> 4) & 0xFU];
        out[2 * i + 1] = kHex[d[i] & 0xFU];
    }
    return out;
}

Bytes to_bytes(std::string_view s) {
    return Bytes(s.begin(), s.end());
}

Bytes read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open: " + p.string());
    in.seekg(0, std::ios::end);
    const auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    Bytes out(static_cast<std::size_t>(sz));
    if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

void write_file(const fs::path& p, const Bytes& data) {
    std::ofstream out(p, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write: " + p.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

Bytes make_gzip_member(std::span<const std::uint8_t> raw, unsigned level, bool bgzf_extra = false) {
    const Bytes def = halo::deflate_replay::compress(raw, level, 15, 8, 0);
    Bytes gz;
    gz.push_back(0x1F);
    gz.push_back(0x8B);
    gz.push_back(0x08);
    gz.push_back(bgzf_extra ? 0x04 : 0x00);
    for (int i = 0; i < 4; ++i) gz.push_back(0);  // mtime
    gz.push_back(0);                             // xfl
    gz.push_back(3);                             // OS = Unix
    if (bgzf_extra) {
        // Standard BGZF 6-byte extra subfield ("BC", len=2, bsize)
        const std::uint16_t bsize = static_cast<std::uint16_t>(18 + 8 + def.size() - 1);
        gz.push_back(6); gz.push_back(0);        // XLEN = 6
        gz.push_back('B'); gz.push_back('C');
        gz.push_back(2); gz.push_back(0);
        gz.push_back(static_cast<std::uint8_t>(bsize & 0xFFU));
        gz.push_back(static_cast<std::uint8_t>((bsize >> 8) & 0xFFU));
    }
    gz.insert(gz.end(), def.begin(), def.end());
    const std::uint32_t crc = halo::crc32(raw.data(), raw.size());
    const std::uint32_t isz = static_cast<std::uint32_t>(raw.size());
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((crc >> (8 * i)) & 0xFFU));
    for (int i = 0; i < 4; ++i) gz.push_back(static_cast<std::uint8_t>((isz >> (8 * i)) & 0xFFU));
    return gz;
}

struct Rng {
    std::uint64_t s = 0x123456789ABCDEF0ULL;
    std::uint64_t next() noexcept {
        s += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }
};

char rc_base(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return c;
    }
}

Bytes generate_synthetic_novaseq_fastq(std::size_t num_reads, std::size_t read_len) {
    Rng rng{42};
    static constexpr char kBases[4] = {'A', 'C', 'G', 'T'};
    static constexpr char kNovaQ[4] = {'#', ',', ':', 'F'};
    std::string genome(8000, 'A');
    for (char& c : genome) c = kBases[rng.next() & 3U];

    std::string out;
    out.reserve(num_reads * (read_len * 2 + 64));
    for (std::size_t i = 0; i < num_reads; ++i) {
        const std::size_t gpos = static_cast<std::size_t>(rng.next() % (genome.size() - read_len));
        const bool is_rc = (rng.next() & 1U) != 0U;
        std::string seq(read_len, 'A');
        for (std::size_t p = 0; p < read_len; ++p) {
            char b = is_rc ? rc_base(genome[gpos + read_len - 1 - p]) : genome[gpos + p];
            if ((rng.next() % 500U) == 0U) b = kBases[(rng.next()) & 3U];  // 0.2% error
            seq[p] = b;
        }
        std::string qual(read_len, 'F');
        for (std::size_t p = 0; p < read_len; ++p) {
            const std::uint64_t r = rng.next() % 100U;
            if (p > read_len * 3 / 4 && r < 12U) qual[p] = ':';
            else if (r < 4U) qual[p] = ':';
            else if (r == 4U) qual[p] = ',';
            else qual[p] = kNovaQ[3];
        }
        if ((i % 200U) == 17U) {
            seq[10] = 'N';
            qual[10] = '#';
        }
        const std::uint64_t tile = 1101 + (i / 400U);
        const std::uint64_t x = 1000 + (rng.next() % 30000U);
        const std::uint64_t y = 1000 + (rng.next() % 30000U);
        out += "@LH00123:45:22H7G3LT3:1:" + std::to_string(tile) + ":" + std::to_string(x) + ":" + std::to_string(y) +
               " 1:N:0:ATCACGAT+TTAGGCAT\n";
        out += seq + "\n+\n" + qual + "\n";
    }
    return to_bytes(out);
}

void assert_roundtrip(const char* name, const Bytes& raw, halo::bio::EncodeStats* out_stats = nullptr) {
    if (!halo::bio::is_bio_candidate(raw)) {
        throw std::runtime_error(std::string("is_bio_candidate returned false for ") + name);
    }
    halo::bio::EncodeStats stats{};
    const Bytes enc = halo::bio::encode_payload_with_stats(raw, &stats);
    const Bytes dec = halo::bio::decode_payload(enc);
    if (dec != raw) {
        throw std::runtime_error(std::string("roundtrip mismatch for ") + name +
                                 " (raw=" + std::to_string(raw.size()) +
                                 " dec=" + std::to_string(dec.size()) + ")");
    }
    if (sha256_hex(dec) != sha256_hex(raw)) {
        throw std::runtime_error(std::string("SHA-256 mismatch for ") + name);
    }
    if (out_stats) *out_stats = stats;
}

void test_fastq_variants() {
    // 1. Realistic NovaSeq 4-bin WGS with RC overlaps and N bases
    {
        const Bytes fq = generate_synthetic_novaseq_fastq(2500, 150);
        halo::bio::EncodeStats st{};
        assert_roundtrip("novaseq_wgs_2500", fq, &st);
        if (!st.reordered || st.matched_reads < 1500U) {
            throw std::runtime_error("expected syncmer clustering to match >= 1500 reads, got " +
                                     std::to_string(st.matched_reads));
        }
        if (st.total_encoded_bytes * 5U >= fq.size()) {
            throw std::runtime_error("expected > 5x compression on NovaSeq WGS, got " +
                                     std::to_string(st.total_encoded_bytes) + " / " + std::to_string(fq.size()));
        }
    }

    // 2. Variable length, HiSeq 40-bin qualities, repeated +header, custom +comment, lowercase, IUPAC, CRLF, no EOF NL
    {
        std::string s;
        s += "@SRR999.1 inst:007:1:1101:100:200\r\nACGTacgtNRYSWKMBDHV\r\n+SRR999.1 inst:007:1:1101:100:200\r\n!\"#$%&'()*+,-./0123\r\n";
        s += "@SRR999.2 inst:007:1:1101:150:250\r\nACGTACGTACGTACGTACGTACGT\r\n+custom_note\r\nABCDEFGHIJKLMNOPQRSTUVWX\r\n";
        s += "@SRR999.3 inst:007:1:1101:200:300\r\nTTTT\r\n+\r\nJJJJ";  // no trailing newline
        assert_roundtrip("fastq_edge_crlf_no_eof_nl", to_bytes(s));
    }

    // 3. Long read (> 512 bp, exercises heap path in syncmer extractor) + constant quality + single read
    {
        std::string seq(700, 'A');
        for (std::size_t i = 0; i < seq.size(); ++i) seq[i] = "ACGT"[(i * 7 + 3) & 3U];
        std::string qual(700, 'I');
        std::string s = "@LONG_READ_1\n" + seq + "\n+\n" + qual + "\n";
        assert_roundtrip("fastq_long_single_constq", to_bytes(s));
    }

    // 4. >260 distinct header templates (exercises template_id == 255 literal escape)
    {
        std::string s;
        for (int i = 0; i < 280; ++i) {
            std::string tok;
            int v = i;
            for (int k = 0; k < 4; ++k) { tok.push_back(static_cast<char>('A' + (v % 26))); v /= 26; }
            s += "@HDR_" + tok + ":" + std::to_string(i) + "\nACGTACGTACGTACGTACGTACGTACGT\n+\nFFFFFFFFFFFFFFFFFFFFFFFFFFFF\n";
        }
        assert_roundtrip("fastq_280_templates", to_bytes(s));
    }
}

void test_fasta_variants() {
    // 1. Multi-contig reference genome with 60-col wrap, soft-masked lowercase repeats, N gaps, irregular tail
    {
        Rng rng{1337};
        std::string s = ">chr1 E. coli test contig 1\n";
        for (int line = 0; line < 40; ++line) {
            for (int c = 0; c < 60; ++c) {
                char b = "ACGT"[rng.next() & 3U];
                if (line >= 10 && line < 15) b = static_cast<char>(b + 32);  // lowercase soft-mask
                if (line == 20 && c >= 20 && c < 30) b = 'N';
                s.push_back(b);
            }
            s.push_back('\n');
        }
        s += "ACGTACGTACGT\n";
        s += ">chr2 irregular wrap\r\n";
        // Separate LF-only test for irregular wrap
        std::string s2 = s.substr(0, s.find(">chr2"));
        s2 += ">chr2 irregular wrap\nACGTACGTACGTACGTACGTACGTACGTACGT\nGGGGCCCCAAAA\nTTTTACGTACGTACGTACGT";
        assert_roundtrip("fasta_ref_softmask_irregular", to_bytes(s2));
    }

    // 2. Short-read FASTA (>= 32 records, exercises syncmer clustering in Mode 1)
    {
        Rng rng{99};
        std::string genome(2000, 'A');
        for (char& c : genome) c = "ACGT"[rng.next() & 3U];
        std::string s;
        for (int i = 0; i < 200; ++i) {
            const std::size_t off = static_cast<std::size_t>(rng.next() % (genome.size() - 100));
            s += ">read_" + std::to_string(i) + "\n" + genome.substr(off, 100) + "\n";
        }
        assert_roundtrip("fasta_short_reads", to_bytes(s));
    }
}

void test_gzip_and_bgzf_variants() {
    const Bytes fq = generate_synthetic_novaseq_fastq(400, 100);
    // Single-member gzip -6
    const Bytes gz6 = make_gzip_member(fq, 6, false);
    assert_roundtrip("fastq_gz_level6", gz6);

    // Multi-member BGZF (4 independent gzip blocks with BC extra subfield)
    Bytes bgzf;
    const std::size_t part = fq.size() / 4U;
    for (std::size_t i = 0; i < 4U; ++i) {
        const std::size_t beg = i * part;
        const std::size_t end = (i == 3U) ? fq.size() : (i + 1U) * part;
        const Bytes m = make_gzip_member(std::span<const std::uint8_t>(fq).subspan(beg, end - beg), 6, true);
        bgzf.insert(bgzf.end(), m.begin(), m.end());
    }
    assert_roundtrip("fastq_bgzf_4members", bgzf);

    // Non-genomics inputs MUST NOT trigger is_bio_candidate
    if (halo::bio::is_bio_candidate(to_bytes("{\"hello\": \"world\"}\n"))) {
        throw std::runtime_error("JSON falsely detected as bio");
    }
    if (halo::bio::is_bio_candidate(to_bytes("> Quoted email line\nThis is definitely English prose, not DNA!\n"))) {
        throw std::runtime_error("Prose quote falsely detected as FASTA");
    }
    const Bytes gz_json = make_gzip_member(to_bytes("{\"not_fastq\": [1, 2, 3, 4, 5]}\n"), 6, false);
    if (halo::bio::is_bio_candidate(gz_json)) {
        throw std::runtime_error("Gzipped JSON falsely detected as bio");
    }
}

void test_hostile_and_fuzz_inputs() {
    auto expect_throw = [](std::span<const std::uint8_t> bad, const char* label) {
        try {
            (void)halo::bio::decode_payload(bad);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error(std::string("malformed payload did NOT throw: ") + label);
    };

    expect_throw({}, "empty");
    expect_throw(to_bytes("HFQ0"), "bad magic");
    expect_throw(to_bytes("HFQ1\x09"), "bad mode");
    expect_throw(to_bytes("HFQ1\x00\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x7F"), "huge varint");

    // Truncations and single-byte mutations across valid FASTQ, FASTA, and GZIP HFQ1 payloads
    const Bytes fq = generate_synthetic_novaseq_fastq(64, 80);
    const Bytes enc_fq = halo::bio::encode_payload(fq);
    const Bytes enc_gz = halo::bio::encode_payload(make_gzip_member(fq, 6, false));

    for (std::size_t cut = 0; cut < enc_fq.size(); cut += std::max<std::size_t>(1U, enc_fq.size() / 64U)) {
        expect_throw(std::span<const std::uint8_t>(enc_fq.data(), cut), "truncated fastq");
    }
    for (std::size_t cut = 0; cut < enc_gz.size(); cut += std::max<std::size_t>(1U, enc_gz.size() / 32U)) {
        expect_throw(std::span<const std::uint8_t>(enc_gz.data(), cut), "truncated gz");
    }

    // Random mutations must either throw std::runtime_error or (if harmless bit) never crash/UB
    Rng rng{2026};
    for (int trial = 0; trial < 256; ++trial) {
        Bytes mut = (trial & 1) ? enc_fq : enc_gz;
        const std::size_t idx = static_cast<std::size_t>(rng.next() % mut.size());
        mut[idx] ^= static_cast<std::uint8_t>(1U << (rng.next() & 7U));
        try {
            (void)halo::bio::decode_payload(mut);
        } catch (const std::runtime_error&) {
            // Expected on corruption
        }
    }
}

void run_cli_integration(const std::string& archive_cli) {
    const fs::path tmp = fs::temp_directory_path() / "halo_hfq1_cli_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "in");

    const Bytes fq = generate_synthetic_novaseq_fastq(500, 120);
    const Bytes gz = make_gzip_member(fq, 6, false);
    write_file(tmp / "in" / "sample.fastq", fq);
    write_file(tmp / "in" / "sample.fastq.gz", gz);

    auto run_cmd = [](const std::string& cmd) {
        const int rc = std::system(cmd.c_str());
        if (rc != 0) throw std::runtime_error("command failed (" + std::to_string(rc) + "): " + cmd);
    };

    // 1. Auto-detect pack + --substr-index + verify + unpack + exact SHA-256 + grep k-mer
    const fs::path arc = tmp / "bio.halo";
    run_cmd("\"" + archive_cli + "\" pack \"" + (tmp / "in" / "sample.fastq").string() + "\" \"" +
            arc.string() + "\" --substr-index >/dev/null");
    run_cmd("\"" + archive_cli + "\" verify \"" + arc.string() + "\" >/dev/null");
    run_cmd("\"" + archive_cli + "\" unpack \"" + arc.string() + "\" \"" + (tmp / "out1").string() + "\" --overwrite >/dev/null");
    if (read_file(tmp / "out1" / "sample.fastq") != fq) {
        throw std::runtime_error("CLI unpack mismatch for sample.fastq");
    }

    // Zero-decode exact k-mer search via HMVR1 Move-r grep!
    const std::string fq_str(fq.begin(), fq.end());
    const std::size_t first_nl = fq_str.find('\n');
    const std::string kmer = fq_str.substr(first_nl + 1U, 21U);
    const fs::path grep_out = tmp / "grep.json";
    run_cmd("\"" + archive_cli + "\" grep \"" + arc.string() + "\" \"" + kmer + "\" --json > \"" + grep_out.string() + "\"");
    const Bytes gj = read_file(grep_out);
    const std::string gjs(gj.begin(), gj.end());
    if (gjs.find("\"zero_decode\":true") == std::string::npos ||
        gjs.find("\"bytes_decoded\":0") == std::string::npos ||
        gjs.find("\"total_matches\":0") != std::string::npos) {
        throw std::runtime_error("HMVR1 k-mer grep failed: " + gjs);
    }

    // Zero-decode exact k-mer search via MCP stdio JSON-RPC substring_search!
    {
        const fs::path mcp_in = tmp / "mcp_in.jsonl";
        const fs::path mcp_out = tmp / "mcp_out.jsonl";
        const std::string rpc =
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"clientInfo\":{\"name\":\"hfq1-test\",\"version\":\"1\"}}}\n"
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"substring_search\",\"arguments\":{\"pattern\":\"" + kmer + "\",\"limit\":5}}}\n";
        write_file(mcp_in, to_bytes(rpc));
        run_cmd("\"" + archive_cli + "\" mcp \"" + arc.string() + "\" < \"" + mcp_in.string() + "\" > \"" + mcp_out.string() + "\"");
        const Bytes mo = read_file(mcp_out);
        const std::string mos(mo.begin(), mo.end());
        if (mos.find("sample.fastq") == std::string::npos ||
            mos.find("bytes_decoded") == std::string::npos ||
            mos.find("\"isError\":true") != std::string::npos) {
            throw std::runtime_error("MCP substring_search failed: " + mos);
        }
    }

    // 2. AES-256-GCM encryption + LRC(16,12,6) parity + bitrot repair on .fastq + .fastq.gz!
    const fs::path enc_arc = tmp / "bio_enc.halo";
    run_cmd("\"" + archive_cli + "\" pack \"" + (tmp / "in").string() + "\" \"" + enc_arc.string() +
            "\" --password bio-secret --parity on >/dev/null");
    run_cmd("\"" + archive_cli + "\" verify \"" + enc_arc.string() + "\" --password bio-secret >/dev/null");
    run_cmd("\"" + archive_cli + "\" unpack \"" + enc_arc.string() + "\" \"" + (tmp / "out2").string() +
            "\" --password bio-secret --overwrite >/dev/null");
    if (read_file(tmp / "out2" / "sample.fastq") != fq || read_file(tmp / "out2" / "sample.fastq.gz") != gz) {
        throw std::runtime_error("Encrypted + LRC CLI unpack mismatch");
    }

    // Simulate payload corruption inside encrypted+parity archive and verify LRC recover restores 100% bit-exact!
    {
        Bytes corrupted = read_file(enc_arc);
        if (corrupted.size() > 256U) corrupted[128] ^= 0xFFU;
        const fs::path bad_arc = tmp / "bio_bad.halo";
        const fs::path rec_arc = tmp / "bio_rec.halo";
        write_file(bad_arc, corrupted);
        run_cmd("\"" + archive_cli + "\" recover \"" + bad_arc.string() + "\" \"" + rec_arc.string() +
                "\" --password bio-secret >/dev/null");
        run_cmd("\"" + archive_cli + "\" verify \"" + rec_arc.string() + "\" --password bio-secret >/dev/null");
        run_cmd("\"" + archive_cli + "\" unpack \"" + rec_arc.string() + "\" \"" + (tmp / "out3").string() +
                "\" --password bio-secret --overwrite >/dev/null");
        if (read_file(tmp / "out3" / "sample.fastq") != fq || read_file(tmp / "out3" / "sample.fastq.gz") != gz) {
            throw std::runtime_error("LRC recovered archive unpack mismatch");
        }
    }

    fs::remove_all(tmp, ec);
}

void run_bench(const fs::path& path) {
    const Bytes raw = read_file(path);
    const std::string raw_sha = sha256_hex(raw);

    const auto t0 = std::chrono::steady_clock::now();
    halo::bio::EncodeStats st{};
    const Bytes enc = halo::bio::encode_payload_with_stats(raw, &st);
    const auto t1 = std::chrono::steady_clock::now();
    const Bytes dec = halo::bio::decode_payload(enc);
    const auto t2 = std::chrono::steady_clock::now();

    const std::string dec_sha = sha256_hex(dec);
    if (dec != raw || dec_sha != raw_sha) {
        throw std::runtime_error("BENCH SHA-256 MISMATCH for " + path.string());
    }

    const double enc_s = std::chrono::duration<double>(t1 - t0).count();
    const double dec_s = std::chrono::duration<double>(t2 - t1).count();
    const double raw_mb = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
    const double bpb = st.total_bases > 0
        ? (static_cast<double>(enc.size()) * 8.0 / static_cast<double>(st.total_bases))
        : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "file=" << path.filename().string()
              << " mode=" << static_cast<int>(st.mode)
              << " raw=" << raw.size()
              << " hfq1=" << enc.size()
              << " ratio=" << (static_cast<double>(raw.size()) / static_cast<double>(enc.size())) << "x"
              << " bases=" << st.total_bases
              << " reads=" << st.num_records
              << " bpb=" << bpb
              << " enc_MBs=" << (raw_mb / enc_s)
              << " dec_MBs=" << (raw_mb / dec_s)
              << " sha256=EXACT\n"
              << "  breakdown: hdr=" << st.header_bytes
              << " dna=" << st.dna_bytes
              << " perm=" << st.perm_bytes
              << " plus=" << st.plus_bytes
              << " qual=" << st.qual_bytes
              << " gz_replay=" << st.gzip_replay_bytes
              << " matched=" << st.matched_reads << "/" << st.num_records
              << " reordered=" << (st.reordered ? 1 : 0) << "\n";
}

void test_paired_and_streaming() {
    // 1. Paired-end R1 -> R2 cross-mate delta (ENA /1->/2 + Casava 1:->2: + zero-perm-bytes inheritance)
    std::string r1, r2;
    std::string ref(4000, 'A');
    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    static constexpr char kBases[4] = {'A', 'C', 'G', 'T'};
    for (std::size_t i = 0; i < ref.size(); ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        ref[i] = kBases[(rng >> 62) & 3U];
    }
    for (int i = 0; i < 600; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::size_t pos = static_cast<std::size_t>((rng >> 32) % 3500U);
        const std::string s1 = ref.substr(pos, 120);
        const std::string s2 = ref.substr(pos + 200, 120);
        const std::string q(120, 'F');
        r1 += "@ERR999." + std::to_string(i + 1) + " A00537:1:FC:1:1101:" + std::to_string(1000 + i) + ":2000/1\n" + s1 + "\n+\n" + q + "\n";
        r2 += "@ERR999." + std::to_string(i + 1) + " A00537:1:FC:1:1101:" + std::to_string(1000 + i) + ":2000/2\n" + s2 + "\n+\n" + q + "\n";
    }
    const Bytes b1(r1.begin(), r1.end());
    const Bytes b2(r2.begin(), r2.end());
    const Bytes standalone = halo::bio::encode_payload(b2);
    const Bytes paired = halo::bio::encode_paired_payload(b2, b1);
    const Bytes dec2 = halo::bio::decode_paired_payload(paired, b1);
    if (dec2 != b2) throw std::runtime_error("paired-end R2 decode mismatch");
    if (paired.size() >= standalone.size()) {
        throw std::runtime_error("paired-end R2 did not shrink vs standalone");
    }

    // 2. Record-aligned multi-chunk streaming splitter
    const auto spans = halo::bio::plan_bio_chunks(b1, 32768U);
    if (spans.size() < 3U) throw std::runtime_error("plan_bio_chunks expected >=3 chunks");
    Bytes rebuilt;
    for (const auto& [off, len] : spans) {
        const Bytes slice(b1.begin() + static_cast<std::ptrdiff_t>(off),
                          b1.begin() + static_cast<std::ptrdiff_t>(off + len));
        const Bytes enc = halo::bio::encode_payload(slice);
        const Bytes dec = halo::bio::decode_payload(enc);
        if (dec != slice) throw std::runtime_error("chunked FASTQ slice decode mismatch");
        rebuilt.insert(rebuilt.end(), dec.begin(), dec.end());
    }
    if (rebuilt != b1) throw std::runtime_error("recombined multi-chunk FASTQ mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string_view(argv[1]) == "--bench") {
            for (int i = 2; i < argc; ++i) run_bench(argv[i]);
            return 0;
        }
        test_fastq_variants();
        test_fasta_variants();
        test_gzip_and_bgzf_variants();
        test_paired_and_streaming();
        test_hostile_and_fuzz_inputs();
        if (argc >= 2) {
            run_cli_integration(argv[1]);
        }
        std::cout << "halo_hfq1_test: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "halo_hfq1_test FAILED: " << e.what() << "\n";
        return 1;
    }
}
