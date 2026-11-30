#include "halo_bio_registry.hpp"

#include "halo_bam_codec.hpp"
#include "halo_bed_codec.hpp"
#include "halo_fastq_codec.hpp"
#include "halo_msa_codec.hpp"
#include "halo_pdb_codec.hpp"
#include "halo_sc_codec.hpp"
#include "halo_vcf_codec.hpp"

#include <array>

namespace halo::bio_registry {
namespace {

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

constexpr std::array<std::string_view, 4> kFastqAliases = {"bio-fastq", "hfq1", "fastq", "fasta"};
constexpr std::array<std::string_view, 3> kVcfAliases = {"bio-vcf", "hvc1", "vcf"};
constexpr std::array<std::string_view, 4> kBamAliases = {"bio-bam", "hbm1", "bam", "sam"};
constexpr std::array<std::string_view, 7> kBedAliases = {"bio-bed", "hbg1", "bed", "gtf", "gff", "gff3", "paf"};
constexpr std::array<std::string_view, 5> kPdbAliases = {"bio-pdb", "hpd1", "pdb", "cif", "mmcif"};
constexpr std::array<std::string_view, 4> kScAliases = {"bio-sc", "hsc1", "mtx", "sc"};
constexpr std::array<std::string_view, 5> kMsaAliases = {"bio-msa", "hms1", "a3m", "sto", "msa"};

Bytes enc_fastq(View raw) { return halo::bio::encode_payload(raw); }
Bytes dec_fastq(View pay) { return halo::bio::decode_payload(pay); }
Bytes enc_vcf(View raw) { return halo::vcf::encode_payload(raw); }
Bytes dec_vcf(View pay) { return halo::vcf::decode_payload(pay); }
Bytes enc_bam(View raw) { return halo::bam::encode_payload(raw); }
Bytes dec_bam(View pay) { return halo::bam::decode_payload(pay); }
Bytes enc_bed(View raw) { return halo::bed::encode_payload(raw); }
Bytes dec_bed(View pay) { return halo::bed::decode_payload(pay); }
Bytes enc_pdb(View raw) { return halo::pdb::encode_pdb(raw); }
Bytes dec_pdb(View pay) { return halo::pdb::decode_pdb(pay); }
Bytes enc_sc(View raw) { return halo::sc::encode_sc(raw); }
Bytes dec_sc(View pay) { return halo::sc::decode_sc(pay); }
Bytes enc_msa(View raw) { return halo::msa::encode_msa(raw); }
Bytes dec_msa(View pay) { return halo::msa::decode_msa(pay); }

std::vector<std::pair<std::size_t, std::size_t>> plan_single_chunk(View data, std::size_t) {
    if (data.empty()) return {};
    return {{0U, data.size()}};
}

bool alias_matches(const BioCodecDesc& d, std::string_view name) noexcept {
    if (d.name == name) return true;
    for (const auto a : d.aliases) {
        if (a == name) return true;
    }
    return false;
}

}  // namespace

std::span<const BioCodecDesc> registered_bio_codecs() noexcept {
    // Detection priority order:
    //   1. HPD1 (mmCIF / PDB)
    //   2. HSC1 (%%MatrixMarket)
    //   3. HMS1 (# STOCKHOLM 1.0 or aligned .a3m with >=4 constant-width gapped seqs) -- MUST precede HFQ1!
    //   4. HFQ1 (FASTQ / FASTA)
    //   5. HVC1 (VCF)
    //   6. HBM1 (BAM / SAM)
    //   7. HBG1 (BED / GFF3 / GTF / PAF)
    static const std::array<BioCodecDesc, 7> kTable = {{
        {
            kCodecBioPdb, "bio-pdb", "HPD1", "HPD1", kPdbAliases,
            true, true, false,
            &halo::pdb::is_pdb_candidate, &halo::pdb::is_pdb_stream, &plan_single_chunk,
            &enc_pdb, &dec_pdb,
            &halo::pdb::inspect_pdb_index, &halo::pdb::query_pdb_payload,
        },
        {
            kCodecBioSc, "bio-sc", "HSC1", "HSC1", kScAliases,
            true, true, false,
            &halo::sc::is_sc_candidate, &halo::sc::is_sc_stream, &plan_single_chunk,
            &enc_sc, &dec_sc,
            &halo::sc::inspect_sc_index, &halo::sc::query_sc_payload,
        },
        {
            kCodecBioMsa, "bio-msa", "HMS1", "HMS1", kMsaAliases,
            true, true, false,
            &halo::msa::is_msa_candidate, &halo::msa::is_msa_stream, &plan_single_chunk,
            &enc_msa, &dec_msa,
            &halo::msa::inspect_msa_index, &halo::msa::query_msa_payload,
        },
        {
            kCodecBioFastq, "bio-fastq", "HFQ1", "HFQ1", kFastqAliases,
            true, false, false,
            &halo::bio::is_bio_candidate, &halo::bio::is_bio_stream_candidate, &halo::bio::plan_bio_chunks,
            &enc_fastq, &dec_fastq,
            nullptr, nullptr,
        },
        {
            kCodecBioVcf, "bio-vcf", "HVC1", "HVC1", kVcfAliases,
            true, true, true,
            &halo::vcf::is_vcf_candidate, &halo::vcf::is_vcf_stream_candidate, &halo::vcf::plan_vcf_chunks,
            &enc_vcf, &dec_vcf,
            nullptr, nullptr,
        },
        {
            kCodecBioSamBam, "bio-bam", "HBM1", "HBM1", kBamAliases,
            true, true, true,
            &halo::bam::is_bam_candidate, &halo::bam::is_bam_stream_candidate, &halo::bam::plan_bam_chunks,
            &enc_bam, &dec_bam,
            nullptr, nullptr,
        },
        {
            kCodecBioBedGff, "bio-bed", "HBG1", "HBG1", kBedAliases,
            true, true, true,
            &halo::bed::is_bed_candidate, &halo::bed::is_bed_stream_candidate, &halo::bed::plan_bed_chunks,
            &enc_bed, &dec_bed,
            nullptr, nullptr,
        },
    }};
    return kTable;
}

const BioCodecDesc* find_by_id(int codec_id) noexcept {
    for (const auto& d : registered_bio_codecs()) {
        if (d.id == codec_id) return &d;
    }
    return nullptr;
}

const BioCodecDesc* find_by_alias(std::string_view name) noexcept {
    for (const auto& d : registered_bio_codecs()) {
        if (alias_matches(d, name)) return &d;
    }
    return nullptr;
}

const BioCodecDesc* detect_bio(View raw) {
    for (const auto& d : registered_bio_codecs()) {
        if (d.detect && d.detect(raw)) return &d;
    }
    return nullptr;
}

const BioCodecDesc* match_mmap_stream(std::string_view requested_codec, View prefix) {
    if (requested_codec != "auto") {
        const auto* d = find_by_alias(requested_codec);
        if (!d || !d->supports_mmap) return nullptr;
        return (d->detect_stream && d->detect_stream(prefix)) ? d : nullptr;
    }
    for (const auto& d : registered_bio_codecs()) {
        if (d.supports_mmap && d.detect_stream && d.detect_stream(prefix)) return &d;
    }
    return nullptr;
}

bool is_bio_codec(int codec_id) noexcept {
    return codec_id == kCodecBioFastqPair || find_by_id(codec_id) != nullptr;
}

bool is_bio_queryable(int codec_id) noexcept {
    const auto* d = find_by_id(codec_id);
    return d != nullptr && d->supports_bio_query;
}

}  // namespace halo::bio_registry
