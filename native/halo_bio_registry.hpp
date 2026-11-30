#pragma once

#include "halo_bio_common.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace halo::bio_registry {

inline constexpr int kCodecBioFastq = 32;      // HFQ1: FASTQ/FASTA/.fastq.gz
inline constexpr int kCodecBioVcf = 33;        // HVC1: VCF/.vcf.gz (PBWT)
inline constexpr int kCodecBioFastqPair = 34;  // HFQ1 Mode 4/5: paired-end R1->R2 delta
inline constexpr int kCodecBioBedGff = 35;     // HBG1: BED/GFF3/GTF/PAF/.gz
inline constexpr int kCodecBioSamBam = 36;     // HBM1: SAM/BAM ref-free pileup
inline constexpr int kCodecBioPdb = 37;        // HPD1: mmCIF/PDB/.cif.gz/.pdb.gz
inline constexpr int kCodecBioSc = 38;         // HSC1: MatrixMarket single-cell .mtx/.mtx.gz
inline constexpr int kCodecBioMsa = 39;        // HMS1: MSA .a3m/.sto/.gz

struct BioCodecDesc {
    int id = -1;
    std::string_view name;
    std::string_view badge;
    std::string_view magic4;
    std::span<const std::string_view> aliases;
    bool supports_mmap = true;
    bool supports_bio_query = false;
    bool normalize_chr_prefix = false;

    bool (*detect)(std::span<const std::uint8_t> data) = nullptr;
    bool (*detect_stream)(std::span<const std::uint8_t> prefix) = nullptr;
    std::vector<std::pair<std::size_t, std::size_t>> (*plan_chunks)(
        std::span<const std::uint8_t> data, std::size_t target_bytes) = nullptr;

    std::vector<std::uint8_t> (*encode)(std::span<const std::uint8_t> raw) = nullptr;
    std::vector<std::uint8_t> (*decode)(std::span<const std::uint8_t> payload) = nullptr;

    // Unified bio-common index & query hooks (populated for HPD1, HSC1, HMS1;
    // HVC1/HBG1/HBM1 also support rich sample/genomic queries via their native helpers).
    halo::bio_common::BioIndexSummary (*inspect_index)(std::span<const std::uint8_t> payload) = nullptr;
    halo::bio_common::BioQueryResult (*query_payload)(
        std::span<const std::uint8_t> payload,
        const halo::bio_common::BioQuerySpec& q) = nullptr;
};

// All standalone bio codecs in canonical auto-detection priority order.
// Note: HMS1 (.a3m/.sto) precedes HFQ1 (FASTA/FASTQ) so aligned .a3m MSAs are never misrouted as plain FASTA.
std::span<const BioCodecDesc> registered_bio_codecs() noexcept;

const BioCodecDesc* find_by_id(int codec_id) noexcept;
const BioCodecDesc* find_by_alias(std::string_view name) noexcept;
const BioCodecDesc* detect_bio(std::span<const std::uint8_t> raw);
const BioCodecDesc* match_mmap_stream(std::string_view requested_codec,
                                      std::span<const std::uint8_t> prefix);

bool is_bio_codec(int codec_id) noexcept;
bool is_bio_queryable(int codec_id) noexcept;

}  // namespace halo::bio_registry
