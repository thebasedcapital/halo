#include "halo_container.hpp"
#include "halo_core.hpp"
#include "halo_cm.hpp"
#include "halo_cm2.hpp"
#include "halo_cm3.hpp"
#include "halo_vm.hpp"
#include "halo_prime.hpp"
#include "halo_mcp.hpp"
#include "halo_weight_codecs.hpp"
#include "halo_hdet1_gguf.hpp"
#include "halo_png_structure.hpp"
#include "halo_container_lane.hpp"
#include "halo_bio_registry.hpp"
#include "halo_fastq_codec.hpp"
#include "halo_vcf_codec.hpp"
#include "halo_bed_codec.hpp"
#include "halo_bam_codec.hpp"
#include "halo_lzma.hpp"
#include "halo_bcj.hpp"
#include "halo_sketch.hpp"
#include "halo_mover.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <charconv>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include "halo_crypto.hpp"
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <span>
#include <thread>
#include <string>
#include <string_view>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <cstring>
#include <vector>
#include "halo_zlib.hpp"
#include "halo_zstd.hpp"
#ifdef HALO_HAS_DET_CODEC
#include "halo_det_codec.hpp"
#include "halo_hdet1_cuda.hpp"
#include "halo_hsem.hpp"
#endif

namespace fs = std::filesystem;

namespace {

constexpr int kCodecGgufWeight = 5;
constexpr int kCodecSafetensorsWeight = 6;
constexpr int kCodecLlmAc = 4;     // reserved: retired float neural lane
constexpr int kCodecLlmAcHrr = 11; // reserved: retired float routed neural lane
constexpr int kCodecLlmAcDet = 13;
constexpr int kCodecCsvColumnZstd = 7;
constexpr int kCodecJsonlColumnXz = 8;
constexpr int kCodecCsvColumnXz = 9;
constexpr int kCodecXz = 10;
constexpr int kCodecPngStructure = 14;
constexpr int kCodecCm = 15;      // HCM1 integer context mixing (solid groups)
constexpr int kCodecHvm = 17;     // HVC1 model reference + HVM1 arithmetic stream
constexpr int kCodecCmPrimed = 16;  // HCP2 (reads HCP1); external SHA-256-pinned knowledge pack
constexpr int kCodecCm2 = 18;       // HCM2 frozen integer context mixing
constexpr int kCodecCm2Primed = 19; // HPM2; external SHA-256-pinned knowledge pack
constexpr int kCodecContainerLane = 20; // HCL1 byte-exact container expansion + HCM2
constexpr int kCodecCm3 = 21;       // HCM3 frozen integer context mixing
constexpr int kCodecCm3Primed = 22; // HPM3 external SHA-256-pinned prime
constexpr int kCodecCm3Prior = 23;  // HBP3 built-in SHA-256-pinned prior
constexpr int kCodecContainerCm3 = 24; // HCL1 blocks with HCM3 inner payloads
constexpr int kCodecBcjZstd = 25;      // executable branch filter + zstd (HBC1 header + zstd frame)
constexpr int kCodecBcjXz = 26;        // executable branch filter + LZMA2/xz
constexpr int kCodecBcjCm3 = 27;       // executable branch filter + HCM3 (default/archival profiles)
constexpr int kCodecCm4 = 28;          // HCM4 COCOB + Fixed-Share integer context mixing
constexpr int kCodecBcjCm4 = 29;       // executable branch filter + HCM4
constexpr int kCodecSafetensorsDelta = 30; // HSN3 zero-float tensor-aware safetensors delta
constexpr int kCodecGgufDelta = 31;        // HGD2 zero-float tensor-aware GGUF delta
constexpr int kCodecBioFastq = halo::bio_registry::kCodecBioFastq;
constexpr int kCodecBioVcf = halo::bio_registry::kCodecBioVcf;
constexpr int kCodecBioFastqPair = halo::bio_registry::kCodecBioFastqPair;
constexpr int kCodecBioBedGff = halo::bio_registry::kCodecBioBedGff;
constexpr int kCodecBioSamBam = halo::bio_registry::kCodecBioSamBam;
constexpr int kCodecBioPdb = halo::bio_registry::kCodecBioPdb;
constexpr int kCodecBioSc = halo::bio_registry::kCodecBioSc;
constexpr int kCodecBioMsa = halo::bio_registry::kCodecBioMsa;
constexpr int kCodecDeflate = 0;  // legacy zlib DEFLATE decode/forced-codec support
using Sha256Digest = std::array<std::uint8_t, 32>;
constexpr int kCodecZstd = 1;     // zstd — general-purpose auto fallback
constexpr int kCodecDeltaZstd = 12;
constexpr int kCodecRaw = 255;
constexpr std::string_view kZeroModelHash = "0000000000000000000000000000000000000000000000000000000000000000";
constexpr std::size_t kSolidSmallFileMaxRaw = 16 * 1024;
constexpr std::size_t kSolidTextFileMaxRaw = 128 * 1024;
constexpr std::size_t kSolidMaxGroupRaw = 2 * 1024 * 1024;
constexpr std::size_t kSolidWholeCorpusMaxRaw = 8 * 1024 * 1024;
constexpr std::size_t kAgentMaxGroupRaw = 256 * 1024;
constexpr std::size_t kAutoPriorMaxRaw = 2 * 1024 * 1024;
constexpr std::size_t kSolidMinGroupFiles = 4;
// Reserve most of the indexed-size allowance for manifest pages and metadata.
// --index-budget-floor remains an explicit opt-in to a larger vocabulary.
constexpr std::uint64_t kIndexPayloadBudgetPercent = 10;
constexpr std::uint64_t kIndexBudgetFloorBytes = 0;
constexpr std::uint64_t kDatasetIndexPayloadBudgetPercent = 10;
constexpr std::uint64_t kDatasetIndexBudgetFloorBytes = 0;
constexpr std::string_view kSolidZstdFormat = "solid-zstd-v1";
constexpr std::string_view kSolidXzFormat = "solid-lzma-v1";
constexpr std::string_view kSolidBcjZstdFormat = "solid-bcj-zstd-v1";
constexpr std::string_view kSolidBcjXzFormat = "solid-bcj-xz-v1";
constexpr std::string_view kSolidBcjCm3Format = "solid-bcj-cm3-v1";
constexpr std::string_view kSolidBcjCm4Format = "solid-bcj-cm4-v1";
constexpr std::string_view kSolidLlmFormat = "solid-llm-v1";
constexpr std::string_view kSolidLlmHrrFormat = "solid-llm-hrr-v1";
constexpr std::string_view kSolidLlmDetFormat = "solid-llm-det-v1";
constexpr std::string_view kSolidJsonlXzFormat = "solid-jsonl-lzma-v1";
constexpr std::string_view kSolidCsvXzFormat = "solid-csv-lzma-v1";
constexpr std::string_view kSolidPngFormat = "solid-png-v1";
constexpr std::string_view kSolidCmFormat = "solid-cm-v1";
constexpr std::string_view kSolidHvmFormat = "solid-hvm-v1";
constexpr std::string_view kSolidCmPrimedFormat = "solid-cm-primed-v1";
constexpr std::string_view kSolidCm2Format = "solid-cm2-v1";
constexpr std::string_view kSolidCm2PrimedFormat = "solid-cm2-primed-v1";
constexpr std::string_view kSolidCm3Format = "solid-cm3-v1";
constexpr std::string_view kSolidCm4Format = "solid-cm4-v1";
constexpr std::string_view kSolidCm3PrimedFormat = "solid-cm3-primed-v1";
constexpr std::string_view kSolidCm3PriorFormat = "solid-cm3-prior-v1";
// Below this, context mixing's fixed setup outweighs any gain on a lone chunk.
constexpr std::size_t kCmMinChunkRaw = 1024;
constexpr std::size_t kDeltaMinRawBytes = 4 * 1024;

fs::path g_self_path;

struct PrimeData {
    std::vector<std::uint8_t> bytes;
    std::string sha256;
    std::string label;
    std::unique_ptr<const halo::cm::PrimedModel> model;
    std::unique_ptr<const halo::cm2::PrimedModel> model2;
    std::unique_ptr<const halo::cm3::PrimedModel> model3;
};
std::optional<PrimeData> g_prime;
std::mutex g_prime_model_mutex;

// ---------------------------------------------------------------------------
// Worker pool shared by pack planning and unpack. Units are independent, so the
// archive bytes never depend on the worker count: results are stored by unit
// index and committed by the caller in the original order.

// 0 = automatic (--jobs N / HALO_JOBS override it).
std::size_t g_jobs = 0;
// HCM3 holds ~400-650 MB per live stream; budget a little above that per worker.
constexpr std::uint64_t kWorkerMemoryBytes = 700ULL << 20;

std::uint64_t available_memory_bytes() {
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    std::uint64_t value = 0;
    std::string unit;
    while (meminfo >> key >> value >> unit) {
        if (key == "MemAvailable:") return value * 1024ULL;
    }
    const auto pages = sysconf(_SC_PHYS_PAGES);
    const auto page_size = sysconf(_SC_PAGESIZE);
    return pages > 0 && page_size > 0 ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size) : 0;
}

std::size_t worker_count_for(std::size_t units) {
    if (units == 0) return 0;
    std::size_t workers = g_jobs;
    if (workers == 0) {
        const auto hardware = std::thread::hardware_concurrency();
        const auto memory = available_memory_bytes();
        const std::size_t by_memory = memory == 0 ? 1 : static_cast<std::size_t>(std::max<std::uint64_t>(1, memory / kWorkerMemoryBytes));
        workers = std::min<std::size_t>(hardware == 0 ? 2 : hardware, by_memory);
    }
    return std::max<std::size_t>(1, std::min(workers, units));
}

void set_jobs(const std::string& value) {
    std::size_t jobs = 0;
    const auto* end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, jobs);
    if (ec != std::errc() || ptr != end || jobs == 0 || jobs > 4096) throw std::runtime_error("--jobs / HALO_JOBS must be an integer in 1..4096");
    g_jobs = jobs;
}

// Runs fn(order[k]) for k = 0..order.size()-1 on `workers` threads, taking units in
// `order` (callers pass longest-first). The first exception stops new work and is
// rethrown after every worker has finished. workers <= 1 runs inline.
template <class Fn>
void run_unit_pool(const std::vector<std::size_t>& order, std::size_t workers, Fn&& fn) {
    if (workers <= 1 || order.size() < 2) {
        for (const auto unit : order) fn(unit);
        return;
    }
    workers = std::min(workers, order.size());
    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::mutex error_mutex;
    std::exception_ptr error;
    std::vector<std::future<void>> futures;
    futures.reserve(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        futures.push_back(std::async(std::launch::async, [&] {
            for (std::size_t k = next.fetch_add(1); k < order.size() && !stop.load(); k = next.fetch_add(1)) {
                try {
                    fn(order[k]);
                } catch (...) {
                    std::lock_guard lock(error_mutex);
                    if (!error) error = std::current_exception();
                    stop.store(true);
                }
            }
        }));
    }
    for (auto& future : futures) future.get();
    if (error) std::rethrow_exception(error);
}

// Unit indices 0..sizes.size()-1 ordered by descending size (stable, so ties keep input order).
std::vector<std::size_t> longest_first(const std::vector<std::size_t>& sizes) {
    std::vector<std::size_t> order(sizes.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return sizes[a] > sizes[b]; });
    return order;
}

const halo::cm::PrimedModel& primed_model() {
    // Prime options are loaded before workers start; only lazy model creation
    // needs synchronization. The snapshot is read-only after this lock releases.
    std::lock_guard lock(g_prime_model_mutex);
    if (!g_prime) throw std::runtime_error("cm-primed requires --prime PATH");
    if (!g_prime->model) g_prime->model = std::make_unique<const halo::cm::PrimedModel>(g_prime->bytes);
    return *g_prime->model;
}

const halo::cm2::PrimedModel& primed_model2() {
    std::lock_guard lock(g_prime_model_mutex);
    if (!g_prime) throw std::runtime_error("cm2-primed requires --prime PATH");
    if (!g_prime->model2) g_prime->model2 = std::make_unique<const halo::cm2::PrimedModel>(g_prime->bytes);
    return *g_prime->model2;
}

const halo::cm3::PrimedModel& primed_model3() {
    std::lock_guard lock(g_prime_model_mutex);
    if (!g_prime) throw std::runtime_error("cm3-primed requires --prime PATH");
    if (!g_prime->model3) g_prime->model3 = std::make_unique<const halo::cm3::PrimedModel>(g_prime->bytes);
    return *g_prime->model3;
}

struct InputEntry {
    fs::path source;
    std::string archive_path;
};

struct ChunkRecord {
    std::string hash;
    std::uint64_t offset = 0;
    std::uint64_t stored_size = 0;
    std::uint64_t original_size = 0;
    int codec = kCodecRaw;
    std::string codec_name = "raw";
    std::string payload_sha256;
    bool encrypted = false;
    halo::json encryption = nullptr;
    halo::json solid = nullptr;
    halo::json delta = nullptr;
};

struct MappedFile {
    const std::uint8_t* ptr = nullptr;
    std::size_t size = 0;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() {
        if (ptr != nullptr && size > 0) ::munmap(const_cast<std::uint8_t*>(ptr), size);
    }
    [[nodiscard]] std::span<const std::uint8_t> span() const { return {ptr, size}; }
    void drop_pages() const {
        if (ptr != nullptr && size > 0) ::madvise(const_cast<std::uint8_t*>(ptr), size, MADV_DONTNEED);
    }
    void drop_range(std::size_t off, std::size_t len) const {
        if (ptr == nullptr || len == 0 || off >= size) return;
        const std::size_t clamped = std::min<std::size_t>(len, size - off);
        constexpr std::size_t kPage = 4096u;
        const std::size_t aligned_off = (off + kPage - 1u) & ~(kPage - 1u);
        const std::size_t end_off = (off + clamped) & ~(kPage - 1u);
        if (end_off > aligned_off) {
            ::madvise(const_cast<std::uint8_t*>(ptr + aligned_off), end_off - aligned_off, MADV_DONTNEED);
        }
    }

    static std::shared_ptr<MappedFile> open_readonly(const fs::path& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return nullptr;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            return nullptr;
        }
        const auto sz = static_cast<std::size_t>(st.st_size);
        void* p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return nullptr;
        auto mf = std::make_shared<MappedFile>();
        mf->ptr = static_cast<const std::uint8_t*>(p);
        mf->size = sz;
        return mf;
    }
};

struct PreparedChunkPart {
    std::vector<std::uint8_t> raw;
    std::shared_ptr<MappedFile> mapped_weight; // non-null for zero-copy mmap'd weight/genomics files (>= 8 MiB)
    std::size_t mapped_offset = 0;             // byte offset inside mapped_weight
    std::size_t mapped_size = 0;               // 0 => full mapped_weight->size
    int mapped_bio_codec = -1;                 // >= 0 => route mapped slice to registered bio codec id
    std::string hash;
    int codec = kCodecRaw;
    std::vector<std::uint8_t> stored_payload;
    fs::path spill_path;                       // non-empty if stored_payload was spilled to disk (>= 64 MiB)
    std::uint64_t spill_size = 0;
    std::string payload_sha256;
    halo::json chunk_encryption = nullptr;
    std::optional<std::string> hrr_vector;
    std::optional<std::size_t> delta_donor_index;
    std::vector<std::size_t> delta_donor_indices; // multi-shard HSN3 donors (empty for single donor)
    bool defer_xz_for_solid = false;
    bool retain_context = false;
    std::vector<halo::bcj::Region> exec_regions; // executable ranges of `raw` (halo::bcj), empty = no filter candidate
    int zstd_level = 0; // 0 = profile default; otherwise forced zstd level for this unit (cross-file binary groups)
    bool polyglot_split = false;
    halo::sketch::Regime segment_regime = halo::sketch::Regime::Text;
};

fs::path g_pack_spill_dir;
std::atomic<std::uint64_t> g_pack_spill_seq{0};

inline bool chunk_has_stored(const PreparedChunkPart& part) {
    return !part.stored_payload.empty() || !part.spill_path.empty();
}

inline std::size_t chunk_stored_size(const PreparedChunkPart& part) {
    return !part.spill_path.empty() ? static_cast<std::size_t>(part.spill_size) : part.stored_payload.size();
}

void maybe_spill_chunk(PreparedChunkPart& part) {
    if (g_pack_spill_dir.empty() || part.stored_payload.size() < 64ull * 1024ull * 1024ull) return;
    const fs::path p = g_pack_spill_dir / ("chunk_" + std::to_string(g_pack_spill_seq.fetch_add(1u)) + ".bin");
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out.write(reinterpret_cast<const char*>(part.stored_payload.data()), static_cast<std::streamsize>(part.stored_payload.size()));
    out.close();
    if (!out) {
        std::error_code ec;
        fs::remove(p, ec);
        return;
    }
    part.spill_size = part.stored_payload.size();
    part.spill_path = p;
    part.stored_payload.clear();
    part.stored_payload.shrink_to_fit();
}

void stream_file_to(std::fstream& out, const fs::path& src) {
    std::ifstream in(src, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open spilled chunk: " + src.string());
    std::vector<char> buf(4u * 1024u * 1024u);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = in.gcount();
        if (got > 0) out.write(buf.data(), got);
    }
    if (!out) throw std::runtime_error("write failed streaming spilled chunk");
}

inline std::span<const std::uint8_t> mapped_chunk_span(const PreparedChunkPart& part) {
    if (!part.mapped_weight) return {};
    const std::size_t len = part.mapped_size != 0 ? part.mapped_size : (part.mapped_weight->size - part.mapped_offset);
    return part.mapped_weight->span().subspan(part.mapped_offset, len);
}

inline std::size_t chunk_raw_size(const PreparedChunkPart& part) {
    if (part.mapped_weight) return part.mapped_size != 0 ? part.mapped_size : (part.mapped_weight->size - part.mapped_offset);
    return part.raw.size();
}

struct ParityMeta {
    std::uint64_t offset = 0;
    std::uint64_t stored_size = 0;
    std::string payload_sha256;
};

struct ContextMeta {
    bool enabled = false;
    halo::json metadata = {{"enabled", false}};
};

struct LlmOptions {
    std::string model_path;
    std::string model_sha256;  // expected decoder-model sha256 (hex); empty = unpinned legacy archive
    int ngl = 99;
    int ctx = 1025;
    int block = 0;
    int batch_width = 8;  // parallel independent blocks (safe speedup, batch-width-dependent payload)
    double route_tau = 0.55;
    bool prefix_context = true;
    bool hdet2 = false;        // emit HLN7 (det_spec_version=3): log2(e) softmax, single BOS, 2^22 rANS, seekable blocks
    bool online_adapt = false; // enable zero-float int32 online token-level adaptation in HLN7
    bool quarot_kv = false;    // emit QuaRot H64/8 int16 compressed KV-cache bit in HLN7 header
};

struct PackOptions {
    std::string profile = "archive";
    std::string intent;  // "" (unset), "hot", "agent", or "archival" — agent-facing alias resolved after parsing
    std::string requested_codec = "auto";
    bool enable_delta = false;
    // Solid-group order search: measured 0 B saved on B3/B4 for +68% pack time, so it
    // runs only under `optimize` (idle-time re-encoding), never in a default pack.
    bool search_solid_order = false;
    bool enable_prior = false; // optimize also searches the built-in prior for all profiles
    bool single_prior_unit = false; // single-unit pack avoids keeping a 445 MiB HBP3 singleton clone
    double delta_tau = 0.80;
    std::size_t delta_depth = 4;
    bool enable_recovery = false;
    bool enable_context = false;  // cross-modal context block is opt-in; size-first packs omit it
    bool enable_index = false;    // default pack defers index; --index or post-pass builds HIDX/HRR
    bool enable_solid = true;
    bool include_file_hashes = false;
    bool enable_substr_index = false; // opt-in HMVR1 Move-r RLBWT substring index (--substr-index)
    bool enable_hsem = false;     // opt-in HSEM semantic evidence section from the HLN6/HLN7 pass (needs llm-ac-det*)
    std::string hsem_mode;        // "" (default/env) | "rabitq2" | "rabitq1" | "blockquant2" | "flyhash" | "int8"
    int hsem_tap = -1;            // -1 = final normalised hidden state; >= 0 = residual stream after that block
    std::uint64_t index_budget_percent = kIndexPayloadBudgetPercent;
    std::uint64_t index_budget_floor = kIndexBudgetFloorBytes;
    std::size_t container_inflated_budget = halo::container_lane::kDefaultInflatedBudget;
    LlmOptions llm;
    std::string password;
};

struct PreparedPackEntry {
    InputEntry entry;
    std::vector<std::uint8_t> raw;
    std::shared_ptr<MappedFile> mapped_file; // zero-copy mmap for large .safetensors / .gguf weights
    std::string hash;
    std::vector<PreparedChunkPart> chunks;
    halo::json ladder = nullptr;
    std::optional<std::string> file_sketch;
    halo::sketch::SyncmerSketch syncmer_sketch;
    std::size_t delta_chain_depth = 0;
    std::vector<halo::bcj::Region> exec_regions; // file-level executable ranges of `raw`
    bool polyglot_segmented = false;
};

inline std::span<const std::uint8_t> entry_bytes(const PreparedPackEntry& e) {
    return e.mapped_file ? e.mapped_file->span() : std::span<const std::uint8_t>(e.raw);
}

inline std::size_t entry_raw_size(const PreparedPackEntry& e) {
    return e.mapped_file ? e.mapped_file->size : e.raw.size();
}

struct SolidGroup {
    std::vector<std::size_t> entry_indices;
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint8_t> raw;
    std::vector<std::uint8_t> stored_payload;
    std::string hash;
    std::string payload_sha256;
    int codec = kCodecZstd;
    std::string format = std::string(kSolidZstdFormat);
    halo::json chunk_encryption = nullptr;
};

struct SolidPlan {
    std::vector<SolidGroup> groups;
    std::map<std::string, halo::json> file_refs;
    // CDC identities may name slices of a larger, contiguous file context.
    std::map<std::string, halo::json> chunk_refs;
};

struct EncryptionContext {
    bool enabled = false;
    std::vector<std::uint8_t> key;
    halo::json metadata = {{"enabled", false}};
};

struct ImageInfo {
    std::string media_type;
    std::string format;
    std::optional<std::uint32_t> width;
    std::optional<std::uint32_t> height;
    halo::json attributes = halo::json::object();
};

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const fs::path& path, std::span<const std::uint8_t> data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    // A full disk shows up only at write/flush time; never report a short file as success.
    out.close();
    if (!out) throw std::runtime_error("write failed (disk full?): " + path.string());
}

std::string digest_to_hex(const Sha256Digest& digest) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.resize(digest.size() * 2);
    for (std::size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = digits[digest[i] >> 4];
        out[i * 2 + 1] = digits[digest[i] & 0x0f];
    }
    return out;
}

std::string bytes_to_hex(const std::vector<std::uint8_t>& bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.resize(bytes.size() * 2);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        out[i * 2] = digits[bytes[i] >> 4];
        out[i * 2 + 1] = digits[bytes[i] & 0x0f];
    }
    return out;
}

Sha256Digest sha256_digest(std::span<const std::uint8_t> data) {
    return halo::crypto::sha256(data);
}

Sha256Digest sha256_merkle_parent(const Sha256Digest& left, const Sha256Digest& right) {
    halo::crypto::Sha256 hash;
    const std::uint8_t domain = 1;
    hash.update(&domain, sizeof(domain));
    hash.update(left.data(), left.size());
    hash.update(right.data(), right.size());
    return hash.finish();
}

std::string sha256_hex(std::span<const std::uint8_t> data) {
    return digest_to_hex(sha256_digest(data));
}

void load_prime(const fs::path& path) {
    auto bytes = halo::prime::read(path);
    auto hash = sha256_hex(bytes);
    auto label_path = path.lexically_normal();
    if (label_path.filename().empty()) label_path = label_path.parent_path();
    g_prime = PrimeData{std::move(bytes), std::move(hash), label_path.filename().string(), nullptr, nullptr, nullptr};
}

bool consume_prime_option(const std::string& arg, int& i, int argc, char** argv) {
    if (arg == "--prime") {
        if (i + 1 >= argc) throw std::runtime_error("missing --prime value");
        load_prime(argv[++i]);
        return true;
    }
    if (arg.rfind("--prime=", 0) == 0) {
        load_prime(arg.substr(8));
        return true;
    }
    return false;
}

bool consume_jobs_option(const std::string& arg, int& i, int argc, char** argv) {
    if (arg == "--jobs") {
        if (i + 1 >= argc) throw std::runtime_error("missing --jobs value");
        set_jobs(argv[++i]);
        return true;
    }
    if (arg.rfind("--jobs=", 0) == 0) {
        set_jobs(arg.substr(7));
        return true;
    }
    return false;
}

void set_device_backend(const std::string& device) {
    if (device == "cpu") {
#ifdef HALO_HAS_DET_CODEC
        halo::hdet1::intk::set_cuda_enabled(false);
#endif
        return;
    }
    if (device == "cuda" || device == "gpu") {
#ifdef HALO_HAS_DET_CODEC
        halo::hdet1::intk::set_cuda_enabled(true);
        return;
#else
        throw std::runtime_error("--device cuda requires native HDET1/HDET2 codec support");
#endif
    }
    throw std::runtime_error("--device must be cpu or cuda");
}

bool consume_device_option(const std::string& arg, int& i, int argc, char** argv) {
    if (arg == "--device") {
        if (i + 1 >= argc) throw std::runtime_error("missing --device value");
        set_device_backend(argv[++i]);
        return true;
    }
    if (arg.rfind("--device=", 0) == 0) {
        set_device_backend(arg.substr(9));
        return true;
    }
    return false;
}

void require_metadata_prime(const halo::json& metadata) {
    bool required = false;
    for (const auto& chunk : metadata.value("chunks", halo::json::object())) {
        const auto codec = chunk.value("codec", kCodecRaw);
        if (codec == kCodecCmPrimed || codec == kCodecCm2Primed || codec == kCodecCm3Primed) required = true;
    }
    if (!required) return;
    if (!metadata.contains("prime") || !metadata["prime"].is_object())
        throw std::runtime_error("primed archive is missing required prime metadata");
    const auto& prime = metadata["prime"];
    const auto hash = prime.value("sha256", std::string());
    const auto bytes = prime.value("bytes", std::uint64_t(0));
    if (!g_prime || g_prime->sha256 != hash || g_prime->bytes.size() != bytes)
        throw std::runtime_error("archive requires prime sha256=" + hash + " bytes=" + std::to_string(bytes) +
                                 "; supply matching --prime PATH");
}

void require_archive_prime(const fs::path& archive) { require_metadata_prime(halo::read_footer_metadata(archive).first); }

std::string sha256_file_hex(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open model file for hashing: " + path.string());
    halo::crypto::Sha256 hash;
    std::vector<char> buffer(1 << 20);
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto got = in.gcount();
        if (got > 0) hash.update(buffer.data(), static_cast<std::size_t>(got));
    }
    return digest_to_hex(hash.finish());
}

const std::string& model_file_sha256_cached(const std::string& path) {
    static std::map<std::string, std::string> cache;
    auto it = cache.find(path);
    if (it == cache.end()) it = cache.emplace(path, sha256_file_hex(path)).first;
    return it->second;
}

void verify_model_hash(const LlmOptions& options) {
    if (options.model_sha256.empty() || options.model_sha256 == kZeroModelHash) return;
    const auto& actual = model_file_sha256_cached(options.model_path);
    if (actual != options.model_sha256) {
        throw std::runtime_error(
            "decoder model hash mismatch: archive pins sha256 " + options.model_sha256 +
            " but " + options.model_path + " hashes to " + actual +
            " (supply the exact model file the archive was packed with)");
    }
}

std::vector<std::uint8_t> bytes_of(const std::string& text) {
    return {text.begin(), text.end()};
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 0; shift <= 24; shift += 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
}

std::uint32_t read_u32_le(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    if (pos + 4 > data.size()) throw std::runtime_error("truncated csv-column u32");
    std::uint32_t value = 0;
    for (int shift = 0; shift <= 24; shift += 8) value |= static_cast<std::uint32_t>(data[pos++]) << shift;
    return value;
}

std::vector<std::uint8_t> random_bytes(std::size_t size) {
    std::vector<std::uint8_t> out(size);
    halo::crypto::random_fill(out);
    return out;
}

std::array<std::uint8_t, 32> zero_model_hash() {
    return {};
}





EncryptionContext make_encryption_context(const std::string& password) {
    if (password.empty()) return {};
    const auto salt = random_bytes(16);
    EncryptionContext context;
    context.enabled = true;
    context.key = halo::pbkdf2_sha256_key(password, salt, 200000, 32);
    context.metadata = {
        {"enabled", true},
        {"algorithm", "AES-256-GCM"},
        {"kdf", "PBKDF2-HMAC-SHA256"},
        {"iterations", 200000},
        {"salt_base64", halo::base64_encode(salt)},
        {"scope", "per-chunk encoded payloads"},
    };
    return context;
}

EncryptionContext encryption_context_from_metadata(const halo::json& metadata, const std::string& password) {
    const auto encryption = metadata.value("encryption", halo::json::object());
    if (!encryption.value("enabled", false)) return {};
    if (password.empty()) throw std::runtime_error("archive is encrypted; password required");
    if (encryption.value("algorithm", std::string()) != "AES-256-GCM") throw std::runtime_error("unsupported encryption algorithm");
    if (encryption.value("kdf", std::string()) != "PBKDF2-HMAC-SHA256") throw std::runtime_error("unsupported encryption KDF");
    const auto salt = halo::base64_decode(encryption.value("salt_base64", std::string()));
    const int iterations = encryption.value("iterations", 200000);
    EncryptionContext context;
    context.enabled = true;
    context.metadata = encryption;
    context.key = halo::pbkdf2_sha256_key(password, salt, iterations, 32);
    return context;
}

std::pair<std::vector<std::uint8_t>, halo::json> encrypt_stored_payload(
    const EncryptionContext& context,
    const std::vector<std::uint8_t>& payload,
    const std::string& chunk_hash
) {
    if (!context.enabled) return {payload, halo::json(nullptr)};
    const auto nonce = random_bytes(12);
    const auto aad = bytes_of(chunk_hash);
    auto encrypted = halo::aes_256_gcm_encrypt(context.key, payload, aad, nonce);
    return {
        encrypted.ciphertext,
        {{"nonce_base64", halo::base64_encode(encrypted.nonce)}, {"aad", "chunk-sha256"}},
    };
}

std::pair<std::vector<std::uint8_t>, halo::json> encrypt_context_payload(
    const EncryptionContext& context,
    const std::vector<std::uint8_t>& payload
) {
    if (!context.enabled) return {payload, halo::json(nullptr)};
    const auto nonce = random_bytes(12);
    auto encrypted = halo::aes_256_gcm_encrypt(context.key, payload, bytes_of("cross-modal-context-v1"), nonce);
    return {
        encrypted.ciphertext,
        {{"nonce_base64", halo::base64_encode(encrypted.nonce)}, {"aad", "cross-modal-context-v1"}},
    };
}

std::vector<std::uint8_t> decrypt_stored_payload(
    const EncryptionContext& context,
    const halo::json& chunk,
    const std::vector<std::uint8_t>& payload
) {
    if (!chunk.value("encrypted", false)) return payload;
    if (!context.enabled) throw std::runtime_error("chunk is encrypted; password required");
    const auto encryption = chunk.value("encryption", halo::json::object());
    const auto nonce = halo::base64_decode(encryption.value("nonce_base64", std::string()));
    const auto aad = bytes_of(chunk.value("hash", std::string()));
    try {
        return halo::aes_256_gcm_decrypt(context.key, payload, aad, nonce);
    } catch (const std::exception& exc) {
        throw std::runtime_error("chunk " + chunk.value("hash", std::string("<unknown>")) + " decrypt failed: " + exc.what());
    }
}

std::vector<std::uint8_t> decrypt_context_payload(
    const EncryptionContext& context,
    const halo::json& context_meta,
    const std::vector<std::uint8_t>& payload
) {
    if (!context_meta.value("encrypted", false)) return payload;
    if (!context.enabled) throw std::runtime_error("cross-modal context is encrypted; password required");
    const auto encryption = context_meta.value("encryption", halo::json::object());
    const auto nonce = halo::base64_decode(encryption.value("nonce_base64", std::string()));
    try {
        return halo::aes_256_gcm_decrypt(context.key, payload, bytes_of("cross-modal-context-v1"), nonce);
    } catch (const std::exception& exc) {
        throw std::runtime_error(std::string("cross-modal context decrypt failed: ") + exc.what());
    }
}

std::vector<std::uint8_t> hex_to_bytes(const std::string& hex) {
    if (hex.size() % 2 != 0) throw std::runtime_error("invalid hex length");
    std::vector<std::uint8_t> out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        out.push_back(static_cast<std::uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

Sha256Digest hex_to_sha256_digest(const std::string& hex) {
    if (hex.size() != 32 * 2) throw std::runtime_error("invalid SHA-256 hex length");
    Sha256Digest out{};
    auto nibble = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<std::uint8_t>(c - 'A' + 10);
        throw std::runtime_error("invalid hex character");
    };
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<std::uint8_t>((nibble(hex[i * 2]) << 4) | nibble(hex[i * 2 + 1]));
    }
    return out;
}

bool starts_with(const std::vector<std::uint8_t>& data, std::string_view magic) {
    if (data.size() < magic.size()) return false;
    for (std::size_t i = 0; i < magic.size(); ++i) {
        if (data[i] != static_cast<std::uint8_t>(magic[i])) return false;
    }
    return true;
}

std::uint16_t be16(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint16_t>((static_cast<std::uint16_t>(data[pos]) << 8U) | data[pos + 1]);
}

std::uint32_t be32(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return (static_cast<std::uint32_t>(data[pos]) << 24U) |
           (static_cast<std::uint32_t>(data[pos + 1]) << 16U) |
           (static_cast<std::uint32_t>(data[pos + 2]) << 8U) |
           static_cast<std::uint32_t>(data[pos + 3]);
}

std::uint16_t le16(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint16_t>(data[pos] | (static_cast<std::uint16_t>(data[pos + 1]) << 8U));
}

std::uint32_t le24(const std::vector<std::uint8_t>& data, std::size_t pos) {
    return static_cast<std::uint32_t>(data[pos]) |
           (static_cast<std::uint32_t>(data[pos + 1]) << 8U) |
           (static_cast<std::uint32_t>(data[pos + 2]) << 16U);
}

bool pnm_ws(std::uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f';
}

std::size_t skip_pnm_ws(const std::vector<std::uint8_t>& data, std::size_t pos) {
    while (pos < data.size()) {
        if (pnm_ws(data[pos])) {
            ++pos;
        } else if (data[pos] == '#') {
            while (pos < data.size() && data[pos] != '\n') ++pos;
        } else {
            break;
        }
    }
    return pos;
}

std::optional<std::string> pnm_token(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    pos = skip_pnm_ws(data, pos);
    const auto start = pos;
    while (pos < data.size() && !pnm_ws(data[pos]) && data[pos] != '#') ++pos;
    if (start == pos) return std::nullopt;
    return std::string(reinterpret_cast<const char*>(data.data() + start), pos - start);
}

std::optional<std::uint32_t> parse_u32(const std::string& text) {
    if (text.empty()) return std::nullopt;
    std::uint64_t out = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return std::nullopt;
        out = out * 10 + static_cast<unsigned>(c - '0');
        if (out > UINT32_MAX) return std::nullopt;
    }
    return static_cast<std::uint32_t>(out);
}

std::optional<ImageInfo> detect_image(const std::vector<std::uint8_t>& data) {
    if (starts_with(data, "\x89PNG\r\n\x1a\n")) {
        ImageInfo info{"image/png", "png", std::nullopt, std::nullopt, halo::json::object()};
        if (data.size() >= 26 && std::string_view(reinterpret_cast<const char*>(data.data() + 12), 4) == "IHDR") {
            info.width = be32(data, 16);
            info.height = be32(data, 20);
            info.attributes["bit_depth"] = data[24];
            info.attributes["color_type"] = data[25];
        }
        return info;
    }
    if (data.size() >= 2 && data[0] == 0xff && data[1] == 0xd8) {
        std::size_t i = 2;
        while (i + 1 < data.size()) {
            if (data[i] != 0xff) {
                ++i;
                continue;
            }
            while (i < data.size() && data[i] == 0xff) ++i;
            if (i >= data.size()) break;
            const auto marker = data[i++];
            if (marker == 0xd9 || marker == 0xda) break;
            if (marker >= 0xd0 && marker <= 0xd7) continue;
            if (i + 1 >= data.size()) break;
            const auto length = be16(data, i);
            const auto segment_end = i + length;
            i += 2;
            const bool sof = marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc;
            if (sof && segment_end >= i + 5 && i + 5 <= data.size()) {
                ImageInfo info{"image/jpeg", "jpeg", be16(data, i + 3), be16(data, i + 1), halo::json::object()};
                info.attributes["precision"] = data[i];
                info.attributes["sof_marker"] = marker;
                return info;
            }
            if (segment_end <= i) break;
            i = segment_end;
        }
        return ImageInfo{"image/jpeg", "jpeg", std::nullopt, std::nullopt, halo::json::object()};
    }
    if (data.size() >= 10 && (starts_with(data, "GIF87a") || starts_with(data, "GIF89a"))) {
        ImageInfo info{"image/gif", "gif", le16(data, 6), le16(data, 8), halo::json::object()};
        info.attributes["version"] = std::string(reinterpret_cast<const char*>(data.data()), 6);
        return info;
    }
    if (data.size() >= 12 && starts_with(data, "RIFF") && std::string_view(reinterpret_cast<const char*>(data.data() + 8), 4) == "WEBP") {
        ImageInfo info{"image/webp", "webp", std::nullopt, std::nullopt, halo::json::object()};
        if (data.size() >= 30) {
            const std::string_view chunk(reinterpret_cast<const char*>(data.data() + 12), 4);
            if (chunk == "VP8X") {
                info.width = 1 + le24(data, 24);
                info.height = 1 + le24(data, 27);
                info.attributes["variant"] = "vp8x";
            } else if (chunk == "VP8 ") {
                info.width = le16(data, 26) & 0x3fff;
                info.height = le16(data, 28) & 0x3fff;
                info.attributes["variant"] = "vp8";
            } else if (chunk == "VP8L" && data.size() >= 25 && data[20] == 0x2f) {
                const auto width_minus_one = le16(data, 21) & 0x3fff;
                const auto height_minus_one = ((data[22] >> 6U) & 0x3U) | ((le16(data, 23) & 0x3ffU) << 2U) | ((data[24] & 0x0fU) << 10U);
                info.width = 1 + width_minus_one;
                info.height = 1 + height_minus_one;
                info.attributes["variant"] = "vp8l";
            }
        }
        return info;
    }
    std::size_t pos = 0;
    const auto magic = pnm_token(data, pos);
    if (magic && (*magic == "P5" || *magic == "P6")) {
        const auto width_raw = pnm_token(data, pos);
        const auto height_raw = pnm_token(data, pos);
        const auto maxval_raw = pnm_token(data, pos);
        if (width_raw && height_raw && maxval_raw) {
            const auto width = parse_u32(*width_raw);
            const auto height = parse_u32(*height_raw);
            const auto maxval = parse_u32(*maxval_raw);
            if (width && height && maxval && *width > 0 && *height > 0 && *maxval > 0 && *maxval <= 255) {
                ImageInfo info{*magic == "P6" ? "image/x-portable-pixmap" : "image/x-portable-graymap", "pnm", width, height, halo::json::object()};
                info.attributes["magic"] = *magic;
                info.attributes["maxval"] = *maxval;
                info.attributes["channels"] = *magic == "P6" ? 3 : 1;
                return info;
            }
        }
    }
    return std::nullopt;
}

halo::json media_ladder(const ImageInfo& info, const std::vector<std::uint8_t>& raw) {
    halo::json levels = halo::json::array();
    for (const std::string level : {"L0", "L1", "L2", "L3"}) {
        levels.push_back({{"level", level}, {"representation", "preview-not-implemented"}, {"bytes", nullptr}, {"sha256", nullptr}, {"honesty_label", {{"reconstructed", true}, {"original", false}}}});
    }
    levels.push_back({{"level", "L4"}, {"representation", "exact-archive-chunks"}, {"bytes", raw.size()}, {"sha256", sha256_hex(raw)}, {"honesty_label", {{"reconstructed", false}, {"original", true}}}});
    return {
        {"media_type", info.media_type},
        {"format", info.format},
        {"width", info.width ? halo::json(*info.width) : halo::json(nullptr)},
        {"height", info.height ? halo::json(*info.height) : halo::json(nullptr)},
        {"attributes", info.attributes},
        {"preview_supported", false},
        {"levels", levels},
    };
}

std::string codec_name(int codec) {
    if (codec == kCodecLlmAcHrr) return "llm-ac-hrr";
    if (codec == kCodecLlmAcDet) return "llm-ac-det";
    if (codec == kCodecLlmAc) return "llm-ac";
    if (codec == kCodecDeltaZstd) return "delta-zstd";
    if (codec == kCodecDeflate) return "deflate";
    if (codec == kCodecZstd) return "zstd";
    if (codec == kCodecRaw) return "raw";
    if (codec == kCodecGgufWeight) return "gguf-weight";
    if (codec == kCodecSafetensorsWeight) return "safetensors-weight";
    if (codec == kCodecCsvColumnZstd) return "csv-column-zstd";
    if (codec == kCodecJsonlColumnXz) return "jsonl-column-lzma";
    if (codec == kCodecCsvColumnXz) return "csv-column-lzma";
    if (codec == kCodecXz) return "xz";
    if (codec == kCodecCm) return "cm";
    if (codec == kCodecHvm) return "hvm";
    if (codec == kCodecCmPrimed) return "cm-primed";
    if (codec == kCodecCm2) return "cm2";
    if (codec == kCodecCm2Primed) return "cm2-primed";
    if (codec == kCodecPngStructure) return "png-structure-xz";
    if (codec == kCodecContainerLane) return "container-cm2";
    if (codec == kCodecCm3) return "cm3";
    if (codec == kCodecCm3Primed) return "cm3-primed";
    if (codec == kCodecCm3Prior) return "cm3-prior";
    if (codec == kCodecContainerCm3) return "container-cm3";
    if (codec == kCodecBcjZstd) return "bcj-zstd";
    if (codec == kCodecBcjXz) return "bcj-xz";
    if (codec == kCodecBcjCm3) return "bcj-cm3";
    if (codec == kCodecCm4) return "cm4";
    if (codec == kCodecBcjCm4) return "bcj-cm4";
    if (codec == kCodecSafetensorsDelta) return "safetensors-delta";
    if (codec == kCodecGgufDelta) return "gguf-delta";
    if (codec == kCodecBioFastqPair) return "bio-fastq-pair";
    if (const auto* bd = halo::bio_registry::find_by_id(codec)) return std::string(bd->name);
    return "unknown-" + std::to_string(codec);
}

int codec_id(const std::string& name) {
    if (const auto* bd = halo::bio_registry::find_by_alias(name)) return bd->id;
    if (name == "hvm") return kCodecHvm;
    if (name == "llm-ac-hrr") return kCodecLlmAcHrr;
    if (name == "llm-ac-det" || name == "llm-ac-det2" || name == "llm-ac-det2-adapt") return kCodecLlmAcDet;
    if (name == "llm-ac") return kCodecLlmAc;
    if (name == "deflate") return kCodecDeflate;
    if (name == "zstd") return kCodecZstd;
    if (name == "raw") return kCodecRaw;
    if (name == "gguf-weight") return kCodecGgufWeight;
    if (name == "safetensors-weight") return kCodecSafetensorsWeight;
    if (name == "csv-column-zstd") return kCodecCsvColumnZstd;
    if (name == "jsonl-column-lzma" || name == "jsonl-column-xz") return kCodecJsonlColumnXz;
    if (name == "csv-column-lzma" || name == "csv-column-xz") return kCodecCsvColumnXz;
    if (name == "xz") return kCodecXz;
    if (name == "bcj-zstd") return kCodecBcjZstd;
    if (name == "bcj-xz") return kCodecBcjXz;
    if (name == "bcj-cm3") return kCodecBcjCm3;
    if (name == "bcj-cm4") return kCodecBcjCm4;
    if (name == "cm") return kCodecCm;
    if (name == "cm2") return kCodecCm2;
    if (name == "cm3") return kCodecCm3;
    if (name == "cm4") return kCodecCm4;
    if (name == "cm3-prior") return kCodecCm3Prior;
    if (name == "cm3-primed") {
        if (!g_prime) throw std::runtime_error("cm3-primed requires --prime PATH");
        return kCodecCm3Primed;
    }
    if (name == "cm2-primed") {
        if (!g_prime) throw std::runtime_error("cm2-primed requires --prime PATH");
        return kCodecCm2Primed;
    }
    if (name == "cm-primed") {
        if (!g_prime) throw std::runtime_error("cm-primed requires --prime PATH");
        return kCodecCmPrimed;
    }
    throw std::runtime_error("unknown codec: " + name);
}

std::string validate_archive_path(const std::string& path) {
    if (path.empty() || path.front() == '/') throw std::runtime_error("unsafe archive path: " + path);
    fs::path p(path);
    for (const auto& part : p) {
        const auto text = part.string();
        if (text.empty() || text == "..") throw std::runtime_error("unsafe archive path: " + path);
    }
    return p.generic_string();
}

std::vector<InputEntry> collect_entries(const fs::path& source, const fs::path& archive_target) {
    if (fs::is_symlink(source)) throw std::runtime_error("symlinks are not supported: " + source.string());
    std::vector<InputEntry> entries;
    const auto resolved_target = fs::weakly_canonical(archive_target);
    if (fs::is_regular_file(source)) {
        entries.push_back({source, validate_archive_path(source.filename().string())});
        return entries;
    }
    if (!fs::is_directory(source)) throw std::runtime_error("source does not exist: " + source.string());
    for (auto it = fs::recursive_directory_iterator(source); it != fs::recursive_directory_iterator(); ++it) {
        const auto path = it->path();
        if (fs::is_symlink(path)) throw std::runtime_error("symlinks are not supported: " + path.string());
        if (!fs::is_regular_file(path)) continue;
        if (fs::weakly_canonical(path) == resolved_target) continue;
        entries.push_back({path, validate_archive_path(fs::relative(path, source).generic_string())});
    }
    std::sort(entries.begin(), entries.end(), [](const InputEntry& left, const InputEntry& right) {
        return left.archive_path < right.archive_path;
    });
    return entries;
}

halo::json collect_directories(const fs::path& source) {
    halo::json directories = halo::json::array();
    if (!fs::is_directory(source)) return directories;
    for (auto it = fs::recursive_directory_iterator(source); it != fs::recursive_directory_iterator(); ++it) {
        const auto path = it->path();
        if (fs::is_symlink(path)) throw std::runtime_error("symlinks are not supported: " + path.string());
        if (!fs::is_directory(path)) continue;
        directories.push_back({
            {"path", validate_archive_path(fs::relative(path, source).generic_string())},
            {"mode", 0755},
            {"mtime_ns", 0},
        });
    }
    std::sort(directories.begin(), directories.end(), [](const halo::json& left, const halo::json& right) {
        return left.value("path", std::string()) < right.value("path", std::string());
    });
    return directories;
}

std::string merkle_root(const std::vector<std::string>& hashes) {
    if (hashes.empty()) {
        static constexpr std::uint8_t domain[] = {'h', 'a', 'l', 'o', '-', 'e', 'm', 'p', 't', 'y', '-', 'm', 'e', 'r', 'k', 'l', 'e', '-', 'v', '1'};
        return sha256_hex(domain);
    }
    std::vector<Sha256Digest> level;
    level.reserve(hashes.size());
    for (const auto& hash : hashes) level.push_back(hex_to_sha256_digest(hash));
    while (level.size() > 1) {
        if (level.size() % 2 != 0) level.push_back(level.back());
        std::vector<Sha256Digest> next;
        next.reserve(level.size() / 2);
        for (std::size_t i = 0; i < level.size(); i += 2) {
            next.push_back(sha256_merkle_parent(level[i], level[i + 1]));
        }
        level = std::move(next);
    }
    return digest_to_hex(level.front());
}

std::string logical_root(const halo::json& files, const halo::json& directories) {
    std::map<std::string, std::string> rows;
    const auto add_row = [&](const std::string& path, const std::string& size, const std::string& hash) {
        std::string row("halo-logical-v1\0", 16);
        row += path;
        row.push_back('\0');
        row += size;
        row.push_back('\0');
        row += hash;
        if (!rows.emplace(path, sha256_hex(bytes_of(row))).second) {
            throw std::runtime_error("duplicate logical manifest path: " + path);
        }
    };
    for (const auto& file : files) {
        add_row(file.at("path").get<std::string>(), std::to_string(file.at("size").get<std::uint64_t>()),
                file.at("sha256").get<std::string>());
    }
    for (const auto& directory : directories) add_row(directory.at("path").get<std::string>(), "dir", "");
    std::vector<std::string> hashes;
    hashes.reserve(rows.size());
    for (const auto& [path, hash] : rows) {
        (void)path;
        hashes.push_back(hash);
    }
    return merkle_root(hashes);
}


#ifdef HALO_HAS_DET_CODEC
// Persistent deterministic session: HLN6 reset-block coding is CPU-only in
// HDET1 Level 0 and reuses the pinned GGUF/model build for every chunk.
static halo::hdet1::DetSession* g_det_session = nullptr;
static std::string g_det_model_path;
static halo::hdet1::DetSession* det_session(const LlmOptions& options) {
    if (options.model_path.empty()) throw std::runtime_error("--model is required for --codec llm-ac-det");
    if (!g_det_session || g_det_model_path != options.model_path) {
        g_det_session = new halo::hdet1::DetSession();
        g_det_session->load(options.model_path);
        g_det_model_path = options.model_path;
    }
    return g_det_session;
}
#endif

std::string llm_codec_required_message(const char* codec) {
    return std::string("--model is required for --codec ") + codec;
}
#ifdef HALO_HAS_DET_CODEC
// HSEM1 (opt-in `pack --hsem`): the HLN6 pass hands its hidden states to a Pooler;
// the pooled passages are kept per encoded unit (chunk or solid group) hash until
// pack_archive writes the section. HLN6 bytes are identical with or without it.
struct HsemCollector {
    bool enabled = false;
    int tap = -1;
    std::mutex mu;
    std::map<std::string, std::vector<halo::hsem::PooledPassage>> units;
};
static HsemCollector g_hsem;
// Per-file byte ranges of the solid group currently being encoded (so passages never span files).
static thread_local const std::vector<halo::hsem::ByteRange>* t_hsem_docs = nullptr;
#endif

std::vector<std::uint8_t> encode_det_payload(const std::vector<std::uint8_t>& raw, const LlmOptions& options) {
    if (options.model_path.empty()) throw std::runtime_error(llm_codec_required_message("llm-ac-det"));
#ifdef HALO_HAS_DET_CODEC
    const int block = options.block > 0 ? options.block : 1024;
    if (g_hsem.enabled) {
        auto* session = det_session(options);
        halo::hsem::Pooler pooler(*session, raw, t_hsem_docs ? *t_hsem_docs : std::vector<halo::hsem::ByteRange>{}, g_hsem.tap);
        auto blob = options.hdet2
            ? halo::hdet1::hln7_encode_bytes(*session, raw, block, options.online_adapt, &pooler, options.quarot_kv)
            : halo::hdet1::hln6_encode_bytes(*session, raw, block, &pooler);
        auto pooled = pooler.finish();
        std::lock_guard<std::mutex> lock(g_hsem.mu);
        g_hsem.units[sha256_hex(raw)] = std::move(pooled);
        return blob;
    }
    if (options.hdet2) return halo::hdet1::hln7_encode_bytes(*det_session(options), raw, block, options.online_adapt, nullptr, options.quarot_kv);
    return halo::hdet1::hln6_encode_bytes(*det_session(options), raw, block);
#else
    (void)raw;
    throw std::runtime_error("llm-ac-det requires native HDET1 codec support");
#endif
}

std::vector<std::uint8_t> decode_det_payload(const std::vector<std::uint8_t>& payload, const LlmOptions& options) {
    if (options.model_path.empty()) throw std::runtime_error("llm-ac-det archive requires model metadata");
    verify_model_hash(options);
#ifdef HALO_HAS_DET_CODEC
    const int block = options.block > 0 ? options.block : 1024;
    return halo::hdet1::hln6_decode_bytes(*det_session(options), payload, block);
#else
    (void)payload;
    throw std::runtime_error("llm-ac-det requires native HDET1 codec support");
#endif
}

std::vector<std::uint8_t> decode_det_payload_range(const std::vector<std::uint8_t>& payload, const LlmOptions& options, std::uint64_t offset, std::uint64_t size) {
    if (options.model_path.empty()) throw std::runtime_error("llm-ac-det archive requires model metadata");
    verify_model_hash(options);
#ifdef HALO_HAS_DET_CODEC
    return halo::hdet1::hln7_decode_byte_range(*det_session(options), payload, offset, size);
#else
    (void)payload;
    (void)offset;
    (void)size;
    throw std::runtime_error("llm-ac-det requires native HDET1 codec support");
#endif
}

std::vector<std::uint8_t> encode_llm_payload(const std::vector<std::uint8_t>&, const LlmOptions&) {
    throw std::runtime_error("codec 4 (llm-ac) is reserved: it required the retired float llama lane; use codec 13 (llm-ac-det/HDET1) for new archives");
}

std::vector<std::uint8_t> decode_llm_payload(const std::vector<std::uint8_t>&, const LlmOptions&) {
    throw std::runtime_error("cannot decode reserved codec 4 (llm-ac): it required the retired float llama lane; HDET1 is not wire-compatible");
}

std::vector<std::uint8_t> encode_llm_routed_payload(const std::vector<std::vector<std::uint8_t>>&, const std::vector<std::string>&, const LlmOptions&) {
    throw std::runtime_error("codec 11 (llm-ac-hrr) is reserved: it required the retired float llama lane; use codec 13 (llm-ac-det/HDET1) for new archives");
}

std::vector<std::uint8_t> decode_llm_routed_payload(const std::vector<std::uint8_t>&, const LlmOptions&) {
    throw std::runtime_error("cannot decode reserved codec 11 (llm-ac-hrr): it required the retired float llama lane; HDET1 is not wire-compatible");
}

LlmOptions llm_options_from_metadata(const halo::json& metadata) {
    LlmOptions options;
    const auto model = metadata.value("model", halo::json::object());
    const auto llm = model.value("llm", halo::json::object());
    options.model_path = llm.value("model_path", std::string());
    options.model_sha256 = llm.value("model_sha256", std::string());
    options.ngl = llm.value("ngl", 99);
    options.ctx = llm.value("ctx", 1025);
    options.block = llm.value("block", 0);
    options.batch_width = llm.value("batch_width", 1);  // 0/absent => sequential decode (portable)
    options.route_tau = llm.value("route_tau", 0.55);
    options.prefix_context = llm.value("llm_context", std::string()) == "prefix";
    return options;
}

std::vector<std::uint8_t> deflate_encode(const std::vector<std::uint8_t>& raw) {
    return halo::zlib_encode(raw, 9);
}

std::vector<std::uint8_t> deflate_decode(const std::vector<std::uint8_t>& payload, std::size_t max_output) {
    return halo::zlib_decode(payload, max_output);
}

std::vector<std::uint8_t> zstd_encode(const std::vector<std::uint8_t>& raw, int level = 19) {
    return halo::zstd::compress(raw, {.level = level});
}

std::vector<std::uint8_t> zstd_encode_with_ref_prefix(const std::vector<std::uint8_t>& raw, const std::vector<std::uint8_t>& donor) {
    return halo::zstd::compress(raw, {.level = 19, .dictionary = donor, .raw_prefix = true});
}

std::vector<std::uint8_t> zstd_decode_with_ref_prefix(const std::vector<std::uint8_t>& payload, std::span<const std::uint8_t> donor, std::size_t raw_size) {
    auto out = halo::zstd::decompress(payload, {.max_output = raw_size, .dictionary = donor, .raw_prefix = true});
    if (out.size() != raw_size) throw std::runtime_error("zstd delta decoded size mismatch");
    return out;
}

std::vector<std::uint8_t> zstd_decode(const std::vector<std::uint8_t>& payload) {
    return halo::zstd::decompress(payload);
}

// Executable filter payload: bcj header (regions) followed by an ordinary zstd frame or
// xz stream of the filtered bytes. `regions` must describe `raw`; decode needs only the payload.
std::vector<std::uint8_t> bcj_encode(int codec, const std::vector<std::uint8_t>& raw,
                                     const std::vector<halo::bcj::Region>& regions, int zstd_level) {
    std::vector<std::uint8_t> filtered = raw;
    halo::bcj::encode(filtered, regions);
    {
        // The filter is exactly invertible by construction; verify so a violation can never reach an archive.
        auto check = filtered;
        halo::bcj::decode(check, regions);
        if (check != raw) throw std::logic_error("bcj roundtrip guard failed");
    }
    auto out = halo::bcj::serialize_header(regions);
    std::vector<std::uint8_t> inner;
    if (codec == kCodecBcjZstd) inner = zstd_encode(filtered, zstd_level);
    else if (codec == kCodecBcjXz) inner = halo::lzma::encode(filtered);
    else if (codec == kCodecBcjCm4) inner = halo::cm3::encode_cocob(filtered);
    else inner = halo::cm3::encode(filtered);
    out.insert(out.end(), inner.begin(), inner.end());
    return out;
}

std::vector<std::uint8_t> bcj_decode(int codec, const std::vector<std::uint8_t>& payload, std::size_t max_output) {
    std::size_t pos = 0;
    const auto regions = halo::bcj::parse_header(payload, pos);
    const std::span<const std::uint8_t> inner(payload.data() + pos, payload.size() - pos);
    auto data = codec == kCodecBcjZstd ? halo::zstd::decompress(inner)
              : codec == kCodecBcjXz   ? halo::lzma::decode(inner, {max_output})
              : codec == kCodecBcjCm4  ? halo::cm3::decode_cocob(inner)
                                       : halo::cm3::decode(inner);
    halo::bcj::decode(data, regions);
    return data;
}



std::optional<std::vector<std::string>> split_plain_csv_line(const std::string& line) {
    if (line.find('"') != std::string::npos || line.find('\r') != std::string::npos) return std::nullopt;
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (start <= line.size()) {
        const auto comma = line.find(',', start);
        if (comma == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    return fields;
}

std::optional<std::vector<std::vector<std::string>>> plain_csv_rows(const std::vector<std::uint8_t>& raw) {
    if (raw.size() < 1024 || !halo::is_probably_text(raw)) return std::nullopt;
    const std::string text(raw.begin(), raw.end());
    if (text.find('\0') != std::string::npos || text.find('\r') != std::string::npos || text.find('"') != std::string::npos) return std::nullopt;
    std::vector<std::vector<std::string>> rows;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto nl = text.find('\n', start);
        const auto end = nl == std::string::npos ? text.size() : nl;
        if (end == start && nl != std::string::npos && end + 1 == text.size()) break;
        auto fields = split_plain_csv_line(text.substr(start, end - start));
        if (!fields || fields->size() < 2) return std::nullopt;
        rows.push_back(std::move(*fields));
        if (nl == std::string::npos) break;
        start = nl + 1;
    }
    if (rows.size() < 4) return std::nullopt;
    const auto cols = rows.front().size();
    for (const auto& row : rows) {
        if (row.size() != cols) return std::nullopt;
    }
    return rows;
}

std::vector<std::uint8_t> csv_column_frame(const std::vector<std::uint8_t>& raw, const std::vector<std::vector<std::string>>& rows) {
    const bool final_newline = !raw.empty() && raw.back() == '\n';
    std::vector<std::uint8_t> frame;
    frame.insert(frame.end(), {'H', 'C', 'S', 'V', '1'});
    frame.push_back(final_newline ? 1 : 0);
    append_u32_le(frame, static_cast<std::uint32_t>(rows.size()));
    append_u32_le(frame, static_cast<std::uint32_t>(rows.front().size()));
    for (std::size_t col = 0; col < rows.front().size(); ++col) {
        std::string joined;
        for (const auto& row : rows) {
            joined += row[col];
            joined.push_back('\n');
        }
        append_u32_le(frame, static_cast<std::uint32_t>(joined.size()));
        frame.insert(frame.end(), joined.begin(), joined.end());
    }
    return frame;
}

std::vector<std::uint8_t> csv_column_unframe(const std::vector<std::uint8_t>& frame) {
    if (frame.size() < 14 || std::string_view(reinterpret_cast<const char*>(frame.data()), 5) != "HCSV1") throw std::runtime_error("invalid csv-column frame");
    std::size_t pos = 5;
    const bool final_newline = frame[pos++] != 0;
    const auto rows = read_u32_le(frame, pos);
    const auto cols = read_u32_le(frame, pos);
    if (rows == 0 || cols == 0 || rows > 100000000 || cols > 100000) throw std::runtime_error("invalid csv-column dimensions");
    std::vector<std::vector<std::string>> columns(cols);
    for (std::uint32_t col = 0; col < cols; ++col) {
        const auto len = read_u32_le(frame, pos);
        if (len > frame.size() - pos) throw std::runtime_error("csv-column extent exceeds frame");
        std::string text(frame.begin() + static_cast<std::ptrdiff_t>(pos), frame.begin() + static_cast<std::ptrdiff_t>(pos + len));
        pos += len;
        columns[col].reserve(rows);
        std::size_t start = 0;
        for (std::uint32_t row = 0; row < rows; ++row) {
            const auto nl = text.find('\n', start);
            if (nl == std::string::npos) throw std::runtime_error("truncated csv-column values");
            columns[col].push_back(text.substr(start, nl - start));
            start = nl + 1;
        }
        if (start != text.size()) throw std::runtime_error("extra csv-column values");
    }
    if (pos != frame.size()) throw std::runtime_error("trailing csv-column bytes");
    std::string out;
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t col = 0; col < cols; ++col) {
            if (col != 0) out.push_back(',');
            out += columns[col][row];
        }
        if (final_newline || row + 1 < rows) out.push_back('\n');
    }
    return {out.begin(), out.end()};
}

bool csv_column_candidate(const std::vector<std::uint8_t>& raw) {
    if (raw.size() < 1024 || !halo::is_probably_text(raw)) return false;
    std::size_t rows = 0;
    std::size_t expected_cols = 0;
    std::size_t cols = 1;
    bool saw_comma = false;
    bool line_has_bytes = false;
    for (const auto byte : raw) {
        if (byte == '"' || byte == '\r' || byte == 0) return false;
        if (byte == ',') {
            ++cols;
            saw_comma = true;
            line_has_bytes = true;
        } else if (byte == '\n') {
            if (expected_cols == 0) {
                expected_cols = cols;
                if (expected_cols < 2) return false;
            } else if (cols != expected_cols) {
                return false;
            }
            ++rows;
            cols = 1;
            line_has_bytes = false;
        } else {
            line_has_bytes = true;
        }
    }
    if (line_has_bytes) {
        if (expected_cols == 0) expected_cols = cols;
        else if (cols != expected_cols) return false;
        ++rows;
    }
    return saw_comma && rows >= 4 && expected_cols >= 2;
}

std::vector<std::uint8_t> csv_column_zstd_encode(const std::vector<std::uint8_t>& raw, int level = 19) {
    auto rows = plain_csv_rows(raw);
    if (!rows) throw std::runtime_error("not a plain CSV column candidate");
    auto frame = csv_column_frame(raw, *rows);
    if (csv_column_unframe(frame) != raw) throw std::runtime_error("csv-column roundtrip guard failed");
    return zstd_encode(frame, level);
}

std::vector<std::uint8_t> csv_column_zstd_decode(const std::vector<std::uint8_t>& payload) {
    return csv_column_unframe(zstd_decode(payload));
}

std::vector<std::uint8_t> csv_column_xz_encode(const std::vector<std::uint8_t>& raw) {
    auto rows = plain_csv_rows(raw);
    if (!rows) throw std::runtime_error("not a plain CSV column candidate");
    auto frame = csv_column_frame(raw, *rows);
    if (csv_column_unframe(frame) != raw) throw std::runtime_error("csv-column roundtrip guard failed");
    return halo::lzma::encode(frame);
}

std::vector<std::uint8_t> csv_column_xz_decode(const std::vector<std::uint8_t>& payload) {
    return csv_column_unframe(halo::lzma::decode(payload));
}

struct JsonlColumnRows {
    std::vector<halo::json> rows;
    std::vector<std::string> keys;
    std::string colon_separator;
    std::string comma_separator;
};

std::string jsonl_row_line(const halo::json& row, const std::vector<std::string>& keys, std::string_view colon_separator, std::string_view comma_separator) {
    std::string out = "{";
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i != 0) out += comma_separator;
        out += halo::json(keys[i]).dump();
        out += colon_separator;
        out += row.at(keys[i]).dump();
    }
    out += "}";
    return out;
}

std::optional<JsonlColumnRows> jsonl_column_rows(const std::vector<std::uint8_t>& raw) {
    if (raw.size() < 1024 || !halo::is_probably_text(raw)) return std::nullopt;
    const std::string text(raw.begin(), raw.end());
    if (text.find('\0') != std::string::npos || text.find('\r') != std::string::npos) return std::nullopt;
    std::vector<halo::json> rows;
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto nl = text.find('\n', start);
        const auto end = nl == std::string::npos ? text.size() : nl;
        if (end == start && nl != std::string::npos && end + 1 == text.size()) break;
        const auto line = text.substr(start, end - start);
        if (line.empty()) return std::nullopt;
        try {
            auto row = halo::json::parse(line);
            if (!row.is_object()) return std::nullopt;
            rows.push_back(std::move(row));
            lines.push_back(line);
        } catch (...) {
            return std::nullopt;
        }
        if (nl == std::string::npos) break;
        start = nl + 1;
    }
    if (rows.size() < 4) return std::nullopt;
    std::vector<std::string> keys;
    for (const auto& item : rows.front().items()) keys.push_back(item.key());
    if (keys.empty()) return std::nullopt;
    for (const auto& row : rows) {
        if (row.size() != keys.size()) return std::nullopt;
        for (const auto& key : keys) {
            if (!row.contains(key)) return std::nullopt;
        }
    }
    const std::vector<std::pair<std::string, std::string>> styles = {
        {":", ","},
        {": ", ", "},
        {": ", ","},
        {":", ", "},
    };
    for (const auto& [colon_separator, comma_separator] : styles) {
        bool exact = true;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (jsonl_row_line(rows[i], keys, colon_separator, comma_separator) != lines[i]) {
                exact = false;
                break;
            }
        }
        if (exact) return JsonlColumnRows{std::move(rows), std::move(keys), colon_separator, comma_separator};
    }
    return std::nullopt;
}

std::vector<std::uint8_t> jsonl_column_frame(const std::vector<std::uint8_t>& raw, const JsonlColumnRows& parsed) {
    const bool final_newline = !raw.empty() && raw.back() == '\n';
    std::vector<std::uint8_t> frame;
    frame.insert(frame.end(), {'H', 'J', 'S', 'L', '2'});
    frame.push_back(final_newline ? 1 : 0);
    append_u32_le(frame, static_cast<std::uint32_t>(parsed.rows.size()));
    append_u32_le(frame, static_cast<std::uint32_t>(parsed.keys.size()));
    append_u32_le(frame, static_cast<std::uint32_t>(parsed.colon_separator.size()));
    frame.insert(frame.end(), parsed.colon_separator.begin(), parsed.colon_separator.end());
    append_u32_le(frame, static_cast<std::uint32_t>(parsed.comma_separator.size()));
    frame.insert(frame.end(), parsed.comma_separator.begin(), parsed.comma_separator.end());
    for (const auto& key : parsed.keys) {
        append_u32_le(frame, static_cast<std::uint32_t>(key.size()));
        frame.insert(frame.end(), key.begin(), key.end());
        std::string joined;
        for (const auto& row : parsed.rows) {
            joined += row.at(key).dump();
            joined.push_back('\n');
        }
        append_u32_le(frame, static_cast<std::uint32_t>(joined.size()));
        frame.insert(frame.end(), joined.begin(), joined.end());
    }
    return frame;
}

std::vector<std::uint8_t> jsonl_column_unframe(const std::vector<std::uint8_t>& frame) {
    if (frame.size() < 14) throw std::runtime_error("invalid jsonl-column frame");
    const std::string_view magic(reinterpret_cast<const char*>(frame.data()), 5);
    if (magic != "HJSL1" && magic != "HJSL2") throw std::runtime_error("invalid jsonl-column frame");
    std::size_t pos = 5;
    const bool final_newline = frame[pos++] != 0;
    const auto rows = read_u32_le(frame, pos);
    const auto cols = read_u32_le(frame, pos);
    if (rows == 0 || cols == 0 || rows > 100000000 || cols > 100000) throw std::runtime_error("invalid jsonl-column dimensions");
    std::string colon_separator = ":";
    std::string comma_separator = ",";
    if (magic == "HJSL2") {
        const auto colon_len = read_u32_le(frame, pos);
        if (colon_len > frame.size() - pos || colon_len > 16) throw std::runtime_error("jsonl-column colon separator exceeds frame");
        colon_separator.assign(frame.begin() + static_cast<std::ptrdiff_t>(pos), frame.begin() + static_cast<std::ptrdiff_t>(pos + colon_len));
        pos += colon_len;
        const auto comma_len = read_u32_le(frame, pos);
        if (comma_len > frame.size() - pos || comma_len > 16) throw std::runtime_error("jsonl-column comma separator exceeds frame");
        comma_separator.assign(frame.begin() + static_cast<std::ptrdiff_t>(pos), frame.begin() + static_cast<std::ptrdiff_t>(pos + comma_len));
        pos += comma_len;
    }
    std::vector<std::string> keys;
    std::vector<std::vector<halo::json>> columns;
    keys.reserve(cols);
    columns.reserve(cols);
    for (std::uint32_t col = 0; col < cols; ++col) {
        const auto key_len = read_u32_le(frame, pos);
        if (key_len > frame.size() - pos) throw std::runtime_error("jsonl-column key exceeds frame");
        std::string key(frame.begin() + static_cast<std::ptrdiff_t>(pos), frame.begin() + static_cast<std::ptrdiff_t>(pos + key_len));
        pos += key_len;
        const auto len = read_u32_le(frame, pos);
        if (len > frame.size() - pos) throw std::runtime_error("jsonl-column values exceed frame");
        std::string text(frame.begin() + static_cast<std::ptrdiff_t>(pos), frame.begin() + static_cast<std::ptrdiff_t>(pos + len));
        pos += len;
        std::vector<halo::json> values;
        values.reserve(rows);
        std::size_t start = 0;
        for (std::uint32_t row = 0; row < rows; ++row) {
            const auto nl = text.find('\n', start);
            if (nl == std::string::npos) throw std::runtime_error("truncated jsonl-column values");
            values.push_back(halo::json::parse(text.begin() + static_cast<std::ptrdiff_t>(start), text.begin() + static_cast<std::ptrdiff_t>(nl)));
            start = nl + 1;
        }
        if (start != text.size()) throw std::runtime_error("extra jsonl-column values");
        keys.push_back(std::move(key));
        columns.push_back(std::move(values));
    }
    if (pos != frame.size()) throw std::runtime_error("trailing jsonl-column bytes");
    std::string out;
    for (std::uint32_t row = 0; row < rows; ++row) {
        out.push_back('{');
        for (std::uint32_t col = 0; col < cols; ++col) {
            if (col != 0) out += comma_separator;
            out += halo::json(keys[col]).dump();
            out += colon_separator;
            out += columns[col][row].dump();
        }
        out.push_back('}');
        if (final_newline || row + 1 < rows) out.push_back('\n');
    }
    return {out.begin(), out.end()};
}

bool jsonl_column_candidate(const std::vector<std::uint8_t>& raw) {
    return jsonl_column_rows(raw).has_value();
}

std::vector<std::uint8_t> jsonl_column_xz_encode(const std::vector<std::uint8_t>& raw) {
    auto rows = jsonl_column_rows(raw);
    if (!rows) throw std::runtime_error("not an exact JSONL column candidate");
    auto frame = jsonl_column_frame(raw, *rows);
    if (jsonl_column_unframe(frame) != raw) throw std::runtime_error("jsonl-column roundtrip guard failed");
    return halo::lzma::encode(frame);
}

std::vector<std::uint8_t> jsonl_column_xz_decode(const std::vector<std::uint8_t>& payload) {
    return jsonl_column_unframe(halo::lzma::decode(payload));
}

std::vector<std::uint8_t> encode_payload(int codec, const std::vector<std::uint8_t>& raw, const LlmOptions& llm, int zstd_level) {
    if (codec == kCodecLlmAcHrr) {
        auto hrr = halo::hrr_embed_bytes(raw);
        if (!hrr) throw std::runtime_error("llm-ac-hrr requires HRR vector for payload");
        return encode_llm_routed_payload({raw}, {*hrr}, llm);
    }
    if (codec == kCodecLlmAcDet) return encode_det_payload(raw, llm);
    if (codec == kCodecLlmAc) return encode_llm_payload(raw, llm);
    if (codec == kCodecCsvColumnZstd) return csv_column_zstd_encode(raw, zstd_level);
    if (codec == kCodecCsvColumnXz) return csv_column_xz_encode(raw);
    if (codec == kCodecJsonlColumnXz) return jsonl_column_xz_encode(raw);
    if (codec == kCodecDeflate) return deflate_encode(raw);
    if (codec == kCodecZstd) return zstd_encode(raw, zstd_level);
    if (codec == kCodecXz) return halo::lzma::encode(raw);
    if (codec == kCodecBcjZstd || codec == kCodecBcjXz || codec == kCodecBcjCm3 || codec == kCodecBcjCm4) {
        return bcj_encode(codec, raw, halo::bcj::detect(raw), zstd_level);
    }
    if (codec == kCodecHvm) {
        static const auto program = halo::vm::hcm1_program();
        return halo::vm::encode_archive(program, halo::vm::ReferenceKind::builtin, raw);
    }
    if (codec == kCodecCm) return halo::cm::encode(raw);
    if (codec == kCodecCmPrimed) return primed_model().encode(raw);
    if (codec == kCodecCm2) return halo::cm2::encode(raw);
    if (codec == kCodecCm2Primed) return primed_model2().encode(raw);
    if (codec == kCodecCm3) return halo::cm3::encode(raw);
    if (codec == kCodecCm4) return halo::cm3::encode_cocob(raw);
    if (codec == kCodecCm3Primed) return primed_model3().encode(raw);
    if (codec == kCodecCm3Prior) return halo::cm3::encode_prior(raw);
    if (codec == kCodecRaw) return raw;
    if (codec == kCodecGgufWeight) return halo_native_gguf::encode_payload(raw);
    if (codec == kCodecSafetensorsWeight) return halo_native_safetensors::encode_payload(raw);
    if (const auto* bd = halo::bio_registry::find_by_id(codec); bd && bd->encode) return bd->encode(raw);
    throw std::runtime_error("unsupported encode codec");
}

std::vector<std::uint8_t> decode_payload(int codec, const std::vector<std::uint8_t>& payload, const LlmOptions& llm, std::size_t max_output) {
    if (codec == kCodecLlmAcHrr) return decode_llm_routed_payload(payload, llm);
    if (codec == kCodecLlmAcDet) return decode_det_payload(payload, llm);
    if (codec == kCodecLlmAc) return decode_llm_payload(payload, llm);
    if (codec == kCodecCsvColumnZstd) return csv_column_zstd_decode(payload);
    if (codec == kCodecCsvColumnXz) return csv_column_xz_decode(payload);
    if (codec == kCodecJsonlColumnXz) return jsonl_column_xz_decode(payload);
    if (codec == kCodecDeflate) return deflate_decode(payload, max_output);
    if (codec == kCodecZstd) return zstd_decode(payload);
    if (codec == kCodecXz) return halo::lzma::decode(payload, {max_output});
    if (codec == kCodecBcjZstd || codec == kCodecBcjXz || codec == kCodecBcjCm3 || codec == kCodecBcjCm4) {
        return bcj_decode(codec, payload, max_output);
    }
    if (codec == kCodecHvm) return halo::vm::decode_archive(payload);
    if (codec == kCodecCm) return halo::cm::decode(payload);
    if (codec == kCodecCmPrimed) {
        if (!g_prime) throw std::runtime_error("cm-primed requires --prime PATH");
        if (payload.size() >= 4 && std::equal(payload.begin(), payload.begin() + 4, "HCP1"))
            return halo::cm::decode_primed(payload, g_prime->bytes);
        return primed_model().decode(payload);
    }
    if (codec == kCodecCm2) return halo::cm2::decode(payload);
    if (codec == kCodecCm2Primed) return primed_model2().decode(payload);
    if (codec == kCodecCm3) return halo::cm3::decode(payload);
    if (codec == kCodecCm4) return halo::cm3::decode_cocob(payload);
    if (codec == kCodecCm3Primed) return primed_model3().decode(payload);
    if (codec == kCodecCm3Prior) return halo::cm3::decode_prior(payload);
    if (codec == kCodecPngStructure) return halo::png_structure::decode(payload);
    if (codec == kCodecContainerLane || codec == kCodecContainerCm3) return halo::container_lane::decode(payload);
    if (codec == kCodecRaw) return payload;
    if (codec == kCodecGgufWeight) return halo_native_gguf::decode_payload(payload);
    if (codec == kCodecSafetensorsWeight) return halo_native_safetensors::decode_payload(payload);
    if (const auto* bd = halo::bio_registry::find_by_id(codec); bd && bd->decode) return bd->decode(payload);
    throw std::runtime_error("unsupported decode codec");
}

int choose_codec(const std::vector<std::uint8_t>& raw, const std::string& requested, bool has_llm) {
    if (requested != "auto") return codec_id(requested);
    if (raw.size() >= 4 && std::string_view(reinterpret_cast<const char*>(raw.data()), 4) == "GGUF") return kCodecGgufWeight;
    if (raw.size() >= 8) {
        std::uint64_t header_len = 0;
        for (int i = 0; i < 8; ++i) header_len |= static_cast<std::uint64_t>(raw[i]) << (8 * i);
        if (header_len >= 2 && header_len <= raw.size() - 8 && raw[8] == '{') return kCodecSafetensorsWeight;
    }
    if (const auto* bd = halo::bio_registry::detect_bio(raw)) return bd->id;
    if (jsonl_column_candidate(raw)) return kCodecJsonlColumnXz;
    if (csv_column_candidate(raw)) return kCodecCsvColumnZstd;
    if (has_llm && halo::is_probably_text(raw)) return kCodecLlmAcDet;
    return kCodecZstd;
}

halo::json file_record(
    const InputEntry& entry,
    std::size_t raw_size,
    const std::string& hash,
    const halo::json& chunk_refs,
    const std::string& codec_layer,
    const halo::json& modality,
    const halo::json& ladder
) {
    halo::json record = {
        {"path", entry.archive_path},
        {"size", raw_size},
        {"sha256", hash},
        {"codec_layer", codec_layer},
        {"chunks", chunk_refs},
    };
    if (!modality.is_null()) record["modality"] = modality;
    if (!ladder.is_null()) record["media_ladder"] = ladder;
    return record;
}

std::vector<std::uint8_t> read_payload_at(const fs::path& archive, std::uint64_t offset, std::uint64_t size) {
    std::ifstream in(archive, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + archive.string());
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(size));
    if (!payload.empty()) in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (in.gcount() != static_cast<std::streamsize>(payload.size())) throw std::runtime_error("truncated payload");
    return payload;
}

void copy_prefix(const fs::path& source, const fs::path& target, std::uint64_t bytes) {
    std::ifstream in(source, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open source archive: " + source.string());
    std::ofstream out(target, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open output archive: " + target.string());
    std::array<char, 65536> buffer{};
    std::uint64_t remaining = bytes;
    while (remaining != 0) {
        const auto want = static_cast<std::streamsize>(std::min<std::uint64_t>(remaining, buffer.size()));
        in.read(buffer.data(), want);
        if (in.gcount() != want) throw std::runtime_error("source archive ended before metadata offset");
        out.write(buffer.data(), want);
        remaining -= static_cast<std::uint64_t>(want);
    }
    out.close();
    if (!out) throw std::runtime_error("write failed (disk full?): " + target.string());
}

halo::json signatureless_metadata(halo::json metadata) {
    for (auto it = metadata.begin(); it != metadata.end();) {
        if (it.key().rfind("_", 0) == 0) it = metadata.erase(it);
        else ++it;
    }
    auto integrity = metadata.value("integrity", halo::json::object());
    if (integrity.is_object()) integrity.erase("signatures");
    metadata["integrity"] = integrity;
    return metadata;
}

std::vector<std::uint8_t> canonical_metadata_bytes(const halo::json& metadata) {
    return bytes_of(signatureless_metadata(metadata).dump());
}

halo::crypto::Ed25519Key load_private_key(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open private key: " + path.string());
    const std::string pem{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    return halo::crypto::ed25519_parse_private_pem(pem);
}

void ed25519_verify(const std::vector<std::uint8_t>& public_der, const std::vector<std::uint8_t>& signature, const std::vector<std::uint8_t>& payload) {
    const auto key = halo::crypto::ed25519_parse_public_der(public_der);
    if (!halo::crypto::ed25519_verify(key, signature, payload))
        throw std::runtime_error("signature verification failed");
}

halo::json create_signature(const halo::json& metadata, const fs::path& private_key) {
    const auto key = load_private_key(private_key);
    const auto signed_payload = canonical_metadata_bytes(metadata);
    const auto signed_bytes = halo::crypto::ed25519_sign(key, signed_payload);
    const std::vector<std::uint8_t> signature(signed_bytes.begin(), signed_bytes.end());
    const auto public_der = halo::crypto::ed25519_public_der(halo::crypto::ed25519_public_key(key));
    return {
        {"algorithm", "Ed25519"},
        {"signed_scope", "canonical metadata without integrity.signatures"},
        {"signed_sha256", sha256_hex(signed_payload)},
        {"public_key_der_base64", halo::base64_encode(public_der)},
        {"public_key_sha256", sha256_hex(public_der)},
        {"signature_base64", halo::base64_encode(signature)},
    };
}

std::vector<std::string> verify_signatures(const halo::json& metadata) {
    std::vector<std::string> errors;
    const auto integrity = metadata.value("integrity", halo::json::object());
    const auto signatures = integrity.value("signatures", halo::json::array());
    if (!signatures.is_array()) return {"integrity.signatures must be a list"};
    const auto signed_payload = canonical_metadata_bytes(metadata);
    const auto signed_hash = sha256_hex(signed_payload);
    std::size_t index = 0;
    for (const auto& entry : signatures) {
        try {
            if (!entry.is_object()) throw std::runtime_error("signature entry is not an object");
            if (entry.value("algorithm", std::string()) != "Ed25519") throw std::runtime_error("unsupported signature algorithm: " + entry.value("algorithm", std::string()));
            if (entry.value("signed_sha256", std::string()) != signed_hash) throw std::runtime_error("signed metadata hash mismatch");
            const auto public_der = halo::base64_decode(entry.value("public_key_der_base64", std::string()));
            if (sha256_hex(public_der) != entry.value("public_key_sha256", std::string())) throw std::runtime_error("public key fingerprint mismatch");
            const auto signature = halo::base64_decode(entry.value("signature_base64", std::string()));
            ed25519_verify(public_der, signature, signed_payload);
        } catch (const std::exception& exc) {
            errors.push_back("signature " + std::to_string(index) + ": " + exc.what());
        }
        ++index;
    }
    return errors;
}

void write_header_at_start(std::fstream& io, const halo::HaloHeader& header) {
    const auto raw_header = halo::encode_header(header);
    io.seekp(0);
    io.write(reinterpret_cast<const char*>(raw_header.data()), static_cast<std::streamsize>(raw_header.size()));
}

halo::json parity_meta_json(const ParityMeta& meta) {
    return {
        {"offset", meta.offset},
        {"stored_size", meta.stored_size},
        {"payload_sha256", meta.payload_sha256},
    };
}

ParityMeta write_parity_payload(std::fstream& out, const std::vector<std::uint8_t>& payload) {
    const auto offset = static_cast<std::uint64_t>(out.tellp());
    if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return {offset, payload.size(), sha256_hex(payload)};
}

halo::json disabled_recovery_index() {
    return {
        {"enabled", false},
        {"kind", nullptr},
        {"scope", "encoded chunk payloads"},
        {"group_size", 4},
        {"parity_symbols", 0},
        {"groups", halo::json::array()},
    };
}

halo::json write_recovery_groups(
    std::fstream& out,
    const std::vector<std::string>& chunk_order,
    const std::map<std::string, std::vector<std::uint8_t>>& encoded_payloads
) {
    auto append_rs_groups = [&](halo::json& groups, std::size_t range_begin, std::size_t range_end) {
        constexpr std::size_t rs_group_size = 4;
        for (std::size_t start = range_begin; start < range_end; start += rs_group_size) {
            const auto end = std::min(start + rs_group_size, range_end);
            if (end - start == 1) {
                // A solid archive or a trailing singleton still needs recovery.
                // One P copy suffices; a duplicate Q copy adds no repair power.
                const auto& hash = chunk_order[start];
                const auto& payload = encoded_payloads.at(hash);
                const auto parity = write_parity_payload(out, payload);
                groups.push_back({
                    {"chunks", halo::json::array({hash})},
                    {"payload_lengths", {{hash, payload.size()}}},
                    {"parity", parity_meta_json(parity)},
                    {"max_recoverable_chunks", 1},
                });
                continue;
            }
            std::vector<std::string> group_hashes(chunk_order.begin() + static_cast<std::ptrdiff_t>(start), chunk_order.begin() + static_cast<std::ptrdiff_t>(end));
            std::vector<std::vector<std::uint8_t>> payloads;
            std::size_t width = 0;
            halo::json payload_lengths = halo::json::object();
            for (const auto& hash : group_hashes) {
                const auto& payload = encoded_payloads.at(hash);
                payloads.push_back(payload);
                width = std::max(width, payload.size());
                payload_lengths[hash] = payload.size();
            }
            const auto parity_p = halo::xor_padded(payloads, width);
            const auto parity_p_meta = write_parity_payload(out, parity_p);
            const auto parity_q = halo::weighted_padded(payloads, width);
            const auto parity_q_meta = write_parity_payload(out, parity_q);
            groups.push_back({
                {"chunks", group_hashes},
                {"payload_lengths", payload_lengths},
                {"parity", parity_meta_json(parity_p_meta)},
                {"parity_q", parity_meta_json(parity_q_meta)},
                {"max_recoverable_chunks", 2},
            });
        }
    };

    halo::json groups = halo::json::array();

    // Estimate unstriped parity bytes; when total payload >= 1 MiB and unstriped parity would
    // exceed 45% (e.g. a multi-model vault with unequal chunk sizes), slice chunks into uniform
    // fixed-size stripes so LRC(16,12,6) delivers flat ~34% overhead and surgical stripe repair.
    std::uint64_t total_payload_bytes = 0;
    std::uint64_t max_chunk_bytes = 0;
    for (const auto& hash : chunk_order) {
        const auto sz = encoded_payloads.at(hash).size();
        total_payload_bytes += sz;
        if (sz > max_chunk_bytes) max_chunk_bytes = sz;
    }
    const bool use_striped_lrc =
        (total_payload_bytes >= 1024ull * 1024ull) &&
        (chunk_order.size() < halo::kLrcMaxData || max_chunk_bytes * chunk_order.size() > total_payload_bytes * 145ull / 100ull);

    if (use_striped_lrc) {
        constexpr std::size_t kMinStripe = 64u * 1024u;
        constexpr std::size_t kMaxStripe = 4u * 1024u * 1024u;
        std::size_t stripe_size = static_cast<std::size_t>((total_payload_bytes + 11ull) / 12ull);
        if (stripe_size < kMinStripe) stripe_size = kMinStripe;
        if (stripe_size > kMaxStripe) stripe_size = kMaxStripe;

        struct StripeRef {
            std::string chunk_hash;
            std::size_t offset = 0;
            std::size_t size = 0;
            std::string sha256;
            std::vector<std::uint8_t> data;
        };
        std::vector<StripeRef> stripes;
        for (const auto& hash : chunk_order) {
            const auto& payload = encoded_payloads.at(hash);
            if (payload.empty()) continue;
            for (std::size_t off = 0; off < payload.size(); off += stripe_size) {
                const std::size_t len = std::min(stripe_size, payload.size() - off);
                std::vector<std::uint8_t> slice(
                    payload.begin() + static_cast<std::ptrdiff_t>(off),
                    payload.begin() + static_cast<std::ptrdiff_t>(off + len)
                );
                const std::string h = sha256_hex(slice);
                stripes.push_back({hash, off, len, h, std::move(slice)});
            }
        }
        // Group stripes into LRC(16,12,6) groups of 6..12 stripes (or evenly split tail so every
        // group has >= 6 stripes whenever stripes.size() >= 6).
        std::size_t start = 0;
        while (start < stripes.size()) {
            const std::size_t rem = stripes.size() - start;
            std::size_t count = std::min<std::size_t>(halo::kLrcMaxData, rem);
            if (rem > halo::kLrcMaxData && rem < halo::kLrcMaxData + 6u) {
                count = rem / 2u;  // e.g. 15 -> 7 + 8, both >= 6 for full LRC!
            }
            const std::size_t end = start + count;
            std::vector<std::vector<std::uint8_t>> payloads;
            payloads.reserve(count);
            halo::json stripe_metas = halo::json::array();
            for (std::size_t i = start; i < end; ++i) {
                stripe_metas.push_back({
                    {"chunk", stripes[i].chunk_hash},
                    {"offset", stripes[i].offset},
                    {"size", stripes[i].size},
                    {"sha256", stripes[i].sha256},
                });
                payloads.push_back(std::move(stripes[i].data));
            }
            if (count >= 6u) {
                const auto parities = halo::lrc_encode(payloads);
                const auto l0_meta = write_parity_payload(out, parities.l0);
                const auto l1_meta = write_parity_payload(out, parities.l1);
                const auto g0_meta = write_parity_payload(out, parities.g0);
                const auto g1_meta = write_parity_payload(out, parities.g1);
                groups.push_back({
                    {"scheme", "lrc-striped-16-12-6"},
                    {"stripes", stripe_metas},
                    {"local_a_count", parities.local_a_count},
                    {"parity_l0", parity_meta_json(l0_meta)},
                    {"parity_l1", parity_meta_json(l1_meta)},
                    {"parity_g0", parity_meta_json(g0_meta)},
                    {"parity_g1", parity_meta_json(g1_meta)},
                    {"max_recoverable_stripes", 3},
                });
            } else {
                std::size_t width = 0;
                for (const auto& p : payloads) width = std::max(width, p.size());
                const auto p_meta = write_parity_payload(out, halo::xor_padded(payloads, width));
                const auto q_meta = write_parity_payload(out, halo::weighted_padded(payloads, width));
                groups.push_back({
                    {"scheme", "rs-striped-gf256"},
                    {"stripes", stripe_metas},
                    {"parity", parity_meta_json(p_meta)},
                    {"parity_q", parity_meta_json(q_meta)},
                    {"max_recoverable_stripes", 2},
                });
            }
            start = end;
        }
        return {
            {"enabled", true},
            {"kind", "lrc-striped-gf256-v1"},
            {"scheme", "lrc-striped-16-12-6"},
            {"scope", "striped encoded chunk payloads"},
            {"stripe_bytes", stripe_size},
            {"group_size", halo::kLrcMaxData},
            {"locality", halo::kLrcMaxLocality},
            {"parity_symbols", 4},
            {"groups", groups},
        };
    }

    if (chunk_order.size() < halo::kLrcMinAdaptiveChunks) {
        append_rs_groups(groups, 0, chunk_order.size());
        return {
            {"enabled", true},
            {"kind", "reed-solomon-gf256-v1"},
            {"scope", "encoded chunk payloads"},
            {"group_size", 4},
            {"parity_symbols", std::min<std::size_t>(2, chunk_order.size())},
            {"groups", groups},
        };
    }

    // Adaptive LRC(16, 12, r=6): 33.3% parity overhead at k=12, 3-chunk burst tolerance,
    // and r<=6 local single-chunk repair. Trailing remainders of 1..5 chunks use RS(k+2, k)
    // so parity storage is never worse than legacy RS.
    for (std::size_t start = 0; start < chunk_order.size();) {
        const auto rem = chunk_order.size() - start;
        if (rem < 6) {
            append_rs_groups(groups, start, chunk_order.size());
            break;
        }
        const auto count = std::min<std::size_t>(halo::kLrcMaxData, rem);
        const auto end = start + count;
        std::vector<std::string> group_hashes(chunk_order.begin() + static_cast<std::ptrdiff_t>(start), chunk_order.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<std::vector<std::uint8_t>> payloads;
        payloads.reserve(count);
        halo::json payload_lengths = halo::json::object();
        for (const auto& hash : group_hashes) {
            const auto& payload = encoded_payloads.at(hash);
            payloads.push_back(payload);
            payload_lengths[hash] = payload.size();
        }
        const auto parities = halo::lrc_encode(payloads);
        const auto l0_meta = write_parity_payload(out, parities.l0);
        const auto l1_meta = write_parity_payload(out, parities.l1);
        const auto g0_meta = write_parity_payload(out, parities.g0);
        const auto g1_meta = write_parity_payload(out, parities.g1);
        groups.push_back({
            {"scheme", "lrc-16-12-6"},
            {"chunks", group_hashes},
            {"local_a_count", parities.local_a_count},
            {"payload_lengths", payload_lengths},
            {"parity_l0", parity_meta_json(l0_meta)},
            {"parity_l1", parity_meta_json(l1_meta)},
            {"parity_g0", parity_meta_json(g0_meta)},
            {"parity_g1", parity_meta_json(g1_meta)},
            {"max_recoverable_chunks", 3},
        });
        start = end;
    }
    return {
        {"enabled", true},
        {"kind", "lrc-gf256-v1"},
        {"scheme", "lrc-16-12-6"},
        {"scope", "encoded chunk payloads"},
        {"group_size", halo::kLrcMaxData},
        {"locality", halo::kLrcMaxLocality},
        {"parity_symbols", 4},
        {"groups", groups},
    };
}

ContextMeta write_context_block(
    std::fstream& out,
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& entries,
    const EncryptionContext& encryption_context
) {
    auto block = halo::build_context(entries);
    if (!block) return {};
    const auto text = block->value("data", std::string());
    std::vector<std::uint8_t> raw(text.begin(), text.end());
    auto [payload, payload_encryption] = encrypt_context_payload(encryption_context, raw);
    const auto offset = static_cast<std::uint64_t>(out.tellp());
    if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    block->erase("data");
    (*block)["enabled"] = true;
    (*block)["offset"] = offset;
    (*block)["stored_size"] = payload.size();
    (*block)["codec"] = kCodecRaw;
    (*block)["codec_name"] = "raw";
    (*block)["encrypted"] = encryption_context.enabled;
    (*block)["encryption"] = payload_encryption;
    (*block)["payload_sha256"] = sha256_hex(payload);
    return {true, *block};
}

halo::json disabled_trailing_index() {
    return {
        {"enabled", false},
        {"deferred", true},
        {"build_command", "halo_archive_cli index ARCHIVE.halo OUT.halo"},
    };
}

halo::json write_binary_section(
    std::fstream& out,
    const std::string& name,
    const std::string& codec,
    const std::vector<std::uint8_t>& payload
) {
    const auto offset = static_cast<std::uint64_t>(out.tellp());
    if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return {
        {"name", name},
        {"offset", offset},
        {"stored_size", payload.size()},
        {"codec", codec},
        {"payload_sha256", sha256_hex(payload)},
    };
}

halo::HidxPostings build_hidx_postings(
    const std::map<std::string, std::map<std::string, int>>& terms,
    const std::map<std::string, std::uint32_t>& path_doc_ids
) {
    halo::HidxPostings postings;
    for (const auto& [term, path_counts] : terms) {
        auto& term_postings = postings[term];
        for (const auto& [path, count] : path_counts) {
            const auto doc = path_doc_ids.find(path);
            if (doc == path_doc_ids.end()) throw std::runtime_error("index term references unknown archive path: " + path);
            term_postings[doc->second] = count;
        }
    }
    return postings;
}

std::uint64_t stored_payload_bytes(const std::map<std::string, ChunkRecord>& chunks) {
    std::uint64_t total = 0;
    for (const auto& [hash, chunk] : chunks) {
        (void)hash;
        total += chunk.stored_size;
    }
    return total;
}

std::uint64_t stored_payload_bytes(const halo::json& chunks) {
    std::uint64_t total = 0;
    if (!chunks.is_object()) return total;
    for (const auto& item : chunks.items()) {
        if (item.value().is_object()) total += item.value().value("stored_size", 0ULL);
    }
    return total;
}

bool hidx_budget_noise_term(std::string_view term) {
    std::size_t alpha = 0;
    std::size_t digit = 0;
    std::size_t separators = 0;
    for (const unsigned char ch : term) {
        if (std::isalpha(ch)) ++alpha;
        else if (std::isdigit(ch)) ++digit;
        else if (ch == '_' || ch == '.') ++separators;
    }
    if (alpha == 0) return true;
    if (digit > alpha) return true;
    if (term.size() > 48 && digit != 0) return true;
    if (separators >= 2 && term.size() > 24) return true;
    return false;
}

halo::json enforce_hidx_budget(
    halo::HidxPostings& postings,
    std::uint32_t doc_count,
    std::uint64_t payload_bytes,
    std::uint64_t budget_percent,
    std::uint64_t budget_floor
) {
    const auto percent_budget_bytes = (payload_bytes * budget_percent) / 100;
    const auto budget_bytes = std::max(percent_budget_bytes, budget_floor);
    auto encoded_size = halo::encode_hidx_section(postings, doc_count).size();
    std::size_t removed_terms = 0;
    std::size_t pruned_postings = 0;

    if (budget_bytes == 0) {
        removed_terms = postings.size();
        postings.clear();
        encoded_size = halo::encode_hidx_section(postings, doc_count).size();
    }

    if (encoded_size > budget_bytes && !postings.empty()) {
        static const std::set<std::string> stopwords = {
            "and", "are", "but", "can", "for", "from", "has", "have", "into", "not",
            "that", "the", "this", "with", "you", "your"
        };
        for (auto it = postings.begin(); it != postings.end() && encoded_size > budget_bytes;) {
            if (it->first.size() < 3 || stopwords.count(it->first) != 0 || hidx_budget_noise_term(it->first)) {
                it = postings.erase(it);
                ++removed_terms;
            } else {
                ++it;
            }
        }
        encoded_size = halo::encode_hidx_section(postings, doc_count).size();
    }

    for (std::size_t keep_limit : {16ULL, 8ULL, 5ULL}) {
        if (encoded_size <= budget_bytes || postings.empty()) break;
        for (auto& [term, docs] : postings) {
            (void)term;
            if (docs.size() <= keep_limit) continue;
            std::vector<std::pair<std::uint32_t, int>> ranked(docs.begin(), docs.end());
            std::sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) {
                if (lhs.second != rhs.second) return lhs.second > rhs.second;
                return lhs.first < rhs.first;
            });
            halo::HidxPostings::mapped_type trimmed;
            for (std::size_t i = 0; i < keep_limit && i < ranked.size(); ++i) trimmed[ranked[i].first] = ranked[i].second;
            pruned_postings += docs.size() - trimmed.size();
            docs = std::move(trimmed);
        }
        encoded_size = halo::encode_hidx_section(postings, doc_count).size();
    }

    const auto remove_low_value_terms = [&](bool allow_domain_terms) {
        std::vector<std::pair<std::string, std::uint64_t>> costs;
        costs.reserve(postings.size());
        for (const auto& [term, docs] : postings) {
            if (!allow_domain_terms && term.size() >= 6) continue;
            const bool identifier = term.find('_') != std::string::npos;
            const bool word = std::all_of(term.begin(), term.end(), [](unsigned char ch) {
                return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
            });
            // Score word/identifier quality and capped per-document frequency
            // per encoded byte, rather than preferring short spelling alone.
            const std::uint64_t quality = word && term.size() >= 8 && term.size() <= 24 ? 16 :
                ((identifier && term.size() <= 64) || (word && term.size() <= 24) ? 4 : 1);
            std::uint64_t occurrences = 0;
            for (const auto& [doc_id, count] : docs) {
                (void)doc_id;
                occurrences += static_cast<std::uint64_t>(count);
            }
            const auto frequency = 1 + std::min<std::uint64_t>(16, docs.empty() ? 0 : occurrences / docs.size());
            const auto cost = static_cast<std::uint64_t>(term.size()) + 2 * docs.size() + 1;
            const auto value = quality * frequency * (std::min<std::size_t>(docs.size(), 8) + 1) * 1024 / cost;
            costs.push_back({term, value});
        }
        std::sort(costs.begin(), costs.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.second != rhs.second) return lhs.second < rhs.second;
            return lhs.first < rhs.first;
        });
        std::size_t erased_since_check = 0;
        const auto check_stride = std::max<std::size_t>(1, std::min<std::size_t>(64, postings.size() / 16));
        for (const auto& [term, cost] : costs) {
            (void)cost;
            if (encoded_size <= budget_bytes) break;
            if (postings.erase(term) != 0) {
                ++removed_terms;
                ++erased_since_check;
            }
            if (erased_since_check >= check_stride) {
                encoded_size = halo::encode_hidx_section(postings, doc_count).size();
                erased_since_check = 0;
            }
        }
        encoded_size = halo::encode_hidx_section(postings, doc_count).size();
    };

    if (encoded_size > budget_bytes && !postings.empty()) {
        remove_low_value_terms(false);
    }

    if (encoded_size > budget_bytes && !postings.empty()) {
        remove_low_value_terms(true);
    }

    return {
        {"enabled", true},
        {"payload_bytes", payload_bytes},
        {"max_percent", budget_percent},
        {"percent_budget_bytes", percent_budget_bytes},
        {"floor_bytes", budget_floor},
        {"budget_bytes", budget_bytes},
        {"stored_bytes", encoded_size},
        {"removed_terms", removed_terms},
        {"pruned_postings", pruned_postings},
        {"remaining_terms", postings.size()},
        {"within_budget", encoded_size <= budget_bytes},
    };
}

std::vector<std::string> active_profiles(const PackOptions& options) {
    if (options.profile == "archive" || options.profile == "max") return {"archive"};
    if (options.profile == "dataset") return {"archive", "dataset"};
    if (options.profile == "checkpoint") return {"archive", "checkpoint"};
    throw std::runtime_error("unsupported profile: " + options.profile);
}

halo::json profiles_json(const std::vector<std::string>& profiles) {
    halo::json out = halo::json::array();
    for (const auto& profile : profiles) out.push_back(profile);
    return out;
}

std::vector<halo::FileEntry> profile_file_entries(const halo::json& files) {
    std::vector<halo::FileEntry> entries;
    if (!files.is_array()) return entries;
    entries.reserve(files.size());
    for (const auto& file : files) {
        halo::FileEntry entry;
        entry.path = file.value("path", std::string());
        entry.size = file.value("size", 0ULL);
        entry.sha256 = file.value("sha256", std::string());
        entry.chunk_count = file.value("chunks", halo::json::array()).size();
        entry.fidelity = file.value("fidelity", std::string("L4"));
        entries.push_back(std::move(entry));
    }
    return entries;
}

std::vector<halo::HrrEntry> build_hrr_chunk_entries(
    const std::map<std::string, std::string>& hrr_chunk_vectors,
    const std::vector<std::string>& chunk_order
) {
    std::map<std::string, std::uint32_t> chunk_ids;
    for (std::size_t i = 0; i < chunk_order.size(); ++i) chunk_ids[chunk_order[i]] = static_cast<std::uint32_t>(i);

    std::vector<halo::HrrEntry> entries;
    entries.reserve(hrr_chunk_vectors.size());
    for (const auto& [hash, vector_hex] : hrr_chunk_vectors) {
        const auto chunk = chunk_ids.find(hash);
        if (chunk == chunk_ids.end()) throw std::runtime_error("HRR chunk vector references unknown chunk: " + hash);
        entries.push_back({chunk->second, hex_to_bytes(vector_hex)});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) { return lhs.id < rhs.id; });
    return entries;
}

std::vector<halo::HrrEntry> build_hrr_file_entries(
    const std::map<std::string, std::string>& hrr_file_bundles,
    const std::map<std::string, std::uint32_t>& path_doc_ids
) {
    std::vector<halo::HrrEntry> entries;
    entries.reserve(hrr_file_bundles.size());
    for (const auto& [path, vector_hex] : hrr_file_bundles) {
        const auto doc = path_doc_ids.find(path);
        if (doc == path_doc_ids.end()) throw std::runtime_error("HRR file vector references unknown archive path: " + path);
        entries.push_back({doc->second, hex_to_bytes(vector_hex)});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& lhs, const auto& rhs) { return lhs.id < rhs.id; });
    return entries;
}

halo::json hidx_trailing_index_reference(const halo::json& postings_section, const halo::json& hrr_section) {
    return {
        {"enabled", true},
        {"kind", "hidx4+hrr1"},
        {"postings_section", postings_section},
        {"hrr_section", hrr_section},
    };
}

halo::json llm_metadata(const PackOptions& options, const std::string& model_sha256) {
    if (options.llm.model_path.empty()) return {{"enabled", false}};
    const std::string container_codec = options.llm.hdet2 ? "native-hln7-det" : "native-hln6-det";
    return {
        {"enabled", true},
        {"backend", "standalone-hdet1-level1"},
        {"container_codec", container_codec},
        {"model_path", options.llm.model_path},
        {"model_sha256", model_sha256},
        {"ngl", options.llm.ngl},
        {"ctx", options.llm.ctx},
        {"block", options.llm.block},
        {"batch_width", options.llm.batch_width},
        {"route_tau", options.llm.route_tau},
        {"llm_context", options.llm.prefix_context ? "prefix" : "reset"},
#ifdef HALO_HAS_DET_CODEC
        {"det_spec_version", halo::json(options.llm.hdet2 ? halo::hdet1::kHln7DetSpecVersion : halo::hdet1::kHln6DetSpecVersion)},
#else
        {"det_spec_version", halo::json(2)},
#endif
    };
}

std::uint64_t rotl64(std::uint64_t value, unsigned int bits) {
    bits &= 63U;
    return bits == 0 ? value : ((value << bits) | (value >> (64U - bits)));
}

std::uint64_t cdc_gear(std::uint8_t byte) {
    std::uint64_t value = 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(byte);
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

bool looks_like_native_weight_payload(const std::vector<std::uint8_t>& raw) {
    if (raw.size() >= 4 && std::string_view(reinterpret_cast<const char*>(raw.data()), 4) == "GGUF") return true;
    if (raw.size() < 8) return false;
    std::uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<std::uint64_t>(raw[i]) << (8 * i);
    return 8 + header_len <= raw.size();
}

bool should_use_cdc_chunks(const std::vector<std::uint8_t>& raw, const PackOptions& options) {
    constexpr std::size_t kCdcLargeFileThreshold = 256 * 1024;
    return options.requested_codec == "auto" &&
           options.llm.model_path.empty() &&
           raw.size() >= kCdcLargeFileThreshold &&
           // A PNG structural lane needs the complete original IDAT stream.
           !starts_with(raw, "\x89PNG\r\n\x1a\n") &&
           !halo::container_lane::candidate(raw) &&
           !csv_column_candidate(raw) &&
           !jsonl_column_candidate(raw) &&
           !halo::bio_registry::detect_bio(raw) &&
           !looks_like_native_weight_payload(raw);
}

std::vector<std::pair<std::size_t, std::size_t>> content_defined_spans(const std::vector<std::uint8_t>& raw) {
    constexpr std::size_t kWindow = 64;
    constexpr std::size_t kMinChunk = 16 * 1024;
    constexpr std::size_t kAvgChunk = 64 * 1024;
    constexpr std::size_t kMaxChunk = 256 * 1024;
    constexpr std::uint64_t kBoundaryMask = kAvgChunk - 1;
    std::array<std::uint8_t, kWindow> window{};
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::uint64_t rolling = 0;
    std::size_t start = 0;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const auto incoming = raw[i];
        const auto slot = i % kWindow;
        const auto outgoing = window[slot];
        window[slot] = incoming;
        rolling = rotl64(rolling, 1) ^ cdc_gear(incoming);
        if (i >= kWindow) rolling ^= rotl64(cdc_gear(outgoing), static_cast<unsigned int>(kWindow));
        const auto current = i + 1 - start;
        const bool at_boundary = current >= kMinChunk && ((rolling & kBoundaryMask) == 0 || current >= kMaxChunk);
        if (at_boundary && i + 1 < raw.size()) {
            spans.push_back({start, i + 1 - start});
            start = i + 1;
        }
    }
    spans.push_back({start, raw.size() - start});
    return spans;
}

bool should_try_polyglot_split(const std::vector<std::uint8_t>& raw, const PackOptions& options) {
    if (raw.size() < halo::sketch::kFocusMinFileBytes) return false;
    const bool auto_lane = options.requested_codec == "auto";
    const bool llm_lane = options.requested_codec == "llm-ac-det" && !options.llm.model_path.empty();
    if (!auto_lane && !llm_lane) return false;
    if (options.intent == "hot") return false;
    return !starts_with(raw, "\x89PNG\r\n\x1a\n") &&
           !starts_with(raw, "\x7f""ELF") &&
           !halo::container_lane::candidate(raw) &&
           !csv_column_candidate(raw) &&
           !jsonl_column_candidate(raw) &&
           !halo::bio_registry::detect_bio(raw) &&
           !looks_like_native_weight_payload(raw);
}

std::vector<PreparedChunkPart> split_pack_chunks(const std::vector<std::uint8_t>& raw, const PackOptions& options) {
    std::vector<PreparedChunkPart> chunks;
    if (should_try_polyglot_split(raw, options)) {
        const auto segments = halo::sketch::segment_polyglot(raw);
        if (segments.size() > 1) {
            const bool allow_cdc_subsplit = should_use_cdc_chunks(raw, options);
            for (const auto& seg : segments) {
                std::vector<std::uint8_t> seg_bytes(
                    raw.begin() + static_cast<std::ptrdiff_t>(seg.offset),
                    raw.begin() + static_cast<std::ptrdiff_t>(seg.offset + seg.size));
                if (allow_cdc_subsplit && seg_bytes.size() >= 256 * 1024) {
                    const auto sub_spans = content_defined_spans(seg_bytes);
                    for (const auto& [sub_off, sub_len] : sub_spans) {
                        PreparedChunkPart chunk;
                        chunk.raw.assign(
                            seg_bytes.begin() + static_cast<std::ptrdiff_t>(sub_off),
                            seg_bytes.begin() + static_cast<std::ptrdiff_t>(sub_off + sub_len));
                        chunk.hash = sha256_hex(chunk.raw);
                        chunk.polyglot_split = true;
                        chunk.segment_regime = seg.regime;
                        chunks.push_back(std::move(chunk));
                    }
                } else {
                    PreparedChunkPart chunk;
                    chunk.raw = std::move(seg_bytes);
                    chunk.hash = sha256_hex(chunk.raw);
                    chunk.polyglot_split = true;
                    chunk.segment_regime = seg.regime;
                    chunks.push_back(std::move(chunk));
                }
            }
            return chunks;
        }
    }
    if (!should_use_cdc_chunks(raw, options)) {
        PreparedChunkPart chunk;
        chunk.raw = raw;
        chunk.hash = sha256_hex(chunk.raw);
        chunks.push_back(std::move(chunk));
        return chunks;
    }
    const auto spans = content_defined_spans(raw);
    if (spans.size() <= 1) {
        PreparedChunkPart chunk;
        chunk.raw = raw;
        chunk.hash = sha256_hex(chunk.raw);
        chunks.push_back(std::move(chunk));
        return chunks;
    }
    chunks.reserve(spans.size());
    for (const auto& [offset, size] : spans) {
        PreparedChunkPart chunk;
        chunk.raw.assign(raw.begin() + static_cast<std::ptrdiff_t>(offset), raw.begin() + static_cast<std::ptrdiff_t>(offset + size));
        chunk.hash = sha256_hex(chunk.raw);
        chunks.push_back(std::move(chunk));
    }
    return chunks;
}

std::string_view bcj_solid_format(int codec) {
    return codec == kCodecBcjXz ? kSolidBcjXzFormat
         : codec == kCodecBcjCm3 ? kSolidBcjCm3Format
         : codec == kCodecBcjCm4 ? kSolidBcjCm4Format
                                 : kSolidBcjZstdFormat;
}

// Executable-filter candidates compete with whatever `payload` already won: bcj-zstd always,
// bcj-xz only outside the hot profile. A candidate replaces it only when strictly smaller.
bool try_bcj_candidate(const std::vector<std::uint8_t>& raw, const std::vector<halo::bcj::Region>& regions,
                       const PackOptions& options, int zstd_level, int& codec, std::vector<std::uint8_t>& payload) {
    if (options.requested_codec != "auto" || regions.empty()) return false;
    bool replaced = false;
    for (const int candidate : {kCodecBcjZstd, kCodecBcjXz}) {
        if (candidate == codec) continue; // incumbent is already this exact candidate
        if (candidate == kCodecBcjXz && options.intent == "hot") continue;
        std::vector<std::uint8_t> encoded;
        try {
            encoded = bcj_encode(candidate, raw, regions, zstd_level);
        } catch (const std::logic_error&) {
            continue; // guard tripped: this candidate is unusable, keep the incumbent
        }
        if (encoded.size() < payload.size()) {
            codec = candidate;
            payload = std::move(encoded);
            replaced = true;
        }
    }
    return replaced;
}

// Same competition for the context-mixing lanes (HCM3 / HCM4 over the filtered bytes).
bool try_bcj_cm_candidate(int target_codec, const std::vector<std::uint8_t>& raw,
                          const std::vector<halo::bcj::Region>& regions,
                          int& codec, std::vector<std::uint8_t>& payload) {
    if (regions.empty()) return false;
    std::vector<std::uint8_t> encoded;
    try {
        encoded = bcj_encode(target_codec, raw, regions, 0);
    } catch (const std::logic_error&) {
        return false; // guard tripped: keep the incumbent
    }
    if (encoded.size() >= payload.size()) return false;
    codec = target_codec;
    payload = std::move(encoded);
    return true;
}

bool try_bcj_cm3_candidate(const std::vector<std::uint8_t>& raw, const std::vector<halo::bcj::Region>& regions,
                           int& codec, std::vector<std::uint8_t>& payload) {
    return try_bcj_cm_candidate(kCodecBcjCm3, raw, regions, codec, payload);
}

bool try_bcj_cm4_candidate(const std::vector<std::uint8_t>& raw, const std::vector<halo::bcj::Region>& regions,
                           int& codec, std::vector<std::uint8_t>& payload) {
    return try_bcj_cm_candidate(kCodecBcjCm4, raw, regions, codec, payload);
}

// Plain-vs-filtered HCM3 selection. When a unit has detected executable regions the BCJ-filtered
// HCM3 candidate almost always beats the plain one (filtered won 40/40 shared objects), and
// HCM3 costs ~0.06 MB/s, so running both doubles the dominant pack cost. A fast proxy decides:
// native zstd level 3 over the plain and over the filtered bytes. The plain HCM3 candidate is
// skipped only when the filter shrinks the proxy by at least kBcjSkipPlainMargin; otherwise
// (filter neutral or harmful, e.g. regions that are mostly data, or no regions at all) both run
// exactly as before. The proxy is a pure function of (raw, regions), so output does not depend
// on --jobs. HALO_TRACE_SELECT=1 prints each decision to stderr.
// Calibration: over 8 MiB units of 40 shared objects the filtered/plain zstd-3 ratio is 0.76-0.986
// (median 0.91); on 0.5 MiB code slices filtered/plain HCM3 tracked it within -3.1%..+1.3%.
constexpr std::size_t kBcjSkipPlainMarginPermille = 10; // filtered proxy must be >= 1% smaller

bool plain_cm3_candidate_needed(const std::vector<std::uint8_t>& raw, const std::vector<halo::bcj::Region>& regions) {
    if (regions.empty()) return true;
    std::vector<std::uint8_t> filtered = raw;
    try {
        halo::bcj::encode(filtered, regions);
    } catch (const std::exception&) {
        return true; // filter unusable: the BCJ candidate will fail the same way, keep plain
    }
    const auto plain_proxy = zstd_encode(raw, 3).size();
    const auto filtered_proxy = zstd_encode(filtered, 3).size();
    const bool needed = filtered_proxy * 1000 > plain_proxy * (1000 - kBcjSkipPlainMarginPermille);
    static const bool trace = std::getenv("HALO_TRACE_SELECT") != nullptr;
    if (trace) {
        std::fprintf(stderr, "halo-select: raw=%zu regions=%zu zstd3 plain=%zu filtered=%zu -> %s plain HCM3\n",
                     raw.size(), regions.size(), plain_proxy, filtered_proxy, needed ? "run" : "skip");
    }
    return needed;
}

void encode_prepared_chunk(PreparedChunkPart& chunk, const PackOptions& options, const EncryptionContext& encryption_context) {
    if (chunk.mapped_weight && chunk_raw_size(chunk) > 0) {
        const auto view = mapped_chunk_span(chunk);
        std::vector<std::uint8_t> payload;
        if (const auto* bd = halo::bio_registry::find_by_id(chunk.mapped_bio_codec); bd && bd->encode) {
            chunk.codec = bd->id;
            try {
                payload = bd->encode(view);
            } catch (const std::exception&) {
                if (options.requested_codec != "auto") throw;
                if (view.size() < (1ull << 31)) {
                    chunk.codec = kCodecZstd;
                    payload = zstd_encode(std::vector<std::uint8_t>(view.begin(), view.end()), 3);
                } else {
                    chunk.codec = kCodecRaw;
                    payload.assign(view.begin(), view.end());
                }
            }
            if (options.requested_codec == "auto" && payload.size() >= view.size()) {
                if (view.size() < (1ull << 31)) {
                    auto z = zstd_encode(std::vector<std::uint8_t>(view.begin(), view.end()), 3);
                    if (z.size() < view.size()) {
                        chunk.codec = kCodecZstd;
                        payload = std::move(z);
                    } else {
                        chunk.codec = kCodecRaw;
                        payload.assign(view.begin(), view.end());
                    }
                } else {
                    chunk.codec = kCodecRaw;
                    payload.assign(view.begin(), view.end());
                }
            }
        } else {
            const bool is_gguf = (view.size() >= 4u && std::string_view(reinterpret_cast<const char*>(view.data()), 4) == "GGUF");
            chunk.codec = is_gguf ? kCodecGgufWeight : kCodecSafetensorsWeight;
            try {
                payload = is_gguf ? halo_native_gguf::encode_payload(view)
                                  : halo_native_safetensors::encode_payload(view);
            } catch (const std::exception&) {
                if (options.requested_codec != "auto") throw;
                if (view.size() < (1ull << 31)) {
                    chunk.codec = kCodecZstd;
                    payload = zstd_encode(std::vector<std::uint8_t>(view.begin(), view.end()), 3);
                } else {
                    chunk.codec = kCodecRaw;
                    payload.assign(view.begin(), view.end());
                }
            }
        }
        if (payload.size() >= view.size()) {
            chunk.codec = kCodecRaw;
            payload.assign(view.begin(), view.end());
        }
        auto [stored, enc] = encrypt_stored_payload(encryption_context, payload, chunk.hash);
        payload.clear();
        payload.shrink_to_fit();
        chunk.stored_payload = std::move(stored);
        chunk.payload_sha256 = sha256_hex(chunk.stored_payload);
        chunk.chunk_encryption = std::move(enc);
        maybe_spill_chunk(chunk);
        if (chunk.mapped_size != 0) chunk.mapped_weight->drop_range(chunk.mapped_offset, chunk.mapped_size);
        else chunk.mapped_weight->drop_pages();
        return;
    }
    const int zstd_level = chunk.zstd_level != 0 ? chunk.zstd_level : (options.intent == "hot" ? 3 : 19);
    // HCM3 lane (default/archival): standalone streams need the same context as text.
    const bool polyglot_non_text = chunk.polyglot_split && chunk.segment_regime != halo::sketch::Regime::Text;
    const auto cm3_lane_open = [&]() {
        if (polyglot_non_text) return false;
        return options.requested_codec == "auto" && options.intent != "hot" && options.intent != "agent" && !chunk.defer_xz_for_solid &&
               chunk.raw.size() >= kCmMinChunkRaw && chunk.raw.size() <= kSolidWholeCorpusMaxRaw &&
               (chunk.retain_context || halo::is_probably_text(chunk.raw));
    };
    std::optional<bool> plain_needed;
    const auto plain_cm3_needed = [&]() {
        if (!plain_needed) plain_needed = plain_cm3_candidate_needed(chunk.raw, chunk.exec_regions);
        return *plain_needed;
    };
    std::vector<std::uint8_t> payload;
    if (options.requested_codec == "auto" && chunk.defer_xz_for_solid) {
        chunk.codec = kCodecZstd;
        // Fast level-3 baseline for solid-candidate comparison; ungrouped files are re-encoded at full quality later.
        payload = zstd_encode(chunk.raw, 3);
    } else if (options.requested_codec == "auto" && jsonl_column_candidate(chunk.raw)) {
        chunk.codec = kCodecJsonlColumnXz;
        payload = jsonl_column_xz_encode(chunk.raw);
    } else if (options.requested_codec == "auto" && csv_column_candidate(chunk.raw)) {
        auto zstd_payload = csv_column_zstd_encode(chunk.raw, zstd_level);
        auto xz_payload = csv_column_xz_encode(chunk.raw);
        if (xz_payload.size() < zstd_payload.size()) {
            chunk.codec = kCodecCsvColumnXz;
            payload = std::move(xz_payload);
        } else {
            chunk.codec = kCodecCsvColumnZstd;
            payload = std::move(zstd_payload);
        }
    } else {
        if (polyglot_non_text && (options.requested_codec == "auto" || options.requested_codec == "llm-ac-det")) {
            // Ex-FOCuS isolated a non-prose (binary/base64/padding) span inside a polyglot file:
            // route straight to zstd/raw so neural/cm3 lanes never waste compute on high-entropy spans.
            chunk.codec = kCodecZstd;
        } else {
            chunk.codec = choose_codec(chunk.raw, options.requested_codec, !options.llm.model_path.empty());
        }
        const bool sniffed_weight = options.requested_codec == "auto" &&
            (chunk.codec == kCodecGgufWeight || chunk.codec == kCodecSafetensorsWeight || halo::bio_registry::is_bio_codec(chunk.codec));
        bool incumbent_ready = false;
        if (chunk.codec == kCodecZstd && !chunk.exec_regions.empty() && cm3_lane_open() && !plain_cm3_needed()) {
            // The filtered zstd frame already stands in for the plain one: the filtered HCM3 candidate
            // below runs on the same unit and dominates both, so the plain zstd-19 pass is dead work.
            try {
                payload = bcj_encode(kCodecBcjZstd, chunk.raw, chunk.exec_regions, zstd_level);
                chunk.codec = kCodecBcjZstd;
                incumbent_ready = true;
            } catch (const std::logic_error&) {
                // guard tripped: fall through to the plain frame
            }
        }
        try {
            if (!incumbent_ready) {
                if (chunk.codec == kCodecCm3Prior && options.single_prior_unit) {
                    payload = halo::cm3::encode_prior_once(chunk.raw);
                } else {
                    payload = encode_payload(chunk.codec, chunk.raw, options.llm, zstd_level);
                }
            }
        } catch (const std::exception&) {
            if (!sniffed_weight) throw;
            // Magic bytes matched but the weight structure did not parse: store as opaque bytes.
            chunk.codec = kCodecZstd;
            payload = zstd_encode(chunk.raw, zstd_level);
        }
    }
    if (payload.size() >= chunk.raw.size() && chunk.codec != kCodecLlmAcHrr) {
        if (chunk.codec != kCodecZstd) {
            auto zstd = zstd_encode(chunk.raw, zstd_level);
            if (zstd.size() < chunk.raw.size()) {
                chunk.codec = kCodecZstd;
                payload = std::move(zstd);
            } else {
                chunk.codec = kCodecRaw;
                payload = chunk.raw;
            }
        } else {
            chunk.codec = kCodecRaw;
            payload = chunk.raw;
        }
    }
    if (!chunk.defer_xz_for_solid) {
        try_bcj_candidate(chunk.raw, chunk.exec_regions, options, zstd_level, chunk.codec, payload);
    }
    // Standalone large binary streams (including tar) need the same context as
    // text. Keep automatic predictor histories bounded by the solid limit.
    if (cm3_lane_open() && chunk.codec != kCodecGgufWeight && chunk.codec != kCodecSafetensorsWeight &&
        !halo::bio_registry::is_bio_codec(chunk.codec) && chunk.codec != kCodecLlmAcDet) {
        if (plain_cm3_needed()) {
            auto cm_payload = halo::cm3::encode(chunk.raw);
            if (cm_payload.size() < payload.size()) {
                chunk.codec = kCodecCm3;
                payload = std::move(cm_payload);
            }
            if (options.profile == "max") {
                auto cm4_payload = halo::cm3::encode_cocob(chunk.raw);
                if (cm4_payload.size() < payload.size()) {
                    chunk.codec = kCodecCm4;
                    payload = std::move(cm4_payload);
                }
            }
        }
        if (!chunk.exec_regions.empty()) {
            try_bcj_cm3_candidate(chunk.raw, chunk.exec_regions, chunk.codec, payload);
            if (options.profile == "max") {
                try_bcj_cm4_candidate(chunk.raw, chunk.exec_regions, chunk.codec, payload);
            }
        }
        if (g_prime) {
            auto primed = primed_model3().encode(chunk.raw);
            if (primed.size() < payload.size()) {
                chunk.codec = kCodecCm3Primed;
                payload = std::move(primed);
            }
        }
        if ((options.profile == "max" || options.enable_prior) && chunk.raw.size() <= kAutoPriorMaxRaw) {
            auto prior = options.single_prior_unit ? halo::cm3::encode_prior_once(chunk.raw) : halo::cm3::encode_prior(chunk.raw);
            if (prior.size() < payload.size()) {
                chunk.codec = kCodecCm3Prior;
                payload = std::move(prior);
            }
        }
    }
    if (options.requested_codec == "auto" && options.intent != "hot" && options.intent != "agent" &&
        starts_with(chunk.raw, "\x89PNG\r\n\x1a\n")) {
        const halo::png_structure::Range range{0, chunk.raw.size()};
        if (auto png = halo::png_structure::encode(chunk.raw, std::span(&range, 1));
            png && png->size() < payload.size()) {
            chunk.codec = kCodecPngStructure;
            payload = std::move(*png);
        }
    }
    if (options.requested_codec == "auto" && options.intent != "hot" && options.intent != "agent" &&
        !halo::bio_registry::is_bio_codec(chunk.codec) && halo::container_lane::candidate(chunk.raw)) {
        if (auto expanded = halo::container_lane::encode(chunk.raw, options.container_inflated_budget, nullptr, options.profile == "max" || options.enable_prior);
            expanded && expanded->size() + 16 < payload.size()) {
            chunk.codec = kCodecContainerCm3;
            payload = std::move(*expanded);
        }
    }
    auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, payload, chunk.hash);
    chunk.stored_payload = std::move(stored_payload);
    chunk.payload_sha256 = sha256_hex(chunk.stored_payload);
    chunk.chunk_encryption = std::move(chunk_encryption);
}

std::string solid_modality_key(const PreparedPackEntry& entry) {
    if (jsonl_column_candidate(entry.raw)) return "jsonl";
    if (csv_column_candidate(entry.raw)) return "csv";
    return halo::is_probably_text(entry.raw) ? "text" : "binary";
}

bool solid_candidate(const PreparedPackEntry& entry, const PackOptions& options) {
    if (!options.enable_solid) return false;
    if (entry.raw.empty()) return false;
    const bool text_like = halo::is_probably_text(entry.raw);
    const auto max_raw = text_like ? kSolidTextFileMaxRaw : kSolidSmallFileMaxRaw;
    if (entry.raw.size() > max_raw) return false;
    if (entry.chunks.size() != 1) return false;
    const auto codec = entry.chunks.front().codec;
    if (options.requested_codec == "auto") {
        if (options.llm.model_path.empty()) {
            return (codec == kCodecRaw || codec == kCodecZstd || codec == kCodecJsonlColumnXz ||
                    codec == kCodecCsvColumnXz || codec == kCodecCsvColumnZstd || codec == kCodecPngStructure) &&
                   !looks_like_native_weight_payload(entry.raw);
        }
        if (text_like) {
            return (codec == kCodecLlmAcDet || codec == kCodecRaw || codec == kCodecZstd ||
                    codec == kCodecJsonlColumnXz || codec == kCodecCsvColumnXz || codec == kCodecCsvColumnZstd ||
                    entry.chunks.front().stored_payload.empty());
        }
        return (codec == kCodecRaw || codec == kCodecZstd || codec == kCodecPngStructure) &&
               !looks_like_native_weight_payload(entry.raw);
    }
    if (options.requested_codec == "hvm") return codec == kCodecHvm;
    if (options.requested_codec == "cm4") return codec == kCodecCm4 || entry.chunks.front().stored_payload.empty();
    if (options.requested_codec == "bcj-cm4") return codec == kCodecBcjCm4 || entry.chunks.front().stored_payload.empty();
    if (options.requested_codec == "llm-ac" && !options.llm.model_path.empty()) {
        return codec == kCodecLlmAc && text_like;
    }
    if (options.requested_codec == "llm-ac-det" && !options.llm.model_path.empty()) {
        return (codec == kCodecLlmAcDet || entry.chunks.front().stored_payload.empty()) && text_like;
    }
    if (options.requested_codec == "llm-ac-hrr" && !options.llm.model_path.empty()) {
        return codec == kCodecLlmAcHrr && text_like;
    }
    return false;
}

std::optional<SolidGroup> encode_solid_group_order(
    const std::vector<PreparedPackEntry>& entries,
    const std::vector<std::size_t>& batch,
    const std::set<std::string>& file_hashes,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    if (batch.size() < (options.requested_codec == "llm-ac-hrr" ? 2U : kSolidMinGroupFiles)) return std::nullopt;
    SolidGroup group;
    group.entry_indices = batch;
    group.offsets.reserve(batch.size());
    std::vector<halo::png_structure::Range> png_ranges;
    std::vector<halo::bcj::Region> bcj_regions;
    const bool classical = options.requested_codec == "auto";
    const bool forced_cm4 = options.requested_codec == "cm4" || options.requested_codec == "bcj-cm4";
    for (const auto index : batch) {
        const auto& entry = entries[index];
        group.offsets.push_back(static_cast<std::uint64_t>(group.raw.size()));
        halo::bcj::append_shifted(bcj_regions, entry.exec_regions, group.offsets.back());
        if (classical && entry.ladder.is_object() && entry.ladder.value("format", std::string()) == "png") {
            png_ranges.push_back({group.raw.size(), entry.raw.size()});
        }
        group.raw.insert(group.raw.end(), entry.raw.begin(), entry.raw.end());
    }
    group.hash = sha256_hex(group.raw);
    if (file_hashes.count(group.hash) != 0) return std::nullopt;
    std::vector<std::uint8_t> payload;
    if (options.requested_codec == "cm4") {
        payload = halo::cm3::encode_cocob(group.raw);
        group.codec = kCodecCm4;
        group.format = std::string(kSolidCm4Format);
    } else if (options.requested_codec == "bcj-cm4") {
        const auto regions = bcj_regions.empty() ? halo::bcj::detect(group.raw) : bcj_regions;
        payload = bcj_encode(kCodecBcjCm4, group.raw, regions, 0);
        group.codec = kCodecBcjCm4;
        group.format = std::string(kSolidBcjCm4Format);
    } else if (options.intent == "agent") {
        payload = zstd_encode(group.raw, 19);
        group.codec = kCodecZstd;
        group.format = std::string(kSolidZstdFormat);
    } else {
        try {
            payload = halo::lzma::encode(group.raw);
            group.codec = kCodecXz;
            group.format = std::string(kSolidXzFormat);
        } catch (...) {
            payload = zstd_encode(group.raw, options.intent == "hot" ? 3 : 19);
            group.codec = kCodecZstd;
            group.format = std::string(kSolidZstdFormat);
        }
    }
    if (classical) {
        if (try_bcj_candidate(group.raw, bcj_regions, options, options.intent == "hot" ? 3 : 19, group.codec, payload)) {
            group.format = std::string(bcj_solid_format(group.codec));
        }
    }
    if (!png_ranges.empty()) {
        if (auto png = halo::png_structure::encode(group.raw, png_ranges);
            png && png->size() < payload.size()) {
            payload = std::move(*png);
            group.codec = kCodecPngStructure;
            group.format = std::string(kSolidPngFormat);
        }
    }
    const auto group_key = solid_modality_key(entries[batch.front()]);
    if (!forced_cm4 && group_key == "jsonl" && jsonl_column_candidate(group.raw)) {
        try {
            auto jsonl_payload = jsonl_column_xz_encode(group.raw);
            if (jsonl_payload.size() < payload.size()) {
                payload = std::move(jsonl_payload);
                group.codec = kCodecJsonlColumnXz;
                group.format = std::string(kSolidJsonlXzFormat);
            }
        } catch (...) {
            // Keep the smaller raw solid group if the structural transform is not exact.
        }
    } else if (!forced_cm4 && group_key == "csv" && csv_column_candidate(group.raw)) {
        try {
            auto csv_payload = csv_column_xz_encode(group.raw);
            if (csv_payload.size() < payload.size()) {
                payload = std::move(csv_payload);
                group.codec = kCodecCsvColumnXz;
                group.format = std::string(kSolidCsvXzFormat);
            }
        } catch (...) {
            // Keep the smaller raw solid group if the structural transform is not exact.
        }
    }
    // Context mixing is tried after every LZMA/structural lane and kept only when smaller.
    // Solid groups are bounded by kSolidWholeCorpusMaxRaw (8 MiB), bounding
    // predictor history and table sizes. Skip CM3 on LLM-backed text groups since the
    // deterministic LLM lane below handles them directly.
    const bool llm_text_group = (options.requested_codec == "llm-ac-det" || options.requested_codec == "auto") &&
                                !options.llm.model_path.empty() && group_key == "text";
    if (options.requested_codec == "auto" && options.intent != "hot" && options.intent != "agent" &&
        group.codec != kCodecPngStructure && !llm_text_group) {
        if (plain_cm3_candidate_needed(group.raw, bcj_regions)) {
            auto cm_payload = halo::cm3::encode(group.raw);
            if (cm_payload.size() < payload.size()) {
                payload = std::move(cm_payload);
                group.codec = kCodecCm3;
                group.format = std::string(kSolidCm3Format);
            }
            if (options.profile == "max") {
                auto cm4_payload = halo::cm3::encode_cocob(group.raw);
                if (cm4_payload.size() < payload.size()) {
                    payload = std::move(cm4_payload);
                    group.codec = kCodecCm4;
                    group.format = std::string(kSolidCm4Format);
                }
            }
        }
        if (try_bcj_cm3_candidate(group.raw, bcj_regions, group.codec, payload)) {
            group.format = std::string(kSolidBcjCm3Format);
        }
        if (options.profile == "max" && try_bcj_cm4_candidate(group.raw, bcj_regions, group.codec, payload)) {
            group.format = std::string(kSolidBcjCm4Format);
        }
        if ((options.profile == "max" || options.enable_prior) && group.raw.size() <= kAutoPriorMaxRaw) {
            auto prior = options.single_prior_unit ? halo::cm3::encode_prior_once(group.raw) : halo::cm3::encode_prior(group.raw);
            if (prior.size() < payload.size()) {
                payload = std::move(prior);
                group.codec = kCodecCm3Prior;
                group.format = std::string(kSolidCm3PriorFormat);
            }
        }
    }
    // Explicit opt-in: train the complete canonical prime once, then clone its
    // immutable HPM3 snapshot for each group. Metadata binds the exact prime.
    if (g_prime && options.requested_codec == "auto" && options.intent != "hot" && options.intent != "agent") {
        auto primed = primed_model3().encode(group.raw);
        if (primed.size() < payload.size()) {
            payload = std::move(primed);
            group.codec = kCodecCm3Primed;
            group.format = std::string(kSolidCm3PrimedFormat);
        }
    }
    if (llm_text_group) {
        try {
#ifdef HALO_HAS_DET_CODEC
            std::vector<halo::hsem::ByteRange> hsem_docs;
            struct HsemDocsScope {
                explicit HsemDocsScope(const std::vector<halo::hsem::ByteRange>* docs) { t_hsem_docs = docs; }
                ~HsemDocsScope() { t_hsem_docs = nullptr; }
            };
            if (g_hsem.enabled) {
                for (std::size_t i = 0; i < batch.size(); ++i) hsem_docs.push_back({group.offsets[i], group.offsets[i] + entries[batch[i]].raw.size()});
            }
            HsemDocsScope hsem_scope(g_hsem.enabled ? &hsem_docs : nullptr);
#endif
            auto det_payload = encode_payload(kCodecLlmAcDet, group.raw, options.llm, 19);
            if (det_payload.size() < payload.size()) {
                payload = std::move(det_payload);
                group.codec = kCodecLlmAcDet;
                group.format = std::string(kSolidLlmDetFormat);
            }
        } catch (...) {
            // Keep the smaller classical solid group if grouped llm-ac-det is unavailable.
        }
    }
    if (options.requested_codec == "hvm") {
        payload = encode_payload(kCodecHvm, group.raw, options.llm, 19);
        group.codec = kCodecHvm;
        group.format = std::string(kSolidHvmFormat);
    }
    auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, payload, group.hash);
    group.stored_payload = std::move(stored_payload);
    group.payload_sha256 = sha256_hex(group.stored_payload);
    group.chunk_encryption = std::move(chunk_encryption);
    return group;
}

std::vector<std::uint8_t> solid_files_v2_raw(const halo::json& solid_v1, bool include_hashes);

// Count the actual compressed manifest, including permutation varints and aliases.
std::size_t solid_order_manifest_bytes(const std::vector<PreparedPackEntry>& entries,
                                     const SolidGroup& group, bool include_hashes) {
    std::map<std::string, std::uint64_t> offsets;
    for (std::size_t i = 0; i < group.entry_indices.size(); ++i) {
        offsets.emplace(entries[group.entry_indices[i]].hash, group.offsets[i]);
    }
    halo::json rows = halo::json::array();
    for (const auto& entry : entries) {
        if (const auto it = offsets.find(entry.hash); it != offsets.end()) {
            rows.push_back(halo::json::array({entry.entry.archive_path, entry.raw.size(), entry.hash, it->second}));
        }
    }
    const auto raw = solid_files_v2_raw({{"chunk", group.hash}, {"format", group.format}, {"files", rows}}, include_hashes);
    auto bytes = std::min(raw.size(), deflate_encode(raw).size());
    try { bytes = std::min(bytes, halo::lzma::encode(raw).size()); } catch (...) {}
    return bytes;
}

struct SyncmerOrderPlan {
    std::vector<std::size_t> ordered_batch;
    std::uint64_t original_adj_milli = 0;
    std::uint64_t ordered_adj_milli = 0;
};

SyncmerOrderPlan syncmer_solid_order_batch(
    const std::vector<PreparedPackEntry>& entries,
    const std::vector<std::size_t>& batch
) {
    std::vector<halo::sketch::SyncmerSketch> sketches;
    sketches.reserve(batch.size());
    for (const auto idx : batch) {
        if (entries[idx].syncmer_sketch.count > 0 || entries[idx].raw.empty()) {
            sketches.push_back(entries[idx].syncmer_sketch);
        } else {
            sketches.push_back(halo::sketch::compute_syncmer_sketch(entries[idx].raw));
        }
    }
    const auto tsp = halo::sketch::order_by_syncmer_tsp(sketches, [&](std::size_t a, std::size_t b) {
        return entries[batch[a]].entry.archive_path < entries[batch[b]].entry.archive_path;
    });
    SyncmerOrderPlan plan;
    plan.ordered_batch.reserve(batch.size());
    for (const auto pos : tsp.permutation) plan.ordered_batch.push_back(batch[pos]);
    plan.original_adj_milli = tsp.original_adj_milli;
    plan.ordered_adj_milli = tsp.ordered_adj_milli;
    return plan;
}

std::optional<SolidGroup> make_solid_group_candidate(
    const std::vector<PreparedPackEntry>& entries,
    const std::vector<std::size_t>& batch,
    const std::set<std::string>& file_hashes,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    if (batch.size() < (options.requested_codec == "llm-ac-hrr" ? 2U : kSolidMinGroupFiles)) return std::nullopt;
    if (!options.search_solid_order || options.requested_codec != "auto" || options.intent == "hot") {
        // Zero-trial-pack Open-Syncmer Randstrobe TSP ordering on multi-file solid groups
        // when it significantly improves adjacent similarity locality AND shrinks a fast
        // level-1 zstd proxy (preventing permutation overhead when input order is already optimal).
        if (options.enable_solid && options.intent != "hot" && batch.size() >= 3) {
            const auto tsp = syncmer_solid_order_batch(entries, batch);
            if (tsp.ordered_adj_milli > tsp.original_adj_milli) {
                const std::uint64_t gain = tsp.ordered_adj_milli - tsp.original_adj_milli;
                if (gain >= 250 && tsp.ordered_adj_milli * 100 >= tsp.original_adj_milli * 110) {
                    std::size_t raw_size = 0;
                    for (const auto index : batch) raw_size += entries[index].raw.size();
                    std::vector<std::uint8_t> sample;
                    sample.reserve(raw_size);
                    for (const auto index : batch) sample.insert(sample.end(), entries[index].raw.begin(), entries[index].raw.end());
                    const auto orig_proxy = zstd_encode(sample, 1).size();
                    sample.clear();
                    for (const auto index : tsp.ordered_batch) sample.insert(sample.end(), entries[index].raw.begin(), entries[index].raw.end());
                    const auto tsp_proxy = zstd_encode(sample, 1).size();
                    if (tsp_proxy + 64 < orig_proxy) {
                        return encode_solid_group_order(entries, tsp.ordered_batch, file_hashes, options, encryption_context);
                    }
                }
            }
        }
        return encode_solid_group_order(entries, batch, file_hashes, options, encryption_context);
    }
    std::vector<std::vector<std::size_t>> orders{batch};
    const auto add_order = [&](std::vector<std::size_t> order) {
        if (std::find(orders.begin(), orders.end(), order) == orders.end()) orders.push_back(std::move(order));
    };
    const auto path_less = [&](std::size_t a, std::size_t b) {
        return entries[a].entry.archive_path < entries[b].entry.archive_path;
    };
    const auto order_key = [&](std::size_t index, bool basename) {
        std::string_view name = entries[index].entry.archive_path;
        const auto slash = name.find_last_of('/');
        if (slash != std::string_view::npos) name.remove_prefix(slash + 1);
        if (basename) return name;
        const auto dot = name.find_last_of('.');
        return dot == std::string_view::npos || dot == 0 ? std::string_view{} : name.substr(dot);
    };
    for (const bool basename : {true, false}) {
        auto order = batch;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const auto ka = order_key(a, basename), kb = order_key(b, basename);
            return ka < kb || (ka == kb && path_less(a, b));
        });
        add_order(std::move(order));
    }
    auto reversed = batch;
    std::reverse(reversed.begin(), reversed.end());
    add_order(std::move(reversed));
    // Open-Syncmer Randstrobe Bottom-64 sketch + sparse nearest-neighbor TSP path
    // (indel-invariant across byte-0 insertions/edits, O(N log N) sparse similarity graph).
    add_order(syncmer_solid_order_batch(entries, batch).ordered_batch);
    std::size_t raw_size = 0;
    for (const auto index : batch) raw_size += entries[index].raw.size();
    std::vector<std::uint8_t> sample;
    sample.reserve(raw_size);
    std::vector<std::pair<std::size_t, std::size_t>> ranked;
    for (std::size_t i = 0; i < orders.size(); ++i) {
        sample.clear();
        for (const auto index : orders[i]) sample.insert(sample.end(), entries[index].raw.begin(), entries[index].raw.end());
        ranked.emplace_back(zstd_encode(sample).size(), i);
    }
    std::stable_sort(ranked.begin(), ranked.end());
    // Retain the incumbent as a no-regression guard, then fully encode at most
    // one additional order: the cheap proxy winner.
    auto best = encode_solid_group_order(entries, batch, file_hashes, options, encryption_context);
    const auto baseline_bytes = best ? best->stored_payload.size() + solid_order_manifest_bytes(entries, *best, options.include_file_hashes) : 0;
    auto best_bytes = baseline_bytes;
    if (ranked.front().second != 0) {
        auto candidate = encode_solid_group_order(entries, orders[ranked.front().second], file_hashes, options, encryption_context);
        if (candidate) {
            const auto bytes = candidate->stored_payload.size() + solid_order_manifest_bytes(entries, *candidate, options.include_file_hashes);
            if (!best || bytes < best_bytes) {
                best_bytes = bytes;
                best = std::move(candidate);
            }
        }
    }
    std::ostringstream diagnostic;
    diagnostic << "solid_order_search raw_bytes=" << raw_size << " baseline_bytes=" << baseline_bytes
               << " selected_bytes=" << best_bytes << " saved_bytes=" << (baseline_bytes ? baseline_bytes - best_bytes : 0) << "\n";
    std::cerr << diagnostic.str();
    return best;
}

void append_solid_group_refs(const std::vector<PreparedPackEntry>& entries, SolidGroup& group, SolidPlan& plan) {
    for (std::size_t i = 0; i < group.entry_indices.size(); ++i) {
        const auto& entry = entries[group.entry_indices[i]];
        plan.file_refs[entry.hash] = {
            {"hash", group.hash},
            {"size", entry.raw.size()},
            {"solid_offset", group.offsets[i]},
            {"solid_size", entry.raw.size()},
            {"sha256", entry.hash},
            {"solid_format", group.format},
        };
    }
    plan.groups.push_back(std::move(group));
}

// Encodes each batch's solid candidate concurrently (HCM1 dominates pack time and
// groups are independent), then appends the ones that beat per-file storage in
// batch order, so the plan is identical to a serial evaluation.
void append_solid_groups_if_better(
    const std::vector<PreparedPackEntry>& entries,
    const std::vector<std::vector<std::size_t>>& batches,
    const std::set<std::string>& file_hashes,
    const PackOptions& options,
    const EncryptionContext& encryption_context,
    SolidPlan& plan
) {
    std::vector<std::optional<SolidGroup>> groups(batches.size());
    // Model-backed codecs share one process-wide model context and stay serial, in batch order.
    std::vector<std::size_t> order(batches.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::size_t workers = 1;
    if (options.requested_codec == "auto" && options.llm.model_path.empty()) {
        std::vector<std::size_t> sizes(batches.size(), 0);
        for (std::size_t i = 0; i < batches.size(); ++i) {
            for (const auto index : batches[i]) sizes[i] += entries[index].raw.size();
        }
        order = longest_first(sizes);
        workers = worker_count_for(batches.size());
    }
    run_unit_pool(order, workers, [&](std::size_t i) {
        groups[i] = make_solid_group_candidate(entries, batches[i], file_hashes, options, encryption_context);
    });
    for (std::size_t i = 0; i < batches.size(); ++i) {
        auto& group = groups[i];
        if (!group) continue;
        if (options.requested_codec != "llm-ac-hrr") {
            std::size_t individual_stored_size = 0;
            for (const auto index : batches[i]) individual_stored_size += entries[index].chunks.front().stored_payload.size();
            if (group->stored_payload.size() + 64 >= individual_stored_size) continue;
        }
        append_solid_group_refs(entries, *group, plan);
    }
}

std::size_t covered_payload_size(
    const std::vector<PreparedPackEntry>& entries,
    const std::vector<std::size_t>& batch,
    const SolidPlan& plan
) {
    std::map<std::string, std::size_t> solid_sizes;
    for (const auto& group : plan.groups) solid_sizes[group.hash] = group.stored_payload.size();
    std::set<std::string> counted_groups;
    std::size_t bytes = 0;
    for (const auto index : batch) {
        const auto& entry = entries[index];
        const auto ref = plan.file_refs.find(entry.hash);
        if (ref != plan.file_refs.end()) {
            const auto hash = ref->second.value("hash", std::string());
            if (counted_groups.insert(hash).second) bytes += solid_sizes[hash];
        } else {
            bytes += entry.chunks.front().stored_payload.size();
        }
    }
    return bytes;
}

SolidPlan plan_solid_groups(const std::vector<PreparedPackEntry>& entries, const PackOptions& options, const EncryptionContext& encryption_context) {
    SolidPlan plan;
    std::set<std::string> file_hashes;
    for (const auto& entry : entries) file_hashes.insert(entry.hash);
    std::map<std::string, std::vector<std::size_t>> modality_candidates;
    std::map<std::string, std::size_t> modality_raw_sizes;
    std::set<std::string> seen_candidates;
    std::vector<std::size_t> whole_batch;
    std::size_t whole_raw_size = 0;
    bool whole_candidate_possible = true;
    std::vector<std::vector<std::size_t>> full_batches;  // evaluated together after planning
    const std::size_t whole_limit = options.intent == "agent" ? kAgentMaxGroupRaw : kSolidWholeCorpusMaxRaw;
    const std::size_t group_limit = options.intent == "agent" ? kAgentMaxGroupRaw : kSolidMaxGroupRaw;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        const auto& entry = entries[index];
        if (!solid_candidate(entry, options)) continue;
        if (!seen_candidates.insert(entry.hash).second) continue;
        if (whole_candidate_possible && whole_raw_size + entry.raw.size() <= whole_limit &&
            (options.llm.model_path.empty() || solid_modality_key(entry) == "text")) {
            whole_batch.push_back(index);
            whole_raw_size += entry.raw.size();
        } else {
            whole_candidate_possible = false;
            whole_batch.clear();
        }
        const auto key = solid_modality_key(entry);
        modality_candidates[key].push_back(index);
        modality_raw_sizes[key] += entry.raw.size();
    }
    if (whole_candidate_possible && whole_batch.size() >= (options.requested_codec == "llm-ac-hrr" ? 2U : kSolidMinGroupFiles)) {
        auto whole_group = make_solid_group_candidate(entries, whole_batch, file_hashes, options, encryption_context);
        if (whole_group) {
            const auto current_bytes = whole_raw_size;
            if (options.requested_codec == "llm-ac-hrr" || whole_group->stored_payload.size() + 64 < current_bytes) {
                SolidPlan whole_plan;
                append_solid_group_refs(entries, *whole_group, whole_plan);
                return whole_plan;
            }
        }
    }
    // Slice each modality into <= group_limit batches. When a modality spans multiple
    // solid groups (> group_limit), order by Open-Syncmer Randstrobe TSP first so
    // similar files across directories/snapshots land in the SAME solid group.
    for (auto& [key, candidates] : modality_candidates) {
        if (!whole_candidate_possible && modality_raw_sizes[key] > group_limit &&
            options.intent != "hot" && candidates.size() >= 3) {
            const auto tsp = syncmer_solid_order_batch(entries, candidates);
            if (tsp.ordered_adj_milli > tsp.original_adj_milli &&
                (tsp.ordered_adj_milli - tsp.original_adj_milli) >= 250 &&
                tsp.ordered_adj_milli * 100 >= tsp.original_adj_milli * 110) {
                candidates = tsp.ordered_batch;
            }
        }
        std::vector<std::size_t> batch;
        std::size_t batch_raw_size = 0;
        for (const auto index : candidates) {
            const auto sz = entries[index].raw.size();
            if (!whole_candidate_possible && !batch.empty() && batch_raw_size + sz > group_limit) {
                full_batches.push_back(std::move(batch));
                batch.clear();
                batch_raw_size = 0;
            }
            batch.push_back(index);
            batch_raw_size += sz;
        }
        if (!batch.empty()) full_batches.push_back(std::move(batch));
    }
    append_solid_groups_if_better(entries, full_batches, file_hashes, options, encryption_context, plan);
    if (!whole_candidate_possible && whole_batch.size() >= (options.requested_codec == "llm-ac-hrr" ? 2U : kSolidMinGroupFiles)) {
        auto whole_group = make_solid_group_candidate(entries, whole_batch, file_hashes, options, encryption_context);
        if (whole_group) {
            const auto current_bytes = covered_payload_size(entries, whole_batch, plan);
            if (options.requested_codec == "llm-ac-hrr" || whole_group->stored_payload.size() + 64 < current_bytes) {
                SolidPlan whole_plan;
                append_solid_group_refs(entries, *whole_group, whole_plan);
                return whole_plan;
            }
        }
    }
    return plan;
}

halo::json compact_solid_files_manifest(const halo::json& files) {
    if (!files.is_array() || files.empty()) return nullptr;
    std::string shared_hash;
    std::string shared_format;
    halo::json rows = halo::json::array();
    for (const auto& file : files) {
        const auto ladder = file.find("media_ladder");
        if (ladder != file.end() && !ladder->is_null()) return nullptr;
        const auto chunks = file.value("chunks", halo::json::array());
        if (!chunks.is_array() || chunks.size() != 1) return nullptr;
        const auto& ref = chunks.front();
        if (!ref.contains("solid_offset") || !ref.contains("solid_size")) return nullptr;
        const auto hash = ref.value("hash", std::string());
        const auto format = ref.value("solid_format", std::string());
        if (hash.empty() || format.empty()) return nullptr;
        if (shared_hash.empty()) {
            shared_hash = hash;
            shared_format = format;
        } else if (hash != shared_hash || format != shared_format) {
            return nullptr;
        }
        rows.push_back(halo::json::array({
            file.value("path", std::string()),
            file.value("size", 0ULL),
            file.value("sha256", std::string()),
            ref.value("solid_offset", 0ULL),
        }));
    }
    return {
        {"version", 1},
        {"chunk", shared_hash},
        {"format", shared_format},
        {"files", rows},
    };
}

void append_varint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(value | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t read_varint(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    std::uint64_t value = 0;
    unsigned int shift = 0;
    while (pos < data.size()) {
        const auto byte = data[pos++];
        if (shift >= 64 && (byte & 0x7f) != 0) throw std::runtime_error("manifest varint overflow");
        value |= (static_cast<std::uint64_t>(byte & 0x7f) << shift);
        if ((byte & 0x80) == 0) return value;
        shift += 7;
    }
    throw std::runtime_error("truncated manifest varint");
}

void append_bytes_with_varint_size(std::vector<std::uint8_t>& out, const std::string& value) {
    append_varint(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

std::string read_string_with_varint_size(const std::vector<std::uint8_t>& data, std::size_t& pos) {
    const auto size = read_varint(data, pos);
    if (size > data.size() - pos) throw std::runtime_error("truncated manifest string");
    std::string out(reinterpret_cast<const char*>(data.data() + pos), static_cast<std::size_t>(size));
    pos += static_cast<std::size_t>(size);
    return out;
}

std::vector<std::uint8_t> solid_files_v2_raw(const halo::json& solid_v1, bool include_hashes) {
    struct Row {
        std::string path;
        std::uint64_t size = 0;
        std::string sha256;
        std::uint64_t offset = 0;
        std::size_t stream_index = 0;
    };
    if (!solid_v1.is_object()) throw std::runtime_error("solid_files_v2 requires solid_files_v1 source");
    std::vector<Row> rows;
    const auto source_rows = solid_v1.value("files", halo::json::array());
    rows.reserve(source_rows.size());
    for (const auto& row : source_rows) {
        if (!row.is_array() || row.size() < 4) throw std::runtime_error("invalid compact solid manifest row");
        rows.push_back({
            row.at(0).get<std::string>(),
            row.at(1).get<std::uint64_t>(),
            row.at(2).get<std::string>(),
            row.at(3).get<std::uint64_t>(),
            0,
        });
    }
    auto stream_rows = rows;
    std::sort(stream_rows.begin(), stream_rows.end(), [](const Row& lhs, const Row& rhs) {
        return lhs.offset < rhs.offset || (lhs.offset == rhs.offset && lhs.path < rhs.path);
    });
    std::map<std::string, std::size_t> stream_index_by_path;
    std::map<std::uint64_t, std::size_t> stream_index_by_offset;
    for (const auto& row : stream_rows) {
        const auto [it, inserted] = stream_index_by_offset.emplace(row.offset, stream_index_by_offset.size());
        (void)inserted;
        stream_index_by_path[row.path] = it->second;
    }
    std::sort(rows.begin(), rows.end(), [](const Row& lhs, const Row& rhs) { return lhs.path < rhs.path; });
    bool has_permutation = false;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i].stream_index = stream_index_by_path.at(rows[i].path);
        if (rows[i].stream_index != i) has_permutation = true;
    }

    std::vector<std::uint8_t> out;
    out.insert(out.end(), {'H', 'A', 'L', 'O', 'M', 'A', 'N', '2'});
    append_varint(out, rows.size());
    std::uint64_t flags = 0;
    if (include_hashes) flags |= 1;
    if (has_permutation) flags |= 2;
    append_varint(out, flags);
    append_bytes_with_varint_size(out, solid_v1.value("chunk", std::string()));
    append_bytes_with_varint_size(out, solid_v1.value("format", std::string()));
    std::string previous_path;
    for (const auto& row : rows) {
        std::size_t prefix = 0;
        const auto limit = std::min(previous_path.size(), row.path.size());
        while (prefix < limit && previous_path[prefix] == row.path[prefix]) ++prefix;
        append_varint(out, prefix);
        append_bytes_with_varint_size(out, row.path.substr(prefix));
        append_varint(out, row.size);
        if (has_permutation) append_varint(out, row.stream_index);
        previous_path = row.path;
    }
    if (include_hashes) {
        for (const auto& row : rows) {
            const auto hash = hex_to_bytes(row.sha256);
            if (hash.size() != 32) throw std::runtime_error("invalid file sha256 in solid manifest");
            out.insert(out.end(), hash.begin(), hash.end());
        }
    }
    return out;
}

std::vector<std::uint8_t> decode_solid_files_v2_section_payload(const fs::path& archive, const halo::json& section) {
    auto payload = read_payload_at(archive, section.value("offset", 0ULL), section.value("stored_size", 0ULL));
    if (sha256_hex(payload) != section.value("payload_sha256", std::string())) throw std::runtime_error("solid_files_v2 section payload hash mismatch");
    const auto codec = section.value("codec", std::string());
    if (codec == "halo-solid-files-v2-zlib") return deflate_decode(payload, section.value("raw_size", halo::zlib_decode_limit(payload.size())));
    if (codec == "halo-solid-files-v2-xz") return halo::lzma::decode(payload);
    if (codec == "halo-solid-files-v2-raw") return payload;
    throw std::runtime_error("unsupported solid_files_v2 section codec: " + codec);
}

halo::json solid_files_v2_section_manifest(const fs::path& archive, const halo::json& section) {
    const auto data = decode_solid_files_v2_section_payload(archive, section);
    if (data.size() < 8 || std::string_view(reinterpret_cast<const char*>(data.data()), 8) != "HALOMAN2") {
        throw std::runtime_error("invalid solid_files_v2 magic");
    }
    std::size_t pos = 8;
    const auto count = read_varint(data, pos);
    const auto flags = read_varint(data, pos);
    const bool has_hashes = (flags & 1) != 0;
    const bool has_permutation = (flags & 2) != 0;
    if ((flags & ~std::uint64_t{3}) != 0) throw std::runtime_error("unsupported solid_files_v2 flags");
    const auto chunk_hash = read_string_with_varint_size(data, pos);
    const auto format = read_string_with_varint_size(data, pos);

    struct DecodedRow {
        std::string path;
        std::uint64_t size = 0;
        std::size_t stream_index = 0;
        std::string sha256;
    };
    std::vector<DecodedRow> rows;
    rows.reserve(static_cast<std::size_t>(count));
    std::string previous_path;
    for (std::uint64_t i = 0; i < count; ++i) {
        const auto prefix = read_varint(data, pos);
        if (prefix > previous_path.size()) throw std::runtime_error("invalid solid_files_v2 path prefix");
        auto suffix = read_string_with_varint_size(data, pos);
        const auto path = previous_path.substr(0, static_cast<std::size_t>(prefix)) + suffix;
        const auto size = read_varint(data, pos);
        const auto stream_index = has_permutation ? read_varint(data, pos) : i;
        if (stream_index >= count) throw std::runtime_error("invalid solid_files_v2 stream index");
        rows.push_back({path, size, static_cast<std::size_t>(stream_index), std::string()});
        previous_path = path;
    }
    if (has_hashes) {
        for (auto& row : rows) {
            if (32 > data.size() - pos) throw std::runtime_error("truncated solid_files_v2 hashes");
            std::vector<std::uint8_t> hash(data.begin() + static_cast<std::ptrdiff_t>(pos), data.begin() + static_cast<std::ptrdiff_t>(pos + 32));
            row.sha256 = bytes_to_hex(hash);
            pos += 32;
        }
    }
    if (pos != data.size()) throw std::runtime_error("trailing bytes in solid_files_v2 section");

    std::vector<std::uint64_t> stream_sizes(static_cast<std::size_t>(count));
    for (const auto& row : rows) stream_sizes[row.stream_index] = row.size;
    std::vector<std::uint64_t> stream_offsets(static_cast<std::size_t>(count));
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < stream_sizes.size(); ++i) {
        stream_offsets[i] = offset;
        offset += stream_sizes[i];
    }

    halo::json files = halo::json::array();
    for (const auto& row : rows) {
        halo::json ref = {
            {"hash", chunk_hash},
            {"size", row.size},
            {"solid_offset", stream_offsets[row.stream_index]},
            {"solid_size", row.size},
            {"solid_format", format},
        };
        if (!row.sha256.empty()) ref["sha256"] = row.sha256;
        halo::json file = {
            {"path", row.path},
            {"size", row.size},
            {"codec_layer", "native-" + format},
            {"chunks", halo::json::array({ref})},
        };
        if (!row.sha256.empty()) file["sha256"] = row.sha256;
        files.push_back(std::move(file));
    }
    return files;
}

halo::json write_solid_files_v2_section(std::fstream& out, const halo::json& solid_v1, bool include_hashes) {
    const auto raw = solid_files_v2_raw(solid_v1, include_hashes);
    std::vector<std::uint8_t> best = deflate_encode(raw);
    std::string codec = "halo-solid-files-v2-zlib";
    try {
        auto xz = halo::lzma::encode(raw);
        if (xz.size() < best.size()) {
            best = std::move(xz);
            codec = "halo-solid-files-v2-xz";
        }
    } catch (...) {
        // Keep zlib if the optional external xz path is unavailable.
    }
    if (raw.size() < best.size()) {
        best = raw;
        codec = "halo-solid-files-v2-raw";
    }
    auto section = write_binary_section(out, "solid_files_v2", codec, best);
    section["kind"] = "solid_files_v2";
    section["raw_size"] = raw.size();
    section["file_hashes"] = include_hashes;
    return section;
}

bool looks_like_weight_span(std::span<const std::uint8_t> view) {
    if (view.size() >= 24u && std::string_view(reinterpret_cast<const char*>(view.data()), 4) == "GGUF") return true;
    if (view.size() >= 16u) {
        std::uint64_t header_len = 0;
        for (int i = 0; i < 8; ++i) header_len |= static_cast<std::uint64_t>(view[i]) << (8 * i);
        if (header_len >= 2u && header_len <= view.size() - 8u && view[8] == '{') return true;
    }
    return false;
}

PreparedPackEntry load_pack_entry(const InputEntry& entry, const PackOptions& options) {
    PreparedPackEntry prepared;
    prepared.entry = entry;
    const bool allow_weight_mmap =
        (options.requested_codec == "auto" || options.requested_codec == "safetensors-weight" || options.requested_codec == "gguf-weight") &&
        options.llm.model_path.empty() && !options.enable_context;
    const bool allow_any_bio_mmap =
        (options.requested_codec == "auto" || halo::bio_registry::find_by_alias(options.requested_codec) != nullptr) &&
        options.llm.model_path.empty() && !options.enable_context;
    if (allow_weight_mmap || allow_any_bio_mmap) {
        std::error_code ec;
        const auto fsz = fs::file_size(entry.source, ec);
        if (!ec && fsz >= 8ull * 1024ull * 1024ull) {
            if (auto mf = MappedFile::open_readonly(entry.source); mf) {
                if (allow_weight_mmap && looks_like_weight_span(mf->span())) {
                    prepared.mapped_file = std::move(mf);
                    prepared.hash = sha256_hex(prepared.mapped_file->span());
                    prepared.mapped_file->drop_pages();
                    PreparedChunkPart part;
                    part.mapped_weight = prepared.mapped_file;
                    part.hash = prepared.hash;
                    prepared.chunks.push_back(std::move(part));
                    return prepared;
                }
                if (const auto* bio_desc = allow_any_bio_mmap
                        ? halo::bio_registry::match_mmap_stream(options.requested_codec, mf->span())
                        : nullptr) {
                    constexpr std::size_t kBioChunkTargetBytes = 64ull * 1024ull * 1024ull;
                    const auto spans = bio_desc->plan_chunks
                        ? bio_desc->plan_chunks(mf->span(), kBioChunkTargetBytes)
                        : std::vector<std::pair<std::size_t, std::size_t>>{{0u, mf->span().size()}};
                    if (!spans.empty()) {
                        prepared.mapped_file = std::move(mf);
                        if (spans.size() == 1u) {
                            prepared.hash = sha256_hex(prepared.mapped_file->span());
                            prepared.mapped_file->drop_pages();
                            PreparedChunkPart part;
                            part.mapped_weight = prepared.mapped_file;
                            part.mapped_offset = spans[0].first;
                            part.mapped_size = spans[0].second;
                            part.mapped_bio_codec = bio_desc->id;
                            part.hash = prepared.hash;
                            prepared.chunks.push_back(std::move(part));
                        } else {
                            halo::crypto::Sha256 file_hasher;
                            prepared.chunks.reserve(spans.size());
                            for (const auto& [off, len] : spans) {
                                const auto slice = prepared.mapped_file->span().subspan(off, len);
                                file_hasher.update(slice.data(), slice.size());
                                PreparedChunkPart part;
                                part.mapped_weight = prepared.mapped_file;
                                part.mapped_offset = off;
                                part.mapped_size = len;
                                part.mapped_bio_codec = bio_desc->id;
                                part.hash = sha256_hex(slice);
                                prepared.mapped_file->drop_range(off, len);
                                prepared.chunks.push_back(std::move(part));
                            }
                            prepared.hash = digest_to_hex(file_hasher.finish());
                            prepared.mapped_file->drop_pages();
                        }
                        return prepared;
                    }
                }
            }
        }
    }
    prepared.raw = read_file(entry.source);
    prepared.hash = sha256_hex(prepared.raw);
    prepared.chunks = split_pack_chunks(prepared.raw, options);
    prepared.polyglot_segmented = prepared.chunks.size() > 1 && prepared.chunks.front().polyglot_split;
    if ((options.enable_solid || options.enable_delta) && !prepared.raw.empty()) {
        prepared.syncmer_sketch = halo::sketch::compute_syncmer_sketch(prepared.raw);
    }
    if (options.requested_codec == "auto") {
        prepared.exec_regions = halo::bcj::detect(prepared.raw);
        if (!prepared.exec_regions.empty()) {
            std::uint64_t chunk_begin = 0;
            for (auto& chunk : prepared.chunks) {
                chunk.exec_regions = halo::bcj::slice(prepared.exec_regions, chunk_begin, chunk.raw.size());
                chunk_begin += chunk.raw.size();
            }
        }
    }
    if (options.enable_index || options.requested_codec == "llm-ac-hrr" || options.enable_delta) {
        for (auto& chunk : prepared.chunks) {
            if (auto vector = halo::hrr_embed_bytes(chunk.raw)) chunk.hrr_vector = std::move(*vector);
        }
        if (options.enable_delta) {
            std::vector<std::string> chunk_vectors;
            chunk_vectors.reserve(prepared.chunks.size());
            for (const auto& chunk : prepared.chunks) {
                if (!chunk.hrr_vector) {
                    chunk_vectors.clear();
                    break;
                }
                chunk_vectors.push_back(*chunk.hrr_vector);
            }
            if (!chunk_vectors.empty()) prepared.file_sketch = halo::hrr_bundle_vectors(chunk_vectors);
        }
    }
    const auto image = detect_image(prepared.raw);
    prepared.ladder = image ? media_ladder(*image, prepared.raw) : halo::json(nullptr);
    if (options.enable_solid && options.requested_codec == "auto" && options.llm.model_path.empty() &&
        prepared.ladder.is_null() && prepared.chunks.size() == 1 && !looks_like_native_weight_payload(prepared.raw) &&
        !halo::bio_registry::detect_bio(prepared.raw)) {
        const bool text_like = halo::is_probably_text(prepared.raw);
        const auto max_raw = text_like ? kSolidTextFileMaxRaw : kSolidSmallFileMaxRaw;
        prepared.chunks.front().defer_xz_for_solid = !prepared.raw.empty() && prepared.raw.size() <= max_raw;
    }
    return prepared;
}

std::vector<PreparedPackEntry> load_pack_entries_parallel(
    const std::vector<InputEntry>& entries,
    const PackOptions& options
) {
    if (entries.size() < 2) {
        std::vector<PreparedPackEntry> loaded;
        loaded.reserve(entries.size());
        for (const auto& entry : entries) loaded.push_back(load_pack_entry(entry, options));
        return loaded;
    }
    const auto hardware = std::thread::hardware_concurrency();
    const std::size_t worker_count = std::min<std::size_t>(
        entries.size(),
        g_jobs != 0 ? g_jobs : std::max<std::size_t>(1, hardware == 0 ? 2 : hardware)
    );
    std::queue<std::size_t> pending;
    for (std::size_t index = 0; index < entries.size(); ++index) pending.push(index);
    std::vector<PreparedPackEntry> loaded(entries.size());
    std::vector<std::future<std::pair<std::size_t, PreparedPackEntry>>> futures;
    futures.reserve(worker_count);
    auto launch_next = [&]() {
        const auto index = pending.front();
        pending.pop();
        futures.push_back(std::async(std::launch::async, [&, index]() {
            return std::make_pair(index, load_pack_entry(entries[index], options));
        }));
    };
    while (!pending.empty() && futures.size() < worker_count) launch_next();
    while (!futures.empty()) {
        auto finished = std::move(futures.back());
        futures.pop_back();
        auto [index, entry] = finished.get();
        loaded[index] = std::move(entry);
        if (!pending.empty()) launch_next();
    }
    return loaded;
}

// --profile hot codes multi-chunk files as one solid context per <= 8 MiB run of
// chunks (plan_binary_chunk_groups). Their per-chunk frames are only needed if a
// group is rejected, and pack_archive encodes those on demand, so skip them here.
bool defer_to_binary_groups(const PreparedPackEntry& entry, const PackOptions& options) {
    return options.intent == "hot" && options.enable_solid && options.requested_codec == "auto" &&
           options.llm.model_path.empty() && !options.enable_delta && !entry.mapped_file && entry.chunks.size() >= 2;
}

void encode_unique_entries(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context,
    bool parallel
) {
    std::set<std::string> seen;
    std::vector<std::pair<std::size_t, std::size_t>> unique_indices;
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
        for (std::size_t chunk_index = 0; chunk_index < entries[entry_index].chunks.size(); ++chunk_index) {
            if (chunk_has_stored(entries[entry_index].chunks[chunk_index])) continue;
            if (defer_to_binary_groups(entries[entry_index], options)) continue;
            if (seen.insert(entries[entry_index].chunks[chunk_index].hash).second) unique_indices.push_back({entry_index, chunk_index});
        }
    }
    std::vector<std::size_t> sizes(unique_indices.size());
    for (std::size_t i = 0; i < unique_indices.size(); ++i) sizes[i] = chunk_raw_size(entries[unique_indices[i].first].chunks[unique_indices[i].second]);
    // Automatic chunks may run the same memory-heavy predictor as groups.
    std::vector<std::size_t> order(unique_indices.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    run_unit_pool(parallel ? longest_first(sizes) : order, parallel ? worker_count_for(unique_indices.size()) : 1, [&](std::size_t unit) {
        const auto [entry_index, chunk_index] = unique_indices[unit];
        encode_prepared_chunk(entries[entry_index].chunks[chunk_index], options, encryption_context);
    });
}

// Preserve CDC identities while coding each first-seen contiguous range in one
// bounded context. Later occurrences point at slices of that context, not at
// independently recompressed copies of the same range.
void plan_file_chunk_groups(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context,
    SolidPlan& plan
) {
    if (!options.enable_solid || options.requested_codec != "auto" ||
        !options.llm.model_path.empty() || options.intent == "hot" || options.intent == "agent") return;
    std::map<std::string, std::set<std::string>> owners;
    std::map<std::string, std::size_t> stored_sizes;
    std::set<std::string> occupied_hashes;
    for (const auto& entry : entries) {
        occupied_hashes.insert(entry.hash);
        for (const auto& part : entry.chunks) {
            owners[part.hash].insert(entry.hash);
            stored_sizes[part.hash] = std::max(stored_sizes[part.hash], chunk_stored_size(part));
            occupied_hashes.insert(part.hash);
        }
    }
    // A whole-file candidate also competes with deduplicated CDC storage. Do
    // not consume ranges shared with another file: that would lose cross-file
    // deduplication even when this file's local payload appears smaller.
    // Every candidate depends only on the immutable inputs gathered above, so
    // each one runs its whole competition in the worker pool; results are
    // committed afterwards in original order.
    struct WholeUnit {
        std::size_t entry = 0;
        std::size_t independent_bytes = 0;
        std::optional<PreparedChunkPart> result;
    };
    std::vector<WholeUnit> wholes;
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
        const auto& entry = entries[entry_index];
        if (entry.mapped_file || entry.chunks.size() < 2 || entry.polyglot_segmented || entry.raw.size() > kSolidWholeCorpusMaxRaw) continue;
        std::set<std::string> unique;
        std::size_t independent_bytes = 0;
        bool shared = false;
        for (const auto& part : entry.chunks) {
            if (owners[part.hash].size() > 1) shared = true;
            if (unique.insert(part.hash).second) independent_bytes += stored_sizes[part.hash];
        }
        if (shared) continue;
        wholes.push_back({entry_index, independent_bytes, std::nullopt});
    }
    std::vector<std::size_t> whole_sizes(wholes.size());
    for (std::size_t i = 0; i < wholes.size(); ++i) whole_sizes[i] = entries[wholes[i].entry].raw.size();
    run_unit_pool(longest_first(whole_sizes), worker_count_for(wholes.size()), [&](std::size_t unit) {
        auto& slot = wholes[unit];
        const auto& entry = entries[slot.entry];
        PreparedChunkPart whole;
        whole.raw = entry.raw;
        whole.hash = entry.hash;
        whole.retain_context = true;
        whole.exec_regions = entry.exec_regions;
        encode_prepared_chunk(whole, options, encryption_context);
        if (whole.stored_payload.size() < slot.independent_bytes) {
            if (options.enable_index) whole.hrr_vector = halo::hrr_embed_bytes(whole.raw);
            slot.result = std::move(whole);
        }
    });
    for (auto& slot : wholes) {
        if (!slot.result) continue;
        auto& entry = entries[slot.entry];
        entry.chunks.clear();
        entry.chunks.push_back(std::move(*slot.result));
    }
    std::set<std::string> assigned;
    for (const auto& entry : entries) {
        if (entry.chunks.size() == 1) assigned.insert(entry.chunks.front().hash);
    }
    // Range discovery depends only on chunk hashes and sizes, never on an
    // encoded result, so every range is known before any context is coded.
    struct RangeUnit {
        std::size_t entry = 0;
        std::size_t begin = 0;
        std::size_t end = 0;
        std::size_t raw_bytes = 0;
        std::size_t independent_bytes = 0;
        std::optional<SolidGroup> result;
    };
    std::vector<RangeUnit> ranges;
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
        const auto& entry = entries[entry_index];
        if (entry.mapped_file || entry.chunks.size() < 2 || entry.polyglot_segmented) continue;
        std::size_t begin = 0;
        while (begin < entry.chunks.size()) {
            if (assigned.count(entry.chunks[begin].hash) != 0) {
                ++begin;
                continue;
            }
            std::size_t end = begin;
            std::size_t raw_bytes = 0;
            std::size_t independent_bytes = 0;
            std::set<std::string> range_hashes;
            while (end < entry.chunks.size()) {
                const auto& part = entry.chunks[end];
                if (assigned.count(part.hash) != 0 || part.raw.size() > kSolidWholeCorpusMaxRaw - raw_bytes) break;
                raw_bytes += part.raw.size();
                if (range_hashes.insert(part.hash).second) independent_bytes += stored_sizes[part.hash];
                ++end;
            }
            // Repeated chunks inside this range still share its context;
            // repetitions in later ranges reuse the stored slices instead.
            assigned.insert(range_hashes.begin(), range_hashes.end());
            if (end - begin > 1) ranges.push_back({entry_index, begin, end, raw_bytes, independent_bytes, std::nullopt});
            begin = end;
        }
    }
    std::vector<std::size_t> range_sizes(ranges.size());
    for (std::size_t i = 0; i < ranges.size(); ++i) range_sizes[i] = ranges[i].raw_bytes;
    run_unit_pool(longest_first(range_sizes), worker_count_for(ranges.size()), [&](std::size_t unit) {
        auto& slot = ranges[unit];
        const auto& entry = entries[slot.entry];
        PreparedChunkPart context;
        context.retain_context = true;
        context.raw.reserve(slot.raw_bytes);
        for (std::size_t i = slot.begin; i < slot.end; ++i) {
            const auto& raw = entry.chunks[i].raw;
            halo::bcj::append_shifted(context.exec_regions, entry.chunks[i].exec_regions, context.raw.size());
            context.raw.insert(context.raw.end(), raw.begin(), raw.end());
        }
        context.hash = sha256_hex(context.raw);
        // A preexisting chunk may have the same complete bytes; keep
        // its ordinary record rather than giving it conflicting solid metadata.
        if (occupied_hashes.count(context.hash) != 0) return;
        encode_prepared_chunk(context, options, encryption_context);
        const bool supported = context.codec == kCodecCm3 || context.codec == kCodecCm4 ||
            context.codec == kCodecCm3Prior || context.codec == kCodecCm3Primed ||
            context.codec == kCodecZstd || context.codec == kCodecBcjZstd ||
            context.codec == kCodecBcjXz || context.codec == kCodecBcjCm3 || context.codec == kCodecBcjCm4;
        // Slice references add metadata; insist on a conservative
        // per-slice margin before replacing the independent plan.
        if (!supported || context.stored_payload.size() + 64 * (slot.end - slot.begin) >= slot.independent_bytes) return;
        SolidGroup group;
        group.raw = std::move(context.raw);
        group.hash = context.hash;
        group.codec = context.codec;
        group.format = std::string(context.codec == kCodecCm3 ? kSolidCm3Format :
            context.codec == kCodecCm4 ? kSolidCm4Format :
            context.codec == kCodecCm3Prior ? kSolidCm3PriorFormat :
            context.codec == kCodecCm3Primed ? kSolidCm3PrimedFormat :
            (context.codec == kCodecBcjZstd || context.codec == kCodecBcjXz || context.codec == kCodecBcjCm3 || context.codec == kCodecBcjCm4) ? bcj_solid_format(context.codec) :
            kSolidZstdFormat);
        group.stored_payload = std::move(context.stored_payload);
        group.payload_sha256 = std::move(context.payload_sha256);
        group.chunk_encryption = std::move(context.chunk_encryption);
        slot.result = std::move(group);
    });
    for (auto& slot : ranges) {
        if (!slot.result) continue;
        auto& group = *slot.result;
        // An earlier accepted group may already own these exact bytes.
        if (occupied_hashes.count(group.hash) != 0) continue;
        const auto& entry = entries[slot.entry];
        std::size_t offset = 0;
        for (std::size_t i = slot.begin; i < slot.end; ++i) {
            const auto& part = entry.chunks[i];
            plan.chunk_refs[part.hash] = {
                {"hash", group.hash}, {"size", part.raw.size()},
                {"solid_offset", offset}, {"solid_size", part.raw.size()},
                {"sha256", part.hash}, {"solid_format", group.format},
            };
            offset += part.raw.size();
        }
        occupied_hashes.insert(group.hash);
        plan.groups.push_back(std::move(group));
    }
}

// Chunks that would be stored as independent zstd/raw frames (binary data and
// anything else without a structural lane) lose all cross-chunk context: the
// content-defined chunker caps frames at 256 KiB, so every frame restarts its
// match history. Group consecutive first-seen chunks, across file boundaries,
// into contexts of at most kSolidWholeCorpusMaxRaw (8 MiB) coded as ONE frame.
// Duplicate chunks keep pointing at the first stored slice, so CDC dedup is kept.
//
// Tradeoff: reading any one file of a group decodes its whole group (<= 8 MiB,
// so a few ms at zstd speed) instead of only that file's chunks; every decode
// unit stays <= 8 MiB, which `unpack --in-place` relies on.
constexpr int kHotGroupZstdLevel = 3;

bool groupable_chunk_codec(int codec) {
    return codec == kCodecZstd || codec == kCodecRaw || codec == kCodecBcjZstd || codec == kCodecBcjXz;
}

std::optional<std::string_view> binary_group_format(int codec) {
    switch (codec) {
        case kCodecZstd: return kSolidZstdFormat;
        case kCodecBcjZstd: return kSolidBcjZstdFormat;
        case kCodecBcjXz: return kSolidBcjXzFormat;
        case kCodecBcjCm3: return kSolidBcjCm3Format;
        case kCodecBcjCm4: return kSolidBcjCm4Format;
        case kCodecCm3: return kSolidCm3Format;
        case kCodecCm4: return kSolidCm4Format;
        case kCodecCm3Prior: return kSolidCm3PriorFormat;
        case kCodecCm3Primed: return kSolidCm3PrimedFormat;
        default: return std::nullopt;
    }
}

void plan_binary_chunk_groups(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context,
    SolidPlan& plan
) {
    if (!options.enable_solid || options.requested_codec != "auto" ||
        !options.llm.model_path.empty() || options.enable_delta) return;
    std::set<std::string> occupied_hashes;
    std::map<std::string, std::size_t> stored_sizes;
    for (const auto& entry : entries) {
        for (const auto& part : entry.chunks) {
            occupied_hashes.insert(part.hash);
            stored_sizes[part.hash] = std::max(stored_sizes[part.hash], chunk_stored_size(part));
        }
    }
    for (const auto& group : plan.groups) occupied_hashes.insert(group.hash);
    struct Batch {
        std::vector<const PreparedChunkPart*> parts;
        std::size_t raw_bytes = 0;
        std::size_t independent_bytes = 0;  // what these chunks cost as separate frames (raw size if never encoded)
    };
    std::vector<Batch> batches;
    Batch current;
    std::set<std::string> seen;
    const auto flush = [&]() {
        if (current.parts.size() >= 2) batches.push_back(std::move(current));
        current = Batch{};
    };
    const std::size_t max_group_raw = options.intent == "agent" ? kAgentMaxGroupRaw : kSolidWholeCorpusMaxRaw;
    for (const auto& entry : entries) {
        if (plan.file_refs.count(entry.hash) != 0) continue;
        // Outside hot/agent, a whole-file chunk already carries its own full-file context
        // (plan_file_chunk_groups); only CDC leftovers are independent small frames.
        if (options.intent != "hot" && options.intent != "agent" && entry.chunks.size() < 2) continue;
        for (const auto& part : entry.chunks) {
            if (!groupable_chunk_codec(part.codec) || part.raw.empty() || part.delta_donor_index) continue;
            if (plan.chunk_refs.count(part.hash) != 0 || !seen.insert(part.hash).second) continue;
            if (part.raw.size() > max_group_raw - current.raw_bytes) flush();
            const auto stored = stored_sizes[part.hash];
            current.parts.push_back(&part);
            current.raw_bytes += part.raw.size();
            current.independent_bytes += stored != 0 ? stored : part.raw.size();
        }
    }
    flush();
    if (batches.empty()) return;
    std::vector<std::optional<SolidGroup>> results(batches.size());
    const auto encode_batch = [&](std::size_t index) {
        const auto& batch = batches[index];
        PreparedChunkPart context;
        context.retain_context = true;
        context.zstd_level = options.intent == "hot" ? kHotGroupZstdLevel : 0;
        context.raw.reserve(batch.raw_bytes);
        for (const auto* part : batch.parts) {
            halo::bcj::append_shifted(context.exec_regions, part->exec_regions, context.raw.size());
            context.raw.insert(context.raw.end(), part->raw.begin(), part->raw.end());
        }
        context.hash = sha256_hex(context.raw);
        if (occupied_hashes.count(context.hash) != 0) return;
        encode_prepared_chunk(context, options, encryption_context);
        const auto format = binary_group_format(context.codec);
        // Slice references add manifest bytes; keep a per-slice margin.
        if (!format || context.stored_payload.size() + 64 * batch.parts.size() >= batch.independent_bytes) return;
        SolidGroup group;
        group.raw = std::move(context.raw);
        group.hash = context.hash;
        group.codec = context.codec;
        group.format = std::string(*format);
        group.stored_payload = std::move(context.stored_payload);
        group.payload_sha256 = std::move(context.payload_sha256);
        group.chunk_encryption = std::move(context.chunk_encryption);
        results[index] = std::move(group);
    };
    std::vector<std::size_t> batch_sizes(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) batch_sizes[i] = batches[i].raw_bytes;
    run_unit_pool(longest_first(batch_sizes), worker_count_for(batches.size()), encode_batch);
    for (std::size_t i = 0; i < batches.size(); ++i) {
        if (!results[i]) continue;
        auto& group = *results[i];
        std::size_t offset = 0;
        for (const auto* part : batches[i].parts) {
            plan.chunk_refs[part->hash] = {
                {"hash", group.hash}, {"size", part->raw.size()},
                {"solid_offset", offset}, {"solid_size", part->raw.size()},
                {"sha256", part->hash}, {"solid_format", group.format},
            };
            offset += part->raw.size();
        }
        plan.groups.push_back(std::move(group));
    }
}

std::size_t stored_size_for_entry(const PreparedPackEntry& entry) {
    std::size_t total = 0;
    for (const auto& chunk : entry.chunks) total += chunk_stored_size(chunk);
    return total;
}

void apply_safetensors_delta_mst(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    const bool allowed_codec = (options.requested_codec == "auto" || options.requested_codec == "safetensors-weight");
    // Auto-enable HSN3 multi-model weight deltas whenever >=2 Safetensors files are packed (disable with --delta-depth 0).
    if (!allowed_codec || options.delta_depth == 0) return;

    struct StNode {
        std::size_t entry_idx = 0;
        halo_native_safetensors::LineageSample sample;
        bool mostly_f32 = false;
        std::uint64_t standalone_mbit = 5400u;
    };
    std::vector<StNode> nodes;
    std::set<std::string> seen_hashes;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (entry_raw_size(entries[i]) < 256u) continue;
        // Identical files already deduplicate via content-addressed chunk hashes.
        if (!seen_hashes.insert(entries[i].hash).second) continue;
        halo_native_safetensors::LineageSample s;
        if (!halo_native_safetensors::try_sample_lineage(entry_bytes(entries[i]), s)) continue;
        std::uint64_t f32_bytes = 0;
        for (const auto& t : s.tensors) {
            if (t.dtype == "F32") f32_bytes += t.nbytes;
        }
        StNode node;
        node.entry_idx = i;
        node.mostly_f32 = (f32_bytes * 2u >= s.total_tensor_bytes);
        node.standalone_mbit = node.mostly_f32 ? 6700u : 5400u;
        node.sample = std::move(s);
        nodes.push_back(std::move(node));
    }
    if (nodes.size() < 2u) return;

    const std::size_t n = nodes.size();
    std::vector<std::uint64_t> edge_mbit(n * n, 8000u);
    for (std::size_t tgt = 0; tgt < n; ++tgt) {
        for (std::size_t don = 0; don < n; ++don) {
            if (tgt == don) continue;
            edge_mbit[tgt * n + don] = halo_native_safetensors::estimate_delta_mbit_per_byte(
                nodes[tgt].sample,
                nodes[don].sample
            );
        }
    }

    // Build a depth-bounded Minimum Spanning Forest (Prim-style), rooting each component on
    // the smallest non-F32 (BF16/F16) checkpoint so BF16->F32 and Base->SFT->Instruct chains
    // emerge automatically regardless of filename order.
    std::vector<bool> visited(n, false);
    std::vector<std::optional<std::size_t>> parent_node(n, std::nullopt);
    std::vector<std::size_t> node_depth(n, 0);

    std::size_t visited_count = 0;
    while (visited_count < n) {
        std::size_t best_tgt = n;
        std::size_t best_don = n;
        std::uint64_t best_saving = 0;
        for (std::size_t don = 0; don < n; ++don) {
            if (!visited[don] || node_depth[don] >= options.delta_depth) continue;
            for (std::size_t tgt = 0; tgt < n; ++tgt) {
                if (visited[tgt]) continue;
                const std::uint64_t cost = edge_mbit[tgt * n + don];
                const std::uint64_t base = nodes[tgt].standalone_mbit;
                if (cost + 350u >= base) continue;  // require >= ~6% savings over standalone HSN2
                const std::uint64_t saving = (base - cost) * (nodes[tgt].sample.total_tensor_bytes / 1024u + 1u);
                if (saving > best_saving) {
                    best_saving = saving;
                    best_tgt = tgt;
                    best_don = don;
                }
            }
        }
        if (best_tgt < n) {
            visited[best_tgt] = true;
            parent_node[best_tgt] = best_don;
            node_depth[best_tgt] = node_depth[best_don] + 1u;
            ++visited_count;
            continue;
        }
        // Start a new component root: prefer BF16/F16 over F32, then smallest total_tensor_bytes.
        std::size_t root = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (visited[i]) continue;
            if (root == n ||
                (nodes[i].mostly_f32 != nodes[root].mostly_f32 && !nodes[i].mostly_f32) ||
                (nodes[i].mostly_f32 == nodes[root].mostly_f32 &&
                 nodes[i].sample.total_tensor_bytes < nodes[root].sample.total_tensor_bytes)) {
                root = i;
            }
        }
        visited[root] = true;
        node_depth[root] = 0;
        ++visited_count;
    }

    struct DeltaJob {
        std::size_t target_entry = 0;
        std::vector<std::size_t> donor_entries;
        std::size_t depth = 0;
        std::optional<PreparedChunkPart> result;
    };

    // Also support cross-shard donor resolution (e.g. unsharded model from 2..N donor shards,
    // or a sharded fine-tune whose tensor boundaries shifted across donor shards):
    // for any node, check if multiple visited nodes together cover strictly more tensors than
    // its single MST parent (respecting delta_depth and DAG order).
    auto canon_tensor_name = [](std::string_view name) -> std::string_view {
        if (name.starts_with("model.language_model.")) return name.substr(21u);
        if (name.starts_with("language_model.model.")) return name.substr(21u);
        if (name.starts_with("language_model.")) return name.substr(15u);
        if (name.starts_with("model.")) return name.substr(6u);
        return name;
    };

    std::vector<std::set<std::string_view>> node_tensor_names(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (const auto& t : nodes[i].sample.tensors) node_tensor_names[i].insert(canon_tensor_name(t.name));
    }

    // Re-evaluate multi-shard coverage for any unparented root or partially covered child using
    // earlier-depth nodes (strictly lower topological rank so the donor graph stays a DAG).
    std::vector<std::size_t> topo_rank(n, 0);
    {
        // Order roots first (smallest shards first so fine-grained base shards anchor merged children),
        // then children by increasing depth.
        std::vector<std::size_t> ord(n);
        for (std::size_t i = 0; i < n; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
            if (node_depth[a] != node_depth[b]) return node_depth[a] < node_depth[b];
            if (nodes[a].sample.total_tensor_bytes != nodes[b].sample.total_tensor_bytes) {
                return nodes[a].sample.total_tensor_bytes < nodes[b].sample.total_tensor_bytes;
            }
            return a < b;
        });
        for (std::size_t r = 0; r < n; ++r) topo_rank[ord[r]] = r;
    }

    std::vector<DeltaJob> jobs;
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<std::size_t> donors;
        std::set<std::string_view> covered;
        std::size_t max_parent_depth = 0;

        if (parent_node[i]) {
            const std::size_t p = *parent_node[i];
            donors.push_back(nodes[p].entry_idx);
            max_parent_depth = node_depth[p];
            for (const auto& t : nodes[i].sample.tensors) {
                const auto cn = canon_tensor_name(t.name);
                if (node_tensor_names[p].count(cn) != 0u) covered.insert(cn);
            }
        }

        // If target still has uncovered tensors, greedily pull additional compatible shards from
        // strictly lower topo_rank nodes (guaranteed cycle-free DAG!).
        if (covered.size() < node_tensor_names[i].size()) {
            while (donors.size() < 16u && covered.size() < node_tensor_names[i].size()) {
                std::size_t best_d = n;
                std::uint64_t best_score = 0;
                for (std::size_t d = 0; d < n; ++d) {
                    if (d == i || topo_rank[d] >= topo_rank[i]) continue;
                    if (node_depth[d] >= options.delta_depth) continue;
                    if (std::find(donors.begin(), donors.end(), nodes[d].entry_idx) != donors.end()) continue;
                    std::size_t gain = 0;
                    for (const auto& t : nodes[i].sample.tensors) {
                        const auto cn = canon_tensor_name(t.name);
                        if (covered.count(cn) == 0u && node_tensor_names[d].count(cn) != 0u) ++gain;
                    }
                    if (gain == 0u) continue;
                    const std::uint64_t closeness = 8001u - std::min<std::uint64_t>(edge_mbit[i * n + d], 8000u);
                    const std::uint64_t score = static_cast<std::uint64_t>(gain) * closeness;
                    if (score > best_score) {
                        best_score = score;
                        best_d = d;
                    }
                }
                if (best_d == n || best_score == 0u) break;
                donors.push_back(nodes[best_d].entry_idx);
                if (node_depth[best_d] > max_parent_depth) max_parent_depth = node_depth[best_d];
                for (const auto& t : nodes[i].sample.tensors) {
                    const auto cn = canon_tensor_name(t.name);
                    if (node_tensor_names[best_d].count(cn) != 0u) covered.insert(cn);
                }
            }
        }

        if (donors.empty()) continue;
        // If no single parent was picked by MST, require >= 25% tensor coverage across multi-shards.
        if (!parent_node[i] && covered.size() * 4u < node_tensor_names[i].size()) continue;
        jobs.push_back({nodes[i].entry_idx, std::move(donors), max_parent_depth + 1u, std::nullopt});
    }
    if (jobs.empty()) return;

    std::vector<std::size_t> job_sizes(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) job_sizes[i] = entry_raw_size(entries[jobs[i].target_entry]);
    // Encode each child sequentially with full internal multi-threaded stream coding to keep
    // peak working memory bounded to O(1 model) even on 8B-70B multi-model vaults!
    for (const std::size_t idx : longest_first(job_sizes)) {
        auto& job = jobs[idx];
        const auto& target = entries[job.target_entry];
        std::vector<std::span<const std::uint8_t>> donor_spans;
        donor_spans.reserve(job.donor_entries.size());
        for (const std::size_t de : job.donor_entries) donor_spans.emplace_back(entry_bytes(entries[de]));
        auto delta_payload = halo_native_safetensors::encode_delta_payload_multi(entry_bytes(target), donor_spans);
        auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, delta_payload, target.hash);
        const std::size_t existing = stored_size_for_entry(target);
        if (existing > 0u && stored_payload.size() >= existing) continue;
        if (stored_payload.size() >= entry_raw_size(target)) continue;
        PreparedChunkPart part;
        if (target.mapped_file) part.mapped_weight = target.mapped_file;
        else part.raw = target.raw;
        part.hash = target.hash;
        part.codec = kCodecSafetensorsDelta;
        part.delta_donor_index = job.donor_entries.front();
        if (job.donor_entries.size() > 1u) part.delta_donor_indices = job.donor_entries;
        part.hrr_vector = target.file_sketch;
        part.stored_payload = std::move(stored_payload);
        part.payload_sha256 = sha256_hex(part.stored_payload);
        part.chunk_encryption = std::move(chunk_encryption);
        maybe_spill_chunk(part);
        job.result = std::move(part);
        if (target.mapped_file) target.mapped_file->drop_pages();
    }

    for (auto& job : jobs) {
        if (!job.result) continue;
        auto& target = entries[job.target_entry];
        target.chunks = {std::move(*job.result)};
        target.delta_chain_depth = job.depth;
    }
    for (auto& entry : entries) {
        if (entry.mapped_file) entry.mapped_file->drop_pages();
    }
}

void apply_gguf_delta_mst(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    const bool allowed_codec = (options.requested_codec == "auto" || options.requested_codec == "gguf-weight");
    // Auto-enable HGD2 multi-GGUF weight deltas whenever >=2 GGUF files are packed (disable with --delta-depth 0).
    if (!allowed_codec || options.delta_depth == 0) return;

    struct GgufNode {
        std::size_t entry_idx = 0;
        halo_native_gguf::LineageSample sample;
    };
    std::vector<GgufNode> nodes;
    std::set<std::string> seen_hashes;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (entry_raw_size(entries[i]) < 256u) continue;
        if (!seen_hashes.insert(entries[i].hash).second) continue;
        halo_native_gguf::LineageSample s;
        if (!halo_native_gguf::try_sample_lineage(entry_bytes(entries[i]), s)) continue;
        nodes.push_back({i, std::move(s)});
    }
    if (nodes.size() < 2u) return;

    const std::size_t n = nodes.size();
    std::vector<std::uint64_t> edge_mbit(n * n, 8000u);
    for (std::size_t tgt = 0; tgt < n; ++tgt) {
        for (std::size_t don = 0; don < n; ++don) {
            if (tgt == don) continue;
            edge_mbit[tgt * n + don] = halo_native_gguf::estimate_delta_mbit_per_byte(nodes[tgt].sample, nodes[don].sample);
        }
    }

    std::vector<bool> visited(n, false);
    std::vector<std::optional<std::size_t>> parent_node(n, std::nullopt);
    std::vector<std::size_t> node_depth(n, 0);
    std::size_t visited_count = 0;
    while (visited_count < n) {
        std::size_t best_tgt = n;
        std::size_t best_don = n;
        std::uint64_t best_saving = 0;
        for (std::size_t don = 0; don < n; ++don) {
            if (!visited[don] || node_depth[don] >= options.delta_depth) continue;
            for (std::size_t tgt = 0; tgt < n; ++tgt) {
                if (visited[tgt]) continue;
                const std::uint64_t cost = edge_mbit[tgt * n + don];
                if (cost + 400u >= 7600u) continue;
                const std::uint64_t saving = (7600u - cost) * (nodes[tgt].sample.total_tensor_bytes / 1024u + 1u);
                if (saving > best_saving) {
                    best_saving = saving;
                    best_tgt = tgt;
                    best_don = don;
                }
            }
        }
        if (best_tgt < n) {
            visited[best_tgt] = true;
            parent_node[best_tgt] = best_don;
            node_depth[best_tgt] = node_depth[best_don] + 1u;
            ++visited_count;
            continue;
        }
        std::size_t root = n;
        for (std::size_t i = 0; i < n; ++i) {
            if (visited[i]) continue;
            if (root == n || nodes[i].sample.total_tensor_bytes < nodes[root].sample.total_tensor_bytes) root = i;
        }
        visited[root] = true;
        node_depth[root] = 0;
        ++visited_count;
    }

    struct GgufDeltaJob {
        std::size_t target_entry = 0;
        std::size_t donor_entry = 0;
        std::size_t depth = 0;
        std::optional<PreparedChunkPart> result;
    };
    std::vector<GgufDeltaJob> jobs;
    for (std::size_t i = 0; i < n; ++i) {
        if (!parent_node[i]) continue;
        jobs.push_back({nodes[i].entry_idx, nodes[*parent_node[i]].entry_idx, node_depth[i], std::nullopt});
    }
    if (jobs.empty()) return;

    std::vector<std::size_t> job_sizes(jobs.size());
    for (std::size_t i = 0; i < jobs.size(); ++i) job_sizes[i] = entry_raw_size(entries[jobs[i].target_entry]);
    for (const std::size_t idx : longest_first(job_sizes)) {
        auto& job = jobs[idx];
        const auto& target = entries[job.target_entry];
        const auto& donor = entries[job.donor_entry];
        auto delta_payload = halo_native_gguf::encode_delta_payload(entry_bytes(target), entry_bytes(donor));
        auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, delta_payload, target.hash);
        const std::size_t existing = stored_size_for_entry(target);
        if (existing > 0u && stored_payload.size() >= existing) continue;
        if (stored_payload.size() >= entry_raw_size(target)) continue;
        PreparedChunkPart part;
        if (target.mapped_file) part.mapped_weight = target.mapped_file;
        else part.raw = target.raw;
        part.hash = target.hash;
        part.codec = kCodecGgufDelta;
        part.delta_donor_index = job.donor_entry;
        part.hrr_vector = target.file_sketch;
        part.stored_payload = std::move(stored_payload);
        part.payload_sha256 = sha256_hex(part.stored_payload);
        part.chunk_encryption = std::move(chunk_encryption);
        maybe_spill_chunk(part);
        job.result = std::move(part);
        if (target.mapped_file) target.mapped_file->drop_pages();
    }

    for (auto& job : jobs) {
        if (!job.result) continue;
        auto& target = entries[job.target_entry];
        target.chunks = {std::move(*job.result)};
        target.delta_chain_depth = job.depth;
    }
    for (auto& entry : entries) {
        if (entry.mapped_file) entry.mapped_file->drop_pages();
    }
}

std::optional<std::string> paired_r1_key_for_r2(const std::string& archive_path) {
    static constexpr std::pair<std::string_view, std::string_view> kSuffixPairs[] = {
        {"_2.fastq", "_1.fastq"},
        {"_2.fq", "_1.fq"},
        {"_R2.fastq", "_R1.fastq"},
        {"_R2.fq", "_R1.fq"},
        {"_R2_001.fastq", "_R1_001.fastq"},
        {"_R2_001.fq", "_R1_001.fq"},
        {".R2.fastq", ".R1.fastq"},
        {".R2.fq", ".R1.fq"},
        {"_2.fastq.gz", "_1.fastq.gz"},
        {"_2.fq.gz", "_1.fq.gz"},
        {"_R2.fastq.gz", "_R1.fastq.gz"},
        {"_R2.fq.gz", "_R1.fq.gz"},
        {"_R2_001.fastq.gz", "_R1_001.fastq.gz"},
        {"_R2_001.fq.gz", "_R1_001.fq.gz"},
        {".R2.fastq.gz", ".R1.fastq.gz"},
        {".R2.fq.gz", ".R1.fq.gz"},
    };
    for (const auto& [r2s, r1s] : kSuffixPairs) {
        if (archive_path.size() > r2s.size() &&
            archive_path.compare(archive_path.size() - r2s.size(), r2s.size(), r2s) == 0) {
            return archive_path.substr(0, archive_path.size() - r2s.size()) + std::string(r1s);
        }
    }
    return std::nullopt;
}

void apply_bio_paired_deltas(
    std::vector<PreparedPackEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    if (options.requested_codec != "auto" || !options.llm.model_path.empty() || options.delta_depth == 0) return;
    constexpr std::size_t kMaxPairedBytes = 512ull * 1024ull * 1024ull;
    std::unordered_map<std::string, std::size_t> by_path;
    by_path.reserve(entries.size() * 2u + 1u);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        by_path.emplace(entries[i].entry.archive_path, i);
    }

    struct PairJob {
        std::size_t r1_idx = 0;
        std::size_t r2_idx = 0;
        std::optional<PreparedChunkPart> result;
    };
    std::vector<PairJob> jobs;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto r1_path = paired_r1_key_for_r2(entries[i].entry.archive_path);
        if (!r1_path) continue;
        const auto it = by_path.find(*r1_path);
        if (it == by_path.end() || it->second == i) continue;
        const auto r1_span = entry_bytes(entries[it->second]);
        const auto r2_span = entry_bytes(entries[i]);
        if (r1_span.empty() || r2_span.empty() || r1_span.size() > kMaxPairedBytes || r2_span.size() > kMaxPairedBytes) continue;
        const auto is_fq_or_gz = [](std::span<const std::uint8_t> s) {
            return s[0] == '@' || (s.size() >= 18u && s[0] == 0x1fu && s[1] == 0x8bu && s[2] == 0x08u);
        };
        if (!is_fq_or_gz(r1_span) || !is_fq_or_gz(r2_span)) continue;
        if (!halo::bio::is_bio_candidate(r1_span) || !halo::bio::is_bio_candidate(r2_span)) continue;
        jobs.push_back({it->second, i, std::nullopt});
    }
    if (jobs.empty()) return;

    for (auto& job : jobs) {
        auto& r1 = entries[job.r1_idx];
        auto& r2 = entries[job.r2_idx];
        std::vector<std::uint8_t> paired_payload;
        try {
            paired_payload = halo::bio::encode_paired_payload(entry_bytes(r2), entry_bytes(r1));
        } catch (const std::exception&) {
            continue;
        }
        if (paired_payload.size() >= entry_raw_size(r2)) continue;
        auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, paired_payload, r2.hash);
        const std::size_t existing = stored_size_for_entry(r2);
        if (existing > 0u && stored_payload.size() >= existing) continue;
        PreparedChunkPart part;
        if (r2.mapped_file) {
            part.mapped_weight = r2.mapped_file;
            part.mapped_offset = 0;
            part.mapped_size = r2.mapped_file->size;
            part.mapped_bio_codec = kCodecBioFastq;
        } else {
            part.raw = r2.raw;
        }
        part.hash = r2.hash;
        part.codec = kCodecBioFastqPair;
        part.delta_donor_index = job.r1_idx;
        part.stored_payload = std::move(stored_payload);
        part.payload_sha256 = sha256_hex(part.stored_payload);
        part.chunk_encryption = std::move(chunk_encryption);
        maybe_spill_chunk(part);
        job.result = std::move(part);
        if (r2.mapped_file) r2.mapped_file->drop_pages();
        if (r1.mapped_file) r1.mapped_file->drop_pages();
    }

    for (auto& job : jobs) {
        if (!job.result) continue;
        auto& r2 = entries[job.r2_idx];
        r2.chunks = {std::move(*job.result)};
        r2.delta_chain_depth = 1u;
    }
}

void apply_delta_donors(std::vector<PreparedPackEntry>& entries, const PackOptions& options, const EncryptionContext& encryption_context) {
    if (!options.enable_delta) return;
    for (std::size_t index = 0; index < entries.size(); ++index) {
        auto& entry = entries[index];
        if (entry.mapped_file) continue;
        if (!entry.chunks.empty() &&
            (entry.chunks.front().codec == kCodecSafetensorsDelta || entry.chunks.front().codec == kCodecGgufDelta || entry.chunks.front().codec == kCodecBioFastqPair)) continue;
        const bool has_sketch = entry.file_sketch.has_value() || entry.syncmer_sketch.count > 0;
        if (entry.raw.size() < kDeltaMinRawBytes || !has_sketch || options.delta_depth == 0) continue;
        std::optional<std::size_t> donor_index;
        double donor_score = options.delta_tau;
        for (std::size_t candidate = 0; candidate < index; ++candidate) {
            const auto& donor = entries[candidate];
            if (donor.raw.empty() || donor.delta_chain_depth >= options.delta_depth) continue;
            const bool donor_has_sketch = donor.file_sketch.has_value() || donor.syncmer_sketch.count > 0;
            if (!donor_has_sketch) continue;
            const double hrr_score = (entry.file_sketch && donor.file_sketch)
                ? halo::hrr_similarity(*entry.file_sketch, *donor.file_sketch)
                : -1.0;
            const double sync_score = (entry.syncmer_sketch.count > 0 && donor.syncmer_sketch.count > 0)
                ? halo::sketch::syncmer_jaccard(entry.syncmer_sketch, donor.syncmer_sketch)
                : -1.0;
            const double score = std::max(hrr_score, sync_score);
            if (score >= options.delta_tau && (!donor_index || score > donor_score)) {
                donor_index = candidate;
                donor_score = score;
            }
        }
        if (!donor_index) continue;
        const auto& donor = entries[*donor_index];
        auto delta_payload = zstd_encode_with_ref_prefix(entry.raw, donor.raw);
        if (zstd_decode_with_ref_prefix(delta_payload, donor.raw, entry.raw.size()) != entry.raw) {
            throw std::runtime_error("delta-zstd roundtrip guard failed for " + entry.entry.archive_path);
        }
        PreparedChunkPart delta_part;
        delta_part.raw = entry.raw;
        delta_part.hash = entry.hash;
        delta_part.codec = kCodecDeltaZstd;
        delta_part.delta_donor_index = *donor_index;
        delta_part.hrr_vector = entry.file_sketch;
        auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, delta_payload, delta_part.hash);
        if (stored_payload.size() >= stored_size_for_entry(entry)) continue;
        delta_part.stored_payload = std::move(stored_payload);
        delta_part.payload_sha256 = sha256_hex(delta_part.stored_payload);
        delta_part.chunk_encryption = std::move(chunk_encryption);
        entry.chunks = {std::move(delta_part)};
        entry.delta_chain_depth = donor.delta_chain_depth + 1;
    }
}

bool can_defer_individual_codecs_for_whole_solid(const std::vector<PreparedPackEntry>& entries, const PackOptions& options) {
    const bool classical = options.requested_codec == "auto" && options.llm.model_path.empty();
    const bool forced_cm4 = options.requested_codec == "cm4" || options.requested_codec == "bcj-cm4";
    const bool deterministic = (options.requested_codec == "llm-ac-det" || options.requested_codec == "auto") && !options.llm.model_path.empty();
    if (!options.enable_solid || (!classical && !forced_cm4 && !deterministic) || options.enable_delta) return false;
    const std::size_t whole_limit = options.intent == "agent" ? kAgentMaxGroupRaw : kSolidWholeCorpusMaxRaw;
    std::set<std::string> seen;
    std::size_t count = 0;
    std::size_t raw_size = 0;
    for (const auto& entry : entries) {
        // The container transform must see its complete compressed stream
        // before any folder-solid candidate can consume it opaquely.
        if (options.requested_codec == "auto" && halo::container_lane::candidate(entry.raw)) return false;
        if (deterministic && solid_modality_key(entry) != "text") return false;
        if (!solid_candidate(entry, options)) return false;
        if (!seen.insert(entry.hash).second) continue;
        raw_size += entry.raw.size();
        if (raw_size > whole_limit) return false;
        ++count;
    }
    return count >= kSolidMinGroupFiles;
}

std::vector<PreparedPackEntry> prepare_pack_entries(
    const std::vector<InputEntry>& entries,
    const PackOptions& options,
    const EncryptionContext& encryption_context
) {
    const bool llm_path_configured = !options.llm.model_path.empty();
    const bool forced_llm_codec = options.requested_codec == "llm-ac" || options.requested_codec == "llm-ac-hrr" || options.requested_codec == "llm-ac-det";
    const bool parallel = !llm_path_configured && !forced_llm_codec;
    auto prepared = parallel ? load_pack_entries_parallel(entries, options) : std::vector<PreparedPackEntry>{};
    if (!parallel) {
        prepared.reserve(entries.size());
        for (const auto& entry : entries) prepared.push_back(load_pack_entry(entry, options));
    }
    // Never trap 1..3 small files in zstd when too few unique solid candidates
    // exist to form any solid group (kSolidMinGroupFiles = 4).
    {
        std::set<std::string> deferred_hashes;
        for (const auto& entry : prepared) {
            if (entry.chunks.size() == 1 && entry.chunks.front().defer_xz_for_solid) {
                deferred_hashes.insert(entry.hash);
            }
        }
        if (deferred_hashes.size() < kSolidMinGroupFiles) {
            for (auto& entry : prepared) {
                for (auto& chunk : entry.chunks) chunk.defer_xz_for_solid = false;
            }
        }
    }
    if (!can_defer_individual_codecs_for_whole_solid(prepared, options)) {
        // Pre-plan and encode weight MST delta children FIRST so encode_unique_entries
        // skips wasted standalone HSN2/HGN2 work on derived checkpoints!
        apply_safetensors_delta_mst(prepared, options, encryption_context);
        apply_gguf_delta_mst(prepared, options, encryption_context);
        apply_bio_paired_deltas(prepared, options, encryption_context);
        encode_unique_entries(prepared, options, encryption_context, parallel);
    }
    apply_delta_donors(prepared, options, encryption_context);
    return prepared;
}

#ifdef HALO_HAS_DET_CODEC
// Builds the HSEM section from the passages the HLN6/HLN7 pass pooled. A file's passages
// come from the unit(s) its chunk refs point at (a whole chunk, or a slice of a solid group).
halo::json write_hsem_section(std::fstream& out, const halo::json& files, const std::vector<PreparedPackEntry>& prepared_entries, const std::string& model_sha256_hex, int tap, const std::string& hsem_mode) {
    std::vector<halo::hsem::DocInput> docs;
    for (std::size_t f = 0; f < files.size(); ++f) {
        halo::hsem::DocInput doc;
        doc.doc_id = static_cast<std::uint32_t>(f);
        doc.size = files[f].value("size", 0ULL);
        std::uint64_t file_offset = 0;
        if (f >= prepared_entries.size()) throw std::runtime_error("HSEM file/prepared entry mismatch");
        const auto& raw = prepared_entries[f].raw;
        for (const auto& ref : files[f].value("chunks", halo::json::array())) {
            const auto size = ref.value("size", 0ULL);
            const auto unit_offset = ref.value("solid_offset", 0ULL);
            const auto unit = g_hsem.units.find(ref.value("hash", std::string()));
            if (unit != g_hsem.units.end()) {
                for (const auto& p : unit->second) {
                    if (p.start < unit_offset || p.end > unit_offset + size) continue;
                    auto shifted = p;
                    shifted.start = p.start - unit_offset + file_offset;
                    shifted.end = p.end - unit_offset + file_offset;
                    shifted.receipt = halo::hsem::make_receipt(raw.data(), raw.size(), shifted.start, shifted.end);
                    doc.passages.push_back(std::move(shifted));
                }
            }
            file_offset += size;
        }
        if (!doc.passages.empty()) docs.push_back(std::move(doc));
    }
    if (docs.empty()) return nullptr;
    halo::hsem::Section sec;
    if (hsem_mode == "int8") {
        sec = halo::hsem::build_section_with_options(docs, tap, model_sha256_hex, halo::hsem::kVersionV1, 0);
    } else if (hsem_mode == "rabitq1") {
        sec = halo::hsem::build_section_with_options(docs, tap, model_sha256_hex, halo::hsem::kVersionV2, 1);
    } else if (hsem_mode == "rabitq2") {
        sec = halo::hsem::build_section_with_options(docs, tap, model_sha256_hex, halo::hsem::kVersionV2, 2);
    } else if (hsem_mode == "blockquant2") {
        sec = halo::hsem::build_section_with_options(docs, tap, model_sha256_hex, halo::hsem::kVersionV4, halo::hsem::kBqBits);
    } else if (hsem_mode == "flyhash") {
        sec = halo::hsem::build_section_with_options(docs, tap, model_sha256_hex, halo::hsem::kVersionV3, halo::hsem::kFlyTopK);
    } else {
        sec = halo::hsem::build_section(docs, tap, model_sha256_hex);
    }
    return write_binary_section(out, "hsem", "halo-hsem1", halo::hsem::encode_section(sec));
}
#endif

void pack_archive(const fs::path& source, const fs::path& archive, const PackOptions& options) {
    if (options.requested_codec == "llm-ac" || options.requested_codec == "llm-ac-hrr") {
        throw std::runtime_error("codec " + std::to_string(codec_id(options.requested_codec)) + " (" + options.requested_codec +
                                 ") is reserved: it required the retired float llama lane; use codec 13 (llm-ac-det/HDET1) for new archives");
    }
    if (!archive.parent_path().empty()) fs::create_directories(archive.parent_path());
    const auto entries = collect_entries(source, archive);
    const auto directories = collect_directories(source);
    const auto encryption_context = make_encryption_context(options.password);
    if (options.enable_substr_index && encryption_context.enabled) {
        throw std::runtime_error("--substr-index is not supported for encrypted archives (substring index is not encrypted)");
    }
#ifdef HALO_HAS_DET_CODEC
    g_hsem.units.clear();
    g_hsem.enabled = options.enable_hsem;
    g_hsem.tap = options.hsem_tap;
    if (options.enable_hsem && options.llm.model_path.empty()) throw std::runtime_error("--hsem needs the HDET1 model (--model, or --profile archival with HDET1_MODEL)");
    if (options.enable_hsem && encryption_context.enabled) throw std::runtime_error("--hsem is not supported for encrypted archives (semantic vectors are not encrypted)");
#else
    if (options.enable_hsem) throw std::runtime_error("--hsem requires native HDET1 codec support");
#endif
    fs::path temp = archive;
    temp += ".tmp";
    struct SpillGuard {
        fs::path dir;
        explicit SpillGuard(const fs::path& d) : dir(d) {
            std::error_code ec;
            fs::create_directories(dir, ec);
            g_pack_spill_dir = dir;
        }
        ~SpillGuard() {
            g_pack_spill_dir.clear();
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    };
    SpillGuard spill_guard(fs::path(archive.string() + ".spill.tmp"));
    std::fstream out(temp, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open archive output: " + temp.string());
    halo::HaloHeader header;
    header.format_minor = 3;
    const std::string model_sha256_hex = options.llm.model_path.empty() ? std::string() : model_file_sha256_cached(options.llm.model_path);
    header.model_hash = model_sha256_hex.empty() ? zero_model_hash() : hex_to_sha256_digest(model_sha256_hex);
    const auto profiles = active_profiles(options);
    header.profile_flags = halo::profile_flags(profiles);
    write_header_at_start(out, header);

    std::map<std::string, ChunkRecord> chunks;
    std::map<std::string, std::vector<std::uint8_t>> encoded_payloads;
    std::vector<std::string> chunk_order;
    halo::json files = halo::json::array();
    std::map<std::string, std::map<std::string, int>> terms;
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> context_entries;
    std::map<std::string, std::string> hrr_chunk_vectors;
    std::map<std::string, std::string> hrr_file_bundles;
    std::map<std::string, std::uint32_t> path_doc_ids;
    PackOptions effective_options = options;
    effective_options.single_prior_unit = (entries.size() == 1);
    auto prepared_entries = prepare_pack_entries(entries, effective_options, encryption_context);
    auto solid_plan = plan_solid_groups(prepared_entries, effective_options, encryption_context);
    plan_file_chunk_groups(prepared_entries, effective_options, encryption_context, solid_plan);
    plan_binary_chunk_groups(prepared_entries, effective_options, encryption_context, solid_plan);
    // Chunks no earlier stage encoded (for example CDC leftovers when a group lost,
    // or small files that were deferred for solid grouping but remained ungrouped)
    // are independent units too; model-backed codecs stay serial in manifest order.
    {
        std::map<std::string, std::vector<PreparedChunkPart*>> pending_by_hash;
        std::vector<PreparedChunkPart*> pending;
        for (auto& prepared : prepared_entries) {
            if (solid_plan.file_refs.count(prepared.hash) != 0) continue;
            for (auto& part : prepared.chunks) {
                if (solid_plan.chunk_refs.count(part.hash) != 0) continue;
                const bool ungrouped_deferred = part.defer_xz_for_solid && effective_options.requested_codec == "auto";
                if (!chunk_has_stored(part) || ungrouped_deferred) {
                    if (ungrouped_deferred) {
                        part.defer_xz_for_solid = false;
                        part.stored_payload.clear();
                        part.spill_path.clear();
                        part.spill_size = 0;
                    }
                    auto& group = pending_by_hash[part.hash];
                    if (group.empty()) pending.push_back(&part);
                    group.push_back(&part);
                }
            }
        }
        std::vector<std::size_t> order(pending.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::size_t workers = 1;
        if (effective_options.requested_codec == "auto" && effective_options.llm.model_path.empty()) {
            std::vector<std::size_t> sizes(pending.size());
            for (std::size_t i = 0; i < pending.size(); ++i) sizes[i] = chunk_raw_size(*pending[i]);
            order = longest_first(sizes);
            workers = worker_count_for(pending.size());
        }
        PackOptions pending_options = effective_options;
        pending_options.single_prior_unit = (pending.size() == 1);
        run_unit_pool(order, workers, [&](std::size_t i) { encode_prepared_chunk(*pending[i], pending_options, encryption_context); });
        for (auto& [hash, dupes] : pending_by_hash) {
            (void)hash;
            if (dupes.size() <= 1) continue;
            const auto& src = *dupes.front();
            for (std::size_t i = 1; i < dupes.size(); ++i) {
                dupes[i]->codec = src.codec;
                dupes[i]->stored_payload = src.stored_payload;
                dupes[i]->spill_path = src.spill_path;
                dupes[i]->spill_size = src.spill_size;
                dupes[i]->payload_sha256 = src.payload_sha256;
                dupes[i]->chunk_encryption = src.chunk_encryption;
            }
        }
    }
    for (const auto& group : solid_plan.groups) {
        const auto offset = static_cast<std::uint64_t>(out.tellp());
        if (!group.stored_payload.empty()) out.write(reinterpret_cast<const char*>(group.stored_payload.data()), static_cast<std::streamsize>(group.stored_payload.size()));
        chunks[group.hash] = {
            group.hash,
            offset,
            group.stored_payload.size(),
            group.raw.size(),
            group.codec,
            codec_name(group.codec),
            group.payload_sha256,
            encryption_context.enabled,
            group.chunk_encryption,
            {{"format", group.format}, {"uncompressed_size", group.raw.size()}, {"file_count", group.entry_indices.size()}},
        };
        if (options.enable_recovery) encoded_payloads[group.hash] = group.stored_payload;
        chunk_order.push_back(group.hash);
    }
    for (auto& prepared : prepared_entries) {
        halo::json chunk_refs = halo::json::array();
        std::vector<std::string> file_chunk_hashes;
        bool indexable_payload = true;
        const auto solid_ref = solid_plan.file_refs.find(prepared.hash);
        if (solid_ref != solid_plan.file_refs.end()) {
            chunk_refs.push_back(solid_ref->second);
            file_chunk_hashes.push_back(solid_ref->second.value("hash", std::string()));
            path_doc_ids[prepared.entry.archive_path] = static_cast<std::uint32_t>(files.size());
            const auto modality_key = solid_modality_key(prepared);
            const auto solid_format = solid_ref->second.value("solid_format", std::string(kSolidZstdFormat));
            const auto modality = prepared.ladder.is_null() ? halo::json(modality_key) : halo::json("image");
            files.push_back(file_record(prepared.entry, entry_raw_size(prepared), prepared.hash, chunk_refs, "native-" + solid_format, modality, prepared.ladder));
            if (options.enable_context) context_entries.push_back({prepared.entry.archive_path, prepared.raw});
            if (options.enable_index) {
                auto counts = halo::path_tokens(prepared.entry.archive_path);
                auto body_tokens = halo::tokenize_bytes(prepared.raw);
                counts.insert(counts.end(), body_tokens.begin(), body_tokens.end());
                for (const auto& token : counts) terms[token][prepared.entry.archive_path] += 1;
            }
            continue;
        }
        for (auto& part : prepared.chunks) {
            if (const auto ref = solid_plan.chunk_refs.find(part.hash); ref != solid_plan.chunk_refs.end()) {
                chunk_refs.push_back(ref->second);
                file_chunk_hashes.push_back(ref->second.value("hash", std::string()));
                continue;
            }
            if (part.hrr_vector) hrr_chunk_vectors.emplace(part.hash, *part.hrr_vector);
            if (part.codec == kCodecGgufWeight || part.codec == kCodecSafetensorsWeight || part.codec == kCodecSafetensorsDelta || part.codec == kCodecGgufDelta) indexable_payload = false;
            if (chunks.count(part.hash) == 0) {
                const auto offset = static_cast<std::uint64_t>(out.tellp());
                const std::size_t stored_sz = chunk_stored_size(part);
                if (!part.spill_path.empty()) {
                    stream_file_to(out, part.spill_path);
                    if (options.enable_recovery) encoded_payloads[part.hash] = read_file(part.spill_path);
                    std::error_code ec;
                    fs::remove(part.spill_path, ec);
                    part.spill_path.clear();
                } else {
                    if (!part.stored_payload.empty()) out.write(reinterpret_cast<const char*>(part.stored_payload.data()), static_cast<std::streamsize>(stored_sz));
                    if (options.enable_recovery) encoded_payloads[part.hash] = std::move(part.stored_payload);
                    else {
                        part.stored_payload.clear();
                        part.stored_payload.shrink_to_fit();
                    }
                }
                halo::json delta_meta = nullptr;
                if (part.delta_donor_index) {
                    delta_meta = {
                        {"codec", codec_name(part.codec)},
                        {"donor", *part.delta_donor_index},
                        {"raw_size", chunk_raw_size(part)},
                        {"stored_size", stored_sz},
                    };
                    if (part.delta_donor_indices.size() > 1u) {
                        halo::json darr = halo::json::array();
                        for (const std::size_t di : part.delta_donor_indices) darr.push_back(di);
                        delta_meta["donors"] = std::move(darr);
                    }
                }
                chunks[part.hash] = {
                    part.hash,
                    offset,
                    stored_sz,
                    chunk_raw_size(part),
                    part.codec,
                    codec_name(part.codec),
                    part.payload_sha256,
                    encryption_context.enabled,
                    part.chunk_encryption,
                    nullptr,
                    delta_meta,
                };
                chunk_order.push_back(part.hash);
            } else {
                if (!part.spill_path.empty()) {
                    std::error_code ec;
                    fs::remove(part.spill_path, ec);
                    part.spill_path.clear();
                }
                part.stored_payload.clear();
                part.stored_payload.shrink_to_fit();
            }
            halo::json ref = {{"hash", part.hash}, {"size", chunk_raw_size(part)}};
            if (part.delta_donor_index) ref["donor"] = *part.delta_donor_index;
            chunk_refs.push_back(std::move(ref));
            file_chunk_hashes.push_back(part.hash);
        }
        path_doc_ids[prepared.entry.archive_path] = static_cast<std::uint32_t>(files.size());
        const bool is_image = !prepared.ladder.is_null();
        const bool cdc_file = prepared.chunks.size() != 1 || prepared.chunks.front().hash != prepared.hash;
        const auto first_codec = prepared.chunks.empty() ? kCodecRaw : prepared.chunks.front().codec;
        const bool bio_multi_chunk = halo::bio_registry::is_bio_codec(first_codec);
        const std::string codec_layer = (cdc_file && !bio_multi_chunk) ? "native-cdc-zstd" : "native-" + codec_name(first_codec);
        const bool text_codec = first_codec == kCodecLlmAc || first_codec == kCodecLlmAcHrr || first_codec == kCodecLlmAcDet || first_codec == kCodecCsvColumnZstd || first_codec == kCodecCsvColumnXz || first_codec == kCodecJsonlColumnXz;
        const halo::json modality = is_image ? halo::json("image") : (halo::bio_registry::is_bio_codec(first_codec) ? halo::json("genomics") : (text_codec ? halo::json("text") : ((first_codec == kCodecGgufWeight || first_codec == kCodecSafetensorsWeight || first_codec == kCodecSafetensorsDelta || first_codec == kCodecGgufDelta) ? halo::json("weight") : halo::json("binary"))));
        files.push_back(file_record(prepared.entry, entry_raw_size(prepared), prepared.hash, chunk_refs, codec_layer, modality, prepared.ladder));
        if (options.enable_index) { if (auto bundle = halo::hrr_bundle_chunk_refs(file_chunk_hashes, hrr_chunk_vectors)) hrr_file_bundles[prepared.entry.archive_path] = *bundle; }
        if (options.enable_context) context_entries.push_back({prepared.entry.archive_path, prepared.raw});
        if (options.enable_index && indexable_payload) {
            auto counts = halo::path_tokens(prepared.entry.archive_path);
            if (!prepared.raw.empty()) {
                auto body_tokens = halo::tokenize_bytes(prepared.raw);
                counts.insert(counts.end(), body_tokens.begin(), body_tokens.end());
            }
            for (const auto& token : counts) terms[token][prepared.entry.archive_path] += 1;
        }
    }

    halo::json chunks_json = halo::json::object();
    for (const auto& [hash, chunk] : chunks) {
        halo::json chunk_record = {
            {"hash", chunk.hash},
            {"offset", chunk.offset},
            {"stored_size", chunk.stored_size},
            {"original_size", chunk.original_size},
            {"codec", chunk.codec},
            {"codec_name", chunk.codec_name},
            {"fidelity", "L4"},
            {"modality", halo::bio_registry::is_bio_codec(chunk.codec) ? "genomics" : ((chunk.codec == kCodecLlmAc || chunk.codec == kCodecLlmAcHrr || chunk.codec == kCodecLlmAcDet || chunk.codec == kCodecCsvColumnZstd || chunk.codec == kCodecCsvColumnXz || chunk.codec == kCodecJsonlColumnXz) ? "text" : ((chunk.codec == kCodecGgufWeight || chunk.codec == kCodecSafetensorsWeight || chunk.codec == kCodecSafetensorsDelta || chunk.codec == kCodecGgufDelta) ? "weight" : "binary"))},
            {"encrypted", chunk.encrypted},
            {"encryption", chunk.encryption},
            {"payload_sha256", chunk.payload_sha256},
            {"solid", chunk.solid},
        };
        if (!chunk.delta.is_null()) chunk_record["delta"] = chunk.delta;
        chunks_json[hash] = std::move(chunk_record);
    }
    const auto root = merkle_root(chunk_order);
    halo::json context_block = halo::json({{"enabled", false}});
    if (options.enable_context) context_block = write_context_block(out, context_entries, encryption_context).metadata;
    const auto recovery_index = options.enable_recovery ? write_recovery_groups(out, chunk_order, encoded_payloads) : disabled_recovery_index();
    halo::json trailer_sections = halo::json::object();
    halo::json trailing_index = disabled_trailing_index();
    halo::json index_budget = {{"enabled", false}};
    halo::json manifest = {{"root", source.filename().string()}, {"directories", directories}, {"files", files}};
    // HLN7 (HDET2) supports O(1) per-file random-access byte-range decoding when
    // each file carries its SHA-256 receipt; embed per-file hashes automatically.
    const bool write_file_hashes = options.include_file_hashes || options.llm.hdet2;
    if (options.enable_index) {
        const auto manifest_section = write_binary_section(out, "manifest", "halo-manifest4", halo::encode_manifest4_section(files, write_file_hashes));
        trailer_sections["manifest"] = manifest_section;
        manifest = {{"root", source.filename().string()}, {"directories", directories}, {"file_count", files.size()}, {"files_section", manifest_section}};
        auto hidx_postings = build_hidx_postings(terms, path_doc_ids);
        index_budget = enforce_hidx_budget(
            hidx_postings,
            static_cast<std::uint32_t>(files.size()),
            stored_payload_bytes(chunks),
            options.index_budget_percent,
            options.index_budget_floor
        );
        const auto postings_section = write_binary_section(out, "postings", "halo-hidx4", halo::encode_hidx_section(hidx_postings, static_cast<std::uint32_t>(files.size())));
        trailer_sections["postings"] = postings_section;

        halo::json hrr_section = nullptr;
        const auto hrr_chunks = build_hrr_chunk_entries(hrr_chunk_vectors, chunk_order);
        const auto hrr_files = build_hrr_file_entries(hrr_file_bundles, path_doc_ids);
        if (!hrr_chunks.empty() || !hrr_files.empty()) {
            hrr_section = write_binary_section(out, "hrr", "halo-hrr1", halo::encode_hrr1_section(1024, hrr_chunks, hrr_files));
            trailer_sections["hrr"] = hrr_section;
        }
        trailing_index = hidx_trailing_index_reference(postings_section, hrr_section);
    } else if (auto compact = compact_solid_files_manifest(files); !compact.is_null()) {
        auto solid_section = write_solid_files_v2_section(out, compact, write_file_hashes);
        trailer_sections["solid_files_v2"] = solid_section;
        manifest = {{"root", source.filename().string()}, {"directories", directories}, {"file_count", files.size()}, {"solid_files_v2", solid_section}};
    }
#ifdef HALO_HAS_DET_CODEC
    if (options.enable_hsem) {
        if (auto hsem_section = write_hsem_section(out, files, prepared_entries, model_sha256_hex, options.hsem_tap, options.hsem_mode); !hsem_section.is_null()) trailer_sections["hsem"] = hsem_section;
    }
#endif
    if (options.enable_substr_index) {
        std::vector<halo::mover::DocInput> mover_docs;
        mover_docs.reserve(prepared_entries.size());
        for (std::size_t f = 0; f < prepared_entries.size(); ++f) {
            const auto first_codec = prepared_entries[f].chunks.empty() ? kCodecRaw : prepared_entries[f].chunks.front().codec;
            if (first_codec == kCodecGgufWeight || first_codec == kCodecSafetensorsWeight || first_codec == kCodecSafetensorsDelta || first_codec == kCodecGgufDelta) continue;
            mover_docs.push_back(halo::mover::DocInput{static_cast<std::uint32_t>(f), entry_bytes(prepared_entries[f])});
        }
        const auto hmvr_bytes = halo::mover::encode_section(halo::mover::build_index(mover_docs));
        trailer_sections["hmvr"] = write_binary_section(out, "hmvr", "halo-hmvr1", hmvr_bytes);
    }
    const auto metadata_start = static_cast<std::uint64_t>(out.tellp());
    header.block_map_offset = metadata_start;
    write_header_at_start(out, header);
    out.seekp(static_cast<std::streamoff>(metadata_start), std::ios::beg);
    const auto profile_entries = profile_file_entries(files);
    halo::json dataset_profile = {{"enabled", false}};
    halo::json checkpoint_profile = {{"enabled", false}};
    bool has_weight_delta = false;
    std::string weight_delta_codec;
    halo::json st_lineage = halo::json::array();
    for (std::size_t i = 0; i < prepared_entries.size(); ++i) {
        const auto& pe = prepared_entries[i];
        if (!pe.chunks.empty() &&
            (pe.chunks.front().codec == kCodecSafetensorsDelta || pe.chunks.front().codec == kCodecGgufDelta) &&
            pe.chunks.front().delta_donor_index) {
            has_weight_delta = true;
            weight_delta_codec = codec_name(pe.chunks.front().codec);
            const std::size_t don = *pe.chunks.front().delta_donor_index;
            const auto chunk_it = chunks.find(pe.chunks.front().hash);
            const std::uint64_t stored_sz = (chunk_it != chunks.end()) ? chunk_it->second.stored_size : pe.chunks.front().stored_payload.size();
            halo::json edge = {
                {"codec", weight_delta_codec},
                {"child", pe.entry.archive_path},
                {"donor", prepared_entries[don].entry.archive_path},
                {"raw_bytes", entry_raw_size(pe)},
                {"stored_bytes", stored_sz},
            };
            if (pe.chunks.front().delta_donor_indices.size() > 1u) {
                halo::json dpaths = halo::json::array();
                for (const std::size_t di : pe.chunks.front().delta_donor_indices) {
                    dpaths.push_back(prepared_entries[di].entry.archive_path);
                }
                edge["donors"] = std::move(dpaths);
            }
            st_lineage.push_back(std::move(edge));
        }
    }
    if (options.profile == "dataset") {
        dataset_profile = halo::build_dataset_manifest(profile_entries);
        dataset_profile["enabled"] = true;
    } else if (options.profile == "checkpoint" || !st_lineage.empty()) {
        checkpoint_profile = halo::build_checkpoint_manifest(profile_entries);
        checkpoint_profile["enabled"] = true;
        if (!st_lineage.empty()) checkpoint_profile["lineage"] = st_lineage;
    }
    halo::json metadata = {
        {"format", "HALO"},
        {"format_version", "0.3"},
        {"profiles", profiles_json(profiles)},
        {"model", {
            {"name", "halo-native-cpp"},
            {"hash", std::string(kZeroModelHash)},
            {"inference_spec_version", 1},
            {"determinism", "native-cpp-exact"},
            {"llm", llm_metadata(options, model_sha256_hex)},
        }},
        {"model_registry", {{"available", true}, {"hash", model_sha256_hex.empty() ? std::string(kZeroModelHash) : model_sha256_hex}, {"role", "native-cpp-exact"}}},
        {"encryption", encryption_context.metadata},
        {"layout", {
            {"fixed_header_size", halo::kHaloHeaderSize},
            {"chunk_store_offset", halo::kHaloHeaderSize},
            {"block_map_offset", metadata_start},
            {"trailing_index_offset", options.enable_index ? trailer_sections["postings"].value("offset", metadata_start) : metadata_start},
            {"sectioned_trailer", true},
            {"sections", trailer_sections},
            {"footer_size", halo::kHaloFooterSize},
            {"codec_policy", options.requested_codec == "auto" ? "auto" : "forced"},
            {"forced_codec", options.requested_codec == "auto" ? nullptr : halo::json(options.requested_codec)},
        }},
        {"contract", halo::exact_archive_contract(static_cast<int>(files.size()), static_cast<int>(chunk_order.size()), root, false)},
        {"manifest", manifest},
        {"chunks", chunks_json},
        {"chunk_order", chunk_order},
        {"trailing_index", trailing_index},
        {"index_budget", index_budget},
        {"cross_modal_context", context_block},
        {"checkpoint_profile", checkpoint_profile},
        {"dataset_profile", dataset_profile},
        {"integrity", {{"hash", "sha256"}, {"merkle_root", root}, {"logical_root", logical_root(files, directories)}, {"recovery", recovery_index}, {"payload", "per-chunk-payload-sha256"}}},
    };
    if (options.enable_delta || has_weight_delta) {
        metadata["delta"] = {
            {"enabled", true},
            {"codec", has_weight_delta ? weight_delta_codec : std::string("delta-zstd")},
            {"tau", options.delta_tau},
            {"depth_cap", options.delta_depth},
            {"min_raw_bytes", kDeltaMinRawBytes},
        };
    }
    if (g_prime) metadata["prime"] = {
        {"sha256", g_prime->sha256}, {"bytes", g_prime->bytes.size()}, {"label", g_prime->label}
    };
    const auto metadata_raw = halo::encode_metadata(metadata);
    out.write(reinterpret_cast<const char*>(metadata_raw.data()), static_cast<std::streamsize>(metadata_raw.size()));
    const auto footer = halo::encode_footer(metadata_raw.size());
    out.write(reinterpret_cast<const char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
    out.close();
    fs::rename(temp, archive);
    std::cout << "packed archive=" << archive << " files=" << files.size() << " chunks=" << chunk_order.size() << " bytes=" << fs::file_size(archive) << "\n";
    if (g_prime) std::cerr << "conditional_archive_bytes=" << fs::file_size(archive)
                           << " prime_bytes=" << g_prime->bytes.size()
                           << " prime_sha256=" << g_prime->sha256 << "\n";
}

fs::path target_path(const fs::path& destination, const std::string& archive_path) {
    const auto safe = validate_archive_path(archive_path);
    fs::path out = destination;
    for (const auto& part : fs::path(safe)) out /= part;
    return out;
}

halo::json manifest_files_for_archive(const fs::path& archive, const halo::json& metadata) {
    const auto manifest = metadata.value("manifest", halo::json::object());
    const auto files_it = manifest.find("files");
    if (files_it != manifest.end() && files_it->is_array()) return *files_it;
    const auto solid_v2_it = manifest.find("solid_files_v2");
    if (solid_v2_it != manifest.end() && solid_v2_it->is_object()) return solid_files_v2_section_manifest(archive, *solid_v2_it);
    const auto solid_it = manifest.find("solid_files_v1");
    if (solid_it != manifest.end() && solid_it->is_object()) {
        const auto solid = *solid_it;
        const auto chunk_hash = solid.value("chunk", std::string());
        const auto format = solid.value("format", std::string());
        halo::json files = halo::json::array();
        for (const auto& row : solid.value("files", halo::json::array())) {
            if (!row.is_array() || row.size() < 4) throw std::runtime_error("invalid compact solid manifest row");
            const auto path = row.at(0).get<std::string>();
            const auto size = row.at(1).get<std::uint64_t>();
            const auto sha = row.at(2).get<std::string>();
            const auto offset = row.at(3).get<std::uint64_t>();
            files.push_back({
                {"path", path},
                {"size", size},
                {"sha256", sha},
                {"codec_layer", "native-" + format},
                {"chunks", halo::json::array({
                    {
                        {"hash", chunk_hash},
                        {"size", size},
                        {"solid_offset", offset},
                        {"solid_size", size},
                        {"sha256", sha},
                        {"solid_format", format},
                    },
                })},
            });
        }
        return files;
    }
    const auto section_it = manifest.find("files_section");
    if (section_it != manifest.end() && section_it->is_object()) return halo::manifest1_read_all(archive, *section_it);
    return halo::json::array();
}

halo::json metadata_with_manifest_files(const fs::path& archive, halo::json metadata) {
    auto manifest = metadata.value("manifest", halo::json::object());
    if (!manifest.contains("files") || !manifest["files"].is_array()) {
        manifest["files"] = manifest_files_for_archive(archive, metadata);
        metadata["manifest"] = manifest;
    }
    return metadata;
}

std::vector<std::uint8_t> read_stored_chunk(const fs::path& archive, const halo::json& chunk, const std::string& hash, const EncryptionContext& encryption_context) {
    const auto payload = read_payload_at(archive, chunk.value("offset", 0ULL), chunk.value("stored_size", 0ULL));
    if (sha256_hex(payload) != chunk.value("payload_sha256", "")) throw std::runtime_error("payload hash mismatch for chunk " + hash);
    return decrypt_stored_payload(encryption_context, chunk, payload);
}

// Decodes any non-delta chunk; the caller verifies the decoded hash.
std::vector<std::uint8_t> decode_independent_chunk(const halo::json& metadata, const halo::json& chunk, const std::vector<std::uint8_t>& stored, std::uint64_t ref_size) {
    const auto solid = chunk.find("solid");
    const auto max_output = solid != chunk.end() && solid->is_object()
        ? solid->value("uncompressed_size", chunk.value("original_size", ref_size))
        : chunk.value("original_size", ref_size);
    return decode_payload(chunk.value("codec", kCodecRaw), stored, llm_options_from_metadata(metadata), max_output);
}

// Decodes every independent chunk the files reference on the worker pool and fills
// `decoded_chunk_cache`, so the serial reconstruction loop only slices and writes.
// Delta chunks (they need a decoded donor), model-backed chunks (one shared model
// session) and any chunk that fails are skipped here and take the serial path in
// decode_file_entry_at, which reports the same errors in the same order as before.
void prefetch_decoded_chunks(
    const fs::path& archive,
    const halo::json& metadata,
    const halo::json& files,
    const EncryptionContext& encryption_context,
    std::map<std::string, std::vector<std::uint8_t>>& decoded_chunk_cache
) {
    struct Unit {
        std::string hash;
        std::uint64_t ref_size = 0;
        std::size_t weight = 0;
        std::optional<std::vector<std::uint8_t>> decoded;
    };
    const auto chunks_it = metadata.find("chunks");
    if (!files.is_array() || chunks_it == metadata.end() || !chunks_it->is_object()) return;
    std::vector<Unit> units;
    std::set<std::string> seen;
    for (const auto& file : files) {
        const auto refs_it = file.find("chunks");
        if (refs_it == file.end() || !refs_it->is_array()) continue;
        for (const auto& ref : *refs_it) {
            const auto hash = ref.value("hash", "");
            const auto chunk_it = chunks_it->find(hash);
            if (chunk_it == chunks_it->end() || decoded_chunk_cache.count(hash) != 0 || !seen.insert(hash).second) continue;
            const int codec = chunk_it->value("codec", kCodecRaw);
            if (codec == kCodecDeltaZstd || codec == kCodecSafetensorsDelta || codec == kCodecGgufDelta || codec == kCodecBioFastqPair || codec == kCodecLlmAc || codec == kCodecLlmAcHrr || codec == kCodecLlmAcDet) continue;
            const auto ref_size = ref.value("size", 0ULL);
            units.push_back({hash, ref_size, static_cast<std::size_t>(chunk_it->value("original_size", ref_size)), std::nullopt});
        }
    }
    const auto workers = worker_count_for(units.size());
    if (workers < 2) return;
    std::vector<std::size_t> weights(units.size());
    for (std::size_t i = 0; i < units.size(); ++i) weights[i] = units[i].weight;
    run_unit_pool(longest_first(weights), workers, [&](std::size_t i) {
        auto& unit = units[i];
        try {
            const auto& chunk = chunks_it->at(unit.hash);
            auto decoded = decode_independent_chunk(metadata, chunk, read_stored_chunk(archive, chunk, unit.hash, encryption_context), unit.ref_size);
            if (sha256_hex(decoded) == unit.hash) unit.decoded = std::move(decoded);
        } catch (const std::exception&) {
            // Leave the chunk to the serial path, which rethrows the real error.
        }
    });
    for (auto& unit : units) {
        if (unit.decoded) decoded_chunk_cache.emplace(unit.hash, std::move(*unit.decoded));
    }
}

thread_local std::map<std::string, std::size_t> g_pinned_decoded_chunks;

struct DecodedChunkPin {
    std::string hash;
    explicit DecodedChunkPin(std::string h) : hash(std::move(h)) {
        if (!hash.empty()) ++g_pinned_decoded_chunks[hash];
    }
    DecodedChunkPin(DecodedChunkPin&& other) noexcept : hash(std::move(other.hash)) { other.hash.clear(); }
    DecodedChunkPin(const DecodedChunkPin&) = delete;
    DecodedChunkPin& operator=(const DecodedChunkPin&) = delete;
    ~DecodedChunkPin() {
        if (!hash.empty()) {
            if (auto it = g_pinned_decoded_chunks.find(hash); it != g_pinned_decoded_chunks.end()) {
                if (--it->second == 0u) g_pinned_decoded_chunks.erase(it);
            }
        }
    }
};

void evict_unpinned_decoded_cache(
    std::map<std::string, std::vector<std::uint8_t>>& decoded_chunk_cache,
    std::size_t max_bytes
) {
    std::size_t total = 0;
    for (const auto& kv : decoded_chunk_cache) total += kv.second.size();
    if (total <= max_bytes) return;
    for (auto it = decoded_chunk_cache.begin(); it != decoded_chunk_cache.end() && total > max_bytes; ) {
        if (it->second.size() >= 64ull * 1024ull * 1024ull && g_pinned_decoded_chunks.count(it->first) == 0u) {
            total -= it->second.size();
            it = decoded_chunk_cache.erase(it);
        } else {
            ++it;
        }
    }
}

// Returned views borrow immutable storage from the operation's two caches.
// std::map insertion preserves those buffers while recursive donors are decoded.
std::span<const std::uint8_t> decode_file_entry_at(
    const fs::path& archive,
    const halo::json& metadata,
    const halo::json& files,
    std::size_t file_index,
    const EncryptionContext& encryption_context,
    std::map<std::size_t, std::vector<std::uint8_t>>& cache,
    std::map<std::string, std::vector<std::uint8_t>>& decoded_chunk_cache,
    std::set<std::size_t>& visiting,
    std::size_t depth
) {
    if (auto found = cache.find(file_index); found != cache.end()) return found->second;
    if (!files.is_array() || file_index >= files.size()) throw std::runtime_error("delta donor file index out of range");
    const auto depth_cap = metadata.value("delta", halo::json::object()).value("depth_cap", 4ULL);
    if (depth > depth_cap) throw std::runtime_error("delta donor depth cap exceeded");
    if (!visiting.insert(file_index).second) throw std::runtime_error("delta donor cycle detected");
    const auto& file = files.at(file_index);
    static const auto empty_chunks = halo::json::array();
    const auto& refs = file.contains("chunks") ? file.at("chunks") : empty_chunks;
    std::vector<std::uint8_t> out;
    std::span<const std::uint8_t> file_bytes;
    for (const auto& ref : refs) {
        const auto hash = ref.value("hash", "");
        const auto& chunk = metadata.at("chunks").at(hash);
        auto found = decoded_chunk_cache.find(hash);
#ifdef HALO_HAS_DET_CODEC
        // O(1) random-access HLN7 solid-slice fast path: when reading a single
        // hash-verified file from an uncached HLN7 solid group (cat, extract,
        // MCP read_file, HSEM verify), decode ONLY the overlapping HLN7 block(s)
        // instead of the entire solid group, preserving full SHA-256 verification.
        if (found == decoded_chunk_cache.end() && refs.size() == 1 &&
            chunk.value("codec", kCodecRaw) == kCodecLlmAcDet &&
            (ref.contains("solid_offset") || ref.contains("solid_size"))) {
            const auto solid = chunk.value("solid", halo::json::object());
            const auto expected_slice_hash = ref.value("sha256", std::string());
            const auto expected_file_hash = file.value("sha256", std::string());
            if (solid.value("format", std::string()) == std::string(kSolidLlmDetFormat) &&
                (!expected_slice_hash.empty() || !expected_file_hash.empty())) {
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                if (halo::hdet1::hln7_can_decode_byte_range(stored)) {
                    const auto slice_offset = ref.value("solid_offset", 0ULL);
                    const auto slice_size = ref.value("solid_size", ref.value("size", 0ULL));
                    auto sliced = decode_det_payload_range(stored, llm_options_from_metadata(metadata), slice_offset, slice_size);
                    if (!expected_slice_hash.empty() && sha256_hex(sliced) != expected_slice_hash) {
                        throw std::runtime_error("solid slice hash mismatch for " + file.value("path", ""));
                    }
                    visiting.erase(file_index);
                    file_bytes = cache.emplace(file_index, std::move(sliced)).first->second;
                    if (file_bytes.size() != file.value("size", 0ULL)) throw std::runtime_error("reconstructed size mismatch for " + file.value("path", ""));
                    if (!expected_file_hash.empty() && sha256_hex(file_bytes) != expected_file_hash) {
                        throw std::runtime_error("reconstructed hash mismatch for " + file.value("path", ""));
                    }
                    return file_bytes;
                }
            }
        }
#endif
        if (found == decoded_chunk_cache.end()) {
            const int codec = chunk.value("codec", kCodecRaw);
            std::vector<std::uint8_t> decoded;
            auto donor_hash_of = [&](std::size_t fi) -> std::string {
                if (fi >= files.size()) return {};
                const auto drefs = files.at(fi).value("chunks", halo::json::array());
                return drefs.size() == 1u ? drefs.at(0).value("hash", std::string()) : std::string();
            };
            if (codec == kCodecDeltaZstd) {
                const auto delta = chunk.value("delta", halo::json::object());
                const auto donor = delta.value("donor", files.size());
                if (donor >= file_index) throw std::runtime_error("invalid delta donor for " + file.value("path", std::string()));
                const auto donor_raw = decode_file_entry_at(archive, metadata, files, donor, encryption_context, cache, decoded_chunk_cache, visiting, depth + 1);
                DecodedChunkPin pin(donor_hash_of(donor));
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                decoded = zstd_decode_with_ref_prefix(stored, donor_raw, chunk.value("original_size", ref.value("size", 0ULL)));
            } else if (codec == kCodecSafetensorsDelta) {
                const auto delta = chunk.value("delta", halo::json::object());
                if (delta.contains("donors") && delta.at("donors").is_array() && !delta.at("donors").empty()) {
                    std::vector<std::span<const std::uint8_t>> donor_spans;
                    std::vector<DecodedChunkPin> pins;
                    for (const auto& dj : delta.at("donors")) {
                        const auto donor = dj.get<std::size_t>();
                        if (donor >= files.size() || donor == file_index) {
                            throw std::runtime_error("invalid safetensors multi-donor for " + file.value("path", std::string()));
                        }
                        donor_spans.push_back(decode_file_entry_at(archive, metadata, files, donor, encryption_context, cache, decoded_chunk_cache, visiting, depth + 1));
                        pins.emplace_back(donor_hash_of(donor));
                        evict_unpinned_decoded_cache(decoded_chunk_cache, 10ull << 30);
                    }
                    auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                    decoded = halo_native_safetensors::decode_delta_payload_multi(stored, donor_spans);
                } else {
                    const auto donor = delta.value("donor", files.size());
                    if (donor >= files.size() || donor == file_index) {
                        throw std::runtime_error("invalid safetensors delta donor for " + file.value("path", std::string()));
                    }
                    const auto donor_raw = decode_file_entry_at(archive, metadata, files, donor, encryption_context, cache, decoded_chunk_cache, visiting, depth + 1);
                    DecodedChunkPin pin(donor_hash_of(donor));
                    evict_unpinned_decoded_cache(decoded_chunk_cache, 10ull << 30);
                    auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                    decoded = halo_native_safetensors::decode_delta_payload(stored, donor_raw);
                }
            } else if (codec == kCodecBioFastqPair) {
                const auto delta = chunk.value("delta", halo::json::object());
                const auto donor = delta.value("donor", files.size());
                if (donor >= files.size() || donor == file_index) {
                    throw std::runtime_error("invalid bio paired-end donor for " + file.value("path", std::string()));
                }
                const auto donor_raw = decode_file_entry_at(archive, metadata, files, donor, encryption_context, cache, decoded_chunk_cache, visiting, depth + 1);
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                decoded = halo::bio::decode_paired_payload(stored, donor_raw);
            } else if (codec == kCodecGgufDelta) {
                const auto delta = chunk.value("delta", halo::json::object());
                const auto donor = delta.value("donor", files.size());
                if (donor >= files.size() || donor == file_index) {
                    throw std::runtime_error("invalid gguf delta donor for " + file.value("path", std::string()));
                }
                const auto donor_raw = decode_file_entry_at(archive, metadata, files, donor, encryption_context, cache, decoded_chunk_cache, visiting, depth + 1);
                DecodedChunkPin pin(donor_hash_of(donor));
                evict_unpinned_decoded_cache(decoded_chunk_cache, donor_raw.size() >= (8ull << 30) ? 0u : (10ull << 30));
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                decoded = halo_native_gguf::decode_delta_payload(stored, donor_raw);
            } else if (codec == kCodecGgufWeight) {
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                decoded = halo_native_gguf::decode_payload_consuming(std::move(stored));
            } else {
                auto stored = read_stored_chunk(archive, chunk, hash, encryption_context);
                decoded = decode_independent_chunk(metadata, chunk, stored, ref.value("size", 0ULL));
            }
            if (sha256_hex(decoded) != hash) throw std::runtime_error("decoded hash mismatch for chunk " + hash);
            found = decoded_chunk_cache.emplace(hash, std::move(decoded)).first;
            {
                DecodedChunkPin self_pin(hash);
                evict_unpinned_decoded_cache(decoded_chunk_cache, 12ull << 30);
            }
        }
        std::span<const std::uint8_t> bytes = found->second;
        if (ref.contains("solid_offset") || ref.contains("solid_size")) {
            const auto solid = chunk.value("solid", halo::json::object());
            const auto solid_format = solid.value("format", std::string());
            if (solid_format != std::string(kSolidZstdFormat) && solid_format != std::string(kSolidXzFormat) &&
                solid_format != std::string(kSolidLlmFormat) && solid_format != std::string(kSolidLlmHrrFormat) &&
                solid_format != std::string(kSolidLlmDetFormat) &&
                solid_format != std::string(kSolidJsonlXzFormat) && solid_format != std::string(kSolidCsvXzFormat) &&
                solid_format != std::string(kSolidPngFormat) && solid_format != std::string(kSolidCmFormat) &&
                solid_format != std::string(kSolidHvmFormat) && solid_format != std::string(kSolidCm2Format) &&
                solid_format != std::string(kSolidCm2PrimedFormat) &&
                solid_format != std::string(kSolidCm3Format) && solid_format != std::string(kSolidCm3PrimedFormat) &&
                solid_format != std::string(kSolidCm4Format) && solid_format != std::string(kSolidBcjCm4Format) &&
                solid_format != std::string(kSolidCm3PriorFormat) &&
                solid_format != std::string(kSolidBcjZstdFormat) && solid_format != std::string(kSolidBcjXzFormat) &&
                solid_format != std::string(kSolidBcjCm3Format) &&
                solid_format != std::string(kSolidCmPrimedFormat)) {
                throw std::runtime_error("invalid solid chunk metadata for " + hash);
            }
            const auto slice_offset = ref.value("solid_offset", 0ULL);
            const auto slice_size = ref.value("solid_size", ref.value("size", 0ULL));
            if (slice_offset > bytes.size() || slice_size > bytes.size() - slice_offset) throw std::runtime_error("solid slice out of range for " + file.value("path", ""));
            bytes = bytes.subspan(static_cast<std::size_t>(slice_offset), static_cast<std::size_t>(slice_size));
            const auto expected_slice_hash = ref.value("sha256", std::string());
            if (!expected_slice_hash.empty() && sha256_hex(bytes) != expected_slice_hash) throw std::runtime_error("solid slice hash mismatch for " + file.value("path", ""));
        }
        if (refs.size() == 1) file_bytes = bytes;
        else out.insert(out.end(), bytes.begin(), bytes.end());
    }
    visiting.erase(file_index);
    if (refs.size() != 1) {
        file_bytes = cache.emplace(file_index, std::move(out)).first->second;
    }
    if (file_bytes.size() != file.value("size", 0ULL)) throw std::runtime_error("reconstructed size mismatch for " + file.value("path", ""));
    const auto expected_file_hash = file.value("sha256", std::string());
    if (!expected_file_hash.empty()) {
        // For single-chunk non-solid files, decoded_chunk_cache[hash] was already cryptographically verified
        // against SHA-256 on decode; compare hashes in O(1) instead of re-hashing gigabytes per lookup.
        if (refs.size() == 1u && !refs.at(0).contains("solid_offset") && !refs.at(0).contains("solid_size")) {
            if (refs.at(0).value("hash", std::string()) != expected_file_hash) {
                throw std::runtime_error("reconstructed hash mismatch for " + file.value("path", ""));
            }
        } else if (sha256_hex(file_bytes) != expected_file_hash) {
            throw std::runtime_error("reconstructed hash mismatch for " + file.value("path", ""));
        }
    }
    return file_bytes;
}

// Compute topological file order (donors before children, breaking ties by manifest index)
// and per-chunk remaining donor uses so large multi-model vaults decode each ancestor once
// and evict it immediately after its last child completes.
struct FileDagPlan {
    std::vector<std::size_t> order;
    std::vector<std::vector<std::string>> file_donor_chunks;
    std::map<std::string, std::size_t> chunk_ref_counts;
    std::map<std::string, std::size_t> donor_remaining_uses;
    std::uint64_t total_raw = 0;
};

FileDagPlan build_file_dag_plan(const halo::json& files, const halo::json& all_chunks) {
    FileDagPlan plan;
    const std::size_t n = files.size();
    plan.file_donor_chunks.resize(n);
    std::vector<std::vector<std::size_t>> children(n);
    std::vector<std::size_t> indeg(n, 0);

    for (std::size_t i = 0; i < n; ++i) {
        plan.total_raw += files.at(i).value("size", 0ULL);
        std::set<std::size_t> donors_of_i;
        for (const auto& ref : files.at(i).value("chunks", halo::json::array())) {
            const auto ch = ref.value("hash", std::string());
            ++plan.chunk_ref_counts[ch];
            if (all_chunks.contains(ch)) {
                const auto& cm = all_chunks.at(ch);
                if (cm.contains("delta") && cm.at("delta").is_object()) {
                    const auto& dm = cm.at("delta");
                    auto add_donor = [&](std::size_t di) {
                        if (di < n && di != i) donors_of_i.insert(di);
                    };
                    if (dm.contains("donor") && dm.at("donor").is_number_unsigned()) add_donor(dm.at("donor").get<std::size_t>());
                    if (dm.contains("donors") && dm.at("donors").is_array()) {
                        for (const auto& dj : dm.at("donors")) if (dj.is_number_unsigned()) add_donor(dj.get<std::size_t>());
                    }
                }
            }
        }
        std::set<std::string> unique_dchunks;
        for (const std::size_t di : donors_of_i) {
            children[di].push_back(i);
            ++indeg[i];
            for (const auto& dref : files.at(di).value("chunks", halo::json::array())) {
                unique_dchunks.insert(dref.value("hash", std::string()));
            }
        }
        for (const auto& dch : unique_dchunks) {
            plan.file_donor_chunks[i].push_back(dch);
            ++plan.donor_remaining_uses[dch];
        }
    }

    // Kahn's algorithm with min-heap by manifest index (keeps non-delta archives in exact 0..n-1 order).
    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<std::size_t>> ready;
    for (std::size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0u) ready.push(i);
    }
    plan.order.reserve(n);
    std::vector<bool> emitted(n, false);
    while (!ready.empty()) {
        const std::size_t u = ready.top();
        ready.pop();
        plan.order.push_back(u);
        emitted[u] = true;
        for (const std::size_t v : children[u]) {
            if (--indeg[v] == 0u) ready.push(v);
        }
    }
    // If a malformed/cyclic archive has leftover nodes, append them so decode_file_entry_at reports the cycle cleanly.
    for (std::size_t i = 0; i < n; ++i) {
        if (!emitted[i]) plan.order.push_back(i);
    }
    return plan;
}

void release_finished_file_chunks(
    std::size_t index,
    const halo::json& file,
    FileDagPlan& dag,
    std::map<std::size_t, std::vector<std::uint8_t>>& cache,
    std::map<std::string, std::vector<std::uint8_t>>& decoded_chunk_cache
) {
    cache.erase(index);
    auto try_evict = [&](const std::string& ch) {
        const auto rit = dag.chunk_ref_counts.find(ch);
        const auto dit = dag.donor_remaining_uses.find(ch);
        const std::size_t refs_left = (rit != dag.chunk_ref_counts.end()) ? rit->second : 0u;
        const std::size_t dons_left = (dit != dag.donor_remaining_uses.end()) ? dit->second : 0u;
        if (refs_left == 0u && dons_left == 0u) {
            decoded_chunk_cache.erase(ch);
        }
    };
    for (const auto& ref : file.value("chunks", halo::json::array())) {
        const auto ch = ref.value("hash", std::string());
        auto rit = dag.chunk_ref_counts.find(ch);
        if (rit != dag.chunk_ref_counts.end() && rit->second > 0u) --rit->second;
        try_evict(ch);
    }
    for (const auto& dch : dag.file_donor_chunks[index]) {
        auto dit = dag.donor_remaining_uses.find(dch);
        if (dit != dag.donor_remaining_uses.end() && dit->second > 0u) --dit->second;
        try_evict(dch);
    }
    std::size_t cached_bytes = 0;
    for (const auto& kv : decoded_chunk_cache) cached_bytes += kv.second.size();
    for (auto it = decoded_chunk_cache.begin(); it != decoded_chunk_cache.end() && cached_bytes > (12ull << 30); ) {
        if (it->second.size() >= 64ull * 1024ull * 1024ull) {
            cached_bytes -= it->second.size();
            it = decoded_chunk_cache.erase(it);
        } else {
            ++it;
        }
    }
}

std::vector<std::uint8_t> decode_file_entry(const fs::path& archive, const halo::json& metadata, const halo::json& file, const EncryptionContext& encryption_context) {
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    for (std::size_t index = 0; index < files.size(); ++index) {
        if (files.at(index).value("path", std::string()) == file.value("path", std::string()) &&
            files.at(index).value("sha256", std::string()) == file.value("sha256", std::string())) {
            std::map<std::size_t, std::vector<std::uint8_t>> cache;
            std::map<std::string, std::vector<std::uint8_t>> decoded_chunk_cache;
            std::set<std::size_t> visiting;
            const auto bytes = decode_file_entry_at(archive, metadata, files, index, encryption_context, cache, decoded_chunk_cache, visiting, 0);
            return {bytes.begin(), bytes.end()};
        }
    }
    throw std::runtime_error("archive file is not present in manifest");
}

bool payload_hash_ok(const fs::path& archive, const halo::json& meta) {
    const auto payload = read_payload_at(archive, meta.value("offset", 0ULL), meta.value("stored_size", 0ULL));
    return sha256_hex(payload) == meta.value("payload_sha256", "");
}

std::vector<std::uint8_t> decode_context_block(const fs::path& archive, const halo::json& metadata, const EncryptionContext& encryption_context) {
    const auto context = metadata.value("cross_modal_context", halo::json::object());
    if (!context.value("enabled", false)) return {};
    auto payload = read_payload_at(archive, context.value("offset", 0ULL), context.value("stored_size", 0ULL));
    if (sha256_hex(payload) != context.value("payload_sha256", std::string())) throw std::runtime_error("cross-modal context payload hash mismatch");
    payload = decrypt_context_payload(encryption_context, context, payload);
    auto decoded = decode_payload(context.value("codec", kCodecRaw), payload, LlmOptions{}, context.value("original_size", 0ULL));
    if (sha256_hex(decoded) != context.value("sha256", std::string())) throw std::runtime_error("cross-modal context decoded hash mismatch");
    if (decoded.size() != context.value("original_size", 0ULL)) throw std::runtime_error("cross-modal context decoded size mismatch");
    return decoded;
}

void context_archive(const fs::path& archive, const std::string& password) {
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto context = metadata.value("cross_modal_context", halo::json::object());
    const auto decoded = decode_context_block(archive, metadata, encryption_context);
    std::cout << halo::json({
        {"archive", archive.string()},
        {"enabled", context.value("enabled", false)},
        {"kind", context.contains("kind") ? context["kind"] : halo::json(nullptr)},
        {"sha256", context.contains("sha256") ? context["sha256"] : halo::json(nullptr)},
        {"text_file_count", context.value("text_file_count", 0)},
        {"media_caption_count", context.value("media_caption_count", 0)},
        {"encrypted", context.value("encrypted", false)},
        {"text", std::string(decoded.begin(), decoded.end())},
    }).dump(2) << "\n";
}

void unpack_archive(const fs::path& archive, const fs::path& destination, bool overwrite, const std::string& password) {
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    fs::create_directories(destination);
    halo::json extracted = halo::json::array();
    for (const auto& directory : metadata.value("manifest", halo::json::object()).value("directories", halo::json::array())) {
        const auto path = target_path(destination, directory.value("path", ""));
        fs::create_directories(path);
    }
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    std::map<std::size_t, std::vector<std::uint8_t>> cache;
    std::map<std::string, std::vector<std::uint8_t>> decoded_chunk_cache;
    // An invalid or preexisting target must still fail at its own file, after the earlier ones were written.
    bool targets_clear = true;
    try {
        for (const auto& file : files) {
            if (!overwrite && fs::exists(target_path(destination, file.value("path", "")))) targets_clear = false;
        }
    } catch (const std::exception&) {
        targets_clear = false;
    }
    const auto all_chunks = metadata.value("chunks", halo::json::object());
    auto dag = build_file_dag_plan(files, all_chunks);
    if (targets_clear && dag.total_raw <= (2ull << 30)) {
        prefetch_decoded_chunks(archive, metadata, files, encryption_context, decoded_chunk_cache);
    }
    std::vector<std::size_t> traversal;
    if (targets_clear) {
        traversal = dag.order;
    } else {
        traversal.resize(files.size());
        for (std::size_t i = 0; i < files.size(); ++i) traversal[i] = i;
    }
    for (const std::size_t index : traversal) {
        const auto& file = files.at(index);
        const auto target = target_path(destination, file.value("path", ""));
        if (fs::exists(target) && !overwrite) throw std::runtime_error("target exists: " + target.string());
        fs::create_directories(target.parent_path());
        std::set<std::size_t> visiting;
        const auto data = decode_file_entry_at(archive, metadata, files, index, encryption_context, cache, decoded_chunk_cache, visiting, 0);
        write_file(target, data);
        if (dag.total_raw > (2ull << 30)) {
            release_finished_file_chunks(index, file, dag, cache, decoded_chunk_cache);
        }
    }
    for (std::size_t i = 0; i < files.size(); ++i) extracted.push_back(files.at(i).value("path", ""));
    std::cout << halo::json({{"extracted", extracted}}).dump(2) << "\n";
}

// ---------------------------------------------------------------------------
// In-place ("hatch") unpack: the archive shrinks as files come out, so the disk
// only needs room for the output plus one batch of chunks.
//
// Order: chunks are decoded from the highest physical offset down. Each batch is
// written into pre-sized (sparse) output files, the outputs are fsynced, the
// journal records the batch as done, and only then is the archive truncated
// below the batch. A crash at any point resumes safely: an unrecorded batch is
// still in the archive and is simply rewritten (pwrite of identical bytes); a
// recorded but untruncated batch is truncated on resume. All metadata is moved
// into the journal ARCHIVE.halo-hatch before anything is destroyed.

// Stored bytes freed per fsync round: 1/64 of the archive, clamped to [1 MiB, 64 MiB], so the
// in-place overhead stays a small fraction of the archive while large archives fsync rarely.
constexpr std::uint64_t kHatchBatchMin = 1ULL << 20;
constexpr std::uint64_t kHatchBatchMax = 64ULL << 20;
constexpr std::uint64_t kHatchBlock = 4096;               // conservative per-file allocation rounding

struct HatchPiece {
    std::size_t file = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t slice_offset = 0;
    std::uint64_t size = 0;
    bool sliced = false;
};

struct HatchChunk {
    std::string hash;
    std::uint64_t offset = 0;
    std::uint64_t stored = 0;
    std::uint64_t written = 0;  // bytes this chunk writes into outputs (dedup counts each copy)
    std::vector<HatchPiece> pieces;
};

struct HatchPlan {
    std::vector<HatchChunk> chunks;  // descending physical offset
    std::vector<std::size_t> batch_starts;
    std::uint64_t payload_end = 0;
    std::uint64_t output_bytes = 0;
    std::uint64_t peak_disk = 0;     // max archive-prefix + written-output bytes during the run
    std::uint64_t largest_batch_stored = 0;
};

bool known_solid_format(const std::string& format) {
    for (const auto& known : {kSolidZstdFormat, kSolidXzFormat, kSolidLlmFormat, kSolidLlmHrrFormat, kSolidLlmDetFormat,
                              kSolidJsonlXzFormat, kSolidCsvXzFormat, kSolidPngFormat, kSolidCmFormat, kSolidHvmFormat,
                              kSolidCm2Format, kSolidCm2PrimedFormat, kSolidCm3Format, kSolidCm3PrimedFormat,
                              kSolidCm4Format, kSolidBcjCm4Format,
                              kSolidCm3PriorFormat, kSolidCmPrimedFormat, kSolidBcjZstdFormat, kSolidBcjXzFormat, kSolidBcjCm3Format}) {
        if (format == known) return true;
    }
    return false;
}

HatchPlan make_hatch_plan(const halo::json& metadata) {
    const auto& chunks = metadata.at("chunks");
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    std::map<std::string, HatchChunk> by_hash;
    HatchPlan plan;
    for (std::size_t index = 0; index < files.size(); ++index) {
        const auto& file = files.at(index);
        const auto file_size = file.value("size", 0ULL);
        plan.output_bytes += file_size;
        std::uint64_t cursor = 0;
        for (const auto& ref : file.value("chunks", halo::json::array())) {
            const auto hash = ref.value("hash", std::string());
            if (!chunks.contains(hash)) throw std::runtime_error("manifest references unknown chunk " + hash);
            const auto& chunk = chunks.at(hash);
            if (chunk.value("codec", kCodecRaw) == kCodecDeltaZstd || chunk.value("codec", kCodecRaw) == kCodecSafetensorsDelta || chunk.value("codec", kCodecRaw) == kCodecGgufDelta || chunk.value("codec", kCodecRaw) == kCodecBioFastqPair) {
                throw std::runtime_error("in-place unpack does not support delta-coded chunks (they decode from other files); use a normal unpack");
            }
            HatchPiece piece;
            piece.file = index;
            piece.file_offset = cursor;
            piece.sliced = ref.contains("solid_offset") || ref.contains("solid_size");
            if (piece.sliced) {
                if (!known_solid_format(chunk.value("solid", halo::json::object()).value("format", std::string()))) {
                    throw std::runtime_error("invalid solid chunk metadata for " + hash);
                }
                piece.slice_offset = ref.value("solid_offset", 0ULL);
                piece.size = ref.value("solid_size", ref.value("size", 0ULL));
            } else {
                piece.size = chunk.value("original_size", ref.value("size", 0ULL));
            }
            cursor += piece.size;
            auto& entry = by_hash[hash];
            entry.hash = hash;
            entry.offset = chunk.value("offset", 0ULL);
            entry.stored = chunk.value("stored_size", 0ULL);
            entry.written += piece.size;
            entry.pieces.push_back(piece);
        }
        if (cursor != file_size) throw std::runtime_error("chunk sizes do not add up to the size of " + file.value("path", std::string()));
    }
    for (auto& [_hash, chunk] : by_hash) {
        plan.payload_end = std::max(plan.payload_end, chunk.offset + chunk.stored);
        plan.chunks.push_back(std::move(chunk));
    }
    std::sort(plan.chunks.begin(), plan.chunks.end(), [](const HatchChunk& a, const HatchChunk& b) { return a.offset > b.offset; });
    for (std::size_t i = 1; i < plan.chunks.size(); ++i) {
        if (plan.chunks[i].offset + plan.chunks[i].stored > plan.chunks[i - 1].offset) throw std::runtime_error("overlapping chunk payloads; refusing in-place unpack");
    }
    // Batches and the exact disk peak: before a batch is truncated, the disk holds the
    // archive prefix through the batch's top chunk plus all output written so far.
    std::uint64_t written = 0;
    std::uint64_t batch_stored = 0;
    std::uint64_t batch_top = 0;
    const std::uint64_t batch_limit = std::clamp(plan.payload_end / 64, kHatchBatchMin, kHatchBatchMax);
    for (std::size_t i = 0; i < plan.chunks.size(); ++i) {
        if (batch_stored == 0) {
            plan.batch_starts.push_back(i);
            batch_top = plan.chunks[i].offset + plan.chunks[i].stored;
        }
        batch_stored += plan.chunks[i].stored;
        written += plan.chunks[i].written;
        const bool last = i + 1 == plan.chunks.size();
        if (batch_stored >= batch_limit || last) {
            plan.peak_disk = std::max(plan.peak_disk, batch_top + written);
            plan.largest_batch_stored = std::max(plan.largest_batch_stored, batch_stored);
            batch_stored = 0;
        }
    }
    plan.peak_disk += kHatchBlock * files.size();
    return plan;
}

struct DiskInfo {
    std::uint64_t free_bytes = 0;
    bool same_filesystem = false;
};

fs::path existing_ancestor(fs::path path) {
    path = fs::absolute(path);
    while (!fs::exists(path) && path.has_parent_path() && path != path.parent_path()) path = path.parent_path();
    return path;
}

DiskInfo disk_info(const fs::path& archive, const fs::path& destination) {
    struct statvfs vfs{};
    const auto probe = existing_ancestor(destination);
    if (statvfs(probe.c_str(), &vfs) != 0) throw std::runtime_error("cannot read free space for " + probe.string());
    struct stat archive_stat{};
    struct stat destination_stat{};
    if (stat(archive.c_str(), &archive_stat) != 0 || stat(probe.c_str(), &destination_stat) != 0) throw std::runtime_error("cannot stat archive or destination");
    return {static_cast<std::uint64_t>(vfs.f_bavail) * vfs.f_frsize, archive_stat.st_dev == destination_stat.st_dev};
}

std::uint64_t parse_byte_size(const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    std::string unit = text.substr(used);
    for (auto& c : unit) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    double scale = 1;
    if (unit == "" || unit == "B") scale = 1;
    else if (unit == "K" || unit == "KB" || unit == "KIB") scale = 1024.0;
    else if (unit == "M" || unit == "MB" || unit == "MIB") scale = 1024.0 * 1024;
    else if (unit == "G" || unit == "GB" || unit == "GIB") scale = 1024.0 * 1024 * 1024;
    else throw std::runtime_error("invalid size: " + text);
    if (value < 0) throw std::runtime_error("invalid size: " + text);
    return static_cast<std::uint64_t>(value * scale);
}

halo::json hatch_report(const fs::path& archive, const fs::path& destination, const halo::json& metadata, std::uint64_t keep_free) {
    const auto plan = make_hatch_plan(metadata);
    const auto archive_bytes = fs::file_size(archive);
    const auto disk = disk_info(archive, destination);
    // Extra free space each method needs beyond what the archive already occupies.
    const std::uint64_t standard_needs = plan.output_bytes + kHatchBlock * plan.chunks.size();
    const std::uint64_t in_place_needs = disk.same_filesystem
        ? (plan.peak_disk > archive_bytes ? plan.peak_disk - archive_bytes : 0)
        : standard_needs;
    return {
        {"archive", archive.string()},
        {"archive_bytes", archive_bytes},
        {"output_bytes", plan.output_bytes},
        {"files", metadata.value("manifest", halo::json::object()).value("files", halo::json::array()).size()},
        {"chunks", plan.chunks.size()},
        {"largest_batch_stored_bytes", plan.largest_batch_stored},
        {"free_bytes", disk.free_bytes},
        {"keep_free_bytes", keep_free},
        {"same_filesystem", disk.same_filesystem},
        {"standard_unpack_needs_bytes", standard_needs},
        {"in_place_needs_bytes", in_place_needs},
        {"fits_standard", disk.free_bytes >= standard_needs + keep_free},
        {"fits_in_place", disk.free_bytes >= in_place_needs + keep_free},
    };
}

void fsync_path(const fs::path& path, bool directory) {
    const int fd = ::open(path.c_str(), directory ? (O_RDONLY | O_DIRECTORY) : O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open for fsync: " + path.string());
    const int rc = ::fsync(fd);
    ::close(fd);
    if (rc != 0) throw std::runtime_error("fsync failed: " + path.string());
}

void write_journal(const fs::path& journal, const halo::json& state) {
    const auto temp = fs::path(journal.string() + ".tmp");
    const auto text = state.dump();
    write_file(temp, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    fsync_path(temp, false);
    fs::rename(temp, journal);
    fsync_path(journal.parent_path().empty() ? fs::path(".") : journal.parent_path(), true);
}

void truncate_archive(const fs::path& archive, std::uint64_t size) {
    if (::truncate(archive.c_str(), static_cast<off_t>(size)) != 0) throw std::runtime_error("cannot truncate archive: " + archive.string());
    fsync_path(archive, false);
}

void pwrite_all(int fd, const std::uint8_t* data, std::size_t size, std::uint64_t offset) {
    while (size != 0) {
        const auto written = ::pwrite(fd, data, size, static_cast<off_t>(offset));
        if (written < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("write failed: ") + std::strerror(errno));
        }
        data += written;
        size -= static_cast<std::size_t>(written);
        offset += static_cast<std::uint64_t>(written);
    }
}

std::vector<std::uint8_t> decode_hatch_chunk(const fs::path& archive, const halo::json& metadata, const HatchChunk& entry,
                                             const EncryptionContext& encryption_context) {
    const auto& chunk = metadata.at("chunks").at(entry.hash);
    const auto payload = read_payload_at(archive, entry.offset, entry.stored);
    if (sha256_hex(payload) != chunk.value("payload_sha256", "")) throw std::runtime_error("payload hash mismatch for chunk " + entry.hash);
    const auto stored = decrypt_stored_payload(encryption_context, chunk, payload);
    const auto solid = chunk.find("solid");
    const auto max_output = solid != chunk.end() && solid->is_object()
        ? solid->value("uncompressed_size", chunk.value("original_size", 0ULL))
        : chunk.value("original_size", entry.written);
    auto decoded = decode_payload(chunk.value("codec", kCodecRaw), stored, llm_options_from_metadata(metadata), max_output);
    if (sha256_hex(decoded) != entry.hash) throw std::runtime_error("decoded hash mismatch for chunk " + entry.hash);
    return decoded;
}

void hatch_archive(const fs::path& archive, const fs::path& destination, const std::string& password,
                   std::uint64_t keep_free, bool assume_yes) {
    const fs::path journal = archive.string() + "-hatch";
    halo::json state;
    const bool resuming = fs::exists(journal);
    if (resuming) {
        std::ifstream in(journal, std::ios::binary);
        state = halo::json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
        if (fs::weakly_canonical(state.at("output").get<std::string>()) != fs::weakly_canonical(destination)) {
            throw std::runtime_error("unfinished in-place unpack of this archive targets " + state.at("output").get<std::string>() + "; rerun with that output directory");
        }
        std::cerr << "halo: resuming in-place unpack from " << journal.string() << "\n";
    } else {
        if (fs::exists(destination) && !(fs::is_directory(destination) && fs::is_empty(destination))) {
            throw std::runtime_error("in-place unpack needs an empty or new output directory: " + destination.string());
        }
        auto [metadata, _offset] = halo::read_footer_metadata(archive);
        metadata = metadata_with_manifest_files(archive, metadata);
        const auto encryption_context = encryption_context_from_metadata(metadata, password);
        const auto report = hatch_report(archive, destination, metadata, keep_free);
        std::cerr << report.dump(2) << "\n";
        if (!report.at("same_filesystem").get<bool>()) throw std::runtime_error("output is on another filesystem, so in-place unpack saves nothing; use a normal unpack");
        if (!report.at("fits_in_place").get<bool>()) throw std::runtime_error("not enough free space even for an in-place unpack (see the plan above)");
        // Nothing is destroyed until every payload is proven intact and credentials authenticate.
        const auto plan = make_hatch_plan(metadata);
        bool password_verified = !encryption_context.enabled;
        for (const auto& chunk : plan.chunks) {
            const auto stored = read_payload_at(archive, chunk.offset, chunk.stored);
            const auto& chunk_meta = metadata.at("chunks").at(chunk.hash);
            if (sha256_hex(stored) != chunk_meta.value("payload_sha256", "")) {
                throw std::runtime_error("payload hash mismatch for chunk " + chunk.hash + "; archive left untouched");
            }
            if (!password_verified && chunk_meta.value("encrypted", false)) {
                (void)decrypt_stored_payload(encryption_context, chunk_meta, stored);
                password_verified = true;
            }
        }
        if (!assume_yes) {
            std::cerr << "halo: this consumes " << archive.string() << " as it unpacks. Continue? [y/N] ";
            std::string answer;
            if (!std::getline(std::cin, answer) || (answer != "y" && answer != "Y" && answer != "yes")) throw std::runtime_error("aborted; archive untouched");
        }
        state = {
            {"version", 1},
            {"archive", fs::absolute(archive).string()},
            {"output", fs::absolute(destination).string()},
            {"metadata", metadata},
            {"phase", "create"},
            {"next_batch", 0},
            {"archive_size", plan.payload_end},
        };
        write_journal(journal, state);
    }

    const auto metadata = state.at("metadata");
    // The archive's footer is already gone on resume, so the prime is checked from the journal copy.
    require_metadata_prime(metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto plan = make_hatch_plan(metadata);
    const auto& manifest = metadata.value("manifest", halo::json::object());
    const auto files = manifest.value("files", halo::json::array());

    if (state.at("phase") == "create") {
        fs::create_directories(destination);
        for (const auto& directory : manifest.value("directories", halo::json::array())) fs::create_directories(target_path(destination, directory.value("path", "")));
        for (const auto& file : files) {
            const auto target = target_path(destination, file.value("path", ""));
            fs::create_directories(target.parent_path());
            const int fd = ::open(target.c_str(), O_WRONLY | O_CREAT, 0644);
            if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(file.value("size", 0ULL))) != 0) {
                if (fd >= 0) ::close(fd);
                throw std::runtime_error("cannot create output " + target.string());
            }
            ::close(fd);
        }
        state["phase"] = "hatch";
        write_journal(journal, state);
    }

    // Recorded-but-untruncated progress (crash between journal and truncate) is finished first.
    // A missing archive is legitimate only when every batch is recorded: the run died after
    // removing the archive and before removing the journal, so only verification remains.
    const bool all_batches_done = state.at("next_batch").get<std::size_t>() >= plan.batch_starts.size();
    if (!fs::exists(archive)) {
        if (!all_batches_done) throw std::runtime_error("archive is missing but the journal shows unfinished batches; it was removed outside halo");
    } else {
        const auto expected_size = state.at("archive_size").get<std::uint64_t>();
        const auto actual_size = fs::file_size(archive);
        if (actual_size < expected_size) throw std::runtime_error("archive is shorter than the journal expects; it was modified outside halo");
        if (actual_size > expected_size) truncate_archive(archive, expected_size);
    }

    const auto started = std::chrono::steady_clock::now();
    for (std::size_t batch = state.at("next_batch").get<std::size_t>(); batch < plan.batch_starts.size(); ++batch) {
        const std::size_t begin = plan.batch_starts[batch];
        const std::size_t end = batch + 1 < plan.batch_starts.size() ? plan.batch_starts[batch + 1] : plan.chunks.size();
        std::map<std::size_t, int> open_files;
        for (std::size_t i = begin; i < end; ++i) {
            const auto& entry = plan.chunks[i];
            const auto decoded = decode_hatch_chunk(archive, metadata, entry, encryption_context);
            for (const auto& piece : entry.pieces) {
                if (piece.slice_offset > decoded.size() || piece.size > decoded.size() - piece.slice_offset) throw std::runtime_error("chunk slice out of range for chunk " + entry.hash);
                auto [it, inserted] = open_files.emplace(piece.file, -1);
                if (inserted || it->second < 0) {
                    const auto target = target_path(destination, files.at(piece.file).value("path", ""));
                    const int opened = ::open(target.c_str(), O_WRONLY);
                    if (opened < 0) throw std::runtime_error("cannot open output " + target.string());
                    it->second = opened;
                }
                pwrite_all(it->second, decoded.data() + piece.slice_offset, static_cast<std::size_t>(piece.size), piece.file_offset);
            }
        }
        for (auto& [_file, fd] : open_files) {
            if (::fsync(fd) != 0) throw std::runtime_error("fsync failed on output");
            ::close(fd);
        }
        const auto new_size = plan.chunks[end - 1].offset;
        state["next_batch"] = batch + 1;
        state["archive_size"] = new_size;
        write_journal(journal, state);
        truncate_archive(archive, new_size);
    }

    // Every byte is out: prove it before reporting success (streaming 1 MiB SHA-256 to avoid RAM slurp).
    halo::json logical_files = halo::json::array();
    std::vector<std::uint8_t> hash_buf(1024U * 1024U);
    for (const auto& file : files) {
        const auto target = target_path(destination, file.value("path", ""));
        std::ifstream in(target, std::ios::binary);
        if (!in) throw std::runtime_error("unable to reopen unpacked file: " + target.string() + " (journal kept)");
        halo::crypto::Sha256 hasher;
        std::uint64_t file_bytes = 0;
        while (in) {
            in.read(reinterpret_cast<char*>(hash_buf.data()), static_cast<std::streamsize>(hash_buf.size()));
            const auto got = static_cast<std::size_t>(in.gcount());
            if (got > 0U) {
                hasher.update(hash_buf.data(), got);
                file_bytes += got;
            }
        }
        const auto raw_digest = hasher.finish();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string digest(64U, '0');
        for (std::size_t hi = 0; hi < 32U; ++hi) {
            digest[hi * 2U] = kHex[raw_digest[hi] >> 4U];
            digest[hi * 2U + 1U] = kHex[raw_digest[hi] & 15U];
        }
        if (file_bytes != file.value("size", 0ULL)) throw std::runtime_error("size mismatch after in-place unpack: " + target.string() + " (journal kept)");
        if (file.contains("sha256") && file["sha256"].is_string() && file["sha256"].get<std::string>() != digest) {
            throw std::runtime_error("hash mismatch after in-place unpack: " + target.string() + " (journal kept)");
        }
        logical_files.push_back({{"path", file.at("path")}, {"size", file_bytes}, {"sha256", digest}});
    }
    const auto computed_root = logical_root(logical_files, manifest.value("directories", halo::json::array()));
    const auto integrity = metadata.value("integrity", halo::json::object());
    const bool root_known = integrity.is_object() && integrity.contains("logical_root");
    if (root_known && integrity.at("logical_root") != computed_root) throw std::runtime_error("logical root mismatch after in-place unpack (journal kept)");
    fs::remove(archive);
    fs::remove(journal);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << halo::json({
        {"extracted_files", files.size()},
        {"output_bytes", plan.output_bytes},
        {"archive_removed", true},
        {"logical_root", computed_root},
        {"logical_root_ok", root_known ? halo::json(true) : halo::json(nullptr)},
        {"resumed", resuming},
        {"seconds", seconds},
    }).dump(2) << "\n";
}

void extract_one(const fs::path& archive, const std::string& wanted_path, const fs::path& destination, bool overwrite, bool preserve_path, const std::string& password) {
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto safe = validate_archive_path(wanted_path);
    for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        if (file.value("path", "") != safe) continue;
        fs::path target;
        if (preserve_path) {
            target = target_path(destination, safe);
        } else if (fs::exists(destination) && fs::is_directory(destination)) {
            target = destination / fs::path(safe).filename();
        } else {
            target = destination;
        }
        if (fs::exists(target) && !overwrite) throw std::runtime_error("target exists: " + target.string());
        if (!target.parent_path().empty()) fs::create_directories(target.parent_path());
        const auto data = decode_file_entry(archive, metadata, file, encryption_context);
        write_file(target, data);
        std::cout << halo::json({
            {"path", safe},
            {"output", target.string()},
            {"size", data.size()},
            {"sha256", file.value("sha256", "")},
        }).dump(2) << "\n";
        return;
    }
    throw std::runtime_error("archive path not found: " + safe);
}

void preview_one(const fs::path& archive, const std::string& wanted_path, const fs::path& destination, const std::string& level, bool overwrite, const std::string& password) {
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto safe = validate_archive_path(wanted_path);
    for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        if (file.value("path", "") != safe) continue;
        const auto ladder = file.contains("media_ladder") ? file["media_ladder"] : halo::json(nullptr);
        if (level == "L4") {
            fs::path target = fs::exists(destination) && fs::is_directory(destination) ? destination / fs::path(safe).filename() : destination;
            if (fs::exists(target) && !overwrite) throw std::runtime_error("target exists: " + target.string());
            if (!target.parent_path().empty()) fs::create_directories(target.parent_path());
            const auto data = decode_file_entry(archive, metadata, file, encryption_context);
            write_file(target, data);
            std::cout << halo::json({{"path", safe}, {"level", level}, {"output", target.string()}, {"sha256", file.value("sha256", "")}, {"exact_original", true}}).dump(2) << "\n";
            return;
        }
        if (ladder.is_object()) {
            const auto media_type = ladder.value("media_type", std::string("image"));
            if (!ladder.value("preview_supported", false)) throw std::runtime_error("preview level " + level + " is not implemented for " + media_type + "; extract L4 for exact original bytes");
        }
        throw std::runtime_error("preview level " + level + " is not available for " + safe);
    }
    throw std::runtime_error("archive path not found: " + safe);
}

void sign_archive(const fs::path& archive, const fs::path& signed_archive, const fs::path& private_key, bool overwrite) {
    if (fs::weakly_canonical(archive) == fs::weakly_canonical(signed_archive)) throw std::runtime_error("signed archive target must be a different archive path");
    if (fs::exists(signed_archive) && !overwrite) throw std::runtime_error("target exists: " + signed_archive.string());
    if (!signed_archive.parent_path().empty()) fs::create_directories(signed_archive.parent_path());
    auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
    auto signature = create_signature(metadata, private_key);
    auto integrity = metadata.value("integrity", halo::json::object());
    auto signatures = integrity.value("signatures", halo::json::array());
    if (!signatures.is_array()) throw std::runtime_error("integrity.signatures must be a list");
    signatures.push_back(signature);
    integrity["signatures"] = signatures;
    metadata["integrity"] = integrity;
    const auto metadata_raw = bytes_of(metadata.dump());
    fs::path temp = signed_archive;
    temp += ".tmp";
    copy_prefix(archive, temp, metadata_offset);
    {
        std::ofstream out(temp, std::ios::binary | std::ios::app);
        if (!out) throw std::runtime_error("cannot append signed metadata: " + temp.string());
        out.write(reinterpret_cast<const char*>(metadata_raw.data()), static_cast<std::streamsize>(metadata_raw.size()));
        const auto footer = halo::encode_footer(metadata_raw.size());
        out.write(reinterpret_cast<const char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
        out.close();
        if (!out) throw std::runtime_error("write failed (disk full?): " + temp.string());
    }
    fs::rename(temp, signed_archive);
    std::cout << halo::json({
        {"archive", archive.string()},
        {"signed_archive", signed_archive.string()},
        {"signature_count", signatures.size()},
        {"public_key_sha256", signature["public_key_sha256"]},
        {"signed_sha256", signature["signed_sha256"]},
    }).dump(2) << "\n";
}

halo::json verify_report(const fs::path& archive, const std::string& password) {
    halo::json errors = halo::json::array();
    std::size_t files = 0;
    std::size_t chunks = 0;
    halo::json logical_root_ok = nullptr;
    halo::json computed_logical_root = nullptr;
    try {
        auto [metadata, _offset] = halo::read_footer_metadata(archive);
        metadata = metadata_with_manifest_files(archive, metadata);
        const auto encryption_context = encryption_context_from_metadata(metadata, password);
        chunks = metadata.value("chunk_order", halo::json::array()).size();
        const auto manifest_files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
        halo::json logical_files = halo::json::array();
        std::map<std::size_t, std::vector<std::uint8_t>> cache;
        std::map<std::string, std::vector<std::uint8_t>> decoded_chunk_cache;
        const auto all_chunks = metadata.value("chunks", halo::json::object());
        auto dag = build_file_dag_plan(manifest_files, all_chunks);
        if (dag.total_raw <= (2ull << 30)) {
            prefetch_decoded_chunks(archive, metadata, manifest_files, encryption_context, decoded_chunk_cache);
        }
        std::vector<halo::json> logical_by_index(manifest_files.size());
        for (const std::size_t index : dag.order) {
            ++files;
            std::set<std::size_t> visiting;
            const auto& mf = manifest_files.at(index);
            const auto data = decode_file_entry_at(archive, metadata, manifest_files, index, encryption_context, cache, decoded_chunk_cache, visiting, 0);
            const auto& refs = mf.contains("chunks") ? mf.at("chunks") : halo::json::array();
            std::string verified_digest;
            if (refs.size() == 1u && !refs.at(0).contains("solid_offset") && !refs.at(0).contains("solid_size")) {
                // decode_file_entry_at already cryptographically verified SHA-256(data) == chunk hash.
                verified_digest = refs.at(0).value("hash", std::string());
            } else {
                verified_digest = sha256_hex(data);
            }
            logical_by_index[index] = {{"path", mf.at("path")}, {"size", data.size()}, {"sha256", std::move(verified_digest)}};
            if (dag.total_raw > (2ull << 30)) {
                release_finished_file_chunks(index, mf, dag, cache, decoded_chunk_cache);
            }
        }
        for (auto& lf : logical_by_index) logical_files.push_back(std::move(lf));
        computed_logical_root = logical_root(logical_files, metadata.at("manifest").value("directories", halo::json::array()));
        const auto integrity = metadata.value("integrity", halo::json::object());
        if (integrity.contains("logical_root")) {
            logical_root_ok = integrity.at("logical_root") == computed_logical_root;
            if (!logical_root_ok.get<bool>()) errors.push_back("logical_root mismatch");
        }
        (void)decode_context_block(archive, metadata, encryption_context);
        std::size_t group_index = 0;
        for (const auto& group : metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object()).value("groups", halo::json::array())) {
            try {
                const bool is_lrc = group.value("scheme", std::string()) == "lrc-16-12-6" || group.contains("parity_l0");
                if (is_lrc) {
                    if (!payload_hash_ok(archive, group.at("parity_l0"))) errors.push_back("recovery group " + std::to_string(group_index) + ": L0 parity payload hash mismatch");
                    if (!payload_hash_ok(archive, group.at("parity_l1"))) errors.push_back("recovery group " + std::to_string(group_index) + ": L1 parity payload hash mismatch");
                    if (!payload_hash_ok(archive, group.at("parity_g0"))) errors.push_back("recovery group " + std::to_string(group_index) + ": G0 parity payload hash mismatch");
                    if (!payload_hash_ok(archive, group.at("parity_g1"))) errors.push_back("recovery group " + std::to_string(group_index) + ": G1 parity payload hash mismatch");
                } else {
                    if (!payload_hash_ok(archive, group.at("parity"))) errors.push_back("recovery group " + std::to_string(group_index) + ": parity payload hash mismatch");
                    if (group.contains("parity_q") && !payload_hash_ok(archive, group.at("parity_q"))) errors.push_back("recovery group " + std::to_string(group_index) + ": Q parity payload hash mismatch");
                }
            } catch (const std::exception& exc) {
                errors.push_back("recovery group " + std::to_string(group_index) + ": " + exc.what());
            }
            ++group_index;
        }
        for (const auto& error : verify_signatures(metadata)) errors.push_back(error);
    } catch (const std::exception& exc) {
        errors.push_back(exc.what());
    }
    return {{"ok", errors.empty()}, {"errors", errors}, {"files", files}, {"chunks", chunks},
            {"logical_root_ok", logical_root_ok}, {"logical_root", computed_logical_root}};
}

void verify_archive(const fs::path& archive, const std::string& password) {
    const auto report = verify_report(archive, password);
    std::cout << report.dump(2) << "\n";
    if (!report.value("ok", false)) std::exit(1);
}

void optimize_archive(const fs::path& archive, const std::string& password) {
    if (fs::is_symlink(archive) || !fs::is_regular_file(archive)) {
        throw std::runtime_error("optimize requires a regular, non-symlink archive");
    }
    const auto original_report = verify_report(archive, password);
    if (!original_report.value("ok", false)) throw std::runtime_error("original verification failed: " + original_report.at("errors").dump());
    const auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
    (void)metadata_offset;
    const auto before_bytes = fs::file_size(archive);
    // A private sibling directory keeps both extracted plaintext and candidate
    // inaccessible to other users, and guarantees same-filesystem atomic rename.
    auto pattern = (fs::absolute(archive).parent_path() / ".halo-optimize-XXXXXX").string();
    if (!::mkdtemp(pattern.data())) throw std::runtime_error("cannot create private optimize directory");
    struct Workspace {
        fs::path path;
        ~Workspace() { std::error_code ec; fs::remove_all(path, ec); }
    } workspace{pattern};
    auto root_name = fs::path(metadata.value("manifest", halo::json::object()).value("root", std::string("source"))).filename();
    if (root_name.empty() || root_name == "." || root_name == "..") root_name = "source";
    const auto source = workspace.path / "decoded" / root_name;
    const auto candidate = workspace.path / "candidate.halo";
    PackOptions options;
    options.password = password;
    options.search_solid_order = true;
    options.enable_prior = true;
    if (metadata.value("dataset_profile", halo::json::object()).value("enabled", false)) options.profile = "dataset";
    if (metadata.value("checkpoint_profile", halo::json::object()).value("enabled", false)) options.profile = "checkpoint";
    options.enable_recovery = metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object()).value("enabled", false);
    options.enable_index = metadata.value("trailing_index", halo::json::object()).value("enabled", false);
    options.enable_context = metadata.value("cross_modal_context", halo::json::object()).value("enabled", false);
    options.enable_substr_index = metadata.value("layout", halo::json::object()).value("sections", halo::json::object()).contains("hmvr");
    {
        struct Redirect {
            std::streambuf* saved = std::cout.rdbuf(std::cerr.rdbuf());
            ~Redirect() { std::cout.rdbuf(saved); }
        } redirect;
        unpack_archive(archive, source, false, password);
        pack_archive(source, candidate, options);
    }
    const auto candidate_report = verify_report(candidate, password);
    if (!candidate_report.value("ok", false)) throw std::runtime_error("optimized candidate verification failed: " + candidate_report.at("errors").dump());
    if (candidate_report.at("logical_root") != original_report.at("logical_root")) {
        throw std::runtime_error("optimized candidate logical_root differs from original");
    }
    const auto after_bytes = fs::file_size(candidate);
    const bool replaced = after_bytes < before_bytes;
    if (replaced) {
        fs::permissions(candidate, fs::status(archive).permissions());
        fs::rename(candidate, archive);
    }
    std::cout << halo::json({{"before_bytes", before_bytes}, {"after_bytes", after_bytes},
                            {"logical_root", original_report.at("logical_root")}, {"replaced", replaced}}).dump(2) << "\n";
}

void cat_file(const fs::path& archive, const std::string& wanted_path, const std::string& password) {
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto safe = validate_archive_path(wanted_path);
    for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        if (file.value("path", "") != safe) continue;
        const auto data = decode_file_entry(archive, metadata, file, encryption_context);
        std::cout.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("cannot write to stdout");
        return;
    }
    throw std::runtime_error("archive path not found: " + safe);
}

// Decoded files and chunks are reused across MCP calls so a solid block decodes once,
// then dropped wholesale past this budget.
constexpr std::size_t kMcpDecodeCacheBytes = std::size_t{512} << 20;
#ifdef HALO_HAS_DET_CODEC
// Read side of HSEM1: loads the section, embeds queries with the same HDET1 model that
// wrote it (refusing a different model), and brute-forces int8 cosine over all passages.
struct HsemRuntime {
    fs::path archive;
    LlmOptions llm;
    halo::hsem::Section section;

    static bool present(const halo::json& metadata) {
        const auto sections = metadata.value("layout", halo::json::object()).value("sections", halo::json::object());
        return sections.contains("hsem") && sections["hsem"].is_object();
    }

    HsemRuntime(const fs::path& archive_path, const halo::json& metadata) : archive(archive_path), llm(llm_options_from_metadata(metadata)) {
        const auto ref = metadata.at("layout").at("sections").at("hsem");
        const auto bytes = read_payload_at(archive, ref.at("offset").get<std::uint64_t>(), ref.at("stored_size").get<std::uint64_t>());
        if (sha256_hex(bytes) != ref.value("payload_sha256", std::string())) throw std::runtime_error("HSEM1 section sha256 mismatch");
        section = halo::hsem::decode_section(bytes.data(), bytes.size());
        if (const char* env_model = std::getenv("HDET1_MODEL"); env_model != nullptr && *env_model != '\0') llm.model_path = env_model;
    }

    // Hits as JSON rows: {rank, passage, doc_id, start, end, tokens, cosine, first_line, last_line, span_sha256}. embed_ms (optional) is the HDET1 query embedding time.
    halo::json search(const std::string& query, std::size_t limit, double* embed_ms) {
        auto* session = det_session(llm);
        std::string model_hex;
        {
            static constexpr char lut[] = "0123456789abcdef";
            for (const auto b : section.model_sha256) {
                model_hex.push_back(lut[b >> 4]);
                model_hex.push_back(lut[b & 15u]);
            }
        }
        if (session->model_sha256() != model_hex) throw std::runtime_error("HSEM1 was built with a different HDET1 model than the loaded one");
        session->set_tap_layer(section.tap == halo::hsem::kNoTap ? -1 : static_cast<int>(section.tap));
        const auto t0 = std::chrono::steady_clock::now();
        const auto mean = halo::hsem::embed_text(*session, query);
        const auto t1 = std::chrono::steady_clock::now();
        if (embed_ms) *embed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const auto q = halo::hsem::quantize(section, mean);
        halo::json rows = halo::json::array();
        std::size_t rank = 0;
        for (const auto& hit : halo::hsem::search(section, q, limit)) {
            const auto& doc = halo::hsem::doc_of(section, hit.passage);
            const auto& p = section.passages[hit.passage];
            char cos[32];
            std::snprintf(cos, sizeof cos, "%.4f", halo::hsem::cosine_for_display(section, q, hit));
            rows.push_back({{"rank", ++rank}, {"passage", hit.passage}, {"doc_id", doc.doc_id}, {"start", p.start}, {"end", p.end},
                            {"tokens", p.tokens}, {"cosine", std::string(cos)}, {"first_line", p.receipt.first_line},
                            {"last_line", p.receipt.last_line}, {"span_sha256", halo::hsem::hex(p.receipt.span_sha256)}});
        }
        return rows;
    }
};

// `semantic ARCHIVE (--query TEXT | --queries FILE) [--limit N]`: one JSON line per query.
void semantic_cli(const fs::path& archive, const std::vector<std::string>& queries, std::size_t limit) {
    auto [metadata, offset] = halo::read_footer_metadata(archive);
    (void)offset;
    metadata = metadata_with_manifest_files(archive, std::move(metadata));
    if (!HsemRuntime::present(metadata)) throw std::runtime_error("archive has no HSEM1 section (pack with --hsem)");
    HsemRuntime runtime(archive, metadata);
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    for (const auto& query : queries) {
        double embed_ms = 0;
        auto rows = runtime.search(query, limit, &embed_ms);
        for (auto& row : rows) {
            const auto doc_id = row.at("doc_id").get<std::size_t>();
            row["path"] = doc_id < files.size() ? files[doc_id].value("path", std::string()) : std::string();
        }
        std::cout << halo::json({{"query", query}, {"embed_ms", embed_ms}, {"hits", rows}}).dump() << "\n";
    }
}
#endif


void grep_cli(const fs::path& archive, const std::string& pattern, std::size_t limit, bool compact_json) {
    auto [metadata, offset] = halo::read_footer_metadata(archive);
    (void)offset;
    metadata = metadata_with_manifest_files(archive, std::move(metadata));
    const auto sections = metadata.value("layout", halo::json::object()).value("sections", halo::json::object());
    if (!sections.contains("hmvr") || !sections["hmvr"].is_object()) {
        throw std::runtime_error("archive has no HMVR1 substring index (pack with --substr-index)");
    }
    const auto& ref = sections.at("hmvr");
    const auto bytes = read_payload_at(archive, ref.at("offset").get<std::uint64_t>(), ref.at("stored_size").get<std::uint64_t>());
    if (sha256_hex(bytes) != ref.value("payload_sha256", std::string())) {
        throw std::runtime_error("HMVR1 section sha256 mismatch");
    }
    const auto idx = halo::mover::decode_section(bytes);
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    const auto total_matches = idx.count(pattern);
    const auto raw_hits = idx.locate(pattern, limit);
    halo::json hits = halo::json::array();
    for (const auto& h : raw_hits) {
        if (h.file_index >= files.size()) {
            throw std::runtime_error("HMVR1 references a file outside the manifest");
        }
        const auto& f = files[h.file_index];
        if (f.contains("size") && static_cast<std::uint64_t>(h.byte_offset) + pattern.size() > f.value("size", 0ULL)) {
            throw std::runtime_error("HMVR1 hit lies outside " + f.value("path", std::string()));
        }
        hits.push_back({
            {"path", f.value("path", std::string())},
            {"offset", h.byte_offset},
            {"file_index", h.file_index},
        });
    }
    halo::json report = {
        {"archive", archive.string()},
        {"mode", "hmvr1"},
        {"pattern", pattern},
        {"zero_decode", true},
        {"bytes_decoded", 0},
        {"total_matches", total_matches},
        {"limit", limit},
        {"truncated", total_matches > raw_hits.size()},
        {"hits", hits},
    };
    std::cout << (compact_json ? report.dump() : report.dump(2)) << "\n";
}

bool archive_has_bio_queryable_files(const halo::json& metadata, const halo::json& files) {
    const auto& chunks = metadata.value("chunks", halo::json::object());
    for (const auto& f : files) {
        const auto refs = f.value("chunks", halo::json::array());
        if (refs.empty()) continue;
        const auto h = refs[0].value("hash", std::string());
        if (!chunks.contains(h)) continue;
        const int c = chunks[h].value("codec", kCodecRaw);
        if (halo::bio_registry::is_bio_queryable(c)) return true;
    }
    return false;
}

halo::json bio_query_archive(
    const fs::path& archive,
    const halo::json& metadata,
    const halo::json& files,
    const EncryptionContext& encryption_context,
    const halo::json& args,
    std::optional<std::uint64_t> remaining,
    std::uint64_t* bytes_decoded_acc
) {
    const auto& chunks_meta = metadata.value("chunks", halo::json::object());
    const std::string want_path = args.value("path", std::string());
    const std::string region_spec = args.value("region", std::string());
    const std::string rsid = args.value("rsid", std::string());
    std::string feature = args.value("feature", std::string());
    if (feature.empty()) feature = args.value("qname", std::string());
    const bool include_header = args.value("include_header", false);
    const bool info_only = args.value("info_only", false);
    const std::int64_t raw_limit = args.value("limit", 100);
    const std::size_t limit = (raw_limit <= 0) ? 100000U : static_cast<std::size_t>(raw_limit);
    std::vector<std::string> want_samples;
    if (args.contains("samples") && args["samples"].is_array()) {
        for (const auto& s : args["samples"]) {
            if (s.is_string()) want_samples.push_back(s.get<std::string>());
        }
    }

    std::string q_chrom;
    std::uint64_t q_start = 0;
    std::uint64_t q_end = 0;
    if (!region_spec.empty()) {
        if (!halo::vcf::parse_region(region_spec, q_chrom, q_start, q_end)) {
            throw std::runtime_error("invalid genomic region: " + region_spec);
        }
    }

    // Locate target genomic file (HVC1 or HBG1)
    std::vector<std::size_t> candidates;
    std::optional<std::size_t> target_idx;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto refs = files[i].value("chunks", halo::json::array());
        if (refs.empty()) continue;
        const auto h = refs[0].value("hash", std::string());
        if (!chunks_meta.contains(h)) continue;
        const int c = chunks_meta[h].value("codec", kCodecRaw);
        if (!halo::bio_registry::is_bio_queryable(c)) continue;
        candidates.push_back(i);
        const std::string fp = files[i].value("path", std::string());
        if (!want_path.empty() && (fp == want_path || fs::path(fp).filename().string() == want_path)) {
            target_idx = i;
            break;
        }
    }
    if (!target_idx) {
        if (want_path.empty() && candidates.size() == 1u) {
            target_idx = candidates[0];
        } else if (candidates.empty()) {
            throw std::runtime_error("archive contains no queryable bio files (HVC1/HBG1/HBM1/HPD1/HSC1/HMS1)");
        } else {
            std::string avail;
            for (const auto ci : candidates) {
                if (!avail.empty()) avail += ", ";
                avail += files[ci].value("path", std::string());
            }
            throw std::runtime_error("specify path for bio_query; available genomic files: " + avail);
        }
    }

    const auto& f = files[*target_idx];
    const std::string target_path = f.value("path", std::string());
    const auto refs = f.value("chunks", halo::json::array());
    const int first_codec = chunks_meta.at(refs[0].at("hash").get<std::string>()).value("codec", kCodecRaw);

    std::uint64_t blocks_total = 0;
    std::uint64_t blocks_decoded = 0;
    std::uint64_t raw_bytes_total = 0;
    std::uint64_t raw_bytes_decoded = 0;
    std::uint64_t total_records = 0;
    std::uint64_t matched_total = 0;
    bool any_indexed = false;
    bool is_gz_wrapped = false;
    bool truncated = false;
    std::vector<std::string> sample_names;
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> chrom_bounds;
    halo::json header_lines = halo::json::array();
    halo::json rows = halo::json::array();

    auto merge_chrom = [&](const std::string& ch, std::uint64_t pmin, std::uint64_t pmax) {
        auto it = chrom_bounds.find(ch);
        if (it == chrom_bounds.end()) chrom_bounds.emplace(ch, std::make_pair(pmin, pmax));
        else {
            if (pmin < it->second.first) it->second.first = pmin;
            if (pmax > it->second.second) it->second.second = pmax;
        }
    };

    for (std::size_t ci = 0; ci < refs.size(); ++ci) {
        const std::string h = refs[ci].at("hash").get<std::string>();
        const auto& cm = chunks_meta.at(h);
        const int c = cm.value("codec", kCodecRaw);
        const auto stored = read_stored_chunk(archive, cm, h, encryption_context);

        if (c == kCodecBioVcf) {
            const auto idx = halo::vcf::inspect_vcf_index(stored);
            any_indexed = any_indexed || idx.indexed;
            is_gz_wrapped = is_gz_wrapped || idx.is_gzip_wrapped;
            blocks_total += idx.num_blocks;
            raw_bytes_total += idx.raw_bytes > 0 ? idx.raw_bytes : cm.value("original_size", 0ULL);
            total_records += idx.total_variants;
            if (ci == 0u && !idx.samples.empty()) sample_names = idx.samples;
            for (const auto& cr : idx.chrom_ranges) merge_chrom(cr.chrom, cr.pos_min, cr.pos_max);

            if (!info_only && rows.size() < limit) {
                halo::vcf::VcfQuery vq;
                vq.chrom = q_chrom;
                vq.pos_start = q_start;
                vq.pos_end = q_end;
                vq.rsid = rsid;
                vq.samples = want_samples;
                vq.limit = limit - rows.size();
                vq.include_header = (include_header && ci == 0u);
                vq.info_only = false;

                // Budget preflight over overlapping sub-blocks
                if (remaining && idx.indexed) {
                    std::uint64_t est = 0;
                    for (std::size_t bi = 0; bi < idx.blocks.size(); ++bi) {
                        bool ov = vq.chrom.empty() && vq.pos_start == 0 && vq.pos_end == 0;
                        for (const auto& rg : idx.blocks[bi].ranges) {
                            auto strip_chr = [](std::string_view s) {
                                return (s.size() > 3 && (s[0] == 'c' || s[0] == 'C') && (s[1] == 'h' || s[1] == 'H') && (s[2] == 'r' || s[2] == 'R')) ? s.substr(3) : s;
                            };
                            if (!vq.chrom.empty() && strip_chr(rg.chrom) != strip_chr(vq.chrom)) continue;
                            if (vq.pos_start != 0 && rg.pos_max < vq.pos_start) continue;
                            if (vq.pos_end != 0 && rg.pos_min > vq.pos_end) continue;
                            ov = true;
                            break;
                        }
                        if (ov || (bi == 0u && vq.include_header)) est += idx.blocks[bi].raw_size;
                    }
                    if (raw_bytes_decoded + est > *remaining) {
                        throw std::runtime_error("bio_query requires " + std::to_string(est) +
                            " raw bytes, exceeding remaining session decode budget " + std::to_string(*remaining - raw_bytes_decoded));
                    }
                }
                const auto qr = halo::vcf::query_vcf_payload(stored, vq, sample_names);
                blocks_decoded += qr.blocks_decoded;
                raw_bytes_decoded += qr.raw_bytes_decoded;
                matched_total += qr.variants_matched;
                if (qr.truncated) truncated = true;
                for (const auto& hl : qr.header_lines) header_lines.push_back(hl);
                for (const auto& ml : qr.matched_lines) rows.push_back(ml);
            }
        } else if (c == kCodecBioBedGff) {
            const auto idx = halo::bed::inspect_bed_index(stored);
            any_indexed = any_indexed || idx.indexed;
            is_gz_wrapped = is_gz_wrapped || idx.is_gzip_wrapped;
            blocks_total += idx.num_blocks;
            raw_bytes_total += idx.raw_bytes > 0 ? idx.raw_bytes : cm.value("original_size", 0ULL);
            total_records += idx.total_records;
            for (const auto& cr : idx.chrom_ranges) merge_chrom(cr.chrom, cr.pos_min, cr.pos_max);

            if (!info_only && rows.size() < limit) {
                halo::bed::BedQuery bq;
                bq.chrom = q_chrom;
                bq.pos_start = q_start;
                bq.pos_end = q_end;
                bq.feature = !feature.empty() ? feature : rsid;
                bq.limit = limit - rows.size();
                bq.include_header = (include_header && ci == 0u);
                bq.info_only = false;

                if (remaining && idx.indexed) {
                    std::uint64_t est = 0;
                    for (std::size_t bi = 0; bi < idx.blocks.size(); ++bi) {
                        bool ov = bq.chrom.empty() && bq.pos_start == 0 && bq.pos_end == 0;
                        for (const auto& rg : idx.blocks[bi].ranges) {
                            auto strip_chr = [](std::string_view s) {
                                return (s.size() > 3 && (s[0] == 'c' || s[0] == 'C') && (s[1] == 'h' || s[1] == 'H') && (s[2] == 'r' || s[2] == 'R')) ? s.substr(3) : s;
                            };
                            if (!bq.chrom.empty() && strip_chr(rg.chrom) != strip_chr(bq.chrom)) continue;
                            if (bq.pos_start != 0 && rg.pos_max < bq.pos_start) continue;
                            if (bq.pos_end != 0 && rg.pos_min > bq.pos_end) continue;
                            ov = true;
                            break;
                        }
                        if (ov || (bi == 0u && bq.include_header)) est += idx.blocks[bi].raw_size;
                    }
                    if (raw_bytes_decoded + est > *remaining) {
                        throw std::runtime_error("bio_query requires " + std::to_string(est) +
                            " raw bytes, exceeding remaining session decode budget " + std::to_string(*remaining - raw_bytes_decoded));
                    }
                }
                const auto qr = halo::bed::query_bed_payload(stored, bq);
                blocks_decoded += qr.blocks_decoded;
                raw_bytes_decoded += qr.raw_bytes_decoded;
                matched_total += qr.records_matched;
                if (qr.truncated) truncated = true;
                for (const auto& hl : qr.header_lines) header_lines.push_back(hl);
                for (const auto& ml : qr.matched_lines) rows.push_back(ml);
            }
        } else if (c == kCodecBioSamBam) {
            const auto idx = halo::bam::inspect_bam_index(stored);
            any_indexed = any_indexed || idx.indexed;
            is_gz_wrapped = is_gz_wrapped || idx.is_gzip_wrapped;
            blocks_total += idx.num_blocks;
            raw_bytes_total += idx.raw_bytes > 0 ? idx.raw_bytes : cm.value("original_size", 0ULL);
            total_records += idx.total_reads;
            for (const auto& cr : idx.chrom_ranges) merge_chrom(cr.chrom, cr.pos_min, cr.pos_max);

            if (!info_only && rows.size() < limit) {
                halo::bam::BamQuery aq;
                aq.chrom = q_chrom;
                aq.pos_start = q_start;
                aq.pos_end = q_end;
                aq.qname = !feature.empty() ? feature : rsid;
                aq.limit = limit - rows.size();
                aq.include_header = (include_header && ci == 0u);
                aq.info_only = false;

                if (remaining && idx.indexed) {
                    std::uint64_t est = 0;
                    for (std::size_t bi = 0; bi < idx.blocks.size(); ++bi) {
                        bool ov = aq.chrom.empty() && aq.pos_start == 0 && aq.pos_end == 0;
                        for (const auto& rg : idx.blocks[bi].ranges) {
                            auto strip_chr = [](std::string_view s) {
                                return (s.size() > 3 && (s[0] == 'c' || s[0] == 'C') && (s[1] == 'h' || s[1] == 'H') && (s[2] == 'r' || s[2] == 'R')) ? s.substr(3) : s;
                            };
                            if (!aq.chrom.empty() && strip_chr(rg.chrom) != strip_chr(aq.chrom)) continue;
                            if (aq.pos_start != 0 && rg.pos_max < aq.pos_start) continue;
                            if (aq.pos_end != 0 && rg.pos_min > aq.pos_end) continue;
                            ov = true;
                            break;
                        }
                        if (ov || (bi == 0u && aq.include_header && !idx.is_bam)) est += idx.blocks[bi].raw_size;
                    }
                    if (raw_bytes_decoded + est > *remaining) {
                        throw std::runtime_error("bio_query requires " + std::to_string(est) +
                            " raw bytes, exceeding remaining session decode budget " + std::to_string(*remaining - raw_bytes_decoded));
                    }
                }
                const auto qr = halo::bam::query_bam_payload(stored, aq);
                blocks_decoded += qr.blocks_decoded;
                raw_bytes_decoded += qr.raw_bytes_decoded;
                matched_total += qr.reads_matched;
                if (qr.truncated) truncated = true;
                for (const auto& hl : qr.header_lines) header_lines.push_back(hl);
                for (const auto& ml : qr.matched_lines) rows.push_back(ml);
            }
        } else if (const auto* bd = halo::bio_registry::find_by_id(c); bd && bd->inspect_index && bd->query_payload) {
            const auto idx = bd->inspect_index(stored);
            any_indexed = any_indexed || idx.indexed;
            is_gz_wrapped = is_gz_wrapped || idx.is_gzip_wrapped;
            blocks_total += idx.num_blocks;
            raw_bytes_total += idx.raw_bytes > 0 ? idx.raw_bytes : cm.value("original_size", 0ULL);
            total_records += idx.total_records;
            for (const auto& kr : idx.key_ranges) merge_chrom(kr.key, kr.pos_min, kr.pos_max);

            if (!info_only && rows.size() < limit) {
                halo::bio_common::BioQuerySpec sq;
                sq.key = q_chrom;
                sq.pos_start = q_start;
                sq.pos_end = q_end;
                sq.filter_token = !feature.empty() ? feature : rsid;
                sq.limit = limit - rows.size();
                sq.include_header = (include_header && ci == 0u);
                sq.info_only = false;

                if (remaining && idx.indexed) {
                    std::uint64_t est = 0;
                    for (std::size_t bi = 0; bi < idx.blocks.size(); ++bi) {
                        if (halo::bio_common::block_overlaps_query(idx.blocks[bi], sq, bd->normalize_chr_prefix) ||
                            (bi == 0u && sq.include_header)) {
                            est += idx.blocks[bi].raw_size;
                        }
                    }
                    if (raw_bytes_decoded + est > *remaining) {
                        throw std::runtime_error("bio_query requires " + std::to_string(est) +
                            " raw bytes, exceeding remaining session decode budget " + std::to_string(*remaining - raw_bytes_decoded));
                    }
                }
                const auto qr = bd->query_payload(stored, sq);
                blocks_decoded += qr.blocks_decoded;
                raw_bytes_decoded += qr.raw_bytes_decoded;
                matched_total += qr.records_matched;
                if (qr.truncated) truncated = true;
                for (const auto& hl : qr.header_lines) header_lines.push_back(hl);
                for (const auto& ml : qr.matched_lines) rows.push_back(ml);
            }
        }
    }

    if (bytes_decoded_acc) *bytes_decoded_acc += raw_bytes_decoded;

    halo::json cr_json = halo::json::array();
    for (const auto& [ch, mm] : chrom_bounds) {
        cr_json.push_back({{"chrom", ch}, {"pos_min", mm.first}, {"pos_max", mm.second}});
    }
    halo::json sample_preview = halo::json::array();
    for (std::size_t i = 0; i < std::min<std::size_t>(sample_names.size(), 20u); ++i) {
        sample_preview.push_back(sample_names[i]);
    }

    return {
        {"path", target_path},
        {"codec", codec_name(first_codec)},
        {"indexed", any_indexed},
        {"is_gzip_wrapped", is_gz_wrapped},
        {"info_only", info_only},
        {"region", region_spec},
        {"blocks_total", blocks_total},
        {"blocks_decoded", blocks_decoded},
        {"raw_bytes_total", raw_bytes_total},
        {"raw_bytes_decoded", raw_bytes_decoded},
        {"total_records", total_records},
        {"sample_count", sample_names.size()},
        {"sample_preview", sample_preview},
        {"chrom_ranges", cr_json},
        {"matched", matched_total},
        {"returned", rows.size()},
        {"truncated", truncated},
        {"header_lines", header_lines},
        {"rows", rows},
    };
}

void bio_query_cli(const fs::path& archive, const halo::json& args, bool as_json, const std::string& password) {
    auto footer = halo::read_footer_metadata(archive);
    auto metadata = metadata_with_manifest_files(archive, std::move(footer.first));
    metadata["_metadata_offset"] = footer.second;
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    std::uint64_t decoded_acc = 0;
    const auto result = bio_query_archive(archive, metadata, files, encryption_context, args, std::nullopt, &decoded_acc);
    if (as_json || args.value("info_only", false)) {
        std::cout << result.dump(2) << "\n";
        return;
    }
    for (const auto& hl : result.at("header_lines")) std::cout << hl.get<std::string>() << "\n";
    for (const auto& row : result.at("rows")) std::cout << row.get<std::string>() << "\n";
    const auto bt = result.value("blocks_total", 0ULL);
    const auto bd = result.value("blocks_decoded", 0ULL);
    const auto rt = result.value("raw_bytes_total", 0ULL);
    const auto rd = result.value("raw_bytes_decoded", 0ULL);
    std::cerr << "# halo bio-query: path=" << result.value("path", std::string())
              << " matched=" << result.value("matched", 0ULL)
              << " returned=" << result.value("returned", 0ULL)
              << " blocks=" << bd << "/" << bt
              << " decoded=" << rd << "/" << rt << " B\n";
}

void serve_mcp(const fs::path& archive, const std::string& password) {
    auto footer = halo::read_footer_metadata(archive);
    auto metadata = metadata_with_manifest_files(archive, std::move(footer.first));
    metadata["_metadata_offset"] = footer.second;
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    // Physical decode units include transitive delta donors (single or multi-donor DAG, any manifest order).
    std::vector<std::set<std::string>> file_units(files.size());
    std::map<std::string, std::set<std::size_t>> unit_files;
    const auto all_chunks = metadata.value("chunks", halo::json::object());
    const auto dag = build_file_dag_plan(files, all_chunks);
    for (const std::size_t index : dag.order) {
        for (const auto& ref : files[index].value("chunks", halo::json::array())) {
            const auto hash = ref.at("hash").get<std::string>();
            file_units[index].insert(hash);
            const auto& chunk = all_chunks.at(hash);
            if (chunk.contains("delta") && chunk["delta"].is_object()) {
                const auto& dm = chunk["delta"];
                auto add_donor_units = [&](std::size_t donor) {
                    if (donor >= files.size() || donor == index) {
                        throw std::runtime_error("invalid delta donor in MCP decode unit");
                    }
                    file_units[index].insert(file_units[donor].begin(), file_units[donor].end());
                };
                if (dm.contains("donors") && dm["donors"].is_array() && !dm["donors"].empty()) {
                    for (const auto& dj : dm["donors"]) {
                        if (!dj.is_number_unsigned()) throw std::runtime_error("invalid delta donor in MCP decode unit");
                        add_donor_units(dj.get<std::size_t>());
                    }
                } else {
                    add_donor_units(dm.value("donor", files.size()));
                }
            }
        }
        for (const auto& hash : file_units[index]) unit_files[hash].insert(index);
    }
    const auto unit_size = [&](const std::string& hash) -> std::uint64_t {
        const auto& chunk = metadata.at("chunks").at(hash);
        const auto solid = chunk.find("solid");
        if (solid != chunk.end() && solid->is_object() && solid->contains("uncompressed_size")) {
            return solid->at("uncompressed_size").get<std::uint64_t>();
        }
        return chunk.at("original_size").get<std::uint64_t>();
    };
    // Detect HLN7 solid chunks carrying the O(1) byte-range directory (6-byte header peek).
    std::set<std::string> hln7_byte_range_chunks;
#ifdef HALO_HAS_DET_CODEC
    for (const auto& [hash, chunk] : metadata.at("chunks").items()) {
        if (chunk.value("codec", kCodecRaw) != kCodecLlmAcDet || chunk.value("encrypted", false)) continue;
        const auto solid_it = chunk.find("solid");
        if (solid_it == chunk.end() || !solid_it->is_object()) continue;
        if (solid_it->value("format", std::string()) != std::string(kSolidLlmDetFormat)) continue;
        if (chunk.value("stored_size", 0ULL) < 6) continue;
        try {
            const auto hdr = read_payload_at(archive, chunk.value("offset", 0ULL), 6);
            if (halo::hdet1::hln7_can_decode_byte_range(hdr)) hln7_byte_range_chunks.insert(hash);
        } catch (...) {
            // Fall back to full solid-group accounting if header cannot be peeked.
        }
    }
#endif
    const auto has_nonempty_str = [](const halo::json& obj, const char* key) {
        const auto it = obj.find(key);
        return it != obj.end() && it->is_string() && !it->get_ref<const std::string&>().empty();
    };
    std::vector<bool> file_hln7_o1(files.size(), false);
    for (std::size_t index = 0; index < files.size(); ++index) {
        const auto& file = files[index];
        const auto refs_it = file.find("chunks");
        if (refs_it == file.end() || !refs_it->is_array() || refs_it->size() != 1) continue;
        const auto& ref = refs_it->front();
        if (!ref.contains("solid_offset") && !ref.contains("solid_size")) continue;
        const auto hash = ref.value("hash", std::string());
        if (!hln7_byte_range_chunks.contains(hash)) continue;
        if (has_nonempty_str(ref, "sha256") || has_nonempty_str(file, "sha256")) file_hln7_o1[index] = true;
    }
    std::vector<halo::json> decode_units;
    decode_units.reserve(files.size());
    for (std::size_t index = 0; index < files.size(); ++index) {
        if (file_hln7_o1[index]) {
            decode_units.push_back({
                {"codec", codec_name(kCodecLlmAcDet)},
                {"unit_raw_bytes", files[index].value("size", 0ULL)},
                {"shared_with_files", 0},
            });
            continue;
        }
        std::uint64_t raw_bytes = 0;
        std::set<std::string> codecs;
        std::set<std::size_t> sharing_files;
        for (const auto& hash : file_units[index]) {
            const auto size = unit_size(hash);
            if (size > UINT64_MAX - raw_bytes) throw std::runtime_error("MCP decode unit size overflow");
            raw_bytes += size;
            codecs.insert(codec_name(metadata.at("chunks").at(hash).value("codec", kCodecRaw)));
            const auto& sharing = unit_files.at(hash);
            sharing_files.insert(sharing.begin(), sharing.end());
        }
        sharing_files.erase(index);
        decode_units.push_back({
            {"codec", codecs.empty() ? "raw" : codecs.size() == 1 ? *codecs.begin() : "mixed"},
            {"unit_raw_bytes", raw_bytes}, {"shared_with_files", sharing_files.size()},
        });
    }
    std::uint64_t bytes_decoded = 0;

    struct DecodeCache {
        std::map<std::size_t, std::vector<std::uint8_t>> files;
        std::map<std::string, std::vector<std::uint8_t>> chunks;
        std::size_t bytes() const {
            std::size_t total = 0;
            for (const auto& [_index, data] : files) total += data.size();
            for (const auto& [_hash, data] : chunks) total += data.size();
            return total;
        }
    } cache;

    halo::mcp::ArchiveBackend backend;
    backend.path = archive;
    backend.metadata = metadata;
    backend.decode_unit = [&](std::size_t index) { return decode_units.at(index); };
    backend.bytes_decoded = [&] { return bytes_decoded; };
    backend.read_file = [&](std::size_t index, std::optional<std::uint64_t> remaining) {
        if (auto cached = cache.files.find(index); cached != cache.files.end()) {
            return std::vector<std::uint8_t>(cached->second.begin(), cached->second.end());
        }
        if (cache.bytes() > kMcpDecodeCacheBytes) {
            cache.files.clear();
            cache.chunks.clear();
        }
        std::vector<std::string> missing;
        std::uint64_t needed = 0;
        for (const auto& hash : file_units.at(index)) {
            if (cache.chunks.contains(hash)) continue;
            missing.push_back(hash);
            needed += file_hln7_o1[index] ? files[index].value("size", 0ULL) : unit_size(hash);
        }
        if (remaining && needed > *remaining) {
            throw std::runtime_error(
                "decode unit size " + std::to_string(decode_units.at(index).at("unit_raw_bytes").get<std::uint64_t>()) +
                " bytes requires " + std::to_string(needed) + " uncached bytes, exceeding remaining session decode budget " +
                std::to_string(*remaining) + " bytes (HALO_MCP_MAX_DECODE_BYTES)");
        }
        const auto account = [&](std::size_t fallback_bytes) {
            std::uint64_t added = 0;
            for (const auto& hash : missing) {
                const auto found = cache.chunks.find(hash);
                if (found != cache.chunks.end()) added += found->second.size();
            }
            if (added == 0 && !missing.empty()) added = fallback_bytes;
            bytes_decoded += added;
        };
        std::set<std::size_t> visiting;
        std::span<const std::uint8_t> bytes;
        try {
            bytes = decode_file_entry_at(archive, metadata, files, index, encryption_context, cache.files, cache.chunks, visiting, 0);
        } catch (...) {
            account(0);  // Successful donors still consumed work if a later unit failed.
            throw;
        }
        account(bytes.size());
        return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
    };
    backend.verify = [&](std::optional<std::uint64_t> remaining) {
        std::uint64_t needed = 0;
        for (const auto& [hash, chunk] : metadata.at("chunks").items()) {
            if (cache.chunks.contains(hash)) continue;
            const auto size = unit_size(hash);
            if (size > UINT64_MAX - needed) throw std::runtime_error("MCP verification decode size overflow");
            needed += size;
        }
        if (remaining && needed > *remaining) {
            throw std::runtime_error(
                "decode unit size " + std::to_string(needed) + " bytes requires " + std::to_string(needed) +
                " uncached bytes, exceeding remaining session decode budget " + std::to_string(*remaining) +
                " bytes (HALO_MCP_MAX_DECODE_BYTES)");
        }
        const auto report = verify_report(archive, password);
        bytes_decoded += needed;
        return report;
    };
    backend.codec_name = codec_name;
    if (archive_has_bio_queryable_files(metadata, files)) {
        backend.bio_query = [&](const halo::json& args, std::optional<std::uint64_t> remaining) {
            return bio_query_archive(archive, metadata, files, encryption_context, args, remaining, &bytes_decoded);
        };
    }
#ifdef HALO_HAS_DET_CODEC
    std::unique_ptr<HsemRuntime> hsem;
    if (HsemRuntime::present(metadata)) {
        hsem = std::make_unique<HsemRuntime>(archive, metadata);
        backend.semantic_search = [&](const std::string& query, std::size_t limit) { return hsem->search(query, limit, nullptr); };
    }
#endif

    // The protocol owns the real stdout; anything else written to fd 1 (codec diagnostics) lands on stderr.
    const int protocol_fd = dup(STDOUT_FILENO);
    if (protocol_fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) throw std::runtime_error("cannot reserve stdout for MCP");
    const auto send = [protocol_fd](const std::string& message) {
        const std::string line = message + "\n";
        std::size_t written = 0;
        while (written < line.size()) {
            const auto result = ::write(protocol_fd, line.data() + written, line.size() - written);
            if (result < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("MCP stdout closed");
            }
            written += static_cast<std::size_t>(result);
        }
    };
    halo::mcp::serve(std::cin, send, backend);
}

void recover_archive(const fs::path& archive, const fs::path& repaired, const std::string& password) {
    if (!repaired.parent_path().empty()) fs::create_directories(repaired.parent_path());
    fs::copy_file(archive, repaired, fs::copy_options::overwrite_existing);
    halo::json errors = halo::json::array();
    halo::json recovered_chunks = halo::json::array();
    halo::json unresolved_groups = halo::json::array();
    try {
        auto [metadata, _offset] = halo::read_footer_metadata(repaired);
        metadata = metadata_with_manifest_files(repaired, metadata);
        const auto encryption_context = encryption_context_from_metadata(metadata, password);
        std::fstream io(repaired, std::ios::binary | std::ios::in | std::ios::out);
        if (!io) throw std::runtime_error("cannot open repair target for writing: " + repaired.string());
        std::size_t group_index = 0;
        for (const auto& group : metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object()).value("groups", halo::json::array())) {
            const std::string scheme = group.value("scheme", std::string());
            if (scheme == "lrc-striped-16-12-6" || scheme == "rs-striped-gf256") {
                const auto& stripes = group.at("stripes");
                const std::size_t k = stripes.size();
                std::vector<std::optional<std::vector<std::uint8_t>>> data_slots(k);
                std::vector<std::size_t> expected_sizes(k, 0);
                std::vector<std::size_t> bad_stripes;
                for (std::size_t i = 0; i < k; ++i) {
                    const auto& sm = stripes.at(i);
                    const auto chunk_hash = sm.at("chunk").get<std::string>();
                    const auto chunk_off = metadata["chunks"].at(chunk_hash).value("offset", 0ULL);
                    const auto slice_off = sm.value("offset", 0ULL);
                    const auto slice_sz = sm.value("size", 0ULL);
                    expected_sizes[i] = static_cast<std::size_t>(slice_sz);
                    const auto payload = read_payload_at(repaired, chunk_off + slice_off, slice_sz);
                    if (sha256_hex(payload) == sm.value("sha256", "")) {
                        data_slots[i] = payload;
                    } else {
                        bad_stripes.push_back(i);
                    }
                }
                auto load_verified_parity = [&](const char* key) -> std::optional<std::vector<std::uint8_t>> {
                    if (!group.contains(key)) return std::nullopt;
                    const auto& meta = group.at(key);
                    auto payload = read_payload_at(repaired, meta.value("offset", 0ULL), meta.value("stored_size", 0ULL));
                    if (sha256_hex(payload) != meta.value("payload_sha256", "")) return std::nullopt;
                    return payload;
                };
                if (scheme == "lrc-striped-16-12-6") {
                    auto p_l0 = load_verified_parity("parity_l0");
                    auto p_l1 = load_verified_parity("parity_l1");
                    auto p_g0 = load_verified_parity("parity_g0");
                    auto p_g1 = load_verified_parity("parity_g1");
                    const bool any_bad_parity = !p_l0 || !p_l1 || !p_g0 || !p_g1;
                    if (!bad_stripes.empty() || any_bad_parity) {
                        bool group_failed = false;
                        if (!bad_stripes.empty()) {
                            try {
                                const auto rec = halo::lrc_recover(data_slots, p_l0, p_l1, p_g0, p_g1, expected_sizes);
                                for (const auto& [idx, payload] : rec.recovered_data) {
                                    const auto& sm = stripes.at(idx);
                                    const auto chunk_hash = sm.at("chunk").get<std::string>();
                                    if (sha256_hex(payload) != sm.value("sha256", "")) {
                                        unresolved_groups.push_back({{"group", group_index}, {"error", chunk_hash + ": recovered striped LRC hash mismatch"}});
                                        group_failed = true;
                                        break;
                                    }
                                    const auto chunk_off = metadata["chunks"].at(chunk_hash).value("offset", 0ULL);
                                    const auto slice_off = sm.value("offset", 0ULL);
                                    io.seekp(static_cast<std::streamoff>(chunk_off + slice_off), std::ios::beg);
                                    io.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                                    data_slots[idx] = payload;
                                    recovered_chunks.push_back(chunk_hash);
                                }
                            } catch (const std::exception& exc) {
                                unresolved_groups.push_back({{"group", group_index}, {"error", exc.what()}});
                                group_failed = true;
                            }
                        }
                        if (!group_failed && any_bad_parity) {
                            std::vector<std::vector<std::uint8_t>> all_data;
                            all_data.reserve(k);
                            for (const auto& slot : data_slots) all_data.push_back(*slot);
                            const auto recomputed = halo::lrc_encode(all_data);
                            auto repair_parity = [&](const char* key, const std::optional<std::vector<std::uint8_t>>& existing, const std::vector<std::uint8_t>& fresh) {
                                if (existing.has_value() || !group.contains(key)) return;
                                const auto& meta = group.at(key);
                                if (sha256_hex(fresh) != meta.value("payload_sha256", "")) return;
                                io.seekp(static_cast<std::streamoff>(meta.value("offset", 0ULL)), std::ios::beg);
                                io.write(reinterpret_cast<const char*>(fresh.data()), static_cast<std::streamsize>(fresh.size()));
                            };
                            repair_parity("parity_l0", p_l0, recomputed.l0);
                            repair_parity("parity_l1", p_l1, recomputed.l1);
                            repair_parity("parity_g0", p_g0, recomputed.g0);
                            repair_parity("parity_g1", p_g1, recomputed.g1);
                        }
                    }
                } else {
                    auto p = load_verified_parity("parity");
                    auto q = load_verified_parity("parity_q");
                    if (!bad_stripes.empty()) {
                        std::size_t width = 0;
                        for (const auto sz : expected_sizes) width = std::max(width, sz);
                        if (bad_stripes.size() == 1u && p.has_value()) {
                            const std::size_t bi = bad_stripes[0];
                            std::vector<std::vector<std::uint8_t>> others = {*p};
                            for (std::size_t i = 0; i < k; ++i) if (i != bi && data_slots[i]) others.push_back(*data_slots[i]);
                            auto rec = halo::xor_padded(others, width);
                            rec.resize(expected_sizes[bi]);
                            const auto& sm = stripes.at(bi);
                            const auto chunk_hash = sm.at("chunk").get<std::string>();
                            if (sha256_hex(rec) == sm.value("sha256", "")) {
                                const auto chunk_off = metadata["chunks"].at(chunk_hash).value("offset", 0ULL);
                                io.seekp(static_cast<std::streamoff>(chunk_off + sm.value("offset", 0ULL)), std::ios::beg);
                                io.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
                                recovered_chunks.push_back(chunk_hash);
                            } else {
                                unresolved_groups.push_back({{"group", group_index}, {"error", "striped RS single-stripe hash mismatch"}});
                            }
                        } else if (bad_stripes.size() == 2u && p.has_value() && q.has_value()) {
                            const std::size_t b0 = bad_stripes[0], b1 = bad_stripes[1];
                            auto p_missing = *p;
                            auto q_missing = *q;
                            for (std::size_t i = 0; i < k; ++i) {
                                if (!data_slots[i]) continue;
                                const auto coeff = static_cast<std::uint8_t>(1u << i);
                                for (std::size_t pos = 0; pos < data_slots[i]->size() && pos < p_missing.size() && pos < q_missing.size(); ++pos) {
                                    p_missing[pos] ^= (*data_slots[i])[pos];
                                    q_missing[pos] ^= halo::gf256_mul(coeff, (*data_slots[i])[pos]);
                                }
                            }
                            const auto [r0, r1] = halo::recover_two(p_missing, q_missing, b0, b1, expected_sizes[b0], expected_sizes[b1]);
                            for (const auto& [bi, rec] : std::array<std::pair<std::size_t, const std::vector<std::uint8_t>&>, 2>{{{b0, r0}, {b1, r1}}}) {
                                const auto& sm = stripes.at(bi);
                                const auto chunk_hash = sm.at("chunk").get<std::string>();
                                if (sha256_hex(rec) == sm.value("sha256", "")) {
                                    const auto chunk_off = metadata["chunks"].at(chunk_hash).value("offset", 0ULL);
                                    io.seekp(static_cast<std::streamoff>(chunk_off + sm.value("offset", 0ULL)), std::ios::beg);
                                    io.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
                                    recovered_chunks.push_back(chunk_hash);
                                } else {
                                    unresolved_groups.push_back({{"group", group_index}, {"error", "striped RS dual-stripe hash mismatch"}});
                                }
                            }
                        } else {
                            unresolved_groups.push_back({{"group", group_index}, {"error", "striped RS unrecoverable"}});
                        }
                    }
                }
                ++group_index;
                continue;
            }
            std::vector<std::string> group_hashes = group.value("chunks", std::vector<std::string>{});
            const bool is_lrc = group.value("scheme", std::string()) == "lrc-16-12-6" || group.contains("parity_l0");
            std::vector<std::string> bad_chunks;
            std::map<std::string, std::vector<std::uint8_t>> good_payloads;
            for (const auto& hash : group_hashes) {
                const auto chunk = metadata["chunks"].at(hash);
                const auto payload = read_payload_at(repaired, chunk.value("offset", 0ULL), chunk.value("stored_size", 0ULL));
                if (sha256_hex(payload) == chunk.value("payload_sha256", "")) {
                    good_payloads[hash] = payload;
                } else {
                    bad_chunks.push_back(hash);
                }
            }

            if (is_lrc) {
                auto load_verified_parity = [&](const char* key) -> std::optional<std::vector<std::uint8_t>> {
                    if (!group.contains(key)) return std::nullopt;
                    const auto& meta = group.at(key);
                    auto payload = read_payload_at(repaired, meta.value("offset", 0ULL), meta.value("stored_size", 0ULL));
                    if (sha256_hex(payload) != meta.value("payload_sha256", "")) return std::nullopt;
                    return payload;
                };
                auto p_l0 = load_verified_parity("parity_l0");
                auto p_l1 = load_verified_parity("parity_l1");
                auto p_g0 = load_verified_parity("parity_g0");
                auto p_g1 = load_verified_parity("parity_g1");
                const bool any_bad_parity = !p_l0.has_value() || !p_l1.has_value() || !p_g0.has_value() || !p_g1.has_value();

                if (bad_chunks.empty() && !any_bad_parity) {
                    ++group_index;
                    continue;
                }

                std::vector<std::optional<std::vector<std::uint8_t>>> data_slots(group_hashes.size());
                std::vector<std::size_t> expected_sizes(group_hashes.size(), 0);
                for (std::size_t i = 0; i < group_hashes.size(); ++i) {
                    const auto& hash = group_hashes[i];
                    expected_sizes[i] = static_cast<std::size_t>(metadata["chunks"].at(hash).value("stored_size", 0ULL));
                    const auto found = good_payloads.find(hash);
                    if (found != good_payloads.end()) data_slots[i] = found->second;
                }

                bool group_failed = false;
                if (!bad_chunks.empty()) {
                    try {
                        const auto rec = halo::lrc_recover(data_slots, p_l0, p_l1, p_g0, p_g1, expected_sizes);
                        for (const auto& [idx, payload] : rec.recovered_data) {
                            const auto& hash = group_hashes[idx];
                            const auto chunk = metadata["chunks"].at(hash);
                            if (sha256_hex(payload) != chunk.value("payload_sha256", "")) {
                                unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", hash + ": recovered LRC payload hash mismatch"}});
                                group_failed = true;
                                break;
                            }
                            io.seekp(static_cast<std::streamoff>(chunk.value("offset", 0ULL)), std::ios::beg);
                            io.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                            data_slots[idx] = payload;
                            recovered_chunks.push_back(hash);
                        }
                    } catch (const std::exception& exc) {
                        unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", exc.what()}});
                        group_failed = true;
                    }
                }

                if (!group_failed && any_bad_parity) {
                    std::vector<std::vector<std::uint8_t>> all_data;
                    all_data.reserve(data_slots.size());
                    for (const auto& slot : data_slots) all_data.push_back(*slot);
                    const auto recomputed = halo::lrc_encode(all_data);
                    auto repair_parity = [&](const char* key, const std::optional<std::vector<std::uint8_t>>& existing, const std::vector<std::uint8_t>& fresh) {
                        if (existing.has_value() || !group.contains(key)) return;
                        const auto& meta = group.at(key);
                        if (sha256_hex(fresh) != meta.value("payload_sha256", "")) {
                            unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", std::string(key) + ": recomputed parity hash mismatch"}});
                            return;
                        }
                        io.seekp(static_cast<std::streamoff>(meta.value("offset", 0ULL)), std::ios::beg);
                        io.write(reinterpret_cast<const char*>(fresh.data()), static_cast<std::streamsize>(fresh.size()));
                    };
                    repair_parity("parity_l0", p_l0, recomputed.l0);
                    repair_parity("parity_l1", p_l1, recomputed.l1);
                    repair_parity("parity_g0", p_g0, recomputed.g0);
                    repair_parity("parity_g1", p_g1, recomputed.g1);
                }

                ++group_index;
                continue;
            }

            if (bad_chunks.empty()) {
                ++group_index;
                continue;
            }
            if (bad_chunks.size() > 2) {
                unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", "too many corrupted chunks for two-symbol parity"}});
                ++group_index;
                continue;
            }
            const auto parity_meta = group.at("parity");
            const auto parity_payload = read_payload_at(repaired, parity_meta.value("offset", 0ULL), parity_meta.value("stored_size", 0ULL));
            if (sha256_hex(parity_payload) != parity_meta.value("payload_sha256", "")) {
                unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", "parity payload hash mismatch"}});
                ++group_index;
                continue;
            }
            std::map<std::string, std::vector<std::uint8_t>> recovered_payloads;
            if (bad_chunks.size() == 1) {
                auto recovered = parity_payload;
                for (const auto& [_, payload] : good_payloads) {
                    for (std::size_t i = 0; i < payload.size() && i < recovered.size(); ++i) recovered[i] ^= payload[i];
                }
                const auto& hash = bad_chunks.front();
                const auto chunk = metadata["chunks"].at(hash);
                recovered.resize(chunk.value("stored_size", 0ULL));
                recovered_payloads[hash] = recovered;
            } else {
                if (!group.contains("parity_q")) {
                    unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", "Q parity missing"}});
                    ++group_index;
                    continue;
                }
                const auto parity_q_meta = group.at("parity_q");
                const auto parity_q_payload = read_payload_at(repaired, parity_q_meta.value("offset", 0ULL), parity_q_meta.value("stored_size", 0ULL));
                if (sha256_hex(parity_q_payload) != parity_q_meta.value("payload_sha256", "")) {
                    unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", "Q parity payload hash mismatch"}});
                    ++group_index;
                    continue;
                }
                auto p_missing = parity_payload;
                auto q_missing = parity_q_payload;
                for (std::size_t group_pos = 0; group_pos < group_hashes.size(); ++group_pos) {
                    const auto& hash = group_hashes[group_pos];
                    const auto found = good_payloads.find(hash);
                    if (found == good_payloads.end()) continue;
                    const auto coefficient = static_cast<std::uint8_t>(1u << group_pos);
                    const auto& payload = found->second;
                    for (std::size_t i = 0; i < payload.size() && i < p_missing.size() && i < q_missing.size(); ++i) {
                        p_missing[i] ^= payload[i];
                        q_missing[i] ^= halo::gf256_mul(coefficient, payload[i]);
                    }
                }
                const auto first_index = static_cast<std::size_t>(std::find(group_hashes.begin(), group_hashes.end(), bad_chunks[0]) - group_hashes.begin());
                const auto second_index = static_cast<std::size_t>(std::find(group_hashes.begin(), group_hashes.end(), bad_chunks[1]) - group_hashes.begin());
                const auto first_chunk = metadata["chunks"].at(bad_chunks[0]);
                const auto second_chunk = metadata["chunks"].at(bad_chunks[1]);
                auto recovered_pair = halo::recover_two(
                    p_missing,
                    q_missing,
                    first_index,
                    second_index,
                    first_chunk.value("stored_size", 0ULL),
                    second_chunk.value("stored_size", 0ULL)
                );
                recovered_payloads[bad_chunks[0]] = recovered_pair.first;
                recovered_payloads[bad_chunks[1]] = recovered_pair.second;
            }

            bool group_failed = false;
            for (const auto& [hash, payload] : recovered_payloads) {
                const auto chunk = metadata["chunks"].at(hash);
                if (sha256_hex(payload) != chunk.value("payload_sha256", "")) {
                    unresolved_groups.push_back({{"group", group_index}, {"bad_chunks", bad_chunks}, {"error", hash + ": recovered payload hash mismatch"}});
                    group_failed = true;
                    break;
                }
                io.seekp(static_cast<std::streamoff>(chunk.value("offset", 0ULL)), std::ios::beg);
                io.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
                recovered_chunks.push_back(hash);
            }
            if (group_failed) {
                ++group_index;
                continue;
            }
            ++group_index;
        }
        io.close();
        for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
            (void)decode_file_entry(repaired, metadata, file, encryption_context);
        }
    } catch (const std::exception& exc) {
        errors.push_back(exc.what());
    }
    std::cout << halo::json({
        {"archive", archive.string()},
        {"repaired_archive", repaired.string()},
        {"recovered_chunks", recovered_chunks},
        {"unresolved_groups", unresolved_groups},
        {"verify", {{"ok", errors.empty()}, {"errors", errors}}},
    }).dump(2) << "\n";
    if (!errors.empty()) std::exit(1);
}

void index_archive(const fs::path& archive, const fs::path& indexed_archive, const std::string& password, bool overwrite) {
    if (fs::weakly_canonical(archive) == fs::weakly_canonical(indexed_archive)) throw std::runtime_error("indexed archive target must be a different archive path");
    if (fs::exists(indexed_archive) && !overwrite) throw std::runtime_error("target exists: " + indexed_archive.string());
    if (!indexed_archive.parent_path().empty()) fs::create_directories(indexed_archive.parent_path());

    auto [metadata, metadata_offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto encryption_context = encryption_context_from_metadata(metadata, password);
    std::map<std::string, std::map<std::string, int>> terms;
    std::map<std::string, std::string> hrr_chunk_vectors;
    std::map<std::string, std::string> hrr_file_bundles;
    std::map<std::string, std::uint32_t> path_doc_ids;
    const auto chunk_order = metadata.value("chunk_order", std::vector<std::string>{});
    std::size_t indexed_files = 0;
    for (const auto& file : metadata.value("manifest", halo::json::object()).value("files", halo::json::array())) {
        const auto path = file.value("path", std::string());
        const auto hash = file.value("sha256", std::string());
        path_doc_ids[path] = static_cast<std::uint32_t>(indexed_files);
        const auto raw = decode_file_entry(archive, metadata, file, encryption_context);
        const auto chunk_refs = file.value("chunks", halo::json::array());
        if (chunk_refs.size() == 1 && chunk_refs.front().value("hash", std::string()) == hash) {
            if (auto vector = halo::hrr_embed_bytes(raw)) hrr_chunk_vectors.emplace(hash, *vector);
            if (auto bundle = halo::hrr_bundle_chunk_refs({hash}, hrr_chunk_vectors)) hrr_file_bundles[path] = *bundle;
        }
        auto counts = halo::path_tokens(path);
        auto body_tokens = halo::tokenize_bytes(raw);
        counts.insert(counts.end(), body_tokens.begin(), body_tokens.end());
        for (const auto& token : counts) terms[token][path] += 1;
        ++indexed_files;
    }

    fs::path temp = indexed_archive;
    temp += ".tmp";
    copy_prefix(archive, temp, metadata_offset);
    std::fstream out(temp, std::ios::binary | std::ios::in | std::ios::out);
    if (!out) throw std::runtime_error("cannot append indexed metadata: " + temp.string());
    out.seekp(0, std::ios::end);
    const auto manifest_files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    bool preserve_hashes = false;
    for (const auto& mf : manifest_files) {
        const auto sha_it = mf.find("sha256");
        if (sha_it != mf.end() && sha_it->is_string() && !sha_it->get_ref<const std::string&>().empty()) {
            preserve_hashes = true;
            break;
        }
    }
    const auto manifest_section = write_binary_section(out, "manifest", "halo-manifest4", halo::encode_manifest4_section(manifest_files, preserve_hashes));
    auto hidx_postings = build_hidx_postings(terms, path_doc_ids);
    const auto profiles = metadata.value("profiles", std::vector<std::string>{});
    const bool dataset_profile = std::find(profiles.begin(), profiles.end(), "dataset") != profiles.end();
    const auto index_budget = enforce_hidx_budget(
        hidx_postings,
        static_cast<std::uint32_t>(indexed_files),
        stored_payload_bytes(metadata.value("chunks", halo::json::object())),
        dataset_profile ? kDatasetIndexPayloadBudgetPercent : kIndexPayloadBudgetPercent,
        dataset_profile ? kDatasetIndexBudgetFloorBytes : kIndexBudgetFloorBytes
    );
    const auto postings_section = write_binary_section(out, "postings", "halo-hidx4", halo::encode_hidx_section(hidx_postings, static_cast<std::uint32_t>(indexed_files)));
    halo::json hrr_section = nullptr;
    const auto hrr_chunks = build_hrr_chunk_entries(hrr_chunk_vectors, chunk_order);
    const auto hrr_files = build_hrr_file_entries(hrr_file_bundles, path_doc_ids);
    if (!hrr_chunks.empty() || !hrr_files.empty()) {
        hrr_section = write_binary_section(out, "hrr", "halo-hrr1", halo::encode_hrr1_section(1024, hrr_chunks, hrr_files));
    }
    metadata["trailing_index"] = hidx_trailing_index_reference(postings_section, hrr_section);
    metadata["index_budget"] = index_budget;
    auto manifest = metadata.value("manifest", halo::json::object());
    manifest.erase("files");
    manifest.erase("solid_files_v2");
    manifest.erase("solid_files_v1");
    manifest["file_count"] = manifest_files.size();
    manifest["files_section"] = manifest_section;
    metadata["manifest"] = manifest;
    auto layout = metadata.value("layout", halo::json::object());
    layout["sectioned_trailer"] = true;
    layout["trailing_index_offset"] = postings_section.value("offset", 0ULL);
    auto sections = layout.value("sections", halo::json::object());
    sections["manifest"] = manifest_section;
    sections["postings"] = postings_section;
    if (!hrr_section.is_null()) sections["hrr"] = hrr_section;
    else sections.erase("hrr");
    sections.erase("trailing_index");
    layout["sections"] = sections;
    metadata["layout"] = layout;
    const auto metadata_start = static_cast<std::uint64_t>(out.tellp());
    auto header = halo::decode_header(read_payload_at(temp, 0, halo::kHaloHeaderSize));
    header.block_map_offset = metadata_start;
    write_header_at_start(out, header);
    out.seekp(static_cast<std::streamoff>(metadata_start), std::ios::beg);
    metadata["layout"]["block_map_offset"] = metadata_start;
    const auto metadata_raw = halo::encode_metadata(metadata);
    out.write(reinterpret_cast<const char*>(metadata_raw.data()), static_cast<std::streamsize>(metadata_raw.size()));
    const auto footer = halo::encode_footer(metadata_raw.size());
    out.write(reinterpret_cast<const char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
    out.close();
    fs::rename(temp, indexed_archive);
    std::cout << halo::json({
        {"archive", archive.string()},
        {"indexed_archive", indexed_archive.string()},
        {"files", indexed_files},
        {"terms", terms.size()},
        {"bytes", fs::file_size(indexed_archive)},
    }).dump(2) << "\n";
}

std::string format_human_bytes(std::uint64_t bytes) {
    char buf[64];
    if (bytes >= 1000ull * 1000ull * 1000ull) {
        std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / 1e9);
    } else if (bytes >= 1000ull * 1000ull) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / 1e6);
    } else if (bytes >= 1000ull) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", static_cast<double>(bytes) / 1e3);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return buf;
}

std::string short_codec_badge(int codec, const std::string& cname, bool is_delta, bool is_dedup) {
    if (is_dedup) return "DEDUP 0B";
    if (codec == kCodecSafetensorsWeight) return "HSN2 root";
    if (codec == kCodecSafetensorsDelta) return "HSN3 Δ";
    if (codec == kCodecGgufWeight) return "HGN2 root";
    if (codec == kCodecGgufDelta) return "HGD2 Δ";
    if (codec == kCodecBioFastqPair) return "HFQ1-PE Δ";
    if (const auto* bd = halo::bio_registry::find_by_id(codec)) return std::string(bd->badge);
    if (codec == kCodecDeltaZstd) return "Δ-zstd";
    if (is_delta) return cname + " Δ";
    return cname;
}

void lineage_archive(const fs::path& archive, bool as_json, const std::string& password) {
    (void)password;
    auto [metadata, _offset] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);
    const auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    const auto chunks = metadata.value("chunks", halo::json::object());

    struct LineageNode {
        std::size_t index = 0;
        std::string path;
        std::string sha256;
        std::string modality;
        std::string codec_name;
        int codec = kCodecRaw;
        std::uint64_t raw_size = 0;
        std::uint64_t stored_size = 0;
        bool is_dedup = false;
        std::optional<std::size_t> dedup_of;
        std::optional<std::size_t> parent;
        std::vector<std::size_t> extra_donors;
        std::vector<std::size_t> children;
    };

    const std::size_t n = files.size();
    std::vector<LineageNode> nodes(n);
    std::map<std::string, std::size_t> first_chunk_owner;
    std::uint64_t total_raw = 0;
    std::uint64_t total_unique_stored = 0;
    std::size_t weight_models = 0;

    for (std::size_t i = 0; i < n; ++i) {
        const auto& f = files.at(i);
        auto& node = nodes[i];
        node.index = i;
        node.path = f.value("path", std::string());
        node.sha256 = f.value("sha256", std::string());
        node.modality = f.value("modality", std::string("binary"));
        node.raw_size = f.value("size", 0ULL);
        total_raw += node.raw_size;

        const auto refs = f.value("chunks", halo::json::array());
        bool all_seen = !refs.empty();
        std::optional<std::size_t> first_owner;
        for (const auto& ref : refs) {
            const auto ch_hash = ref.value("hash", std::string());
            const auto cit = chunks.find(ch_hash);
            if (cit == chunks.end() || !cit->is_object()) continue;
            const auto& chunk = *cit;
            if (node.codec_name.empty()) {
                node.codec = chunk.value("codec", kCodecRaw);
                node.codec_name = chunk.value("codec_name", codec_name(node.codec));
            }
            const auto owner_it = first_chunk_owner.find(ch_hash);
            if (owner_it == first_chunk_owner.end()) {
                first_chunk_owner.emplace(ch_hash, i);
                all_seen = false;
                const std::uint64_t st = chunk.value("stored_size", 0ULL);
                node.stored_size += st;
                total_unique_stored += st;
            } else if (!first_owner) {
                first_owner = owner_it->second;
            }
            if (chunk.contains("delta") && chunk.at("delta").is_object() && !node.parent) {
                const auto& dm = chunk.at("delta");
                if (dm.contains("donor") && dm.at("donor").is_number_unsigned()) {
                    const auto don = dm.at("donor").get<std::size_t>();
                    if (don < n && don != i) node.parent = don;
                }
                if (dm.contains("donors") && dm.at("donors").is_array()) {
                    for (const auto& dj : dm.at("donors")) {
                        if (!dj.is_number_unsigned()) continue;
                        const auto di = dj.get<std::size_t>();
                        if (di < n && di != i && (!node.parent || di != *node.parent)) {
                            node.extra_donors.push_back(di);
                        }
                    }
                }
            }
        }
        if (all_seen && first_owner && *first_owner != i) {
            node.is_dedup = true;
            node.dedup_of = *first_owner;
            node.stored_size = 0;
            node.parent = *first_owner;
            node.extra_donors.clear();
        }
        if (node.modality == "weight" ||
            node.codec == kCodecSafetensorsWeight || node.codec == kCodecSafetensorsDelta ||
            node.codec == kCodecGgufWeight || node.codec == kCodecGgufDelta) {
            ++weight_models;
        }
    }

    std::vector<std::size_t> roots;
    for (std::size_t i = 0; i < n; ++i) {
        if (nodes[i].parent) {
            nodes[*nodes[i].parent].children.push_back(i);
        } else {
            roots.push_back(i);
        }
    }

    const std::uint64_t archive_bytes = fs::file_size(archive);
    const std::int64_t saved_bytes = static_cast<std::int64_t>(total_raw) - static_cast<std::int64_t>(archive_bytes);
    const double saved_pct = (total_raw > 0) ? (100.0 * static_cast<double>(saved_bytes) / static_cast<double>(total_raw)) : 0.0;
    const double ratio = (archive_bytes > 0) ? (static_cast<double>(total_raw) / static_cast<double>(archive_bytes)) : 1.0;

    const auto rec = metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object());
    const bool parity_on = rec.value("enabled", false);
    const std::string parity_label = parity_on
        ? rec.value("scheme", rec.value("kind", std::string("on")))
        : std::string("off");
    const auto enc = metadata.value("encryption", halo::json::object());
    const bool enc_on = enc.value("enabled", false);
    const std::string enc_label = enc_on ? enc.value("algorithm", std::string("AES-256-GCM")) : std::string("off");

    if (as_json) {
        halo::json files_arr = halo::json::array();
        halo::json edges_arr = halo::json::array();
        for (const auto& node : nodes) {
            halo::json fn = {
                {"index", node.index},
                {"path", node.path},
                {"sha256", node.sha256},
                {"modality", node.modality},
                {"codec", node.codec},
                {"codec_name", node.codec_name},
                {"raw_bytes", node.raw_size},
                {"stored_bytes", node.stored_size},
                {"deduplicated", node.is_dedup},
            };
            if (node.dedup_of) fn["dedup_of"] = nodes[*node.dedup_of].path;
            if (node.parent && !node.is_dedup) {
                fn["donor"] = nodes[*node.parent].path;
                fn["donor_index"] = *node.parent;
                halo::json edge = {
                    {"child", node.path},
                    {"child_index", node.index},
                    {"donor", nodes[*node.parent].path},
                    {"donor_index", *node.parent},
                    {"codec", node.codec_name},
                    {"raw_bytes", node.raw_size},
                    {"stored_bytes", node.stored_size},
                };
                if (!node.extra_donors.empty()) {
                    halo::json extras = halo::json::array();
                    for (const std::size_t ei : node.extra_donors) extras.push_back(nodes[ei].path);
                    fn["extra_donors"] = extras;
                    edge["extra_donors"] = std::move(extras);
                }
                edges_arr.push_back(std::move(edge));
            }
            files_arr.push_back(std::move(fn));
        }
        std::cout << halo::json({
            {"archive", archive.string()},
            {"archive_bytes", archive_bytes},
            {"file_count", n},
            {"weight_model_count", weight_models},
            {"total_raw_bytes", total_raw},
            {"total_unique_stored_bytes", total_unique_stored},
            {"saved_bytes", saved_bytes},
            {"saved_pct", saved_pct},
            {"ratio", ratio},
            {"parity", {{"enabled", parity_on}, {"scheme", parity_label}}},
            {"encryption", {{"enabled", enc_on}, {"algorithm", enc_label}}},
            {"files", files_arr},
            {"edges", edges_arr},
        }).dump(2) << "\n";
        return;
    }

    char hdr_buf[256];
    std::snprintf(
        hdr_buf, sizeof(hdr_buf),
        "HALO Vault: %s  (%zu %s | %s -> %s | %+.2f%% | %.2fx | parity: %s | enc: %s)",
        archive.filename().string().c_str(),
        n, (n == 1 ? "file" : "files"),
        format_human_bytes(total_raw).c_str(),
        format_human_bytes(archive_bytes).c_str(),
        -saved_pct,
        ratio,
        parity_label.c_str(),
        enc_label.c_str()
    );
    std::cout << hdr_buf << "\n\n";

    std::function<void(std::size_t, const std::string&, bool, bool)> print_node =
        [&](std::size_t idx, const std::string& prefix, bool is_root, bool is_last) {
            const auto& node = nodes[idx];
            std::string badge = short_codec_badge(node.codec, node.codec_name, node.parent.has_value(), node.is_dedup);
            if (!node.extra_donors.empty()) {
                badge += " +" + std::to_string(node.extra_donors.size()) + " shard";
                if (node.extra_donors.size() > 1u) badge += "s";
            }
            char stats[160];
            if (node.is_dedup && node.dedup_of) {
                std::snprintf(
                    stats, sizeof(stats),
                    "%s -> 0 B  (dedup of %s)",
                    format_human_bytes(node.raw_size).c_str(),
                    nodes[*node.dedup_of].path.c_str()
                );
            } else {
                const double n_saved = (node.raw_size > 0)
                    ? (100.0 * (1.0 - static_cast<double>(node.stored_size) / static_cast<double>(node.raw_size)))
                    : 0.0;
                const double n_ratio = (node.stored_size > 0)
                    ? (static_cast<double>(node.raw_size) / static_cast<double>(node.stored_size))
                    : 1.0;
                std::snprintf(
                    stats, sizeof(stats),
                    "%s -> %s  (%+.1f%%, %.2fx)",
                    format_human_bytes(node.raw_size).c_str(),
                    format_human_bytes(node.stored_size).c_str(),
                    -n_saved,
                    n_ratio
                );
            }
            if (is_root) {
                std::cout << "● " << node.path << "  [" << badge << "]  " << stats << "\n";
            } else {
                std::cout << prefix << (is_last ? "└── " : "├── ")
                          << node.path << "  [" << badge << "]  " << stats << "\n";
            }
            if (!node.extra_donors.empty()) {
                const std::string extra_pfx = is_root ? "  " : (prefix + (is_last ? "    " : "│   "));
                std::cout << extra_pfx << "↳ extra donors: ";
                for (std::size_t k = 0; k < node.extra_donors.size(); ++k) {
                    if (k > 0) std::cout << ", ";
                    std::cout << nodes[node.extra_donors[k]].path;
                }
                std::cout << "\n";
            }
            const std::string child_prefix = is_root ? "" : (prefix + (is_last ? "    " : "│   "));
            for (std::size_t c = 0; c < node.children.size(); ++c) {
                print_node(node.children[c], child_prefix, false, c + 1 == node.children.size());
            }
        };

    for (std::size_t r = 0; r < roots.size(); ++r) {
        print_node(roots[r], "", true, true);
    }

    char foot_buf[256];
    std::snprintf(
        foot_buf, sizeof(foot_buf),
        "\nTotal: %llu B raw -> %llu B vault (%+.2f%%, %s %s)",
        static_cast<unsigned long long>(total_raw),
        static_cast<unsigned long long>(archive_bytes),
        -saved_pct,
        format_human_bytes(static_cast<std::uint64_t>(saved_bytes >= 0 ? saved_bytes : -saved_bytes)).c_str(),
        saved_bytes >= 0 ? "saved" : "overhead"
    );
    std::cout << foot_buf << "\n";
}

void append_archive(
    const fs::path& archive,
    const fs::path& source,
    const std::string& prefix,
    const PackOptions& options,
    std::optional<bool> explicit_parity
) {
    if (!fs::exists(archive)) throw std::runtime_error("archive does not exist: " + archive.string());
    if (!fs::exists(source)) throw std::runtime_error("append source does not exist: " + source.string());

    // 1. Read existing archive header + footer metadata (zero decode of existing payloads yet).
    std::vector<std::uint8_t> raw_header(halo::kHaloHeaderSize);
    {
        std::ifstream in(archive, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open archive: " + archive.string());
        in.read(reinterpret_cast<char*>(raw_header.data()), static_cast<std::streamsize>(raw_header.size()));
        if (in.gcount() != static_cast<std::streamsize>(raw_header.size())) {
            throw std::runtime_error("truncated HALO header: " + archive.string());
        }
    }
    halo::HaloHeader header = halo::decode_header(raw_header);
    auto [metadata, _old_meta_off] = halo::read_footer_metadata(archive);
    metadata = metadata_with_manifest_files(archive, metadata);

    const auto encryption_context = encryption_context_from_metadata(metadata, options.password);
    auto files = metadata.value("manifest", halo::json::object()).value("files", halo::json::array());
    auto directories = metadata.value("manifest", halo::json::object()).value("directories", halo::json::array());
    auto chunks_json = metadata.value("chunks", halo::json::object());
    auto chunk_order_json = metadata.value("chunk_order", halo::json::array());
    std::vector<std::string> chunk_order;
    chunk_order.reserve(chunk_order_json.size());
    for (const auto& h : chunk_order_json) chunk_order.push_back(h.get<std::string>());

    // Validate password up front on encrypted archives with existing chunks.
    if (encryption_context.enabled && !chunk_order.empty()) {
        const auto& first_hash = chunk_order.front();
        if (chunks_json.contains(first_hash)) {
            (void)read_stored_chunk(archive, chunks_json.at(first_hash), first_hash, encryption_context);
        }
    }

    const std::size_t old_file_count = files.size();
    const std::uint64_t old_archive_bytes = fs::file_size(archive);
    std::set<std::string> existing_paths;
    for (const auto& f : files) existing_paths.insert(f.value("path", std::string()));
    std::set<std::string> existing_dirs;
    for (const auto& d : directories) existing_dirs.insert(d.value("path", std::string()));

    // 2. Collect new input entries and validate non-collision with existing archive paths.
    auto new_entries = collect_entries(source, archive);
    auto new_dirs = collect_directories(source);
    std::string norm_prefix = prefix;
    while (!norm_prefix.empty() && norm_prefix.front() == '/') norm_prefix.erase(norm_prefix.begin());
    while (!norm_prefix.empty() && norm_prefix.back() == '/') norm_prefix.pop_back();
    if (!norm_prefix.empty()) {
        norm_prefix = validate_archive_path(norm_prefix);
        if (existing_dirs.insert(norm_prefix).second) {
            directories.push_back({{"path", norm_prefix}});
        }
        for (auto& e : new_entries) e.archive_path = validate_archive_path(norm_prefix + "/" + e.archive_path);
        for (auto& d : new_dirs) {
            const auto dp = validate_archive_path(norm_prefix + "/" + d.value("path", std::string()));
            d["path"] = dp;
        }
    }
    for (const auto& e : new_entries) {
        if (existing_paths.count(e.archive_path) != 0) {
            throw std::runtime_error("archive already contains path: " + e.archive_path);
        }
    }
    for (const auto& d : new_dirs) {
        const auto dp = d.value("path", std::string());
        if (!dp.empty() && existing_dirs.insert(dp).second) directories.push_back(d);
    }

    // 3. Load new entries (using Wave 16 zero-copy mmap for >= 8 MiB weight files).
    PackOptions eff = options;
    eff.enable_delta = true;
    eff.enable_solid = false;
    eff.enable_index = false;
    eff.enable_context = false;
    auto prepared = load_pack_entries_parallel(new_entries, eff);

    // Helper: compute existing delta depth of an archive file index.
    auto existing_depth_of = [&](std::size_t idx) -> std::size_t {
        std::size_t depth = 0;
        std::size_t cur = idx;
        std::set<std::size_t> seen;
        while (cur < old_file_count && seen.insert(cur).second) {
            const auto refs = files.at(cur).value("chunks", halo::json::array());
            if (refs.size() != 1u) break;
            const auto ch_hash = refs.at(0).value("hash", std::string());
            if (!chunks_json.contains(ch_hash)) break;
            const auto& chunk = chunks_json.at(ch_hash);
            if (!chunk.contains("delta") || !chunk.at("delta").is_object()) break;
            const auto& dm = chunk.at("delta");
            if (!dm.contains("donor") || !dm.at("donor").is_number_unsigned()) break;
            cur = dm.at("donor").get<std::size_t>();
            ++depth;
        }
        return depth;
    };

    // 4. Incremental weight delta discovery against existing vault models + new siblings!
    std::map<std::size_t, std::vector<std::uint8_t>> existing_file_cache;
    std::map<std::string, std::vector<std::uint8_t>> decoded_chunk_cache;
    std::size_t delta_edges_added = 0;

    // 4a. Safetensors incremental HSN3 (single + cross-shard multi-donor).
    {
        struct StNode {
            bool is_existing = false;
            std::size_t archive_file_idx = 0; // final file index in combined vault
            std::size_t new_idx = 0;          // index into `prepared` when !is_existing
            halo_native_safetensors::LineageSample sample;
            std::size_t depth = 0;
            bool mostly_f32 = false;
        };
        std::vector<StNode> nodes;
        std::vector<std::size_t> new_st_node_indices;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            if (entry_raw_size(prepared[i]) < 256u) continue;
            if (chunks_json.contains(prepared[i].hash)) continue; // exact dedup already in vault!
            halo_native_safetensors::LineageSample s;
            if (!halo_native_safetensors::try_sample_lineage(entry_bytes(prepared[i]), s)) continue;
            std::uint64_t f32_b = 0;
            for (const auto& t : s.tensors) if (t.dtype == "F32") f32_b += t.nbytes;
            StNode nd;
            nd.is_existing = false;
            nd.archive_file_idx = old_file_count + i;
            nd.new_idx = i;
            nd.sample = std::move(s);
            nd.mostly_f32 = (f32_b * 2u >= nd.sample.total_tensor_bytes);
            new_st_node_indices.push_back(nodes.size());
            nodes.push_back(std::move(nd));
        }

        if (!new_st_node_indices.empty()) {
            // Decode ONLY existing safetensors models in the vault so we can sample lineage & use as donors.
            for (std::size_t fi = 0; fi < old_file_count; ++fi) {
                const auto refs = files.at(fi).value("chunks", halo::json::array());
                if (refs.size() != 1u) continue;
                const auto ch_hash = refs.at(0).value("hash", std::string());
                if (!chunks_json.contains(ch_hash)) continue;
                const int c = chunks_json.at(ch_hash).value("codec", kCodecRaw);
                if (c != kCodecSafetensorsWeight && c != kCodecSafetensorsDelta) continue;
                std::set<std::size_t> visiting;
                const auto sp = decode_file_entry_at(archive, metadata, files, fi, encryption_context, existing_file_cache, decoded_chunk_cache, visiting, 0);
                halo_native_safetensors::LineageSample s;
                if (!halo_native_safetensors::try_sample_lineage(sp, s)) continue;
                std::uint64_t f32_b = 0;
                for (const auto& t : s.tensors) if (t.dtype == "F32") f32_b += t.nbytes;
                StNode nd;
                nd.is_existing = true;
                nd.archive_file_idx = fi;
                nd.sample = std::move(s);
                nd.depth = existing_depth_of(fi);
                nd.mostly_f32 = (f32_b * 2u >= nd.sample.total_tensor_bytes);
                nodes.push_back(std::move(nd));
            }

            if (nodes.size() >= 2u && eff.delta_depth > 0u) {
                const std::size_t n = nodes.size();
                std::vector<std::uint64_t> edge_mbit(n * n, 8000u);
                for (std::size_t tgt = 0; tgt < n; ++tgt) {
                    if (nodes[tgt].is_existing) continue;
                    for (std::size_t don = 0; don < n; ++don) {
                        if (tgt == don) continue;
                        edge_mbit[tgt * n + don] = halo_native_safetensors::estimate_delta_mbit_per_byte(nodes[tgt].sample, nodes[don].sample);
                    }
                }
                std::vector<bool> visited(n, false);
                std::vector<std::optional<std::size_t>> parent_node(n, std::nullopt);
                std::vector<std::size_t> node_depth(n, 0);
                std::size_t visited_count = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (nodes[i].is_existing) {
                        visited[i] = true;
                        node_depth[i] = nodes[i].depth;
                        ++visited_count;
                    }
                }
                while (visited_count < n) {
                    std::size_t best_tgt = n;
                    std::size_t best_don = n;
                    std::uint64_t best_saving = 0;
                    for (std::size_t don = 0; don < n; ++don) {
                        if (!visited[don] || node_depth[don] >= eff.delta_depth) continue;
                        for (std::size_t tgt = 0; tgt < n; ++tgt) {
                            if (visited[tgt]) continue;
                            const std::uint64_t cost = edge_mbit[tgt * n + don];
                            const std::uint64_t standalone = nodes[tgt].mostly_f32 ? 6700u : 5350u;
                            if (cost + 350u >= standalone) continue;
                            const std::uint64_t saving = (standalone - cost) * (nodes[tgt].sample.total_tensor_bytes / 1024u + 1u);
                            if (saving > best_saving) {
                                best_saving = saving;
                                best_tgt = tgt;
                                best_don = don;
                            }
                        }
                    }
                    if (best_tgt < n) {
                        visited[best_tgt] = true;
                        parent_node[best_tgt] = best_don;
                        node_depth[best_tgt] = node_depth[best_don] + 1u;
                        ++visited_count;
                        continue;
                    }
                    std::size_t root = n;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (visited[i]) continue;
                        if (root == n ||
                            (nodes[i].mostly_f32 != nodes[root].mostly_f32 && !nodes[i].mostly_f32) ||
                            (nodes[i].mostly_f32 == nodes[root].mostly_f32 &&
                             nodes[i].sample.total_tensor_bytes < nodes[root].sample.total_tensor_bytes)) {
                            root = i;
                        }
                    }
                    visited[root] = true;
                    node_depth[root] = 0;
                    ++visited_count;
                }

                // Multi-shard donor expansion for new nodes (pulling from existing vault shards or earlier new nodes).
                auto canon_tensor_name = [](std::string_view name) -> std::string_view {
                    if (name.starts_with("model.language_model.")) return name.substr(21u);
                    if (name.starts_with("language_model.model.")) return name.substr(21u);
                    if (name.starts_with("language_model.")) return name.substr(15u);
                    if (name.starts_with("model.")) return name.substr(6u);
                    return name;
                };
                std::vector<std::set<std::string_view>> node_tensor_names(n);
                for (std::size_t i = 0; i < n; ++i) {
                    for (const auto& t : nodes[i].sample.tensors) node_tensor_names[i].insert(canon_tensor_name(t.name));
                }
                std::vector<std::size_t> topo_rank(n, 0);
                {
                    std::vector<std::size_t> ord(n);
                    for (std::size_t i = 0; i < n; ++i) ord[i] = i;
                    std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
                        if (nodes[a].is_existing != nodes[b].is_existing) return nodes[a].is_existing;
                        if (node_depth[a] != node_depth[b]) return node_depth[a] < node_depth[b];
                        return a < b;
                    });
                    for (std::size_t r = 0; r < n; ++r) topo_rank[ord[r]] = r;
                }

                auto span_for_node = [&](std::size_t node_idx) -> std::span<const std::uint8_t> {
                    if (!nodes[node_idx].is_existing) return entry_bytes(prepared[nodes[node_idx].new_idx]);
                    std::set<std::size_t> visiting;
                    return decode_file_entry_at(
                        archive, metadata, files, nodes[node_idx].archive_file_idx,
                        encryption_context, existing_file_cache, decoded_chunk_cache, visiting, 0
                    );
                };

                for (const std::size_t i : new_st_node_indices) {
                    std::vector<std::size_t> donor_nodes;
                    std::set<std::string_view> covered;
                    if (parent_node[i]) {
                        donor_nodes.push_back(*parent_node[i]);
                        for (const auto& t : nodes[i].sample.tensors) {
                            const auto cn = canon_tensor_name(t.name);
                            if (node_tensor_names[*parent_node[i]].count(cn) != 0u) covered.insert(cn);
                        }
                    }
                    if (covered.size() < node_tensor_names[i].size()) {
                        while (donor_nodes.size() < 16u && covered.size() < node_tensor_names[i].size()) {
                            std::size_t best_d = n;
                            std::uint64_t best_score = 0;
                            for (std::size_t d = 0; d < n; ++d) {
                                if (d == i || topo_rank[d] >= topo_rank[i]) continue;
                                if (node_depth[d] >= eff.delta_depth) continue;
                                if (std::find(donor_nodes.begin(), donor_nodes.end(), d) != donor_nodes.end()) continue;
                                std::size_t gain = 0;
                                for (const auto& t : nodes[i].sample.tensors) {
                                    const auto cn = canon_tensor_name(t.name);
                                    if (covered.count(cn) == 0u && node_tensor_names[d].count(cn) != 0u) ++gain;
                                }
                                if (gain == 0u) continue;
                                const std::uint64_t closeness = 8001u - std::min<std::uint64_t>(edge_mbit[i * n + d], 8000u);
                                const std::uint64_t score = static_cast<std::uint64_t>(gain) * closeness;
                                if (score > best_score) { best_score = score; best_d = d; }
                            }
                            if (best_d == n || best_score == 0u) break;
                            donor_nodes.push_back(best_d);
                            for (const auto& t : nodes[i].sample.tensors) {
                                const auto cn = canon_tensor_name(t.name);
                                if (node_tensor_names[best_d].count(cn) != 0u) covered.insert(cn);
                            }
                        }
                    }
                    if (donor_nodes.empty()) continue;
                    if (!parent_node[i] && covered.size() * 4u < node_tensor_names[i].size()) continue;

                    auto& target = prepared[nodes[i].new_idx];
                    std::vector<std::span<const std::uint8_t>> donor_spans;
                    std::vector<std::size_t> donor_archive_indices;
                    donor_spans.reserve(donor_nodes.size());
                    donor_archive_indices.reserve(donor_nodes.size());
                    for (const std::size_t dn : donor_nodes) {
                        donor_spans.push_back(span_for_node(dn));
                        donor_archive_indices.push_back(nodes[dn].archive_file_idx);
                    }
                    auto delta_payload = halo_native_safetensors::encode_delta_payload_multi(entry_bytes(target), donor_spans);
                    auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, delta_payload, target.hash);
                    if (stored_payload.size() >= entry_raw_size(target)) continue;
                    PreparedChunkPart part;
                    if (target.mapped_file) part.mapped_weight = target.mapped_file;
                    else part.raw = target.raw;
                    part.hash = target.hash;
                    part.codec = kCodecSafetensorsDelta;
                    part.delta_donor_index = donor_archive_indices.front();
                    if (donor_archive_indices.size() > 1u) part.delta_donor_indices = std::move(donor_archive_indices);
                    part.stored_payload = std::move(stored_payload);
                    part.payload_sha256 = sha256_hex(part.stored_payload);
                    part.chunk_encryption = std::move(chunk_encryption);
                    target.chunks = {std::move(part)};
                    if (target.mapped_file) target.mapped_file->drop_pages();
                    ++delta_edges_added;
                }
            }
        }
    }

    // 4b. GGUF incremental HGD2 against existing vault GGUF models + new siblings!
    {
        struct GgNode {
            bool is_existing = false;
            std::size_t archive_file_idx = 0;
            std::size_t new_idx = 0;
            halo_native_gguf::LineageSample sample;
            std::size_t depth = 0;
        };
        std::vector<GgNode> nodes;
        std::vector<std::size_t> new_gg_node_indices;
        for (std::size_t i = 0; i < prepared.size(); ++i) {
            if (!prepared[i].chunks.empty() && !prepared[i].chunks.front().stored_payload.empty()) continue;
            if (entry_raw_size(prepared[i]) < 256u) continue;
            if (chunks_json.contains(prepared[i].hash)) continue;
            halo_native_gguf::LineageSample s;
            if (!halo_native_gguf::try_sample_lineage(entry_bytes(prepared[i]), s)) continue;
            GgNode nd;
            nd.is_existing = false;
            nd.archive_file_idx = old_file_count + i;
            nd.new_idx = i;
            nd.sample = std::move(s);
            new_gg_node_indices.push_back(nodes.size());
            nodes.push_back(std::move(nd));
        }

        if (!new_gg_node_indices.empty()) {
            for (std::size_t fi = 0; fi < old_file_count; ++fi) {
                const auto refs = files.at(fi).value("chunks", halo::json::array());
                if (refs.size() != 1u) continue;
                const auto ch_hash = refs.at(0).value("hash", std::string());
                if (!chunks_json.contains(ch_hash)) continue;
                const int c = chunks_json.at(ch_hash).value("codec", kCodecRaw);
                if (c != kCodecGgufWeight && c != kCodecGgufDelta) continue;
                std::set<std::size_t> visiting;
                const auto sp = decode_file_entry_at(archive, metadata, files, fi, encryption_context, existing_file_cache, decoded_chunk_cache, visiting, 0);
                halo_native_gguf::LineageSample s;
                if (!halo_native_gguf::try_sample_lineage(sp, s)) continue;
                GgNode nd;
                nd.is_existing = true;
                nd.archive_file_idx = fi;
                nd.sample = std::move(s);
                nd.depth = existing_depth_of(fi);
                nodes.push_back(std::move(nd));
            }

            if (nodes.size() >= 2u && eff.delta_depth > 0u) {
                const std::size_t n = nodes.size();
                std::vector<std::uint64_t> edge_mbit(n * n, 8000u);
                for (std::size_t tgt = 0; tgt < n; ++tgt) {
                    if (nodes[tgt].is_existing) continue;
                    for (std::size_t don = 0; don < n; ++don) {
                        if (tgt == don) continue;
                        edge_mbit[tgt * n + don] = halo_native_gguf::estimate_delta_mbit_per_byte(nodes[tgt].sample, nodes[don].sample);
                    }
                }
                std::vector<bool> visited(n, false);
                std::vector<std::optional<std::size_t>> parent_node(n, std::nullopt);
                std::vector<std::size_t> node_depth(n, 0);
                std::size_t visited_count = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (nodes[i].is_existing) {
                        visited[i] = true;
                        node_depth[i] = nodes[i].depth;
                        ++visited_count;
                    }
                }
                while (visited_count < n) {
                    std::size_t best_tgt = n;
                    std::size_t best_don = n;
                    std::uint64_t best_saving = 0;
                    for (std::size_t don = 0; don < n; ++don) {
                        if (!visited[don] || node_depth[don] >= eff.delta_depth) continue;
                        for (std::size_t tgt = 0; tgt < n; ++tgt) {
                            if (visited[tgt]) continue;
                            const std::uint64_t cost = edge_mbit[tgt * n + don];
                            if (cost + 400u >= 7600u) continue;
                            const std::uint64_t saving = (7600u - cost) * (nodes[tgt].sample.total_tensor_bytes / 1024u + 1u);
                            if (saving > best_saving) {
                                best_saving = saving;
                                best_tgt = tgt;
                                best_don = don;
                            }
                        }
                    }
                    if (best_tgt < n) {
                        visited[best_tgt] = true;
                        parent_node[best_tgt] = best_don;
                        node_depth[best_tgt] = node_depth[best_don] + 1u;
                        ++visited_count;
                        continue;
                    }
                    std::size_t root = n;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (visited[i]) continue;
                        if (root == n || nodes[i].sample.total_tensor_bytes < nodes[root].sample.total_tensor_bytes) root = i;
                    }
                    visited[root] = true;
                    node_depth[root] = 0;
                    ++visited_count;
                }

                for (const std::size_t i : new_gg_node_indices) {
                    if (!parent_node[i]) continue;
                    const std::size_t dn = *parent_node[i];
                    std::span<const std::uint8_t> donor_span;
                    if (!nodes[dn].is_existing) {
                        donor_span = entry_bytes(prepared[nodes[dn].new_idx]);
                    } else {
                        std::set<std::size_t> visiting;
                        donor_span = decode_file_entry_at(
                            archive, metadata, files, nodes[dn].archive_file_idx,
                            encryption_context, existing_file_cache, decoded_chunk_cache, visiting, 0
                        );
                    }
                    auto& target = prepared[nodes[i].new_idx];
                    auto delta_payload = halo_native_gguf::encode_delta_payload(entry_bytes(target), donor_span);
                    auto [stored_payload, chunk_encryption] = encrypt_stored_payload(encryption_context, delta_payload, target.hash);
                    if (stored_payload.size() >= entry_raw_size(target)) continue;
                    PreparedChunkPart part;
                    if (target.mapped_file) part.mapped_weight = target.mapped_file;
                    else part.raw = target.raw;
                    part.hash = target.hash;
                    part.codec = kCodecGgufDelta;
                    part.delta_donor_index = nodes[dn].archive_file_idx;
                    part.stored_payload = std::move(stored_payload);
                    part.payload_sha256 = sha256_hex(part.stored_payload);
                    part.chunk_encryption = std::move(chunk_encryption);
                    target.chunks = {std::move(part)};
                    if (target.mapped_file) target.mapped_file->drop_pages();
                    ++delta_edges_added;
                }
            }
        }
    }

    // Release decoded existing donor cache before encoding standalone entries & writing!
    existing_file_cache.clear();
    decoded_chunk_cache.clear();

    // 5. Encode any remaining new entries not already encoded via delta or deduplicated against existing chunks.
    {
        std::set<std::string> seen;
        for (const auto& [h, _] : chunks_json.items()) seen.insert(h);
        std::vector<std::pair<std::size_t, std::size_t>> unique_indices;
        for (std::size_t ei = 0; ei < prepared.size(); ++ei) {
            for (std::size_t ci = 0; ci < prepared[ei].chunks.size(); ++ci) {
                auto& part = prepared[ei].chunks[ci];
                if (!part.stored_payload.empty()) continue;
                if (seen.insert(part.hash).second) unique_indices.push_back({ei, ci});
            }
        }
        for (const auto& [ei, ci] : unique_indices) {
            encode_prepared_chunk(prepared[ei].chunks[ci], eff, encryption_context);
            if (prepared[ei].mapped_file) prepared[ei].mapped_file->drop_pages();
        }
    }

    // 6. Compute exact end of existing chunk payload store, then stream-copy [0, existing_payload_end) verbatim!
    std::uint64_t existing_payload_end = halo::kHaloHeaderSize;
    for (const auto& [h, c] : chunks_json.items()) {
        (void)h;
        const std::uint64_t end = c.value("offset", 0ULL) + c.value("stored_size", 0ULL);
        if (end > existing_payload_end) existing_payload_end = end;
    }

    fs::path temp = archive;
    temp += ".append.tmp";
    struct AppendTempGuard {
        fs::path p;
        bool active = true;
        ~AppendTempGuard() {
            if (active) {
                std::error_code ec;
                fs::remove(p, ec);
            }
        }
    } temp_guard{temp};
    std::fstream out(temp, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open append temp output: " + temp.string());
    {
        std::ifstream src_in(archive, std::ios::binary);
        if (!src_in) throw std::runtime_error("cannot reopen archive for copy: " + archive.string());
        std::vector<char> copy_buf(4u * 1024u * 1024u);
        std::uint64_t remaining = existing_payload_end;
        while (remaining > 0) {
            const auto want = static_cast<std::streamsize>(std::min<std::uint64_t>(remaining, copy_buf.size()));
            src_in.read(copy_buf.data(), want);
            const auto got = src_in.gcount();
            if (got != want) throw std::runtime_error("short read copying existing archive chunks");
            out.write(copy_buf.data(), got);
            remaining -= static_cast<std::uint64_t>(got);
        }
    }

    // 7. Append ONLY new unique chunks + new file manifest rows!
    const bool parity_enabled = explicit_parity.has_value()
        ? *explicit_parity
        : metadata.value("integrity", halo::json::object()).value("recovery", halo::json::object()).value("enabled", false);

    std::map<std::string, std::vector<std::uint8_t>> new_encoded_payloads;
    std::size_t added_chunks = 0;
    for (auto& pe : prepared) {
        halo::json chunk_refs = halo::json::array();
        int first_codec = kCodecRaw;
        bool has_first = false;
        for (auto& part : pe.chunks) {
            if (!has_first) {
                if (chunks_json.contains(part.hash)) {
                    first_codec = chunks_json.at(part.hash).value("codec", kCodecRaw);
                } else {
                    first_codec = part.codec;
                }
                has_first = true;
            }
            if (!chunks_json.contains(part.hash)) {
                const auto offset = static_cast<std::uint64_t>(out.tellp());
                const std::size_t stored_sz = part.stored_payload.size();
                if (stored_sz > 0) {
                    out.write(reinterpret_cast<const char*>(part.stored_payload.data()), static_cast<std::streamsize>(stored_sz));
                }
                halo::json delta_meta = nullptr;
                if (part.delta_donor_index) {
                    delta_meta = {
                        {"codec", codec_name(part.codec)},
                        {"donor", *part.delta_donor_index},
                        {"raw_size", chunk_raw_size(part)},
                        {"stored_size", stored_sz},
                    };
                    if (part.delta_donor_indices.size() > 1u) {
                        halo::json darr = halo::json::array();
                        for (const std::size_t di : part.delta_donor_indices) darr.push_back(di);
                        delta_meta["donors"] = std::move(darr);
                    }
                }
                const bool is_w = (part.codec == kCodecGgufWeight || part.codec == kCodecSafetensorsWeight ||
                                   part.codec == kCodecSafetensorsDelta || part.codec == kCodecGgufDelta);
                halo::json rec = {
                    {"hash", part.hash},
                    {"offset", offset},
                    {"stored_size", stored_sz},
                    {"original_size", chunk_raw_size(part)},
                    {"codec", part.codec},
                    {"codec_name", codec_name(part.codec)},
                    {"fidelity", "L4"},
                    {"modality", halo::bio_registry::is_bio_codec(part.codec) ? "genomics" : (is_w ? "weight" : "binary")},
                    {"encrypted", encryption_context.enabled},
                    {"encryption", part.chunk_encryption},
                    {"payload_sha256", part.payload_sha256},
                    {"solid", nullptr},
                };
                if (!delta_meta.is_null()) rec["delta"] = std::move(delta_meta);
                chunks_json[part.hash] = std::move(rec);
                chunk_order.push_back(part.hash);
                ++added_chunks;
                if (parity_enabled) new_encoded_payloads[part.hash] = std::move(part.stored_payload);
                else {
                    part.stored_payload.clear();
                    part.stored_payload.shrink_to_fit();
                }
            } else {
                part.stored_payload.clear();
                part.stored_payload.shrink_to_fit();
            }
            halo::json ref = {{"hash", part.hash}, {"size", chunk_raw_size(part)}};
            if (part.delta_donor_index) ref["donor"] = *part.delta_donor_index;
            chunk_refs.push_back(std::move(ref));
        }
        const bool is_image = !pe.ladder.is_null();
        const bool is_w = (first_codec == kCodecGgufWeight || first_codec == kCodecSafetensorsWeight ||
                           first_codec == kCodecSafetensorsDelta || first_codec == kCodecGgufDelta);
        const halo::json modality = is_image ? halo::json("image") : (halo::bio_registry::is_bio_codec(first_codec) ? halo::json("genomics") : (is_w ? halo::json("weight") : halo::json("binary")));
        files.push_back(file_record(pe.entry, entry_raw_size(pe), pe.hash, chunk_refs, "native-" + codec_name(first_codec), modality, pe.ladder));
    }

    // 8. Rebuild recovery parity over all chunks if enabled (reading existing stored payloads verbatim, zero decode!).
    halo::json recovery_index = disabled_recovery_index();
    if (parity_enabled) {
        std::map<std::string, std::vector<std::uint8_t>> all_encoded;
        for (const auto& h : chunk_order) {
            auto it = new_encoded_payloads.find(h);
            if (it != new_encoded_payloads.end()) {
                all_encoded.emplace(h, std::move(it->second));
            } else {
                const auto& c = chunks_json.at(h);
                all_encoded.emplace(h, read_payload_at(archive, c.value("offset", 0ULL), c.value("stored_size", 0ULL)));
            }
        }
        recovery_index = write_recovery_groups(out, chunk_order, all_encoded);
    }

    // 9. Update header + metadata + Merkle root + lineage summary and atomically swap!
    const auto metadata_start = static_cast<std::uint64_t>(out.tellp());
    header.block_map_offset = metadata_start;
    write_header_at_start(out, header);
    out.seekp(static_cast<std::streamoff>(metadata_start), std::ios::beg);

    const auto root = merkle_root(chunk_order);
    metadata["chunks"] = chunks_json;
    metadata["chunk_order"] = chunk_order;
    auto manifest = metadata.value("manifest", halo::json::object());
    manifest.erase("solid_files_v2");
    manifest.erase("solid_files_v1");
    manifest.erase("files_section");
    manifest["directories"] = directories;
    manifest["files"] = files;
    metadata["manifest"] = manifest;

    auto layout = metadata.value("layout", halo::json::object());
    layout["block_map_offset"] = metadata_start;
    layout["trailing_index_offset"] = metadata_start;
    layout["sections"] = halo::json::object();
    metadata["layout"] = layout;
    metadata["trailing_index"] = disabled_trailing_index();
    metadata["cross_modal_context"] = {{"enabled", false}};
    metadata["contract"] = halo::exact_archive_contract(static_cast<int>(files.size()), static_cast<int>(chunk_order.size()), root, false);
    metadata["integrity"] = {
        {"hash", "sha256"},
        {"merkle_root", root},
        {"logical_root", logical_root(files, directories)},
        {"recovery", recovery_index},
        {"payload", "per-chunk-payload-sha256"},
    };

    // Refresh checkpoint_profile lineage edges if checkpoint profile is active or weight deltas exist.
    halo::json all_lineage = halo::json::array();
    std::string last_wdelta;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto refs = files.at(i).value("chunks", halo::json::array());
        if (refs.size() != 1u) continue;
        const auto ch_hash = refs.at(0).value("hash", std::string());
        if (!chunks_json.contains(ch_hash)) continue;
        const auto& c = chunks_json.at(ch_hash);
        const int cid = c.value("codec", kCodecRaw);
        if ((cid == kCodecSafetensorsDelta || cid == kCodecGgufDelta) && c.contains("delta") && c.at("delta").is_object()) {
            const auto& dm = c.at("delta");
            const auto don = dm.value("donor", files.size());
            if (don < files.size()) {
                last_wdelta = codec_name(cid);
                halo::json edge = {
                    {"codec", last_wdelta},
                    {"child", files.at(i).value("path", std::string())},
                    {"donor", files.at(don).value("path", std::string())},
                    {"raw_bytes", c.value("original_size", 0ULL)},
                    {"stored_bytes", c.value("stored_size", 0ULL)},
                };
                if (dm.contains("donors") && dm.at("donors").is_array()) {
                    halo::json dpaths = halo::json::array();
                    for (const auto& dj : dm.at("donors")) {
                        const auto di = dj.get<std::size_t>();
                        if (di < files.size()) dpaths.push_back(files.at(di).value("path", std::string()));
                    }
                    edge["donors"] = std::move(dpaths);
                }
                all_lineage.push_back(std::move(edge));
            }
        }
    }
    if (!all_lineage.empty()) {
        const auto prev_depth_cap = metadata.value("delta", halo::json::object()).value("depth_cap", 0ULL);
        const auto merged_depth_cap = std::max<std::uint64_t>(prev_depth_cap, static_cast<std::uint64_t>(eff.delta_depth));
        metadata["delta"] = {
            {"enabled", true},
            {"codec", last_wdelta},
            {"tau", eff.delta_tau},
            {"depth_cap", merged_depth_cap},
            {"min_raw_bytes", kDeltaMinRawBytes},
        };
        auto cp = metadata.value("checkpoint_profile", halo::json::object());
        if (cp.value("enabled", false)) {
            cp["lineage"] = all_lineage;
            metadata["checkpoint_profile"] = cp;
        }
    }

    const auto metadata_raw = halo::encode_metadata(metadata);
    out.write(reinterpret_cast<const char*>(metadata_raw.data()), static_cast<std::streamsize>(metadata_raw.size()));
    const auto footer = halo::encode_footer(metadata_raw.size());
    out.write(reinterpret_cast<const char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
    out.close();
    fs::rename(temp, archive);
    temp_guard.active = false;

    const std::uint64_t new_archive_bytes = fs::file_size(archive);
    const std::int64_t delta_bytes = static_cast<std::int64_t>(new_archive_bytes) - static_cast<std::int64_t>(old_archive_bytes);
    std::cout << "appended archive=" << archive
              << " added_files=" << prepared.size()
              << " added_chunks=" << added_chunks
              << " delta_edges=" << delta_edges_added
              << " total_files=" << files.size()
              << " bytes=" << new_archive_bytes
              << " (" << (delta_bytes >= 0 ? "+" : "") << delta_bytes << " B)\n";
}

void usage() {
    std::cerr << "usage:\n"
              << "  halo_archive_cli pack SOURCE OUT.halo [--profile hot|agent|archival|archive|max|dataset|checkpoint] [--codec|--force-codec auto|raw|cm|cm2|cm3|cm4|bcj-cm3|bcj-cm4|cm3-prior|cm-primed|cm2-primed|cm3-primed|hvm|llm-ac-det|llm-ac-det2|llm-ac-det2-adapt|gguf-weight|safetensors-weight|bio-fastq] [--kv-quarot] [--model MODEL.gguf] [--device cpu|cuda] [--llm-block N] [--delta] [--delta-tau F] [--delta-depth N] [--password PASS] [--parity [on|off]] [--index|--no-index] [--index-budget-floor BYTES] [--substr-index|--no-substr-index] [--solid|--no-solid] [--file-hashes] [--context|--no-context] [--hsem [--hsem-mode rabitq2|rabitq1|blockquant2|flyhash|int8] [--hsem-tap N]] [--jobs N]\n"
              << "  halo_archive_cli append ARCHIVE.halo SOURCE [--prefix DIR] [--parity on|off] [--password PASS] [--delta-depth N] [--codec auto|...]\n"
              << "  halo_archive_cli lineage ARCHIVE.halo [--json] [--password PASS]\n"
              << "  halo_archive_cli weight-audit BASE.gguf CANDIDATE.gguf [--max-rows N] [--json]   (streaming zero-float GGUF tensor & vocab-row tamper/Lexotomy auditor)\n"
              << "  halo_archive_cli grep ARCHIVE.halo PATTERN [--limit N] [--json]   (zero-decode Move-r HMVR1 substring search; needs pack --substr-index)\n"
              << "  halo_archive_cli semantic ARCHIVE.halo (--query TEXT | --queries FILE) [--limit N]   (HSEM passage search; needs pack --hsem; env HDET1_MODEL overrides the model path)\n"
              << "  halo_archive_cli unpack ARCHIVE.halo OUT_DIR [--overwrite|--force] [--device cpu|cuda] [--password PASS] [--jobs N] [--in-place [--keep-free SIZE] [-y]]\n"
              << "  halo_archive_cli check ARCHIVE.halo [-o OUT_DIR] [--keep-free SIZE]   (space plan; changes nothing)\n"
              << "  halo_archive_cli extract ARCHIVE.halo ARCHIVE_PATH OUT_PATH_OR_DIR [--overwrite|--force] [--preserve-path|--parents] [--device cpu|cuda] [--password PASS]\n"
              << "  halo_archive_cli preview ARCHIVE.halo ARCHIVE_PATH OUT_PATH_OR_DIR [--level L0|L1|L2|L3|L4] [--overwrite|--force] [--password PASS]\n"
              << "  halo_archive_cli sign ARCHIVE.halo SIGNED.halo --private-key KEY.pem [--overwrite|--force]\n"
              << "  halo_archive_cli recover ARCHIVE.halo OUT.halo [--overwrite|--force] [--password PASS]\n"
              << "  halo_archive_cli index ARCHIVE.halo INDEXED.halo [--overwrite|--force] [--password PASS]\n"
              << "  halo_archive_cli context ARCHIVE.halo [--password PASS]\n"
              << "  halo_archive_cli verify ARCHIVE.halo [--device cpu|cuda] [--password PASS] [--jobs N]\n"
              << "  halo_archive_cli optimize ARCHIVE.halo [--password PASS] [--jobs N]\n"
              << "  halo_archive_cli cat ARCHIVE.halo ARCHIVE_PATH [--password PASS]\n"
              << "  halo_archive_cli mcp ARCHIVE.halo [--password PASS] [--prime PATH] (env: HALO_PASSWORD, HALO_PRIME)\n"
              << "  --container-inflated-mib N: pack container expansion budget (default 64; 0 disables; max 256).\n"
              << "  --jobs N (env HALO_JOBS): worker threads for pack candidates and unpack/verify chunk decoding (pack, unpack, verify, optimize).\n"
              << "    Default min(CPU threads, available RAM / 700 MiB, units). Archive bytes never depend on N; 1 = serial. unpack --in-place ignores it.\n"
              << "  --profile agent: fast zstd/bcj-zstd packs with <=256 KiB random-access decode groups and HIDX4 lexical indexing enabled by default.\n"
              << "  --profile max: also try HCM4 (COCOB+Fixed-Share) and the built-in HCM3 prior; keep only strictly smaller payloads (also used by optimize).\n"
              << "  --prime PATH: optional file/directory knowledge pack, at most 64 MiB canonical bytes.\n"
              << "    Supported by pack/unpack/verify/optimize/cat/extract/preview/index/mcp; codecs 16/19/22 require the exact pack.\n"
              << "    pack trains the full prime once and clones it per candidate; reports conditional archive and prime bytes.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        g_self_path = fs::absolute(argv[0]);
        if (argc < 3) {
            usage();
            return 2;
        }
        if (const char* jobs_env = std::getenv("HALO_JOBS"); jobs_env != nullptr && *jobs_env != '\0') set_jobs(jobs_env);
        const std::string mode = argv[1];
        if (mode == "pack") {
            if (argc < 4) {
                usage();
                return 2;
            }
            PackOptions options;
            std::optional<std::uint64_t> index_budget_floor;
            std::optional<bool> explicit_index;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv) || consume_jobs_option(arg, i, argc, argv) || consume_device_option(arg, i, argc, argv)) continue;
                if (arg == "--profile") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --profile value");
                    options.profile = argv[++i];
                    if (options.profile == "hot" || options.profile == "agent" || options.profile == "archival") {
                        options.intent = options.profile;
                        options.profile = "archive";
                    } else {
                        options.intent.clear();
                    }
                    if (options.profile != "archive" && options.profile != "max" && options.profile != "dataset" && options.profile != "checkpoint") throw std::runtime_error("--profile must be hot, agent, archival, archive, max, dataset, or checkpoint");
                    if (options.profile == "dataset") {
                        options.index_budget_percent = kDatasetIndexPayloadBudgetPercent;
                        options.index_budget_floor = kDatasetIndexBudgetFloorBytes;
                    } else {
                        options.index_budget_percent = kIndexPayloadBudgetPercent;
                        options.index_budget_floor = kIndexBudgetFloorBytes;
                    }
                } else if (arg == "--codec" || arg == "--force-codec") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --codec value");
                    options.requested_codec = argv[++i];
                    options.llm.hdet2 = false;
                    options.llm.online_adapt = false;
                    if (options.requested_codec == "llm-ac-det2") {
                        options.llm.hdet2 = true;
                        options.requested_codec = "llm-ac-det";
                    } else if (options.requested_codec == "llm-ac-det2-adapt") {
                        options.llm.hdet2 = true;
                        options.llm.online_adapt = true;
                        options.requested_codec = "llm-ac-det";
                    }
                } else if (arg == "--model") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --model value");
                    options.llm.model_path = argv[++i];
                } else if (consume_device_option(arg, i, argc, argv)) {
                    continue;
                } else if (arg == "--ngl") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --ngl value");
                    options.llm.ngl = std::stoi(argv[++i]);
                } else if (arg == "--ctx") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --ctx value");
                    options.llm.ctx = std::stoi(argv[++i]);
                } else if (arg == "--llm-block") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --llm-block value");
                    options.llm.block = std::stoi(argv[++i]);
                } else if (arg == "--llm-context") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --llm-context value");
                    const std::string value = argv[++i];
                    if (value == "prefix") options.llm.prefix_context = true;
                    else if (value == "reset") options.llm.prefix_context = false;
                    else throw std::runtime_error("--llm-context must be reset or prefix");
                } else if (arg == "--batch-width") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --batch-width value");
                    options.llm.batch_width = std::stoi(argv[++i]);
                } else if (arg == "--kv-quarot") {
                    options.llm.quarot_kv = true;
                } else if (arg == "--route-tau") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --route-tau value");
                    options.llm.route_tau = std::stod(argv[++i]);
                } else if (arg == "--delta") {
                    options.enable_delta = true;
                } else if (arg == "--delta-tau") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --delta-tau value");
                    options.delta_tau = std::stod(argv[++i]);
                    if (options.delta_tau < -1.0 || options.delta_tau > 1.0) throw std::runtime_error("--delta-tau must be between -1 and 1");
                } else if (arg == "--delta-depth") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --delta-depth value");
                    const auto depth = std::stoll(argv[++i]);
                    if (depth < 0) throw std::runtime_error("--delta-depth must be non-negative");
                    options.delta_depth = static_cast<std::size_t>(depth);
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    options.password = argv[++i];
                } else if (arg == "--parity") {
                    if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
                        options.enable_recovery = true;
                    } else {
                        const std::string value = argv[++i];
                        options.enable_recovery = value == "on" || value == "true" || value == "1";
                        if (!options.enable_recovery && value != "off" && value != "false" && value != "0") throw std::runtime_error("--parity must be on or off");
                    }
                } else if (arg == "--context") {
                    options.enable_context = true;
                } else if (arg == "--no-context") {
                    options.enable_context = false;
                } else if (arg == "--container-inflated-mib") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --container-inflated-mib value");
                    const std::string_view value = argv[++i];
                    std::size_t mib = 0;
                    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), mib);
                    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || mib > 256)
                        throw std::runtime_error("--container-inflated-mib must be between 0 and 256");
                    options.container_inflated_budget = mib * 1024U * 1024U;
                } else if (arg == "--index") {
                    options.enable_index = true;
                    explicit_index = true;
                } else if (arg == "--index-budget-floor") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --index-budget-floor value");
                    const std::string_view value = argv[++i];
                    std::uint64_t bytes = 0;
                    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), bytes);
                    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
                        throw std::runtime_error("--index-budget-floor must be an unsigned decimal byte count");
                    index_budget_floor = bytes;
                } else if (arg == "--no-index") {
                    options.enable_index = false;
                    explicit_index = false;
                } else if (arg == "--solid") {
                    options.enable_solid = true;
                } else if (arg == "--no-solid") {
                    options.enable_solid = false;
                } else if (arg == "--search-solid-order") {
                    options.search_solid_order = true;
                } else if (arg == "--file-hashes") {
                    options.include_file_hashes = true;
                } else if (arg == "--substr-index") {
                    options.enable_substr_index = true;
                } else if (arg == "--no-substr-index") {
                    options.enable_substr_index = false;
                } else if (arg == "--hsem") {
                    options.enable_hsem = true;
                } else if (arg == "--hsem-mode") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --hsem-mode value");
                    const std::string mode = argv[++i];
                    if (mode != "rabitq2" && mode != "rabitq1" && mode != "blockquant2" && mode != "flyhash" && mode != "int8") {
                        throw std::runtime_error("--hsem-mode must be rabitq2, rabitq1, blockquant2, flyhash, or int8");
                    }
                    options.enable_hsem = true;
                    options.hsem_mode = mode;
                } else if (arg == "--hsem-tap") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --hsem-tap value");
                    const int tap = std::stoi(argv[++i]);
                    if (tap < -1 || tap > 63) throw std::runtime_error("--hsem-tap must be -1 (final hidden state) or a block index 0..63");
                    options.hsem_tap = tap;
                } else {
                    throw std::runtime_error("unknown pack option: " + arg);
                }
            }
            // Explicit settings override profile defaults in either argument order.
            const auto default_hdet1_model = [&]() -> std::string {
                if (const char* env_model = std::getenv("HDET1_MODEL"); env_model != nullptr && *env_model != '\0') return env_model;
                const auto sibling = g_self_path.parent_path() / "autoresearch-models" / "SmolLM2-135M-Instruct-Q8_0.gguf";
                if (fs::is_regular_file(sibling)) return sibling.string();
                return "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf";
            };
            if (index_budget_floor) options.index_budget_floor = *index_budget_floor;
            if (options.intent == "archival") {
                // Deepest deterministic multi-modal compression: keep requested_codec="auto"
                // when unspecified so text routes to HDET2 (HLN7) while GGUF/safetensors/PNG/
                // ZIP/ELF keep their specialized exact lanes, and resolve the pinned model.
                if (options.requested_codec == "auto") options.llm.hdet2 = true;
                if (options.llm.model_path.empty()) options.llm.model_path = default_hdet1_model();
            } else if (options.intent == "hot") {
                // Fast classical path; reject a contradictory explicit llm codec.
                if (options.requested_codec.rfind("llm-ac", 0) == 0) {
                    throw std::runtime_error("--profile hot conflicts with --codec " + options.requested_codec + "; use --profile archival");
                }
            } else if (options.intent == "agent") {
                if (!explicit_index) options.enable_index = true;
                // Agent retrieval prioritizes exact symbol recall over aggressive
                // vocabulary pruning on small corpora unless the caller caps it.
                if (!index_budget_floor) options.index_budget_floor = 64 * 1024;
                // Agent profile requires fast random-access decode: allow O(1) seekable
                // HDET2 (llm-ac-det2 / --hsem), reject non-seekable legacy llm-ac* codecs.
                if (options.requested_codec.rfind("llm-ac", 0) == 0 && !options.llm.hdet2) {
                    throw std::runtime_error("--profile agent conflicts with non-seekable --codec " + options.requested_codec + "; use --codec llm-ac-det2 or --profile archival");
                }
                if (options.enable_hsem && options.requested_codec == "auto") options.llm.hdet2 = true;
            }
            if ((options.enable_hsem || (options.requested_codec == "llm-ac-det" && options.llm.hdet2)) && options.llm.model_path.empty()) {
                if (const char* env_model = std::getenv("HDET1_MODEL"); env_model != nullptr && *env_model != '\0') {
                    options.llm.model_path = env_model;
                }
            }
            pack_archive(argv[2], argv[3], options);
        } else if (mode == "unpack") {
            if (argc < 4) {
                usage();
                return 2;
            }
            bool overwrite = false;
            bool in_place = false;
            bool assume_yes = false;
            std::uint64_t keep_free = 256ULL << 20;
            std::string password;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv) || consume_jobs_option(arg, i, argc, argv) || consume_device_option(arg, i, argc, argv)) continue;
                if (arg == "--overwrite" || arg == "--force") overwrite = true;
                else if (arg == "--in-place") in_place = true;
                else if (arg == "-y" || arg == "--yes") assume_yes = true;
                else if (arg == "--keep-free") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --keep-free value");
                    keep_free = parse_byte_size(argv[++i]);
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown unpack option: " + arg);
                }
            }
            if (in_place && overwrite) throw std::runtime_error("--in-place needs an empty output directory; --overwrite is not allowed");
            if (!in_place && fs::exists(std::string(argv[2]) + "-hatch")) {
                throw std::runtime_error("an in-place unpack of this archive is unfinished; rerun it with --in-place to resume");
            }
            if (in_place) {
                hatch_archive(argv[2], argv[3], password, keep_free, assume_yes);
            } else {
                require_archive_prime(argv[2]);
                unpack_archive(argv[2], argv[3], overwrite, password);
            }
        } else if (mode == "check") {
            if (argc < 3) {
                usage();
                return 2;
            }
            fs::path destination;
            std::uint64_t keep_free = 256ULL << 20;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if ((arg == "-o" || arg == "--output") && i + 1 < argc) destination = argv[++i];
                else if (arg == "--keep-free" && i + 1 < argc) keep_free = parse_byte_size(argv[++i]);
                else throw std::runtime_error("unknown check option: " + arg);
            }
            if (destination.empty()) destination = fs::path(argv[2]).parent_path().empty() ? fs::path(".") : fs::path(argv[2]).parent_path();
            auto [metadata, _offset] = halo::read_footer_metadata(argv[2]);
            metadata = metadata_with_manifest_files(argv[2], metadata);
            std::cout << hatch_report(argv[2], destination, metadata, keep_free).dump(2) << "\n";
        } else if (mode == "extract") {
            if (argc < 5) {
                usage();
                return 2;
            }
            bool overwrite = false;
            bool preserve_path = false;
            std::string password;
            for (int i = 5; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv) || consume_device_option(arg, i, argc, argv)) continue;
                if (arg == "--overwrite") {
                    overwrite = true;
                } else if (arg == "--force") {
                    overwrite = true;
                } else if (arg == "--preserve-path") {
                    preserve_path = true;
                } else if (arg == "--parents") {
                    preserve_path = true;
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown extract option: " + arg);
                }
            }
            require_archive_prime(argv[2]);
            extract_one(argv[2], argv[3], argv[4], overwrite, preserve_path, password);
        } else if (mode == "preview") {
            if (argc < 5) {
                usage();
                return 2;
            }
            bool overwrite = false;
            std::string level = "L0";
            std::string password;
            for (int i = 5; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv)) continue;
                if (arg == "--overwrite" || arg == "--force") {
                    overwrite = true;
                } else if (arg == "--level") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --level value");
                    level = argv[++i];
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown preview option: " + arg);
                }
            }
            if (level != "L0" && level != "L1" && level != "L2" && level != "L3" && level != "L4") throw std::runtime_error("--level must be L0, L1, L2, L3, or L4");
            require_archive_prime(argv[2]);
            preview_one(argv[2], argv[3], argv[4], level, overwrite, password);
        } else if (mode == "verify" || mode == "optimize") {
            if (argc < 3) {
                usage();
                return 2;
            }
            std::string password;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv) || consume_jobs_option(arg, i, argc, argv) || consume_device_option(arg, i, argc, argv)) continue;
                if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown " + mode + " option: " + arg);
                }
            }
            require_archive_prime(argv[2]);
            if (mode == "optimize") optimize_archive(argv[2], password);
            else verify_archive(argv[2], password);
        } else if (mode == "context") {
            if (argc < 3) {
                usage();
                return 2;
            }
            std::string password;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown context option: " + arg);
                }
            }
            context_archive(argv[2], password);
        } else if (mode == "sign") {
            if (argc < 5 || argc > 7) {
                usage();
                return 2;
            }
            fs::path private_key;
            bool overwrite = false;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--private-key") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --private-key value");
                    private_key = argv[++i];
                } else if (arg == "--overwrite" || arg == "--force") {
                    overwrite = true;
                } else {
                    throw std::runtime_error("unknown sign option: " + arg);
                }
            }
            if (private_key.empty()) throw std::runtime_error("--private-key is required");
            sign_archive(argv[2], argv[3], private_key, overwrite);
        } else if (mode == "recover") {
            if (argc < 4) {
                usage();
                return 2;
            }
            std::string password;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--overwrite" || arg == "--force") {
                    continue;
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown recover option: " + arg);
                }
            }
            recover_archive(argv[2], argv[3], password);
        } else if (mode == "cat") {
            if (argc < 4) {
                usage();
                return 2;
            }
            std::string password;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv)) continue;
                if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown cat option: " + arg);
                }
            }
            require_archive_prime(argv[2]);
            cat_file(argv[2], argv[3], password);
        } else if (mode == "mcp") {
            std::string password;
            if (const char* env = std::getenv("HALO_PASSWORD")) password = env;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv)) continue;
                if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown mcp option: " + arg);
                }
            }
            if (!g_prime) {
                if (const char* env = std::getenv("HALO_PRIME")) load_prime(env);
            }
            require_archive_prime(argv[2]);
            serve_mcp(argv[2], password);
        } else if (mode == "semantic") {
            // semantic ARCHIVE (--query TEXT | --queries FILE) [--limit N]: HSEM1 passage search, one JSON line per query.
#ifdef HALO_HAS_DET_CODEC
            std::vector<std::string> queries;
            std::size_t limit = 10;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--query" && i + 1 < argc) {
                    queries.push_back(argv[++i]);
                } else if (arg == "--queries" && i + 1 < argc) {
                    std::ifstream in(argv[++i]);
                    if (!in) throw std::runtime_error("cannot open queries file");
                    for (std::string line; std::getline(in, line);) {
                        if (!line.empty()) queries.push_back(line);
                    }
                } else if (arg == "--limit" && i + 1 < argc) {
                    limit = static_cast<std::size_t>(std::stoul(argv[++i]));
                } else {
                    throw std::runtime_error("unknown semantic option: " + arg);
                }
            }
            if (queries.empty()) throw std::runtime_error("semantic needs --query TEXT or --queries FILE");
            semantic_cli(argv[2], queries, limit);
#else
            throw std::runtime_error("semantic requires native HDET1 codec support");
#endif
        } else if (mode == "grep") {
            if (argc < 4) {
                usage();
                return 2;
            }
            const fs::path archive = argv[2];
            const std::string pattern = argv[3];
            std::size_t limit = 20;
            bool compact_json = false;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--limit") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --limit value");
                    const std::string_view val = argv[++i];
                    std::size_t parsed_limit = 0;
                    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), parsed_limit);
                    if (ec != std::errc{} || ptr != val.data() + val.size() || parsed_limit == 0) {
                        throw std::runtime_error("--limit must be a positive integer");
                    }
                    limit = parsed_limit;
                } else if (arg == "--json") {
                    compact_json = true;
                } else {
                    throw std::runtime_error("unknown grep option: " + arg);
                }
            }
            grep_cli(archive, pattern, limit, compact_json);
        } else if (mode == "bio-query") {
            if (argc < 3) {
                usage();
                return 2;
            }
            const fs::path archive = argv[2];
            halo::json qargs = halo::json::object();
            bool as_json = false;
            std::string password;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--path" && i + 1 < argc) {
                    qargs["path"] = argv[++i];
                } else if (arg == "--region" && i + 1 < argc) {
                    qargs["region"] = argv[++i];
                } else if (arg == "--rsid" && i + 1 < argc) {
                    qargs["rsid"] = argv[++i];
                } else if (arg == "--feature" && i + 1 < argc) {
                    qargs["feature"] = argv[++i];
                } else if (arg == "--samples" && i + 1 < argc) {
                    halo::json sarr = halo::json::array();
                    std::string s = argv[++i];
                    std::size_t p = 0;
                    while (p <= s.size()) {
                        const std::size_t c = s.find(',', p);
                        const std::string tok = (c == std::string::npos) ? s.substr(p) : s.substr(p, c - p);
                        if (!tok.empty()) sarr.push_back(tok);
                        if (c == std::string::npos) break;
                        p = c + 1u;
                    }
                    qargs["samples"] = std::move(sarr);
                } else if (arg == "--limit" && i + 1 < argc) {
                    qargs["limit"] = std::stoll(argv[++i]);
                } else if (arg == "--header" || arg == "--include-header") {
                    qargs["include_header"] = true;
                } else if (arg == "--info" || arg == "--info-only") {
                    qargs["info_only"] = true;
                } else if (arg == "--json") {
                    as_json = true;
                } else if (arg == "--password" && i + 1 < argc) {
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown bio-query option: " + arg);
                }
            }
            bio_query_cli(archive, qargs, as_json, password);
        } else if (mode == "index") {
            if (argc < 4) {
                usage();
                return 2;
            }
            bool overwrite = false;
            std::string password;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_prime_option(arg, i, argc, argv)) continue;
                if (arg == "--overwrite" || arg == "--force") {
                    overwrite = true;
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown index option: " + arg);
                }
            }
            require_archive_prime(argv[2]);
            index_archive(argv[2], argv[3], password, overwrite);
        } else if (mode == "lineage") {
            if (argc < 3) {
                usage();
                return 2;
            }
            bool as_json = false;
            std::string password;
            for (int i = 3; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--json") {
                    as_json = true;
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    password = argv[++i];
                } else {
                    throw std::runtime_error("unknown lineage option: " + arg);
                }
            }
            lineage_archive(argv[2], as_json, password);
        } else if (mode == "weight-audit") {
            if (argc < 4) {
                usage();
                return 2;
            }
            bool as_json = false;
            std::size_t max_rows = 64;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--json") {
                    as_json = true;
                } else if (arg == "--max-rows") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --max-rows value");
                    max_rows = static_cast<std::size_t>(std::stoull(argv[++i]));
                } else {
                    throw std::runtime_error("unknown weight-audit option: " + arg);
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto rep = halo::hdet1::gguf::audit_gguf_pair(argv[2], argv[3], max_rows);
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            auto esc_tok = [](const std::string& s) {
                std::string out;
                out.reserve(s.size() + 4);
                for (unsigned char c : s) {
                    if (c == '\n') out += "\\n";
                    else if (c == '\r') out += "\\r";
                    else if (c == '\t') out += "\\t";
                    else if (c < 0x20 || c == 0x7f) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(c));
                        out += buf;
                    } else out.push_back(static_cast<char>(c));
                }
                return out;
            };
            if (as_json) {
                halo::json j = {
                    {"verdict", rep.verdict},
                    {"architecture", rep.architecture},
                    {"elapsed_ms", ms},
                    {"total_tensors", rep.total_tensors},
                    {"identical_tensors", rep.identical_tensors},
                    {"modified_tensors", rep.modified_tensors},
                    {"total_tensor_bytes", rep.total_tensor_bytes},
                    {"total_bytes_changed", rep.total_bytes_changed},
                    {"vocab_bytes_changed", rep.vocab_bytes_changed},
                    {"non_vocab_bytes_changed", rep.non_vocab_bytes_changed},
                    {"header_metadata_changed", rep.header_metadata_changed},
                    {"tokenizer_changed", rep.tokenizer_changed},
                    {"vocab_rows_total_changed", rep.vocab_rows_total_changed},
                };
                halo::json jt = halo::json::array();
                for (const auto& td : rep.modified) {
                    jt.push_back({
                        {"name", td.name},
                        {"type", halo::hdet1::gguf::ggml_type_name(td.type)},
                        {"nbytes", td.nbytes},
                        {"bytes_changed", td.bytes_changed},
                        {"scale_bytes_changed", td.scale_bytes_changed},
                        {"rows_total", td.rows_total},
                        {"rows_changed", td.rows_changed},
                        {"is_vocab_table", td.is_vocab_table},
                    });
                }
                halo::json jv = halo::json::array();
                for (const auto& vr : rep.vocab_rows) {
                    jv.push_back({
                        {"tensor", vr.tensor_name},
                        {"row_id", vr.row_id},
                        {"token", vr.token},
                        {"bytes_changed", vr.bytes_changed},
                        {"scale_bytes_changed", vr.scale_bytes_changed},
                        {"scale_only", vr.scale_only},
                        {"has_fp16_scale", vr.has_fp16_scale},
                        {"base_scale_fp16", vr.base_scale_fp16},
                        {"cand_scale_fp16", vr.cand_scale_fp16},
                        {"scale_ratio_permille", vr.scale_ratio_permille},
                    });
                }
                j["modified"] = std::move(jt);
                j["vocab_rows"] = std::move(jv);
                std::cout << j.dump(2) << "\n";
            } else {
                std::cout << "HALO Weight Audit [" << rep.verdict << "] (" << ms << " ms, 0 floats, streaming)\n"
                          << "  base:      " << rep.base_path << "\n"
                          << "  candidate: " << rep.cand_path << "\n"
                          << "  arch:      " << (rep.architecture.empty() ? "unknown" : rep.architecture)
                          << " | tensors: " << rep.modified_tensors << " / " << rep.total_tensors << " modified"
                          << " | bytes: " << rep.total_bytes_changed << " / " << rep.total_tensor_bytes << " changed"
                          << " | meta_changed=" << (rep.header_metadata_changed ? "yes" : "no")
                          << " | tok_changed=" << (rep.tokenizer_changed ? "yes" : "no") << "\n";
                for (const auto& td : rep.modified) {
                    std::cout << "  tensor: " << td.name
                              << " [" << halo::hdet1::gguf::ggml_type_name(td.type) << "]"
                              << " changed=" << td.bytes_changed << "/" << td.nbytes << " B"
                              << " (scale_bytes=" << td.scale_bytes_changed << ")";
                    if (td.is_vocab_table) {
                        std::cout << " [VOCAB " << td.rows_changed << "/" << td.rows_total << " rows]";
                    }
                    std::cout << "\n";
                }
                if (!rep.vocab_rows.empty()) {
                    std::cout << "  tampered vocab rows (" << rep.vocab_rows.size()
                              << " of " << rep.vocab_rows_total_changed << " shown):\n";
                    for (const auto& vr : rep.vocab_rows) {
                        std::cout << "    [" << vr.tensor_name << "] row #" << vr.row_id
                                  << " token=\"" << esc_tok(vr.token) << "\""
                                  << " changed=" << vr.bytes_changed << " B"
                                  << (vr.scale_only ? " [SCALE-ONLY]" : " [WEIGHTS]");
                        if (vr.has_fp16_scale) {
                            char hex[32];
                            std::snprintf(hex, sizeof(hex), " fp16 0x%04x->0x%04x",
                                          static_cast<unsigned>(vr.base_scale_fp16),
                                          static_cast<unsigned>(vr.cand_scale_fp16));
                            std::cout << hex;
                            if (vr.scale_ratio_permille != 0) {
                                const std::int64_t pm = vr.scale_ratio_permille;
                                const std::int64_t apm = pm < 0 ? -pm : pm;
                                std::cout << " (" << (pm < 0 ? "-" : "")
                                          << (apm / 1000) << "."
                                          << std::setw(3) << std::setfill('0') << (apm % 1000)
                                          << std::setfill(' ') << "x)";
                            }
                        }
                        std::cout << "\n";
                    }
                }
            }
        } else if (mode == "append") {
            if (argc < 4) {
                usage();
                return 2;
            }
            PackOptions options;
            options.profile = "checkpoint";
            options.enable_delta = true;
            std::string prefix;
            std::optional<bool> explicit_parity;
            for (int i = 4; i < argc; ++i) {
                const std::string arg = argv[i];
                if (consume_jobs_option(arg, i, argc, argv)) continue;
                if (arg == "--prefix") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --prefix value");
                    prefix = argv[++i];
                } else if (arg == "--password") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --password value");
                    options.password = argv[++i];
                } else if (arg == "--codec" || arg == "--force-codec") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --codec value");
                    options.requested_codec = argv[++i];
                } else if (arg == "--delta-depth") {
                    if (i + 1 >= argc) throw std::runtime_error("missing --delta-depth value");
                    const auto depth = std::stoll(argv[++i]);
                    if (depth < 0) throw std::runtime_error("--delta-depth must be non-negative");
                    options.delta_depth = static_cast<std::size_t>(depth);
                } else if (arg == "--parity") {
                    if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
                        explicit_parity = true;
                    } else {
                        const std::string value = argv[++i];
                        const bool on = (value == "on" || value == "true" || value == "1");
                        if (!on && value != "off" && value != "false" && value != "0") {
                            throw std::runtime_error("--parity must be on or off");
                        }
                        explicit_parity = on;
                    }
                } else {
                    throw std::runtime_error("unknown append option: " + arg);
                }
            }
            append_archive(argv[2], argv[3], prefix, options, explicit_parity);
        } else {
            usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_archive_cli: " << exc.what() << "\n";
        return 1;
    }
}
