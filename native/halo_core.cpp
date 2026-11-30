#include "halo_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstring>
#include <filesystem>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HALO_X86_GF256 1
#endif
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include "halo_crypto.hpp"

namespace fs = std::filesystem;

namespace halo {
namespace {

constexpr std::size_t kMaxTextBytesPerFile = 2048;
constexpr std::size_t kMaxContextBytes = 64 * 1024;
constexpr std::size_t kHrrDimensions = 1024;
constexpr std::size_t kHrrBytes = kHrrDimensions / 8;
constexpr std::uint32_t kRansL = 1u << 23;
constexpr std::array<std::uint8_t, 8> kRsCoefficients = {1, 2, 4, 8, 16, 32, 64, 128};
constexpr int kPrimitive = 0x11D;

std::array<std::uint8_t, 512> make_exp() {
    std::array<std::uint8_t, 512> exp{};
    std::array<std::uint8_t, 256> log{};
    int x = 1;
    for (int i = 0; i < 255; ++i) {
        exp[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(x);
        log[static_cast<std::size_t>(x)] = static_cast<std::uint8_t>(i);
        x <<= 1;
        if (x & 0x100) x ^= kPrimitive;
    }
    for (int i = 255; i < 512; ++i) exp[static_cast<std::size_t>(i)] = exp[static_cast<std::size_t>(i - 255)];
    return exp;
}

std::array<std::uint8_t, 256> make_log() {
    std::array<std::uint8_t, 256> log{};
    int x = 1;
    for (int i = 0; i < 255; ++i) {
        log[static_cast<std::size_t>(x)] = static_cast<std::uint8_t>(i);
        x <<= 1;
        if (x & 0x100) x ^= kPrimitive;
    }
    return log;
}

const auto kExp = make_exp();
const auto kLog = make_log();

bool is_token_char(unsigned char ch) {
    return std::isalnum(ch) != 0 || ch == '_';
}

std::string lower_ascii(std::string value) {
    for (char& ch : value) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return value;
}

std::string suffix_lower(const std::string& path) {
    const auto slash = path.find_last_of('/');
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return "";
    return lower_ascii(path.substr(dot));
}

std::string filename_lower(const std::string& path) {
    const auto slash = path.find_last_of('/');
    return lower_ascii(slash == std::string::npos ? path : path.substr(slash + 1));
}

std::string stem_lower(const std::string& path) {
    auto name = filename_lower(path);
    const auto dot = name.find_last_of('.');
    if (dot != std::string::npos) name.resize(dot);
    return name;
}

bool contains_any(const std::string& value, const std::vector<std::string>& hints) {
    return std::any_of(hints.begin(), hints.end(), [&](const std::string& hint) {
        return value.find(hint) != std::string::npos;
    });
}

std::string sha256_hex(const std::vector<std::uint8_t>& data) {
    const auto digest = crypto::sha256(data);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(digest.size() * 2);
    for (unsigned char byte : digest) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 0x0f]);
    }
    return out;
}

std::array<std::uint8_t, 32> sha256_digest(const std::string& text) {
    return crypto::sha256({reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

std::array<std::uint8_t, kHrrBytes> hrr_bits_for_label(const std::string& label) {
    std::array<std::uint8_t, kHrrBytes> out{};
    std::size_t pos = 0;
    int counter = 0;
    while (pos < out.size()) {
        const auto digest = sha256_digest("halo-hrr-v1:" + label + ":" + std::to_string(counter++));
        const auto n = std::min<std::size_t>(digest.size(), out.size() - pos);
        std::copy_n(digest.begin(), n, out.begin() + static_cast<std::ptrdiff_t>(pos));
        pos += n;
    }
    return out;
}

std::string hrr_hex(const std::array<std::uint8_t, kHrrBytes>& bytes) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const auto byte : bytes) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 0x0f]);
    }
    return out;
}

std::array<std::uint8_t, kHrrBytes> hrr_from_hex(const std::string& value) {
    if (value.size() != kHrrBytes * 2) throw std::runtime_error("invalid HRR vector width");
    std::array<std::uint8_t, kHrrBytes> out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<std::uint8_t>(std::stoul(value.substr(i * 2, 2), nullptr, 16));
    }
    return out;
}

std::array<std::uint8_t, kHrrBytes> hrr_bundle_bytes(const std::vector<std::array<std::uint8_t, kHrrBytes>>& vectors) {
    if (vectors.empty()) return hrr_bits_for_label("empty");
    std::array<int, kHrrDimensions> counts{};
    for (const auto& vector : vectors) {
        for (std::size_t byte = 0; byte < vector.size(); ++byte) {
            for (int bit = 0; bit < 8; ++bit) {
                counts[byte * 8 + static_cast<std::size_t>(bit)] += ((vector[byte] >> (7 - bit)) & 1U) != 0 ? 1 : -1;
            }
        }
    }
    std::array<std::uint8_t, kHrrBytes> out{};
    for (std::size_t bit_index = 0; bit_index < counts.size(); ++bit_index) {
        if (counts[bit_index] >= 0) out[bit_index / 8] |= static_cast<std::uint8_t>(1U << (7 - (bit_index % 8)));
    }
    return out;
}

std::array<std::uint8_t, kHrrBytes> hrr_bind_bytes(
    const std::array<std::uint8_t, kHrrBytes>& left,
    const std::array<std::uint8_t, kHrrBytes>& right
) {
    std::array<std::uint8_t, kHrrBytes> out{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<std::uint8_t>(~(left[i] ^ right[i]));
    return out;
}

std::string dataset_role(const std::string& path) {
    static const std::vector<std::string> label_hints = {"label", "labels", "annotation", "annotations", "target", "targets", "class", "classes"};
    static const std::set<std::string> sample_suffixes = {".jpg", ".jpeg", ".png", ".ppm", ".pgm", ".pnm", ".webp", ".wav", ".flac", ".mp3", ".txt", ".jsonl", ".bin"};
    static const std::set<std::string> label_suffixes = {".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml"};
    const auto lowered = lower_ascii(path);
    const auto suffix = suffix_lower(path);
    if (contains_any(lowered, label_hints) || label_suffixes.count(suffix) != 0) return "label";
    if (sample_suffixes.count(suffix) != 0) return "sample";
    return "sample";
}

std::string near_key(const std::string& path) {
    std::string stem = stem_lower(path);
    std::string stripped;
    for (char ch : stem) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) stripped.push_back(ch);
    }
    const auto first = stripped.find_first_not_of("-_. ");
    if (first == std::string::npos) return stem;
    const auto last = stripped.find_last_not_of("-_. ");
    return stripped.substr(first, last - first + 1);
}

std::string checkpoint_role(const std::string& path) {
    static const std::set<std::string> weight_suffixes = {".bin", ".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"};
    static const std::set<std::string> config_names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "model_index.json"};
    static const std::vector<std::string> optimizer_hints = {"optimizer", "optim", "scheduler", "trainer_state"};
    static const std::vector<std::string> quant_hints = {"quant", "q4", "q5", "q8", "int4", "int8", "fp8", "nf4"};
    const auto name = filename_lower(path);
    const auto suffix = suffix_lower(path);
    if (config_names.count(name) != 0) return "config";
    if (weight_suffixes.count(suffix) != 0) return "weight";
    if (contains_any(name, optimizer_hints)) return "optimizer-state";
    if (contains_any(name, quant_hints)) return "quantization-recipe";
    if (suffix == ".md" || suffix == ".txt" || suffix == ".yaml" || suffix == ".yml") return "metadata";
    return "auxiliary";
}

json file_record(const FileEntry& entry) {
    return {
        {"path", entry.path},
        {"size", entry.size},
        {"sha256", entry.sha256},
        {"chunk_count", entry.chunk_count},
        {"fidelity", entry.fidelity.empty() ? "L4" : entry.fidelity},
    };
}

bool is_media_path(const std::string& path) {
    static const std::set<std::string> media_suffixes = {
        ".pnm", ".ppm", ".pgm", ".pbm", ".jpg", ".jpeg", ".png", ".webp", ".gif", ".wav", ".flac", ".mp3", ".mp4", ".mov",
    };
    return media_suffixes.count(suffix_lower(path)) != 0;
}

std::string path_stem(const std::string& path) {
    auto stem = stem_lower(path);
    for (char& ch : stem) {
        if (ch == '_' || ch == '-') ch = ' ';
    }
    return stem;
}

}  // namespace

bool is_probably_text(const std::vector<std::uint8_t>& data) {
    if (data.empty()) return true;
    const auto size = std::min<std::size_t>(data.size(), 8192);
    std::size_t controls = 0;
    for (std::size_t i = 0; i < size; ++i) {
        const auto value = data[i];
        if (value == 0) return false;
        if (value < 32 && value != 9 && value != 10 && value != 12 && value != 13) ++controls;
    }
    return static_cast<double>(controls) / static_cast<double>(std::max<std::size_t>(size, 1)) < 0.01;
}

std::vector<std::string> tokenize_text(const std::string& text) {
    std::vector<std::string> tokens;
    std::size_t start = std::string::npos;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        const bool token = i < text.size() && is_token_char(static_cast<unsigned char>(text[i]));
        if (token && start == std::string::npos) start = i;
        if ((!token || i == text.size()) && start != std::string::npos) {
            if (i - start >= 2) tokens.push_back(lower_ascii(text.substr(start, i - start)));
            start = std::string::npos;
        }
    }
    return tokens;
}

std::vector<std::string> tokenize_bytes(const std::vector<std::uint8_t>& data) {
    if (!is_probably_text(data)) return {};
    return tokenize_text(std::string(data.begin(), data.end()));
}

std::vector<std::string> path_tokens(const std::string& path) {
    std::string normalized = path;
    for (char& ch : normalized) {
        if (ch == '/' || ch == '.' || ch == '-') ch = ' ';
    }
    return tokenize_text(normalized);
}

std::vector<std::string> query_terms(const std::string& query) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto& token : tokenize_text(query)) {
        if (seen.insert(token).second) out.push_back(token);
    }
    return out;
}

std::map<std::string, int> score_postings(
    const std::map<std::string, std::map<std::string, int>>& index_terms,
    const std::vector<std::string>& terms
) {
    std::map<std::string, int> scores;
    for (const auto& term : terms) {
        const auto found = index_terms.find(term);
        if (found == index_terms.end()) continue;
        for (const auto& [path, count] : found->second) scores[path] += count;
    }
    return scores;
}

std::uint8_t gf256_mul(std::uint8_t a, std::uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return kExp[static_cast<std::size_t>(kLog[a]) + static_cast<std::size_t>(kLog[b])];
}

std::uint8_t gf256_div(std::uint8_t a, std::uint8_t b) {
    if (b == 0) throw std::runtime_error("GF(256) division by zero");
    if (a == 0) return 0;
    return kExp[static_cast<std::size_t>((static_cast<int>(kLog[a]) - static_cast<int>(kLog[b]) + 255) % 255)];
}

std::vector<std::uint8_t> xor_padded(const std::vector<std::vector<std::uint8_t>>& payloads, std::size_t width) {
    std::vector<std::uint8_t> out(width);
    for (const auto& payload : payloads) {
        for (std::size_t i = 0; i < payload.size() && i < width; ++i) out[i] ^= payload[i];
    }
    return out;
}

std::vector<std::uint8_t> weighted_padded(const std::vector<std::vector<std::uint8_t>>& payloads, std::size_t width) {
    if (payloads.size() > kRsCoefficients.size()) throw std::runtime_error("too many payloads for fixed RS coefficient table");
    std::vector<std::uint8_t> out(width);
    for (std::size_t payload_index = 0; payload_index < payloads.size(); ++payload_index) {
        const auto coefficient = kRsCoefficients[payload_index];
        const auto& payload = payloads[payload_index];
        for (std::size_t i = 0; i < payload.size() && i < width; ++i) out[i] ^= gf256_mul(coefficient, payload[i]);
    }
    return out;
}

std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> recover_two(
    const std::vector<std::uint8_t>& p_missing,
    const std::vector<std::uint8_t>& q_missing,
    std::size_t first_index,
    std::size_t second_index,
    std::size_t first_size,
    std::size_t second_size
) {
    const auto ca = kRsCoefficients.at(first_index);
    const auto cb = kRsCoefficients.at(second_index);
    const auto denominator = static_cast<std::uint8_t>(ca ^ cb);
    if (denominator == 0) throw std::runtime_error("duplicate RS coefficients");
    const auto width = std::max({p_missing.size(), q_missing.size(), first_size, second_size});
    std::vector<std::uint8_t> first(width);
    std::vector<std::uint8_t> second(width);
    for (std::size_t i = 0; i < width; ++i) {
        const auto p_value = i < p_missing.size() ? p_missing[i] : 0;
        const auto q_value = i < q_missing.size() ? q_missing[i] : 0;
        const auto first_value = gf256_div(static_cast<std::uint8_t>(q_value ^ gf256_mul(cb, p_value)), denominator);
        const auto second_value = static_cast<std::uint8_t>(p_value ^ first_value);
        first[i] = first_value;
        second[i] = second_value;
    }
    first.resize(first_size);
    second.resize(second_size);
    return {first, second};
}

namespace {

std::array<std::uint8_t, 256> make_gf256_mul_lut(std::uint8_t coeff) {
    std::array<std::uint8_t, 256> lut{};
    if (coeff == 0) return lut;
    for (int x = 1; x < 256; ++x) {
        lut[static_cast<std::size_t>(x)] = gf256_mul(coeff, static_cast<std::uint8_t>(x));
    }
    return lut;
}

#if defined(HALO_X86_GF256)
bool gf256_has_avx2() {
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
}
bool gf256_has_ssse3() {
    static const bool supported = __builtin_cpu_supports("ssse3");
    return supported;
}
__attribute__((target("avx2")))
void xor_bytes_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a, b));
    }
    for (; i < n; ++i) dst[i] ^= src[i];
}
__attribute__((target("avx2")))
void xor_scaled_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n,
                     const std::uint8_t lo16[16], const std::uint8_t hi16[16]) {
    const __m128i lo128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo16));
    const __m128i hi128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi16));
    const __m256i lo_tbl = _mm256_broadcastsi128_si256(lo128);
    const __m256i hi_tbl = _mm256_broadcastsi128_si256(hi128);
    const __m256i mask = _mm256_set1_epi8(0x0f);
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i vlo = _mm256_and_si256(v, mask);
        const __m256i vhi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        const __m256i prod = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, vlo),
                                              _mm256_shuffle_epi8(hi_tbl, vhi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, prod));
    }
    const __m128i mask128 = _mm_set1_epi8(0x0f);
    for (; i + 16 <= n; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vlo = _mm_and_si128(v, mask128);
        const __m128i vhi = _mm_and_si128(_mm_srli_epi16(v, 4), mask128);
        const __m128i prod = _mm_xor_si128(_mm_shuffle_epi8(lo128, vlo),
                                           _mm_shuffle_epi8(hi128, vhi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, prod));
    }
    for (; i < n; ++i) dst[i] ^= static_cast<std::uint8_t>(lo16[src[i] & 0x0f] ^ hi16[src[i] >> 4]);
}
__attribute__((target("ssse3")))
void xor_scaled_ssse3(std::uint8_t* dst, const std::uint8_t* src, std::size_t n,
                      const std::uint8_t lo16[16], const std::uint8_t hi16[16]) {
    const __m128i lo_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo16));
    const __m128i hi_tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi16));
    const __m128i mask = _mm_set1_epi8(0x0f);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vlo = _mm_and_si128(v, mask);
        const __m128i vhi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        const __m128i prod = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, vlo),
                                           _mm_shuffle_epi8(hi_tbl, vhi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, prod));
    }
    for (; i < n; ++i) dst[i] ^= static_cast<std::uint8_t>(lo16[src[i] & 0x0f] ^ hi16[src[i] >> 4]);
}
#endif

void xor_scaled_raw(std::uint8_t* dst, const std::uint8_t* src, std::size_t n, std::uint8_t coeff) {
    if (coeff == 0 || n == 0) return;
    if (coeff == 1) {
#if defined(HALO_X86_GF256)
        if (n >= 32 && gf256_has_avx2()) { xor_bytes_avx2(dst, src, n); return; }
#endif
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t a = 0, b = 0;
            std::memcpy(&a, dst + i, 8);
            std::memcpy(&b, src + i, 8);
            a ^= b;
            std::memcpy(dst + i, &a, 8);
        }
        for (; i < n; ++i) dst[i] ^= src[i];
        return;
    }
#if defined(HALO_X86_GF256)
    if (n >= 16 && (gf256_has_avx2() || gf256_has_ssse3())) {
        alignas(16) std::uint8_t lo16[16];
        alignas(16) std::uint8_t hi16[16];
        for (unsigned k = 0; k < 16; ++k) {
            lo16[k] = gf256_mul(coeff, static_cast<std::uint8_t>(k));
            hi16[k] = gf256_mul(coeff, static_cast<std::uint8_t>(k << 4));
        }
        if (n >= 32 && gf256_has_avx2()) { xor_scaled_avx2(dst, src, n, lo16, hi16); return; }
        xor_scaled_ssse3(dst, src, n, lo16, hi16);
        return;
    }
#endif
    const auto lut = make_gf256_mul_lut(coeff);
    for (std::size_t i = 0; i < n; ++i) dst[i] ^= lut[src[i]];
}

void xor_scaled_into(
    std::vector<std::uint8_t>& dst,
    const std::vector<std::uint8_t>& src,
    std::uint8_t coeff
) {
    xor_scaled_raw(dst.data(), src.data(), std::min(dst.size(), src.size()), coeff);
}

inline std::uint64_t fuse_murmur64(std::uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

inline std::uint64_t fuse_splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t fuse_mulhi64(std::uint64_t a, std::uint64_t b) {
    const std::uint64_t a_lo = a & 0xffffffffULL;
    const std::uint64_t a_hi = a >> 32;
    const std::uint64_t b_lo = b & 0xffffffffULL;
    const std::uint64_t b_hi = b >> 32;
    const std::uint64_t p0 = a_lo * b_lo;
    const std::uint64_t p1 = a_lo * b_hi;
    const std::uint64_t p2 = a_hi * b_lo;
    const std::uint64_t p3 = a_hi * b_hi;
    const std::uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

inline std::uint8_t fuse_fingerprint(std::uint64_t hash) {
    return static_cast<std::uint8_t>((hash * 0x9e3779b97f4a7c15ULL) >> 56);
}

inline void fuse_slots(
    std::uint64_t hash,
    std::uint32_t segment_length,
    std::uint32_t segment_length_mask,
    std::uint32_t segment_count_length,
    std::uint32_t& h0,
    std::uint32_t& h1,
    std::uint32_t& h2
) {
    const auto hi = static_cast<std::uint32_t>(fuse_mulhi64(hash, segment_count_length));
    h0 = hi;
    h1 = (hi + segment_length) ^ static_cast<std::uint32_t>((hash >> 18) & segment_length_mask);
    h2 = (hi + 2u * segment_length) ^ static_cast<std::uint32_t>(hash & segment_length_mask);
}

std::uint32_t fuse_calculate_segment_length(std::size_t size) {
    // Pure-integer thresholds matching floor(log(size) / log(3.33) + 2.25) for 3-wise Binary Fuse.
    if (size < 9) return 8;
    if (size < 28) return 16;
    if (size < 92) return 32;
    if (size < 304) return 64;
    if (size < 1010) return 128;
    if (size < 3363) return 256;
    if (size < 11198) return 512;
    if (size < 37287) return 1024;
    if (size < 124164) return 2048;
    if (size < 413464) return 4096;
    if (size < 1376833) return 8192;
    if (size < 4584851) return 16384;
    if (size < 15267550) return 32768;
    if (size < 50840942) return 65536;
    if (size < 169300337) return 131072;
    return 262144;
}

std::uint32_t fuse_initial_segment_count(std::size_t size, std::uint32_t segment_length) {
    // Interior capacity must exceed the 3-wise fuse peeling threshold (~1.124 * N)
    // plus finite-size margin for small N, plus 2 boundary segments.
    std::uint64_t permille = 1130;
    if (size < 100) permille = 1350;
    else if (size < 1000) permille = 1240;
    else if (size < 10000) permille = 1180;
    else if (size < 50000) permille = 1150;
    else if (size < 200000) permille = 1135;
    const std::uint64_t interior_slots = (static_cast<std::uint64_t>(size) * permille + 999ULL) / 1000ULL;
    std::uint64_t interior_segments = (interior_slots + segment_length - 1) / segment_length;
    if (interior_segments < 1) interior_segments = 1;
    return static_cast<std::uint32_t>(interior_segments + 2);
}

inline void zor_slots(
    std::uint64_t hash,
    std::uint32_t segment_length,
    std::uint32_t segment_length_mask,
    std::uint32_t segment_count_length,
    std::array<std::uint32_t, 5>& slots,
    std::uint8_t& fp
) {
    const std::uint64_t hash2 = fuse_splitmix64(hash);
    const auto hi = static_cast<std::uint32_t>(fuse_mulhi64(hash, segment_count_length));
    slots[0] = hi;
    slots[1] = (hi + segment_length) ^ static_cast<std::uint32_t>(hash & segment_length_mask);
    slots[2] = (hi + 2u * segment_length) ^ static_cast<std::uint32_t>(hash2 & segment_length_mask);
    slots[3] = (hi + 3u * segment_length) ^ static_cast<std::uint32_t>((hash2 >> 18) & segment_length_mask);
    slots[4] = (hi + 4u * segment_length) ^ static_cast<std::uint32_t>((hash2 >> 36) & segment_length_mask);
    fp = static_cast<std::uint8_t>(hash2 >> 56);
}

std::uint32_t zor_calculate_segment_length(std::size_t size) {
    if (size < 32) return 4;
    if (size < 200) return 8;
    if (size < 600) return 32;
    if (size < 2500) return 64;
    if (size < 16000) return 128;
    if (size < 60000) return 256;
    if (size < 250000) return 512;
    if (size < 1000000) return 1024;
    if (size < 4000000) return 2048;
    if (size < 16000000) return 4096;
    if (size < 64000000) return 8192;
    return 16384;
}

std::uint32_t zor_initial_segment_count(std::size_t size, std::uint32_t segment_length) {
    // Interior capacity tuned just above the 5-wise spatially-coupled peeling threshold (~1.0076 * N)
    // plus finite-size margin for small/medium N, plus 4 boundary segments.
    std::uint64_t permille = 1020;
    if (size < 100) permille = 1020;
    else if (size < 20000) permille = 1045;
    else if (size < 250000) permille = 1035;
    else if (size < 1000000) permille = 1025;
    const std::uint64_t interior_slots = (static_cast<std::uint64_t>(size) * permille + 999ULL) / 1000ULL;
    std::uint64_t interior_segments = (interior_slots + segment_length - 1u) / segment_length;
    if (interior_segments < 1) interior_segments = 1;
    const std::uint64_t total_segments = interior_segments + 4ULL;
    if (total_segments > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZorFilter8 segment count exceeds u32 limit");
    }
    return static_cast<std::uint32_t>(total_segments);
}

void fuse_append_u32_be(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
}

void fuse_append_u64_be(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
}

std::uint32_t fuse_read_u32_be(std::span<const std::uint8_t> raw, std::size_t& pos) {
    if (pos + 4 > raw.size()) throw std::runtime_error("truncated BinaryFuse8 u32");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value = (value << 8) | raw[pos++];
    return value;
}

std::uint64_t fuse_read_u64_be(std::span<const std::uint8_t> raw, std::size_t& pos) {
    if (pos + 8 > raw.size()) throw std::runtime_error("truncated BinaryFuse8 u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value = (value << 8) | raw[pos++];
    return value;
}

}  // namespace

std::size_t lrc_local_a_count(std::size_t data_count) {
    if (data_count < 2 || data_count > kLrcMaxData) {
        throw std::runtime_error("LRC data_count must be in 2..12");
    }
    return (data_count + 1) / 2;
}

std::uint8_t lrc_alpha(std::size_t index, std::size_t data_count) {
    const std::size_t a = lrc_local_a_count(data_count);
    if (index >= data_count) throw std::runtime_error("LRC chunk index out of range");
    // Orthogonal 4-bit GF(2) subspaces in GF(256):
    //   Group A: {0x01..0x06} -> pairwise XORs lie in lower nibble {0x01..0x07}
    //   Group B: {0x10..0x60} -> pairwise XORs lie in upper nibble {0x10..0x70}
    // This guarantees distinct non-zero alphas AND (a_x ^ a_y) != (a_u ^ a_v) for all x!=y in A, u!=v in B,
    // making all 1-, 2-, 3-erasure and all (2+2)/(3+1)/(1+3) 4-erasure systems non-singular over GF(256).
    if (index < a) return static_cast<std::uint8_t>(index + 1);
    return static_cast<std::uint8_t>((index - a + 1) << 4);
}

LrcParities lrc_encode(const std::vector<std::vector<std::uint8_t>>& payloads) {
    const std::size_t k = payloads.size();
    const std::size_t a = lrc_local_a_count(k);
    std::size_t width = 0;
    for (const auto& payload : payloads) width = std::max(width, payload.size());

    LrcParities out;
    out.data_count = k;
    out.local_a_count = a;
    out.width = width;
    out.l0.assign(width, 0);
    out.l1.assign(width, 0);
    out.g0.assign(width, 0);
    out.g1.assign(width, 0);

    for (std::size_t i = 0; i < k; ++i) {
        const auto& payload = payloads[i];
        const auto alpha = lrc_alpha(i, k);
        const auto alpha2 = gf256_mul(alpha, alpha);
        xor_scaled_into(i < a ? out.l0 : out.l1, payload, 1);
        xor_scaled_into(out.g0, payload, alpha);
        xor_scaled_into(out.g1, payload, alpha2);
    }
    return out;
}

LrcRecoveryResult lrc_recover(
    const std::vector<std::optional<std::vector<std::uint8_t>>>& data_chunks,
    const std::optional<std::vector<std::uint8_t>>& l0,
    const std::optional<std::vector<std::uint8_t>>& l1,
    const std::optional<std::vector<std::uint8_t>>& g0,
    const std::optional<std::vector<std::uint8_t>>& g1,
    const std::vector<std::size_t>& expected_sizes
) {
    const std::size_t k = data_chunks.size();
    const std::size_t a = lrc_local_a_count(k);
    if (expected_sizes.size() != k) {
        throw std::runtime_error("LRC expected_sizes length mismatch");
    }

    std::size_t width = 0;
    for (std::size_t i = 0; i < k; ++i) {
        width = std::max(width, expected_sizes[i]);
        if (data_chunks[i].has_value()) width = std::max(width, data_chunks[i]->size());
    }
    for (const auto* parity : {&l0, &l1, &g0, &g1}) {
        if (parity->has_value()) width = std::max(width, (*parity)->size());
    }

    std::vector<std::optional<std::vector<std::uint8_t>>> working = data_chunks;
    std::vector<bool> data_touched(k, false);
    std::array<bool, 4> parity_touched = {false, false, false, false};

    LrcRecoveryResult result;

    // Phase 1: Local repair fast path (reads only r <= 6 chunks per single-erasure local half).
    auto try_local_half = [&](std::size_t begin, std::size_t end, const std::optional<std::vector<std::uint8_t>>& local_parity, std::size_t parity_slot) {
        if (!local_parity.has_value()) return;
        std::size_t missing_count = 0;
        std::size_t missing_idx = 0;
        for (std::size_t i = begin; i < end; ++i) {
            if (!working[i].has_value()) {
                ++missing_count;
                missing_idx = i;
            }
        }
        if (missing_count != 1) return;
        std::vector<std::uint8_t> recovered(width, 0);
        const std::size_t copy_n = std::min(width, local_parity->size());
        std::copy_n(local_parity->begin(), copy_n, recovered.begin());
        parity_touched[parity_slot] = true;
        for (std::size_t i = begin; i < end; ++i) {
            if (i == missing_idx) continue;
            data_touched[i] = true;
            xor_scaled_into(recovered, *working[i], 1);
        }
        recovered.resize(expected_sizes[missing_idx]);
        working[missing_idx] = recovered;
        result.recovered_data[missing_idx] = std::move(recovered);
        result.used_local_repair = true;
    };

    try_local_half(0, a, l0, 0);
    try_local_half(a, k, l1, 1);

    std::vector<std::size_t> missing;
    for (std::size_t i = 0; i < k; ++i) {
        if (!working[i].has_value()) missing.push_back(i);
    }

    if (!missing.empty()) {
        const std::size_t m = missing.size();
        if (m > 4) throw std::runtime_error("LRC erasure pattern has more than 4 missing data chunks");

        struct Equation {
            std::array<std::uint8_t, 4> coeffs{};
            std::vector<std::uint8_t> rhs;
            std::size_t parity_slot = 0;
        };
        std::vector<Equation> eqs;
        eqs.reserve(4);

        auto add_equation = [&](const std::optional<std::vector<std::uint8_t>>& parity, std::size_t slot) {
            if (!parity.has_value()) return;
            Equation eq;
            eq.parity_slot = slot;
            bool touches_missing = false;
            for (std::size_t col = 0; col < m; ++col) {
                const std::size_t idx = missing[col];
                std::uint8_t c = 0;
                if (slot == 0) c = idx < a ? 1 : 0;
                else if (slot == 1) c = idx >= a ? 1 : 0;
                else if (slot == 2) c = lrc_alpha(idx, k);
                else {
                    const auto al = lrc_alpha(idx, k);
                    c = gf256_mul(al, al);
                }
                eq.coeffs[col] = c;
                if (c != 0) touches_missing = true;
            }
            if (!touches_missing) return;
            eq.rhs.assign(width, 0);
            const std::size_t copy_n = std::min(width, parity->size());
            std::copy_n(parity->begin(), copy_n, eq.rhs.begin());
            parity_touched[slot] = true;
            for (std::size_t idx = 0; idx < k; ++idx) {
                if (!working[idx].has_value()) continue;
                std::uint8_t c = 0;
                if (slot == 0) c = idx < a ? 1 : 0;
                else if (slot == 1) c = idx >= a ? 1 : 0;
                else if (slot == 2) c = lrc_alpha(idx, k);
                else {
                    const auto al = lrc_alpha(idx, k);
                    c = gf256_mul(al, al);
                }
                if (c != 0) {
                    data_touched[idx] = true;
                    xor_scaled_into(eq.rhs, *working[idx], c);
                }
            }
            eqs.push_back(std::move(eq));
        };

        add_equation(l0, 0);
        add_equation(l1, 1);
        add_equation(g0, 2);
        add_equation(g1, 3);

        if (eqs.size() < m) {
            throw std::runtime_error("LRC erasure pattern lacks sufficient parity equations");
        }

        // Gaussian elimination over GF(256) on augmented matrix [A | I] (R x (m + R))
        // to select m linearly independent equations and invert the m x m submatrix once.
        const std::size_t R = eqs.size();
        std::array<std::array<std::uint8_t, 8>, 4> aug{};
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < m; ++c) aug[r][c] = eqs[r].coeffs[c];
            aug[r][m + r] = 1;
        }

        std::size_t pivot_row = 0;
        for (std::size_t col = 0; col < m && pivot_row < R; ++col) {
            std::size_t sel = R;
            for (std::size_t r = pivot_row; r < R; ++r) {
                if (aug[r][col] != 0) {
                    sel = r;
                    break;
                }
            }
            if (sel == R) {
                throw std::runtime_error("LRC erasure pattern is singular over GF(256)");
            }
            if (sel != pivot_row) std::swap(aug[sel], aug[pivot_row]);
            const std::uint8_t inv = gf256_div(1, aug[pivot_row][col]);
            for (std::size_t c = col; c < m + R; ++c) {
                aug[pivot_row][c] = gf256_mul(aug[pivot_row][c], inv);
            }
            for (std::size_t r = 0; r < R; ++r) {
                if (r == pivot_row || aug[r][col] == 0) continue;
                const std::uint8_t factor = aug[r][col];
                for (std::size_t c = col; c < m + R; ++c) {
                    aug[r][c] ^= gf256_mul(factor, aug[pivot_row][c]);
                }
            }
            ++pivot_row;
        }
        if (pivot_row < m) {
            throw std::runtime_error("LRC erasure pattern is underdetermined over GF(256)");
        }

        // Now row `r` (0 <= r < m) satisfies: X[r] = sum_{e=0..R-1} aug[r][m + e] * eqs[e].rhs
        for (std::size_t r = 0; r < m; ++r) {
            std::vector<std::uint8_t> recovered(width, 0);
            for (std::size_t e = 0; e < R; ++e) {
                const std::uint8_t coeff = aug[r][m + e];
                if (coeff != 0) xor_scaled_into(recovered, eqs[e].rhs, coeff);
            }
            const std::size_t idx = missing[r];
            recovered.resize(expected_sizes[idx]);
            result.recovered_data[idx] = std::move(recovered);
        }
    }

    std::size_t touched = 0;
    for (bool b : data_touched) if (b) ++touched;
    for (bool b : parity_touched) if (b) ++touched;
    result.chunks_read = touched;
    return result;
}

std::uint64_t binary_fuse_hash_term(std::string_view term) {
    std::uint64_t h = 0x517cc1b727220a95ULL ^ (static_cast<std::uint64_t>(term.size()) * 0x9e3779b97f4a7c15ULL);
    std::size_t i = 0;
    while (i + 8 <= term.size()) {
        std::uint64_t word = 0;
        for (int b = 0; b < 8; ++b) {
            word |= static_cast<std::uint64_t>(static_cast<unsigned char>(term[i + static_cast<std::size_t>(b)])) << (b * 8);
        }
        h = fuse_murmur64(h ^ word);
        i += 8;
    }
    if (i < term.size()) {
        std::uint64_t tail = 0;
        for (std::size_t b = 0; i + b < term.size(); ++b) {
            tail |= static_cast<std::uint64_t>(static_cast<unsigned char>(term[i + b])) << (b * 8);
        }
        h = fuse_murmur64(h ^ tail);
    }
    return fuse_murmur64(h);
}

BinaryFuse8 BinaryFuse8::build(std::span<const std::uint64_t> keys) {
    BinaryFuse8 filter;
    if (keys.empty()) return filter;

    std::vector<std::uint64_t> unique_keys(keys.begin(), keys.end());
    std::sort(unique_keys.begin(), unique_keys.end());
    unique_keys.erase(std::unique(unique_keys.begin(), unique_keys.end()), unique_keys.end());
    const std::size_t n = unique_keys.size();

    std::uint32_t seg_len = fuse_calculate_segment_length(n);
    std::uint32_t seg_cnt = fuse_initial_segment_count(n, seg_len);
    std::vector<std::uint64_t> reverse_order(n);
    std::vector<std::uint8_t> reverse_h(n);

    constexpr std::uint64_t kMaxSeedsPerSize = 32;
    constexpr std::uint32_t kMaxSizeBumps = 16;

    for (std::uint32_t bump = 0; bump <= kMaxSizeBumps; ++bump) {
        const std::uint32_t seg_mask = seg_len - 1;
        const std::uint32_t seg_cnt_len = (seg_cnt - 2) * seg_len;
        const std::uint32_t array_len = seg_cnt * seg_len;

        std::vector<std::uint32_t> t2count(array_len, 0);
        std::vector<std::uint64_t> t2hash(array_len, 0);
        std::vector<std::uint32_t> alone;
        alone.reserve(array_len);

        for (std::uint64_t attempt = 0; attempt < kMaxSeedsPerSize; ++attempt) {
            const std::uint64_t seed = fuse_splitmix64(0x48424633ULL + bump * 1024ULL + attempt);
            std::fill(t2count.begin(), t2count.end(), 0);
            std::fill(t2hash.begin(), t2hash.end(), 0);
            alone.clear();

            for (const std::uint64_t key : unique_keys) {
                const std::uint64_t hash = fuse_murmur64(key + seed);
                std::uint32_t h0 = 0, h1 = 0, h2 = 0;
                fuse_slots(hash, seg_len, seg_mask, seg_cnt_len, h0, h1, h2);
                ++t2count[h0];
                t2hash[h0] ^= hash;
                ++t2count[h1];
                t2hash[h1] ^= hash;
                ++t2count[h2];
                t2hash[h2] ^= hash;
            }

            for (std::uint32_t i = 0; i < array_len; ++i) {
                if (t2count[i] == 1) alone.push_back(i);
            }

            std::size_t stack_size = 0;
            while (!alone.empty()) {
                const std::uint32_t idx = alone.back();
                alone.pop_back();
                if (t2count[idx] != 1) continue;
                const std::uint64_t hash = t2hash[idx];
                std::uint32_t h0 = 0, h1 = 0, h2 = 0;
                fuse_slots(hash, seg_len, seg_mask, seg_cnt_len, h0, h1, h2);
                std::uint8_t found = 0;
                if (idx == h1) found = 1;
                else if (idx == h2) found = 2;
                reverse_order[stack_size] = hash;
                reverse_h[stack_size] = found;
                ++stack_size;

                if (--t2count[h0] == 1) alone.push_back(h0);
                t2hash[h0] ^= hash;
                if (--t2count[h1] == 1) alone.push_back(h1);
                t2hash[h1] ^= hash;
                if (--t2count[h2] == 1) alone.push_back(h2);
                t2hash[h2] ^= hash;
            }

            if (stack_size == n) {
                filter.seed = seed;
                filter.segment_length = seg_len;
                filter.segment_length_mask = seg_mask;
                filter.segment_count = seg_cnt;
                filter.segment_count_length = seg_cnt_len;
                filter.fingerprints.assign(array_len, 0);

                for (std::size_t rev = n; rev > 0; --rev) {
                    const std::size_t i = rev - 1;
                    const std::uint64_t hash = reverse_order[i];
                    const std::uint8_t found = reverse_h[i];
                    std::uint32_t h0 = 0, h1 = 0, h2 = 0;
                    fuse_slots(hash, seg_len, seg_mask, seg_cnt_len, h0, h1, h2);
                    const std::uint8_t fp = fuse_fingerprint(hash);
                    if (found == 0) {
                        filter.fingerprints[h0] = static_cast<std::uint8_t>(fp ^ filter.fingerprints[h1] ^ filter.fingerprints[h2]);
                    } else if (found == 1) {
                        filter.fingerprints[h1] = static_cast<std::uint8_t>(fp ^ filter.fingerprints[h0] ^ filter.fingerprints[h2]);
                    } else {
                        filter.fingerprints[h2] = static_cast<std::uint8_t>(fp ^ filter.fingerprints[h0] ^ filter.fingerprints[h1]);
                    }
                }
                return filter;
            }
        }
        ++seg_cnt;
    }
    throw std::runtime_error("BinaryFuse8 construction failed to peel key set");
}

BinaryFuse8 BinaryFuse8::build_terms(const std::vector<std::string>& terms) {
    std::vector<std::uint64_t> hashes;
    hashes.reserve(terms.size());
    for (const auto& term : terms) hashes.push_back(binary_fuse_hash_term(term));
    return build(hashes);
}

bool BinaryFuse8::contains_hash(std::uint64_t key) const {
    if (fingerprints.empty()) return false;
    const std::uint64_t hash = fuse_murmur64(key + seed);
    std::uint32_t h0 = 0, h1 = 0, h2 = 0;
    fuse_slots(hash, segment_length, segment_length_mask, segment_count_length, h0, h1, h2);
    const std::uint8_t fp = fuse_fingerprint(hash);
    return static_cast<std::uint8_t>(fingerprints[h0] ^ fingerprints[h1] ^ fingerprints[h2]) == fp;
}

std::vector<std::uint8_t> BinaryFuse8::serialize() const {
    if (fingerprints.empty()) return {};
    // Format (33 + array_length bytes):
    //   4B "HBF3" | u8 version(1) | u64_be seed | u32_be segment_length |
    //   u32_be segment_count | u32_be array_length | [array_length B fingerprints] |
    //   u32_be total_size | 4B "3FBH"
    const auto array_len = static_cast<std::uint32_t>(fingerprints.size());
    const auto total_size = static_cast<std::uint32_t>(33U + array_len);
    std::vector<std::uint8_t> out;
    out.reserve(total_size);
    out.push_back('H'); out.push_back('B'); out.push_back('F'); out.push_back('3');
    out.push_back(1);
    fuse_append_u64_be(out, seed);
    fuse_append_u32_be(out, segment_length);
    fuse_append_u32_be(out, segment_count);
    fuse_append_u32_be(out, array_len);
    out.insert(out.end(), fingerprints.begin(), fingerprints.end());
    fuse_append_u32_be(out, total_size);
    out.push_back('3'); out.push_back('F'); out.push_back('B'); out.push_back('H');
    return out;
}

BinaryFuse8 BinaryFuse8::deserialize(std::span<const std::uint8_t> raw) {
    if (raw.size() < 33) throw std::runtime_error("truncated BinaryFuse8 payload");
    if (raw[0] != 'H' || raw[1] != 'B' || raw[2] != 'F' || raw[3] != '3') {
        throw std::runtime_error("missing BinaryFuse8 start magic");
    }
    if (raw[raw.size() - 4] != '3' || raw[raw.size() - 3] != 'F' ||
        raw[raw.size() - 2] != 'B' || raw[raw.size() - 1] != 'H') {
        throw std::runtime_error("missing BinaryFuse8 end magic");
    }
    std::size_t pos = 4;
    const std::uint8_t version = raw[pos++];
    if (version != 1) throw std::runtime_error("unsupported BinaryFuse8 version");
    BinaryFuse8 out;
    out.seed = fuse_read_u64_be(raw, pos);
    out.segment_length = fuse_read_u32_be(raw, pos);
    out.segment_count = fuse_read_u32_be(raw, pos);
    const std::uint32_t array_len = fuse_read_u32_be(raw, pos);
    if (out.segment_length < 4 || out.segment_length > 262144 ||
        (out.segment_length & (out.segment_length - 1)) != 0 ||
        out.segment_count < 3) {
        throw std::runtime_error("invalid BinaryFuse8 geometry");
    }
    const std::uint64_t expected_len = static_cast<std::uint64_t>(out.segment_length) * static_cast<std::uint64_t>(out.segment_count);
    if (expected_len != array_len || raw.size() != 33ULL + array_len) {
        throw std::runtime_error("BinaryFuse8 array length mismatch");
    }
    out.segment_length_mask = out.segment_length - 1;
    out.segment_count_length = (out.segment_count - 2) * out.segment_length;
    out.fingerprints.assign(raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + array_len));
    pos += array_len;
    const std::uint32_t total_size = fuse_read_u32_be(raw, pos);
    if (total_size != raw.size()) throw std::runtime_error("BinaryFuse8 trailer size mismatch");
    return out;
}

ZorFilter8 ZorFilter8::build(std::span<const std::uint64_t> keys) {
    ZorFilter8 filter;
    if (keys.empty()) return filter;

    std::vector<std::uint64_t> unique_keys(keys.begin(), keys.end());
    std::sort(unique_keys.begin(), unique_keys.end());
    unique_keys.erase(std::unique(unique_keys.begin(), unique_keys.end()), unique_keys.end());
    const std::size_t n = unique_keys.size();
    if (n > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max() / 5u)) {
        throw std::runtime_error("ZorFilter8 key count exceeds u32 edge limit");
    }
    const auto n_u32 = static_cast<std::uint32_t>(n);

    const std::uint32_t seg_len = zor_calculate_segment_length(n);
    const std::uint32_t seg_cnt = zor_initial_segment_count(n, seg_len);
    const std::uint32_t seg_mask = seg_len - 1u;
    const std::uint64_t array_len_64 = static_cast<std::uint64_t>(seg_cnt) * static_cast<std::uint64_t>(seg_len);
    if (array_len_64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZorFilter8 array length exceeds u32 limit");
    }
    const auto array_len = static_cast<std::uint32_t>(array_len_64);
    const std::uint32_t seg_cnt_len = (seg_cnt - 4u) * seg_len;
    const std::uint64_t seed = fuse_splitmix64(0x485a5231ULL);

    constexpr std::uint32_t kNoEdge = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::array<std::uint32_t, 5>> key_slots(n);
    std::vector<std::uint8_t> key_fp(n, 0);
    std::vector<std::uint8_t> active(n, 1);
    std::vector<std::uint32_t> deg(array_len, 0);
    std::vector<std::uint32_t> xor_idx(array_len, 0);
    std::vector<std::uint32_t> bucket_head(array_len, kNoEdge);
    std::vector<std::uint32_t> next_edge(n * 5u, kNoEdge);

    for (std::uint32_t k = 0; k < n_u32; ++k) {
        const std::uint64_t hash = fuse_murmur64(unique_keys[k] + seed);
        zor_slots(hash, seg_len, seg_mask, seg_cnt_len, key_slots[k], key_fp[k]);
        for (std::uint32_t j = 0; j < 5u; ++j) {
            const std::uint32_t b = key_slots[k][j];
            ++deg[b];
            xor_idx[b] ^= k;
            const std::uint32_t e = k * 5u + j;
            next_edge[e] = bucket_head[b];
            bucket_head[b] = e;
        }
    }

    std::vector<std::uint32_t> alone;
    alone.reserve(array_len);
    for (std::uint32_t b = 0; b < array_len; ++b) {
        if (deg[b] == 1u) alone.push_back(b);
    }

    std::vector<std::uint32_t> peel_key;
    std::vector<std::uint8_t> peel_slot;
    peel_key.reserve(n);
    peel_slot.reserve(n);
    std::vector<std::uint64_t> overflow;

    const auto remove_key = [&](std::uint32_t k) {
        active[k] = 0;
        for (std::uint32_t j = 0; j < 5u; ++j) {
            const std::uint32_t b = key_slots[k][j];
            xor_idx[b] ^= k;
            if (--deg[b] == 1u) alone.push_back(b);
        }
    };

    std::uint32_t front = 0;
    while (peel_key.size() + overflow.size() < n) {
        while (!alone.empty()) {
            const std::uint32_t b = alone.back();
            alone.pop_back();
            if (deg[b] != 1u) continue;
            const std::uint32_t k = xor_idx[b];
            std::uint8_t found = 0;
            for (std::uint8_t j = 0; j < 5; ++j) {
                if (key_slots[k][j] == b) {
                    found = j;
                    break;
                }
            }
            peel_key.push_back(k);
            peel_slot.push_back(found);
            remove_key(k);
        }
        if (peel_key.size() + overflow.size() >= n) break;

        // Deterministic peeling-front abandonment: break the 2-core right at the active wave front.
        while (front < array_len && deg[front] == 0u) ++front;
        if (front >= array_len) {
            throw std::runtime_error("ZorFilter8 internal peeling invariant violated");
        }
        const std::uint32_t win_end = (array_len - front > 2u * seg_len) ? (front + 2u * seg_len) : array_len;
        std::uint32_t chosen_b = front;
        std::uint32_t best_deg = deg[front];
        for (std::uint32_t b = front; b < win_end; ++b) {
            const std::uint32_t d = deg[b];
            if (d >= 2u && d < best_deg) {
                best_deg = d;
                chosen_b = b;
            }
            if (best_deg == 2u) break;
        }

        std::uint32_t chosen_k = kNoEdge;
        int best_score = -1;
        for (std::uint32_t e = bucket_head[chosen_b]; e != kNoEdge; e = next_edge[e]) {
            const std::uint32_t k = e / 5u;
            if (active[k] == 0u) continue;
            int score = 0;
            for (std::uint32_t j = 0; j < 5u; ++j) {
                if (deg[key_slots[k][j]] == 2u) ++score;
            }
            if (score > best_score) {
                best_score = score;
                chosen_k = k;
            }
        }
        if (chosen_k == kNoEdge) {
            throw std::runtime_error("ZorFilter8 internal active key lookup failed");
        }
        overflow.push_back(unique_keys[chosen_k]);
        remove_key(chosen_k);
    }

    filter.seed = seed;
    filter.segment_length = seg_len;
    filter.segment_length_mask = seg_mask;
    filter.segment_count = seg_cnt;
    filter.segment_count_length = seg_cnt_len;
    filter.fingerprints.assign(array_len, 0);

    for (std::size_t rev = peel_key.size(); rev > 0; --rev) {
        const std::size_t idx = rev - 1;
        const std::uint32_t k = peel_key[idx];
        const std::uint8_t found = peel_slot[idx];
        const auto& s = key_slots[k];
        std::uint8_t val = key_fp[k];
        for (std::uint8_t j = 0; j < 5; ++j) {
            if (j != found) val = static_cast<std::uint8_t>(val ^ filter.fingerprints[s[j]]);
        }
        filter.fingerprints[s[found]] = val;
    }

    std::sort(overflow.begin(), overflow.end());
    filter.overflow = std::move(overflow);
    return filter;
}

ZorFilter8 ZorFilter8::build_terms(const std::vector<std::string>& terms) {
    std::vector<std::uint64_t> hashes;
    hashes.reserve(terms.size());
    for (const auto& term : terms) hashes.push_back(binary_fuse_hash_term(term));
    return build(hashes);
}

bool ZorFilter8::contains_hash(std::uint64_t key) const {
    if (fingerprints.empty()) return false;
    const std::uint64_t hash = fuse_murmur64(key + seed);
    std::array<std::uint32_t, 5> slots{};
    std::uint8_t fp = 0;
    zor_slots(hash, segment_length, segment_length_mask, segment_count_length, slots, fp);
    const auto x = static_cast<std::uint8_t>(
        fingerprints[slots[0]] ^
        fingerprints[slots[1]] ^
        fingerprints[slots[2]] ^
        fingerprints[slots[3]] ^
        fingerprints[slots[4]]
    );
    if (x == fp) return true;
    return std::binary_search(overflow.begin(), overflow.end(), key);
}

std::vector<std::uint8_t> ZorFilter8::serialize() const {
    if (fingerprints.empty()) return {};
    // Format (37 + array_len + overflow_count * 8 bytes):
    //   4B "HZR1" | u8 version(1) | u64_be seed | u32_be seg_len | u32_be seg_cnt |
    //   u32_be array_len | u32_be overflow_count | [array_len B fingerprints] |
    //   [overflow_count * 8 B u64_be sorted overflow keys] | u32_be total_size | 4B "1RZH"
    if (fingerprints.size() > std::numeric_limits<std::uint32_t>::max() ||
        overflow.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZorFilter8 payload exceeds u32 count limit");
    }
    const auto array_len = static_cast<std::uint32_t>(fingerprints.size());
    const auto overflow_count = static_cast<std::uint32_t>(overflow.size());
    const std::uint64_t total_size_64 =
        37ULL + static_cast<std::uint64_t>(array_len) + static_cast<std::uint64_t>(overflow_count) * 8ULL;
    if (total_size_64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZorFilter8 serialized size exceeds u32 limit");
    }
    const auto total_size = static_cast<std::uint32_t>(total_size_64);

    std::vector<std::uint8_t> out;
    out.reserve(total_size);
    out.push_back('H'); out.push_back('Z'); out.push_back('R'); out.push_back('1');
    out.push_back(1);
    fuse_append_u64_be(out, seed);
    fuse_append_u32_be(out, segment_length);
    fuse_append_u32_be(out, segment_count);
    fuse_append_u32_be(out, array_len);
    fuse_append_u32_be(out, overflow_count);
    out.insert(out.end(), fingerprints.begin(), fingerprints.end());
    for (const std::uint64_t key : overflow) fuse_append_u64_be(out, key);
    fuse_append_u32_be(out, total_size);
    out.push_back('1'); out.push_back('R'); out.push_back('Z'); out.push_back('H');
    return out;
}

ZorFilter8 ZorFilter8::deserialize(std::span<const std::uint8_t> raw) {
    if (raw.size() < 37) throw std::runtime_error("truncated ZorFilter8 payload");
    if (raw[0] != 'H' || raw[1] != 'Z' || raw[2] != 'R' || raw[3] != '1') {
        throw std::runtime_error("missing ZorFilter8 start magic");
    }
    if (raw[raw.size() - 4] != '1' || raw[raw.size() - 3] != 'R' ||
        raw[raw.size() - 2] != 'Z' || raw[raw.size() - 1] != 'H') {
        throw std::runtime_error("missing ZorFilter8 end magic");
    }
    std::size_t pos = 4;
    const std::uint8_t version = raw[pos++];
    if (version != 1) throw std::runtime_error("unsupported ZorFilter8 version");
    ZorFilter8 out;
    out.seed = fuse_read_u64_be(raw, pos);
    out.segment_length = fuse_read_u32_be(raw, pos);
    out.segment_count = fuse_read_u32_be(raw, pos);
    const std::uint32_t array_len = fuse_read_u32_be(raw, pos);
    const std::uint32_t overflow_count = fuse_read_u32_be(raw, pos);
    if (out.segment_length < 4u || out.segment_length > 262144u ||
        (out.segment_length & (out.segment_length - 1u)) != 0u ||
        out.segment_count < 5u) {
        throw std::runtime_error("invalid ZorFilter8 geometry");
    }
    const std::uint64_t expected_len =
        static_cast<std::uint64_t>(out.segment_length) * static_cast<std::uint64_t>(out.segment_count);
    if (expected_len != array_len || expected_len == 0ULL || expected_len > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ZorFilter8 array length mismatch");
    }
    const std::uint64_t body_bytes = static_cast<std::uint64_t>(raw.size()) - 37ULL;
    const std::uint64_t overflow_bytes = static_cast<std::uint64_t>(overflow_count) * 8ULL;
    if (static_cast<std::uint64_t>(array_len) > body_bytes ||
        overflow_bytes != body_bytes - static_cast<std::uint64_t>(array_len)) {
        throw std::runtime_error("ZorFilter8 payload length mismatch");
    }
    out.segment_length_mask = out.segment_length - 1u;
    out.segment_count_length = (out.segment_count - 4u) * out.segment_length;
    out.fingerprints.assign(
        raw.begin() + static_cast<std::ptrdiff_t>(pos),
        raw.begin() + static_cast<std::ptrdiff_t>(pos + array_len)
    );
    pos += array_len;
    out.overflow.reserve(overflow_count);
    for (std::uint32_t i = 0; i < overflow_count; ++i) {
        const std::uint64_t key = fuse_read_u64_be(raw, pos);
        if (i != 0u && key <= out.overflow.back()) {
            throw std::runtime_error("ZorFilter8 overflow keys are not strictly ascending");
        }
        out.overflow.push_back(key);
    }
    const std::uint32_t total_size = fuse_read_u32_be(raw, pos);
    if (total_size != raw.size() || pos + 4 != raw.size()) {
        throw std::runtime_error("ZorFilter8 trailer size mismatch");
    }
    return out;
}

json exact_archive_contract(int file_count, int chunk_count, const std::string& merkle_root, bool encrypted) {
    return {
        {"text", "exact"},
        {"binary", "exact"},
        {"metadata", "preserved"},
        {"images", "exact-if-present"},
        {"audio", "exact-if-present"},
        {"media_previews", "labeled-non-original-if-present"},
        {"encryption", encrypted ? "AES-256-GCM-per-chunk" : "none"},
        {"generative_layers", "none"},
        {"verification", {
            {"file_count", file_count},
            {"chunk_count", chunk_count},
            {"merkle_root", merkle_root},
            {"receipt_type", "sha256-merkle-l4-exact"},
        }},
    };
}

std::vector<std::string> validate_exact_contract(const json& metadata) {
    std::vector<std::string> errors;
    if (!metadata.contains("contract") || !metadata["contract"].is_object()) return {"missing contract block"};
    const auto& contract = metadata["contract"];
    if (contract.value("text", "") != "exact") errors.push_back("contract text guarantee is not exact");
    if (contract.value("binary", "") != "exact") errors.push_back("contract binary guarantee is not exact");
    if (contract.value("generative_layers", "") != "none") errors.push_back("contract allows generative layers in exact archive profile");
    if (metadata.contains("manifest") && metadata["manifest"].contains("files") && metadata["manifest"]["files"].is_array()) {
        for (const auto& file : metadata["manifest"]["files"]) {
            if (file.value("fidelity", "") != "L4") errors.push_back(file.value("path", "<unknown>") + ": non-L4 fidelity in exact contract");
        }
    }
    return errors;
}

json build_dataset_manifest(const std::vector<FileEntry>& file_entries) {
    std::map<std::string, std::vector<json>> roles;
    std::map<std::string, std::vector<std::string>> by_hash;
    std::map<std::string, std::vector<std::string>> by_near_key;
    std::uint64_t total_size = 0;
    auto entries = file_entries;
    std::sort(entries.begin(), entries.end(), [](const FileEntry& a, const FileEntry& b) { return a.path < b.path; });
    for (const auto& entry : entries) {
        const auto role = dataset_role(entry.path);
        roles[role].push_back(file_record(entry));
        by_hash[entry.sha256].push_back(entry.path);
        by_near_key[near_key(entry.path)].push_back(entry.path);
        total_size += entry.size;
    }
    json duplicate_groups = json::array();
    for (auto& [_, paths] : by_hash) {
        if (paths.size() > 1) {
            std::sort(paths.begin(), paths.end());
            duplicate_groups.push_back(paths);
        }
    }
    json near_duplicate_candidates = json::array();
    for (auto& [_, paths] : by_near_key) {
        if (paths.size() > 1) {
            std::sort(paths.begin(), paths.end());
            near_duplicate_candidates.push_back(paths);
        }
    }
    json role_json = json::object();
    for (const auto& [role, records] : roles) role_json[role] = records;
    return {
        {"kind", "dataset-profile-v1"},
        {"contract", "task-preserving-by-exact-L4-roundtrip; labels exact; no lossy near-duplicate collapse"},
        {"file_count", entries.size()},
        {"total_size", total_size},
        {"sample_count", roles["sample"].size()},
        {"label_file_count", roles["label"].size()},
        {"duplicate_content_groups", duplicate_groups},
        {"near_duplicate_candidates", near_duplicate_candidates},
        {"rare_edge_policy", "all files pinned to L4 exact in prototype"},
        {"roles", role_json},
    };
}

json build_checkpoint_manifest(const std::vector<FileEntry>& file_entries) {
    std::map<std::string, std::vector<json>> roles;
    std::uint64_t total_size = 0;
    auto entries = file_entries;
    std::sort(entries.begin(), entries.end(), [](const FileEntry& a, const FileEntry& b) { return a.path < b.path; });
    for (const auto& entry : entries) {
        const auto role = checkpoint_role(entry.path);
        roles[role].push_back(file_record(entry));
        total_size += entry.size;
    }
    json summary = json::object();
    json files = json::object();
    for (const auto& [role, records] : roles) {
        std::uint64_t bytes = 0;
        for (const auto& record : records) bytes += record.value("size", 0ULL);
        summary[role] = {{"files", records.size()}, {"bytes", bytes}};
        files[role] = records;
    }
    return {
        {"kind", "checkpoint-profile-v1"},
        {"contract", "exact checkpoint bytes; optimizer state optional and preserved if present"},
        {"file_count", entries.size()},
        {"total_size", total_size},
        {"weight_file_count", roles["weight"].size()},
        {"config_file_count", roles["config"].size()},
        {"optimizer_state_file_count", roles["optimizer-state"].size()},
        {"quantization_recipe_file_count", roles["quantization-recipe"].size()},
        {"role_summary", summary},
        {"files", files},
    };
}

std::optional<json> build_context(const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& entries) {
    std::vector<std::string> sections;
    std::size_t text_count = 0;
    std::size_t media_count = 0;
    for (const auto& [path, data] : entries) {
        if (is_media_path(path)) {
            const auto tokens = tokenize_text(path_stem(path));
            std::ostringstream caption;
            caption << "media " << path << ": ";
            if (tokens.empty()) {
                caption << stem_lower(path);
            } else {
                for (std::size_t i = 0; i < tokens.size(); ++i) {
                    if (i != 0) caption << ' ';
                    caption << tokens[i];
                }
            }
            sections.push_back(caption.str());
            ++media_count;
            continue;
        }
        if (is_probably_text(data)) {
            const auto n = std::min<std::size_t>(data.size(), kMaxTextBytesPerFile);
            sections.push_back("file " + path + ":\n" + std::string(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(n)));
            ++text_count;
        }
    }
    if (sections.empty()) return std::nullopt;
    std::string text;
    for (std::size_t i = 0; i < sections.size(); ++i) {
        if (i != 0) text += "\n\n";
        text += sections[i];
    }
    if (text.size() > kMaxContextBytes) text.resize(kMaxContextBytes);
    if (text.empty()) return std::nullopt;
    const std::vector<std::uint8_t> bytes(text.begin(), text.end());
    return json{
        {"kind", "cross-modal-text-conditioning-v1"},
        {"original_size", bytes.size()},
        {"sha256", sha256_hex(bytes)},
        {"text_file_count", text_count},
        {"media_caption_count", media_count},
        {"preview", text.substr(0, std::min<std::size_t>(text.size(), 512))},
        {"data", text},
    };
}

std::string hrr_embed_text(const std::string& text) {
    std::vector<std::array<std::uint8_t, kHrrBytes>> vectors;
    for (const auto& token : tokenize_text(text)) vectors.push_back(hrr_bits_for_label("tok:" + token));
    return hrr_hex(hrr_bundle_bytes(vectors));
}

std::optional<std::string> hrr_embed_bytes(const std::vector<std::uint8_t>& data) {
    std::vector<std::array<std::uint8_t, kHrrBytes>> vectors;
    for (const auto& token : tokenize_bytes(data)) vectors.push_back(hrr_bits_for_label("tok:" + token));
    if (vectors.empty()) return std::nullopt;
    return hrr_hex(hrr_bundle_bytes(vectors));
}
std::optional<std::string> hrr_bundle_vectors(const std::vector<std::string>& vectors) {
    std::vector<std::array<std::uint8_t, kHrrBytes>> decoded;
    decoded.reserve(vectors.size());
    for (const auto& vector : vectors) decoded.push_back(hrr_from_hex(vector));
    if (decoded.empty()) return std::nullopt;
    return hrr_hex(hrr_bundle_bytes(decoded));
}


std::optional<std::string> hrr_bundle_chunk_refs(
    const std::vector<std::string>& chunk_hashes,
    const std::map<std::string, std::string>& chunk_vectors
) {
    std::vector<std::array<std::uint8_t, kHrrBytes>> bound;
    for (std::size_t i = 0; i < chunk_hashes.size(); ++i) {
        const auto found = chunk_vectors.find(chunk_hashes[i]);
        if (found == chunk_vectors.end()) continue;
        bound.push_back(hrr_bind_bytes(hrr_bits_for_label("chunk_pos:" + std::to_string(i)), hrr_from_hex(found->second)));
    }
    if (bound.empty()) return std::nullopt;
    return hrr_hex(hrr_bundle_bytes(bound));
}

double hrr_similarity(const std::string& left_hex, const std::string& right_hex) {
    const auto left = hrr_from_hex(left_hex);
    const auto right = hrr_from_hex(right_hex);
    int different = 0;
    for (std::size_t i = 0; i < left.size(); ++i) different += std::popcount(static_cast<unsigned>(left[i] ^ right[i]));
    const int same = static_cast<int>(kHrrDimensions) - different;
    return static_cast<double>(2 * same - static_cast<int>(kHrrDimensions)) / static_cast<double>(kHrrDimensions);
}

json hrr_search(const json& metadata, const std::string& query, std::size_t limit) {
    const auto hrr = metadata.value("trailing_index", json::object()).value("hrr", json::object());
    const auto chunks = hrr.value("chunks", json::object());
    if (!chunks.is_object() || chunks.empty()) return json::array();
    const auto query_vector = hrr_embed_text(query);
    std::map<std::string, double> chunk_scores;
    for (const auto& [hash, vector] : chunks.items()) {
        if (vector.is_string()) chunk_scores[hash] = hrr_similarity(query_vector, vector.get<std::string>());
    }
    std::vector<json> results;
    for (const auto& file : metadata.value("manifest", json::object()).value("files", json::array())) {
        std::vector<json> scored_chunks;
        for (const auto& ref : file.value("chunks", json::array())) {
            const auto hash = ref.value("hash", std::string());
            const auto found = chunk_scores.find(hash);
            if (found != chunk_scores.end()) scored_chunks.push_back({{"hash", hash}, {"score", found->second}});
        }
        if (scored_chunks.empty()) continue;
        std::sort(scored_chunks.begin(), scored_chunks.end(), [](const json& left, const json& right) {
            return left.value("score", 0.0) > right.value("score", 0.0);
        });
        const auto best = scored_chunks.front().value("score", 0.0);
        if (best <= 0.0) continue;
        if (scored_chunks.size() > 3) scored_chunks.resize(3);
        results.push_back({
            {"path", file.value("path", std::string())},
            {"score", best},
            {"size", file.contains("size") ? file["size"] : json(nullptr)},
            {"sha256", file.contains("sha256") ? file["sha256"] : json(nullptr)},
            {"top_chunks", scored_chunks},
        });
    }
    std::sort(results.begin(), results.end(), [](const json& left, const json& right) {
        const auto ls = left.value("score", 0.0);
        const auto rs = right.value("score", 0.0);
        if (ls != rs) return ls > rs;
        return left.value("path", std::string()) < right.value("path", std::string());
    });
    if (results.size() > limit) results.resize(limit);
    return results;
}

json builtin_registry() {
    return json::array({
        {
            {"name", "halo-deterministic-byte-prior-v1"},
            {"hash", "native-placeholder"},
            {"role", "layer1-byte-prior"},
            {"status", "bundled-prototype"},
            {"inference_spec_version", 1},
            {"determinism", "integer-only; no floats; no runtime randomness"},
            {"scale_bits", 12},
            {"contexts", 257},
            {"symbols", 256},
            {"notes", "Native registry placeholder until neural table hash is fully ported."},
        },
    });
}

std::optional<json> find_model_by_hash(const std::string& model_hash) {
    const auto normalized = lower_ascii(model_hash);
    for (const auto& entry : builtin_registry()) {
        if (lower_ascii(entry.value("hash", "")) == normalized) return entry;
    }
    return std::nullopt;
}

json archive_model_status(const std::string& model_hash) {
    auto entry = find_model_by_hash(model_hash);
    if (!entry) return {{"available", false}, {"hash", model_hash}, {"error", "model hash not found in local registry"}};
    (*entry)["available"] = true;
    return *entry;
}

std::string base64_encode(const std::vector<std::uint8_t>& data) {
    return crypto::base64_encode(data);
}

std::vector<std::uint8_t> base64_decode(const std::string& text) {
    return crypto::base64_decode(text);
}

std::vector<std::uint8_t> pbkdf2_sha256_key(
    const std::string& password,
    const std::vector<std::uint8_t>& salt,
    int iterations,
    std::size_t key_bytes
) {
    if (password.empty()) throw std::runtime_error("encryption password must not be empty");
    if (iterations <= 0) throw std::runtime_error("PBKDF2 iterations must be positive");
    return crypto::pbkdf2_sha256(password, salt, static_cast<std::uint32_t>(iterations), key_bytes);
}

EncryptionResult aes_256_gcm_encrypt(
    const std::vector<std::uint8_t>& key,
    const std::vector<std::uint8_t>& payload,
    const std::vector<std::uint8_t>& aad,
    const std::vector<std::uint8_t>& nonce
) {
    return {crypto::aes256_gcm_encrypt(key, payload, aad, nonce), nonce};
}

std::vector<std::uint8_t> aes_256_gcm_decrypt(
    const std::vector<std::uint8_t>& key,
    const std::vector<std::uint8_t>& ciphertext,
    const std::vector<std::uint8_t>& aad,
    const std::vector<std::uint8_t>& nonce
) {
    return crypto::aes256_gcm_decrypt(key, ciphertext, aad, nonce);
}

std::vector<int> checked_cumulative(const std::vector<int>& cumulative, int scale_bits) {
    const int scale_total = 1 << scale_bits;
    if (cumulative.size() != 257) throw std::runtime_error("cumulative table must have 257 entries");
    if (cumulative.front() != 0 || cumulative.back() != scale_total) throw std::runtime_error("cumulative table has wrong endpoints");
    for (std::size_t i = 0; i < 256; ++i) {
        if (cumulative[i] >= cumulative[i + 1]) throw std::runtime_error("zero or negative rANS frequency");
    }
    return cumulative;
}

const std::vector<int>& table_for_context(const std::map<int, std::vector<int>>& tables, int context, int scale_bits) {
    const auto found = tables.find(context);
    if (found == tables.end()) throw std::runtime_error("missing rANS cumulative table for context");
    if (found->second.size() != 257 || found->second.front() != 0 || found->second.back() != (1 << scale_bits)) {
        throw std::runtime_error("invalid rANS cumulative table");
    }
    return found->second;
}

std::vector<std::uint8_t> rans_encode(
    const std::vector<std::uint8_t>& data,
    const std::map<int, std::vector<int>>& cumulative_by_context,
    int start_context,
    int scale_bits
) {
    if (data.empty()) return {};
    if (scale_bits <= 0 || scale_bits > 16) throw std::runtime_error("scale_bits must be in 1..16");
    std::uint32_t state = kRansL;
    std::vector<std::uint8_t> emitted;
    for (std::size_t reverse = data.size(); reverse > 0; --reverse) {
        const std::size_t index = reverse - 1;
        const auto symbol = data[index];
        const int context = index == 0 ? start_context : data[index - 1];
        const auto& cumulative = table_for_context(cumulative_by_context, context, scale_bits);
        const auto start = static_cast<std::uint32_t>(cumulative[symbol]);
        const auto frequency = static_cast<std::uint32_t>(cumulative[symbol + 1] - cumulative[symbol]);
        const auto x_max = ((kRansL >> scale_bits) << 8) * frequency;
        while (state >= x_max) {
            emitted.push_back(static_cast<std::uint8_t>(state & 0xff));
            state >>= 8;
        }
        state = ((state / frequency) << scale_bits) + (state % frequency) + start;
    }
    std::vector<std::uint8_t> out;
    out.push_back(static_cast<std::uint8_t>(state & 0xff));
    out.push_back(static_cast<std::uint8_t>((state >> 8) & 0xff));
    out.push_back(static_cast<std::uint8_t>((state >> 16) & 0xff));
    out.push_back(static_cast<std::uint8_t>((state >> 24) & 0xff));
    out.insert(out.end(), emitted.rbegin(), emitted.rend());
    return out;
}

std::vector<std::uint8_t> rans_decode(
    const std::vector<std::uint8_t>& payload,
    std::size_t original_size,
    const std::map<int, std::vector<int>>& cumulative_by_context,
    int start_context,
    int scale_bits
) {
    if (original_size == 0) {
        if (!payload.empty()) throw std::runtime_error("non-empty rANS payload for empty output");
        return {};
    }
    if (payload.size() < 4) throw std::runtime_error("truncated rANS payload");
    if (scale_bits <= 0 || scale_bits > 16) throw std::runtime_error("scale_bits must be in 1..16");
    const auto scale_mask = static_cast<std::uint32_t>((1 << scale_bits) - 1);
    std::uint32_t state = static_cast<std::uint32_t>(payload[0]) |
                          (static_cast<std::uint32_t>(payload[1]) << 8) |
                          (static_cast<std::uint32_t>(payload[2]) << 16) |
                          (static_cast<std::uint32_t>(payload[3]) << 24);
    if (state < kRansL) throw std::runtime_error("invalid initial rANS state");
    std::size_t renorm_pos = 4;
    int context = start_context;
    std::vector<std::uint8_t> output;
    output.reserve(original_size);
    while (output.size() < original_size) {
        const auto& cumulative = table_for_context(cumulative_by_context, context, scale_bits);
        const auto slot = static_cast<int>(state & scale_mask);
        int symbol = 0;
        while (symbol < 256 && !(cumulative[symbol] <= slot && slot < cumulative[symbol + 1])) ++symbol;
        if (symbol == 256) throw std::runtime_error("rANS slot outside cumulative table");
        const auto start = static_cast<std::uint32_t>(cumulative[symbol]);
        const auto frequency = static_cast<std::uint32_t>(cumulative[symbol + 1] - cumulative[symbol]);
        state = frequency * (state >> scale_bits) + static_cast<std::uint32_t>(slot) - start;
        while (state < kRansL && renorm_pos < payload.size()) {
            state = (state << 8) | payload[renorm_pos++];
        }
        output.push_back(static_cast<std::uint8_t>(symbol));
        context = symbol;
    }
    if (renorm_pos != payload.size()) throw std::runtime_error("unused rANS renormalization bytes");
    return output;
}

}  // namespace halo
