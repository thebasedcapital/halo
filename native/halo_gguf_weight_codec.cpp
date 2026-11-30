#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include "halo_zstd.hpp"

#include "halo_weight_codecs.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::uint8_t kCodecRaw = 0;
constexpr std::uint8_t kCodecRansO0 = 1;
constexpr std::uint8_t kCodecZstd19 = 2;

constexpr std::uint32_t kRansScaleBits = 12;
constexpr std::uint32_t kRansScale = 1u << kRansScaleBits;        // 4096
constexpr std::uint32_t kRansLowerBound = 1u << 23;               // 2^23
constexpr std::uint64_t kMaxMetaBytes = 256ull * 1024ull * 1024ull;
constexpr std::uint32_t kMaxStreams = 262144u;
constexpr std::uint32_t kMaxTensors = 1u << 20;

constexpr std::uint8_t kGgufDeltaStandalone = 0;
constexpr std::uint8_t kGgufDeltaIdentical = 1;
constexpr std::uint8_t kGgufDeltaOrdered16 = 2;
constexpr std::uint8_t kGgufDeltaOrdered32 = 3;
constexpr std::uint8_t kGgufDeltaQuantSub = 4;

enum class CompDeltaOp : std::uint8_t {
    Fp16Sub = 0,
    NibbleSub = 1,
    ByteSub = 2,
    Xor = 3,
};

struct GgmlType {
    std::string name;
    std::uint64_t block_size;
    std::uint64_t type_size;
};

struct Tensor {
    std::string name;
    std::int32_t type_id = 0;
    std::uint64_t rel_offset = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t padded_nbytes = 0;
};

struct GgufInfo {
    std::uint32_t version = 0;
    std::uint64_t alignment = 32;
    std::uint64_t data_offset = 0;
    std::vector<Tensor> tensors;
};

struct ComponentSpec {
    std::string name;
    std::uint64_t offset;
    std::uint64_t size;
};

struct ComponentRef {
    std::string name;
    std::string stream;
    std::uint64_t size;
};

struct TensorRef {
    std::string name;
    std::int32_t type_id = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t pad_len = 0;
    std::uint8_t delta_mode = kGgufDeltaStandalone;
    std::vector<ComponentRef> components;
};

struct StreamRef {
    std::string name;
    std::uint64_t size = 0;
    std::uint64_t offset = 0;
};

struct StreamMeta {
    std::string name;
    std::uint64_t raw_size = 0;
    std::uint8_t codec = kCodecRaw;
    std::uint64_t coded_size = 0;
};

struct EncodedStream {
    std::uint8_t codec = kCodecRaw;
    std::vector<std::uint8_t> data;
};

const std::map<int, GgmlType> kGgmlTypes = {
    {0, {"f32", 1, 4}},
    {1, {"f16", 1, 2}},
    {2, {"q4_0", 32, 18}},
    {3, {"q4_1", 32, 20}},
    {6, {"q5_0", 32, 22}},
    {7, {"q5_1", 32, 24}},
    {8, {"q8_0", 32, 34}},
    {9, {"q8_1", 32, 36}},
    {10, {"q2_K", 256, 84}},
    {11, {"q3_K", 256, 110}},
    {12, {"q4_K", 256, 144}},
    {13, {"q5_K", 256, 176}},
    {14, {"q6_K", 256, 210}},
    {15, {"q8_K", 256, 292}},
    {24, {"i8", 1, 1}},
    {25, {"i16", 1, 2}},
    {26, {"i32", 1, 4}},
    {27, {"i64", 1, 8}},
    {28, {"f64", 1, 8}},
    {30, {"bf16", 1, 2}},
    {34, {"tq1_0", 256, 54}},
    {35, {"tq2_0", 256, 66}},
    {41, {"q1_0", 128, 18}},
};

const std::map<int, std::vector<ComponentSpec>> kQuantComponents = {
    {2, {{"d", 0, 2}, {"qs", 2, 16}}},
    {3, {{"dm", 0, 4}, {"qs", 4, 16}}},
    {6, {{"d", 0, 2}, {"qh", 2, 4}, {"qs", 6, 16}}},
    {7, {{"dm", 0, 4}, {"qh", 4, 4}, {"qs", 8, 16}}},
    {8, {{"d", 0, 2}, {"qs", 2, 32}}},
    {9, {{"ds", 0, 4}, {"qs", 4, 32}}},
    {10, {{"scales", 0, 16}, {"qs", 16, 64}, {"dm", 80, 4}}},
    {11, {{"hmask", 0, 32}, {"qs", 32, 64}, {"scales", 96, 12}, {"d", 108, 2}}},
    {12, {{"dm", 0, 4}, {"scales", 4, 12}, {"qs", 16, 128}}},
    {13, {{"dm", 0, 4}, {"scales", 4, 12}, {"qh", 16, 32}, {"qs", 48, 128}}},
    {14, {{"ql", 0, 128}, {"qh", 128, 64}, {"scales", 192, 16}, {"d", 208, 2}}},
    {15, {{"d", 0, 4}, {"qs", 4, 256}, {"bsums", 260, 32}}},
    {41, {{"d", 0, 2}, {"qs", 2, 16}}},
};

const std::map<int, std::uint64_t> kGgufValueSizes = {
    {0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 4}, {5, 4}, {6, 4}, {7, 1}, {10, 8}, {11, 8}, {12, 8},
};

CompDeltaOp component_delta_op(std::int32_t type_id, const std::string& comp_name) {
    if (comp_name == "d" && type_id != 15) return CompDeltaOp::Fp16Sub;
    if (comp_name == "dm" || comp_name == "ds") return CompDeltaOp::Fp16Sub;
    if (comp_name == "ql") return CompDeltaOp::NibbleSub;
    if (comp_name == "qs") {
        if (type_id == 2 || type_id == 3 || type_id == 6 || type_id == 7 || type_id == 12 || type_id == 13) {
            return CompDeltaOp::NibbleSub;
        }
        if (type_id == 8 || type_id == 9 || type_id == 15) {
            return CompDeltaOp::ByteSub;
        }
        return CompDeltaOp::Xor;
    }
    if (comp_name == "scales") return CompDeltaOp::ByteSub;
    return CompDeltaOp::Xor;
}

std::uint64_t align_to(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

#ifndef HALO_WEIGHT_CODEC_LIBRARY
std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    if (!data.empty()) in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return data;
}

void write_file(const fs::path& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}
#endif

std::uint8_t read_u8(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos >= data.size()) throw std::runtime_error("truncated u8");
    return data[pos++];
}

std::uint32_t read_u32(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 4u) throw std::runtime_error("truncated u32");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(data[pos + static_cast<std::uint64_t>(i)]) << (8 * i);
    pos += 4;
    return value;
}

std::int32_t read_i32(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    return static_cast<std::int32_t>(read_u32(data, pos));
}

std::uint64_t read_u64(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 8u) throw std::runtime_error("truncated u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[pos + static_cast<std::uint64_t>(i)]) << (8 * i);
    pos += 8;
    return value;
}

std::int64_t read_i64(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    return static_cast<std::int64_t>(read_u64(data, pos));
}

std::string read_string16(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 2u) throw std::runtime_error("truncated string length");
    const std::uint16_t size = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(data[pos]) | static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[pos + 1]) << 8u)
    );
    pos += 2;
    if (data.size() - pos < size) throw std::runtime_error("truncated string");
    std::string out(reinterpret_cast<const char*>(data.data() + pos), size);
    pos += size;
    return out;
}

std::string read_gguf_string(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    const std::uint64_t size = read_u64(data, pos);
    if (size > data.size() - pos) throw std::runtime_error("GGUF string extends past EOF");
    std::string out(reinterpret_cast<const char*>(data.data() + pos), static_cast<std::size_t>(size));
    pos += size;
    return out;
}

std::vector<std::uint8_t> read_value_slice(std::span<const std::uint8_t> data, std::uint64_t pos, std::uint64_t size) {
    if (pos > data.size() || size > data.size() - pos) throw std::runtime_error("GGUF value extends past EOF");
    return {data.begin() + static_cast<std::ptrdiff_t>(pos), data.begin() + static_cast<std::ptrdiff_t>(pos + size)};
}

std::vector<std::uint8_t> skip_gguf_value(std::span<const std::uint8_t> data, std::uint64_t& pos, std::int32_t value_type) {
    if (value_type == 8) {
        const auto before = pos + 8u;
        const std::string value = read_gguf_string(data, pos);
        return read_value_slice(data, before, value.size());
    }
    if (value_type == 9) {
        const auto arr_type = read_i32(data, pos);
        const auto arr_n = read_u64(data, pos);
        if (arr_type == 8) {
            for (std::uint64_t i = 0; i < arr_n; ++i) (void)read_gguf_string(data, pos);
            return {};
        }
        const auto item = kGgufValueSizes.find(arr_type);
        if (item == kGgufValueSizes.end()) throw std::runtime_error("unsupported GGUF array type");
        if (arr_n > (data.size() - pos) / item->second) throw std::runtime_error("GGUF array extends past EOF");
        pos += item->second * arr_n;
        return {};
    }
    const auto item = kGgufValueSizes.find(value_type);
    if (item == kGgufValueSizes.end()) throw std::runtime_error("unsupported GGUF value type");
    auto value = read_value_slice(data, pos, item->second);
    pos += item->second;
    return value;
}

GgufInfo parse_gguf(std::span<const std::uint8_t> data) {
    if (data.size() < 24u || std::string_view(reinterpret_cast<const char*>(data.data()), 4) != "GGUF") {
        throw std::runtime_error("not a GGUF file");
    }
    std::uint64_t pos = 4;
    GgufInfo info;
    info.version = read_u32(data, pos);
    if (info.version != 2u && info.version != 3u) throw std::runtime_error("unsupported GGUF version");
    const auto n_tensors = read_u64(data, pos);
    const auto n_kv = read_u64(data, pos);
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const auto key = read_gguf_string(data, pos);
        const auto value_type = read_i32(data, pos);
        const auto value = skip_gguf_value(data, pos, value_type);
        if (key == "general.alignment" && value_type == 4 && value.size() == 4u) {
            std::uint64_t value_pos = 0;
            info.alignment = read_u32(value, value_pos);
            if (info.alignment == 0 || (info.alignment & (info.alignment - 1u)) != 0u) {
                throw std::runtime_error("invalid GGUF alignment");
            }
        }
    }
    if (n_tensors > kMaxTensors) throw std::runtime_error("GGUF tensor count exceeds bounds");
    info.tensors.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        Tensor tensor;
        tensor.name = read_gguf_string(data, pos);
        const auto n_dims = read_u32(data, pos);
        if (n_dims > 16u) throw std::runtime_error("GGUF tensor n_dims exceeds bounds");
        std::uint64_t elements = 1;
        for (std::uint32_t dim = 0; dim < n_dims; ++dim) {
            const std::int64_t raw_dim = read_i64(data, pos);
            if (raw_dim < 0) throw std::runtime_error("GGUF tensor dimension is negative");
            const std::uint64_t d = static_cast<std::uint64_t>(raw_dim);
            if (d > 0u && elements > std::numeric_limits<std::uint64_t>::max() / d) {
                throw std::runtime_error("GGUF tensor element count overflow");
            }
            elements *= d;
        }
        tensor.type_id = read_i32(data, pos);
        tensor.rel_offset = read_u64(data, pos);
        const auto type = kGgmlTypes.find(tensor.type_id);
        if (type == kGgmlTypes.end()) throw std::runtime_error("unsupported GGML tensor type");
        if (elements % type->second.block_size != 0) throw std::runtime_error("tensor is not block-aligned");
        const std::uint64_t blocks = elements / type->second.block_size;
        if (blocks > std::numeric_limits<std::uint64_t>::max() / type->second.type_size) {
            throw std::runtime_error("GGUF tensor byte size overflow");
        }
        tensor.nbytes = blocks * type->second.type_size;
        tensor.padded_nbytes = align_to(tensor.nbytes, info.alignment);
        info.tensors.push_back(std::move(tensor));
    }
    info.data_offset = info.tensors.empty() ? pos : align_to(pos, info.alignment);
    std::uint64_t expected = 0;
    for (const auto& tensor : info.tensors) {
        if (tensor.rel_offset != expected) throw std::runtime_error("non-contiguous tensor offset");
        expected += tensor.padded_nbytes;
    }
    if (info.data_offset > data.size() || expected > data.size() - info.data_offset) {
        throw std::runtime_error("GGUF tensor data extends past EOF");
    }
    return info;
}

void append_u8(std::vector<std::uint8_t>& out, std::uint8_t value) { out.push_back(value); }

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xffu));
    out.push_back(static_cast<std::uint8_t>((value >> 8u) & 0xffu));
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
}

void append_i32(std::vector<std::uint8_t>& out, std::int32_t value) {
    append_u32(out, static_cast<std::uint32_t>(value));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
}

void append_string16(std::vector<std::uint8_t>& out, const std::string& value) {
    if (value.size() > 65535u) throw std::runtime_error("string too long for native weight frame");
    append_u16(out, static_cast<std::uint16_t>(value.size()));
    out.insert(out.end(), value.begin(), value.end());
}

void append_bytes(std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& payload) {
    out.insert(out.end(), payload.begin(), payload.end());
}

void append_stream(std::map<std::string, std::vector<std::uint8_t>>& streams, const std::string& name, const std::vector<std::uint8_t>& payload) {
    auto& stream = streams[name];
    stream.insert(stream.end(), payload.begin(), payload.end());
}

void append_stream_span(std::map<std::string, std::vector<std::uint8_t>>& streams, const std::string& name, std::span<const std::uint8_t> payload) {
    auto& stream = streams[name];
    stream.insert(stream.end(), payload.begin(), payload.end());
}

// ---------------------------------------------------------------------------
// Zero-Float Bijective Integer Primitives (16/32/8/4-bit)
// ---------------------------------------------------------------------------

inline std::uint16_t read_le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8u);
}

inline void write_le16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8u) & 0xffu);
}

inline std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

inline void write_le32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8u) & 0xffu);
    p[2] = static_cast<std::uint8_t>((v >> 16u) & 0xffu);
    p[3] = static_cast<std::uint8_t>((v >> 24u) & 0xffu);
}

inline std::uint16_t fp16_to_ordered(std::uint16_t u) {
    return (u & 0x8000u) ? static_cast<std::uint16_t>(~u) : static_cast<std::uint16_t>(u ^ 0x8000u);
}

inline std::uint16_t ordered_to_fp16(std::uint16_t o) {
    return (o & 0x8000u) ? static_cast<std::uint16_t>(o ^ 0x8000u) : static_cast<std::uint16_t>(~o);
}

inline std::uint16_t zigzag16_enc(std::uint16_t d) {
    const std::uint16_t m = (d & 0x8000u) ? 0xffffu : 0x0000u;
    return static_cast<std::uint16_t>((d << 1u) ^ m);
}

inline std::uint16_t zigzag16_dec(std::uint16_t z) {
    const std::uint16_t m = (z & 1u) ? 0xffffu : 0x0000u;
    return static_cast<std::uint16_t>((z >> 1u) ^ m);
}

inline std::uint32_t fp32_to_ordered(std::uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline std::uint32_t ordered_to_fp32(std::uint32_t o) {
    return (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
}

inline std::uint32_t zigzag32_enc(std::uint32_t d) {
    const std::uint32_t m = (d & 0x80000000u) ? 0xffffffffu : 0x00000000u;
    return (d << 1u) ^ m;
}

inline std::uint32_t zigzag32_dec(std::uint32_t z) {
    const std::uint32_t m = (z & 1u) ? 0xffffffffu : 0x00000000u;
    return (z >> 1u) ^ m;
}

inline std::uint8_t zigzag8_enc(std::uint8_t d) {
    const std::uint8_t m = (d & 0x80u) ? 0xffu : 0x00u;
    return static_cast<std::uint8_t>((d << 1u) ^ m);
}

inline std::uint8_t zigzag8_dec(std::uint8_t z) {
    const std::uint8_t m = (z & 1u) ? 0xffu : 0x00u;
    return static_cast<std::uint8_t>((z >> 1u) ^ m);
}

inline std::uint8_t zigzag4_enc(std::uint8_t d4) {
    const std::uint8_t m = (d4 & 0x08u) ? 0x0fu : 0x00u;
    return static_cast<std::uint8_t>(((d4 << 1u) ^ m) & 0x0fu);
}

inline std::uint8_t zigzag4_dec(std::uint8_t z4) {
    const std::uint8_t m = (z4 & 0x01u) ? 0x0fu : 0x00u;
    return static_cast<std::uint8_t>(((z4 >> 1u) ^ m) & 0x0fu);
}

inline std::uint8_t nibble_delta_enc(std::uint8_t tb, std::uint8_t db) {
    const std::uint8_t d_lo = static_cast<std::uint8_t>(((tb & 0x0fu) - (db & 0x0fu)) & 0x0fu);
    const std::uint8_t d_hi = static_cast<std::uint8_t>(((tb >> 4u) - (db >> 4u)) & 0x0fu);
    return static_cast<std::uint8_t>((zigzag4_enc(d_hi) << 4u) | zigzag4_enc(d_lo));
}

inline std::uint8_t nibble_delta_dec(std::uint8_t zb, std::uint8_t db) {
    const std::uint8_t d_lo = zigzag4_dec(static_cast<std::uint8_t>(zb & 0x0fu));
    const std::uint8_t d_hi = zigzag4_dec(static_cast<std::uint8_t>(zb >> 4u));
    const std::uint8_t t_lo = static_cast<std::uint8_t>(((db & 0x0fu) + d_lo) & 0x0fu);
    const std::uint8_t t_hi = static_cast<std::uint8_t>(((db >> 4u) + d_hi) & 0x0fu);
    return static_cast<std::uint8_t>((t_hi << 4u) | t_lo);
}

inline std::uint32_t bitlen_u32(std::uint32_t v) {
    std::uint32_t b = 0;
    while (v != 0u) {
        ++b;
        v >>= 1u;
    }
    return b;
}

// ---------------------------------------------------------------------------
// Zero-Float Order-0 Static 12-Bit rANS + Adaptive Stream Compression
// ---------------------------------------------------------------------------

std::uint32_t build_rans_histogram(
    std::span<const std::uint8_t> data,
    std::array<std::uint64_t, 256>& counts,
    std::uint8_t& only_sym
) {
    counts.fill(0);
    std::array<std::uint64_t, 256> c1{}, c2{}, c3{};
    const std::uint8_t* p = data.data();
    std::size_t i = 0;
    const std::size_t n = data.size();
    for (; i + 4u <= n; i += 4u) {
        ++counts[p[i]];
        ++c1[p[i + 1u]];
        ++c2[p[i + 2u]];
        ++c3[p[i + 3u]];
    }
    for (; i < n; ++i) ++counts[p[i]];
    std::uint32_t num_nonzero = 0;
    only_sym = 0;
    for (std::size_t s = 0; s < 256u; ++s) {
        counts[s] += c1[s] + c2[s] + c3[s];
        if (counts[s] != 0u) {
            ++num_nonzero;
            only_sym = static_cast<std::uint8_t>(s);
        }
    }
    return num_nonzero;
}

void normalize_rans_freqs(
    const std::array<std::uint64_t, 256>& counts,
    std::uint32_t num_nonzero,
    std::array<std::uint16_t, 256>& freqs
) {
    std::array<std::uint64_t, 256> adj = counts;
    std::uint64_t max_count = 0;
    for (const std::uint64_t c : adj) {
        if (c > max_count) max_count = c;
    }
    unsigned shift = 0;
    while ((max_count >> shift) >= (1ull << 48)) ++shift;
    std::uint64_t adj_total = 0;
    for (std::size_t s = 0; s < 256u; ++s) {
        if (adj[s] != 0u) {
            adj[s] >>= shift;
            if (adj[s] == 0u) adj[s] = 1u;
            adj_total += adj[s];
        }
    }
    const std::uint32_t max_single = kRansScale - (num_nonzero - 1u);
    std::uint32_t sum = 0;
    for (std::size_t s = 0; s < 256u; ++s) {
        if (adj[s] == 0u) {
            freqs[s] = 0;
            continue;
        }
        std::uint64_t scaled = (adj[s] * static_cast<std::uint64_t>(kRansScale) + (adj_total / 2u)) / adj_total;
        if (scaled == 0u) scaled = 1u;
        if (scaled > max_single) scaled = max_single;
        freqs[s] = static_cast<std::uint16_t>(scaled);
        sum += freqs[s];
    }
    while (sum < kRansScale) {
        std::size_t best = 256;
        for (std::size_t s = 0; s < 256u; ++s) {
            if (adj[s] == 0u) continue;
            if (best == 256u) { best = s; continue; }
            const std::uint64_t lhs = adj[s] * static_cast<std::uint64_t>(2u * freqs[best] + 1u);
            const std::uint64_t rhs = adj[best] * static_cast<std::uint64_t>(2u * freqs[s] + 1u);
            if (lhs > rhs) best = s;
        }
        ++freqs[best];
        ++sum;
    }
    while (sum > kRansScale) {
        std::size_t best = 256;
        for (std::size_t s = 0; s < 256u; ++s) {
            if (freqs[s] <= 1u) continue;
            if (best == 256u) { best = s; continue; }
            const std::uint64_t lhs = adj[s] * static_cast<std::uint64_t>(2u * freqs[best] - 1u);
            const std::uint64_t rhs = adj[best] * static_cast<std::uint64_t>(2u * freqs[s] - 1u);
            if (lhs < rhs) best = s;
        }
        --freqs[best];
        --sum;
    }
}

std::vector<std::uint8_t> rans_o0_encode_with_freqs(
    std::span<const std::uint8_t> data,
    const std::array<std::uint16_t, 256>& freqs,
    std::uint32_t num_nonzero,
    std::uint8_t only_sym
) {
    if (data.empty()) return {};
    if (num_nonzero == 1u) return {0x00u, only_sym};

    std::array<std::uint16_t, 256> cum{};
    std::array<std::uint64_t, 256> rcp_freq{};
    std::array<std::uint8_t, 256> rcp_shift{};
    std::uint32_t running = 0;
    for (std::size_t s = 0; s < 256u; ++s) {
        cum[s] = static_cast<std::uint16_t>(running);
        const std::uint32_t f = freqs[s];
        running += f;
        if (f > 0u) {
            const unsigned sw = (f <= 1u) ? 0u : static_cast<unsigned>(std::bit_width(f - 1u));
            const unsigned sh = 32u + sw;
            rcp_freq[s] = ((1ull << sh) + static_cast<std::uint64_t>(f) - 1ull) / static_cast<std::uint64_t>(f);
            rcp_shift[s] = static_cast<std::uint8_t>(sh);
        }
    }

    constexpr std::uint32_t kXMaxScale = (kRansLowerBound >> kRansScaleBits) << 8u;
    const bool use_4way = data.size() >= 1024u;
    std::vector<std::uint8_t> renorm;
    renorm.reserve(data.size() / 2u + 32u);

    std::array<std::uint32_t, 4> states{kRansLowerBound, kRansLowerBound, kRansLowerBound, kRansLowerBound};
    if (use_4way) {
        auto enc_lane = [&](std::uint32_t& st, std::uint8_t sym) {
            const std::uint32_t f = freqs[sym];
            const std::uint32_t x_max = kXMaxScale * f;
            while (st >= x_max) {
                renorm.push_back(static_cast<std::uint8_t>(st & 0xffu));
                st >>= 8u;
            }
            const std::uint32_t q = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(st) * rcp_freq[sym]) >> rcp_shift[sym]
            );
            st = (q << kRansScaleBits) + (st - q * f) + cum[sym];
        };
        std::size_t i = data.size();
        while (i > 0u && (i & 3u) != 0u) {
            --i;
            enc_lane(states[i & 3u], data[i]);
        }
        while (i >= 4u) {
            i -= 4u;
            enc_lane(states[3], data[i + 3u]);
            enc_lane(states[2], data[i + 2u]);
            enc_lane(states[1], data[i + 1u]);
            enc_lane(states[0], data[i]);
        }
    } else {
        std::uint32_t state = kRansLowerBound;
        for (std::size_t i = data.size(); i-- > 0;) {
            const std::uint8_t sym = data[i];
            const std::uint32_t f = freqs[sym];
            const std::uint32_t x_max = kXMaxScale * f;
            while (state >= x_max) {
                renorm.push_back(static_cast<std::uint8_t>(state & 0xffu));
                state >>= 8u;
            }
            const std::uint32_t q = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(state) * rcp_freq[sym]) >> rcp_shift[sym]
            );
            state = (q << kRansScaleBits) + (state - q * f) + cum[sym];
        }
        states[0] = state;
    }

    std::vector<std::uint8_t> out;
    out.reserve(2u + static_cast<std::size_t>(num_nonzero) * 3u + (use_4way ? 16u : 4u) + renorm.size());
    out.push_back(use_4way ? 0x02u : 0x01u);
    out.push_back(static_cast<std::uint8_t>(num_nonzero - 1u));
    for (std::size_t s = 0; s < 256u; ++s) {
        const std::uint16_t f = freqs[s];
        if (f == 0u) continue;
        out.push_back(static_cast<std::uint8_t>(s));
        if (f < 128u) {
            out.push_back(static_cast<std::uint8_t>(f));
        } else {
            out.push_back(static_cast<std::uint8_t>((f & 0x7fu) | 0x80u));
            out.push_back(static_cast<std::uint8_t>(f >> 7u));
        }
    }
    if (use_4way) {
        for (std::size_t lane = 0; lane < 4u; ++lane) append_u32(out, states[lane]);
    } else {
        append_u32(out, states[0]);
    }
    const std::size_t rev_off = out.size();
    out.resize(rev_off + renorm.size());
    const std::uint8_t* src_r = renorm.data();
    std::uint8_t* dst_r = out.data() + rev_off;
    for (std::size_t k = 0; k < renorm.size(); ++k) dst_r[k] = src_r[renorm.size() - 1u - k];
    return out;
}

std::vector<std::uint8_t> rans_o0_encode(std::span<const std::uint8_t> data) {
    if (data.empty()) return {};
    std::array<std::uint64_t, 256> counts{};
    std::uint8_t only_sym = 0;
    const std::uint32_t num_nonzero = build_rans_histogram(data, counts, only_sym);
    if (num_nonzero == 1u) return {0x00u, only_sym};
    std::array<std::uint16_t, 256> freqs{};
    normalize_rans_freqs(counts, num_nonzero, freqs);
    return rans_o0_encode_with_freqs(data, freqs, num_nonzero, only_sym);
}

std::vector<std::uint8_t> rans_o0_decode(std::span<const std::uint8_t> coded, std::size_t raw_size) {
    if (raw_size == 0u) {
        if (!coded.empty()) throw std::runtime_error("unexpected trailing bytes in empty rANS-o0 stream");
        return {};
    }
    if (coded.size() < 2u) throw std::runtime_error("truncated rANS-o0 stream header");
    const std::uint8_t tag = coded[0];
    if (tag == 0x00u) {
        if (coded.size() != 2u) throw std::runtime_error("invalid constant rANS-o0 stream length");
        return std::vector<std::uint8_t>(raw_size, coded[1]);
    }
    if (tag != 0x01u && tag != 0x02u) throw std::runtime_error("unknown rANS-o0 stream tag");

    const std::uint32_t num_syms = static_cast<std::uint32_t>(coded[1]) + 1u;
    if (num_syms < 2u) throw std::runtime_error("invalid rANS-o0 symbol count");

    std::size_t pos = 2u;
    struct RansSlot {
        std::uint16_t freq;
        std::uint16_t offset;
        std::uint8_t sym;
    };
    std::array<RansSlot, kRansScale> slot_table{};

    std::uint32_t sum = 0;
    int prev_sym = -1;
    for (std::uint32_t i = 0; i < num_syms; ++i) {
        if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 frequency table");
        const std::uint8_t sym = coded[pos++];
        if (static_cast<int>(sym) <= prev_sym) throw std::runtime_error("non-monotonic rANS-o0 symbol table");
        prev_sym = static_cast<int>(sym);
        if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 frequency entry");
        const std::uint8_t b0 = coded[pos++];
        std::uint32_t f = 0;
        if ((b0 & 0x80u) == 0u) {
            f = b0;
        } else {
            if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 varint frequency");
            const std::uint8_t b1 = coded[pos++];
            f = static_cast<std::uint32_t>(b0 & 0x7fu) | (static_cast<std::uint32_t>(b1) << 7u);
        }
        if (f == 0u || f >= kRansScale || sum + f > kRansScale) throw std::runtime_error("invalid rANS-o0 frequency sum");
        for (std::uint32_t k = 0; k < f; ++k) {
            slot_table[sum + k] = {static_cast<std::uint16_t>(f), static_cast<std::uint16_t>(k), sym};
        }
        sum += f;
    }
    if (sum != kRansScale) throw std::runtime_error("rANS-o0 frequency table does not sum to scale");

    std::vector<std::uint8_t> out(raw_size);
    const std::size_t coded_end = coded.size();
    const std::uint8_t* cptr = coded.data();
    std::uint8_t* optr = out.data();
    const std::uint32_t mask = kRansScale - 1u;

    if (tag == 0x02u) {
        if (coded_end - pos < 16u) throw std::runtime_error("truncated rANS-o0 4-way initial states");
        std::array<std::uint32_t, 4> st{};
        for (std::size_t lane = 0; lane < 4u; ++lane) {
            st[lane] = static_cast<std::uint32_t>(cptr[pos]) |
                       (static_cast<std::uint32_t>(cptr[pos + 1u]) << 8u) |
                       (static_cast<std::uint32_t>(cptr[pos + 2u]) << 16u) |
                       (static_cast<std::uint32_t>(cptr[pos + 3u]) << 24u);
            pos += 4u;
            if (st[lane] < kRansLowerBound || st[lane] >= (kRansLowerBound << 8u)) {
                throw std::runtime_error("invalid rANS-o0 4-way initial state");
            }
        }
        std::uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
        std::size_t i = 0;
        for (; i + 4u <= raw_size; i += 4u) {
            const auto& sl0 = slot_table[s0 & mask];
            const auto& sl1 = slot_table[s1 & mask];
            const auto& sl2 = slot_table[s2 & mask];
            const auto& sl3 = slot_table[s3 & mask];
            optr[i]      = sl0.sym;
            optr[i + 1u] = sl1.sym;
            optr[i + 2u] = sl2.sym;
            optr[i + 3u] = sl3.sym;
            s0 = static_cast<std::uint32_t>(sl0.freq) * (s0 >> kRansScaleBits) + static_cast<std::uint32_t>(sl0.offset);
            s1 = static_cast<std::uint32_t>(sl1.freq) * (s1 >> kRansScaleBits) + static_cast<std::uint32_t>(sl1.offset);
            s2 = static_cast<std::uint32_t>(sl2.freq) * (s2 >> kRansScaleBits) + static_cast<std::uint32_t>(sl2.offset);
            s3 = static_cast<std::uint32_t>(sl3.freq) * (s3 >> kRansScaleBits) + static_cast<std::uint32_t>(sl3.offset);
            while (s0 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s0 = (s0 << 8u) | cptr[pos++]; }
            while (s1 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s1 = (s1 << 8u) | cptr[pos++]; }
            while (s2 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s2 = (s2 << 8u) | cptr[pos++]; }
            while (s3 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s3 = (s3 << 8u) | cptr[pos++]; }
        }
        st = {s0, s1, s2, s3};
        for (; i < raw_size; ++i) {
            std::uint32_t& s = st[i & 3u];
            const auto& sl = slot_table[s & mask];
            optr[i] = sl.sym;
            s = static_cast<std::uint32_t>(sl.freq) * (s >> kRansScaleBits) + static_cast<std::uint32_t>(sl.offset);
            while (s < kRansLowerBound) {
                if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream");
                s = (s << 8u) | cptr[pos++];
            }
        }
        if (pos != coded_end || st[0] != kRansLowerBound || st[1] != kRansLowerBound ||
            st[2] != kRansLowerBound || st[3] != kRansLowerBound) {
            throw std::runtime_error("corrupt rANS-o0 4-way stream termination");
        }
        return out;
    }

    if (coded_end - pos < 4u) throw std::runtime_error("truncated rANS-o0 initial state");

    std::uint32_t state = static_cast<std::uint32_t>(cptr[pos]) |
                          (static_cast<std::uint32_t>(cptr[pos + 1u]) << 8u) |
                          (static_cast<std::uint32_t>(cptr[pos + 2u]) << 16u) |
                          (static_cast<std::uint32_t>(cptr[pos + 3u]) << 24u);
    pos += 4u;
    if (state < kRansLowerBound || state >= (kRansLowerBound << 8u)) throw std::runtime_error("invalid rANS-o0 initial state");

    for (std::size_t i = 0; i < raw_size; ++i) {
        const auto& sl = slot_table[state & mask];
        optr[i] = sl.sym;
        state = static_cast<std::uint32_t>(sl.freq) * (state >> kRansScaleBits) + static_cast<std::uint32_t>(sl.offset);
        while (state < kRansLowerBound) {
            if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream");
            state = (state << 8u) | cptr[pos++];
        }
    }
    if (state != kRansLowerBound || pos != coded_end) throw std::runtime_error("corrupt rANS-o0 stream termination");
    return out;
}

std::vector<std::uint8_t> build_probe_sample(const std::vector<std::uint8_t>& raw) {
    constexpr std::size_t kSampleTarget = 32768u;
    if (raw.size() <= kSampleTarget) return raw;
    std::vector<std::uint8_t> sample;
    sample.reserve(kSampleTarget);
    constexpr std::size_t kWindow = 4096u;
    constexpr std::size_t kNumWindows = kSampleTarget / kWindow;
    const std::size_t stride = (raw.size() - kWindow) / (kNumWindows - 1u);
    for (std::size_t w = 0; w < kNumWindows; ++w) {
        const std::size_t off = w * stride;
        sample.insert(sample.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                      raw.begin() + static_cast<std::ptrdiff_t>(off + kWindow));
    }
    return sample;
}

bool rans_o0_worth_trying(
    const std::array<std::uint64_t, 256>& counts,
    const std::array<std::uint16_t, 256>& freqs,
    std::uint32_t num_nonzero,
    std::size_t raw_size
) {
    if (raw_size <= 512u) return true;
    static constexpr std::array<std::uint16_t, 17> kLog2UpperQ8 = {
        0u, 23u, 44u, 64u, 83u, 101u, 118u, 135u, 150u, 165u, 180u, 194u, 207u, 220u, 233u, 245u, 256u
    };
    std::uint64_t min_bits_q8 = 0;
    std::uint64_t header_bytes = 6u;
    for (std::size_t s = 0; s < 256u; ++s) {
        const std::uint64_t c = counts[s];
        const std::uint16_t f = freqs[s];
        if (c == 0u || f == 0u) continue;
        header_bytes += (f < 128u) ? 2u : 3u;
        const unsigned k = static_cast<unsigned>(std::bit_width(f)) - 1u;
        const std::uint32_t frac = (static_cast<std::uint32_t>(f - (1u << k)) << 8) >> k;
        const std::uint32_t bin = (frac + 15u) >> 4;
        const std::uint32_t log2_hi = (k << 8) + kLog2UpperQ8[bin];
        const std::uint32_t bits_lo = (log2_hi < (kRansScaleBits << 8)) ? ((kRansScaleBits << 8) - log2_hi) : 0u;
        min_bits_q8 += c * static_cast<std::uint64_t>(bits_lo);
    }
    (void)num_nonzero;
    const std::uint64_t min_coded_bytes = (min_bits_q8 >> 11) + header_bytes;
    return min_coded_bytes < raw_size;
}

EncodedStream compress_stream_adaptive(std::vector<std::uint8_t>&& raw) {
    if (raw.empty()) return {kCodecRaw, {}};
    std::array<std::uint64_t, 256> counts{};
    std::uint8_t only_sym = 0;
    const std::uint32_t num_nonzero = build_rans_histogram(raw, counts, only_sym);
    if (num_nonzero == 1u && raw.size() > 2u) return {kCodecRansO0, {0x00u, only_sym}};

    std::uint8_t best_codec = kCodecRaw;
    std::size_t best_size = raw.size();
    std::vector<std::uint8_t> best_data;

    if (num_nonzero >= 2u) {
        std::array<std::uint16_t, 256> freqs{};
        normalize_rans_freqs(counts, num_nonzero, freqs);
        if (rans_o0_worth_trying(counts, freqs, num_nonzero, raw.size())) {
            auto rans_coded = rans_o0_encode_with_freqs(raw, freqs, num_nonzero, only_sym);
            if (rans_coded.size() < best_size) {
                best_codec = kCodecRansO0;
                best_size = rans_coded.size();
                best_data = std::move(rans_coded);
            }
        }
    }

    bool try_zstd = false;
    if (raw.size() >= (1ull << 31)) {
        try_zstd = false;  // native zstd encoder uses 32-bit positions; rANS-O0/raw handles >=2 GiB streams cleanly
    } else if (raw.size() <= 4096u) {
        try_zstd = true;
    } else {
        const auto sample = build_probe_sample(raw);
        const auto probe = halo::zstd::compress(sample, {.level = 1});
        if (probe.size() * 100u <= sample.size() * 98u) {
            if (best_codec != kCodecRansO0) {
                try_zstd = true;
            } else {
                const auto rans_sample = rans_o0_encode(sample);
                if (probe.size() * 100u <= rans_sample.size() * 101u) {
                    try_zstd = true;
                }
            }
        }
    }
    if (try_zstd) {
        const int zlvl = (raw.size() <= 16384u) ? 19 : 3;
        auto zstd_coded = halo::zstd::compress(raw, {.level = zlvl});
        if (zstd_coded.size() < best_size) {
            best_codec = kCodecZstd19;
            best_size = zstd_coded.size();
            best_data = std::move(zstd_coded);
        }
    }
    if (best_codec == kCodecRaw) return {kCodecRaw, std::move(raw)};
    return {best_codec, std::move(best_data)};
}

std::size_t gguf_worker_count(std::size_t jobs) {
    if (jobs <= 1u) return 1u;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t cap = std::min<std::size_t>(hw == 0u ? 1u : static_cast<std::size_t>(hw), 64u);
    return std::min(jobs, cap);
}

void encode_streams_parallel(
    std::map<std::string, std::vector<std::uint8_t>>& streams,
    std::vector<StreamMeta>& stream_metas,
    std::vector<std::vector<std::uint8_t>>& coded_streams,
    std::size_t& total_coded
) {
    const std::size_t n = streams.size();
    std::vector<std::pair<std::string, std::vector<std::uint8_t>*>> items;
    items.reserve(n);
    std::uint64_t total_raw = 0;
    for (auto& kv : streams) {
        items.push_back({kv.first, &kv.second});
        total_raw += kv.second.size();
    }
    stream_metas.resize(n);
    coded_streams.resize(n);

    std::vector<std::size_t> work_order(n);
    for (std::size_t i = 0; i < n; ++i) work_order[i] = i;
    std::stable_sort(work_order.begin(), work_order.end(), [&](std::size_t a, std::size_t b) {
        return items[a].second->size() > items[b].second->size();
    });

    const std::size_t workers = (total_raw >= 262144u) ? gguf_worker_count(n) : 1u;
    if (workers <= 1u) {
        for (const std::size_t i : work_order) {
            const std::size_t raw_sz = items[i].second->size();
            auto enc = compress_stream_adaptive(std::move(*items[i].second));
            items[i].second->clear();
            items[i].second->shrink_to_fit();
            stream_metas[i] = {items[i].first, raw_sz, enc.codec, enc.data.size()};
            coded_streams[i] = std::move(enc.data);
        }
    } else {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    const std::size_t k = next.fetch_add(1u, std::memory_order_relaxed);
                    if (k >= n) break;
                    const std::size_t i = work_order[k];
                    const std::size_t raw_sz = items[i].second->size();
                    auto enc = compress_stream_adaptive(std::move(*items[i].second));
                    items[i].second->clear();
                    items[i].second->shrink_to_fit();
                    stream_metas[i] = {items[i].first, raw_sz, enc.codec, enc.data.size()};
                    coded_streams[i] = std::move(enc.data);
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    streams.clear();
    total_coded = 0;
    for (const auto& cs : coded_streams) total_coded += cs.size();
}

std::vector<std::uint8_t> decompress_stream(std::uint8_t codec, std::span<const std::uint8_t> coded, std::uint64_t raw_size);

struct DecodedStreams {
    std::map<std::string, std::vector<std::uint8_t>> owned;
    std::map<std::string, std::span<const std::uint8_t>> views;
    bool borrows_payload = false;
};

DecodedStreams decode_streams_parallel(
    const std::vector<StreamMeta>& stream_metas,
    const std::vector<std::uint8_t>& payload,
    std::uint64_t& pos
) {
    const std::size_t n = stream_metas.size();
    std::vector<std::span<const std::uint8_t>> slices(n);
    std::uint64_t total_decode_raw = 0;
    std::vector<std::size_t> decode_indices;
    decode_indices.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        slices[i] = std::span<const std::uint8_t>(payload.data() + pos, static_cast<std::size_t>(stream_metas[i].coded_size));
        pos += stream_metas[i].coded_size;
        if (stream_metas[i].codec == kCodecRaw) {
            if (slices[i].size() != stream_metas[i].raw_size) {
                throw std::runtime_error("GGUF raw stream size mismatch");
            }
        } else {
            decode_indices.push_back(i);
            total_decode_raw += stream_metas[i].raw_size;
        }
    }
    std::stable_sort(decode_indices.begin(), decode_indices.end(), [&](std::size_t a, std::size_t b) {
        return stream_metas[a].raw_size > stream_metas[b].raw_size;
    });
    std::vector<std::vector<std::uint8_t>> results(n);
    const std::size_t workers = (total_decode_raw >= 262144u) ? gguf_worker_count(decode_indices.size()) : 1u;
    if (workers <= 1u) {
        for (const std::size_t i : decode_indices) {
            results[i] = decompress_stream(stream_metas[i].codec, slices[i], stream_metas[i].raw_size);
        }
    } else {
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        std::string err_msg;
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    const std::size_t k = next.fetch_add(1u, std::memory_order_relaxed);
                    if (k >= decode_indices.size() || failed.load(std::memory_order_relaxed)) break;
                    const std::size_t i = decode_indices[k];
                    try {
                        results[i] = decompress_stream(stream_metas[i].codec, slices[i], stream_metas[i].raw_size);
                    } catch (const std::exception& exc) {
                        if (!failed.exchange(true)) err_msg = exc.what();
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        if (failed.load()) throw std::runtime_error(err_msg.empty() ? "parallel GGUF stream decode failed" : err_msg);
    }
    DecodedStreams out;
    for (std::size_t i = 0; i < n; ++i) {
        if (stream_metas[i].codec == kCodecRaw) {
            if (slices[i].size() >= 64ull * 1024ull * 1024ull) {
                out.views.emplace(stream_metas[i].name, slices[i]);
                out.borrows_payload = true;
            } else {
                auto [it, _] = out.owned.emplace(stream_metas[i].name, std::vector<std::uint8_t>(slices[i].begin(), slices[i].end()));
                out.views.emplace(stream_metas[i].name, std::span<const std::uint8_t>(it->second));
            }
        } else {
            auto [it, _] = out.owned.emplace(stream_metas[i].name, std::move(results[i]));
            out.views.emplace(stream_metas[i].name, std::span<const std::uint8_t>(it->second));
        }
    }
    return out;
}

std::vector<std::uint8_t> decompress_zstd_exact(std::span<const std::uint8_t> coded, std::uint64_t expected_size) {
    const auto content_size = halo::zstd::frame_content_size(coded);
    if (content_size >= halo::zstd::invalid_size) throw std::runtime_error("GGUF stream requires sized zstd frame");
    if (content_size != expected_size) throw std::runtime_error("GGUF zstd stream size mismatch");
    auto decoded = halo::zstd::decompress(coded, {.max_output = static_cast<std::size_t>(expected_size)});
    if (decoded.size() != expected_size) throw std::runtime_error("GGUF zstd decompressed size mismatch");
    return decoded;
}

std::vector<std::uint8_t> decompress_stream(std::uint8_t codec, std::span<const std::uint8_t> coded, std::uint64_t raw_size) {
    if (codec == kCodecRaw) {
        if (coded.size() != raw_size) throw std::runtime_error("GGUF raw stream size mismatch");
        return {coded.begin(), coded.end()};
    }
    if (codec == kCodecRansO0) return rans_o0_decode(coded, static_cast<std::size_t>(raw_size));
    if (codec == kCodecZstd19) return decompress_zstd_exact(coded, raw_size);
    throw std::runtime_error("unknown GGUF stream codec");
}

// ---------------------------------------------------------------------------
// Legacy HGN1 / HGW2 Component Helpers & Decoder (100% Backward Compatible)
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> merge_positions(const std::map<std::string, std::vector<std::uint8_t>>& components, const std::string& prefix, std::uint64_t size, std::uint64_t width) {
    std::vector<std::uint8_t> out(size);
    for (std::uint64_t offset = 0; offset < width; ++offset) {
        const auto& lane = components.at(prefix + ".p" + std::to_string(offset));
        for (std::uint64_t i = 0; i < lane.size(); ++i) out[offset + i * width] = lane[i];
    }
    return out;
}

std::vector<std::uint8_t> rebuild_components_legacy(std::int32_t type_id, const std::map<std::string, std::vector<std::uint8_t>>& components, std::uint64_t tensor_nbytes) {
    if (components.count("raw") != 0) return components.at("raw");
    const auto q = kQuantComponents.find(type_id);
    if (q != kQuantComponents.end()) {
        const auto& type = kGgmlTypes.at(type_id);
        const auto block_count = tensor_nbytes / type.type_size;
        std::map<std::string, std::vector<std::uint8_t>> sources;
        for (const auto& spec : q->second) sources[spec.name] = merge_positions(components, spec.name, block_count * spec.size, spec.size);
        std::vector<std::uint8_t> out(block_count * type.type_size);
        for (std::uint64_t block = 0; block < block_count; ++block) {
            const auto block_start = block * type.type_size;
            for (const auto& spec : q->second) {
                const auto& source = sources[spec.name];
                std::copy(source.begin() + static_cast<std::ptrdiff_t>(block * spec.size),
                          source.begin() + static_cast<std::ptrdiff_t>((block + 1u) * spec.size),
                          out.begin() + static_cast<std::ptrdiff_t>(block_start + spec.offset));
            }
        }
        return out;
    }
    std::vector<std::string> byte_names;
    for (const auto& item : components) {
        if (item.first.rfind("byte", 0) == 0) byte_names.push_back(item.first);
    }
    std::sort(byte_names.begin(), byte_names.end(), [](const std::string& a, const std::string& b) {
        return std::stoi(a.substr(4)) < std::stoi(b.substr(4));
    });
    if (!byte_names.empty()) {
        std::vector<std::uint8_t> out(tensor_nbytes);
        for (std::size_t lane_id = 0; lane_id < byte_names.size(); ++lane_id) {
            const auto& lane = components.at(byte_names[lane_id]);
            for (std::uint64_t i = 0; i < lane.size(); ++i) out[lane_id + i * byte_names.size()] = lane[i];
        }
        return out;
    }
    throw std::runtime_error("cannot rebuild GGUF tensor components");
}

std::vector<std::uint8_t> decode_frame_hgw2(const std::vector<std::uint8_t>& frame) {
    if (frame.size() < 28u || std::string_view(reinterpret_cast<const char*>(frame.data()), 4) != "HGW2") {
        throw std::runtime_error("not a HALO native GGUF frame");
    }
    std::uint64_t pos = 4;
    const auto raw_size = read_u64(frame, pos);
    const auto data_offset = read_u64(frame, pos);
    const auto tensor_count = read_u32(frame, pos);
    const auto stream_count = read_u32(frame, pos);
    if (tensor_count > kMaxTensors || stream_count > kMaxStreams) {
        throw std::runtime_error("HGW2 table bounds exceeded");
    }
    if (data_offset > raw_size) throw std::runtime_error("HGW2 data_offset exceeds raw_size");
    std::vector<StreamRef> stream_refs;
    stream_refs.reserve(stream_count);
    for (std::uint32_t i = 0; i < stream_count; ++i) {
        StreamRef ref;
        ref.name = read_string16(frame, pos);
        ref.size = read_u64(frame, pos);
        stream_refs.push_back(std::move(ref));
    }
    std::vector<TensorRef> tensors;
    tensors.reserve(tensor_count);
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        TensorRef tensor;
        tensor.name = read_string16(frame, pos);
        tensor.type_id = read_i32(frame, pos);
        tensor.nbytes = read_u64(frame, pos);
        tensor.pad_len = read_u64(frame, pos);
        const auto component_count = read_u32(frame, pos);
        if (component_count > 128u) throw std::runtime_error("HGW2 component count exceeds bounds");
        tensor.components.reserve(component_count);
        for (std::uint32_t j = 0; j < component_count; ++j) {
            ComponentRef component;
            component.name = read_string16(frame, pos);
            component.stream = read_string16(frame, pos);
            component.size = read_u64(frame, pos);
            tensor.components.push_back(std::move(component));
        }
        tensors.push_back(std::move(tensor));
    }
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> streams;
    for (auto& ref : stream_refs) {
        if (ref.size > frame.size() - pos) throw std::runtime_error("native frame stream extends past EOF");
        ref.offset = pos;
        streams[ref.name] = {ref.offset, ref.size};
        pos += ref.size;
    }
    std::map<std::string, std::uint64_t> cursors;
    auto take = [&](const std::string& name, std::uint64_t size) {
        auto source = streams.at(name);
        auto& cursor = cursors[name];
        if (size > source.second - cursor) throw std::runtime_error("native frame stream overread");
        std::vector<std::uint8_t> out(
            frame.begin() + static_cast<std::ptrdiff_t>(source.first + cursor),
            frame.begin() + static_cast<std::ptrdiff_t>(source.first + cursor + size)
        );
        cursor += size;
        return out;
    };

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(raw_size));
    append_bytes(out, take("meta/prefix", data_offset));
    for (const auto& tensor : tensors) {
        std::map<std::string, std::vector<std::uint8_t>> components;
        for (const auto& component : tensor.components) components[component.name] = take(component.stream, component.size);
        append_bytes(out, rebuild_components_legacy(tensor.type_id, components, tensor.nbytes));
        append_bytes(out, take("tensor/padding", tensor.pad_len));
    }
    append_bytes(out, take("meta/suffix", streams.at("meta/suffix").second));
    if (out.size() != raw_size) throw std::runtime_error("native frame rebuilt size mismatch");
    return out;
}

std::vector<std::uint8_t> decode_payload_hgn1(const std::vector<std::uint8_t>& payload) {
    std::uint64_t pos = 4;
    const auto compressor = read_string16(payload, pos);
    std::span<const std::uint8_t> compressed(payload.data() + pos, payload.size() - static_cast<std::size_t>(pos));
    if (compressor == "none") return decode_frame_hgw2({compressed.begin(), compressed.end()});
    if (compressor != "zstd-19") throw std::runtime_error("unknown native weight compressor");
    const auto content_size = halo::zstd::frame_content_size(compressed);
    if (content_size >= halo::zstd::invalid_size) throw std::runtime_error("native weight payload requires a sized zstd frame");
    auto frame = halo::zstd::decompress(compressed, {.max_output = static_cast<std::size_t>(content_size)});
    if (frame.size() != content_size) throw std::runtime_error("zstd decompressed size mismatch");
    return decode_frame_hgw2(frame);
}

// ---------------------------------------------------------------------------
// Compact Standalone Component Split / Merge (HGN2 & HGD2 fallback)
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_gguf_standalone(
    std::int32_t type_id,
    std::span<const std::uint8_t> payload
) {
    const auto q = kQuantComponents.find(type_id);
    if (q != kQuantComponents.end()) {
        const auto& type = kGgmlTypes.at(type_id);
        if (payload.size() % type.type_size != 0u) throw std::runtime_error("quant tensor not block-aligned");
        const std::size_t blocks = payload.size() / static_cast<std::size_t>(type.type_size);
        std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
        for (const auto& spec : q->second) {
            if ((spec.name == "d" && type_id != 15) || spec.name == "dm" || spec.name == "ds") {
                // Split FP16 scales into high-byte (sign+exp, highly compressible) and low-byte.
                const std::size_t n_fp16 = blocks * static_cast<std::size_t>(spec.size / 2u);
                std::vector<std::uint8_t> hi;
                std::vector<std::uint8_t> lo;
                hi.reserve(n_fp16);
                lo.reserve(n_fp16);
                for (std::size_t b = 0; b < blocks; ++b) {
                    const std::uint8_t* p = payload.data() + b * type.type_size + spec.offset;
                    for (std::size_t k = 0; k < spec.size; k += 2u) {
                        lo.push_back(p[k]);
                        hi.push_back(p[k + 1u]);
                    }
                }
                out.push_back({spec.name + ".hi", std::move(hi)});
                out.push_back({spec.name + ".lo", std::move(lo)});
            } else {
                std::vector<std::uint8_t> part;
                part.reserve(blocks * static_cast<std::size_t>(spec.size));
                for (std::size_t b = 0; b < blocks; ++b) {
                    const std::uint8_t* p = payload.data() + b * type.type_size + spec.offset;
                    part.insert(part.end(), p, p + spec.size);
                }
                out.push_back({spec.name, std::move(part)});
            }
        }
        return out;
    }
    // BF16 (30): DFloat11 exact exponent / sign+mantissa split!
    if (type_id == 30 && (payload.size() % 2u) == 0u) {
        const std::size_t n = payload.size() / 2u;
        std::vector<std::uint8_t> exp_v(n);
        std::vector<std::uint8_t> sm_v(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint16_t u = read_le16(payload.data() + i * 2u);
            exp_v[i] = static_cast<std::uint8_t>((u >> 7u) & 0xffu);
            sm_v[i] = static_cast<std::uint8_t>(((u >> 8u) & 0x80u) | (u & 0x7fu));
        }
        return {{"df11_exp", std::move(exp_v)}, {"df11_sm", std::move(sm_v)}};
    }
    const auto& type = kGgmlTypes.at(type_id);
    if (type.block_size == 1u && (type.type_size == 2u || type.type_size == 4u || type.type_size == 8u)) {
        const std::size_t elems = payload.size() / static_cast<std::size_t>(type.type_size);
        std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
        for (std::size_t lane_id = 0; lane_id < type.type_size; ++lane_id) {
            std::vector<std::uint8_t> lane(elems);
            for (std::size_t i = 0; i < elems; ++i) lane[i] = payload[i * type.type_size + lane_id];
            out.push_back({"byte" + std::to_string(lane_id), std::move(lane)});
        }
        return out;
    }
    return {{"raw", {payload.begin(), payload.end()}}};
}

std::vector<std::uint8_t> merge_gguf_standalone(
    std::int32_t type_id,
    const std::map<std::string, std::span<const std::uint8_t>>& comps,
    std::uint64_t tensor_nbytes
) {
    if (const auto it = comps.find("raw"); it != comps.end()) {
        return {it->second.begin(), it->second.end()};
    }
    if (type_id == 30 && comps.count("df11_exp") != 0u) {
        const auto exp_s = comps.at("df11_exp");
        const auto sm_s = comps.at("df11_sm");
        const std::size_t n = static_cast<std::size_t>(tensor_nbytes / 2u);
        if (exp_s.size() != n || sm_s.size() != n) throw std::runtime_error("HGN2 BF16 size mismatch");
        std::vector<std::uint8_t> out(static_cast<std::size_t>(tensor_nbytes));
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint16_t u = static_cast<std::uint16_t>(
                (static_cast<std::uint16_t>(sm_s[i] & 0x80u) << 8u) |
                (static_cast<std::uint16_t>(exp_s[i]) << 7u) |
                static_cast<std::uint16_t>(sm_s[i] & 0x7fu)
            );
            write_le16(out.data() + i * 2u, u);
        }
        return out;
    }
    const auto q = kQuantComponents.find(type_id);
    if (q != kQuantComponents.end()) {
        const auto& type = kGgmlTypes.at(type_id);
        const std::size_t blocks = static_cast<std::size_t>(tensor_nbytes / type.type_size);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(tensor_nbytes));
        for (const auto& spec : q->second) {
            if ((spec.name == "d" && type_id != 15) || spec.name == "dm" || spec.name == "ds") {
                const auto hi = comps.at(spec.name + ".hi");
                const auto lo = comps.at(spec.name + ".lo");
                const std::size_t per_blk = static_cast<std::size_t>(spec.size / 2u);
                if (hi.size() != blocks * per_blk || lo.size() != blocks * per_blk) {
                    throw std::runtime_error("HGN2 scale size mismatch");
                }
                std::size_t idx = 0;
                for (std::size_t b = 0; b < blocks; ++b) {
                    std::uint8_t* p = out.data() + b * type.type_size + spec.offset;
                    for (std::size_t k = 0; k < spec.size; k += 2u) {
                        p[k] = lo[idx];
                        p[k + 1u] = hi[idx];
                        ++idx;
                    }
                }
            } else {
                const auto part = comps.at(spec.name);
                if (part.size() != blocks * spec.size) throw std::runtime_error("HGN2 component size mismatch");
                for (std::size_t b = 0; b < blocks; ++b) {
                    std::copy(part.data() + b * spec.size,
                              part.data() + (b + 1u) * spec.size,
                              out.data() + b * type.type_size + spec.offset);
                }
            }
        }
        return out;
    }
    const auto& type = kGgmlTypes.at(type_id);
    if (type.block_size == 1u && (type.type_size == 2u || type.type_size == 4u || type.type_size == 8u)) {
        const std::size_t elems = static_cast<std::size_t>(tensor_nbytes / type.type_size);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(tensor_nbytes));
        for (std::size_t lane_id = 0; lane_id < type.type_size; ++lane_id) {
            const auto lane = comps.at("byte" + std::to_string(lane_id));
            if (lane.size() != elems) throw std::runtime_error("HGN2 byte lane size mismatch");
            for (std::size_t i = 0; i < elems; ++i) out[i * type.type_size + lane_id] = lane[i];
        }
        return out;
    }
    throw std::runtime_error("HGN2 unsupported tensor rebuild");
}

// ---------------------------------------------------------------------------
// HGN2 (Standalone) & HGD2 (Tensor-Delta) Unified Adaptive Encoder/Decoder
// ---------------------------------------------------------------------------

struct DonorTensorView {
    std::int32_t type_id = 0;
    const std::uint8_t* ptr = nullptr;
    std::uint64_t nbytes = 0;
};

bool should_use_quant_delta(
    std::int32_t type_id,
    const std::uint8_t* t_ptr,
    const std::uint8_t* d_ptr,
    std::uint64_t nbytes
) {
    const auto q = kQuantComponents.find(type_id);
    if (q == kQuantComponents.end()) return false;
    const auto& type = kGgmlTypes.at(type_id);
    const std::uint64_t blocks = nbytes / type.type_size;
    if (blocks == 0u) return false;
    const std::uint64_t sample_blocks = std::min<std::uint64_t>(blocks, 1024u);
    const std::uint64_t step = std::max<std::uint64_t>(1u, blocks / sample_blocks);

    std::uint64_t small_bytes = 0;
    std::uint64_t total_bytes = 0;
    for (std::uint64_t b = 0, c = 0; b < blocks && c < sample_blocks; b += step, ++c) {
        const std::uint8_t* tb = t_ptr + b * type.type_size;
        const std::uint8_t* db = d_ptr + b * type.type_size;
        for (const auto& spec : q->second) {
            const CompDeltaOp op = component_delta_op(type_id, spec.name);
            if (op == CompDeltaOp::Fp16Sub) {
                for (std::uint64_t k = 0; k < spec.size; k += 2u) {
                    const std::uint16_t zz = zigzag16_enc(static_cast<std::uint16_t>(
                        fp16_to_ordered(read_le16(tb + spec.offset + k)) -
                        fp16_to_ordered(read_le16(db + spec.offset + k))
                    ));
                    if (zz < 32u) small_bytes += 2u;
                    total_bytes += 2u;
                }
            } else if (op == CompDeltaOp::NibbleSub) {
                for (std::uint64_t k = 0; k < spec.size; ++k) {
                    const std::uint8_t zb = nibble_delta_enc(tb[spec.offset + k], db[spec.offset + k]);
                    if ((zb & 0x0fu) <= 2u && (zb >> 4u) <= 2u) ++small_bytes;
                    ++total_bytes;
                }
            } else if (op == CompDeltaOp::ByteSub) {
                for (std::uint64_t k = 0; k < spec.size; ++k) {
                    const std::uint8_t zb = zigzag8_enc(static_cast<std::uint8_t>(tb[spec.offset + k] - db[spec.offset + k]));
                    if (zb <= 16u) ++small_bytes;
                    ++total_bytes;
                }
            } else {
                for (std::uint64_t k = 0; k < spec.size; ++k) {
                    if ((tb[spec.offset + k] ^ db[spec.offset + k]) == 0u) ++small_bytes;
                    ++total_bytes;
                }
            }
        }
    }
    // Delta beats standalone easily whenever >= 30% of transformed symbols fall into the tiny-delta core.
    return total_bytes > 0u && (small_bytes * 100u >= total_bytes * 30u);
}

std::vector<std::uint8_t> encode_gguf_core(
    std::span<const std::uint8_t> target_data,
    const std::map<std::string, DonorTensorView>* donor_map,
    const char magic4[4]
) {
    const auto info = parse_gguf(target_data);
    std::map<std::string, std::vector<std::uint8_t>> streams;
    std::vector<TensorRef> tensor_refs;
    tensor_refs.reserve(info.tensors.size());

    append_stream_span(streams, "meta/prefix", {target_data.data(), static_cast<std::size_t>(info.data_offset)});

    for (std::size_t t_idx = 0; t_idx < info.tensors.size(); ++t_idx) {
        const auto& tensor = info.tensors[t_idx];
        const std::uint64_t tensor_start = info.data_offset + tensor.rel_offset;
        const std::uint8_t* t_ptr = target_data.data() + tensor_start;
        const std::span<const std::uint8_t> t_span(t_ptr, static_cast<std::size_t>(tensor.nbytes));

        TensorRef ref;
        ref.name = tensor.name;
        ref.type_id = tensor.type_id;
        ref.nbytes = tensor.nbytes;
        ref.pad_len = tensor.padded_nbytes - tensor.nbytes;

        bool handled = false;
        if (donor_map != nullptr) {
            const auto dit = donor_map->find(tensor.name);
            if (dit != donor_map->end() && dit->second.type_id == tensor.type_id && dit->second.nbytes == tensor.nbytes) {
                const std::uint8_t* d_ptr = dit->second.ptr;
                if (tensor.nbytes == 0u || std::equal(t_ptr, t_ptr + tensor.nbytes, d_ptr)) {
                    ref.delta_mode = kGgufDeltaIdentical;
                    handled = true;
                } else if ((tensor.type_id == 1 || tensor.type_id == 30) && (tensor.nbytes % 2u) == 0u) {
                    const std::size_t elems = static_cast<std::size_t>(tensor.nbytes / 2u);
                    const std::size_t sn = std::min<std::size_t>(elems, 4096u);
                    const std::size_t step = std::max<std::size_t>(1u, elems / sn);
                    std::uint64_t bsum = 0, cnt = 0;
                    for (std::size_t i = 0; i < elems && cnt < sn; i += step, ++cnt) {
                        const std::uint16_t zz = zigzag16_enc(static_cast<std::uint16_t>(
                            fp16_to_ordered(read_le16(t_ptr + i * 2u)) - fp16_to_ordered(read_le16(d_ptr + i * 2u))
                        ));
                        bsum += bitlen_u32(zz);
                    }
                    if (cnt > 0u && bsum * 10u <= cnt * 94u) {
                        ref.delta_mode = kGgufDeltaOrdered16;
                        std::vector<std::uint8_t> hi, lo0, lo1;
                        hi.reserve(elems);
                        for (std::size_t i = 0; i < elems; ++i) {
                            const std::uint16_t zz = zigzag16_enc(static_cast<std::uint16_t>(
                                fp16_to_ordered(read_le16(t_ptr + i * 2u)) - fp16_to_ordered(read_le16(d_ptr + i * 2u))
                            ));
                            const std::uint8_t h = static_cast<std::uint8_t>(zz >> 8u);
                            const std::uint8_t l = static_cast<std::uint8_t>(zz & 0xffu);
                            hi.push_back(h);
                            if (h == 0u) lo0.push_back(l);
                            else lo1.push_back(l);
                        }
                        const std::string pfx = (tensor.nbytes >= 32768u) ? ("gd16/" + std::to_string(t_idx) + "/") : "gd16/small/";
                        auto emit = [&](const char* cname, const std::vector<std::uint8_t>& v) {
                            if (v.empty()) return;
                            const std::string sname = pfx + cname;
                            append_stream(streams, sname, v);
                            ref.components.push_back({cname, sname, static_cast<std::uint64_t>(v.size())});
                        };
                        emit("hi", hi);
                        emit("lo0", lo0);
                        emit("lo1", lo1);
                        handled = true;
                    }
                } else if (tensor.type_id == 0 && (tensor.nbytes % 4u) == 0u) {
                    const std::size_t elems = static_cast<std::size_t>(tensor.nbytes / 4u);
                    const std::size_t sn = std::min<std::size_t>(elems, 4096u);
                    const std::size_t step = std::max<std::size_t>(1u, elems / sn);
                    std::uint64_t bsum = 0, cnt = 0;
                    for (std::size_t i = 0; i < elems && cnt < sn; i += step, ++cnt) {
                        const std::uint32_t zz = zigzag32_enc(fp32_to_ordered(read_le32(t_ptr + i * 4u)) - fp32_to_ordered(read_le32(d_ptr + i * 4u)));
                        bsum += bitlen_u32(zz);
                    }
                    if (cnt > 0u && bsum * 10u <= cnt * 245u) {
                        ref.delta_mode = kGgufDeltaOrdered32;
                        std::vector<std::uint8_t> b3, b2z, b2nz, b1z, b1nz, b0z, b0nz;
                        b3.reserve(elems);
                        for (std::size_t i = 0; i < elems; ++i) {
                            const std::uint32_t zz = zigzag32_enc(fp32_to_ordered(read_le32(t_ptr + i * 4u)) - fp32_to_ordered(read_le32(d_ptr + i * 4u)));
                            const std::uint8_t x3 = static_cast<std::uint8_t>((zz >> 24u) & 0xffu);
                            const std::uint8_t x2 = static_cast<std::uint8_t>((zz >> 16u) & 0xffu);
                            const std::uint8_t x1 = static_cast<std::uint8_t>((zz >> 8u) & 0xffu);
                            const std::uint8_t x0 = static_cast<std::uint8_t>(zz & 0xffu);
                            b3.push_back(x3);
                            if (x3 == 0u) {
                                b2z.push_back(x2);
                                if (x2 == 0u) {
                                    b1z.push_back(x1);
                                    if (x1 == 0u) b0z.push_back(x0);
                                    else b0nz.push_back(x0);
                                } else {
                                    b1nz.push_back(x1);
                                    b0nz.push_back(x0);
                                }
                            } else {
                                b2nz.push_back(x2);
                                b1nz.push_back(x1);
                                b0nz.push_back(x0);
                            }
                        }
                        const std::string pfx = (tensor.nbytes >= 65536u) ? ("gd32/" + std::to_string(t_idx) + "/") : "gd32/small/";
                        auto emit = [&](const char* cname, const std::vector<std::uint8_t>& v) {
                            if (v.empty()) return;
                            const std::string sname = pfx + cname;
                            append_stream(streams, sname, v);
                            ref.components.push_back({cname, sname, static_cast<std::uint64_t>(v.size())});
                        };
                        emit("b3", b3); emit("b2z", b2z); emit("b2nz", b2nz);
                        emit("b1z", b1z); emit("b1nz", b1nz); emit("b0z", b0z); emit("b0nz", b0nz);
                        handled = true;
                    }
                } else if (should_use_quant_delta(tensor.type_id, t_ptr, d_ptr, tensor.nbytes)) {
                    ref.delta_mode = kGgufDeltaQuantSub;
                    const auto& type = kGgmlTypes.at(tensor.type_id);
                    const auto& specs = kQuantComponents.at(tensor.type_id);
                    const std::size_t blocks = static_cast<std::size_t>(tensor.nbytes / type.type_size);
                    const std::string pfx = (tensor.nbytes >= 65536u)
                                                ? ("gdq/" + std::to_string(t_idx) + "/")
                                                : ("gdq/small/" + type.name + "/");
                    for (const auto& spec : specs) {
                        const CompDeltaOp op = component_delta_op(tensor.type_id, spec.name);
                        if (op == CompDeltaOp::Fp16Sub) {
                            const std::size_t n_fp16 = blocks * static_cast<std::size_t>(spec.size / 2u);
                            std::vector<std::uint8_t> hi, lo0, lo1;
                            hi.reserve(n_fp16);
                            for (std::size_t b = 0; b < blocks; ++b) {
                                const std::uint8_t* tb = t_ptr + b * type.type_size + spec.offset;
                                const std::uint8_t* db = d_ptr + b * type.type_size + spec.offset;
                                for (std::size_t k = 0; k < spec.size; k += 2u) {
                                    const std::uint16_t zz = zigzag16_enc(static_cast<std::uint16_t>(
                                        fp16_to_ordered(read_le16(tb + k)) - fp16_to_ordered(read_le16(db + k))
                                    ));
                                    const std::uint8_t h = static_cast<std::uint8_t>(zz >> 8u);
                                    const std::uint8_t l = static_cast<std::uint8_t>(zz & 0xffu);
                                    hi.push_back(h);
                                    if (h == 0u) lo0.push_back(l);
                                    else lo1.push_back(l);
                                }
                            }
                            auto emit = [&](const std::string& cname, const std::vector<std::uint8_t>& v) {
                                if (v.empty()) return;
                                const std::string sname = pfx + cname;
                                append_stream(streams, sname, v);
                                ref.components.push_back({cname, sname, static_cast<std::uint64_t>(v.size())});
                            };
                            emit(spec.name + ".hi", hi);
                            emit(spec.name + ".lo0", lo0);
                            emit(spec.name + ".lo1", lo1);
                        } else {
                            std::vector<std::uint8_t> delta(blocks * static_cast<std::size_t>(spec.size));
                            std::size_t out_i = 0;
                            for (std::size_t b = 0; b < blocks; ++b) {
                                const std::uint8_t* tb = t_ptr + b * type.type_size + spec.offset;
                                const std::uint8_t* db = d_ptr + b * type.type_size + spec.offset;
                                if (op == CompDeltaOp::NibbleSub) {
                                    for (std::size_t k = 0; k < spec.size; ++k) delta[out_i++] = nibble_delta_enc(tb[k], db[k]);
                                } else if (op == CompDeltaOp::ByteSub) {
                                    for (std::size_t k = 0; k < spec.size; ++k) {
                                        delta[out_i++] = zigzag8_enc(static_cast<std::uint8_t>(tb[k] - db[k]));
                                    }
                                } else {
                                    for (std::size_t k = 0; k < spec.size; ++k) delta[out_i++] = static_cast<std::uint8_t>(tb[k] ^ db[k]);
                                }
                            }
                            const std::string sname = pfx + spec.name;
                            append_stream(streams, sname, delta);
                            ref.components.push_back({spec.name, sname, static_cast<std::uint64_t>(delta.size())});
                        }
                    }
                    handled = true;
                }
            }
        }

        if (!handled) {
            ref.delta_mode = kGgufDeltaStandalone;
            const auto& type = kGgmlTypes.at(tensor.type_id);
            for (auto& comp : split_gguf_standalone(tensor.type_id, t_span)) {
                const std::string sname = "tensor/" + type.name + "/" + comp.first;
                append_stream(streams, sname, comp.second);
                ref.components.push_back({comp.first, sname, static_cast<std::uint64_t>(comp.second.size())});
            }
        }

        append_stream_span(streams, "tensor/padding", {t_ptr + tensor.nbytes, static_cast<std::size_t>(ref.pad_len)});
        tensor_refs.push_back(std::move(ref));
    }

    std::uint64_t blob_bytes = 0;
    for (const auto& t : info.tensors) blob_bytes += t.padded_nbytes;
    const std::uint64_t suffix_off = info.data_offset + blob_bytes;
    const std::uint64_t suffix_len = target_data.size() - suffix_off;
    append_stream_span(streams, "meta/suffix", {target_data.data() + suffix_off, static_cast<std::size_t>(suffix_len)});

    std::vector<StreamMeta> stream_metas;
    std::vector<std::vector<std::uint8_t>> coded_streams;
    std::size_t total_coded = 0;
    encode_streams_parallel(streams, stream_metas, coded_streams, total_coded);

    std::vector<std::uint8_t> meta_raw;
    append_u64(meta_raw, target_data.size());
    append_u64(meta_raw, info.data_offset);
    append_u64(meta_raw, suffix_len);
    append_u32(meta_raw, static_cast<std::uint32_t>(tensor_refs.size()));
    append_u32(meta_raw, static_cast<std::uint32_t>(stream_metas.size()));
    for (const auto& s : stream_metas) {
        append_string16(meta_raw, s.name);
        append_u64(meta_raw, s.raw_size);
        append_u8(meta_raw, s.codec);
        append_u64(meta_raw, s.coded_size);
    }
    for (const auto& t : tensor_refs) {
        append_string16(meta_raw, t.name);
        append_i32(meta_raw, t.type_id);
        append_u64(meta_raw, t.nbytes);
        append_u64(meta_raw, t.pad_len);
        append_u8(meta_raw, t.delta_mode);
        append_u32(meta_raw, static_cast<std::uint32_t>(t.components.size()));
        for (const auto& c : t.components) {
            append_string16(meta_raw, c.name);
            append_string16(meta_raw, c.stream);
            append_u64(meta_raw, c.size);
        }
    }

    std::uint8_t meta_codec = kCodecRaw;
    std::vector<std::uint8_t> meta_coded = halo::zstd::compress(meta_raw, {.level = (meta_raw.size() <= 16384u ? 19 : 3)});
    if (meta_coded.size() < meta_raw.size()) meta_codec = kCodecZstd19;
    else meta_coded = meta_raw;

    std::vector<std::uint8_t> payload;
    payload.reserve(21u + meta_coded.size() + total_coded);
    payload.insert(payload.end(), magic4, magic4 + 4);
    append_u8(payload, meta_codec);
    append_u64(payload, meta_raw.size());
    append_u64(payload, meta_coded.size());
    append_bytes(payload, meta_coded);
    for (auto& cs : coded_streams) {
        append_bytes(payload, cs);
        cs.clear();
        cs.shrink_to_fit();
    }
    return payload;
}

std::vector<std::uint8_t> decode_gguf_core(
    const std::vector<std::uint8_t>& payload,
    const std::map<std::string, DonorTensorView>* donor_map,
    const char expected_magic[4],
    std::vector<std::uint8_t>* releasable_payload = nullptr
) {
    if (payload.size() < 21u || std::string_view(reinterpret_cast<const char*>(payload.data()), 4) != std::string_view(expected_magic, 4)) {
        throw std::runtime_error("invalid HALO GGUF payload magic");
    }
    std::uint64_t pos = 4;
    const std::uint8_t meta_codec = read_u8(payload, pos);
    const std::uint64_t meta_raw_size = read_u64(payload, pos);
    const std::uint64_t meta_coded_size = read_u64(payload, pos);
    if (meta_raw_size > kMaxMetaBytes) throw std::runtime_error("GGUF metadata size exceeds limit");
    if (meta_coded_size > payload.size() - pos) throw std::runtime_error("GGUF metadata extends past EOF");

    const std::span<const std::uint8_t> meta_span(payload.data() + pos, static_cast<std::size_t>(meta_coded_size));
    pos += meta_coded_size;
    std::vector<std::uint8_t> meta;
    if (meta_codec == kCodecRaw) {
        if (meta_coded_size != meta_raw_size) throw std::runtime_error("GGUF raw metadata size mismatch");
        meta.assign(meta_span.begin(), meta_span.end());
    } else if (meta_codec == kCodecZstd19) {
        meta = decompress_zstd_exact(meta_span, meta_raw_size);
    } else {
        throw std::runtime_error("unknown GGUF metadata codec");
    }

    std::uint64_t mpos = 0;
    const std::uint64_t raw_size = read_u64(meta, mpos);
    const std::uint64_t data_offset = read_u64(meta, mpos);
    const std::uint64_t suffix_len = read_u64(meta, mpos);
    const std::uint32_t tensor_count = read_u32(meta, mpos);
    const std::uint32_t stream_count = read_u32(meta, mpos);
    if (tensor_count > kMaxTensors || stream_count > kMaxStreams) throw std::runtime_error("GGUF table bounds exceeded");
    if (data_offset > raw_size || suffix_len > raw_size) throw std::runtime_error("GGUF offsets exceed raw_size");

    std::vector<StreamMeta> stream_metas;
    stream_metas.reserve(stream_count);
    std::map<std::string, bool> seen_streams;
    for (std::uint32_t i = 0; i < stream_count; ++i) {
        StreamMeta s;
        s.name = read_string16(meta, mpos);
        if (!seen_streams.emplace(s.name, true).second) {
            throw std::runtime_error("duplicate GGUF stream name: " + s.name);
        }
        s.raw_size = read_u64(meta, mpos);
        s.codec = read_u8(meta, mpos);
        s.coded_size = read_u64(meta, mpos);
        if (s.codec != kCodecRaw && s.codec != kCodecRansO0 && s.codec != kCodecZstd19) {
            throw std::runtime_error("invalid GGUF stream codec");
        }
        stream_metas.push_back(std::move(s));
    }

    std::vector<TensorRef> tensors;
    tensors.reserve(tensor_count);
    std::uint64_t expected_rebuilt = data_offset;
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        TensorRef t;
        t.name = read_string16(meta, mpos);
        t.type_id = read_i32(meta, mpos);
        t.nbytes = read_u64(meta, mpos);
        t.pad_len = read_u64(meta, mpos);
        t.delta_mode = read_u8(meta, mpos);
        const std::uint32_t cc = read_u32(meta, mpos);
        if (cc > 128u) throw std::runtime_error("GGUF component count exceeds bounds");
        if (t.nbytes > raw_size - expected_rebuilt) throw std::runtime_error("GGUF tensor exceeds raw_size");
        expected_rebuilt += t.nbytes;
        if (t.pad_len > raw_size - expected_rebuilt) throw std::runtime_error("GGUF padding exceeds raw_size");
        expected_rebuilt += t.pad_len;
        t.components.reserve(cc);
        for (std::uint32_t j = 0; j < cc; ++j) {
            ComponentRef c;
            c.name = read_string16(meta, mpos);
            c.stream = read_string16(meta, mpos);
            c.size = read_u64(meta, mpos);
            t.components.push_back(std::move(c));
        }
        tensors.push_back(std::move(t));
    }
    if (mpos != meta.size() || suffix_len > raw_size - expected_rebuilt || expected_rebuilt + suffix_len != raw_size) {
        throw std::runtime_error("GGUF rebuilt size mismatch");
    }

    std::uint64_t check_pos = pos;
    for (const auto& s : stream_metas) {
        if (s.coded_size > payload.size() - check_pos) throw std::runtime_error("GGUF coded stream extends past EOF");
        check_pos += s.coded_size;
    }
    if (check_pos != payload.size()) throw std::runtime_error("trailing bytes after GGUF streams");

    auto decoded_streams = decode_streams_parallel(stream_metas, payload, pos);
    if (releasable_payload != nullptr && !decoded_streams.borrows_payload) {
        releasable_payload->clear();
        releasable_payload->shrink_to_fit();
    }

    std::map<std::string, std::uint64_t> cursors;
    auto take_span = [&](const std::string& name, std::uint64_t size) -> std::span<const std::uint8_t> {
        const auto it = decoded_streams.views.find(name);
        if (it == decoded_streams.views.end()) throw std::runtime_error("missing GGUF stream: " + name);
        const auto src = it->second;
        auto& cursor = cursors[name];
        if (size > src.size() - cursor) throw std::runtime_error("GGUF stream overread: " + name);
        const std::span<const std::uint8_t> sp(src.data() + cursor, static_cast<std::size_t>(size));
        cursor += size;
        return sp;
    };

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(raw_size));
    {
        const auto pfx = take_span("meta/prefix", data_offset);
        out.insert(out.end(), pfx.begin(), pfx.end());
    }

    for (const auto& t : tensors) {
        if (t.delta_mode == kGgufDeltaStandalone) {
            std::map<std::string, std::span<const std::uint8_t>> comps;
            for (const auto& c : t.components) comps.emplace(c.name, take_span(c.stream, c.size));
            append_bytes(out, merge_gguf_standalone(t.type_id, comps, t.nbytes));
        } else {
            if (donor_map == nullptr) throw std::runtime_error("HGD2 delta payload requires donor GGUF");
            const auto dit = donor_map->find(t.name);
            if (dit == donor_map->end() || dit->second.type_id != t.type_id || dit->second.nbytes != t.nbytes) {
                throw std::runtime_error("HGD2 donor tensor missing or mismatched: " + t.name);
            }
            const std::uint8_t* d_ptr = dit->second.ptr;
            if (t.delta_mode == kGgufDeltaIdentical) {
                out.insert(out.end(), d_ptr, d_ptr + t.nbytes);
            } else if (t.delta_mode == kGgufDeltaOrdered16) {
                std::span<const std::uint8_t> hi, lo0, lo1;
                for (const auto& c : t.components) {
                    const auto sp = take_span(c.stream, c.size);
                    if (c.name == "hi") hi = sp;
                    else if (c.name == "lo0") lo0 = sp;
                    else if (c.name == "lo1") lo1 = sp;
                }
                const std::size_t elems = static_cast<std::size_t>(t.nbytes / 2u);
                if (hi.size() != elems) throw std::runtime_error("HGD2 ordered16 hi size mismatch");
                const std::size_t off = out.size();
                out.resize(off + static_cast<std::size_t>(t.nbytes));
                std::uint8_t* dst = out.data() + off;
                std::size_t c0 = 0, c1 = 0;
                for (std::size_t i = 0; i < elems; ++i) {
                    const std::uint8_t h = hi[i];
                    std::uint8_t l = 0;
                    if (h == 0u) {
                        if (c0 >= lo0.size()) throw std::runtime_error("HGD2 ordered16 lo0 overread");
                        l = lo0[c0++];
                    } else {
                        if (c1 >= lo1.size()) throw std::runtime_error("HGD2 ordered16 lo1 overread");
                        l = lo1[c1++];
                    }
                    const std::uint16_t zz = static_cast<std::uint16_t>((static_cast<std::uint16_t>(h) << 8u) | l);
                    const std::uint16_t to = static_cast<std::uint16_t>(fp16_to_ordered(read_le16(d_ptr + i * 2u)) + zigzag16_dec(zz));
                    write_le16(dst + i * 2u, ordered_to_fp16(to));
                }
                if (c0 != lo0.size() || c1 != lo1.size()) throw std::runtime_error("HGD2 ordered16 trailing bytes");
            } else if (t.delta_mode == kGgufDeltaOrdered32) {
                std::span<const std::uint8_t> b3, b2z, b2nz, b1z, b1nz, b0z, b0nz;
                for (const auto& c : t.components) {
                    const auto sp = take_span(c.stream, c.size);
                    if (c.name == "b3") b3 = sp;
                    else if (c.name == "b2z") b2z = sp;
                    else if (c.name == "b2nz") b2nz = sp;
                    else if (c.name == "b1z") b1z = sp;
                    else if (c.name == "b1nz") b1nz = sp;
                    else if (c.name == "b0z") b0z = sp;
                    else if (c.name == "b0nz") b0nz = sp;
                }
                const std::size_t elems = static_cast<std::size_t>(t.nbytes / 4u);
                if (b3.size() != elems) throw std::runtime_error("HGD2 ordered32 b3 size mismatch");
                const std::size_t off = out.size();
                out.resize(off + static_cast<std::size_t>(t.nbytes));
                std::uint8_t* dst = out.data() + off;
                std::size_t c2z = 0, c2nz = 0, c1z = 0, c1nz = 0, c0z = 0, c0nz = 0;
                auto take_b = [](std::span<const std::uint8_t> sp, std::size_t& cur, const char* msg) -> std::uint8_t {
                    if (cur >= sp.size()) throw std::runtime_error(msg);
                    return sp[cur++];
                };
                for (std::size_t i = 0; i < elems; ++i) {
                    const std::uint8_t x3 = b3[i];
                    std::uint8_t x2 = 0, x1 = 0, x0 = 0;
                    if (x3 == 0u) {
                        x2 = take_b(b2z, c2z, "HGD2 ordered32 b2z overread");
                        if (x2 == 0u) {
                            x1 = take_b(b1z, c1z, "HGD2 ordered32 b1z overread");
                            x0 = (x1 == 0u) ? take_b(b0z, c0z, "HGD2 ordered32 b0z overread")
                                            : take_b(b0nz, c0nz, "HGD2 ordered32 b0nz overread");
                        } else {
                            x1 = take_b(b1nz, c1nz, "HGD2 ordered32 b1nz overread");
                            x0 = take_b(b0nz, c0nz, "HGD2 ordered32 b0nz overread");
                        }
                    } else {
                        x2 = take_b(b2nz, c2nz, "HGD2 ordered32 b2nz overread");
                        x1 = take_b(b1nz, c1nz, "HGD2 ordered32 b1nz overread");
                        x0 = take_b(b0nz, c0nz, "HGD2 ordered32 b0nz overread");
                    }
                    const std::uint32_t zz = (static_cast<std::uint32_t>(x3) << 24u) |
                                             (static_cast<std::uint32_t>(x2) << 16u) |
                                             (static_cast<std::uint32_t>(x1) << 8u) |
                                             static_cast<std::uint32_t>(x0);
                    const std::uint32_t to = fp32_to_ordered(read_le32(d_ptr + i * 4u)) + zigzag32_dec(zz);
                    write_le32(dst + i * 4u, ordered_to_fp32(to));
                }
                if (c2z != b2z.size() || c2nz != b2nz.size() || c1z != b1z.size() ||
                    c1nz != b1nz.size() || c0z != b0z.size() || c0nz != b0nz.size()) {
                    throw std::runtime_error("HGD2 ordered32 trailing bytes");
                }
            } else if (t.delta_mode == kGgufDeltaQuantSub) {
                const auto& type = kGgmlTypes.at(t.type_id);
                const auto& specs = kQuantComponents.at(t.type_id);
                const std::size_t blocks = static_cast<std::size_t>(t.nbytes / type.type_size);
                std::map<std::string, std::span<const std::uint8_t>> comps;
                for (const auto& c : t.components) comps.emplace(c.name, take_span(c.stream, c.size));
                const std::size_t off = out.size();
                out.resize(off + static_cast<std::size_t>(t.nbytes));
                std::uint8_t* dst = out.data() + off;
                for (const auto& spec : specs) {
                    const CompDeltaOp op = component_delta_op(t.type_id, spec.name);
                    if (op == CompDeltaOp::Fp16Sub) {
                        const auto hi = comps.at(spec.name + ".hi");
                        const auto lo0_it = comps.find(spec.name + ".lo0");
                        const auto lo1_it = comps.find(spec.name + ".lo1");
                        const auto lo0 = (lo0_it != comps.end()) ? lo0_it->second : std::span<const std::uint8_t>{};
                        const auto lo1 = (lo1_it != comps.end()) ? lo1_it->second : std::span<const std::uint8_t>{};
                        const std::size_t expected_hi = blocks * (spec.size / 2u);
                        if (hi.size() != expected_hi) throw std::runtime_error("HGD2 quant fp16 hi size mismatch");
                        std::size_t hi_i = 0, c0 = 0, c1 = 0;
                        for (std::size_t b = 0; b < blocks; ++b) {
                            const std::uint8_t* db = d_ptr + b * type.type_size + spec.offset;
                            std::uint8_t* tb = dst + b * type.type_size + spec.offset;
                            for (std::size_t k = 0; k < spec.size; k += 2u) {
                                const std::uint8_t h = hi[hi_i++];
                                std::uint8_t l = 0;
                                if (h == 0u) {
                                    if (c0 >= lo0.size()) throw std::runtime_error("HGD2 quant fp16 lo0 overread");
                                    l = lo0[c0++];
                                } else {
                                    if (c1 >= lo1.size()) throw std::runtime_error("HGD2 quant fp16 lo1 overread");
                                    l = lo1[c1++];
                                }
                                const std::uint16_t zz = static_cast<std::uint16_t>((static_cast<std::uint16_t>(h) << 8u) | l);
                                const std::uint16_t to = static_cast<std::uint16_t>(fp16_to_ordered(read_le16(db + k)) + zigzag16_dec(zz));
                                write_le16(tb + k, ordered_to_fp16(to));
                            }
                        }
                        if (c0 != lo0.size() || c1 != lo1.size()) throw std::runtime_error("HGD2 quant fp16 trailing bytes");
                    } else {
                        const auto delta = comps.at(spec.name);
                        if (delta.size() != blocks * spec.size) throw std::runtime_error("HGD2 quant delta size mismatch");
                        std::size_t di = 0;
                        for (std::size_t b = 0; b < blocks; ++b) {
                            const std::uint8_t* db = d_ptr + b * type.type_size + spec.offset;
                            std::uint8_t* tb = dst + b * type.type_size + spec.offset;
                            if (op == CompDeltaOp::NibbleSub) {
                                for (std::size_t k = 0; k < spec.size; ++k) tb[k] = nibble_delta_dec(delta[di++], db[k]);
                            } else if (op == CompDeltaOp::ByteSub) {
                                for (std::size_t k = 0; k < spec.size; ++k) tb[k] = static_cast<std::uint8_t>(db[k] + zigzag8_dec(delta[di++]));
                            } else {
                                for (std::size_t k = 0; k < spec.size; ++k) tb[k] = static_cast<std::uint8_t>(db[k] ^ delta[di++]);
                            }
                        }
                    }
                }
            } else {
                throw std::runtime_error("HGD2 unknown delta mode");
            }
        }
        const auto pad = take_span("tensor/padding", t.pad_len);
        out.insert(out.end(), pad.begin(), pad.end());
    }

    {
        const auto sfx = take_span("meta/suffix", suffix_len);
        out.insert(out.end(), sfx.begin(), sfx.end());
    }
    for (const auto& [name, sp] : decoded_streams.views) {
        if (cursors[name] != sp.size()) throw std::runtime_error("GGUF unconsumed trailing bytes in stream: " + name);
    }
    if (out.size() != raw_size) throw std::runtime_error("GGUF rebuilt size mismatch");
    return out;
}

#ifndef HALO_WEIGHT_CODEC_LIBRARY
void encode_file(const fs::path& input, const fs::path& output) {
    write_file(output, halo_native_gguf::encode_payload(read_file(input)));
}

void decode_file(const fs::path& input, const fs::path& output) {
    write_file(output, halo_native_gguf::decode_payload(read_file(input)));
}
#endif

}  // namespace

namespace halo_native_gguf {

namespace {
bool encode_selfcheck_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("HALO_WEIGHT_ENCODE_SELFCHECK");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
}  // namespace

std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data) {
    static constexpr char kMagic[4] = {'H', 'G', 'N', '2'};
    const auto payload = encode_gguf_core(data, nullptr, kMagic);
    if (encode_selfcheck_enabled() && data.size() <= (2ull << 30)) {
        const auto check = decode_gguf_core(payload, nullptr, kMagic);
        if (check.size() != data.size() || !std::equal(check.begin(), check.end(), data.begin())) {
            throw std::runtime_error("native GGUF HGN2 payload failed exact self-check");
        }
    }
    return payload;
}

std::vector<std::uint8_t> decode_payload(const std::vector<std::uint8_t>& payload) {
    if (payload.size() >= 4u) {
        const std::string_view magic(reinterpret_cast<const char*>(payload.data()), 4);
        if (magic == "HGN2") {
            static constexpr char kMagic[4] = {'H', 'G', 'N', '2'};
            return decode_gguf_core(payload, nullptr, kMagic);
        }
        if (magic == "HGN1" && payload.size() >= 6u) return decode_payload_hgn1(payload);
    }
    throw std::runtime_error("not a HALO native GGUF weight payload");
}

std::vector<std::uint8_t> decode_payload_consuming(std::vector<std::uint8_t>&& payload) {
    if (payload.size() >= 4u) {
        const std::string_view magic(reinterpret_cast<const char*>(payload.data()), 4);
        if (magic == "HGN2") {
            static constexpr char kMagic[4] = {'H', 'G', 'N', '2'};
            return decode_gguf_core(payload, nullptr, kMagic, &payload);
        }
        if (magic == "HGN1" && payload.size() >= 6u) return decode_payload_hgn1(payload);
    }
    throw std::runtime_error("not a HALO native GGUF weight payload");
}

std::vector<std::uint8_t> encode_delta_payload(
    std::span<const std::uint8_t> target_data,
    std::span<const std::uint8_t> donor_data
) {
    const auto donor_info = parse_gguf(donor_data);
    std::map<std::string, DonorTensorView> donor_map;
    for (const auto& dt : donor_info.tensors) {
        donor_map.emplace(
            dt.name,
            DonorTensorView{dt.type_id, donor_data.data() + donor_info.data_offset + dt.rel_offset, dt.nbytes}
        );
    }
    static constexpr char kMagic[4] = {'H', 'G', 'D', '2'};
    const auto payload = encode_gguf_core(target_data, &donor_map, kMagic);
    if (encode_selfcheck_enabled() && target_data.size() <= (2ull << 30)) {
        const auto check = decode_gguf_core(payload, &donor_map, kMagic);
        if (check.size() != target_data.size() || !std::equal(check.begin(), check.end(), target_data.begin())) {
            throw std::runtime_error("native GGUF HGD2 delta payload failed exact self-check");
        }
    }
    return payload;
}

std::vector<std::uint8_t> decode_delta_payload(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::uint8_t> donor_data
) {
    if (payload.size() >= 4u) {
        const std::string_view magic(reinterpret_cast<const char*>(payload.data()), 4);
        if (magic == "HGD2") {
            const auto donor_info = parse_gguf(donor_data);
            std::map<std::string, DonorTensorView> donor_map;
            for (const auto& dt : donor_info.tensors) {
                donor_map.emplace(
                    dt.name,
                    DonorTensorView{dt.type_id, donor_data.data() + donor_info.data_offset + dt.rel_offset, dt.nbytes}
                );
            }
            static constexpr char kMagic[4] = {'H', 'G', 'D', '2'};
            return decode_gguf_core(payload, &donor_map, kMagic);
        }
        return decode_payload(payload);
    }
    throw std::runtime_error("not a HALO native GGUF delta payload");
}

bool try_sample_lineage(std::span<const std::uint8_t> data, LineageSample& out) {
    out = LineageSample{};
    try {
        const auto info = parse_gguf(data);
        if (info.tensors.empty()) return false;
        out.tensors.reserve(info.tensors.size());
        for (const auto& t : info.tensors) {
            out.total_tensor_bytes += t.nbytes;
            if (t.nbytes == 0u) continue;
            const auto& type = kGgmlTypes.at(t.type_id);
            const std::uint64_t blocks = t.nbytes / type.type_size;
            if (blocks == 0u) continue;
            const std::uint64_t sample_blocks = std::min<std::uint64_t>(blocks, 16u);
            const std::uint64_t step = std::max<std::uint64_t>(1u, blocks / sample_blocks);
            LineageSample::TensorSample ts;
            ts.name = t.name;
            ts.type_id = t.type_id;
            ts.nbytes = t.nbytes;
            ts.sample_bytes.reserve(static_cast<std::size_t>(sample_blocks * type.type_size));
            const std::uint8_t* ptr = data.data() + info.data_offset + t.rel_offset;
            for (std::uint64_t b = 0, c = 0; b < blocks && c < sample_blocks; b += step, ++c) {
                const std::uint8_t* bp = ptr + b * type.type_size;
                ts.sample_bytes.insert(ts.sample_bytes.end(), bp, bp + type.type_size);
            }
            out.tensors.push_back(std::move(ts));
        }
        return out.total_tensor_bytes > 0u && !out.tensors.empty();
    } catch (...) {
        return false;
    }
}

std::uint64_t estimate_delta_mbit_per_byte(
    const LineageSample& target,
    const LineageSample& donor
) {
    if (target.total_tensor_bytes == 0u || donor.total_tensor_bytes == 0u) return 8000u;
    std::map<std::string_view, const LineageSample::TensorSample*> didx;
    for (const auto& dt : donor.tensors) didx.emplace(dt.name, &dt);

    std::uint64_t weighted_mbits = 0;
    std::uint64_t matched_bytes = 0;
    for (const auto& tt : target.tensors) {
        const auto it = didx.find(tt.name);
        if (it == didx.end() || it->second->type_id != tt.type_id ||
            it->second->nbytes != tt.nbytes || it->second->sample_bytes.size() != tt.sample_bytes.size() ||
            tt.sample_bytes.empty()) {
            weighted_mbits += tt.nbytes * 7600u;
            continue;
        }
        const auto& tb = tt.sample_bytes;
        const auto& db = it->second->sample_bytes;
        if (tb == db) {
            matched_bytes += tt.nbytes;
            continue;
        }
        const auto q = kQuantComponents.find(tt.type_id);
        std::uint64_t bits_sum = 0;
        const std::size_t n = tb.size();
        if (q != kQuantComponents.end()) {
            const auto& type = kGgmlTypes.at(tt.type_id);
            const std::size_t blocks = n / static_cast<std::size_t>(type.type_size);
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* tp = tb.data() + b * type.type_size;
                const std::uint8_t* dp = db.data() + b * type.type_size;
                for (const auto& spec : q->second) {
                    const CompDeltaOp op = component_delta_op(tt.type_id, spec.name);
                    if (op == CompDeltaOp::Fp16Sub) {
                        for (std::size_t k = 0; k < spec.size; k += 2u) {
                            const std::uint16_t zz = zigzag16_enc(static_cast<std::uint16_t>(
                                fp16_to_ordered(read_le16(tp + spec.offset + k)) -
                                fp16_to_ordered(read_le16(dp + spec.offset + k))
                            ));
                            bits_sum += (zz == 0u) ? 1u : (bitlen_u32(zz) + 1u);
                        }
                    } else if (op == CompDeltaOp::NibbleSub) {
                        for (std::size_t k = 0; k < spec.size; ++k) {
                            const std::uint8_t zb = nibble_delta_enc(tp[spec.offset + k], dp[spec.offset + k]);
                            const std::uint8_t lo = zb & 0x0fu;
                            const std::uint8_t hi = zb >> 4u;
                            bits_sum += (lo == 0u ? 1u : bitlen_u32(lo) + 1u) + (hi == 0u ? 1u : bitlen_u32(hi) + 1u);
                        }
                    } else if (op == CompDeltaOp::ByteSub) {
                        for (std::size_t k = 0; k < spec.size; ++k) {
                            const std::uint8_t zb = zigzag8_enc(static_cast<std::uint8_t>(tp[spec.offset + k] - dp[spec.offset + k]));
                            bits_sum += (zb == 0u) ? 1u : (bitlen_u32(zb) + 1u);
                        }
                    } else {
                        for (std::size_t k = 0; k < spec.size; ++k) {
                            const std::uint8_t x = static_cast<std::uint8_t>(tp[spec.offset + k] ^ dp[spec.offset + k]);
                            bits_sum += (x == 0u) ? 1u : 8u;
                        }
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t zb = zigzag8_enc(static_cast<std::uint8_t>(tb[i] - db[i]));
                bits_sum += (zb == 0u) ? 1u : (bitlen_u32(zb) + 1u);
            }
        }
        const std::uint64_t est = std::min<std::uint64_t>((bits_sum * 1000u) / n, 7600u);
        weighted_mbits += tt.nbytes * est;
        if (est < 7000u) matched_bytes += tt.nbytes;
    }
    if (matched_bytes * 4u < target.total_tensor_bytes) return 8000u;
    return weighted_mbits / target.total_tensor_bytes;
}

}  // namespace halo_native_gguf

#ifndef HALO_WEIGHT_CODEC_LIBRARY
int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "usage: halo_gguf_weight_codec encode|decode INPUT OUTPUT\n"
                      << "       halo_gguf_weight_codec encode-delta|decode-delta TARGET_OR_PAYLOAD DONOR OUTPUT\n";
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "encode" && argc == 4) {
            encode_file(argv[2], argv[3]);
        } else if (mode == "decode" && argc == 4) {
            decode_file(argv[2], argv[3]);
        } else if (mode == "encode-delta" && argc == 5) {
            const auto target = read_file(argv[2]);
            const auto donor = read_file(argv[3]);
            write_file(argv[4], halo_native_gguf::encode_delta_payload(target, donor));
        } else if (mode == "decode-delta" && argc == 5) {
            const auto payload = read_file(argv[2]);
            const auto donor = read_file(argv[3]);
            write_file(argv[4], halo_native_gguf::decode_delta_payload(payload, donor));
        } else {
            throw std::runtime_error("unknown mode/args: " + mode);
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_gguf_weight_codec: " << exc.what() << "\n";
        return 1;
    }
}
#endif
