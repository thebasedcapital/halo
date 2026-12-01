#include "halo_hdet1_gguf.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace halo::hdet1::gguf {
namespace {

struct TypeShape {
    std::uint64_t block_size;
    std::uint64_t type_size;
};

const std::map<std::int32_t, TypeShape> kTypeShapes = {
    {0, {1, 4}},
    {1, {1, 2}},
    {2, {32, 18}},
    {3, {32, 20}},
    {6, {32, 22}},
    {7, {32, 24}},
    {8, {32, 34}},
    {9, {32, 36}},
    {10, {256, 84}},
    {11, {256, 110}},
    {12, {256, 144}},
    {13, {256, 176}},
    {14, {256, 210}},
    {15, {256, 292}},
    {24, {1, 1}},
    {25, {1, 2}},
    {26, {1, 4}},
    {27, {1, 8}},
    {28, {1, 8}},
    {30, {1, 2}},
    {34, {256, 54}},
    {35, {256, 66}},
    {41, {128, 18}},
};

const std::map<std::int32_t, std::uint64_t> kScalarSizes = {
    {0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 4}, {5, 4}, {6, 4}, {7, 1}, {10, 8}, {11, 8}, {12, 8},
};

[[nodiscard]] std::uint64_t align_to(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) throw std::runtime_error("GGUF alignment must be a power of two");
    return (value + alignment - 1u) & ~(alignment - 1u);
}

// Buffered streaming reader so reading a 15 GB / 70 GB GGUF header uses O(1) RAM.
class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("cannot open GGUF: " + path);
        in_.seekg(0, std::ios::end);
        const auto n = in_.tellg();
        if (n < 0) throw std::runtime_error("cannot size GGUF: " + path);
        size_ = static_cast<std::uint64_t>(n);
        in_.seekg(0, std::ios::beg);
    }

    [[nodiscard]] std::uint64_t pos() const { return pos_; }
    [[nodiscard]] std::uint64_t size() const { return size_; }

    void read_bytes(void* dst, std::uint64_t n) {
        require(n);
        auto* out = static_cast<std::uint8_t*>(dst);
        std::uint64_t rem = n;
        while (rem > 0) {
            if (buf_pos_ == buf_end_) refill();
            const std::uint64_t avail = buf_end_ - buf_pos_;
            const std::uint64_t take = std::min(rem, avail);
            std::memcpy(out, buf_.data() + buf_pos_, static_cast<std::size_t>(take));
            buf_pos_ += take;
            pos_ += take;
            out += take;
            rem -= take;
        }
    }

    [[nodiscard]] std::uint8_t u8() {
        std::uint8_t v = 0;
        read_bytes(&v, 1);
        return v;
    }

    [[nodiscard]] std::uint32_t u32() {
        std::array<std::uint8_t, 4> b{};
        read_bytes(b.data(), 4);
        return static_cast<std::uint32_t>(b[0]) |
               (static_cast<std::uint32_t>(b[1]) << 8u) |
               (static_cast<std::uint32_t>(b[2]) << 16u) |
               (static_cast<std::uint32_t>(b[3]) << 24u);
    }

    [[nodiscard]] std::int32_t i32() { return static_cast<std::int32_t>(u32()); }

    [[nodiscard]] std::uint64_t u64() {
        std::array<std::uint8_t, 8> b{};
        read_bytes(b.data(), 8);
        std::uint64_t out = 0;
        for (int i = 0; i < 8; ++i) out |= static_cast<std::uint64_t>(b[static_cast<std::size_t>(i)]) << (8 * i);
        return out;
    }

    [[nodiscard]] std::int64_t i64() { return static_cast<std::int64_t>(u64()); }

    [[nodiscard]] std::string string() {
        const auto n = u64();
        require(n);
        if (n > 64u * 1024u * 1024u) throw std::runtime_error("GGUF string exceeds 64 MiB cap");
        std::string out(static_cast<std::size_t>(n), '\0');
        if (n > 0) read_bytes(out.data(), n);
        return out;
    }

    void skip(std::uint64_t n) {
        require(n);
        const std::uint64_t avail = buf_end_ - buf_pos_;
        if (n <= avail) {
            buf_pos_ += n;
            pos_ += n;
            return;
        }
        pos_ += n;
        buf_pos_ = buf_end_ = 0;
        in_.seekg(static_cast<std::streamoff>(pos_), std::ios::beg);
        if (!in_) throw std::runtime_error("GGUF seek failed");
    }

private:
    void require(std::uint64_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("truncated GGUF");
    }

    void refill() {
        in_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
        const auto got = in_.gcount();
        if (got <= 0) throw std::runtime_error("unexpected EOF reading GGUF");
        buf_pos_ = 0;
        buf_end_ = static_cast<std::uint64_t>(got);
    }

    std::ifstream in_;
    std::array<std::uint8_t, 65536> buf_{};
    std::uint64_t buf_pos_ = 0;
    std::uint64_t buf_end_ = 0;
    std::uint64_t size_ = 0;
    std::uint64_t pos_ = 0;
};

void skip_value(Reader& r, std::int32_t type);

std::vector<std::string> read_string_array(Reader& r) {
    const auto item_type = r.i32();
    const auto count = r.u64();
    if (item_type != 8) throw std::runtime_error("expected GGUF string array");
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) out.push_back(r.string());
    return out;
}

void skip_array(Reader& r) {
    const auto item_type = r.i32();
    const auto count = r.u64();
    if (item_type == 8) {
        for (std::uint64_t i = 0; i < count; ++i) (void)r.string();
        return;
    }
    if (item_type == 9) {
        for (std::uint64_t i = 0; i < count; ++i) skip_array(r);
        return;
    }
    const auto found = kScalarSizes.find(item_type);
    if (found == kScalarSizes.end()) throw std::runtime_error("unsupported GGUF array item type");
    r.skip(found->second * count);
}

void skip_value(Reader& r, std::int32_t type) {
    if (type == 8) {
        (void)r.string();
        return;
    }
    if (type == 9) {
        skip_array(r);
        return;
    }
    const auto found = kScalarSizes.find(type);
    if (found == kScalarSizes.end()) throw std::runtime_error("unsupported GGUF metadata value type");
    r.skip(found->second);
}

[[nodiscard]] std::uint64_t metadata_u64(Reader& r, std::int32_t type) {
    if (type == 4) return r.u32();
    if (type == 5) {
        const auto v = r.i32();
        if (v < 0) throw std::runtime_error("negative GGUF metadata integer");
        return static_cast<std::uint64_t>(v);
    }
    if (type == 10) return r.u64();
    if (type == 11) {
        const auto v = r.i64();
        if (v < 0) throw std::runtime_error("negative GGUF metadata integer");
        return static_cast<std::uint64_t>(v);
    }
    throw std::runtime_error("GGUF metadata value is not an integer");
}

[[nodiscard]] std::int64_t metadata_i64(Reader& r, std::int32_t type) {
    if (type == 4) return r.u32();
    if (type == 5) return r.i32();
    if (type == 10) {
        const auto v = r.u64();
        if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) throw std::runtime_error("GGUF integer exceeds i64");
        return static_cast<std::int64_t>(v);
    }
    if (type == 11) return r.i64();
    throw std::runtime_error("GGUF metadata value is not an integer");
}

void read_metadata_value(Reader& r, ModelFile& out, const std::string& key, std::int32_t type) {
    auto& cfg = out.config;
    auto& tok = out.tokenizer;

    auto strip_arch_prefix = [](std::string_view k) -> std::string_view {
        for (std::string_view p : {"llama.", "qwen3.", "hwt1."}) {
            if (k.size() > p.size() && k.substr(0, p.size()) == p) return k.substr(p.size());
        }
        return {};
    };
    const std::string_view suffix = strip_arch_prefix(key);

    if (key == "general.architecture" && type == 8) cfg.architecture = r.string();
    else if (key == "general.alignment") out.alignment = metadata_u64(r, type);
    else if (suffix == "block_count") cfg.block_count = metadata_u64(r, type);
    else if (suffix == "context_length") cfg.context_length = metadata_u64(r, type);
    else if (suffix == "embedding_length") cfg.embedding_length = metadata_u64(r, type);
    else if (suffix == "feed_forward_length") cfg.feed_forward_length = metadata_u64(r, type);
    else if (suffix == "attention.head_count") cfg.head_count = metadata_u64(r, type);
    else if (suffix == "attention.head_count_kv") cfg.head_count_kv = metadata_u64(r, type);
    else if (suffix == "rope.dimension_count") cfg.rope_dimension_count = metadata_u64(r, type);
    else if (suffix == "attention.key_length" && cfg.rope_dimension_count == 0) cfg.rope_dimension_count = metadata_u64(r, type);
    else if (suffix == "rope.freq_base" && type == 6) cfg.rope_freq_base_f32_bits = r.u32();
    else if (suffix == "attention.layer_norm_rms_epsilon" && type == 6) cfg.rms_eps_f32_bits = r.u32();
    else if (key == "tokenizer.ggml.model" && type == 8) tok.model = r.string();
    else if (key == "tokenizer.ggml.pre" && type == 8) tok.pre = r.string();
    else if (key == "tokenizer.ggml.tokens" && type == 9) tok.tokens = read_string_array(r);
    else if (key == "tokenizer.ggml.merges" && type == 9) tok.merges = read_string_array(r);
    else if (key == "tokenizer.ggml.bos_token_id") tok.bos_id = metadata_i64(r, type);
    else if (key == "tokenizer.ggml.eos_token_id") tok.eos_id = metadata_i64(r, type);
    else if (key == "tokenizer.ggml.unknown_token_id") tok.unk_id = metadata_i64(r, type);
    else if (key == "tokenizer.ggml.padding_token_id") tok.pad_id = metadata_i64(r, type);
    else if (key == "tokenizer.ggml.add_bos_token" && type == 7) tok.add_bos = r.u8() != 0;
    else skip_value(r, type);
}

[[nodiscard]] std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) throw std::runtime_error(what);
    return a * b;
}

[[nodiscard]] std::uint64_t tensor_nbytes(std::int32_t type, std::uint64_t elements) {
    const auto found = kTypeShapes.find(type);
    if (found == kTypeShapes.end()) throw std::runtime_error("unsupported GGUF tensor type");
    if (elements % found->second.block_size != 0) throw std::runtime_error("GGUF tensor element count is not block aligned");
    return checked_mul(elements / found->second.block_size, found->second.type_size, "GGUF tensor byte count overflow");
}

[[nodiscard]] std::int16_t f32_bits_to_q3_12(std::uint32_t bits) {
    const bool neg = (bits >> 31u) != 0;
    const std::uint32_t exp = (bits >> 23u) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) return neg ? intk::kQ3_12Min : intk::kQ3_12Max;
    if (exp == 0 && mant == 0) return 0;
    if (exp != 0) mant |= 0x800000u;
    const int shift = static_cast<int>(exp == 0 ? 1u : exp) - 138;
    std::int64_t mag = 0;
    if (shift >= 0) {
        if (shift >= 31) return neg ? intk::kQ3_12Min : intk::kQ3_12Max;
        mag = static_cast<std::int64_t>(mant) << static_cast<unsigned>(shift);
    } else {
        mag = intk::round_shift_even(static_cast<std::int64_t>(mant), static_cast<unsigned>(-shift));
    }
    return intk::sat_q3_12(neg ? -mag : mag);
}

[[nodiscard]] std::int32_t f32_bits_to_q19_12(std::uint32_t bits) {
    const bool neg = (bits >> 31u) != 0;
    const std::uint32_t exp = (bits >> 23u) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) return neg ? intk::kQ16_15Min : intk::kQ16_15Max;
    if (exp == 0 && mant == 0) return 0;
    if (exp != 0) mant |= 0x800000u;
    const int shift = static_cast<int>(exp == 0 ? 1u : exp) - 138;
    std::int64_t mag = 0;
    if (shift >= 0) {
        if (shift >= 39) return neg ? intk::kQ16_15Min : intk::kQ16_15Max;
        mag = static_cast<std::int64_t>(mant) << static_cast<unsigned>(shift);
    } else {
        mag = intk::round_shift_even(static_cast<std::int64_t>(mant), static_cast<unsigned>(-shift));
    }
    return intk::sat_q16_15(neg ? -mag : mag);
}

void validate_model(ModelFile& model) {
    if (model.config.architecture != "llama" && model.config.architecture != "qwen3" && model.config.architecture != "hwt1") {
        throw std::runtime_error("HDET1 expected llama, qwen3, or hwt1 architecture");
    }
    if (model.config.block_count == 0 || model.config.embedding_length == 0 || model.config.vocab_size == 0) {
        throw std::runtime_error("missing HDET1 core model metadata");
    }
    if (model.config.head_count_kv == 0) model.config.head_count_kv = model.config.head_count;
    if (model.config.rope_dimension_count == 0 && model.config.head_count > 0) {
        model.config.rope_dimension_count = model.config.embedding_length / model.config.head_count;
    }
    if (model.tokenizer.tokens.size() != model.config.vocab_size) throw std::runtime_error("tokenizer vocab size mismatch");
    if (model.tensor_index.size() != model.tensors.size()) throw std::runtime_error("duplicate GGUF tensor names");
    if (model.data_offset > model.file_size) throw std::runtime_error("GGUF data offset exceeds file size");
    for (const auto& tensor : model.tensors) {
        if (tensor.abs_offset > model.file_size || tensor.nbytes > model.file_size - tensor.abs_offset) {
            throw std::runtime_error("GGUF tensor extends past EOF: " + tensor.name);
        }
    }
}

}  // namespace

ModelFile read_model_header(const std::string& path) {
    Reader r(path);
    ModelFile out;
    out.path = path;
    out.file_size = r.size();

    if (out.file_size < 24) throw std::runtime_error("GGUF file is too small");
    if (r.u8() != 'G' || r.u8() != 'G' || r.u8() != 'U' || r.u8() != 'F') throw std::runtime_error("not a GGUF file");
    out.version = r.u32();
    if (out.version != 2 && out.version != 3) throw std::runtime_error("unsupported GGUF version");
    out.tensor_count = r.u64();
    out.kv_count = r.u64();

    for (std::uint64_t i = 0; i < out.kv_count; ++i) {
        const auto key = r.string();
        const auto type = r.i32();
        read_metadata_value(r, out, key, type);
    }

    out.tensor_table_offset = r.pos();
    out.tensors.reserve(static_cast<std::size_t>(out.tensor_count));
    for (std::uint64_t i = 0; i < out.tensor_count; ++i) {
        TensorInfo tensor;
        tensor.name = r.string();
        const auto n_dims = r.u32();
        if (n_dims == 0 || n_dims > 8) throw std::runtime_error("invalid GGUF tensor rank");
        tensor.dims.reserve(static_cast<std::size_t>(n_dims));
        tensor.elements = 1;
        for (std::uint32_t dim = 0; dim < n_dims; ++dim) {
            const auto d = r.u64();
            if (d == 0) throw std::runtime_error("GGUF tensor has zero dimension");
            tensor.dims.push_back(d);
            tensor.elements = checked_mul(tensor.elements, d, "GGUF tensor element count overflow");
        }
        tensor.type = r.i32();
        tensor.rel_offset = r.u64();
        tensor.nbytes = tensor_nbytes(tensor.type, tensor.elements);
        tensor.padded_nbytes = align_to(tensor.nbytes, out.alignment);
        out.tensor_index.emplace(tensor.name, out.tensors.size());
        out.tensors.push_back(std::move(tensor));
    }

    out.data_offset = out.tensors.empty() ? r.pos() : align_to(r.pos(), out.alignment);
    for (auto& tensor : out.tensors) {
        tensor.abs_offset = out.data_offset + tensor.rel_offset;
        if (tensor.abs_offset > out.file_size || tensor.nbytes > out.file_size - tensor.abs_offset) {
            throw std::runtime_error("GGUF tensor extends past EOF: " + tensor.name);
        }
    }
    out.config.vocab_size = out.tokenizer.tokens.size();
    return out;
}

ModelFile read_model_file(const std::string& path) {
    ModelFile out = read_model_header(path);
    validate_model(out);
    return out;
}

const TensorInfo* find_tensor(const ModelFile& model, const std::string& name) {
    const auto found = model.tensor_index.find(name);
    if (found == model.tensor_index.end()) return nullptr;
    return &model.tensors[found->second];
}

const TensorInfo& require_tensor(const ModelFile& model, const std::string& name) {
    const auto* found = find_tensor(model, name);
    if (found == nullptr) throw std::runtime_error("missing GGUF tensor: " + name);
    return *found;
}

intk::Q8_0_Block decode_q8_0_block(const std::uint8_t* raw) {
    const auto scale_bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
    intk::Q8_0_Block out;
    out.scale_q8_24 = intk::fp16_to_q8_24(scale_bits);
    for (std::size_t i = 0; i < out.qs.size(); ++i) out.qs[i] = static_cast<std::int8_t>(raw[2 + i]);
    return out;
}

// Exact zero-float lossless upcast of GGUF Q4_0 (2 B fp16 scale + 16 B nibbles)
// into Q8_0_Block: low nibbles map to qs[0..15], high nibbles to qs[16..31],
// each shifted by -8 into [-8, +7].
intk::Q8_0_Block decode_q4_0_block(const std::uint8_t* raw) {
    const auto scale_bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
    intk::Q8_0_Block out;
    out.scale_q8_24 = intk::fp16_to_q8_24(scale_bits);
    for (std::size_t i = 0; i < 16u; ++i) {
        const std::uint8_t packed = raw[2u + i];
        out.qs[i] = static_cast<std::int8_t>(static_cast<int>(packed & 0x0fu) - 8);
        out.qs[i + 16u] = static_cast<std::int8_t>(static_cast<int>(packed >> 4u) - 8);
    }
    return out;
}

[[nodiscard]] std::int64_t round_div_signed(std::int64_t num, std::int64_t den) {
    if (den <= 0) return 0;
    const bool neg = num < 0;
    const std::uint64_t an = neg ? static_cast<std::uint64_t>(-(num + 1)) + 1u : static_cast<std::uint64_t>(num);
    const std::uint64_t ad = static_cast<std::uint64_t>(den);
    const std::uint64_t q = (an + (ad >> 1u)) / ad;
    return neg ? -static_cast<std::int64_t>(q) : static_cast<std::int64_t>(q);
}

// Exact zero-float deterministic decode of GGUF Q4_1 (fp16 d, fp16 m, 16 B nibbles)
// into symmetric Q8_0_Block (full 8-bit Q8_0 precision, 0 floats).
intk::Q8_0_Block decode_q4_1_block(const std::uint8_t* raw) {
    const auto d_bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
    const auto m_bits = static_cast<std::uint16_t>(raw[2] | (static_cast<std::uint16_t>(raw[3]) << 8u));
    const std::int64_t d_q = intk::fp16_to_q8_24(d_bits);
    const std::int64_t m_q = intk::fp16_to_q8_24(m_bits);
    std::array<std::int64_t, 32> w{};
    std::int64_t peak = 0;
    for (std::size_t i = 0; i < 16u; ++i) {
        const std::uint8_t packed = raw[4u + i];
        w[i] = d_q * static_cast<std::int64_t>(packed & 0x0fu) + m_q;
        w[i + 16u] = d_q * static_cast<std::int64_t>(packed >> 4u) + m_q;
        const std::int64_t a0 = w[i] < 0 ? -w[i] : w[i];
        const std::int64_t a1 = w[i + 16u] < 0 ? -w[i + 16u] : w[i + 16u];
        if (a0 > peak) peak = a0;
        if (a1 > peak) peak = a1;
    }
    intk::Q8_0_Block out{};
    if (peak == 0) return out;
    const std::int64_t sc = round_div_signed(peak, 127);
    out.scale_q8_24 = intk::sat_q16_15(sc);
    for (std::size_t i = 0; i < 32u; ++i) {
        const std::int64_t q = std::clamp<std::int64_t>(round_div_signed(w[i] * 127, peak), -127, 127);
        out.qs[i] = static_cast<std::int8_t>(q);
    }
    return out;
}

// Exact zero-float deterministic decode of one GGUF Q6_K superblock (256 weights,
// 210 bytes: ql[128], qh[64], scales[16], fp16 d) into 8 symmetric Q8_0_Blocks.
void decode_q6_k_superblock(const std::uint8_t* raw, intk::Q8_0_Block* out8) {
    const std::uint8_t* ql = raw;
    const std::uint8_t* qh = raw + 128u;
    const auto* sc = reinterpret_cast<const std::int8_t*>(raw + 192u);
    const auto d_bits = static_cast<std::uint16_t>(raw[208u] | (static_cast<std::uint16_t>(raw[209u]) << 8u));
    const std::int64_t d_q = intk::fp16_to_q8_24(d_bits);

    std::array<std::int64_t, 256> prod{};
    for (std::size_t half = 0; half < 2u; ++half) {
        const std::size_t n = half * 128u;
        const std::uint8_t* ql_p = ql + half * 64u;
        const std::uint8_t* qh_p = qh + half * 32u;
        const std::int8_t* sc_p = sc + half * 8u;
        for (std::size_t l = 0; l < 32u; ++l) {
            const std::size_t is = l >> 4u;
            const std::int64_t q1 = static_cast<std::int64_t>((ql_p[l] & 0x0fu) | (((qh_p[l] >> 0u) & 3u) << 4u)) - 32;
            const std::int64_t q2 = static_cast<std::int64_t>((ql_p[l + 32u] & 0x0fu) | (((qh_p[l] >> 2u) & 3u) << 4u)) - 32;
            const std::int64_t q3 = static_cast<std::int64_t>((ql_p[l] >> 4u) | (((qh_p[l] >> 4u) & 3u) << 4u)) - 32;
            const std::int64_t q4 = static_cast<std::int64_t>((ql_p[l + 32u] >> 4u) | (((qh_p[l] >> 6u) & 3u) << 4u)) - 32;
            prod[n + l + 0u] = static_cast<std::int64_t>(sc_p[is + 0u]) * q1;
            prod[n + l + 32u] = static_cast<std::int64_t>(sc_p[is + 2u]) * q2;
            prod[n + l + 64u] = static_cast<std::int64_t>(sc_p[is + 4u]) * q3;
            prod[n + l + 96u] = static_cast<std::int64_t>(sc_p[is + 6u]) * q4;
        }
    }

    for (std::size_t b = 0; b < 8u; ++b) {
        intk::Q8_0_Block blk{};
        std::int64_t peak = 0;
        for (std::size_t i = 0; i < 32u; ++i) {
            const std::int64_t p = prod[b * 32u + i];
            const std::int64_t ap = p < 0 ? -p : p;
            if (ap > peak) peak = ap;
        }
        if (peak == 0 || d_q == 0) {
            out8[b] = blk;
            continue;
        }
        if (peak <= 127) {
            blk.scale_q8_24 = intk::sat_q16_15(d_q);
            for (std::size_t i = 0; i < 32u; ++i) blk.qs[i] = static_cast<std::int8_t>(prod[b * 32u + i]);
        } else {
            blk.scale_q8_24 = intk::sat_q16_15(round_div_signed(d_q * peak, 127));
            for (std::size_t i = 0; i < 32u; ++i) {
                const std::int64_t q = std::clamp<std::int64_t>(round_div_signed(prod[b * 32u + i] * 127, peak), -127, 127);
                blk.qs[i] = static_cast<std::int8_t>(q);
            }
        }
        out8[b] = blk;
    }
}

void read_q8_0_blocks(const ModelFile& model, const TensorInfo& tensor, std::uint64_t block_index, std::uint64_t count, intk::Q8_0_Block* out) {
    if (tensor.type != kTypeQ8_0 && tensor.type != kTypeQ4_0 && tensor.type != kTypeQ4_1 && tensor.type != kTypeQ6_K) {
        throw std::runtime_error("unsupported quantized tensor type (" + std::to_string(tensor.type) + "): " + tensor.name);
    }
    const auto block_count = tensor.elements / 32u;
    if (block_index > block_count || count > block_count - block_index) throw std::runtime_error("quantized block range out of range");
    if (count == 0) return;

    std::ifstream in(model.path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open GGUF: " + model.path);

    if (tensor.type == kTypeQ6_K) {
        const std::uint64_t sb_first = block_index / 8u;
        const std::uint64_t sb_last = (block_index + count - 1u) / 8u;
        in.seekg(static_cast<std::streamoff>(tensor.abs_offset + sb_first * 210u), std::ios::beg);
        std::array<std::uint8_t, 210> raw{};
        std::array<intk::Q8_0_Block, 8> tmp{};
        for (std::uint64_t sb = sb_first; sb <= sb_last; ++sb) {
            in.read(reinterpret_cast<char*>(raw.data()), 210);
            if (in.gcount() != 210) throw std::runtime_error("cannot read Q6_K superblock");
            decode_q6_k_superblock(raw.data(), tmp.data());
            const std::uint64_t b0 = sb * 8u;
            const std::uint64_t lo = std::max<std::uint64_t>(b0, block_index);
            const std::uint64_t hi = std::min<std::uint64_t>(b0 + 8u, block_index + count);
            for (std::uint64_t b = lo; b < hi; ++b) {
                out[b - block_index] = tmp[static_cast<std::size_t>(b - b0)];
            }
        }
        return;
    }

    const std::uint64_t stride = tensor.type == kTypeQ4_0 ? 18u : (tensor.type == kTypeQ4_1 ? 20u : 34u);
    const auto offset = tensor.abs_offset + block_index * stride;
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::array<std::uint8_t, 34> raw{};
    for (std::uint64_t i = 0; i < count; ++i) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(stride));
        if (in.gcount() != static_cast<std::streamsize>(stride)) throw std::runtime_error("cannot read quantized GGUF block");
        if (tensor.type == kTypeQ4_0) out[i] = decode_q4_0_block(raw.data());
        else if (tensor.type == kTypeQ4_1) out[i] = decode_q4_1_block(raw.data());
        else out[i] = decode_q8_0_block(raw.data());
    }
}

intk::Q8_0_Block read_q8_0_block(const ModelFile& model, const TensorInfo& tensor, std::uint64_t block_index) {
    intk::Q8_0_Block out;
    read_q8_0_blocks(model, tensor, block_index, 1, &out);
    return out;
}

std::vector<intk::Q8_0_Block> read_q8_0_row(const ModelFile& model, const TensorInfo& tensor, std::uint64_t row) {
    if (tensor.dims.size() != 2) throw std::runtime_error("quantized row tensor must be rank 2: " + tensor.name);
    const auto cols = tensor.dims[0];
    const auto rows = tensor.dims[1];
    if (cols == 0 || cols % 32u != 0) throw std::runtime_error("quantized row width must be a multiple of 32: " + tensor.name);
    if (row >= rows) throw std::runtime_error("quantized row index out of range: " + tensor.name);
    const auto blocks_per_row = cols / 32u;
    std::vector<intk::Q8_0_Block> out(static_cast<std::size_t>(blocks_per_row));
    read_q8_0_blocks(model, tensor, row * blocks_per_row, blocks_per_row, out.data());
    return out;
}

std::vector<intk::Q8_0_Block> read_q8_0_tensor(const ModelFile& model, const TensorInfo& tensor) {
    if (tensor.type != kTypeQ8_0 && tensor.type != kTypeQ4_0 && tensor.type != kTypeQ4_1 && tensor.type != kTypeQ6_K) {
        throw std::runtime_error("unsupported quantized tensor type (" + std::to_string(tensor.type) + "): " + tensor.name);
    }
    const auto blocks = tensor.elements / 32u;
    std::vector<intk::Q8_0_Block> out(static_cast<std::size_t>(blocks));
    read_q8_0_blocks(model, tensor, 0, blocks, out.data());
    return out;
}

std::vector<std::int16_t> read_f32_tensor_q3_12(const ModelFile& model, const TensorInfo& tensor) {
    if (tensor.type != kTypeF32 && tensor.type != kTypeF16) throw std::runtime_error("tensor is neither F32 nor F16: " + tensor.name);
    std::ifstream in(model.path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open GGUF: " + model.path);
    in.seekg(static_cast<std::streamoff>(tensor.abs_offset), std::ios::beg);
    std::vector<std::int16_t> out(static_cast<std::size_t>(tensor.elements));
    if (tensor.type == kTypeF16) {
        std::array<std::uint8_t, 2> raw{};
        for (std::uint64_t i = 0; i < tensor.elements; ++i) {
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (in.gcount() != static_cast<std::streamsize>(raw.size())) throw std::runtime_error("cannot read F16 tensor");
            const auto bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
            const std::int32_t q8_24 = intk::fp16_to_q8_24(bits);
            out[static_cast<std::size_t>(i)] = intk::sat_q3_12(intk::round_shift_even(static_cast<std::int64_t>(q8_24), 12));
        }
        return out;
    }
    std::array<std::uint8_t, 4> raw{};
    for (std::uint64_t i = 0; i < tensor.elements; ++i) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (in.gcount() != static_cast<std::streamsize>(raw.size())) throw std::runtime_error("cannot read F32 tensor");
        const auto bits = static_cast<std::uint32_t>(raw[0]) | (static_cast<std::uint32_t>(raw[1]) << 8u) |
                          (static_cast<std::uint32_t>(raw[2]) << 16u) | (static_cast<std::uint32_t>(raw[3]) << 24u);
        out[static_cast<std::size_t>(i)] = f32_bits_to_q3_12(bits);
    }
    return out;
}

std::vector<std::int32_t> read_f32_tensor_q19_12(const ModelFile& model, const TensorInfo& tensor) {
    if (tensor.type != kTypeF32 && tensor.type != kTypeF16) throw std::runtime_error("tensor is neither F32 nor F16: " + tensor.name);
    std::ifstream in(model.path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open GGUF: " + model.path);
    in.seekg(static_cast<std::streamoff>(tensor.abs_offset), std::ios::beg);
    std::vector<std::int32_t> out(static_cast<std::size_t>(tensor.elements));
    if (tensor.type == kTypeF16) {
        std::array<std::uint8_t, 2> raw{};
        for (std::uint64_t i = 0; i < tensor.elements; ++i) {
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (in.gcount() != static_cast<std::streamsize>(raw.size())) throw std::runtime_error("cannot read F16 tensor");
            const auto bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
            const std::int32_t q8_24 = intk::fp16_to_q8_24(bits);
            out[static_cast<std::size_t>(i)] = intk::sat_q16_15(intk::round_shift_even(static_cast<std::int64_t>(q8_24), 12));
        }
        return out;
    }
    std::array<std::uint8_t, 4> raw{};
    for (std::uint64_t i = 0; i < tensor.elements; ++i) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (in.gcount() != static_cast<std::streamsize>(raw.size())) throw std::runtime_error("cannot read F32 tensor");
        const auto bits = static_cast<std::uint32_t>(raw[0]) | (static_cast<std::uint32_t>(raw[1]) << 8u) |
                          (static_cast<std::uint32_t>(raw[2]) << 16u) | (static_cast<std::uint32_t>(raw[3]) << 24u);
        out[static_cast<std::size_t>(i)] = f32_bits_to_q19_12(bits);
    }
    return out;
}

std::vector<std::int16_t> token_embedding_q3_12(const ModelFile& model, std::uint32_t token) {
    const std::string name = "token_embd.weight";
    const auto& tensor = require_tensor(model, name);
    if (token >= model.config.vocab_size) throw std::runtime_error("token embedding index out of range");
    const auto row = read_q8_0_row(model, tensor, token);
    std::vector<std::int16_t> out(static_cast<std::size_t>(tensor.dims[0]));
    intk::dequantize_q8_0_row_q3_12(row.data(), row.size(), out.data());
    return out;
}

bool has_tied_lm_head(const ModelFile& model) {
    return model.tensor_index.find("output.weight") == model.tensor_index.end();
}

const char* ggml_type_name(std::int32_t type) noexcept {
    switch (type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 30: return "BF16";
        default: return "OTHER";
    }
}

namespace {

// Returns the byte offset of the primary fp16 super-block scale inside a GGML block,
// plus how many scale bytes exist per block (e.g. Q8_0: off=0 len=2 in 34B; Q6_K: off=208 len=2 in 210B;
// Q4_K: off=0 len=4 in 144B [d,dmin]; Q5_K: off=0 len=4 in 176B; Q2_K: off=80 len=4 in 84B; Q3_K: off=108 len=2 in 110B).
struct BlockScaleLayout {
    std::uint64_t type_size = 0;
    std::uint64_t scale_off = 0;
    std::uint64_t scale_len = 0;  // 2 (single fp16 d) or 4 (fp16 d + fp16 dmin)
};

BlockScaleLayout block_scale_layout(std::int32_t type) noexcept {
    switch (type) {
        case 2:  return {18, 0, 2};    // Q4_0: d(2) + qs(16)
        case 3:  return {20, 0, 4};    // Q4_1: d(2) + m(2) + qs(16)
        case 6:  return {22, 0, 2};    // Q5_0: d(2) + qh(4) + qs(16)
        case 7:  return {24, 0, 4};    // Q5_1: d(2) + m(2) + qh(4) + qs(16)
        case 8:  return {34, 0, 2};    // Q8_0: d(2) + qs(32)
        case 10: return {84, 80, 4};   // Q2_K: scales(16)+qs(64)+d(2)+dmin(2)
        case 11: return {110, 108, 2}; // Q3_K: hmask(32)+qs(64)+scales(12)+d(2)
        case 12: return {144, 0, 4};   // Q4_K: d(2)+dmin(2)+scales(12)+qs(128)
        case 13: return {176, 0, 4};   // Q5_K: d(2)+dmin(2)+scales(12)+qh(32)+qs(128)
        case 14: return {210, 208, 2}; // Q6_K: ql(128)+qh(64)+scales(16)+d(2)
        default: return {0, 0, 0};
    }
}

bool is_vocab_tensor_name(std::string_view name) noexcept {
    return name == "token_embd.weight" ||
           name == "output.weight" ||
           name == "lm_head.weight" ||
           name == "model.embed_tokens.weight" ||
           name == "embed_tokens.weight";
}

std::int64_t fp16_ratio_permille_int(std::uint16_t a_bits, std::uint16_t b_bits) noexcept {
    const std::int64_t a = intk::fp16_to_q8_24(a_bits);
    const std::int64_t b = intk::fp16_to_q8_24(b_bits);
    if (a == 0) return 0;
    return (b * 1000) / a;
}

void inspect_slice_diff(
    const std::uint8_t* a,
    const std::uint8_t* b,
    std::uint64_t len,
    std::uint64_t base_byte_offset,
    const BlockScaleLayout& lay,
    std::uint64_t& bytes_changed,
    std::uint64_t& scale_bytes_changed,
    bool& has_fp16_scale,
    std::uint16_t& base_scale_fp16,
    std::uint16_t& cand_scale_fp16
) noexcept {
    for (std::uint64_t i = 0; i < len; ++i) {
        if (a[i] == b[i]) continue;
        ++bytes_changed;
        if (lay.type_size > 0 && lay.scale_len > 0) {
            const std::uint64_t off_in_blk = (base_byte_offset + i) % lay.type_size;
            if (off_in_blk >= lay.scale_off && off_in_blk < lay.scale_off + lay.scale_len) {
                ++scale_bytes_changed;
                if (!has_fp16_scale) {
                    const std::uint64_t pair_rel = (off_in_blk - lay.scale_off) & ~std::uint64_t{1};
                    const std::uint64_t blk_start_in_slice =
                        (i >= off_in_blk) ? (i - off_in_blk) : std::numeric_limits<std::uint64_t>::max();
                    if (blk_start_in_slice != std::numeric_limits<std::uint64_t>::max() &&
                        blk_start_in_slice + lay.scale_off + pair_rel + 1u < len) {
                        const std::uint64_t p = blk_start_in_slice + lay.scale_off + pair_rel;
                        base_scale_fp16 = static_cast<std::uint16_t>(a[p] | (static_cast<std::uint16_t>(a[p + 1u]) << 8u));
                        cand_scale_fp16 = static_cast<std::uint16_t>(b[p] | (static_cast<std::uint16_t>(b[p + 1u]) << 8u));
                        has_fp16_scale = true;
                    }
                }
            }
        }
    }
}

}  // namespace

GgufAuditReport audit_gguf_pair(
    const std::string& base_path,
    const std::string& cand_path,
    std::size_t max_vocab_rows
) {
    const ModelFile base = read_model_header(base_path);
    const ModelFile cand = read_model_header(cand_path);

    GgufAuditReport rep{};
    rep.base_path = base_path;
    rep.cand_path = cand_path;
    rep.architecture = base.config.architecture.empty() ? cand.config.architecture : base.config.architecture;
    rep.total_tensors = base.tensors.size();
    rep.tokenizer_changed = (base.tokenizer.tokens != cand.tokenizer.tokens ||
                             base.tokenizer.eos_id != cand.tokenizer.eos_id ||
                             base.tokenizer.bos_id != cand.tokenizer.bos_id);

    std::ifstream fb(base_path, std::ios::binary);
    std::ifstream fc(cand_path, std::ios::binary);
    if (!fb || !fc) throw std::runtime_error("cannot open GGUF pair for weight-audit");

    // Check header prefix identity (metadata + tensor table)
    if (base.data_offset != cand.data_offset) {
        rep.header_metadata_changed = true;
    } else {
        std::vector<std::uint8_t> hb(65536), hc(65536);
        std::uint64_t rem = base.data_offset;
        while (rem > 0) {
            const std::size_t step = static_cast<std::size_t>(std::min<std::uint64_t>(rem, hb.size()));
            fb.read(reinterpret_cast<char*>(hb.data()), static_cast<std::streamsize>(step));
            fc.read(reinterpret_cast<char*>(hc.data()), static_cast<std::streamsize>(step));
            if (std::memcmp(hb.data(), hc.data(), step) != 0) {
                rep.header_metadata_changed = true;
                break;
            }
            rem -= step;
        }
    }

    constexpr std::size_t kChunk = 1024u * 1024u;
    std::vector<std::uint8_t> buf_a(kChunk);
    std::vector<std::uint8_t> buf_b(kChunk);

    for (const auto& bt : base.tensors) {
        rep.total_tensor_bytes += bt.nbytes;
        const auto* ct = find_tensor(cand, bt.name);
        const bool is_vocab = is_vocab_tensor_name(bt.name) ||
                              (bt.dims.size() >= 2 && !base.tokenizer.tokens.empty() &&
                               bt.dims[1] == base.tokenizer.tokens.size());
        if (ct == nullptr || ct->type != bt.type || ct->nbytes != bt.nbytes || ct->dims != bt.dims) {
            ++rep.modified_tensors;
            rep.total_bytes_changed += bt.nbytes;
            if (is_vocab) rep.vocab_bytes_changed += bt.nbytes;
            else rep.non_vocab_bytes_changed += bt.nbytes;
            TensorDiffSummary td{};
            td.name = bt.name;
            td.type = bt.type;
            td.nbytes = bt.nbytes;
            td.bytes_changed = bt.nbytes;
            td.is_vocab_table = is_vocab;
            td.missing_or_resized = true;
            rep.modified.push_back(std::move(td));
            continue;
        }

        fb.seekg(static_cast<std::streamoff>(bt.abs_offset), std::ios::beg);
        fc.seekg(static_cast<std::streamoff>(ct->abs_offset), std::ios::beg);

        const BlockScaleLayout lay = block_scale_layout(bt.type);
        std::uint64_t t_bytes_changed = 0;
        std::uint64_t t_scale_bytes = 0;
        std::uint64_t t_rows_total = 0;
        std::uint64_t t_rows_changed = 0;

        if (is_vocab && bt.dims.size() >= 2 && bt.dims[1] > 0 && (bt.nbytes % bt.dims[1]) == 0) {
            const std::uint64_t n_rows = bt.dims[1];
            const std::uint64_t row_bytes = bt.nbytes / n_rows;
            t_rows_total = n_rows;
            if (buf_a.size() < row_bytes) {
                buf_a.resize(static_cast<std::size_t>(row_bytes));
                buf_b.resize(static_cast<std::size_t>(row_bytes));
            }
            // Stream in multi-row batches (~1 MiB) for fast memcmp on unchanged rows.
            const std::uint64_t rows_per_batch = std::max<std::uint64_t>(1u, kChunk / std::max<std::uint64_t>(1u, row_bytes));
            const std::size_t batch_cap = static_cast<std::size_t>(rows_per_batch * row_bytes);
            if (buf_a.size() < batch_cap) {
                buf_a.resize(batch_cap);
                buf_b.resize(batch_cap);
            }
            for (std::uint64_t row = 0; row < n_rows; ) {
                const std::uint64_t cnt = std::min(rows_per_batch, n_rows - row);
                const std::size_t bytes = static_cast<std::size_t>(cnt * row_bytes);
                fb.read(reinterpret_cast<char*>(buf_a.data()), static_cast<std::streamsize>(bytes));
                fc.read(reinterpret_cast<char*>(buf_b.data()), static_cast<std::streamsize>(bytes));
                if (std::memcmp(buf_a.data(), buf_b.data(), bytes) != 0) {
                    for (std::uint64_t k = 0; k < cnt; ++k) {
                        const std::uint8_t* ra = buf_a.data() + k * row_bytes;
                        const std::uint8_t* rb = buf_b.data() + k * row_bytes;
                        if (std::memcmp(ra, rb, static_cast<std::size_t>(row_bytes)) == 0) continue;
                        ++t_rows_changed;
                        ++rep.vocab_rows_total_changed;
                        std::uint64_t rb_chg = 0, rs_chg = 0;
                        bool has_sc = false;
                        std::uint16_t sc_a = 0, sc_b = 0;
                        inspect_slice_diff(ra, rb, row_bytes, 0, lay, rb_chg, rs_chg, has_sc, sc_a, sc_b);
                        t_bytes_changed += rb_chg;
                        t_scale_bytes += rs_chg;
                        if (rep.vocab_rows.size() < max_vocab_rows) {
                            VocabRowDiff vrd{};
                            vrd.tensor_name = bt.name;
                            vrd.row_id = row + k;
                            if (vrd.row_id < base.tokenizer.tokens.size()) {
                                vrd.token = base.tokenizer.tokens[static_cast<std::size_t>(vrd.row_id)];
                            }
                            vrd.bytes_changed = rb_chg;
                            vrd.scale_bytes_changed = rs_chg;
                            vrd.scale_only = (rb_chg > 0 && rb_chg == rs_chg);
                            vrd.has_fp16_scale = has_sc;
                            vrd.base_scale_fp16 = sc_a;
                            vrd.cand_scale_fp16 = sc_b;
                            if (has_sc) vrd.scale_ratio_permille = fp16_ratio_permille_int(sc_a, sc_b);
                            rep.vocab_rows.push_back(std::move(vrd));
                        }
                    }
                }
                row += cnt;
            }
        } else {
            std::uint64_t done = 0;
            while (done < bt.nbytes) {
                const std::size_t step = static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, bt.nbytes - done));
                fb.read(reinterpret_cast<char*>(buf_a.data()), static_cast<std::streamsize>(step));
                fc.read(reinterpret_cast<char*>(buf_b.data()), static_cast<std::streamsize>(step));
                if (std::memcmp(buf_a.data(), buf_b.data(), step) != 0) {
                    bool dummy_has = false;
                    std::uint16_t da = 0, db = 0;
                    inspect_slice_diff(buf_a.data(), buf_b.data(), step, done, lay,
                                       t_bytes_changed, t_scale_bytes, dummy_has, da, db);
                }
                done += step;
            }
        }

        if (t_bytes_changed == 0) {
            ++rep.identical_tensors;
        } else {
            ++rep.modified_tensors;
            rep.total_bytes_changed += t_bytes_changed;
            if (is_vocab) rep.vocab_bytes_changed += t_bytes_changed;
            else rep.non_vocab_bytes_changed += t_bytes_changed;
            TensorDiffSummary td{};
            td.name = bt.name;
            td.type = bt.type;
            td.nbytes = bt.nbytes;
            td.bytes_changed = t_bytes_changed;
            td.scale_bytes_changed = t_scale_bytes;
            td.rows_total = t_rows_total;
            td.rows_changed = t_rows_changed;
            td.is_vocab_table = is_vocab;
            rep.modified.push_back(std::move(td));
        }
    }

    if (rep.total_bytes_changed == 0 && !rep.header_metadata_changed && !rep.tokenizer_changed) {
        rep.verdict = "IDENTICAL";
    } else if (rep.vocab_rows_total_changed > 0 &&
               (rep.non_vocab_bytes_changed == 0 ||
                (rep.total_bytes_changed * 1000u <= rep.total_tensor_bytes &&
                 rep.vocab_bytes_changed * 10u >= rep.total_bytes_changed * 9u))) {
        rep.verdict = "SURGICAL_VOCAB_EDIT";
    } else if (rep.total_tensors > 0 && rep.modified_tensors * 20u <= rep.total_tensors) {
        rep.verdict = "SPARSE_LAYER_EDIT";
    } else {
        rep.verdict = "FULL_DIFF";
    }
    return rep;
}

}  // namespace halo::hdet1::gguf
