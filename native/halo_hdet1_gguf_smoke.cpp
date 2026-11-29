#include "halo_hdet1_gguf.hpp"

#include "halo_crypto.hpp"

#include <array>
#include <cmath>
#include <cstdint>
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

std::string sha256_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    halo::crypto::Sha256 ctx;
    std::array<char, 1 << 16> buf{};
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = in.gcount();
        if (got > 0) ctx.update(buf.data(), static_cast<std::size_t>(got));
    }
    const auto digest = ctx.finish();
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

double fp16_to_double(std::uint16_t bits) {
    const bool neg = (bits & 0x8000u) != 0;
    const std::uint32_t exp = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x03ffu;
    double mag = 0.0;
    if (exp == 0) mag = std::ldexp(static_cast<double>(mant), -24);
    else if (exp == 0x1fu) throw std::runtime_error("unexpected fp16 inf/nan in Q8_0 scale");
    else mag = std::ldexp(static_cast<double>(1024u + mant), static_cast<int>(exp) - 25);
    return neg ? -mag : mag;
}

double check_embedding_row(const halo::hdet1::gguf::ModelFile& model,
                           const halo::hdet1::gguf::TensorInfo& tensor,
                           std::uint32_t token) {
    const auto emb = halo::hdet1::gguf::token_embedding_q3_12(model, token);
    const auto cols = tensor.dims[0];
    const auto blocks = cols / 32u;
    const auto offset = tensor.abs_offset + static_cast<std::uint64_t>(token) * blocks * 34u;
    std::ifstream in(model.path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open GGUF for embedding check");
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);

    std::array<std::uint8_t, 34> raw{};
    double max_lsb_error = 0.0;
    for (std::uint64_t block = 0; block < blocks; ++block) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (in.gcount() != static_cast<std::streamsize>(raw.size())) throw std::runtime_error("cannot read embedding row");
        const auto scale_bits = static_cast<std::uint16_t>(raw[0] | (static_cast<std::uint16_t>(raw[1]) << 8u));
        const double scale = fp16_to_double(scale_bits);
        for (std::size_t i = 0; i < 32; ++i) {
            const auto q = static_cast<std::int8_t>(raw[2 + i]);
            const double ref_q3_12 = std::llround(static_cast<double>(q) * scale * 4096.0);
            const double got = static_cast<double>(emb[static_cast<std::size_t>(block * 32u + i)]);
            max_lsb_error = std::max(max_lsb_error, std::fabs(got - ref_q3_12));
        }
    }
    return max_lsb_error;
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string path = argc > 1 ? argv[1] : "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf";
    const auto sha = sha256_file(path);
    const auto model = halo::hdet1::gguf::read_model_file(path);

    require(sha == "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83", "Q8_0 model sha mismatch");
    require(model.version == 3, "GGUF version");
    require(model.tensor_count == 272, "tensor count");
    require(model.kv_count == 37, "metadata KV count");
    require(model.tensor_table_offset == 1769787, "tensor table offset");
    require(model.config.block_count == 30, "layer count");
    require(model.config.embedding_length == 576, "embedding length");
    require(model.config.feed_forward_length == 1536, "ffn length");
    require(model.config.head_count == 9, "head count");
    require(model.config.head_count_kv == 3, "kv head count");
    require(model.config.rope_dimension_count == 64, "rope dimension");
    require(model.tokenizer.model == "gpt2", "tokenizer model");
    require(model.tokenizer.pre == "smollm", "tokenizer pre");
    require(model.tokenizer.tokens.size() == 49152, "token count");
    require(model.tokenizer.merges.size() == 48900, "merge count");
    require(model.tokenizer.bos_id == 1 && model.tokenizer.eos_id == 2 && model.tokenizer.unk_id == 0 && model.tokenizer.pad_id == 2, "special token ids");
    require(!model.tokenizer.add_bos, "add_bos");

    const std::string token_embd_name = "token_embd.weight";
    const auto& token_embd = halo::hdet1::gguf::require_tensor(model, token_embd_name);
    require(token_embd.type == halo::hdet1::gguf::kTypeQ8_0, "token_embd type");
    require(token_embd.dims.size() == 2 && token_embd.dims[0] == 576 && token_embd.dims[1] == 49152, "token_embd dims");
    require(token_embd.rel_offset == 0, "token_embd offset");
    require(halo::hdet1::gguf::has_tied_lm_head(model), "expected tied lm_head/output.weight absence");
    const auto first_block = halo::hdet1::gguf::read_q8_0_block(model, token_embd, 0);
    double max_embedding_lsb_error = 0.0;
    for (const auto token : std::vector<std::uint32_t>{0, 1, 2, 13, 42, 255, 1024, 4095, 12000, 49151}) {
        max_embedding_lsb_error = std::max(max_embedding_lsb_error, check_embedding_row(model, token_embd, token));
    }
    require(max_embedding_lsb_error <= 1.0, "embedding Q3.12 dequant parity");

    std::cout << "{"
              << "\"ok\":true,"
              << "\"target\":\"hdet1-gguf-smoke\","
              << "\"sha256\":\"" << sha << "\","
              << "\"version\":" << model.version << ","
              << "\"kv_count\":" << model.kv_count << ","
              << "\"tensor_count\":" << model.tensor_count << ","
              << "\"tensor_table_offset\":" << model.tensor_table_offset << ","
              << "\"data_offset\":" << model.data_offset << ","
              << "\"vocab\":" << model.tokenizer.tokens.size() << ","
              << "\"merges\":" << model.tokenizer.merges.size() << ","
              << "\"tied_lm_head\":true,"
              << "\"embedding_max_q312_lsb_error\":" << max_embedding_lsb_error << ","
              << "\"first_tensor\":\"" << token_embd.name << "\","
              << "\"first_q8_scale_q824\":" << first_block.scale_q8_24
              << "}\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << "halo_hdet1_gguf_smoke: " << exc.what() << "\n";
    return 1;
}
