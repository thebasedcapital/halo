#include "halo_hdet1_bpe.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void print_tokens(const halo::hdet1::bpe::Tokenizer& tok, std::string_view label, std::string_view text) {
    const auto ids = tok.encode(text);
    std::cout << label << " count=" << ids.size() << " tokens=[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << ids[i];
    }
    std::cout << "]\n";
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string model_path = argc > 1 ? argv[1] : "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf";
    const std::string g2_path = argc > 2 ? argv[2] : "tests/hdet1-golden/g2-block.txt";

    const auto model = halo::hdet1::gguf::read_model_file(model_path);
    const halo::hdet1::bpe::Tokenizer tokenizer(model.tokenizer);

    std::cout << "model=" << model_path << "\n";
    std::cout << "tokenizer.model=" << model.tokenizer.model << " pre=" << tokenizer.pre_type()
              << " vocab=" << model.tokenizer.tokens.size() << " merges=" << model.tokenizer.merges.size() << "\n";
    print_tokens(tokenizer, "empty", "");
    print_tokens(tokenizer, "hello", "hello world");
    print_tokens(tokenizer, "digits", "abc 12345 xyz");
    print_tokens(tokenizer, "special", "<|im_start|>user\nhello<|im_end|>\n");
    print_tokens(tokenizer, "unicode", "unicode: cafe \xc3\xa9\n");

    const auto g2 = read_file(g2_path);
    const auto g2_tokens = tokenizer.encode(g2);
    std::cout << "g2 path=" << g2_path << " bytes=" << g2.size() << " tokens=" << g2_tokens.size() << "\n";
    return 0;
} catch (const std::exception& exc) {
    std::cerr << "halo_hdet1_bpe_smoke: " << exc.what() << "\n";
    return 1;
}
