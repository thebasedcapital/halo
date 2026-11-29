#include "halo_det_infer.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model = "/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf";
    std::string expected;
    bool check = false;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (s == "--model" || s == "-m") a.model = need(s.c_str());
        else if (s == "--expected") a.expected = need(s.c_str());
        else if (s == "--check") a.check = true;
        else throw std::runtime_error("unknown argument: " + s);
    }
    return a;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open expected file: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        halo::hdet1::DetSession session;
        session.load(args.model);
        const auto prompts = halo::hdet1::hdet1_g1_prompts();
        std::vector<std::string> lines;
        lines.reserve(prompts.size());
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            lines.push_back(std::to_string(i) + " " + halo::hdet1::hdet1_logits_stream_sha256(session, prompts[i], 64));
        }
        if (args.check) {
            const std::string path = args.expected.empty() ? "tests/hdet1-golden/g1-expected.sha256" : args.expected;
            const auto expected = read_lines(path);
            if (expected != lines) {
                std::cerr << "G1 mismatch\n";
                for (const auto& l : lines) std::cerr << l << "\n";
                return 2;
            }
            std::cout << "G1 OK model=" << session.model_sha256() << " vocab=" << session.vocab_n() << "\n";
            return 0;
        }
        for (const auto& l : lines) std::cout << l << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "halo_det_golden: " << e.what() << "\n";
        return 1;
    }
}
