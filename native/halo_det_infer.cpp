#include "halo_det_infer.hpp"
#include "halo_hdet1_bpe.hpp"
#include "halo_hdet1_engine.hpp"
#include "halo_hdet1_int.hpp"
#include "halo_hdet1_gguf.hpp"

#include "halo_crypto.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace halo::hdet1 {
namespace {

constexpr std::uint32_t kFreqTotal = 1u << 18;
constexpr std::uint32_t kCtx = 4096;
constexpr std::int32_t kQLogitMax = 0x3fffffff;
constexpr std::int32_t kQLogitMin = -0x40000000;


std::vector<std::uint8_t> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open model: " + path);
    in.seekg(0, std::ios::end);
    const auto n = in.tellg();
    in.seekg(0, std::ios::beg);
    if (n < 0) throw std::runtime_error("cannot size model");
    std::vector<std::uint8_t> out(static_cast<std::vector<std::uint8_t>::size_type>(n));
    if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!in && !out.empty()) throw std::runtime_error("cannot read model");
    return out;
}

std::string hex_sha256(const std::vector<std::uint8_t>& data) {
    const auto digest = halo::crypto::sha256(data);
    static constexpr char lut[] = "0123456789abcdef";
    std::string out;
    out.resize(digest.size() * 2);
    for (std::size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = lut[digest[i] >> 4];
        out[i * 2 + 1] = lut[digest[i] & 15u];
    }
    return out;
}


}  // namespace

struct DetSession::Impl {
    gguf::ModelFile model;
    std::unique_ptr<bpe::Tokenizer> tokenizer;
    standalone::Engine engine;
    std::vector<std::string> pieces;
    std::unordered_map<std::string, unsigned char> byte_decoder;
    const std::int32_t* logits = nullptr;
    std::vector<std::uint32_t> freqs;
    std::vector<std::uint32_t> cdf;
    std::string sha;
    std::string path;
    std::uint32_t active_vocab = 0;

    static std::string utf8(std::uint32_t cp) {
        std::string out;
        if (cp <= 0x7fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ffu) {
            out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else if (cp <= 0x10ffffu) {
            out.push_back(static_cast<char>(0xf0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
        } else {
            throw std::runtime_error("invalid Unicode codepoint");
        }
        return out;
    }

    static std::unordered_map<std::string, unsigned char> make_byte_decoder() {
        std::array<bool, 256> direct{};
        for (int ch = 0x21; ch <= 0x7e; ++ch) direct[static_cast<std::size_t>(ch)] = true;
        for (int ch = 0xa1; ch <= 0xac; ++ch) direct[static_cast<std::size_t>(ch)] = true;
        for (int ch = 0xae; ch <= 0xff; ++ch) direct[static_cast<std::size_t>(ch)] = true;

        std::unordered_map<std::string, unsigned char> out;
        out.reserve(256);
        std::uint32_t extra = 0;
        for (std::uint32_t ch = 0; ch < 256; ++ch) {
            out.emplace(direct[ch] ? utf8(ch) : utf8(256u + extra++), static_cast<unsigned char>(ch));
        }
        return out;
    }

    void open(const std::string& path_in) {
        path = path_in;
        sha = hex_sha256(read_all(path));
        model = gguf::read_model_file(path);
        tokenizer = std::make_unique<bpe::Tokenizer>(model.tokenizer);
        pieces = model.tokenizer.tokens;
        byte_decoder = make_byte_decoder();

        engine.load(path);
        active_vocab = engine.vocab_n();
        if (active_vocab == 0 || active_vocab > kFreqTotal || active_vocab != pieces.size()) throw std::runtime_error("unsupported HDET1 vocabulary");
        freqs.assign(active_vocab, 1);
        cdf.assign(static_cast<std::size_t>(active_vocab) + 1u, 0);
        logits = nullptr;
    }

    void reset_state() {
        if (!tokenizer) throw std::runtime_error("session is not loaded");
        const std::int32_t bos = engine.bos_token();
        if (bos < 0) throw std::runtime_error("model has no BOS token");
        engine.reset();
        logits = engine.step(bos);
    }

    void reset_state_v3() {
        if (!tokenizer) throw std::runtime_error("session is not loaded");
        if (engine.bos_token() < 0) throw std::runtime_error("model has no BOS token");
        engine.reset();
        logits = engine.logits_i32();
    }

    void step_token(std::int32_t token) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= active_vocab) throw std::runtime_error("token out of vocab");
        if (engine.position() >= kCtx) reset_state();
        logits = engine.step(token);
    }

    void build_freqs(const std::int32_t* src) {
        if (active_vocab == 0 || active_vocab > kFreqTotal) throw std::runtime_error("invalid HDET1 vocabulary");
        // Same largest-remainder shaping as before, now via the shared
        // integer kernel (parallel passes + nth_element selection produce
        // bit-identical tables).
        intk::logits_to_freqs_q16_15(src, active_vocab, freqs.data());
        cdf[0] = 0;
        for (std::uint32_t i = 0; i < active_vocab; ++i) cdf[std::size_t(i + 1)] = cdf[std::size_t(i)] + freqs[std::size_t(i)];
    }

    void build_freqs_v3(const std::int32_t* src) {
        if (active_vocab == 0 || active_vocab > intk::kFreqTotalV3) throw std::runtime_error("invalid HDET2 vocabulary");
        intk::logits_to_freqs_q16_15_v3(src, active_vocab, freqs.data(), intk::kFreqTotalV3);
        cdf[0] = 0;
        for (std::uint32_t i = 0; i < active_vocab; ++i) cdf[std::size_t(i + 1)] = cdf[std::size_t(i)] + freqs[std::size_t(i)];
    }
};

DetSession::DetSession() : impl_(new Impl()) {}
DetSession::~DetSession() { delete impl_; }

void DetSession::load(const std::string& gguf_path) {
    impl_->open(gguf_path);
    impl_->reset_state();
}

void DetSession::reset() { impl_->reset_state(); }
void DetSession::reset_v3() { impl_->reset_state_v3(); }

const std::int32_t* DetSession::step(std::int32_t token) {
    impl_->step_token(token);
    return impl_->logits;
}

const std::int32_t* DetSession::logits_i32() const {
    return impl_->logits;
}

const std::vector<std::uint32_t>& DetSession::freq_table(const std::int32_t* src) {
    impl_->build_freqs(src == nullptr ? impl_->logits : src);
    return impl_->freqs;
}

const std::vector<std::uint32_t>& DetSession::cumulative_table(const std::int32_t* src) {
    impl_->build_freqs(src == nullptr ? impl_->logits : src);
    return impl_->cdf;
}

const std::vector<std::uint32_t>& DetSession::cumulative_table_v3(const std::int32_t* src) {
    impl_->build_freqs_v3(src == nullptr ? impl_->logits : src);
    return impl_->cdf;
}

standalone::Engine& DetSession::standalone_engine() { return impl_->engine; }
const standalone::Engine& DetSession::standalone_engine() const { return impl_->engine; }

std::uint32_t DetSession::vocab_n() const { return impl_->active_vocab; }

std::vector<std::int32_t> DetSession::tokenize(std::string_view bytes) const {
    if (!impl_->tokenizer) throw std::runtime_error("session is not loaded");
    return impl_->tokenizer->encode(bytes);
}

std::string DetSession::detokenize(const std::vector<std::int32_t>& tokens) const {
    if (!impl_->tokenizer) throw std::runtime_error("session is not loaded");
    std::string out;
    for (std::int32_t t : tokens) {
        if (t < 0 || static_cast<std::uint32_t>(t) >= impl_->active_vocab) throw std::runtime_error("token out of vocab");
        const std::string& piece = impl_->pieces[static_cast<std::size_t>(t)];
        for (std::size_t pos = 0; pos < piece.size();) {
            std::size_t end = pos + 1;
            const auto c = static_cast<unsigned char>(piece[pos]);
            if ((c & 0xe0u) == 0xc0u) end = pos + 2;
            else if ((c & 0xf0u) == 0xe0u) end = pos + 3;
            else if ((c & 0xf8u) == 0xf0u) end = pos + 4;
            if (end > piece.size()) throw std::runtime_error("invalid HDET1 token piece");
            const auto found = impl_->byte_decoder.find(piece.substr(pos, end - pos));
            if (found == impl_->byte_decoder.end()) throw std::runtime_error("HDET1 token piece is not byte-decodable");
            out.push_back(static_cast<char>(found->second));
            pos = end;
        }
    }
    return out;
}

const std::vector<std::string>& DetSession::vocab() const { return impl_->pieces; }
const std::string& DetSession::model_sha256() const { return impl_->sha; }
const std::string& DetSession::model_path() const { return impl_->path; }
std::uint64_t DetSession::position() const { return impl_->engine.position(); }
std::size_t DetSession::hidden_dim() const { return impl_->engine.hidden_dim(); }
const std::int32_t* DetSession::hidden_final_q16_15() const { return impl_->engine.hidden_final_q16_15(); }
void DetSession::set_tap_layer(int layer) { impl_->engine.set_tap_layer(layer); }
int DetSession::tap_layer() const { return impl_->engine.tap_layer(); }
const std::int32_t* DetSession::hidden_tap_q16_15() const { return impl_->engine.hidden_tap_q16_15(); }

std::vector<std::string> hdet1_g1_prompts() {
    return {
        "", "hello", "The quick brown fox", "HALO deterministic coding", "integer inference", "SmolLM2", "compression test", "Once upon a time",
        "0123456789", "symbols !@#$%^&*()", "newlines\nare\nhere", "unicode: cafe", "short", "a longer prompt with several words", "rANS frequency table", "final golden prompt"
    };
}

std::string hdet1_logits_stream_sha256(DetSession& session, const std::string& prompt, std::uint32_t steps) {
    session.reset();
    std::vector<std::int32_t> toks = session.tokenize(prompt);
    std::array<std::uint8_t, 32> digest{};
    halo::crypto::Sha256 ctx;
    const std::int32_t* logits = session.logits_i32();
    for (std::uint32_t i = 0; i < steps; ++i) {
        ctx.update(logits, std::size_t(session.vocab_n()) * sizeof(std::int32_t));
        std::int32_t tok = 0;
        if (i < toks.size()) {
            tok = toks[std::size_t(i)];
        } else {
            for (std::uint32_t j = 1; j < session.vocab_n(); ++j) if (logits[j] > logits[std::size_t(tok)]) tok = static_cast<std::int32_t>(j);
        }
        logits = session.step(tok);
    }
    std::copy_n(ctx.finish().data(), 32, digest.data());
    static constexpr char lut[] = "0123456789abcdef";
    std::string out;
    out.resize(digest.size() * 2);
    for (std::size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = lut[digest[i] >> 4];
        out[i * 2 + 1] = lut[digest[i] & 15u];
    }
    return out;
}

}  // namespace halo::hdet1
