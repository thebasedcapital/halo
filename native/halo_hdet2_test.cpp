#include "halo_det_codec.hpp"
#include "halo_det_infer.hpp"
#include "halo_hdet1_bpe.hpp"
#include "halo_hdet1_cuda.hpp"
#include "halo_hdet1_int.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string utf8_cp(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7fu) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7ffu) {
        out.push_back(static_cast<char>(0xc0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    } else {
        out.push_back(static_cast<char>(0xe0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
    }
    return out;
}

std::vector<std::string> gpt2_byte_vocab() {
    std::array<bool, 256> direct{};
    for (int ch = 0x21; ch <= 0x7e; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xa1; ch <= 0xac; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    for (int ch = 0xae; ch <= 0xff; ++ch) direct[static_cast<std::size_t>(ch)] = true;
    std::vector<std::string> vocab;
    vocab.reserve(257);
    std::uint32_t extra = 0;
    for (std::uint32_t ch = 0; ch < 256; ++ch) {
        vocab.push_back(direct[ch] ? utf8_cp(ch) : utf8_cp(256u + extra++));
    }
    vocab.push_back("<|bos|>");
    return vocab;
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void put_str(std::vector<std::uint8_t>& out, const std::string& s) {
    put_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}

void kv_str(std::vector<std::uint8_t>& out, const std::string& k, const std::string& v) {
    put_str(out, k);
    put_u32(out, 8u);
    put_str(out, v);
}

void kv_u32(std::vector<std::uint8_t>& out, const std::string& k, std::uint32_t v) {
    put_str(out, k);
    put_u32(out, 4u);
    put_u32(out, v);
}

void kv_f32_bits(std::vector<std::uint8_t>& out, const std::string& k, std::uint32_t bits) {
    put_str(out, k);
    put_u32(out, 6u);
    put_u32(out, bits);
}

void kv_bool(std::vector<std::uint8_t>& out, const std::string& k, bool v) {
    put_str(out, k);
    put_u32(out, 7u);
    out.push_back(v ? 1u : 0u);
}

void kv_str_array(std::vector<std::uint8_t>& out, const std::string& k, const std::vector<std::string>& vals) {
    put_str(out, k);
    put_u32(out, 9u);
    put_u32(out, 8u);
    put_u64(out, vals.size());
    for (const auto& s : vals) put_str(out, s);
}

void write_synthetic_gguf(const std::filesystem::path& path) {
    constexpr std::uint64_t kDim = 576;
    constexpr std::uint64_t kFfn = 1536;
    constexpr std::uint64_t kKvDim = 192;
    constexpr std::uint64_t kLayers = 2;
    constexpr std::uint64_t kAlign = 32;
    const auto vocab = gpt2_byte_vocab();
    const std::uint64_t vocab_n = vocab.size();  // 257

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t type;  // 0 = F32, 8 = Q8_0
        std::vector<std::uint8_t> data;
    };

    std::uint64_t seed = 0x5a17c0de12345678ULL;
    const auto next = [&seed] {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return seed;
    };

    const auto make_f32_ones = [](std::uint64_t n) {
        std::vector<std::uint8_t> d;
        d.reserve(static_cast<std::size_t>(n * 4));
        for (std::uint64_t i = 0; i < n; ++i) put_u32(d, 0x3f800000u);  // 1.0f
        return d;
    };

    const auto make_q8_0 = [&](std::uint64_t rows, std::uint64_t cols) {
        const std::uint64_t blocks = (rows * cols) / 32;
        std::vector<std::uint8_t> d;
        d.reserve(static_cast<std::size_t>(blocks * 34));
        for (std::uint64_t b = 0; b < blocks; ++b) {
            // Small fp16 scale ~ 2^-8 (0x1c00 = 0.00390625) to keep logits realistic
            const std::uint16_t scale = 0x1c00u;
            d.push_back(static_cast<std::uint8_t>(scale & 0xffu));
            d.push_back(static_cast<std::uint8_t>(scale >> 8u));
            for (int i = 0; i < 32; ++i) {
                const auto v = static_cast<std::int8_t>(static_cast<int>(next() % 17) - 8);
                d.push_back(static_cast<std::uint8_t>(v));
            }
        }
        return d;
    };

    std::vector<TensorSpec> tensors;
    tensors.push_back({"token_embd.weight", {kDim, vocab_n}, 8u, make_q8_0(vocab_n, kDim)});
    tensors.push_back({"output_norm.weight", {kDim}, 0u, make_f32_ones(kDim)});
    for (std::uint64_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back({p + "attn_norm.weight", {kDim}, 0u, make_f32_ones(kDim)});
        tensors.push_back({p + "ffn_norm.weight", {kDim}, 0u, make_f32_ones(kDim)});
        tensors.push_back({p + "attn_q.weight", {kDim, kDim}, 8u, make_q8_0(kDim, kDim)});
        tensors.push_back({p + "attn_k.weight", {kDim, kKvDim}, 8u, make_q8_0(kKvDim, kDim)});
        tensors.push_back({p + "attn_v.weight", {kDim, kKvDim}, 8u, make_q8_0(kKvDim, kDim)});
        tensors.push_back({p + "attn_output.weight", {kDim, kDim}, 8u, make_q8_0(kDim, kDim)});
        tensors.push_back({p + "ffn_gate.weight", {kDim, kFfn}, 8u, make_q8_0(kFfn, kDim)});
        tensors.push_back({p + "ffn_up.weight", {kDim, kFfn}, 8u, make_q8_0(kFfn, kDim)});
        tensors.push_back({p + "ffn_down.weight", {kFfn, kDim}, 8u, make_q8_0(kDim, kFfn)});
    }

    std::vector<std::uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3u);
    put_u64(out, tensors.size());
    put_u64(out, 17u);

    kv_str(out, "general.architecture", "llama");
    kv_u32(out, "general.alignment", static_cast<std::uint32_t>(kAlign));
    kv_u32(out, "llama.block_count", static_cast<std::uint32_t>(kLayers));
    kv_u32(out, "llama.context_length", 4096u);
    kv_u32(out, "llama.embedding_length", static_cast<std::uint32_t>(kDim));
    kv_u32(out, "llama.feed_forward_length", static_cast<std::uint32_t>(kFfn));
    kv_u32(out, "llama.attention.head_count", 9u);
    kv_u32(out, "llama.attention.head_count_kv", 3u);
    kv_u32(out, "llama.rope.dimension_count", 64u);
    kv_f32_bits(out, "llama.rope.freq_base", 0x47c35000u);            // 100000.0f
    kv_f32_bits(out, "llama.attention.layer_norm_rms_epsilon", 0x3727c5acu);  // 1e-5f
    kv_str(out, "tokenizer.ggml.model", "gpt2");
    kv_str(out, "tokenizer.ggml.pre", "smollm");
    kv_str_array(out, "tokenizer.ggml.tokens", vocab);
    kv_str_array(out, "tokenizer.ggml.merges", {});
    kv_u32(out, "tokenizer.ggml.bos_token_id", 256u);
    kv_bool(out, "tokenizer.ggml.add_bos_token", false);

    std::uint64_t rel_off = 0;
    for (const auto& t : tensors) {
        put_str(out, t.name);
        put_u32(out, static_cast<std::uint32_t>(t.dims.size()));
        for (const auto d : t.dims) put_u64(out, d);
        put_u32(out, t.type);
        put_u64(out, rel_off);
        const std::uint64_t padded = (t.data.size() + kAlign - 1u) & ~(kAlign - 1u);
        rel_off += padded;
    }
    while (out.size() % kAlign != 0) out.push_back(0);
    for (const auto& t : tensors) {
        out.insert(out.end(), t.data.begin(), t.data.end());
        while (out.size() % kAlign != 0) out.push_back(0);
    }

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!f) throw std::runtime_error("failed to write synthetic GGUF");
}

}  // namespace

int main(int argc, char** argv) {
    const auto tmp = std::filesystem::temp_directory_path() / "halo_hdet2_synth.gguf";
    write_synthetic_gguf(tmp);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp};

    halo::hdet1::DetSession session;
    session.load(tmp.string());

    // 1. Single-BOS vs legacy double-BOS position check
    session.reset();
    check(session.position() == 2, "legacy reset() preserves double-BOS position=2 for HLN6 v2");
    session.reset_v3();
    check(session.position() == 1, "reset_v3() fixes double-BOS (position=1)");

    // 2. Build a repeating OOD corpus across 5 blocks (block=64 tokens -> 300 bytes)
    std::string text;
    for (int i = 0; i < 12; ++i) text += "halo_hdet2_token_stream_repeat_1234567890\n";
    const std::vector<std::uint8_t> raw(text.begin(), text.end());

    // 3. Batch=1 vs Batch=8 bit-exact HLN7 encoding & decoding
    setenv("HDET2_BATCH", "1", 1);
    const auto blob_b1 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
    setenv("HDET2_BATCH", "8", 1);
    const auto blob_b8 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
    check(blob_b1 == blob_b8, "HLN7 encode bit-identical between HDET2_BATCH=1 and HDET2_BATCH=8");

    const auto dec_b8 = halo::hdet1::hln7_decode_bytes(session, blob_b8);
    check(dec_b8 == raw, "HLN7 batched decode byte-exact roundtrip");

    setenv("HDET2_BATCH", "1", 1);
    const auto dec_b1 = halo::hdet1::hln6_decode_bytes(session, blob_b8, 64);
    check(dec_b1 == raw, "hln6_decode_bytes transparently decodes HLN7 byte-exactly");

    // 4. O(1) random-access single-block decode
    std::vector<std::uint8_t> joined;
    const std::size_t expected_blocks = (raw.size() + 63u) / 64u;
    for (std::size_t b = 0; b < expected_blocks; ++b) {
        const auto part = halo::hdet1::hln7_decode_block(session, blob_b8, b);
        joined.insert(joined.end(), part.begin(), part.end());
    }
    check(joined == raw, "HLN7 O(1) hln7_decode_block matches exact raw bytes across all blocks");

    // 5. Deterministic int32 online adaptation strictly improves repeating OOD text
    setenv("HDET2_BATCH", "8", 1);
    const auto blob_adapt = halo::hdet1::hln7_encode_bytes(session, raw, 64, true);
    const auto dec_adapt = halo::hdet1::hln7_decode_bytes(session, blob_adapt);
    check(dec_adapt == raw, "HLN7 online_adapt decode byte-exact roundtrip");
    check(blob_adapt.size() < blob_b8.size(),
          "HLN7 int32 online_adapt strictly shrinks repeating OOD text (" +
          std::to_string(blob_b8.size()) + " -> " + std::to_string(blob_adapt.size()) + " B)");

    // 6. Verify O(1) block decode & byte-range random access (with and without online_adapt)
    const auto blk2 = halo::hdet1::hln7_decode_block(session, blob_adapt, 2);
    const std::vector<std::uint8_t> expect_blk2(raw.begin() + 128, raw.begin() + 192);
    check(blk2 == expect_blk2, "HLN7 O(1) hln7_decode_block with online_adapt exact");

    check(halo::hdet1::hln7_can_decode_byte_range(blob_b8), "HLN7 carries per-block raw byte directory");
    check(halo::hdet1::hln7_can_decode_byte_range(blob_adapt), "HLN7 online_adapt carries per-block raw byte directory");
    // Single-block slice, cross-block slice, and tail slice:
    for (const auto [off, len] : std::vector<std::pair<std::uint64_t, std::uint64_t>>{
             {0, 17}, {10, 40}, {50, 45}, {120, 150}, {raw.size() - 25, 25}, {0, raw.size()}, {100, 0}}) {
        const std::vector<std::uint8_t> expect(raw.begin() + static_cast<std::ptrdiff_t>(off),
                                               raw.begin() + static_cast<std::ptrdiff_t>(off + len));
        check(halo::hdet1::hln7_decode_byte_range(session, blob_b8, off, len) == expect,
              "HLN7 byte-range decode exact [" + std::to_string(off) + ", +" + std::to_string(len) + ")");
        check(halo::hdet1::hln7_decode_byte_range(session, blob_adapt, off, len) == expect,
              "HLN7 online_adapt byte-range decode exact [" + std::to_string(off) + ", +" + std::to_string(len) + ")");
    }

    // 7. Empty input roundtrip
    const auto empty_blob = halo::hdet1::hln7_encode_bytes(session, {}, 64, true);
    check(halo::hdet1::hln7_decode_bytes(session, empty_blob).empty(), "HLN7 empty input roundtrip");

    // 8. Exact bit-identity of Engine::step_causal_batch vs sequential Engine::step
    //    across count = 1, 2, 4, 8, 16 and multiple starting positions pos0,
    //    checking logits, hidden_final, and post-call KV cache state.
    {
        auto& eng = session.standalone_engine();
        const std::uint32_t vocab_n = eng.vocab_n();
        const std::size_t hdim = halo::hdet1::standalone::Engine::kHiddenDim;
        const std::int32_t bos = eng.bos_token();

        // Deterministic token sequence of length 64
        std::vector<std::int32_t> seq(64);
        for (std::size_t i = 0; i < seq.size(); ++i) {
            seq[i] = static_cast<std::int32_t>((i * 37u + 13u) % (vocab_n - 1u));
        }

        // Reference sequential pass via Engine::step(): record logits & hidden_final at every step.
        eng.reset();  // feeds BOS at pos 0 -> pos == 1
        std::vector<std::vector<std::int32_t>> ref_logits(seq.size() + 1u);
        std::vector<std::vector<std::int32_t>> ref_hidden(seq.size() + 1u);
        ref_logits[0].assign(eng.logits_i32(), eng.logits_i32() + vocab_n);
        ref_hidden[0].assign(eng.hidden_final_q16_15(), eng.hidden_final_q16_15() + hdim);
        for (std::size_t i = 0; i < seq.size(); ++i) {
            const std::int32_t* lg = eng.step(seq[i]);
            ref_logits[i + 1u].assign(lg, lg + vocab_n);
            ref_hidden[i + 1u].assign(eng.hidden_final_q16_15(), eng.hidden_final_q16_15() + hdim);
        }

        const std::vector<std::size_t> counts = {1, 2, 4, 8, 16};
        const std::vector<std::size_t> pos0s = {0, 1, 5, 19, 37};
        bool all_causal_ok = true;
        for (const std::size_t pos0 : pos0s) {
            for (const std::size_t count : counts) {
                auto st = eng.make_batch_state(1u, 128u);
                // Advance KV state cleanly to pos0 (pos 0 is BOS, pos k is seq[k-1]).
                eng.clear_batch(*st, 1u);
                if (pos0 > 0) {
                    std::vector<std::int32_t> prefix;
                    prefix.reserve(pos0);
                    prefix.push_back(bos);
                    for (std::size_t p = 1; p < pos0; ++p) prefix.push_back(seq[p - 1u]);
                    eng.step_causal_batch(*st, prefix.data(), prefix.size(), 0u);
                }
                // Run target causal batch of size `count` starting at pos0.
                std::vector<std::int32_t> chunk;
                chunk.reserve(count);
                for (std::size_t j = 0; j < count; ++j) {
                    const std::size_t p = pos0 + j;
                    chunk.push_back(p == 0 ? bos : seq[p - 1u]);
                }
                eng.step_causal_batch(*st, chunk.data(), chunk.size(), 0u);
                if (eng.batch_position(*st, 0u) != pos0 + count) all_causal_ok = false;
                for (std::size_t j = 0; j < count; ++j) {
                    const std::size_t p = pos0 + j;
                    const std::int32_t* lg = eng.batch_logits_i32(*st, j);
                    const std::int32_t* hd = eng.batch_hidden_final_q16_15(*st, j);
                    if (!std::equal(lg, lg + vocab_n, ref_logits[p].begin())) all_causal_ok = false;
                    if (!std::equal(hd, hd + hdim, ref_hidden[p].begin())) all_causal_ok = false;
                }
                // Verify post-call KV cache state by stepping 4 more tokens sequentially.
                for (std::size_t tail = 0; tail < 4u; ++tail) {
                    const std::size_t p = pos0 + count + tail;
                    const std::int32_t t = (p == 0) ? bos : seq[p - 1u];
                    eng.step_batch(*st, &t, 1u);
                    const std::int32_t* lg = eng.batch_logits_i32(*st, 0u);
                    const std::int32_t* hd = eng.batch_hidden_final_q16_15(*st, 0u);
                    if (!std::equal(lg, lg + vocab_n, ref_logits[p].begin())) all_causal_ok = false;
                    if (!std::equal(hd, hd + hdim, ref_hidden[p].begin())) all_causal_ok = false;
                }
            }
        }
        check(all_causal_ok, "Engine::step_causal_batch bit-identical (logits, hidden_final, KV cache) to sequential step() for count={1,2,4,8,16} x pos0={0,1,5,19,37}");

        // Verify KV rollback (rewind_batch_lane) after speculative mismatch.
        auto st_rb = eng.make_batch_state(1u, 128u);
        eng.reset_batch(*st_rb, 1u);  // pos == 1
        std::vector<std::int32_t> spec_bad = {seq[0], seq[1], static_cast<std::int32_t>((seq[2] + 7) % (vocab_n - 1u)),
                                              static_cast<std::int32_t>((seq[3] + 11) % (vocab_n - 1u)), 42, 43, 44, 45};
        eng.step_causal_batch(*st_rb, spec_bad.data(), spec_bad.size(), 0u);
        eng.rewind_batch_lane(*st_rb, 0u, 3u);  // keep BOS (0), seq[0] (1), seq[1] (2)
        std::vector<std::int32_t> spec_fix = {seq[2], seq[3], seq[4], seq[5]};
        eng.step_causal_batch(*st_rb, spec_fix.data(), spec_fix.size(), 0u);
        bool rb_ok = (eng.batch_position(*st_rb, 0u) == 7u);
        for (std::size_t j = 0; j < spec_fix.size(); ++j) {
            const std::size_t p = 3u + j;
            if (!std::equal(eng.batch_logits_i32(*st_rb, j), eng.batch_logits_i32(*st_rb, j) + vocab_n, ref_logits[p].begin())) rb_ok = false;
            if (!std::equal(eng.batch_hidden_final_q16_15(*st_rb, j), eng.batch_hidden_final_q16_15(*st_rb, j) + hdim, ref_hidden[p].begin())) rb_ok = false;
        }
        check(rb_ok, "Engine::rewind_batch_lane produces bit-identical post-rollback logits, hidden_final, and KV state");
    }

    // 9. Exact compressed & decoded bit-identity between HALO_SPEC_DECODE=0 and HALO_SPEC_DECODE=1
    //    for single-block and multi-block archives, with and without online_adapt.
    {
        for (const int blk : {64, 512}) {
            for (const bool adapt : {false, true}) {
                setenv("HDET2_BATCH", "8", 1);
                setenv("HALO_SPEC_DECODE", "0", 1);
                const auto blob_off = halo::hdet1::hln7_encode_bytes(session, raw, blk, adapt);
                const auto dec_off = halo::hdet1::hln7_decode_bytes(session, blob_off);

                setenv("HALO_SPEC_DECODE", "1", 1);
                const auto blob_on = halo::hdet1::hln7_encode_bytes(session, raw, blk, adapt);
                const auto dec_on = halo::hdet1::hln7_decode_bytes(session, blob_on);

                const std::string tag = "blk=" + std::to_string(blk) + (adapt ? "+adapt" : "");
                check(blob_on == blob_off, "HLN7 encode bit-identical HALO_SPEC_DECODE=1 vs 0 (" + tag + ")");
                check(dec_on == raw && dec_off == raw, "HLN7 decode byte-exact HALO_SPEC_DECODE=1 vs 0 (" + tag + ")");

                // Single-block O(1) decode and 2-block straddling range decode with spec decode ON
                const auto blk0_on = halo::hdet1::hln7_decode_block(session, blob_on, 0);
                setenv("HALO_SPEC_DECODE", "0", 1);
                const auto blk0_off = halo::hdet1::hln7_decode_block(session, blob_on, 0);
                check(blk0_on == blk0_off, "HLN7 O(1) decode_block bit-identical HALO_SPEC_DECODE=1 vs 0 (" + tag + ")");

                if (raw.size() > 100u) {
                    setenv("HALO_SPEC_DECODE", "1", 1);
                    const auto rng_on = halo::hdet1::hln7_decode_byte_range(session, blob_on, 50, 45);
                    setenv("HALO_SPEC_DECODE", "0", 1);
                    const auto rng_off = halo::hdet1::hln7_decode_byte_range(session, blob_on, 50, 45);
                    check(rng_on == rng_off, "HLN7 O(1) decode_byte_range bit-identical HALO_SPEC_DECODE=1 vs 0 (" + tag + ")");
                }
            }
        }
        unsetenv("HALO_SPEC_DECODE");
    }

    // 10. Canonical BPE Transition Masking (Gem #7: Vieira et al. ICML 2025 / Phan et al. ICLR 2025)
    {
        for (const bool adapt : {false, true}) {
            setenv("HALO_CANON_BPE", "0", 1);
            const auto blob_c0 = halo::hdet1::hln7_encode_bytes(session, raw, 64, adapt);
            setenv("HALO_CANON_BPE", "1", 1);
            const auto blob_c1 = halo::hdet1::hln7_encode_bytes(session, raw, 64, adapt);
            unsetenv("HALO_CANON_BPE");

            const std::string tag = adapt ? "v4+adapt" : "v4";
            check((blob_c0[5] & 0x10u) == 0u, "HLN7 HALO_CANON_BPE=0 clears kHln7FlagCanonBpe (" + tag + ")");
            check((blob_c1[5] & 0x10u) != 0u, "HLN7 HALO_CANON_BPE=1 sets kHln7FlagCanonBpe (" + tag + ")");
            check(halo::hdet1::hln7_decode_bytes(session, blob_c0) == raw, "HLN7 HALO_CANON_BPE=0 decode exact (" + tag + ")");
            check(halo::hdet1::hln7_decode_bytes(session, blob_c1) == raw, "HLN7 HALO_CANON_BPE=1 decode exact (" + tag + ")");
            check(blob_c1.size() <= blob_c0.size(),
                  "HLN7 kHln7FlagCanonBpe does not expand stream (" + tag + ": " +
                  std::to_string(blob_c0.size()) + " -> " + std::to_string(blob_c1.size()) + " B)");
        }

        // Construct a rich synthetic BPE vocabulary with multi-step merges, right-spine conflicts,
        // multi-space tokens, special tokens, and a pre-tokenizer-split token.
        halo::hdet1::gguf::TokenizerInfo tinfo;
        tinfo.model = "gpt2";
        tinfo.pre = "smollm";
        tinfo.tokens = gpt2_byte_vocab();  // 0..255 bytes, 256 = "<|bos|>"
        tinfo.bos_id = 256;
        const std::string sp = tinfo.tokens[32];  // byte_encoder[' '] = "Ġ"
        // Rank 0: "h a" -> "ha" (id 257)
        tinfo.tokens.push_back("ha");
        tinfo.merges.push_back("h a");
        // Rank 1: "ha l" -> "hal" (id 258)
        tinfo.tokens.push_back("hal");
        tinfo.merges.push_back("ha l");
        // Rank 2: "hal o" -> "halo" (id 259)
        tinfo.tokens.push_back("halo");
        tinfo.merges.push_back("hal o");
        // Rank 3: "x h" -> "xh" (id 260) — right-spine of "xh" has "h" consumed at rank 3 > rank 0 ("h a")!
        tinfo.tokens.push_back("xh");
        tinfo.merges.push_back("x h");
        // Rank 4: "a l" -> "al" (id 261) — left-spine of "al" has "a" consumed at rank 4 > rank 0 ("h a")!
        tinfo.tokens.push_back("al");
        tinfo.merges.push_back("a l");
        // Rank 5: "Ġ Ġ" -> "ĠĠ" (id 262, 2 spaces)
        tinfo.tokens.push_back(sp + sp);
        tinfo.merges.push_back(sp + " " + sp);
        // Rank 6+: ". ”" -> ". ”" (id 265, crosses PUNCT '.' and LETTER '”', impossible in a single pre-tok chunk!)
        // In GPT-2 byte encoder: '.' is ".", 0xe2 is "\xc3\xa2", 0x80 is "\xc4\xa2", 0x9d is "\xc4\xbf"
        const std::string rquote = tinfo.tokens[0xe2] + tinfo.tokens[0x80] + tinfo.tokens[0x9d];
        tinfo.tokens.push_back(tinfo.tokens[0xe2] + tinfo.tokens[0x80]);
        tinfo.merges.push_back(tinfo.tokens[0xe2] + " " + tinfo.tokens[0x80]);
        tinfo.tokens.push_back(rquote);
        tinfo.merges.push_back((tinfo.tokens[0xe2] + tinfo.tokens[0x80]) + " " + tinfo.tokens[0x9d]);
        tinfo.tokens.push_back("." + rquote);
        tinfo.merges.push_back(". " + rquote);

        const halo::hdet1::bpe::Tokenizer synth_tok(tinfo);
        const halo::hdet1::bpe::BpeCanonMask synth_mask(tinfo);

        check(synth_mask.is_static_banned(256u), "BpeCanonMask Level 1 bans unreachable special token <|bos|>");
        check(synth_mask.is_static_banned(265u), "BpeCanonMask Level 1 bans pre-tokenizer-split cross-class token .\xe2\x80\x9d");
        check(!synth_mask.is_static_banned(259u), "BpeCanonMask Level 1 keeps reachable word token 'halo'");
        check(synth_mask.is_banned(static_cast<std::int32_t>('h'), static_cast<std::int32_t>('a')),
              "BpeCanonMask Level 2 bans direct merge pair ('h' -> 'a')");
        check(synth_mask.is_banned(257, static_cast<std::int32_t>('l')),
              "BpeCanonMask Level 2 bans direct merge pair ('ha' -> 'l')");
        check(synth_mask.is_banned(260, static_cast<std::int32_t>('a')),
              "BpeCanonMask Level 2 bans right-spine conflict ('xh' -> 'a' because rank('h','a')=0 < rank('x','h')=3)");
        check(synth_mask.is_banned(260, 261),
              "BpeCanonMask Level 2 bans right-spine x left-spine conflict ('xh' -> 'al' via ('h','a') at rank 0)");
        check(!synth_mask.is_banned(260, 259),
              "BpeCanonMask Level 2 allows canonical pair ('xh' -> 'halo' since bpe('xhhalo') == ['xh','halo'])");
        check(synth_mask.is_banned(262, 259),
              "BpeCanonMask Level 2 bans multi-space -> pure-letter transition ('  ' -> 'halo')");

        // Exhaustive fuzz over 2,000 random strings on synth_tok
        std::uint64_t fseed = 0x9e3779b97f4a7c15ULL;
        const auto fnext = [&fseed] {
            fseed ^= fseed >> 12u;
            fseed ^= fseed << 25u;
            fseed ^= fseed >> 27u;
            return fseed * 2685821657736338717ULL;
        };
        const std::array<std::string, 20> pieces = {
            "h", "a", "l", "o", "x", "ha", "hal", "halo", "xh", " ", "  ", "   ", "\n", "\n\n",
            "'s", "'re", "'ll", ".", "!", "123"
        };
        bool synth_fuzz_ok = true;
        for (int t = 0; t < 2000; ++t) {
            std::string s;
            const int len = static_cast<int>(fnext() % 16ULL) + 1;
            for (int k = 0; k < len; ++k) {
                s += pieces[static_cast<std::size_t>(fnext() % pieces.size())];
            }
            const auto ids = synth_tok.encode(s, false);
            if (!synth_mask.verify_sequence(ids, 0)) {
                synth_fuzz_ok = false;
                break;
            }
        }
        check(synth_fuzz_ok, "BpeCanonMask 0 false bans across 2,000 random synthetic BPE strings");

        // Real SmolLM2-135M-Instruct-Q8_0.gguf tokenizer verification if present on disk
        const std::filesystem::path real_gguf = "/home/dell/Projects/halo/build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf";
        if (std::filesystem::exists(real_gguf)) {
            const auto mfile = halo::hdet1::gguf::read_model_file(real_gguf.string());
            const halo::hdet1::bpe::Tokenizer real_tok(mfile.tokenizer);
            const halo::hdet1::bpe::BpeCanonMask real_mask(mfile.tokenizer);
            check(real_mask.vocab_size() == 49152u && real_mask.static_banned_count() == 62u,
                  "SmolLM2-135M BpeCanonMask static_banned_count == 62 (17 special + 45 pre-tok split)");
            bool real_fuzz_ok = true;
            const std::array<std::string, 28> rpieces = {
                "the", " there", " their", " them", " then", "hello", " world", "  ", "   ", "\n", "\n\n", "\r\n",
                "\t", "'s", "'t", "'re", "'ve", "'ll", "'m", "'d", ".", ",", "!", "?", "(", ")", "0", "9"
            };
            for (int t = 0; t < 2000; ++t) {
                std::string s;
                const int len = static_cast<int>(fnext() % 20ULL) + 1;
                for (int k = 0; k < len; ++k) {
                    s += rpieces[static_cast<std::size_t>(fnext() % rpieces.size())];
                }
                const auto ids = real_tok.encode(s, false);
                if (!real_mask.verify_sequence(ids, 0)) {
                    real_fuzz_ok = false;
                    break;
                }
            }
            check(real_fuzz_ok, "SmolLM2-135M BpeCanonMask 0 false bans across 2,000 random strings");
        }
    }

    // 11. QuaRot exact rational Hadamard H_64/8 & compressed int16 KV-cache (Gem #8)
    {
        // 11a. fwht64_q16_15 exact involution on multiples of 8 & <= 1 LSB on arbitrary vectors
        std::array<std::int32_t, 64> exact_in{}, exact_rot{}, exact_back{};
        std::array<std::int32_t, 64> gen_in{}, gen_rot{}, gen_back{};
        for (std::size_t i = 0; i < 64u; ++i) {
            exact_in[i] = static_cast<std::int32_t>((static_cast<int>(i) * 7 - 200) * 8 * 256);
            gen_in[i] = static_cast<std::int32_t>((static_cast<int>(i) * 193 - 6100) * 128);
        }
        halo::hdet1::intk::fwht64_q16_15(exact_in.data(), exact_rot.data());
        halo::hdet1::intk::fwht64_q16_15(exact_rot.data(), exact_back.data());
        check(exact_back == exact_in, "QuaRot fwht64_q16_15 exact involution on multiples of 8");
        halo::hdet1::intk::fwht64_q16_15(gen_in.data(), gen_rot.data());
        halo::hdet1::intk::fwht64_q16_15(gen_rot.data(), gen_back.data());
        std::int64_t max_err = 0;
        for (std::size_t i = 0; i < 64u; ++i) {
            const auto err = std::abs(static_cast<std::int64_t>(gen_back[i]) - static_cast<std::int64_t>(gen_in[i]));
            if (err > max_err) max_err = err;
        }
        check(max_err <= 1, "QuaRot fwht64_q16_15 roundtrip <= 1 LSB (max_err=" + std::to_string(max_err) + ")");

        // 11b. quantize_quarot_head_i16 symmetric int16 bound (never -32768) & exact head_max_abs
        std::array<std::int32_t, 64> edge_in{};
        edge_in[0] = std::numeric_limits<std::int32_t>::min();
        for (std::size_t i = 1; i < 64u; ++i) edge_in[i] = static_cast<std::int32_t>((i & 1u ? 1 : -1) * 100000);
        std::array<std::int16_t, 64> edge_q{};
        std::uint8_t edge_sh = 0;
        std::uint32_t edge_max_deq = 0;
        halo::hdet1::intk::quantize_quarot_head_i16(edge_in.data(), edge_q.data(), edge_sh, &edge_max_deq);
        bool sym_ok = (edge_sh <= 16u);
        std::uint64_t obs_max_deq = 0;
        for (std::size_t i = 0; i < 64u; ++i) {
            if (edge_q[i] == std::numeric_limits<std::int16_t>::min()) sym_ok = false;
            const auto mag = static_cast<std::uint64_t>(std::abs(static_cast<int>(edge_q[i]))) << edge_sh;
            if (mag > obs_max_deq) obs_max_deq = mag;
        }
        check(sym_ok && obs_max_deq == edge_max_deq,
              "QuaRot quantize_quarot_head_i16 avoids -32768 and computes exact head_max_abs");

        // 11c. KV-cache byte footprint >= 1.92x smaller & causal/batch/rewind bit-identity
        auto& eng = session.standalone_engine();
        const std::uint32_t vocab_n = eng.vocab_n();
        const std::size_t hdim = halo::hdet1::standalone::Engine::kHiddenDim;
        const std::int32_t bos = eng.bos_token();
        auto st_i32 = eng.make_batch_state(2u, 1025u, false);
        auto st_qr = eng.make_batch_state(2u, 1025u, true);
        const std::size_t kv_i32_bytes = eng.batch_kv_cache_bytes(*st_i32);
        const std::size_t kv_qr_bytes = eng.batch_kv_cache_bytes(*st_qr);
        check(kv_qr_bytes > 0u && kv_qr_bytes * 192u <= kv_i32_bytes * 100u,
              "QuaRot KV cache cuts footprint >= 1.92x (" + std::to_string(kv_i32_bytes) +
              " -> " + std::to_string(kv_qr_bytes) + " B)");

        std::vector<std::int32_t> qseq(32);
        for (std::size_t i = 0; i < qseq.size(); ++i) {
            qseq[i] = static_cast<std::int32_t>((i * 29u + 7u) % (vocab_n - 1u));
        }
        auto st_qref = eng.make_batch_state(1u, 128u, true);
        eng.reset_batch(*st_qref, 1u);
        std::vector<std::vector<std::int32_t>> qr_logits(qseq.size() + 1u);
        std::vector<std::vector<std::int32_t>> qr_hidden(qseq.size() + 1u);
        qr_logits[0].assign(eng.batch_logits_i32(*st_qref, 0u), eng.batch_logits_i32(*st_qref, 0u) + vocab_n);
        qr_hidden[0].assign(eng.batch_hidden_final_q16_15(*st_qref, 0u), eng.batch_hidden_final_q16_15(*st_qref, 0u) + hdim);
        for (std::size_t i = 0; i < qseq.size(); ++i) {
            eng.step_batch(*st_qref, &qseq[i], 1u);
            qr_logits[i + 1u].assign(eng.batch_logits_i32(*st_qref, 0u), eng.batch_logits_i32(*st_qref, 0u) + vocab_n);
            qr_hidden[i + 1u].assign(eng.batch_hidden_final_q16_15(*st_qref, 0u), eng.batch_hidden_final_q16_15(*st_qref, 0u) + hdim);
        }
        auto st_qc = eng.make_batch_state(1u, 128u, true);
        eng.clear_batch(*st_qc, 1u);
        std::vector<std::int32_t> chunk = {bos, qseq[0], qseq[1], qseq[2], qseq[3], qseq[4], qseq[5], qseq[6]};
        eng.step_causal_batch(*st_qc, chunk.data(), chunk.size(), 0u);
        bool q_causal_ok = (eng.batch_position(*st_qc, 0u) == chunk.size());
        for (std::size_t j = 0; j < chunk.size(); ++j) {
            if (!std::equal(eng.batch_logits_i32(*st_qc, j), eng.batch_logits_i32(*st_qc, j) + vocab_n, qr_logits[j].begin())) q_causal_ok = false;
            if (!std::equal(eng.batch_hidden_final_q16_15(*st_qc, j), eng.batch_hidden_final_q16_15(*st_qc, j) + hdim, qr_hidden[j].begin())) q_causal_ok = false;
        }
        eng.rewind_batch_lane(*st_qc, 0u, 3u);
        std::vector<std::int32_t> fix = {qseq[2], qseq[3], qseq[4]};
        eng.step_causal_batch(*st_qc, fix.data(), fix.size(), 0u);
        if (eng.batch_position(*st_qc, 0u) != 6u) q_causal_ok = false;
        for (std::size_t j = 0; j < fix.size(); ++j) {
            const std::size_t p = 3u + j;
            if (!std::equal(eng.batch_logits_i32(*st_qc, j), eng.batch_logits_i32(*st_qc, j) + vocab_n, qr_logits[p].begin())) q_causal_ok = false;
            if (!std::equal(eng.batch_hidden_final_q16_15(*st_qc, j), eng.batch_hidden_final_q16_15(*st_qc, j) + hdim, qr_hidden[p].begin())) q_causal_ok = false;
        }
        check(q_causal_ok, "QuaRot step_causal_batch + rewind_batch_lane bit-identical to step_batch");

        // 11d. End-to-end HLN7 QuaRot KV flag, batch/spec determinism & self-describing decode
        setenv("HDET2_BATCH", "1", 1);
        const auto qr_b1 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false, nullptr, true);
        setenv("HDET2_BATCH", "8", 1);
        setenv("HALO_SPEC_DECODE", "0", 1);
        const auto qr_b8_s0 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false, nullptr, true);
        setenv("HALO_SPEC_DECODE", "1", 1);
        const auto qr_b8_s1 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false, nullptr, true);
        unsetenv("HALO_SPEC_DECODE");
        setenv("HALO_QUAROT_KV", "1", 1);
        const auto qr_env = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
        unsetenv("HALO_QUAROT_KV");

        check((blob_b8[5] & halo::hdet1::kHln7FlagQuarotKv) == 0u, "HLN7 default encode leaves kHln7FlagQuarotKv cleared");
        check((qr_b8_s1[5] & halo::hdet1::kHln7FlagQuarotKv) != 0u, "HLN7 quarot_kv=true sets kHln7FlagQuarotKv");
        check(qr_b1 == qr_b8_s0 && qr_b8_s0 == qr_b8_s1 && qr_b8_s1 == qr_env,
              "HLN7 QuaRot encode bit-identical across BATCH=1/8, SPEC_DECODE=0/1, HALO_QUAROT_KV=1");
        check(halo::hdet1::hln7_decode_bytes(session, qr_b8_s1) == raw,
              "HLN7 QuaRot self-describing full decode byte-exact after unsetenv");
        check(halo::hdet1::hln7_decode_block(session, qr_b8_s1, 2) == expect_blk2,
              "HLN7 QuaRot O(1) decode_block exact");
        check(halo::hdet1::hln7_decode_byte_range(session, qr_b8_s1, 50, 45) ==
              std::vector<std::uint8_t>(raw.begin() + 50, raw.begin() + 95),
              "HLN7 QuaRot O(1) decode_byte_range exact");

        const auto qr_adapt = halo::hdet1::hln7_encode_bytes(session, raw, 64, true, nullptr, true);
        check(halo::hdet1::hln7_decode_bytes(session, qr_adapt) == raw,
              "HLN7 QuaRot + online_adapt decode byte-exact roundtrip");

        // 11e. Deterministic integer dp4a GPU backend parity vs CPU (when SM >= 7.5 GPU is available)
        if (halo::hdet1::intk::cuda_available()) {
            const bool prev_cuda = halo::hdet1::intk::cuda_enabled();
            halo::hdet1::intk::set_cuda_enabled(false);
            setenv("HDET2_BATCH", "8", 1);
            const auto cpu_v4 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
            const auto cpu_adapt = halo::hdet1::hln7_encode_bytes(session, raw, 64, true);
            const auto cpu_qr = halo::hdet1::hln7_encode_bytes(session, raw, 64, false, nullptr, true);
            halo::hdet1::intk::set_cuda_enabled(true);
            const auto gpu_v4_b1 = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
            setenv("HDET2_BATCH", "1", 1);
            const auto gpu_v4_single = halo::hdet1::hln7_encode_bytes(session, raw, 64, false);
            setenv("HDET2_BATCH", "8", 1);
            const auto gpu_adapt = halo::hdet1::hln7_encode_bytes(session, raw, 64, true);
            const auto gpu_qr = halo::hdet1::hln7_encode_bytes(session, raw, 64, false, nullptr, true);
            const auto gpu_dec = halo::hdet1::hln7_decode_bytes(session, cpu_v4);
            const auto gpu_dec_adapt = halo::hdet1::hln7_decode_bytes(session, cpu_adapt);
            const auto gpu_dec_qr = halo::hdet1::hln7_decode_bytes(session, cpu_qr);
            halo::hdet1::intk::set_cuda_enabled(prev_cuda);
            const std::string dev = halo::hdet1::intk::cuda_device_name();
            check(gpu_v4_b1 == cpu_v4 && gpu_v4_single == cpu_v4,
                  "CUDA dp4a (" + dev + ") HLN7 v4 encode 100% bit-identical to CPU (batch=1 and batch=8)");
            check(gpu_adapt == cpu_adapt,
                  "CUDA dp4a (" + dev + ") HLN7 v4+adapt encode 100% bit-identical to CPU");
            check(gpu_qr == cpu_qr,
                  "CUDA dp4a (" + dev + ") HLN7 v4+QuaRot encode 100% bit-identical to CPU");
            check(gpu_dec == raw && gpu_dec_adapt == raw && gpu_dec_qr == raw,
                  "CUDA dp4a (" + dev + ") decodes CPU-encoded HLN7 v4 / adapt / QuaRot byte-exactly");
        }

        if (argc == 2) {
            std::filesystem::create_directories(argv[1]);
            for (const auto& [name, data] : std::array<std::pair<const char*, const std::vector<std::uint8_t>*>, 3>{{
                     {"hln7_v4.bin", &blob_b8}, {"hln7_v4_adapt.bin", &blob_adapt}, {"hln7_v4_quarot.bin", &qr_b8_s1}}}) {
                std::ofstream out(std::filesystem::path(argv[1]) / name, std::ios::binary);
                out.write(reinterpret_cast<const char*>(data->data()), static_cast<std::streamsize>(data->size()));
                if (!out) throw std::runtime_error("cannot write HLN7 golden stream");
            }
        }
    }

    // 12. P5 Generalized HWT1 Geometry + Q4_0 + QK-Norm + Untied output.weight + GQA2 + Dynamic CORDIC RoPE
    {
        // Build a valid, self-contained synthetic HWT1 GGUF v3 file:
        //   dim=128, ffn=256, heads=4, kv_heads=2 (gqa_group=2), head_dim=64, layers=2, vocab=264,
        //   rope.freq_base=10000.0f (0x461c4000u), Q4_0 weights (including untied output.weight),
        //   F16 + F32 norms including per-head QK-Norm (attn_q_norm.weight, attn_k_norm.weight).
        const auto gguf_path = std::filesystem::temp_directory_path() /
                               ("halo_hwt1_q4_test_" + std::to_string(static_cast<unsigned long>(getpid())) + ".gguf");
        struct TempCleanup {
            std::filesystem::path p;
            ~TempCleanup() {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        } cleanup{gguf_path};

        std::vector<std::uint8_t> g;
        auto put_u8 = [&](std::uint8_t v) { g.push_back(v); };
        auto put_u16 = [&](std::uint16_t v) {
            g.push_back(static_cast<std::uint8_t>(v & 0xffu));
            g.push_back(static_cast<std::uint8_t>(v >> 8u));
        };
        auto put_u32 = [&](std::uint32_t v) {
            for (int i = 0; i < 4; ++i) g.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
        };
        auto put_u64 = [&](std::uint64_t v) {
            for (int i = 0; i < 8; ++i) g.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
        };
        auto put_str = [&](const std::string& s) {
            put_u64(s.size());
            g.insert(g.end(), s.begin(), s.end());
        };
        auto put_kv_str = [&](const std::string& k, const std::string& v) {
            put_str(k); put_u32(8u); put_str(v);
        };
        auto put_kv_u32 = [&](const std::string& k, std::uint32_t v) {
            put_str(k); put_u32(4u); put_u32(v);
        };
        auto put_kv_f32bits = [&](const std::string& k, std::uint32_t bits) {
            put_str(k); put_u32(6u); put_u32(bits);
        };
        auto put_kv_str_arr = [&](const std::string& k, const std::vector<std::string>& arr) {
            put_str(k); put_u32(9u); put_u32(8u); put_u64(arr.size());
            for (const auto& s : arr) put_str(s);
        };

        // GPT-2 byte-level vocabulary: id 0 = <|bos|>, ids 1..256 = 256 byte pieces, ids 257..263 = 7 merges
        std::array<bool, 256> direct{};
        for (int ch = 0x21; ch <= 0x7e; ++ch) direct[static_cast<std::size_t>(ch)] = true;
        for (int ch = 0xa1; ch <= 0xac; ++ch) direct[static_cast<std::size_t>(ch)] = true;
        for (int ch = 0xae; ch <= 0xff; ++ch) direct[static_cast<std::size_t>(ch)] = true;
        std::vector<std::string> byte_pieces(256);
        std::uint32_t extra = 0;
        for (std::uint32_t ch = 0; ch < 256; ++ch) {
            byte_pieces[ch] = direct[ch] ? utf8_cp(ch) : utf8_cp(256u + extra++);
        }
        std::vector<std::string> tokens;
        tokens.push_back("<|bos|>");
        for (const auto& bp : byte_pieces) tokens.push_back(bp);
        const std::vector<std::pair<std::string, std::string>> merge_pairs = {
            {"t", "h"}, {"th", "e"}, {"i", "n"}, {"a", "n"}, {"r", "e"}, {"o", "n"}, {"h", "a"},
        };
        std::vector<std::string> merges;
        for (const auto& [a, b] : merge_pairs) {
            tokens.push_back(a + b);
            merges.push_back(a + " " + b);
        }
        const std::uint32_t kSynDim = 256;
        const std::uint32_t kSynFfn = 512;
        const std::uint32_t kSynHeads = 4;
        const std::uint32_t kSynKvHeads = 2;
        const std::uint32_t kSynHeadDim = 64;
        const std::uint32_t kSynKvDim = kSynKvHeads * kSynHeadDim;
        const std::uint32_t kSynLayers = 2;
        const std::uint32_t kSynVocab = static_cast<std::uint32_t>(tokens.size());

        struct SynTensor {
            std::string name;
            std::vector<std::uint64_t> dims;
            std::uint32_t type;  // 0=F32, 1=F16, 2=Q4_0
            std::vector<std::uint8_t> data;
            std::uint64_t rel_offset = 0;
        };
        std::uint64_t rng = 0x48575431513430ULL;  // "HWT1Q40"
        auto next_u32 = [&]() -> std::uint32_t {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<std::uint32_t>(rng >> 32u);
        };
        auto make_q4_0 = [&](std::uint64_t cols, std::uint64_t rows) {
            const std::uint64_t blocks = (cols * rows) / 32u;
            std::vector<std::uint8_t> buf;
            buf.reserve(static_cast<std::size_t>(blocks * 18u));
            for (std::uint64_t b = 0; b < blocks; ++b) {
                // FP16 small positive scale ~0.03125..0.0625 (0x2800..0x2c00)
                const std::uint16_t sc = static_cast<std::uint16_t>(0x2800u + (next_u32() & 0x03ffu));
                buf.push_back(static_cast<std::uint8_t>(sc & 0xffu));
                buf.push_back(static_cast<std::uint8_t>(sc >> 8u));
                for (int j = 0; j < 16; ++j) {
                    const std::uint8_t lo = static_cast<std::uint8_t>(4u + (next_u32() % 9u));
                    const std::uint8_t hi = static_cast<std::uint8_t>(4u + (next_u32() % 9u));
                    buf.push_back(static_cast<std::uint8_t>((hi << 4u) | lo));
                }
            }
            return buf;
        };
        auto make_norm_f32 = [&](std::uint64_t n) {
            std::vector<std::uint8_t> buf;
            buf.reserve(static_cast<std::size_t>(n * 4u));
            for (std::uint64_t i = 0; i < n; ++i) {
                // ~1.0f in IEEE-754 bits: 0x3f800000 +/- tiny perturbation
                const std::uint32_t bits = 0x3f780000u + (next_u32() & 0x000fffffu);
                for (int b = 0; b < 4; ++b) buf.push_back(static_cast<std::uint8_t>((bits >> (8 * b)) & 0xffu));
            }
            return buf;
        };
        auto make_norm_f16 = [&](std::uint64_t n) {
            std::vector<std::uint8_t> buf;
            buf.reserve(static_cast<std::size_t>(n * 2u));
            for (std::uint64_t i = 0; i < n; ++i) {
                // ~1.0 in FP16: 0x3c00 +/- small
                const std::uint16_t bits = static_cast<std::uint16_t>(0x3b80u + (next_u32() & 0x00ffu));
                buf.push_back(static_cast<std::uint8_t>(bits & 0xffu));
                buf.push_back(static_cast<std::uint8_t>(bits >> 8u));
            }
            return buf;
        };

        std::vector<SynTensor> tensors;
        tensors.push_back({"token_embd.weight", {kSynDim, kSynVocab}, 2u, make_q4_0(kSynDim, kSynVocab)});
        tensors.push_back({"output.weight", {kSynDim, kSynVocab}, 2u, make_q4_0(kSynDim, kSynVocab)});
        tensors.push_back({"output_norm.weight", {kSynDim}, 0u, make_norm_f32(kSynDim)});
        for (std::uint32_t l = 0; l < kSynLayers; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            tensors.push_back({pfx + "attn_norm.weight", {kSynDim}, l == 0 ? 0u : 1u, l == 0 ? make_norm_f32(kSynDim) : make_norm_f16(kSynDim)});
            tensors.push_back({pfx + "attn_q_norm.weight", {kSynHeadDim}, 1u, make_norm_f16(kSynHeadDim)});
            tensors.push_back({pfx + "attn_k_norm.weight", {kSynHeadDim}, 0u, make_norm_f32(kSynHeadDim)});
            tensors.push_back({pfx + "ffn_norm.weight", {kSynDim}, 0u, make_norm_f32(kSynDim)});
            tensors.push_back({pfx + "attn_q.weight", {kSynDim, kSynDim}, 2u, make_q4_0(kSynDim, kSynDim)});
            tensors.push_back({pfx + "attn_k.weight", {kSynDim, kSynKvDim}, 2u, make_q4_0(kSynDim, kSynKvDim)});
            tensors.push_back({pfx + "attn_v.weight", {kSynDim, kSynKvDim}, 2u, make_q4_0(kSynDim, kSynKvDim)});
            tensors.push_back({pfx + "attn_output.weight", {kSynDim, kSynDim}, 2u, make_q4_0(kSynDim, kSynDim)});
            tensors.push_back({pfx + "ffn_gate.weight", {kSynDim, kSynFfn}, 2u, make_q4_0(kSynDim, kSynFfn)});
            tensors.push_back({pfx + "ffn_up.weight", {kSynDim, kSynFfn}, 2u, make_q4_0(kSynDim, kSynFfn)});
            tensors.push_back({pfx + "ffn_down.weight", {kSynFfn, kSynDim}, 2u, make_q4_0(kSynFfn, kSynDim)});
        }

        std::uint64_t rel = 0;
        for (auto& t : tensors) {
            t.rel_offset = rel;
            rel = (rel + t.data.size() + 31u) & ~std::uint64_t{31u};
        }

        // GGUF v3 header
        g.insert(g.end(), {'G', 'G', 'U', 'F'});
        put_u32(3u);
        put_u64(tensors.size());
        put_u64(15u);  // kv_count
        put_kv_str("general.architecture", "hwt1");
        put_kv_u32("general.alignment", 32u);
        put_kv_u32("hwt1.block_count", kSynLayers);
        put_kv_u32("hwt1.context_length", 1024u);
        put_kv_u32("hwt1.embedding_length", kSynDim);
        put_kv_u32("hwt1.feed_forward_length", kSynFfn);
        put_kv_u32("hwt1.attention.head_count", kSynHeads);
        put_kv_u32("hwt1.attention.head_count_kv", kSynKvHeads);
        put_kv_u32("hwt1.rope.dimension_count", kSynHeadDim);
        put_kv_f32bits("hwt1.rope.freq_base", 0x461c4000u);  // 10000.0f -> exercises dynamic CORDIC RoPE
        put_kv_f32bits("hwt1.attention.layer_norm_rms_epsilon", 0x3727c5acu);  // 1e-5f
        put_kv_str("tokenizer.ggml.model", "gpt2");
        put_kv_str_arr("tokenizer.ggml.tokens", tokens);
        put_kv_str_arr("tokenizer.ggml.merges", merges);
        put_kv_u32("tokenizer.ggml.bos_token_id", 0u);
        for (const auto& t : tensors) {
            put_str(t.name);
            put_u32(static_cast<std::uint32_t>(t.dims.size()));
            for (auto d : t.dims) put_u64(d);
            put_u32(t.type);
            put_u64(t.rel_offset);
        }
        while ((g.size() % 32u) != 0u) put_u8(0u);
        const std::size_t data_base = g.size();
        for (const auto& t : tensors) {
            while (g.size() < data_base + t.rel_offset) put_u8(0u);
            g.insert(g.end(), t.data.begin(), t.data.end());
        }
        {
            std::ofstream out(gguf_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
            if (!out) throw std::runtime_error("cannot write synthetic HWT1 GGUF");
        }
        (void)put_u16;

        halo::hdet1::DetSession syn;
        syn.load(gguf_path.string());
        const auto& seng = syn.standalone_engine();
        check(syn.hidden_dim() == kSynDim && seng.num_layers() == kSynLayers &&
                  seng.num_heads() == kSynHeads && seng.num_kv_heads() == kSynKvHeads &&
                  seng.has_qk_norm() && seng.has_untied_lm_head() && syn.vocab_n() == kSynVocab,
              "HWT1 Q4_0 + QK-Norm + untied output.weight + GQA2 geometry loaded");

        // Verify step() == step_batch() == step_causal_batch() bit-identical on HWT1 Q4_0 (standard KV)
        std::vector<std::int32_t> syn_seq = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
        syn.reset_v3();
        std::vector<std::vector<std::int32_t>> sref_logits(syn_seq.size() + 1u);
        sref_logits[0].assign(syn.logits_i32(), syn.logits_i32() + kSynVocab);
        for (std::size_t i = 0; i < syn_seq.size(); ++i) {
            const auto* lg = syn.step(syn_seq[i]);
            sref_logits[i + 1u].assign(lg, lg + kSynVocab);
        }
        auto sst = seng.make_batch_state(2u, 64u, false);
        seng.clear_batch(*sst, 2u);
        std::vector<std::int32_t> syn_chunk = {0};
        syn_chunk.insert(syn_chunk.end(), syn_seq.begin(), syn_seq.end());
        seng.step_causal_batch(*sst, syn_chunk.data(), syn_chunk.size(), 0u);
        bool hwt_causal_ok = (seng.batch_position(*sst, 0u) == syn_chunk.size());
        for (std::size_t j = 0; j < syn_chunk.size(); ++j) {
            if (!std::equal(seng.batch_logits_i32(*sst, j), seng.batch_logits_i32(*sst, j) + kSynVocab, sref_logits[j].begin())) {
                hwt_causal_ok = false;
            }
        }
        check(hwt_causal_ok, "HWT1 Q4_0 + QK-Norm + GQA2 + CORDIC RoPE causal batch bit-identical to sequential step()");

        // Verify QuaRot int16 KV-cache step_batch == step_causal_batch + rewind on GQA2
        auto sq_ref = seng.make_batch_state(1u, 64u, true);
        seng.reset_batch(*sq_ref, 1u);
        std::vector<std::vector<std::int32_t>> sq_logits(syn_seq.size() + 1u);
        sq_logits[0].assign(seng.batch_logits_i32(*sq_ref, 0u), seng.batch_logits_i32(*sq_ref, 0u) + kSynVocab);
        for (std::size_t i = 0; i < syn_seq.size(); ++i) {
            seng.step_batch(*sq_ref, &syn_seq[i], 1u);
            sq_logits[i + 1u].assign(seng.batch_logits_i32(*sq_ref, 0u), seng.batch_logits_i32(*sq_ref, 0u) + kSynVocab);
        }
        auto sq_c = seng.make_batch_state(1u, 64u, true);
        seng.clear_batch(*sq_c, 1u);
        seng.step_causal_batch(*sq_c, syn_chunk.data(), syn_chunk.size(), 0u);
        bool hwt_qr_ok = true;
        for (std::size_t j = 0; j < syn_chunk.size(); ++j) {
            if (!std::equal(seng.batch_logits_i32(*sq_c, j), seng.batch_logits_i32(*sq_c, j) + kSynVocab, sq_logits[j].begin())) {
                hwt_qr_ok = false;
            }
        }
        seng.rewind_batch_lane(*sq_c, 0u, 4u);
        std::vector<std::int32_t> sfix = {syn_seq[3], syn_seq[4], syn_seq[5]};
        seng.step_causal_batch(*sq_c, sfix.data(), sfix.size(), 0u);
        for (std::size_t j = 0; j < sfix.size(); ++j) {
            if (!std::equal(seng.batch_logits_i32(*sq_c, j), seng.batch_logits_i32(*sq_c, j) + kSynVocab, sq_logits[4u + j].begin())) {
                hwt_qr_ok = false;
            }
        }
        check(hwt_qr_ok, "HWT1 Q4_0 + QK-Norm + GQA2 QuaRot int16 KV causal + rewind bit-identical to step_batch()");

        // Full HLN7 encode/decode/seek/online_adapt/quarot roundtrip on HWT1 Q4_0
        const std::string syn_text =
            "The quick brown fox jumps over the lazy dog in halo HWT1 Q4_0 QK-Norm! "
            "The quick brown fox jumps over the lazy dog in halo HWT1 Q4_0 QK-Norm!\n";
        const std::vector<std::uint8_t> syn_raw(syn_text.begin(), syn_text.end());
        setenv("HDET2_BATCH", "1", 1);
        const auto hwt_b1 = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, true, nullptr, true);
        setenv("HDET2_BATCH", "4", 1);
        const auto hwt_b4 = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, true, nullptr, true);
        unsetenv("HDET2_BATCH");
        check(hwt_b1 == hwt_b4, "HWT1 Q4_0 HLN7 adapt+QuaRot encode bit-identical BATCH=1 vs BATCH=4");
        check(halo::hdet1::hln7_decode_bytes(syn, hwt_b4) == syn_raw,
              "HWT1 Q4_0 HLN7 adapt+QuaRot full decode byte-exact");
        check(halo::hdet1::hln7_decode_byte_range(syn, hwt_b4, 15, 40) ==
                  std::vector<std::uint8_t>(syn_raw.begin() + 15, syn_raw.begin() + 55),
              "HWT1 Q4_0 HLN7 adapt+QuaRot O(1) byte-range decode exact");

        if (halo::hdet1::intk::cuda_available()) {
            const bool prev_cuda = halo::hdet1::intk::cuda_enabled();
            halo::hdet1::intk::set_cuda_enabled(true);
            setenv("HDET2_BATCH", "4", 1);
            const auto hwt_gpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, true, nullptr, true);
            const auto hwt_gpu_dec = halo::hdet1::hln7_decode_bytes(syn, hwt_b4);
            // Also verify VRAM-resident GPU path (quarot_kv=false) on QK-Norm + CORDIC RoPE + GQA2
            halo::hdet1::intk::set_cuda_enabled(false);
            const auto hwt_std_cpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, true, nullptr, false);
            const auto hwt_v4_cpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, false, nullptr, false);
            const auto hwt_v4qr_cpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, false, nullptr, true);
            halo::hdet1::intk::set_cuda_enabled(true);
            const auto hwt_std_gpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, true, nullptr, false);
            const auto hwt_std_dec = halo::hdet1::hln7_decode_bytes(syn, hwt_std_cpu);
            const auto hwt_v4_gpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, false, nullptr, false);
            const auto hwt_v4_dec = halo::hdet1::hln7_decode_bytes(syn, hwt_v4_cpu);
            const auto hwt_v4qr_gpu = halo::hdet1::hln7_encode_bytes(syn, syn_raw, 32, false, nullptr, true);
            const auto hwt_v4qr_dec = halo::hdet1::hln7_decode_bytes(syn, hwt_v4qr_cpu);
            unsetenv("HDET2_BATCH");
            halo::hdet1::intk::set_cuda_enabled(prev_cuda);
            check(hwt_gpu == hwt_b4 && hwt_gpu_dec == syn_raw,
                  "CUDA VRAM-resident QuaRot int16 KV (HWT1 Q4_0 + QK-Norm + GQA2 + adapt) 100% bit-identical to CPU");
            check(hwt_std_gpu == hwt_std_cpu && hwt_std_dec == syn_raw,
                  "CUDA VRAM-resident HWT1 Q4_0 + QK-Norm + GQA2 + CORDIC RoPE 100% bit-identical to CPU");
            check(hwt_v4_gpu == hwt_v4_cpu && hwt_v4_dec == syn_raw,
                  "CUDA GPU-resident v4 softmax+coding (non-adapt, standard KV) 100% bit-identical to CPU");
            check(hwt_v4qr_gpu == hwt_v4qr_cpu && hwt_v4qr_dec == syn_raw,
                  "CUDA GPU-resident v4 softmax+coding + QuaRot int16 KV 100% bit-identical to CPU");
        }

        // 12b. Synthetic Qwen3 head_dim=128 + q_dim=2*dim + NeoX RoPE + QK-Norm + Q4_0 parity (CPU vs VRAM-resident CUDA)
        {
            const auto q3_path = std::filesystem::temp_directory_path() /
                                 ("halo_qwen3_hd128_test_" + std::to_string(static_cast<unsigned long>(getpid())) + ".gguf");
            struct Q3Cleanup {
                std::filesystem::path p;
                ~Q3Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
            } q3_cleanup{q3_path};

            const std::uint32_t qDim = 128;
            const std::uint32_t qFfn = 256;
            const std::uint32_t qHeads = 2;
            const std::uint32_t qKvHeads = 1;
            const std::uint32_t qHeadDim = 128;
            const std::uint32_t qQDim = qHeads * qHeadDim;  // 256 == 2 * qDim (Qwen3-0.6B geometry!)
            const std::uint32_t qKvDim = qKvHeads * qHeadDim;
            const std::uint32_t qLayers = 2;

            auto make_norm_f32_wide = [&](std::uint32_t n) {
                // Exercises Q19.12 high-dynamic-range norm weights (> 8.0, up to 96.0) as seen in Qwen3.
                std::vector<std::uint8_t> buf(static_cast<std::size_t>(n) * 4u, 0);
                static constexpr std::uint32_t kBits[4] = {0x3f800000u, 0x41c00000u, 0x42c00000u, 0x41200000u};  // 1.0, 24.0, 96.0, 10.0
                for (std::uint32_t i = 0; i < n; ++i) {
                    const std::uint32_t bits = kBits[i & 3u];
                    buf[i * 4u + 0u] = static_cast<std::uint8_t>(bits & 0xffu);
                    buf[i * 4u + 1u] = static_cast<std::uint8_t>((bits >> 8u) & 0xffu);
                    buf[i * 4u + 2u] = static_cast<std::uint8_t>((bits >> 16u) & 0xffu);
                    buf[i * 4u + 3u] = static_cast<std::uint8_t>((bits >> 24u) & 0xffu);
                }
                return buf;
            };
            std::vector<SynTensor> q3t;
            q3t.push_back({"token_embd.weight", {qDim, kSynVocab}, 2u, make_q4_0(qDim, kSynVocab)});
            q3t.push_back({"output_norm.weight", {qDim}, 0u, make_norm_f32_wide(qDim)});
            for (std::uint32_t l = 0; l < qLayers; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                q3t.push_back({pfx + "attn_norm.weight", {qDim}, 0u, make_norm_f32(qDim)});
                q3t.push_back({pfx + "attn_q_norm.weight", {qHeadDim}, 0u, make_norm_f32(qHeadDim)});
                q3t.push_back({pfx + "attn_k_norm.weight", {qHeadDim}, 0u, make_norm_f32_wide(qHeadDim)});
                q3t.push_back({pfx + "ffn_norm.weight", {qDim}, 0u, make_norm_f32_wide(qDim)});
                q3t.push_back({pfx + "attn_q.weight", {qDim, qQDim}, 2u, make_q4_0(qDim, qQDim)});
                q3t.push_back({pfx + "attn_k.weight", {qDim, qKvDim}, 2u, make_q4_0(qDim, qKvDim)});
                q3t.push_back({pfx + "attn_v.weight", {qDim, qKvDim}, 2u, make_q4_0(qDim, qKvDim)});
                q3t.push_back({pfx + "attn_output.weight", {qQDim, qDim}, 2u, make_q4_0(qQDim, qDim)});
                q3t.push_back({pfx + "ffn_gate.weight", {qDim, qFfn}, 2u, make_q4_0(qDim, qFfn)});
                q3t.push_back({pfx + "ffn_up.weight", {qDim, qFfn}, 2u, make_q4_0(qDim, qFfn)});
                q3t.push_back({pfx + "ffn_down.weight", {qFfn, qDim}, 2u, make_q4_0(qFfn, qDim)});
            }
            std::uint64_t qrel = 0;
            for (auto& t : q3t) {
                t.rel_offset = qrel;
                qrel = (qrel + t.data.size() + 31u) & ~std::uint64_t{31u};
            }
            g.clear();
            g.insert(g.end(), {'G', 'G', 'U', 'F'});
            put_u32(3u);
            put_u64(q3t.size());
            put_u64(15u);
            put_kv_str("general.architecture", "qwen3");
            put_kv_u32("general.alignment", 32u);
            put_kv_u32("qwen3.block_count", qLayers);
            put_kv_u32("qwen3.context_length", 1024u);
            put_kv_u32("qwen3.embedding_length", qDim);
            put_kv_u32("qwen3.feed_forward_length", qFfn);
            put_kv_u32("qwen3.attention.head_count", qHeads);
            put_kv_u32("qwen3.attention.head_count_kv", qKvHeads);
            put_kv_u32("qwen3.attention.key_length", qHeadDim);
            put_kv_f32bits("qwen3.rope.freq_base", 0x49742400u);  // 1000000.0f
            put_kv_f32bits("qwen3.attention.layer_norm_rms_epsilon", 0x3727c5acu);
            put_kv_str("tokenizer.ggml.model", "gpt2");
            put_kv_str_arr("tokenizer.ggml.tokens", tokens);
            put_kv_str_arr("tokenizer.ggml.merges", merges);
            put_kv_u32("tokenizer.ggml.eos_token_id", 0u);
            for (const auto& t : q3t) {
                put_str(t.name);
                put_u32(static_cast<std::uint32_t>(t.dims.size()));
                for (auto d : t.dims) put_u64(d);
                put_u32(t.type);
                put_u64(t.rel_offset);
            }
            while ((g.size() % 32u) != 0u) put_u8(0u);
            const std::size_t qbase = g.size();
            for (const auto& t : q3t) {
                while (g.size() < qbase + t.rel_offset) put_u8(0u);
                g.insert(g.end(), t.data.begin(), t.data.end());
            }
            {
                std::ofstream out(q3_path, std::ios::binary);
                out.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
                if (!out) throw std::runtime_error("cannot write synthetic Qwen3 GGUF");
            }

            halo::hdet1::DetSession q3;
            q3.load(q3_path.string());
            const auto& qeng = q3.standalone_engine();
            check(qeng.head_dim() == 128u && qeng.hidden_dim() == qDim && qeng.num_heads() == qHeads &&
                      qeng.num_kv_heads() == qKvHeads && qeng.has_qk_norm(),
                  "Qwen3 head_dim=128 + q_dim=2*dim + NeoX RoPE + QK-Norm geometry loaded");
            const bool prev_cuda = halo::hdet1::intk::cuda_enabled();
            if (halo::hdet1::intk::cuda_available()) halo::hdet1::intk::set_cuda_enabled(false);
            setenv("HDET2_BATCH", "4", 1);
            const auto q3_cpu = halo::hdet1::hln7_encode_bytes(q3, syn_raw, 32, false, nullptr, false);
            check(halo::hdet1::hln7_decode_bytes(q3, q3_cpu) == syn_raw,
                  "Qwen3 head_dim=128 HLN7 CPU decode byte-exact");
            if (halo::hdet1::intk::cuda_available()) {
                halo::hdet1::intk::set_cuda_enabled(true);
                const auto q3_gpu = halo::hdet1::hln7_encode_bytes(q3, syn_raw, 32, false, nullptr, false);
                const auto q3_gpu_dec = halo::hdet1::hln7_decode_bytes(q3, q3_cpu);
                halo::hdet1::intk::set_cuda_enabled(prev_cuda);
                check(q3_gpu == q3_cpu && q3_gpu_dec == syn_raw,
                      "CUDA VRAM-resident Qwen3 head_dim=128 + q_dim=2*dim + NeoX RoPE + QK-Norm 100% bit-identical to CPU");
            }
            unsetenv("HDET2_BATCH");
        }

        // 12c. Synthetic mixed Q4_0 + Q4_1 + Q6_K GGUF (mirrors SmolLM2-1.7B-Q4_0 layout):
        // verifies zero-float Q4_1/Q6_K decoding, native Q4_0 PTX dp4a packing, accurate
        // estimated_cuda_weight_bytes(), and CPU == CUDA bit-identical HLN7 (std + QuaRot).
        {
            const auto mix_path = std::filesystem::temp_directory_path() /
                                  ("halo_mixed_q4_q6k_test_" + std::to_string(static_cast<unsigned long>(getpid())) + ".gguf");
            struct MixCleanup {
                std::filesystem::path p;
                ~MixCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
            } mix_cleanup{mix_path};

            const std::uint32_t mDim = 256;
            const std::uint32_t mFfn = 256;
            const std::uint32_t mHeads = 4;
            const std::uint32_t mKvHeads = 2;
            const std::uint32_t mHeadDim = 64;
            const std::uint32_t mKvDim = mKvHeads * mHeadDim;
            const std::uint32_t mLayers = 2;

            auto make_q4_1 = [&](std::uint64_t cols, std::uint64_t rows) {
                const std::uint64_t blocks = (cols / 32u) * rows;
                std::vector<std::uint8_t> buf;
                buf.reserve(static_cast<std::size_t>(blocks * 20u));
                for (std::uint64_t b = 0; b < blocks; ++b) {
                    const std::uint16_t d_bits = 0x2600u;  // small positive fp16 scale
                    const std::uint16_t m_bits = 0xa800u;  // small negative fp16 min
                    buf.push_back(static_cast<std::uint8_t>(d_bits & 0xffu));
                    buf.push_back(static_cast<std::uint8_t>(d_bits >> 8u));
                    buf.push_back(static_cast<std::uint8_t>(m_bits & 0xffu));
                    buf.push_back(static_cast<std::uint8_t>(m_bits >> 8u));
                    for (int i = 0; i < 16; ++i) {
                        const std::uint8_t lo = static_cast<std::uint8_t>(next_u32() & 0x0fu);
                        const std::uint8_t hi = static_cast<std::uint8_t>(next_u32() & 0x0fu);
                        buf.push_back(static_cast<std::uint8_t>((hi << 4u) | lo));
                    }
                }
                return buf;
            };
            auto make_q6_k = [&](std::uint64_t cols, std::uint64_t rows) {
                const std::uint64_t sblocks = (cols / 256u) * rows;
                std::vector<std::uint8_t> buf;
                buf.reserve(static_cast<std::size_t>(sblocks * 210u));
                for (std::uint64_t sb = 0; sb < sblocks; ++sb) {
                    for (int i = 0; i < 128; ++i) buf.push_back(static_cast<std::uint8_t>(next_u32() & 0xffu));
                    for (int i = 0; i < 64; ++i) buf.push_back(static_cast<std::uint8_t>(next_u32() & 0xffu));
                    for (int i = 0; i < 16; ++i) {
                        const std::int8_t sc = static_cast<std::int8_t>(static_cast<int>(next_u32() % 17u) - 8);
                        buf.push_back(static_cast<std::uint8_t>(sc));
                    }
                    const std::uint16_t d_bits = 0x2000u;  // small positive fp16 superblock scale
                    buf.push_back(static_cast<std::uint8_t>(d_bits & 0xffu));
                    buf.push_back(static_cast<std::uint8_t>(d_bits >> 8u));
                }
                return buf;
            };

            std::vector<SynTensor> mt;
            mt.push_back({"token_embd.weight", {mDim, kSynVocab}, 14u, make_q6_k(mDim, kSynVocab)});
            mt.push_back({"output_norm.weight", {mDim}, 0u, make_norm_f32(mDim)});
            for (std::uint32_t l = 0; l < mLayers; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                mt.push_back({pfx + "attn_norm.weight", {mDim}, 0u, make_norm_f32(mDim)});
                mt.push_back({pfx + "ffn_norm.weight", {mDim}, 0u, make_norm_f32(mDim)});
                mt.push_back({pfx + "attn_q.weight", {mDim, mDim}, 2u, make_q4_0(mDim, mDim)});
                mt.push_back({pfx + "attn_k.weight", {mDim, mKvDim}, 2u, make_q4_0(mDim, mKvDim)});
                mt.push_back({pfx + "attn_v.weight", {mDim, mKvDim}, 3u, make_q4_1(mDim, mKvDim)});
                mt.push_back({pfx + "attn_output.weight", {mDim, mDim}, 2u, make_q4_0(mDim, mDim)});
                mt.push_back({pfx + "ffn_gate.weight", {mDim, mFfn}, 2u, make_q4_0(mDim, mFfn)});
                mt.push_back({pfx + "ffn_up.weight", {mDim, mFfn}, 2u, make_q4_0(mDim, mFfn)});
                mt.push_back({pfx + "ffn_down.weight", {mFfn, mDim}, 2u, make_q4_0(mFfn, mDim)});
            }
            std::uint64_t mrel = 0;
            for (auto& t : mt) {
                t.rel_offset = mrel;
                mrel = (mrel + t.data.size() + 31u) & ~std::uint64_t{31u};
            }
            g.clear();
            g.insert(g.end(), {'G', 'G', 'U', 'F'});
            put_u32(3u);
            put_u64(mt.size());
            put_u64(15u);
            put_kv_str("general.architecture", "llama");
            put_kv_u32("general.alignment", 32u);
            put_kv_u32("llama.block_count", mLayers);
            put_kv_u32("llama.context_length", 1024u);
            put_kv_u32("llama.embedding_length", mDim);
            put_kv_u32("llama.feed_forward_length", mFfn);
            put_kv_u32("llama.attention.head_count", mHeads);
            put_kv_u32("llama.attention.head_count_kv", mKvHeads);
            put_kv_u32("llama.rope.dimension_count", mHeadDim);
            put_kv_f32bits("llama.rope.freq_base", 0x461c4000u);
            put_kv_f32bits("llama.attention.layer_norm_rms_epsilon", 0x3727c5acu);
            put_kv_str("tokenizer.ggml.model", "gpt2");
            put_kv_str_arr("tokenizer.ggml.tokens", tokens);
            put_kv_str_arr("tokenizer.ggml.merges", merges);
            put_kv_u32("tokenizer.ggml.bos_token_id", 0u);
            for (const auto& t : mt) {
                put_str(t.name);
                put_u32(static_cast<std::uint32_t>(t.dims.size()));
                for (auto d : t.dims) put_u64(d);
                put_u32(t.type);
                put_u64(t.rel_offset);
            }
            while ((g.size() % 32u) != 0u) put_u8(0u);
            const std::size_t mbase = g.size();
            for (const auto& t : mt) {
                while (g.size() < mbase + t.rel_offset) put_u8(0u);
                g.insert(g.end(), t.data.begin(), t.data.end());
            }
            {
                std::ofstream out(mix_path, std::ios::binary);
                out.write(reinterpret_cast<const char*>(g.data()), static_cast<std::streamsize>(g.size()));
                if (!out) throw std::runtime_error("cannot write synthetic mixed Q4_0/Q4_1/Q6_K GGUF");
            }

            halo::hdet1::DetSession mix;
            mix.load(mix_path.string());
            const auto& meng = mix.standalone_engine();
            // Q4_0 layers use 20 B/block (4-bit packed) while Q6_K/Q4_1 use 36 B/block (Q8_0),
            // so estimated_cuda_weight_bytes() must be strictly smaller than full Q8_0 sizing.
            const std::uint64_t q8_all_bytes =
                (static_cast<std::uint64_t>(kSynVocab) * mDim +
                 static_cast<std::uint64_t>(mLayers) * (2u * mDim * mDim + 2u * mDim * mKvDim + 3u * mDim * mFfn)) /
                32u * 36u;
            const std::uint64_t est_bytes = meng.estimated_cuda_weight_bytes();
            check(est_bytes > 0u && est_bytes < q8_all_bytes,
                  "Mixed Q4_0+Q4_1+Q6_K GGUF loaded and estimated_cuda_weight_bytes() accounts for 4-bit Q4_0 packing");

            const bool prev_cuda = halo::hdet1::intk::cuda_enabled();
            if (halo::hdet1::intk::cuda_available()) halo::hdet1::intk::set_cuda_enabled(false);
            setenv("HDET2_BATCH", "4", 1);
            const auto mix_std_cpu = halo::hdet1::hln7_encode_bytes(mix, syn_raw, 32, false, nullptr, false);
            const auto mix_qr_cpu = halo::hdet1::hln7_encode_bytes(mix, syn_raw, 32, false, nullptr, true);
            check(halo::hdet1::hln7_decode_bytes(mix, mix_std_cpu) == syn_raw &&
                      halo::hdet1::hln7_decode_bytes(mix, mix_qr_cpu) == syn_raw,
                  "Mixed Q4_0+Q4_1+Q6_K HLN7 CPU std+QuaRot decode byte-exact");
            if (halo::hdet1::intk::cuda_available()) {
                halo::hdet1::intk::set_cuda_enabled(true);
                const auto mix_std_gpu = halo::hdet1::hln7_encode_bytes(mix, syn_raw, 32, false, nullptr, false);
                const auto mix_std_dec = halo::hdet1::hln7_decode_bytes(mix, mix_std_cpu);
                const auto mix_qr_gpu = halo::hdet1::hln7_encode_bytes(mix, syn_raw, 32, false, nullptr, true);
                const auto mix_qr_dec = halo::hdet1::hln7_decode_bytes(mix, mix_qr_cpu);
                halo::hdet1::intk::set_cuda_enabled(prev_cuda);
                check(mix_std_gpu == mix_std_cpu && mix_std_dec == syn_raw &&
                          mix_qr_gpu == mix_qr_cpu && mix_qr_dec == syn_raw,
                      "CUDA native Q4_0 PTX dp4a + zero-float Q4_1 + Q6_K (std+QuaRot) 100% bit-identical to CPU");
            }
            unsetenv("HDET2_BATCH");
        }

        if (argc == 2) {
            std::ofstream out(std::filesystem::path(argv[1]) / "hln7_v4_hwt1_q4.bin", std::ios::binary);
            out.write(reinterpret_cast<const char*>(hwt_b4.data()), static_cast<std::streamsize>(hwt_b4.size()));
            if (!out) throw std::runtime_error("cannot write HWT1 golden stream");
        }
    }

    return failures == 0 ? 0 : 1;
}
