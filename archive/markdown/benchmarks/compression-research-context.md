# HALO Compression Research: Cross-Block Context + Coder Precision

Date: 2026-07-06
Status: PROVEN, byte-exact, wired into the real container.
Focus: real compression innovation (no MCP / agent-workflow scope).

## Headline

Two codec-level changes, both proven byte-exact on enwik8 with SmolLM2-135M:

```text
enwik8_100k (25,902 tokens), SmolLM2-135M, RTX 4000
config                         bytes      b/B      vs current default
block=1024 (CURRENT DEFAULT)   12,135     0.9708   —
block=4096                      11,546     0.9237   −4.8%
block=8192 (=ctx, no evict)     11,382     0.9106   −6.2%
block=8192 + rANS prec 28bit    11,343     0.9074   −6.5%   ← shipped
xz -9e                          33,016     2.6413   (HALO 2.91× smaller)
```

Combined: **0.9708 → 0.9074 b/B, a 6.5% size cut**, deterministic, byte-exact,
and it now flows end-to-end through the real `.halo` container
(`pack --codec llm-ac --ctx 8192` → `unpack` byte-exact → `verify ok:true`).

## The core finding: context length is monotonic

The native LLM-AC coder (`native/halo_llama_roundtrip.cpp`) reset the model's KV
cache every `BLOCK=1024` tokens (`reset_block()` → feed BOS, context drops to 1).
At every block boundary the model predicted from ~1 token of context. That
thrown-away context is pure compression loss.

Controlled A/B on a 25k slice (7,214 tokens, fits in ctx=8192 so NO eviction —
isolating the context effect):

```text
block=1024:  1.0115 b/B
block=2048:  0.968   −4.3%
block=4096:  0.9546  −5.6%
sliding      0.9322  −7.8%   (full 7,214-token context; byte-exact)
```

**Monotonic: more context = smaller payload.** No model change, no compute
increase (same forward-pass count), just stop wiping the KV.

## What ships (and why it scales)

The eviction-free path: `--block` now defaults to `--ctx`. Each chunk gets the
full context-window length of conditioning, then resets between chunks. This is:

- **Scalable** — works on any input size (chunks, not a single ctx).
- **Deterministic** — ctx is the only knob, and it is already stored in archive
  metadata, so encode and decode stay in lockstep automatically.
- **Byte-exact** — verified on 25k, 100k, and through the container.

This replaces the old `BLOCK=1024` default. On 100k it delivers −6.2%.
The `--sliding`/eviction path is kept behind a flag but is NOT the default (see
negative result below).

## Second lever: rANS precision

`quantize_into()` builds a frequency table at `TOT_BITS=22` (TOT = 2^22 ≈ 4.19M)
with a mandatory `+1` floor per symbol (so any token is decodable). For a vocab
of ~49k (SmolLM2), the floor reserves `49152/4.19M ≈ 1.2%` of probability mass
for near-impossible tokens, inflating every real symbol's code length.

Raising `TOT_BITS` 22 → 28 (TOT = 2^28 ≈ 268M) cuts reserved mass to ~0.018%:

```text
block=8192, TOT_BITS=22:  0.9106 b/B
block=8192, TOT_BITS=28:  0.9074 b/B   −0.35% additional
```

Small for a small vocab; **scales with vocab size** — for Qwen2.5-class models
(vocab ≈ 151k) the floor cost at 22 bits is `151k/4.19M ≈ 3.6%`, so the
precision win there will be materially larger. Strict improvement, kept as the
new default.

## Negative result: naive KV eviction HURTS

To use sliding context on inputs larger than ctx, I implemented KV eviction
(`llama_memory_seq_rm` oldest chunk + `llama_memory_seq_add` to shift positions
down). On the full 100k (25,902 tokens > ctx 8192):

```text
sliding + eviction, ctx=8192:  1.0342 b/B   WORSE than baseline (0.9708)
```

Why: shifting KV down renumbers RoPE absolute positions, so recent tokens are
presented to the model as if near the sequence start. The content is right but
the positional encoding is wrong → degraded predictions after every eviction.
This is the classic sliding-window-position problem.

**Conclusion: do NOT naively evict.** Eviction-free chunked full-context (the
shipped default) is both simpler and better. A correct sliding-at-scale path
would need position-preserving eviction (e.g., YaRN context extension to fit the
whole input, or a RoPE-relative attention scheme) — open research, not done here.

## End-to-end container proof

```text
halo_cli pack /dir out.halo --codec llm-ac --model SmolLM2.gguf --device cuda --ctx 8192
  → llm payload 2,902 B (0.9287 b/B on 25k prose, matches standalone)
halo_cli unpack out.halo /out   → byte-exact
halo_cli verify out.halo        → ok: true
```

The win reaches real `.halo` archives because the container's llm-ac path
(`encode_llm_payload`/`decode_llm_payload` in `halo_archive_cli.cpp`) shells out
to the `halo_llama_roundtrip` binary, which now defaults `--block` to `--ctx`.

Note: on a 1-file archive the container overhead (header + index + metadata)
dominates the payload (6,781 B archive vs 2,902 B payload). That is the separate
B2/B4 container-overhead problem; this work shrinks the *payload*, and overhead
amortizes on real multi-file corpora.

## Next research directions (ranked by expected leverage)

1. **Larger / better model.** Biggest lever by far. SmolLM2-135M → 0.9074 b/B;
   the earlier Qwen2.5-0.5B run hit 0.879 on the same 100k. Published results
   (Delétang et al., "Language Modeling Is Compression", 2024) reach ~0.7 on
   enwik8 with ~70B models. Each model-size step compounds with the context win
   here (bigger models use long context better). A 1–3B model at ctx 8192 is the
   obvious next experiment — needs the model file present.
2. **YaRN context extension** to fit whole inputs in ctx (no eviction), testing
   how far the monotonic-context curve extends past 8192.
3. **kNN-LM augmentation** (Kraft et al. 2019): interpolate the neural
   distribution with a retrieved distribution from a datastore. ~25% perplexity
   reductions reported; genuinely novel for an archive format, but needs a
   shared deterministic datastore on both sides.
4. **Domain fine-tuning** of the reference model on enwik/code → lower PPL →
   smaller. Changes the pinned model hash.

## Repro

```bash
g++ -std=c++20 -O3 native/halo_llama_roundtrip.cpp \
  -I…/llama.cpp-cuda-src/include -I…/ggml/include \
  -L…/llama.cpp-cuda-build/bin -Wl,-rpath,…/bin \
  -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -fopenmp -ldl -pthread \
  -o build/halo_llama_roundtrip

./build/halo_llama_roundtrip encode -m SmolLM2.gguf -i enwik8_100k \
  -o out.hln -ngl 99 --ctx 8192            # block defaults to ctx → 0.9074 b/B
./build/halo_llama_roundtrip decode -m SmolLM2.gguf -i out.hln -o out -ngl 99 --ctx 8192
cmp enwik8_100k out   # byte-exact
```
