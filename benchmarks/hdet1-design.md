# HDET1: Deterministic Integer Inference Profile for HALO Neural Coding

Status: Level 0 SHIPPED 2026-07-08 (pinned-build determinism, real llama.cpp
forward pass + integer Q16.15 logits/2^18 tables on the HALO side; see
benchmarks/hdet1-verdict.md). Level 1 — the standalone zero-float transformer
reference this doc specifies — is NOT IMPLEMENTED yet; the op specs below
remain the normative target for it. Portability tax measured at Level 0:
+28.8% (B2) / +38.4% (enwik8-20k) vs the float HLN5 path, still 1.7-2.3x
smaller than xz -9e.
Motivation: the founding spec demands decode "bit-exact across hardware —
integer-only inference spec defined at the op level, like JPEG defined the
DCT". Today HLN decode is only empirically deterministic on one build/GPU
(`benchmarks/hln5-retrieval-codec.md` probe). HDET1 makes the neural coder a
*format*, not a binary.

## Normative model (v0)

SmolLM2-135M (llama-style: RMSNorm, RoPE, GQA attention, SiLU MLP), weights
from a GGUF **Q8_0** file. Model identity = sha256 of the GGUF file, stored in
the existing header model-hash field alongside `det_spec: "HDET1"`.
(Local file is Q4_K_M; obtain or requantize to Q8_0 once, offline is fine —
the resulting file's hash is the pin. If requantizing, record the exact
command; determinism of the *pin* is what matters, not of the requantize.)

## Reference-decoder doctrine (normative)

1. One portable, single-threaded, C++17 CPU implementation is THE spec.
   No floats in any decode-critical computation. No `float`/`double` types in
   the inference translation unit(s); enforce by grep + a build with
   `-ffast-math` producing identical golden vectors (float code would be
   perturbed; integer code cannot be).
2. Every reduction has a defined order (sequential ascending index).
   Optimized implementations (SIMD/GPU, later) MUST reproduce reference bits;
   they are never the definition.
3. All rounding: round-half-even unless stated. All shifts on signed values:
   arithmetic, on values already guaranteed non-negative where UB could
   occur — no UB anywhere (agents: run the golden suite under UBSan once).
4. Saturation: activations clamp to their format range; clamping is part of
   the spec, not an error.

## Number formats

- Weights: Q8_0 blocks — int8[32] + fp16 scale. Scale converted at load to
  Q8.24 int32 by EXACT bit expansion (fp16 values are dyadic rationals;
  out-of-range saturates). Loader output is part of the spec.
- Residual stream / hidden state: int32 Q16.15 (range ±65536,
  granularity 2^-15). This is the only format carried across residual adds.
- Post-RMSNorm activations (attention and FFN), QKV, RoPE, KV cache,
  attention context, gate/up projections, SiLU input/output, FFN
  activations, and the lm_head input: int32 Q16.15. (2026-07-09 REVISION:
  these were int16 Q3.12. Measured on the pinned model at BOS, post-ffn_norm
  activations reach 32.0 (layer 29 dim 507), |k| reaches 17.9 (layer 11) and
  |v| reaches 10.9 over the 192-step Gate B protocol — all beyond ±8. An
  intermediate int16 Q5.10 attention format fixed the range clipping but its
  2^-10 LSB noise still flipped near-tie top-1 steps relative to an exact
  fp32-over-Q8_0 reference; int32 Q16.15 KV/attention closed the last gap
  (192/192 top-1 match vs that reference). The KV cache memory cost doubles
  to 4 bytes/entry; accepted on measurement.)
- Norm weights: int16 Q3.12 (measured max |weight| = 3.34 on the pin).
- Accumulators: sequential per-32-block dot products use int32 for
  int8×int16 products, int64 for scale application and row sums, and
  `__int128` where int32 activations make int64 insufficient (Q8_0×Q16.15
  matmul blocks, attention score dots, attention weighted sums, RMSNorm
  mean squares).
- Logits: int32 Q16.15.

## Op specifications (what IntKernels must freeze)

- MatMul Q8_0×Q3.12: sequential k-order accumulate per Q8_0 block; scale
  application is `round_even(acc * scale_q8_24, 24)` for Q3.12 output or
  `round_even(acc * scale_q8_24, 21)` for Q16.15 residual output. The
  decode path's workhorse is MatMul Q8_0×Q16.15 → Q16.15: per-block
  `__int128` accumulate, `round_even(acc * scale_q8_24, 24)`, int64 row sum,
  saturate to Q16.15. Q8_0 row dequantization to residual Q16.15 uses
  `round_even(q * scale_q8_24, 9)`.
- RMSNorm Q3.12: mean of squares in int64; inverse-rms in Q2.30; output Q3.12.
- RMSNorm Q16.15→Q16.15 (all three norm sites: attention, FFN, output):
  mean-square accumulation uses `__int128` because `576 * int32^2` exceeds
  int64. The mean is Q32.30, epsilon Q6.24 is shifted left by 6, integer
  sqrt yields rms Q16.15, inverse-rms is Q2.30, and the normalized value is
  scaled by the Q3.12 weight with `round_even(·, 12)` and saturated to
  Q16.15. (The Q16.15→Q3.12 variant — final shift 15 — remains specified
  for tools.)
- Residual add: int32 Q16.15 saturating add.
- RoPE: precomputed int16 Q1.14 sin/cos tables for all (position, dim) pairs
  used at ctx<=4096. Table shape is `4096 x 32` entries, indexed as
  `pos * 32 + dim_pair`, for `angle = pos * 100000^(-2i/64)` from the pinned
  SmolLM2 Q8_0 GGUF metadata. Rotation on Q16.15 pairs:
  `round_even(x0*cos - x1*sin, 14)` / `round_even(x0*sin + x1*cos, 14)`,
  saturated to Q16.15. Committed byte
  hashes: `rope_sin_q1_14_ctx4096.bin`
  `c1c31bde15b34a16d989cf7ef819c90627dbd9e370a3d8712b5deba62be19026`;
  `rope_cos_q1_14_ctx4096.bin`
  `2290b60015fbbe073848b38c2afbb8ffb8bebf4ba871516a2a8a6fa3899601c7`.
- SiLU Q3.12: 4096-entry int16 lookup on Q3.12 input with linear interpolation
  between table cells of 16 Q3.12 LSB (2^-8); table bytes are committed.
- SiLU Q16.15: 4096-entry int32 Q4.27 table (`silu_q4_27.bin`, sha256
  `b8bf154ffa8d69bb8db17d3612494c77a435f0824578da95fd5eb4f57fe6e0d2`) over
  the same x grid ([-8, 8) in 1/256 steps). `x >= 8<<15` returns identity
  (seam error at 8.0 is <0.0027), `x <= -(8<<15)` returns
  `round_even(table.front(), 12)`. Interior: `base=floor_div_pow2(x,7)`,
  `rem=x-(base<<7)`, `interp = lo + round_even((hi-lo)*rem, 7)` in Q4.27,
  result `round_even(interp, 12)` saturated to Q16.15. The last cell's right
  endpoint is the identity value `8<<27`.
- SwiGLU elementwise: `act = sat_q16_15(round_even(int64(silu(gate)) * up, 15))`.
- Attention (all Q16.15): score = `round_even_128(sum_i q_i*k_i, 18)`
  (Q16.15×Q16.15 dot folded to a Q3.12-scale score; `__int128` accumulate,
  saturate int32). Softmax weights: `fine = (max_score - score) * 94548`
  (94548 = round(log2(e)*2^16)); `idx = fine >> 23` indexes the committed
  4096-entry Q0.30 exp2 table (1/256 log2 steps; the 23-bit shift folds in
  1/sqrt(head_dim) = 1/8); the 23 fractional bits linearly interpolate
  between adjacent entries: `w = w0 - round_even((w0-w1)*frac, 23)`;
  `idx >= 4095` clamps to the last entry; zero weights are floored to 1.
  Context: per output dim, `(sum_t w_t*v_t + wsum/2) / wsum` with `__int128`
  accumulation and truncating division → Q16.15.
- Output projection and lm_head (tied embeddings): MatMul Q8_0×Q16.15 →
  int32 Q16.15 logits.
- Output head → rANS frequencies (NO softmax): given int32 logits,
  1) subtract max (deterministic argmax: lowest index wins ties),
  2) exp via committed integer exp2 table on Q16.15 (logits scaled by
     log2(e) as a fixed Q1.30 constant),
  3) frequencies = exp values right-normalized to sum EXACTLY 2^18 by
     largest-remainder method with lowest-index tie-break; every token gets
     min frequency 1. (SPEC FIX 2026-07-08: was 2^14, which is infeasible —
     vocab 49,152 x min-1 already exceeds 16,384, flattening the table to
     near-uniform and EXPANDING text. Precision MUST exceed log2(vocab)
     with headroom; 2^18 leaves 212,992 mass units above the floor.)
  The 2^18 table feeds the shared parameterized rANS coder (precision 18).

## Blob format

`HLN6` = HLN1 block structure (raw_size, token_count, rANS payload) but
probability tables sourced from HDET1 reference inference. Header adds
u8 det_spec_version. Tokenizer: byte-level BPE tables extracted from the GGUF
at load; tokenization must be deterministic (existing tokenize_exact path).

## Conformance suite (the actual spec artifact)

`tests/hdet1-golden/`:
- G1: 16 fixed prompts (committed) → sha256 of full logits stream per token
  for first 64 tokens each.
- G2: one 4 KiB text block → HLN6 blob bytes sha256 (encode determinism).
- G3: blob from G2 → decoded bytes identical (decode correctness).
Pass = identical hashes across {gcc, clang} × {-O0, -O2, -O3 -ffast-math} on
x86-64, single thread. (aarch64 if a toolchain/qemu is present; report if not.)

## Acceptance / measurements

1. Golden suite passes the compiler×flags matrix; zero float tokens in
   inference TUs (grep + -ffast-math invariance).
2. HLN6 roundtrip byte-exact on pinned B2 slice (14,231 B) and an enwik8
   20 KiB slice (pinned file offset 0..20480).
3. Ratio cost of int8+integer inference vs the float HLN5 path measured:
   report HLN6 bytes vs HLN5-λ0-equivalent bytes on the same slices
   (expect worse; quantify — this is the price of portability).
4. Throughput reported honestly (expect slow; single-thread CPU reference).
   NOT a pass/fail axis in v0.
5. Verdict: `benchmarks/hdet1-verdict.{md,json}` house style.

## Non-goals (v0)

- No GPU/SIMD fast path, no batch lanes, no ctx eviction, no prefix mode
  (reset-block HLN1 semantics only), no models other than the pinned one,
  no container wiring (bench tool only) — container gets `llm-ac-det` only
  after the conformance suite is green.
