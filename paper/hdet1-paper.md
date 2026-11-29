# HDET1: A Bit-Exact Integer LLM Profile for Neural Lossless Compression

*Specifying language-model arithmetic coding as a reproducible archive format.*

Draft. Date: 2026-07-09. Authors: TBD.

**Status of claims.** Every experimental number in this paper is reproduced from committed
repository artifacts (paths in Appendix A). Claims are scoped exactly to what those artifacts
show. Properties not yet established — cross-hardware portability and behavior at larger model
scale — are identified as limitations.

## Abstract

We present HDET1, a fixed-point integer inference profile that turns a large language model (LLM)
arithmetic coder into a reproducible lossless-compression format rather than a platform-specific
binary. Language-model arithmetic coding can be an effective text compressor, but the decoder
must reproduce the encoder's next-token probability model exactly: a single ULP (unit in the last
place) can move a cumulative-frequency boundary and corrupt the
remainder of the archive. HDET1 removes floating point from the decode-critical computation entirely.

HDET1 specifies a real pretrained LLaMA-architecture model (SmolLM2-135M-Instruct, Q8_0 weights
in llama.cpp's GGUF container format, sha256-pinned) with fixed-point formats at every site,
committed lookup tables for rotary position embeddings (RoPE), exp2 softmax, and the Sigmoid
Linear Unit (SiLU), round-half-even rounding, explicit saturation, and defined reduction order.
The engine feeds an arithmetic coder through largest-remainder frequency tables that sum exactly
to 2^18. Its archives decode byte-identically across gcc `-O0`, `-O2`, `-O3 -ffast-math`, and an
UndefinedBehaviorSanitizer (UBSan) build; invariance under `-ffast-math` is direct evidence that
floating-point arithmetic is not load-bearing on the verified path.

The main systems finding is that massive activations make naive fixed-point residual quantization
fail even when each kernel is locally correct. On the pinned model, residual dimension 507 reaches
≈40 after layer 0, ≈789 by layer 2, and ≈25,900 from layer 11 onward; an int16 Q3.12 residual
(range ±8) leaves up to 525 of 576 dimensions out of range in the back half of the stack. Per-site
integer widths must therefore be chosen by measurement and validated by composed-model behavior,
not by static per-operation scaling analysis alone.

HDET1 couples bit-exactness with prediction-quality and compression-quality gates. Gate B obtains
184/192 = 95.833% top-1 agreement with float llama.cpp and 192/192 against an exact
fp32-over-Q8_0 reference. Gate C compresses a pinned 4096-byte block to 467 bytes, versus 468 bytes
for the float llama.cpp-backed baseline and 1233 bytes for an earlier, deterministic but
incorrect integer engine. The integer engine therefore matches the float baseline's compression
to within one byte while preserving bit-exact hashes across all verified builds; the AVX-512 VNNI
(Vector Neural Network Instructions) implementation with a persistent thread pool reaches
56.2 encode / 49.1 decode tokens/s with the same hashes.

## 1. Introduction: the one-ULP decode-corruption problem

Language-model arithmetic coding compresses a token stream by encoding each token under the
predictive distribution of a language model. The construction is classical — predictive modeling
plus arithmetic coding (Rissanen & Langdon, 1979) — and its neural variants are among the strongest
known general text compressors: NNCP (Bellard, 2019; 2021), ts_zip (Bellard, 2023), LLMZip
(Valmeekam et al., 2023), DeepZip/DZip (Goyal et al., 2018; 2019), LMCompress (Li et al., 2025),
and the systematic study "Language Modeling Is Compression" (Delétang et al., 2023).

The archive setting imposes a stricter requirement than ordinary predictive accuracy: the decoder
must reconstruct the encoder's token-frequency table exactly at every step. If a single frequency
boundary differs, the decoded token can change, the model context changes with it, and subsequent
symbols are decoded under a different conditional distribution. The failure is therefore
self-amplifying rather than a small reconstruction error.

Floating-point language-model inference makes this exactness requirement difficult to express as a
portable format. IEEE-754 arithmetic is deterministic per operation, but a compiled model's
operation sequence is not stable across compilers, optimization levels, math-library versions,
SIMD widths, or accumulation orders. A single ULP of divergence anywhere in the forward pass can
move a cumulative-frequency boundary. In practice, existing neural compressors rely on specific
binaries, model versions, hardware, or side information; the executable environment, not an
operation-level specification, becomes the archive definition.

This paper asks whether LLM arithmetic coding can be specified as an archive format rather than a
pinned executable. We answer constructively within a stated scope: HDET1 is a zero-float integer
forward pass for a pretrained 135M-parameter LLaMA-architecture model, with fixed-point formats,
lookup-table bytes, rounding, saturation, and reduction order specified at the operation level.
The resulting coder is verified byte-identically across four gcc build configurations, including
`-O3 -ffast-math`.

Contributions:

1. **A deterministic integer inference profile** (Section 3): fixed-point formats per site,
   committed sha256-pinned tables, round-half-even arithmetic, explicit saturation, defined
   reduction order, and exact 2^18-total frequency tables for a pretrained LLaMA-style model.
2. **A width-selection study for exact neural coding** (Section 4): massive activations make
   sub-int32 fixed-point residual streams insufficient on this model. We report measured ranges,
   attribution methodology, and a rejection of an int16 Q5.10 KV-cache compromise
   (182/192 top-1 versus 192/192 for int32).
3. **A verification protocol for deterministic neural codecs** (Section 5): bit-identical build
   hashes are paired with prediction-quality and compression-quality gates, so a deterministic
   implementation that computes the unintended model is rejected.
4. **End-to-end evidence within the stated scope** (Section 6): 467 B versus 468 B on the pinned
   4096-byte block (11.40% of raw), byte-identical decode across gcc
   `-O0`/`-O2`/`-O3 -ffast-math`/UBSan builds, and measured throughput/cost trade-offs.

We are explicit about scope. Verification so far covers one model pin (135M parameters), one
architecture family, x86-64, and one compiler family (gcc 13.3.0); throughput is 56.2 encode /
49.1 decode tokens/s with AVX-512 VNNI plus a persistent thread pool; and the integer coder pays
a measured compression tax of 29–38% against the *float* path of the same system on longer slices
(Section 6.4). HDET1 is developed as the deterministic neural coding profile of HALO; a real
`llm-ac-det` `.halo` archive of pinned `enwik8_100k` is 16,463 B versus `xz -9e` at 33,016 B
(2.0055× smaller), byte-exact, with `det_spec_version=2` (Figure 1; details in Section 6.4).

![Figure 1: HALO against classical compressors on the pinned benchmarks. Left: complete-archive size on the 3.2 MB docs corpus. Middle: enwik8_100k, where the deterministic neural profile is 2.0055× smaller than the best classical stream. Right: roundtrip wall-clock (pack + 10 Mbps transfer + unpack) on the docs corpus. All HALO archives unpack byte-exactly.](figures/fig1-hero.svg)

## 2. Threat model for determinism

We want the following guarantee: given the committed model file (identified by sha256), the
committed tables, and the HDET1 specification, *any* conforming decoder reproduces the encoder's
frequency tables bit-exactly at every step. The adversary is not malicious; it is the ordinary
variability of computing environments:

- **Compilers and optimization levels.** Different compilers, and the same compiler at different
  `-O` levels, reassociate, vectorize, fuse (FMA), and constant-fold floating-point expressions
  differently. Each choice is locally IEEE-legal or flag-sanctioned, and each can change results
  by ULPs.
- **Fast-math.** `-ffast-math` licenses reassociation and reciprocal approximations that change
  float results outright. We turn this threat into an instrument: if a build with
  `-O3 -ffast-math` produces bit-identical golden hashes, no floating-point computation can be
  load-bearing on that path. Integer arithmetic is untouched by fast-math; float arithmetic is
  not.
- **Hardware.** x87 80-bit intermediates versus SSE, FMA contraction differences, SIMD lane
  widths, and GPU reduction scheduling all reorder accumulations. Recent work shows even
  same-binary GPU inference is nondeterministic at the serving level because kernel reduction
  behavior depends on batch size (Thinking Machines Lab, 2025; Yuan et al., 2025).
- **Math libraries.** `expf`, `tanhf`, and friends are correctly rounded nowhere in practice;
  libm results differ across versions and vendors. Any transcendental on the decode path imports
  the host libm into the format definition.
- **Undefined behavior.** Signed overflow, out-of-bounds reads, and shift UB can be *stable* on
  one build and different on another. A determinism spec that harbors UB is deterministic only by
  accident. (Section 4.3 shows this is not hypothetical: development exposed an out-of-bounds
  table read that a narrow code path masked.)

Design consequences: the reference decoder is one portable single-threaded C++17 implementation
with **no `float`/`double` in any decode-critical translation unit** (enforced by grep audit and
by the fast-math invariance test); every reduction has a defined sequential ascending-index
order; all rounding is round-half-even unless stated; saturation is part of the spec, not an
error; all nonlinearities are committed integer lookup tables; and the golden suite must pass
under UBSan. Optimized implementations (SIMD, GPU) are permitted only if they reproduce the
reference bits; they are never the definition.

Two residual threats are outside the present evidence and stated as such: we have only
verified x86-64 gcc cells (clang and aarch64 toolchains were unavailable on the test host and are
reported, not silently counted), and `__int128` arithmetic — used in several accumulators — must
be provided correctly by the toolchain on 32-bit targets. Section 7 treats both as deferred
community-reproduction work with a committed one-script harness.

## 3. HDET1 design

HDET1 is organized as a pinned inference specification rather than an implementation recipe.
Section 3.1 fixes the model identity; Section 3.2 assigns fixed-point formats to each tensor site;
Section 3.3 defines the decode-critical operators in execution order; and Section 3.4 explains
how committed lookup tables become part of the format. This structure separates motivation
(where exact reproducibility is required), design (the integer profile), and technical advantage
(byte-identical conformance across compiler settings).

### 3.1 Normative model

The pinned model is SmolLM2-135M-Instruct in Q8_0 GGUF form, sha256 `5a139571…` (full hashes in
Appendix A). Architecture (from GGUF metadata): 30 layers, hidden dim 576, 9 attention heads
with 3 key-value (KV) heads (grouped-query attention, GQA), `head_dim` 64, feed-forward network
(FFN) dim 1536, vocabulary 49,152, tied `lm_head`, RMSNorm, RoPE base `100000`, SiLU MLP. Model
identity *is* the sha256 of the GGUF file; it is stored in the archive header alongside
`det_spec_version`. Q8_0 stores weights as blocks of 32 int8 values with one fp16 scale per block
(llama.cpp/ggml convention).

### 3.2 Number formats (per site)

All formats below are normative; Qm.n denotes a signed fixed-point value with n fractional bits
and a nominal range of ±2^m, held in the container type shown. Where m + n + 1 exceeds the
container width, the container's saturation bound — not ±2^m — is the effective range.

| Site | Format | Container | Notes |
|---|---|---|---|
| Weights | Q8_0 blocks | int8[32] + fp16 scale | scale expanded at load to int32 Q8.24 by exact bit expansion (fp16 values are dyadic rationals; out-of-range saturates); loader output is part of the spec |
| Residual stream / hidden state | Q16.15 | int32 | range ±65536, granularity 2^-15; the only format carried across residual adds |
| Post-RMSNorm activations, Q/K/V, RoPE I/O, KV cache, attention context, gate/up, SiLU I/O, FFN activations, `lm_head` input | Q16.15 | int32 | widened from int16 Q3.12 by measurement (Section 4) |
| Norm weights | Q3.12 | int16 | measured max weight magnitude 3.34 on the pin |
| RoPE sin/cos tables | Q1.14 | int16 | committed 4096×32 tables |
| Softmax exp2 table | Q0.30 | int32 | committed 4096-entry table |
| SiLU table | Q4.27 | int32 | committed 4096-entry table |
| Logits | Q16.15 | int32 | |
| Accumulators | — | int32 / int64 / `__int128` | int32 for int8×int16 products, int64 for scale application and row sums, `__int128` where int32 activations make int64 insufficient (Q8_0×Q16.15 matmul blocks, attention score dots, attention weighted sums, RMSNorm mean squares) |

### 3.3 Op specifications

**MatMul Q8_0×Q16.15 → Q16.15**: sequential k-order accumulation
per 32-element Q8_0 block with `__int128` accumulate; scale application is
`round_even(acc * scale_q8_24, 24)`; int64 row sum; saturate to Q16.15. Q8_0 row dequantization
to residual Q16.15 is `round_even(q * scale_q8_24, 9)`.

**RMSNorm Q16.15 → Q16.15** (all three norm sites: attention, FFN, output): mean-square
accumulation in `__int128` (576 · int32² exceeds int64); mean is Q32.30; epsilon Q6.24 shifted
left by 6; integer square root yields rms in Q16.15; inverse-rms in Q2.30; the normalized value
is scaled by the Q3.12 norm weight with `round_even(·, 12)` and saturated to Q16.15.

**Residual add**: int32 Q16.15 saturating add.

**RoPE**: precomputed int16 Q1.14 sin/cos tables for all (position, dim-pair) combinations at
ctx ≤ 4096 — shape 4096×32, indexed `pos * 32 + dim_pair`, for
`angle = pos * 100000^(−2i/64)` from the pinned GGUF metadata. Rotation on Q16.15 pairs:
`round_even(x0*cos − x1*sin, 14)` / `round_even(x0*sin + x1*cos, 14)`, saturated to Q16.15.
Committed table hashes: `rope_sin_q1_14_ctx4096.bin` `c1c31bde…`;
`rope_cos_q1_14_ctx4096.bin` `2290b600…` (full hashes in Appendix A).

**Attention** (all Q16.15): score = `round_even_128(Σᵢ qᵢ·kᵢ, 18)` — a Q16.15×Q16.15 dot folded
to a Q3.12-scale score, `__int128` accumulate, saturated to int32. Softmax weights avoid any
transcendental: `fine = (max_score − score) * 94548`, where 94548 = round(log2(e)·2^16);
`idx = fine >> 23` indexes the committed 4096-entry Q0.30 exp2 table (1/256 log2 steps; the
23-bit shift folds in 1/√head_dim = 1/8); the 23 fractional bits linearly interpolate adjacent
entries: `w = w0 − round_even((w0−w1)*frac, 23)`; `idx ≥ 4095` clamps to the last entry; zero
weights are floored to 1. Context is a per-output-dim exact weighted average
`(Σₜ wₜ·vₜ + wsum/2) / wsum` with `__int128` accumulation and truncating division → Q16.15.

**SiLU Q16.15**: 4096-entry int32 Q4.27 table (`silu_q4_27.bin`, sha256 `b8bf154f…`,
Appendix A) over x ∈ [−8, 8) in 1/256
steps. `x ≥ 8·2^15` returns identity (seam error at 8.0 is < 0.0027); `x ≤ −8·2^15` returns
the first table entry via `round_even(·, 12)`. Interior: `base = floor_div_pow2(x, 7)`,
`rem = x − (base<<7)`, `interp = lo + round_even((hi−lo)*rem, 7)` in Q4.27, result
`round_even(interp, 12)` saturated to Q16.15. The last cell's right endpoint is the identity
value `8·2^27`.

**SwiGLU elementwise**: `act = sat_q16_15(round_even(int64(silu(gate)) * up, 15))`.

**Output head → coder frequencies (no float softmax anywhere)**: given int32 Q16.15 logits,
(1) subtract max, with deterministic argmax (lowest index wins ties); (2) exponentiate via the
committed integer exp2 table, logits scaled by log2(e) as a fixed Q1.30 constant;
(3) renormalize to sum *exactly* 2^18 by the largest-remainder method with lowest-index
tie-break, minimum frequency 1 per token. The 2^18 precision is itself a measured spec fix: the
original 2^14 total is infeasible because vocab 49,152 × min-frequency 1 already exceeds 16,384,
flattening the table to near-uniform and *expanding* text; precision must exceed log2(vocab) with
headroom, and 2^18 leaves 212,992 mass units above the floor. The table feeds an arithmetic
coder, implemented as a parameterized range asymmetric-numeral-system (rANS) coder at precision 18.

**Tokenizer**: standalone byte-level byte-pair encoding (BPE) with tables extracted from the
GGUF at load. Verified token-identical with `llama_tokenize` on 16 committed prompts, the
committed 4096-byte test block (G2, Section 5.4), and 100 kB
of enwik8 (18/18 texts matched).

**Blob format**: HLN6 (HALO's neural blob format) — block structure (raw_size, token_count,
coded payload) with probability tables sourced from HDET1 reference inference; header carries
`det_spec_version` (currently 2; decoders accept 1 or 2, and a preserved version-1 blob decodes
byte-exactly, Sections 5.5 and 6.3).

### 3.4 Committed lookup tables

Table *generators* may use floating point offline; the checked-in bytes are the spec. Every table
ships as a `.bin` with a sha256 sidecar, and conformance is defined over those bytes, not over any
procedure for regenerating them. This is analogous to JPEG quantization tables: the stored numbers
are normative; their generator is not.

## 4. Fixed-point width selection under massive activations

The original design assigned int16 Q3.12 (range ±8, granularity 2^-12) to the residual stream
and all activation sites, following the intuition that a 135M model's activations would fit in a
compact residual format. End-to-end evaluation falsified that assumption and identified the
paper's main empirical design constraint.

### 4.1 Local kernel correctness does not imply end-to-end fidelity

The first complete integer engine produced a beginning-of-sequence (BOS) step top-1 token of 30065, while llama.cpp
produced 28; 0 of 3 test prompts agreed; and per-layer saturation counters climbed monotonically
through the stack — [7, 28, 82, 203, 211, 232, 243, 194, 240, 203, 230, 227, 284, 311, 340, 532,
439, 465, 476, 503, 568, 488, 617, 759, 683, 792, 896, 993, 910, 881] clamps per layer over 30
layers. Static per-operator scaling analysis did not reveal the issue: every kernel, tested in
isolation against a float reference, passed its local check (e.g., RoPE rotation gated at
0.147 Q3.12 LSB RMS on random vectors; embedding path max error 1 LSB). The composed forward pass
remained divergent.

### 4.2 Root cause: a channel that grows three orders of magnitude

An fp32 probe of per-layer max|hidden| localized the cause (Figure 2). Residual dimension 507 is a
massive-activation channel: ≈40 after layer 0, ≈789 by layer 2, and ≈25,900 from layer 11 onward.
In the back half of the stack, 447–525 of 576 residual dimensions exceed the Q3.12 range
(|x| ≥ 8.0). The climbing saturation counts were this clipping, faithfully reported by the
saturation telemetry — not a scaling bug. This is precisely the phenomenon characterized by
Sun et al. (2024): a handful of fixed channels carrying values orders of magnitude above the
median, acting as indispensable bias terms tied to attention-sink behavior (Xiao et al., 2023).
Our contribution here is the fixed-point corollary: **massive activations set a hard floor on
residual-stream word width.** A format whose dynamic range is chosen for median-scale activations
corrupts the model state. On this model, values near 25,900 with useful fractional content force
int32; Q16.15 (range ±65536) is the natural choice. No per-tensor rescaling within int16 can absorb
a within-tensor dynamic range of ≈10^5 without losing the small activations that carry most of the
information.

Widening the residual stream (residual adds, RMSNorm input, attention-output and FFN-down
projections) to int32 Q16.15 fixed the presentation: BOS top-1 became 198. This is a near-tie
with llama.cpp's 28: the logit gap is inside llama.cpp's own Q8_0 activation-quantization noise
(measured L∞ ≈ 0.22; development log, Appendix A), and an exact fp32-over-Q8_0 reference also
produces 198. 64-step agreement rose to 164/192 = 85.4%.

![Figure 2: Per-layer max|hidden| from the fp32 probe (log scale) against the Q3.12 and Q16.15 ranges. Dimension 507 plateaus near 25,900 from layer 11 — more than three orders of magnitude beyond the original ±8 format.](figures/fig1-monster.svg)

### 4.3 Remaining failures identify per-site width requirements

85.4% is not parity. The remaining gap decomposed — via per-layer, per-tensor L∞ A/B comparison
against the exact fp32-over-Q8_0 forward, attributing each divergence to the *first* clipping
tensor — into four concrete, individually measured causes:

1. **FFN activation clipping.** Measured max|gate| = 50.49, max|up| = 78.50, and
   max|act| = 3157.13 against a Q3.12 range of 8. An earlier *widen the FFN* experiment degraded
   BOS (top-1 35507): the wide path amplified a still-clipped post-`ffn_norm` input
   (act error 1420, ffn error 8600 at layer 28) that the narrow path's ±8 clamp had masked.
   Widening downstream of a clip amplifies the clip.
2. **SiLU table out-of-bounds read.** For x ∈ [7.996, 8.0) the wide SiLU variant indexed entry
   4096 of a 4096-entry table — undefined behavior that happened to be stable on the development
   build. The narrow variant guarded it; the wide one did not. This is why the conformance suite
   runs under UBSan: a determinism spec cannot contain UB and remain a spec.
3. **Post-`ffn_norm` clipping at layers 28/29.** Float values 14.06 and 31.96 (dim 507) against a
   Q3.12 output range of 8.
4. **Attention and final-norm ranges.** Measured max|k| = 17.9 (layer 11, BOS), |q| = 12.2,
   |v| = 10.9 over the full 192-step protocol — all beyond ±8; and the final output-norm output
   reaches 23.5 (dim 199 at BOS), clipping the `lm_head` input.

### 4.4 Choosing widths by measurement: the rejected Q5.10 experiment

The KV-cache width was decided by experiment rather than assumption. An int16 Q5.10 attention/KV
format (range ±32) fixes all the measured range violations above and costs half the memory of
int32. It scored **182/192** on the top-1 protocol: the range was fine, but Q5.10's 2^-10 LSB
quantization noise still flipped near-tie top-1 steps relative to the exact fp32-over-Q8_0
reference. int32 Q16.15 KV closed the gap completely (192/192 against that reference) and was
accepted, at a measured cost of ≈189 MB of KV cache at ctx 4096 (4 bytes/entry). The
generalizable design rule: in a system whose acceptance test is *exact* symbol agreement, format
precision is set by tie-breaking behavior at the argmax, not merely by range coverage.

### 4.5 Final state

With all sites at the widths of Section 3.2, per-layer saturation counts are identically zero
across all 30 layers (Figure 3), and the engine matches the exact fp32-over-Q8_0 reference
192/192 on top-1. The BOS logit gap for the 198-vs-28 near-tie matches the float reference to ≈10^-3 (0.0561
integer vs 0.0551 float) — the integer engine reproduces not just the winner but the margin.

![Figure 3: Per-layer saturation counters across the three engine states: the broken Q3.12 residual (peak 993 at layer 27), the residual-only Q16.15 widening (residue peak 168 at layer 29), and the final full-wide engine (identically zero).](figures/fig2-saturation.svg)

## 5. Verification protocol and gates

### 5.1 Determinism alone is insufficient

A decoder that returns uniform probabilities is perfectly deterministic. So is one that returns
the right distribution 85% of the time. Bit-identical golden hashes across builds prove only
self-consistency — they do not show that the decoder is computing the intended model. Development
demonstrated the failure mode: the broken 85.4% engine was already fully deterministic and would
have passed every hash-matrix cell. Determinism claims therefore need two independent guards.

### 5.2 Gate B: prediction quality

The 8 disagreements are explained by comparing against an exact fp32-over-Q8_0 float forward that
dequantizes Q8_0 exactly and computes in fp32. That reference agrees with llama.cpp on exactly the
same 184/192 steps, while the integer engine matches the exact reference **192/192**. Every
remaining llama.cpp disagreement (including three per-prompt BOS near-ties at reference gap 0.095)
is attributable to llama.cpp's activation-quantization noise against the exact-Q8_0 computation
(documented L∞ ≈ 0.22), not to integer error. On this protocol, the integer engine is closer to
the exact Q8_0 computation than the float runtime it replaces.

### 5.3 Gate C: compression ratio, the model-quality gate

Protocol: compress the committed 4096-byte G2 text block; require byte-exact roundtrip and match
against a golden blob hash. Result: **467 bytes (ratio 0.114013671875, 11.40% of raw, 1876
tokens)**, roundtrip byte-exact, blob sha256 `f44ed2c5…` (full hash in Appendix A).

Why this gate is hard to satisfy without the intended model: compressed size is, to within coder
overhead, the cross-entropy of the data under the decoder's actual probability model. The float
llama.cpp-backed Level 0 baseline — the project's earlier float path, run on the Q4_K_M pin
(Appendix A) — produced 468 bytes on the same block; the deterministic integer engine produces
467 (−1 byte, −0.21%). The intermediate 85.4% engine — deterministic and passing every hash cell
— produced **1233 bytes** on the same block. A 2.6× increase is a large signal. Any degradation of
the probability model shows up directly and monotonically in Gate C, which makes this gate hard to
satisfy without computing the intended model.

### 5.4 Conformance matrix

The golden suite defines three artifacts: G1 (16 committed prompts → sha256 over the full logits
stream for 64 tokens each), G2 (4096-byte block → HLN6 blob sha256; encode determinism), and G3
(G2 blob → decoded bytes; decode correctness). Results on the available cells (gcc 13.3.0,
x86-64):

| compiler | flags | G1 | G2 | G3 | result |
|---|---|---|---|---|---|
| gcc | `-O0` | `f37a840c…` | `f44ed2c5…` | `da957baa…` | PASS |
| gcc | `-O2` | `f37a840c…` | `f44ed2c5…` | `da957baa…` | PASS |
| gcc | `-O3 -ffast-math` | `f37a840c…` | `f44ed2c5…` | `da957baa…` | PASS |
| gcc | `-O0` + UBSan | `f37a840c…` | `f44ed2c5…` | `da957baa…` | PASS |

(Full hashes in Appendix A.) All cells byte-identical; `fast_math_invariance = true`. The
fast-math cell is decisive: `-ffast-math` perturbs any load-bearing float computation, so
invariance under it is positive evidence — not just absence of observed divergence — that the
decode path is float-free. Two audits back this up: a grep audit finds no `float`/`double` tokens
in the decode-critical translation units, and a link audit (`ldd`) of the decode binary shows
only `libcrypto`, `libstdc++`, `libgcc_s`, `libc`, `libm` — no llama.cpp, no ggml. (`libm` is
linked by the toolchain as a matter of course; the grep and fast-math audits establish that no
decode-critical computation calls into it with floats.)

clang and aarch64 toolchains were not available on the test host; those cells are reported as
unavailable rather than silently counted (Section 7, item 1).

### 5.5 Compatibility gate

The engine swap is also gated on format stability: a preserved HLN6 version-1 blob (sha256
`33c27ea1…`, produced by the earlier llama.cpp-backed Level 0 path) decodes byte-exactly to the
4096-byte G2 block under the new codec-versioned decoder (`det_spec_version` 2 accepting
version-1 headers). The version field decouples archive readability from a particular engine.

## 6. Results

All numbers in this section are recorded in `benchmarks/hdet1-verdict.md` and
`build/hdet1-matrix/matrix.json` (2026-07-09) and cross-referenced in Appendix A. The subsections
map directly to the paper's claims: prediction quality, compression quality, determinism and
compatibility, and the measured cost of the integer profile.

### 6.1 Prediction quality (Gate B)

- Top-1 agreement vs float llama.cpp, 192 greedy steps: **184/192 = 95.833%**.
- Top-1 agreement vs exact fp32-over-Q8_0 reference: **192/192 = 100%**.
- BOS near-tie logit gap: 0.0561 (integer) vs 0.0551 (exact float reference).
- Per-layer saturation counts: all zero, 30/30 layers.

Figure 4 traces this agreement ladder — top-1 agreement as each Section 4.3 bug was fixed —
against the 95% Gate B threshold.

![Figure 4: Top-1 agreement over the 192-step protocol as each measured range bug was fixed, against the 95% Gate B threshold. The final bar is the same engine scored against the exact fp32-over-Q8_0 reference: 192/192.](figures/fig3-ladder.svg)

### 6.2 Compression (Gate C) and the model-quality spread

| engine | G2 block (4096 B raw) | ratio |
|---|---:|---:|
| HDET1 integer (this work) | **467 B** | 11.40% |
| float llama.cpp-backed baseline (Level 0, Q4_K_M pin) | 468 B | 11.43% |
| broken 85.4%-agreement integer engine | 1233 B | 30.10% |

Roundtrip byte-exact in all passing configurations; token count 1876. Figure 5 shows this
model-quality spread alongside the `enwik8_100k` archive result.

![Figure 5: Compression as the model-quality gate. Left: the committed 4096-byte G2 block — the broken 85.4%-parity engine emits 1233 bytes; the integer engine emits 467, one byte under the float baseline. Right: a real llm-ac-det archive of enwik8_100k versus classical compressors.](figures/fig4-compression.svg)

### 6.3 Determinism and compatibility

- Byte-identical G1/G2/G3 hashes across gcc `-O0`, `-O2`, `-O3 -ffast-math`, and `-O0` UBSan.
- UBSan clean.
- Zero `float`/`double` tokens in decode-critical TUs; decode binary llama/ggml-free by `ldd`.
- Standalone BPE tokenizer token-identical with `llama_tokenize` on 18/18 test texts.
- Preserved v1 blob decodes byte-exactly under the v2 decoder.

### 6.4 Resource cost: compression tax and speed

Determinism is not free, and we report its cost against the *float* path of the same system
(HLN5 λ0, the earlier float-backed blob format and configuration) on two longer pinned slices:

| corpus | raw | HDET1/HLN6 | float HLN5 λ0 | `xz -9e` | tax vs float |
|---|---:|---:|---:|---:|---:|
| 3-file source slice | 14,231 B | 3,249 B | 2,516 B | 5,480 B | +733 B (+29.13%) |
| enwik8 first 20 KiB | 20,480 B | 3,316 B | 2,395 B | 7,564 B | +921 B (+38.46%) |

The integer coder remains 1.68–2.28× smaller than `xz -9e` on these slices while paying 29–38%
over the float neural path. The Gate C parity point in Section 6.2 — 467 vs 468 B — is the closest
block-level comparison under the same block protocol, although the 468 B Level 0 baseline ran on
the earlier Q4_K_M pin (Appendix A); the table above compares against a different, stronger float
configuration and reports that gap explicitly. Throughput reaches **56.2 encode / 49.1 decode
tokens/s** with AVX-512 VNNI plus the persistent thread pool at four threads (Figure 6), while
preserving identical logits sha256 hashes, the unchanged G1/G2/G3 golden hashes, and the UBSan
pass. Earlier single-thread scalar measurements around 7.2 tokens/s are historical development
measurements, not the current implementation speed.

The full `llm-ac-det` archive result also crossed the neural archive bar on pinned `enwik8_100k`:
the `.halo` archive is **16,463 B** versus `xz -9e` at **33,016 B** — **2.0055× smaller**
(33,016 / 16,463) — byte-exact on unpack, with `det_spec_version=2`. The margin is narrow:
45 bytes under the 2× pass bar, so the precise ratio is reported rather than rounded upward.

![Figure 6: Bit-identical throughput by kernel and thread count on the G2 block. Every cell reproduces the same golden hashes; the 8-thread decline is host contention, reported as measured.](figures/fig5-throughput.svg)

## 7. Limitations

1. **x86-64 gcc only, so far.** All verified cells are gcc 13.3.0 on x86-64 Linux. clang,
   aarch64, and 32-bit cells were unavailable on the test host (toolchains absent; `-m32` link
   probe fails for missing 32-bit runtime objects) and are *reported* as unavailable.
   Cross-hardware conformance (Step 7 of the project roadmap) is deliberately deferred to community
   reproduction: the committed harness `tests/hdet1-golden/run_standalone_matrix.sh` builds only
   llama-free standalone targets and emits comparable logit-stream hashes per cell. Until those
   cells pass, "bit-exact across hardware" is a design goal with x86-only evidence, not a proven
   property. In particular, 32-bit targets exercise the `__int128` accumulator paths through
   compiler-provided arithmetic, which must be verified, not assumed.
2. **One model pin, 135M parameters.** Everything here is measured on a single SmolLM2-135M
   Q8_0 file. Scaling behavior is unknown. Massive activations are documented to grow more
   extreme in larger models (Sun et al. (2024) report magnitudes in the thousands for 7B–70B
   models), so we expect the int32 residual floor to persist, but per-site width choices —
   especially the KV cache — would need re-measurement at every new pin. The paper's method
   (measure ranges per site, gate widths on exact-agreement protocols) transfers; its constants
   do not.
3. **Throughput.** The current fast path is 56.2 encode / 49.1 decode tokens/s on the 4096-byte
   G2 block with AVX-512 VNNI, a persistent thread pool, and four threads. It is bit-identical to
   the scalar/golden path, but still not a general GPU-class compressor.
4. **Memory.** The int32 KV cache costs ≈189 MB at ctx 4096 — a direct, measured consequence of
   the Q5.10 rejection (Section 4.4). Precision requires memory.
5. **Compression tax.** 29–38% over the float neural path on the longer slices (Section 6.4).
   Q8_0 weights plus integer activation arithmetic cost real bits versus fp16/fp32 inference.
6. **Gate B is a 192-step greedy protocol,** sufficient to attribute divergences at development
   scale but not a corpus-scale perplexity study.
7. **Context bound.** Committed RoPE tables cover ctx ≤ 4096; longer contexts require new
   committed tables (and re-verification).

### 7.1 On HALO

HDET1 is the deterministic neural coding profile (`llm-ac-det`, HLN6 blobs) of HALO, an
experimental byte-exact searchable archive format. HALO supplies the container, hashing, and
benchmark discipline used here, and this paper follows the same evidence-first claim discipline.
HALO's pinned archive claims are made only where the evidence names them (B4/B3/B6/B10 are pinned HALO
benchmark IDs): B4 docs `.halo` at 12,736 B vs
`tar.xz -9e` at 13,572 B, B3 at 66,616 B vs the 70,240 B bar, B6 wall-clock wins at 10/50/100 Mbps,
and B10 `llm-ac-det` at 16,463 B vs `xz -9e` at 33,016 B. These are pinned-corpus claims, not a
general claim about every archive or model.

## 8. Related work

**Neural and LLM-based lossless compression.** NNCP (Bellard, 2019) and NNCP v2 (Bellard, 2021)
train LSTM/Transformer models online during compression, so encoder and decoder co-evolve
identical models; the implementation's arithmetic remains the effective specification, and results
are tied to specific binaries and hardware. ts_zip (Bellard, 2023) uses a pretrained RWKV 169M
model with arithmetic coding and states the constraint we target directly: identical GPU model
and program versions are required for decompression. LLMZip (Valmeekam et al., 2023) drives
arithmetic coding from LLaMA-7B and reports ≈0.71 bits/character bounds on English entropy;
DeepZip (Goyal et al., 2018) and DZip (Goyal et al., 2019) established the RNN-predictor +
arithmetic-coder recipe; LMCompress (Li et al., 2025) scales it to multiple modalities with large
models. "Language Modeling Is Compression" (Delétang et al., 2023) frames
prediction-as-compression systematically (Chinchilla 70B compressing ImageNet patches and
LibriSpeech below domain-specific codecs). These systems treat the model's floating-point forward
pass as part of the trusted runtime. HDET1 instead specifies the decoder arithmetic at the bit
level. Classical context mixing (cmix, Knoll; PAQ lineage, Mahoney) achieves ≈1.17 bits per byte
(bpb) on enwik8 with integer-heavy implementations whose determinism follows from careful
engineering rather than a published op-level model spec, at 32+ GB of memory and days of runtime
for enwik9.

**Massive activations and attention sinks.** Sun et al. (2024) characterize massive activations:
very few channels (e.g., dims 1415/2533 in LLaMA2-7B) with values up to 10^4× the median, acting
as fixed bias terms; Xiao et al. (2023) identify the attention-sink phenomenon that concentrates
attention on initial tokens. Section 4 is, to our knowledge, the first report of these channels
as the *binding constraint on fixed-point word width* in an integer-only LLM inference spec: on
SmolLM2-135M we measure dim 507 at ≈25,900 from layer 11 — the phenomenon reaches even 135M-scale
models, and it eliminates all sub-int32 residual formats outright.

**Integer-only inference.** I-BERT (Kim et al., 2021) performs end-to-end integer-only BERT
inference with polynomial approximations of GELU/Softmax/LayerNorm; Prato et al. (2020) fully
quantize a translation Transformer. These target *efficiency* on integer hardware and accept
retraining/finetuning and approximate outputs graded by task accuracy (GLUE, BLEU). HDET1 differs
in goal and consequence: the target is *bit-exact cross-build reproducibility of a pretrained
model's outputs*, graded by exact symbol agreement and compressed size; there is no retraining;
and the spec must therefore pin table bytes, rounding, saturation, and reduction order — degrees
of freedom that efficiency-oriented integer inference legitimately leaves open. Our finding that
argmax tie-breaking (not range) forced the KV cache to int32 (Section 4.4) illustrates how much
stricter the exactness criterion is than accuracy criteria.

**Deterministic inference.** Recent work documents that serving-stack nondeterminism is real
and structural: batch-size-dependent reduction kernels make same-binary GPU inference
nondeterministic from the user's perspective, addressed by batch-invariant kernels at measured
throughput cost (Thinking Machines Lab, 2025), and evaluation-level reproducibility is
fragile across GPU type, count, and batch size, with FP32 the only reliably reproducible float
configuration (Yuan et al., 2025). These lines make float inference deterministic *within a
controlled fleet*. HDET1 is the complementary extreme: determinism as a *format property* across
arbitrary conforming implementations, at the cost of integer-only arithmetic and modest CPU
throughput (Section 6.4).

**Quantized weight formats.** llama.cpp's Q8_0 (blocks of 32 int8 with an fp16 scale) is our
weight substrate; we expand the fp16 scales to Q8.24 integers exactly at load, since fp16 values
are dyadic rationals. Note that Q8_0 quantizes only *weights*; llama.cpp's float runtime also
quantizes activations dynamically in its Q8_0 matmul kernels, which is precisely the documented
L∞ ≈ 0.22 noise source that accounts for all residual Gate B disagreements (Section 5.2).

## 9. Conclusion

HDET1 shows that LLM arithmetic coding can be specified as an archive format rather than as a
particular model binary: a zero-float, fully pinned integer forward pass of a pretrained 135M
LLaMA-architecture model whose archives decode byte-identically across every build configuration
we could test, including `-O3 -ffast-math`. On the committed G2 block, the integer profile matches
the float-backed baseline within one byte (467 vs 468 B, 11.40% of raw).

Three technical lessons extend beyond this artifact. First, massive activations are not merely
quantization outliers; they impose a residual-stream word-width floor, already at 135M parameters,
that rules out int16 residual formats on this model. Second, in an exact-agreement regime,
precision requirements are set by argmax ties as well as by range: a format that covers observed
values can still fail, as the rejected Q5.10 KV experiment (182/192) shows. Third, bit-identical
build conformance should be paired with model-quality evidence: prediction-fidelity and
compression-fidelity gates rejected an intermediate deterministic engine that produced 1233 B
instead of 467 B on the same block.

The current evidence remains intentionally bounded. Cross-hardware conformance is deferred to a
committed one-script community reproduction; the verified matrix covers one model pin, one ISA,
one compiler family, and ctx ≤ 4096 tables; and behavior on larger models remains unclaimed.
Within that scope, HDET1 provides a reproducible target for neural lossless compression and a
measurement-driven method for choosing fixed-point formats when exact decoded symbols, not average
task accuracy, define success.

## Appendix A: Reproducibility

**Model pin.** SmolLM2-135M-Instruct-Q8_0.gguf, sha256
`5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`
(30 layers, dim 576, 9 heads / 3 KV heads, `head_dim` 64, FFN 1536, vocab 49,152, tied `lm_head`,
RoPE base `100000`). The earlier Level 0 / v1-compat path used the Q4_K_M file, sha256
`2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`.

**Committed table hashes.**

| table | sha256 |
|---|---|
| `rope_sin_q1_14_ctx4096.bin` | `c1c31bde15b34a16d989cf7ef819c90627dbd9e370a3d8712b5deba62be19026` |
| `rope_cos_q1_14_ctx4096.bin` | `2290b60015fbbe073848b38c2afbb8ffb8bebf4ba871516a2a8a6fa3899601c7` |
| `silu_q4_27.bin` | `b8bf154ffa8d69bb8db17d3612494c77a435f0824578da95fd5eb4f57fe6e0d2` |

**Golden hashes (all four build cells).**

| artifact | sha256 |
|---|---|
| G1 (logit streams, 16 prompts × 64 tokens) | `f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc` |
| G2 (HLN6 blob of 4096-byte block) | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` |
| G3 (decoded bytes) | `da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde` |
| preserved v1 blob (back-compat gate) | `33c27ea127fbf6e7c42858ad037815c854e35ec26be1693f0e07cf479231a913` |

**One-script reproduction.** `tests/hdet1-golden/run_matrix.sh` rebuilds and checks the full
gcc matrix (G1/G2/G3 across `-O0`/`-O2`/`-O3 -ffast-math`, the `-O0` UBSan cell, and the float
audit) on a local host;
`tests/hdet1-golden/run_standalone_matrix.sh` is the cross-hardware harness (cells: `native-gcc`,
`native-clang`, `i386-gcc-m32`, `aarch64-gcc-qemu`) that builds only llama-free standalone
targets and emits per-cell engine logit hashes for community reproduction of the deferred Step 7.

**Evidence file map** (every experimental claim in this paper traces to one of these):

| claim | repository artifact |
|---|---|
| op-level spec, formats, table hashes | `benchmarks/hdet1-design.md` |
| Gate B/C results, conformance matrix, ratio benchmark, toolchain audit | `benchmarks/hdet1-verdict.md`, `benchmarks/hdet1-verdict.json` |
| machine-readable matrix + UBSan cell + hashes | `build/hdet1-matrix/matrix.json` |
| development log: saturation counts, massive-activation measurements, Q5.10 rejection, bug chain, attribution probe | `native/hdet1_tables/hdet1-dev-note.md` |
| engine and kernels | `native/halo_hdet1_engine.cpp`, `native/halo_hdet1_int.cpp`, `native/halo_det_infer.cpp` |
| tokenizer | `native/halo_hdet1_bpe.cpp` |
| HALO project context and evidence discipline | `HALO_RESEARCH_PAPER_DRAFT_1.md`, `benchmarks/benchmark-status.md` |

## References

- F. Bellard. *Lossless Data Compression with Neural Networks.* 2019.
  https://bellard.org/nncp/nncp.pdf
- F. Bellard. *NNCP v2: Lossless Data Compression with Transformer.* 2021.
  https://bellard.org/nncp/nncp_v2.pdf
- F. Bellard. *ts_zip: Text Compression using Large Language Models.* 2023.
  https://bellard.org/ts_zip/
- G. Delétang, A. Ruoss, et al. *Language Modeling Is Compression.* ICLR 2024;
  arXiv:2309.10668. https://arxiv.org/abs/2309.10668
- G. Gerganov et al. *llama.cpp / ggml* (GGUF container; Q8_0: 32 int8 weights + fp16 scale
  per block). https://github.com/ggml-org/llama.cpp
- M. Goyal, K. Tatwawadi, S. Chandak, I. Ochoa. *DeepZip: Lossless Data Compression using
  Recurrent Neural Networks.* arXiv:1811.08162, 2018. https://arxiv.org/abs/1811.08162
- M. Goyal, K. Tatwawadi, S. Chandak, I. Ochoa. *DZip: improved general-purpose lossless
  compression based on novel neural network modeling.* arXiv:1911.03572, 2019.
  https://arxiv.org/abs/1911.03572
- S. Kim, A. Gholami, Z. Yao, M. W. Mahoney, K. Keutzer. *I-BERT: Integer-only BERT
  Quantization.* ICML 2021; arXiv:2101.01321. https://arxiv.org/abs/2101.01321
- B. Knoll. *cmix* (context-mixing compressor; PAQ lineage).
  https://github.com/byronknoll/cmix
- Z. Li, C. Huang, X. Wang, et al. *Lossless data compression by large models.* Nature Machine
  Intelligence 7:794–799, 2025; arXiv:2407.07723. https://arxiv.org/abs/2407.07723
- M. Mahoney. *Large Text Compression Benchmark.* https://mattmahoney.net/dc/text.html
- G. Prato, E. Charlaix, M. Rezagholizadeh. *Fully Quantized Transformer for Machine
  Translation.* Findings of EMNLP 2020; arXiv:1910.10485. https://arxiv.org/abs/1910.10485
- J. Rissanen, G. G. Langdon. *Arithmetic Coding.* IBM Journal of Research and Development
  23(2):149–162, 1979.
- M. Sun, X. Chen, J. Z. Kolter, Z. Liu. *Massive Activations in Large Language Models.*
  arXiv:2402.17762, 2024. https://arxiv.org/abs/2402.17762
- Thinking Machines Lab. *Defeating Nondeterminism in LLM Inference.* 2025.
  https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- C. S. K. Valmeekam, K. Narayanan, D. Kalathil, J.-F. Chamberland, S. Shakkottai.
  *LLMZip: Lossless Text Compression using Large Language Models.* arXiv:2306.04050, 2023.
  https://arxiv.org/abs/2306.04050
- G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with
  Attention Sinks.* ICLR 2024; arXiv:2309.17453. https://arxiv.org/abs/2309.17453
- J. Yuan, H. Li, X. Ding, W. Xie, Y.-J. Li, W. Zhao, K. Wan, J. Shi, X. Hu, Z. Liu.
  *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference*
  ("Give Me FP32 or Give Me Death? Challenges and Solutions for Reproducible Reasoning").
  arXiv:2506.09501, 2025. https://arxiv.org/abs/2506.09501
