# HDET1 Level 1 Roadmap: Standalone Zero-Float Transformer Reference

Status: 2026-07-09. Spec: `benchmarks/hdet1-design.md` (op-level contract).
Done so far: Level 0 shipped (`llm-ac-det` in the container, pinned-build
determinism, verdict in `benchmarks/hdet1-verdict.md`); Level 1 kernel floor +
GGUF reader landed in commit `0fc16d5` (audited: real integer math, real Q8_0
pin `SmolLM2-135M-Instruct-Q8_0.gguf` sha `5a1395716f7913741cc51d98581b9b12
28d80987a9f7d3664106742eb06bba83`, vocab 49,152, merges 48,900).

Definition of done for Level 1: `llm-ac-det` decodes with ZERO llama.cpp
dependency, bit-identical logits across compilers, opt levels, and hardware,
gated by the conformance matrix and the unfakeable compression gate.

Progress snapshot 2026-07-09: `[████████████████░░░░░░░░] 4/8 PASS`.
Steps 3/4 now clear Gate B (`184/192` top-1 agreement = `95.833%`) after the
full-wide Q16.15 integer forward fix, Step 5 BPE is parity-clean
(`matched=18,total=18`), and Step 6 DetSession cutover is complete on the
available local matrix cells. Remaining work is Step 7 cross-hardware proof and
Step 8 container/wall-clock cutover.

Publication decision 2026-07-09 (supersedes the hold): all hero headlines
pass — B3/B4 size, B6 wall-clock, B10 neural 2.0055x on enwik8_100k with a
real byte-exact archive — and the project publishes on the 100 KB neural
evidence. Scale runs (enwik8_1mb+) are deferred: CPU llm-ac-det throughput
(56/49 tok/s) is research-grade, not product-grade; the product path is
deterministic GPU integer kernels (fixed reduction order, bit-identical by
construction), tracked as post-publish Step 8+ work.

## Step 1 — Correct RoPE tables (fix the floor's known gap)

Current `rope_pair_q3_12` indexes sin/cos by position only. Real RoPE needs
angle(pos, pair) = pos * theta^(-2i/d) per head-dim pair. Regenerate committed
tables as [pos <= 4096] x [head_dim/2 = 32 pairs] Q1.14 (4096*32*2*2 B = 512 KiB
per table, acceptable; or generate per-pair from a committed 32-entry theta
table with integer angle accumulation — pick one, spec it in the design doc).
Gate: rotation parity vs float reference < 1 LSB RMS on random vectors.

## Step 2 — Weight loading + embedding path

Wire `halo_hdet1_gguf` tensor reads into `halo_hdet1_int`: token_embd lookup
(tied lm_head per SmolLM2 metadata — confirm from KVs), Q8_0 rows to
`Q8_0_Block` spans without copying where alignment allows. Gate: embedding row
for 10 tokens matches float dequant within Q3.12 quantization error bound.

## Step 3 — Attention block (the hard one)

Integer GQA (n_head=9, n_kv=3, head_dim=64): QKV matvecs (kernels exist),
RoPE (step 1), scores int32 with 1/sqrt(head_dim) as fixed Q-const, score
normalization via the committed exp2 table (same one the output head uses),
weighted V sum sequential, output projection. KV cache int16 Q3.12.
Gate: single-layer attention output vs float ref, max abs dev tracked; top-1
logit agreement after layer 1 >= 99% on 3 prompts.

## Step 4 — FFN + layer assembly + full forward

SwiGLU FFN (gate/up matvec, silu table, elementwise mul with requantize,
down matvec), residual adds with saturation, final norm + lm_head.
Gate B (from the design doc): end-to-end top-1 agreement vs the float
reference >= 95% over 192 steps, 3 prompts. Track per-layer max abs deviation
in the dev note — drift localization is what makes debugging tractable.

## Step 5 — Standalone BPE tokenizer

Encode via the 48,900 GGUF merges (rank-based BPE, byte-fallback per GGUF
pre-tokenizer type — read tokenizer.ggml.pre KV). Currently DetSession leans
on llama_tokenize. Gate: token-identical output vs llama_tokenize on the 16 G1
prompts + G2 block + 1 MiB of enwik8.

## Step 6 — Swap DetSession backend + re-golden

Status 2026-07-09: PASS on available local cells. `DetSession::step()`
dispatches to the standalone engine and `DetSession::tokenize()` to the
standalone GGUF BPE; `halo_det_roundtrip` links no llama.cpp libraries
(`ldd build/cmake-native/halo_det_roundtrip` shows libcrypto/libstdc++/libgcc/
libc/libm only). `det_spec_version` is 2 for new HLN6 blobs, and v1
back-compat was proven by byte-exact decode of the preserved v1 G2 blob
(`33c27ea127fbf6e7c42858ad037815c854e35ec26be1693f0e07cf479231a913`) to the
4096-byte G2 block. Re-goldened hashes: G1
`f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc`, G2
`f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7`, G3
`da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde`.
`tests/hdet1-golden/run_matrix.sh` PASS: gcc O0/O2/O3-fast-math plus
gcc-O0-UBSan all matched G1/G2/G3; fast-math invariance true; float audit clean.
Gate C PASS: G2 HLN6 v2 `467/4096` bytes = `11.40%`, roundtrip/golden check
true, `-1` byte vs Level 0's 468 B (`-0.21%`).

## Step 7 — Cross-hardware proof (the actual point)

Matrix cells beyond this host: clang (install or container), aarch64
(cross-gcc + qemu-user, or any ARM box/CI), optionally 32-bit x86. Step 7
scaffold is ready in `tests/hdet1-golden/run_standalone_matrix.sh`: it builds
only llama-free standalone targets, supports native gcc/clang, i386 `-m32`, and
aarch64 cross-gcc under qemu-user, and emits standalone engine hashes without
blessing final G1/G2/G3 goldens. Local audit on 2026-07-09 found only
`native-gcc` available; clang, aarch64 cross tools/qemu, and 32-bit libc are
install-gated. After Step 6 re-golden, run the standalone scaffold, then
`run_matrix.sh`; identical G1/G2/G3 hashes across all = Level 1 PASS. Update
`hdet1-design.md` status, `hdet1-verdict.md`, benchmark-status, and the
paper's determinism section.

Decision 2026-07-09: Step 7 is DEFERRED until ~1 week after publishing on
GitHub — community reproduction on real hardware (ARM, other compilers,
32-bit) replaces the local qemu/cross-toolchain matrix. Published claims MUST
be scoped to what is proven: byte-identical G1/G2/G3 across gcc
`-O0/-O2/-O3 -ffast-math` + UBSan on x86_64 only; cross-hardware determinism
is stated as "reproducible, unverified — run
`tests/hdet1-golden/run_standalone_matrix.sh` and file an issue with your
compiler/arch/hashes if they differ". A hash-mismatch issue template should
ship with the repo. Level 1 PASS is declared only once independent
cells match.

## Step 8 — Container cutover + wall-clock

`llm-ac-det` archives decode llama-free (smaller runtime dep for agent
fleets). Measure single-thread integer tokens/s honestly; THEN decide whether
a SIMD fast path (must match reference bits, per the doctrine) is worth it.

Step 8 fast-path status 2026-07-09 (VnniKernel): the SIMD fast path is worth
it and landed bit-identical. AVX-512 VNNI Q8_0 x Q16.15 block MAC (byte-plane
decomposition + weight zero-point correction, integer-exactness proof in
`native/hdet1_tables/hdet1-dev-note.md` Step 8 VNNI section), exact-split
AVX-512 attention dots, persistent worker pool threading every matvec /
attention head / frequency pass, and O(n) largest-remainder selection. All
G1-critical hashes unchanged: engine smoke logits SHAs, Gate B 184/192, G2
blob `f44ed2c5...83f7` with `golden_ok=true` across scalar/AVX2/VNNI x
threads {1,4,8}, UBSan clean. G2 encode/decode measured 51.9/46.3 tok/s at
`HDET1_KERNEL=vnni HDET1_THREADS=4` on the Cascade Lake dev host (vs 18.0/9.9
before; decode previously did not scale because only the lm_head row-split
was threaded via per-call spawns). Full kernel x threads table in the dev
note.

## Standing rules (from the 2026-07-08 incident)

1. Every stage reports parity numbers vs a reference — no "smoke passes" as
   sole evidence. Determinism is trivially fakeable; prediction quality is not.
2. Gate C (real compression) guards every engine change.
3. No pin, no claim: the Q8_0 sha above is the Level 1 model identity; add it
   to `benchmarks/corpora/PINNED.json` alongside the corpora pins.
