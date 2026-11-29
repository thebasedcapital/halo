# HRR-like concepts for HALO compression — research sweep

Date: 2026-07-09
Scope: literature sweep (6 parallel agents) for compression-relevant concepts analogous to / beyond HRR, that HALO has **not** used, biased toward concepts never applied to lossless compression. Full agent transcripts: `history://HDC`, `history://Retrieval`, `history://Sketch`, `history://Neural`, `history://Grammar`, `history://Algebra`.

## The information-theoretic frame (read first)

The HDC agent's caveat is load-bearing: **no fixed-width vector losslessly compresses arbitrary bytes.** HRR/VSA superposition only becomes a *compressor* for a **constrained source** — sparse multisets over a known codebook, or a stream with a retrievable near-duplicate donor — where the superposition's entropy is below the stored sketch bits plus side information. This is exactly why HLN5 (kNN token-voting on an in-distribution model) was neutral: it had no such constraint. **Every winning concept below exploits that constraint via cross-file / sparse-residual / set-difference structure** — the exact regime where HALO loses to `tar|xz`.

So the unifying reframe: stop using the hologram to *predict next tokens* (the model already does that). Use it to **encode the sparse difference against a donor / codebook**, where superposition is genuinely invertible.

## Ranked concepts

### Tier 1 — novel, holographic, lossless-invertible, attacks the tar|xz gap

**1. Invertible Bloom Lookup Tables (IBLT) / set-reconciliation delta** ★ most novel
- *Source*: Goodrich & Mitzenmacher, "Invertible Bloom Lookup Tables," 2011, [arXiv:1101.2245](https://arxiv.org/abs/1101.2245).
- *Idea*: superpose key-value records into hash cells via invertible group ops (XOR/sum/count); peel to recover the exact item set when the residual is sparse.
- *Compression lever*: encode **only the symmetric difference** between a file and a deterministic donor set as an `O(d)`-cell IBLT + checksum + literal fallback. Genuine finite-field superposition that is **lossless when peeling succeeds**.
- *Novelty*: used for network/db reconciliation; **not found as a byte-exact archive compressor.**
- *HALO fit*: post-CDC, build a donor dictionary from prior files/solid-group; encode each member as an IBLT of changed chunk-IDs/positions/literals. Directly closes the cross-file gap CDC dedup + independent rANS miss.
- *Test*: on a corpus where `tar|xz` beats HALO, `IBLT-residual + rANS-literals` vs current. **Pass: beat `tar|xz` or improve HALO ≥3%, zero decode failures.**

**2. Coding-theoretic VSA via histogram recovery** ★ most on-vision
- *Source*: Deng & Raviv, "Efficient Vector Symbolic Architectures from Histogram Recovery," 2025, [arXiv:2511.01838](https://arxiv.org/abs/2511.01838); precursor Raviv, "Linear Codes for HDC," 2024, [arXiv:2403.03278](https://arxiv.org/abs/2403.03278).
- *Idea*: replace random HRR hypervectors with **Reed-Solomon/Hadamard codewords** whose subcode structure enables *formally guaranteed* exact recovery (list-decoding / histogram recovery) rather than noisy cleanup.
- *Compression lever*: store one superposed histogram of many codebook objects instead of their explicit IDs, when the active set is sparse over a finite dictionary. Closest thing to "a fixed-width HD vector that encodes more bits than it costs" — but only for sparse multisets over a shared codebook.
- *Novelty*: framed as VSA recovery; **not found as a compressor.** This is literally "HRR done right, with exact decode."
- *HALO fit*: cross-file dictionary sidecar — encode each file's repeated-token-tuple multiset via RS–Hadamard histogram recovery; rANS only residuals + code params.
- *Test*: repeated-token-tuple codebook on a multi-file corpus; **pass: byte-exact decode + beat 11,227 B or close ≥1% of the tar|xz gap.**

**3. Slepian–Wolf syndrome / coset coding with LLM+donor as side information** ★ novel combination
- *Source*: Slepian & Wolf 1973 (IEEE TIT 19:471); Ancheta, "Syndrome-source-coding," 1976; Ali & Kuijper, "Source coding with side information using list decoding," 2011, [arXiv:1110.6698](https://arxiv.org/abs/1110.6698).
- *Idea*: emit `m<n` finite-field parity checks (syndrome `s=Hx`) of a block; the decoder uses **side information (a retrieved donor + the LLM distribution)** to pick the unique coset member.
- *Compression lever*: pay `H(X|Y)` not `H(X)`. A donor passage + LLM priors make the residual low-entropy, so a short syndrome + CRC suffices.
- *Novelty*: syndrome source coding is classical; **using an LLM + deterministic retrieved donor as the Slepian–Wolf side-information channel is not found** as an archive compressor.
- *HALO fit*: replaces HLN4/HLN5's weak donor *priming* with donor *coset coding* — rANS for high-entropy literals, syndrome bits for donor-correlated blocks.
- *Test*: LDPC/BCH syndrome over token residuals with deterministic donors + CRC. **Pass: beat 11,227 B or ≥1% on a cross-file corpus, zero mismatches.**

### Tier 2 — proven leverage, less novel, testable now

**4. Post-dedup near-duplicate delta (super-feature / learned sketches).** Palantir (ASPLOS 2024, hierarchical resemblance → delta) reports **7.3% over Odess**; DARE (DCC 2014) **>2× over dedup**; DeepSketch (FAST 2022, learned sketch) **21–33% over SOTA delta**. Not novel, but the proven winner for cross-file redundancy. HALO fit: super-feature/learned-sketch index gates a base for `xdelta` or base-primed LLM-rANS. *Pass: recover ≥50% of the tar|xz gap on versioned/code corpora.*

**5. Causal surface-retrieval RETRO (BM25/MinHash + chunked cross-attention).** Borgeaud et al. RETRO, 2021 [arXiv:2112.04426](https://arxiv.org/abs/2112.04426); Doostmohammadi et al. show **BM25 beats dense retrieval** for RETRO perplexity. Fixes HLN5's break-even by retrieving **full continuations and cross-attending** (a distribution over spans, not a token vote). Index is free (decoder rebuilds it from decoded chunks). *Pass: ≥1% under 11,227 B on enwik8_100k.*

**6. Cross-archive grammar (MR-RePair).** Larsson & Moffat 1999; Furuya et al. MR-RePair 2019, [arXiv:1811.04596](https://arxiv.org/abs/1811.04596). Archive-wide maximal-repeat grammar before LLM-rANS — captures boilerplate/code/markup the LLM token coder handles inefficiently. Orthogonal gain. *Pass: net smaller than 11,227 B; bigger gain on a tar-like corpus.*

**7. Nacrith: high-precision CDF + online n-gram logit bias.** Tacconelli 2026, [arXiv:2602.19626](https://arxiv.org/abs/2602.19626). Same SmolLM2-135M, 2²⁴ CDF precision + deterministic online n-gram bias head. **Testable now on the current model, no download.** Reports 0.9389 b/B full enwik8 (doesn't beat HALO's 0.9074 slice, but the techniques compose). *Pass: combined <0.8983 b/B (<1% gain), byte-exact.*

### Tier 3 — conceptually holographic, lower immediate value

8. **Finite-field compressed sensing** for sparse residuals (Draper & Malekpour 2009) — exact sparse recovery over GF(256); overlaps syndrome coding, targets sparse residual vectors.
9. **Polar source coding** (Arıkan "Source Polarization" 2010, [arXiv:1001.3087](https://arxiv.org/abs/1001.3087)) — real lossless algebraic source code; could replace rANS on blocks where polarization sharpens model error.
10. **Mixed resonator / block-code VSA decoding** (Frady et al. 2020 [arXiv:2007.03748](https://arxiv.org/abs/2007.03748)) — factor bound-symbol superpositions; lossless only for bounded small sets over known codebooks.
11. **Scale the predictor** (Delétang et al. "Language Modeling Is Compression" 2024 [arXiv:2309.10668](https://arxiv.org/abs/2309.10668); LLMZip [arXiv:2306.04050](https://arxiv.org/abs/2306.04050)) — bigger model directly lowers b/B (LLaMA-7B ≈ 0.71 b/B on text8). Proven but needs a bigger model file.

## Explicit non-candidates (agent-flagged)
- **HDC classifier/model compression** (DPQ-HD, LogHD) — compresses the *model*, lossy. Not applicable.
- **Ordinary HRR/VSA semantic routing/search** — already in HALO, not load-bearing for compression (HLN4/HLN5 proven).
- **Quantum holographic codes** (Latorre–Sierra 2015) — add redundancy classically; only a tensor-network transform would help, and only for area-law-structured data. Low priority.
- **JL / random-projection / SPARC "compression"** as published — lossy; useful only as a routing/residual-shaping layer wrapped in exact checksum+fallback.

## Recommended build order (highest novelty × leverage × testability)

1. **IBLT set-delta** (#1) — smallest conceptual jump from HALO's CDC, genuinely novel, directly attacks the tar|xz gap, lossless-invertible superposition. *This is the hologram becoming load-bearing.*
2. **Coding-theoretic VSA histogram recovery** (#2) — the on-vision play: "HRR with linear codes and exact recovery," encoding sparse multisets over a codebook. Newest paper (2025).
3. **Slepian–Wolf syndrome with LLM+donor side info** (#3) — novel combination, reuses the HLN5 retrieval infra but as side-information coding instead of token voting.
4. **Nacrith CDF+online-bias** (#7) — quick win on the *current* model, no download, composes with everything above.

All four are byte-exact-by-construction (deterministic + verify + fallback) and CPU/GPU-testable with SmolLM2-135M + rANS.
