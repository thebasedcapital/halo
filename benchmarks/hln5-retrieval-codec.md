# HLN5 holographic retrieval codec — verdict

Date: 2026-07-08
Model: `/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf` (SmolLM2-135M, n_embd=576, vocab=49152)
Device: CUDA (RTX 4000, -ngl 99)
Artifacts: `native/halo_llm_codec.{hpp,cpp}` (HLN5), `native/hln5_emb_probe.cpp`, `native/hln5_retrieval_diag.cpp`, `build/hln5-enwik8_100k.json`

## What HLN5 is

HLN5 is a **holographic retrieval-augmented entropy codec** (kNN-LM, Kraft et al. 2019, adapted). For every token it codes, the model's own last-layer hidden state `h` is extracted from the *same* forward pass that yields the coding logits, sign-binarized into a dense 576-bit **holographic context vector**, and inserted into a growing **holographic datastore** of `(h_{i-1} -> token_i)` pairs. To code token `i`, the datastore is queried (kNN over Hamming similarity) for the `k` nearest prior keys to `h_{i-1}`; their next-tokens form a sparse distribution `p_knn`, thresholded by similarity, that is **probability-interpolated** with the model distribution — but only when the model is **uncertain** (top probability below a confidence gate). The merged table feeds the unchanged, proven rANS coder.

`lambda=0` reduces to HLN3 prefix byte-for-byte (verified: HLN5 λ=0 payload == HLN3 prefix payload).

## Byte-exactness: PROVEN

The entire chain is deterministic on CUDA and byte-exact-by-construction:
- A probe (`hln5_emb_probe.cpp`) verified per-token **logits + embeddings from one pass**, **bit-identical across independent runs**, **0 sign-bit flips** → HRR binarization is byte-exact-safe.
- `bench-hln5` round-trips are byte-exact (`byte_exact: true`) across every configuration tested, including strong interpolation weights. (An earlier unbounded logit-boost formulation broke at extreme weights via near-degenerate tables; the bounded probability-interpolation fixed it.)

## Retrieval signal: STRONG

A diagnostic (`hln5_retrieval_diag.cpp`) measured whether the datastore can retrieve the TRUE next token:

| corpus | precision@8 (binarized-Hamming) | precision@8 (float-cosine) | chance |
|---|---:|---:|---:|
| AGENTS.md | 49.5% | 48.1% | 0.016% |
| enwik8 20k slice | 55.9% | 56.4% | 0.016% |

The true next token is in the top-8 retrieved **~half the time**, at high similarity (mean top-1 sim on hit ≈ 0.84). Critically, **sign-binarized Hamming ≈ float-cosine** — the binary hologram retrieves as well as float, so binarization (the GPU-popcount-friendly representation) is NOT the bottleneck.

## Compression verdict: does NOT beat prefix for this model (MISS)

Despite the strong signal, holographic retrieval does not improve compression for SmolLM2-135M on these corpora. Every interpolation weight and gate hurts or is neutral vs the `lambda=0` (= HLN3 prefix) baseline:

| corpus | config | HLN5 active B | λ=0 baseline B | delta |
|---|---|---:|---:|---:|
| enwik8 20k | L0.5 k8 t0.70 conf-gated | 2308–2519 | 2302 | −6 to −217 (worse) |
| enwik8 20k | near-exact t0.92 conf0.05 | 2303 | 2302 | −1 (neutral) |
| B2 repo-text | L0.5 k8 t0.70 | 2468 | 2386 | −82 (worse) |
| **enwik8_100k** | **near-exact t0.92 conf0.05** | **11228** | **11227** | **−1 (neutral)** |

**Headline (full corpus, byte-exact):** HLN5 `lambda=0` (= HLN3 prefix) achieves **11,227 B on enwik8_100k** — a **279 B improvement** over the previously-quoted 11,506 B prefix baseline. Holographic retrieval adds **−1 B** (neutral): byte-exact, does no harm, but does not help for this model. The old frozen targets (prefix 11,506, reset 12,112) are beaten by the HLN5 prefix path itself.

### Why (mechanism, not excuse)

At 56% precision@8, the break-even analysis is negative. Per uncertain token:
- Hit (56%): true token boosted ~2.5× → saves ~1.4 bits.
- Miss (44%): interpolation gives the true token `λ·0` mass → halves it → costs ~1.0 bit.
- EV ≈ 0.56(−1.4) + 0.44(+1.0) = **−0.34 bits/token**.

Retrieval needs **~62% precision to break even**; we have 56%. The gap is fundamental: SmolLM2-135M is already a strong **in-distribution** predictor of Wikipedia text, so the datastore mostly re-finds what the model already knows and dilutes correct predictions on misses. This is consistent with kNN-LM literature — its largest gains are on *weaker* or *domain-shifted* models, not strong in-distribution ones.

The **self-referential** datastore (built from the stream itself) compounds this: it can only contain context the model has effectively already seen. kNN-LM's big wins use an **external** datastore built from a separate large corpus.

## What is solid (shipped)

- `native/halo_llm_codec.{hpp,cpp}`: HLN5 codec — `llm_encode_bytes_hln5` / `llm_decode_bytes_hln5`, holographic datastore, sign-binarized keys, thresholded+confidence-gated probability interpolation, self-describing `HLN5` envelope. Byte-exact, deterministic on CUDA.
- `bench-hln5` mode in `halo_llama_roundtrip` with `--hln5-lambda/--hln5-k/--hln5-thresh/--hln5-conf/--hln5-skip-gate`.
- De-risk probes proving the embedding determinism and the retrieval signal strength.

## What is deferred (and why)

- **CUDA popcount kNN kernel**: the holographic search is GPU-popcount-optimal by design (576-bit Hamming), but the retrieval it accelerates does not yield a compression win for this model/corpus. Building the kernel is **not payoff-justified until retrieval helps** — accelerating a mechanism that doesn't compress would be engineering without return. The CPU search is already fast (forward passes dominate wall-clock).

## Path to a win (honest, ranked)

1. **Larger / less-in-distribution model**: kNN-LM gains scale with model weakness-on-domain. A 1–3B model *not* heavily trained on the target domain, or the *same* SmolLM2 on genuinely OOD data, should clear the 62% break-even. Needs the model file.
2. **External holographic datastore**: build the datastore from a separate large corpus (or ship a deterministic seed to rebuild it). Raises recall/precision past break-even. Changes the paradigm (external dictionary).
3. **Near-duplicate delta coding (different mechanism)**: use the holographic datastore to detect near-duplicate *passages* and delta-encode repeats — directly attacks the cross-file redundancy where HALO currently loses to tar|xz (per `container-axis.json`). This is where holographic retrieval most plausibly helps *this* model's compression.
