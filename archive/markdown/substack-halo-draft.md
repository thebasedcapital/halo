# Compression Is Prediction: Building an Archive Format on Top of a Frozen LLM

*First draft — HALO, an AI-native archive format. Numbers are hash-verified round trips as of 2026-07-06. Physics is respected; nothing here is magic.*

---

## The one-sentence idea

Every compressor is secretly a predictor. gzip predicts that the next bytes look like recent bytes and codes the difference. xz builds a bigger dictionary and predicts harder. The better your prediction, the fewer bits you spend on the surprise.

So here is the question HALO is built around:

> What if the predictor were a frozen language model that has already read most of the internet — and the archive stored only your file's *surprise relative to that model*?

That is the whole thesis. A `.halo` archive doesn't store your text. It stores the residual between your text and what a pinned, shared model expected you to write. Text is extremely predictable to a modern LLM, so the residual is tiny. The model is a ~1 GB shared dependency installed once and referenced by hash forever — it is not shipped inside every archive, the way a zip dictionary is rebuilt inside every zip.

This is not a new theory (arithmetic coding against a neural model is well-trodden in the compression-research world). What's interesting is trying to turn it into an actual *archive format* — a container with a manifest, integrity, recovery, search, and honest fidelity guarantees — and then measuring where the idea holds and where it breaks against the tools people actually use: `zip`, `zstd -19`, `xz -9`, `7z` solid.

This post is the honest scoreboard, not a launch announcement.

---

## First, the honest scorecard against the zip on your machine

`zip` is the format everyone already has, so it's the only baseline that makes this concrete. Four questions, four honest answers — all numbers are measured, byte-exact round trips.

**Does it make text smaller than zip? Yes, by 2.5–3×.** `zip`'s engine is DEFLATE. On a real prose doc, DEFLATE spends 2,556 bytes; HALO spends 1,025 — **2.5× smaller.** In bits/byte terms on enwik8, DEFLATE sits around 2.85 b/B while HALO lands at 0.879 — **~3.2× fewer bits per byte.**

**Does it make model files smaller than zip? Yes, on every real file tried, byte-exact.** These are public Hugging Face artifacts, `.halo` vs `zip -9`:

| file | `zip -9` | HALO `.halo` | HALO advantage |
|---|---:|---:|---:|
| whisper-tiny LoRA (adapter) | 554,182 B | 504,492 B | 1.10× smaller |
| t5-small LoRA (adapter) | 1,097,462 B | 990,969 B | 1.11× smaller |
| tiny-aya LoRA (210 MB) | 223,331,625 B | 202,704,749 B | 1.10× smaller |
| Qwen3.5-9B GGUF (1.96 GB) | 1,942,541,945 B | 1,879,605,238 B | 1.03× smaller |

**Does it decompress as fast as zip? No — not remotely.** `zip` unpacks a repo in ~0.07 s; the current `.halo` path takes ~5.3 s on the same input — **~74× slower.** Neural decode is a forward pass measured in MB/s, not the GB/s that DEFLATE hits. This gap is fundamental, not a missing optimization.

**Does the whole multi-file archive beat zip today? No — it currently loses.** On a multi-MB docs corpus, `zip -9` produces 814 KB; the `.halo` container *without the neural codec wired through* produces 3.29 MB — **zip is 4× smaller.** The per-chunk codec beats zip by 3×, but container overhead (manifest, index, contract, Merkle tree, parity) plus a not-yet-neural container path swamps that win. Closing this gap is the whole game, and it isn't closed.

So: **smaller than zip on the things it's designed for (text, model weights), much slower to open, and not yet winning as a whole-archive format.** The rest of this post is why, and where the trade is worth it anyway.

---

## What actually works today

### 1. Text and code: 3× smaller than xz, ~10× smaller than raw

The codec codes residuals with a range coder (rANS) against a frozen model's next-token distribution. Every number below is a **hash-verified round trip** — decode, then `cmp` byte-for-byte against the original.

| corpus | raw | best classical | HALO | bits/byte | vs raw | vs best classical |
|---|---:|---:|---:|---:|---:|---:|
| enwik8 (first 100 KB) | 100,000 B | xz 33,016 B / zstd 33,744 B | Qwen2.5-0.5B → 10,984 B | **0.879** | 9.1× | **3.0×** |
| prose doc (`v1.md`) | 14,013 B | xz 2,528 B | Qwen2.5-0.5B → 1,025 B | **0.585** | 13.7× | **2.5×** |
| prose doc (earlier run) | 11,987 B | xz 1,848 B | gpt2-124M → 1,185 B | **0.791** | 10.1× | 1.6× |

For lossless English text this is immediately legible: roughly **3× smaller than xz, ~3× smaller than zstd-19, ~9–13× smaller than the raw file.** Bigger models compress harder — swapping gpt2 for Qwen2.5-0.5B roughly halves bits/byte — which is exactly what "compression is prediction" predicts.

The honest asterisk: the internal "holy shit" bar is `< 0.8 bits/byte on a full 1 MB of enwik8`, and the bounded 100 KB run lands at **0.879** — close, but above target. The prose docs clear 0.8; generic Wikipedia markup doesn't yet.

### 2. Model weights: it beats every classical tool on real files

This is the surprising result. Point HALO at real, public model artifacts pulled straight from Hugging Face — LoRA adapters and full GGUF checkpoints — and the `.halo` container comes out smaller than `7z -mx=9` solid, `xz -9e`, `zstd -19`, `rar`, and everything else in the matrix. Byte-exact on unpack, every time.

**8 real public LoRA safetensors adapters — HALO won on all 8** vs the best classical baseline:

| adapter | best classical | HALO `.halo` | HALO advantage |
|---|---:|---:|---:|
| whisper-tiny-LoRA-1104 | 7z 546,258 B | 504,492 B | 1.08× smaller |
| t5-small-amazon-8bit-lora | 7z 1,087,971 B | 990,969 B | 1.10× smaller |
| tiny-aya-earth-em-code | xz 220,308,624 B | 202,704,749 B | 1.09× smaller |

**Full GGUF checkpoints**, native C++ path, also winning:

| model | best classical | HALO `.halo` | HALO advantage |
|---|---:|---:|---:|
| SmolLM2-135M Q4_K_M (105 MB) | zstd 101,902,308 B | 99,548,880 B | 1.02× smaller |
| Qwen3.5-9B Q1_0 (1.96 GB) | zstd 1,940,474,280 B | 1,879,605,238 B | 1.03× smaller |

Don't oversell it: these wins are **5–10%**, not 3×. Quantized weights are already near-random, so there is little structure left to predict — this is a weight-layout transform plus `zstd`, not neural coding. But "beats the best general-purpose compressor on every real model file we tried, and verifies byte-exact" is a legitimately useful niche for a world that is drowning in checkpoints and LoRA adapters.

### 3. The archive behaves like an archive

Size is only half of what makes a format trustworthy. The container work that passes today:

```text
[██████████] Integrity / recovery   flip a byte → verify localizes the damaged chunk,
                                     repairs from parity, unpacks byte-exact.
                                     A corrupted tar.xz fails whole-stream decode.
[██████████] Honesty contract        unpack with the wrong model → "model hash mismatch;
                                     refusing decode." Fails closed, by design.
[██████░░░░] Search without unpack   halo search returns real paths + sha256 hits in
                                     ~0.1s, reading only the archive tail. Works; not yet
                                     proven to read <1% of a large archive.
```

The integrity story is the one classical archives can't match: content-addressed chunks under a Merkle tree, Reed–Solomon parity, and per-chunk verification mean a single flipped bit localizes to one chunk instead of nuking the whole stream.

---

## What is emphatically NOT true

The fastest way to lose credibility with an "AI compression" pitch is to let people assume it's free. It isn't.

- **It is not faster than zip.** Decode is a neural forward pass — throughput is measured in **MB/s, not GB/s.** HALO trades decode *compute* for *size*. That is the right trade for cold storage and slow links, and the wrong trade for "unzip this now on a laptop."
- **It is not magic on high-entropy data.** Random bytes, ciphertext, and already-compressed media are incompressible by information theory. Those chunks fall through to a plain `zstd` fallback and gain nothing. HALO does not "compress" a JPEG.
- **It carries a ~1 GB dependency.** The reference model is a permanent shared dependency, pinned by SHA-256. Write an archive against model hash `H`, and `H` must remain obtainable forever. That's a real ecosystem commitment, not a footnote.
- **Determinism is the hard part.** A float forward pass is not bit-identical across GPUs, and the coder needs *exactly* the same probabilities on decode as on encode or the whole thing corrupts. The real engineering risk — and the biggest open problem — is pinning inference to an integer-op-level spec the way JPEG pinned the DCT. "Run llama.cpp and pray" is not a format.

The design leans into this instead of hiding it. Every generative reconstruction carries a mandatory honesty label; nothing lossy is ever presented as the original without a verification record. No hallucination-with-a-checksum sold as lossless.

---

## The honest scoreboard

Ten "holy shit" benchmarks were defined up front as the bar for the format to be undeniable. Here's where they actually stand:

```text
Evidence-backed verdicts: [████████░░] 8/10
Full passes:              [██░░░░░░░░] 2/10   (corruption recovery, honesty contract)
Broken today:             [██████░░░░] 6/10
Final headline pass:      [░░░░░░░░░░] 0/1
```

The two clean passes are integrity and honesty. The codec axis (text) and search are partial passes. And the whole-container size headline — the one that matters — is **not proven**:

| benchmark | status | reality |
|---|---|---|
| Whole source repo, total `.halo` size | broken | without the neural codec, `.halo` is **7.9× larger** than tar.xz; the Qwen full-container run is still pending |
| 15 versions of a repo | broken | 29× larger than tar.xz — content-addressed dedup isn't carrying its weight yet |
| Multi-MB docs/markdown/JSON | broken | 15.8× larger than tar.xz |
| Slow-link wall-clock (encode+send+decode) | broken | 29–73× slower total time; neural encode dominates at these corpus sizes |

The core tension is overhead. The *codec* beats xz by 3× on a text stream. But a real `.halo` *container* adds a manifest, index, contract, Merkle tree, and parity — and until the neural codec is wired through the full container path at corpus scale, that overhead swamps the win. **A codec that beats xz in isolation is a cool demo. A container file that beats tar.xz after all overhead is a product.** HALO is the former today, not yet the latter.

---

## Where the trade actually flips

zip's real moat is 35 years of ubiquity and instant decode. HALO will never beat that on a laptop, and it isn't trying to. The niche is narrow and specific — **wherever storage and bandwidth are expensive and compute is cheap:**

- **Archival and cold storage** — write once, read rarely, pay for bytes-at-rest for years.
- **Dataset and model distribution** — the weight results above suggest a real lane: a hash-verified, self-describing container for checkpoints and adapters that beats `7z` on every file tried.
- **Sync over slow links** — where a smaller archive finishes transferring before a faster-to-encode one does, *if* the corpus is large enough to amortize neural encode.
- **Agent-queryable archives** — search and semantic query over a cold archive without extracting it. Compression alone fights 40 years of tooling; compression *plus* a queryable receipt is a different thing.

---

## What "holy shit" would take

The headline that would make this undeniable is concrete and unshipped:

```text
Lossless archive, ~10 GB docs+source corpus:
  raw:        10.0 GB
  7z solid:    2.0 GB
  HALO:        0.7 GB   ← 2.8× smaller than 7z, byte-exact, searchable without extraction
```

The path there is not more theory — it's plumbing the already-working neural codec through the full container at real corpus scale, and driving the metadata/index/parity overhead down until the container win survives it. The codec has proven it can beat xz by 3× on text. The weight path has proven a real container can beat every classical tool on real files, byte-exact. The remaining work is making those two facts true *at the same time, in one `.halo` file, on a corpus that matters.*

That's the next post. This one is just the honest starting line.

---

*Draft notes for revision: (1) add a personal hook/opening anecdote up top; (2) decide whether to include the search/query CLI JSON example as a screenshot; (3) the "holy shit" headline table is a target, not a measurement — keep it visually distinct from the verified tables so no reader mistakes it for a result.*
