# HALO — Holographic Archive with Learned Optimization

**Version:** 0.1 draft
**Status:** Design specification
**One-liner:** An AI-native archive format that compresses residuals against a shared frozen foundation model, exposes a truncatable fidelity ladder, embeds a queryable holographic index, and declares its fidelity guarantees as machine-verifiable contracts.

---

## 1. Design Principles

1. **Compression is prediction.** The entropy coder codes residuals against a frozen model's probability distribution, not against a dictionary built from the file itself.
2. **One container, many profiles.** No format-family fragmentation (`.datagrove`, `.mindpack`, etc.). One container, profile flags in the header.
3. **Fidelity is a dial, declared as a contract.** Never a silent lossy/lossless binary. Every archive carries a machine-verifiable statement of what it guarantees.
4. **Honesty labels on everything generative.** A reconstruction is never presented as an original without verification metadata. No hallucination-with-a-checksum sold as lossless.
5. **Physics is respected.** Random/high-entropy data is not compressible. Neural decode is slower than zstd, not faster. Claims in this spec are bounded by information theory, not marketing.

---

## 2. Container Layout

```text
HALO Container
├── Header
│   ├── magic bytes ("HALO"), format version
│   ├── model hash (SHA-256 of quantized reference model)
│   ├── inference spec version (integer-op level)
│   ├── profile flags
│   └── block map offset
├── Contract Block            ← §7
├── Manifest
│   ├── file tree, MIME/modality tags
│   ├── timestamps, permissions, provenance
│   └── per-file: codec layer, fidelity level, chunk refs
├── Chunk Store
│   ├── content-addressed chunks (CDC, ~64KB–1MB)
│   ├── per-chunk: modality tag, codec id, fidelity level
│   ├── parity/recovery chunks (Reed–Solomon)
│   └── encrypted chunks (AES-256-GCM, per-chunk keys)
├── Cross-Modal Context Block  ← §6
├── Trailing Index             ← §5
│   ├── hypervector store (HRR bundle per directory/file)
│   ├── coarse embedding table (chunk → embedding)
│   └── full-text index (optional)
└── Integrity
    ├── Merkle tree over chunks
    ├── signatures
    └── contract verification receipts
```

- **Content addressing:** every chunk keyed by hash → exact dedup across the entire archive for free. Content-defined chunking (FastCDC-style) so insertions don't shift all boundaries.
- **Trailing index is mmap-able:** search a cold archive by reading only the tail.
- **Escape hatches everywhere:** any chunk may be coded with plain zstd (codec id 0) when the neural prior loses.

---

## 3. Layer 1 — Neural Entropy Coding (text, code, structured data)

The engine. This is where the ratios come from.

### 3.1 Reference Model

- Frozen ~1–3B parameter model, int8 quantized, pinned by SHA-256 in the header.
- **Deterministic integer-only inference spec.** Bit-exact decode across hardware is non-negotiable — the spec defines inference at the integer op level (the way JPEG defined the DCT), not "run llama.cpp and pray." Float nondeterminism is the single biggest engineering risk in this format.
- Fallback tier: a ~100M model profile for CPU-only decode at worse ratios.
- Model weights are a shared system dependency (~1GB), installed once, referenced by hash by every archive.

### 3.2 Coder

- rANS (range asymmetric numeral system) coder against the model's next-token distribution.
- Per-chunk entropy probe at encode time: if the model prior loses to zstd (already-compressed data, ciphertext, random bytes), the chunk falls back to codec 0. Decided per chunk, recorded in chunk metadata.

### 3.3 Expected Performance (honest numbers)

| Data | vs zip/gzip | Basis |
|---|---|---|
| English text | ~5–10× smaller | LLM arithmetic coding reaches ~0.4 bits/byte vs gzip's ~2.6 |
| Source code | ~5–10× smaller | Same mechanism; code is highly predictable |
| Already-compressed / random | no gain | Information theory; zstd fallback |
| Camera RAW (lossless) | ~2–3× over existing lossless codecs | Sensor noise dominates and is incompressible |

**Measured (2026-07-06, gpt2-124M float32, RTX 4000, hash-verified round trip):**

| Corpus | Raw | LLM-AC | bits/byte | Best classical | LLM ratio |
|---|---|---|---|---|---|
| v1.md (prose) | 11,987 B | 1,185 B | **0.79** | xz 1,848 B (6.49×) | **10.12×** ✓ |
| src_corpus.txt (code) | 64,027 B | 10,832 B | **1.35** | xz 14,156 B (4.52×) | **5.91×** ✓ |

Base gpt2 already clears the 5–10× claim on prose and beats xz on code despite not being code-trained. Roadmap item 1 (credibility gate) is passed.

Decode speed: **MB/s (GPU forward pass), not GB/s.** HALO trades decode compute for size. This is the correct trade for archival, datasets, cold storage, and slow links — and the wrong trade for "unzip now on a potato."

---

## 4. Layer 2 — Fidelity Ladder (media)

A truncatable pyramid. Chop the file at any layer boundary; it still decodes.

| Level | Contents | Guarantee |
|---|---|---|
| L0 | Semantic latent: diffusion latent + seed + conditioning | Perceptually plausible reconstruction (~1000:1 class ratios). **Generative — labeled as such.** |
| L1–L3 | Residual pyramids coded against the reconstruction below; each layer roughly halves error | Bounded perceptual error (e.g., LPIPS threshold declared in contract) |
| L4 | Exact residual | Bit-exact lossless, hash-verified |

- One archive serves thumbnail, preview, streaming, and archival from the same bytes.
- **Every L0-only reconstruction carries a mandatory honesty label** (`reconstructed: true`, confidence, allowed-deviation class) and a perceptual-hash verification record. The format cannot silently substitute a plausible fake for an original.
- Generative-only storage (AURA's "Mode 3": store a description, regenerate the asset) is permitted as a profile but is classified as **generation, not compression** — the contract must declare `original: unrecoverable`.

---

## 5. Layer 3 — Holographic Query Index

Search the archive without decompressing it.

- Every chunk gets an embedding (small multimodal encoder, also hash-pinned).
- Per-file and per-directory **HRR bundles**: role–filler binding `chunk_pos ⊛ content_vec`, superposed with majority-rule bundling into a fixed-width hypervector.
- **Query path:** embed the query → unbind against the bundle → cleanup against the chunk embedding table → decode only matching chunks.
- Fixed footprint regardless of archive size; degrades gracefully under capacity overload — acceptable because this is a *routing* structure, never the data of record.
- Optional exact-recall tier: conventional ANN index (HNSW) in the trailing section for archives where recall matters more than footprint.

Result: `halo search archive.halo "foundation design section"` touches the mmap'd tail plus a handful of chunks, not the archive body. `halo query archive.halo "where is checkpoint recovery defined?"` is the agent-facing wrapper: exact hits, HRR routing hits, contract, integrity/model receipts, and bytes-consulted accounting in one JSON response.

---

## 6. Cross-Modal Conditioning

(The one idea worth keeping from AURA.)

- The archive maintains a **shared context block**: text content, captions, structure, and metadata that condition the media codecs' priors.
- Example: HTML/CSS describing a "blue button" conditions the image model encoding the screenshot containing it → cheaper residual.
- Implemented as prefix conditioning tokens fed to each modality's coder; the context block itself is Layer-1 coded.
- Strictly optional per profile; adds encode cost, never decode ambiguity (conditioning is stored, not inferred).

---

## 7. Compression Contracts

(The best idea from the OCA doc, promoted to a first-class format feature.)

Every archive carries a declared, machine-verifiable contract block:

```yaml
contract:
  text: exact                     # hash-verified
  images: perceptual              # LPIPS < 0.05, verified at encode
  audio: perceptual               # PEAQ threshold
  metadata: stripped              # GPS/EXIF removed
  faces: exact-region             # region masks preserved at L4
  model_behavior: task-preserving # < 0.5% benchmark drift, eval receipt attached
  generative_layers: labeled      # no unlabeled L0-only content
```

- Contracts are **verified at encode time** and the verification receipts (hashes, metric scores, eval fingerprints) are stored in the Integrity section.
- Decoders MUST surface the contract before extraction. A viewer opening an L0-only image shows the honesty label.
- **Task-preserving** is a recognized contract type: the distortion metric is "does the downstream model make the same decisions," measured against a declared eval set — a legitimately different rate–distortion objective from human perception, and the right one for training-data archives.
- Contracts kill the failure mode where someone compresses medical scans generatively and later shrugs. The archive itself testifies to what it promised.

### 7.1 Semantic-Equivalence Boundary

"Semantic mode" for text (restore equivalent content, not exact bytes) is **excluded from v0.1**. There is no defined, verifiable equivalence judge; without one, the contract is unenforceable. Revisit when a pinned, deterministic equivalence model can serve as the judge — until then, text is exact or it isn't stored.

---

## 8. Profiles

One container, profile flags — not a format family.

| Profile | Tuning |
|---|---|
| `archive` | L4 everywhere, full parity, full index |
| `dataset` | Task-preserving contract; canonical-sample + variation-recipe dedup for near-duplicates; rare/edge samples pinned to L4; labels always exact |
| `media` | Fidelity ladder, perceptual contracts, streaming-friendly chunk order |
| `checkpoint` | Base model + fine-tune deltas + quantization recipes; optimizer state optional |
| `preview` | L0 + index only; tiny, explicitly generative |

Near-duplicate dedup (semantic/visual, beyond exact chunk dedup) is profile-scoped and always contract-declared, since collapsing near-duplicates is lossy by definition.

---

## 9. Integrity, Recovery, Encryption

- **Merkle tree** over all chunks; corruption localizes to a chunk, not the archive.
- **Reed–Solomon parity chunks** (rate configurable per profile) → partial recovery instead of "cannot open file."
- **Encryption: boring on purpose.** AES-256-GCM per chunk, standard KDF, per-layer keys enabling selective sharing (share the anonymized layer, withhold the identity layer — one archive, multiple keys, multiple visible surfaces).
- Explicitly rejected: "latent-space encryption" / wrong-password-yields-plausible-file schemes. Honey encryption is a niche construction that is brutally hard to get right; a codec spec is the wrong place to invent cryptography. Novel crypto is a liability, not a feature.

---

## 10. Explicit Non-Goals & Known Costs

- **Not faster than zip.** Decode is a neural forward pass. GB/s extraction claims are physically inverted.
- **Not magic on RAW/noise/ciphertext.** High-entropy content passes through the zstd fallback.
- **Not dependency-free.** The pinned reference model (~1GB) is a permanent shared dependency and a versioning commitment: once an archive is written against model hash H, H must remain obtainable forever. Model registry + hash pinning is part of the ecosystem spec.
- **Not universal on day one.** Zip's 35-year moat is ubiquity and simplicity. HALO targets the niche where the trade flips: storage/bandwidth expensive, compute cheap — archival, dataset distribution, cold storage, sync over slow links.
- **Build-tooling concerns are out of scope.** node_modules regeneration, snapshot timelines, VCS-style branching: solved elsewhere (package managers, restic/borg, git). HALO interoperates; it does not absorb.

---

## 11. Roadmap

1. **Prototype A (Layer 1):** rANS coder against a small pinned model's logits; benchmark vs zstd/xz on real text and code. *This is the credibility gate — everything else is architecture until these numbers exist.*
2. **Prototype B (Layer 3):** HRR bundle index over a chunked corpus; measure recall vs capacity load.
3. **Deterministic inference spec:** integer-op-level definition + cross-hardware bit-exactness test suite. Hardest engineering problem in the format; schedule accordingly.
4. **Fidelity ladder** on images (latent + residual pyramid + contract verification).
5. **Container assembly:** manifest, contracts, Merkle/parity, CLI (`halo pack / unpack / search / query / verify`).
6. **Container-level benchmark:** pack real multi-file project directories and compare whole-archive size against `zip -9`, `tar.zst`, `tar.xz`, and `7z`. This is a different axis from the codec bench (§11.1) — it's where CDC dedup wins on duplicate assets and near-identical files in ways per-file codec numbers hide.

### 11.1 Benchmark Protocol — Two Axes

HALO competes on two axes that zip bundles into one name; benchmark them separately.

**Codec axis** (per-chunk compression engine):

- Baselines: deflate (= zip's engine), zstd -19, xz/LZMA2 (= 7z's engine). rar omitted: proprietary, and bounded above by xz.
- Reference corpus: first 1MB of enwik8, so numbers are comparable to published neural-compression results. Local corpora (src, docs) secondary.
- Metric of record: **bits/byte**. Ratio is derived; report both.

**Container axis** (archive format):

- Baselines: zip (flat central directory), tar.zst / tar.xz (concatenate-then-compress), 7z (solid mode = the strongest classical cross-file dedup).
- Test inputs: real project directories with natural duplication (repeated assets, vendored deps, near-identical checkpoints).
- HALO advantages measured here: CDC content-addressed dedup, per-chunk codec selection, index/contract overhead honestly included in total size.
- Note: tar itself compresses nothing; tar.zst's weakness is that dedup only happens within the compressor window, while content addressing dedups across the entire archive regardless of distance.

---

## Appendix: Provenance of Ideas

| Component | Source |
|---|---|
| Neural entropy coding, deterministic inference spec, fidelity ladder, HRR index, zstd fallback | HALO (this conversation's original design) |
| Compression contracts, task-preserving distortion, honesty labels, layered sharing/redaction | OCA doc (best ideas extracted) |
| Cross-modal conditioning | AURA doc (sole surviving claim; speed/ratio/crypto claims rejected on physics) |
