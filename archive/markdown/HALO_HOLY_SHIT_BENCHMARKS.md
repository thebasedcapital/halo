# HALO Holy-Shit Benchmarks

The benchmark that will make `.halo` compelling is **not** merely “beats zip on one tiny file.” It is:

> A `.halo` archive of a real text/code corpus is 2–5× smaller than `tar.xz` / `7z solid`, still lossless, and can search/query the archive without extraction.

That combination is what ordinary users will understand immediately.

Size comparisons must use the size-first archive profile: neural payload plus required container metadata only. Fast-decode token sidecars are useful for UX demos, but they are opt-in overhead and must be reported separately, not counted as holy-shit size-first `.halo` numbers.

---

## Benchmark 1 — Codec-axis: enwik8, but with Qwen

Already measured with GPT-2:

```text
enwik8_1mb:
  xz -9:       290,692 B  = 2.3255 b/B
  zstd -19:    300,067 B  = 2.4005 b/B
  llm-ac gpt2: 149,442 B  = 1.1955 b/B
```

That is already strong: GPT-2 is **1.95× smaller than xz**.

But the model sweep showed Qwen2.5-0.5B destroys GPT-2:

```text
native/halo_archive_cli.cpp:
  gpt2:              1.25 b/B
  gpt2-medium:       1.03 b/B
  Qwen2.5-0.5B:      0.45 b/B
```

Immediate benchmark:

```bash
build/cmake-native/halo_llama_roundtrip encode \
  -m /path/to/qwen.gguf \
  -i benchmarks/enwik8_1mb \
  -o build/enwik8_1mb.hln \
  -ngl 99 --ctx 1025
```

Bounded smoke already passed on `v1.md` with the same Qwen command shape:

```text
v1.md raw=14,013 B
Qwen2.5-0.5B llm-ac=1,025 B = 0.59 b/B
deflate=2,556 B
xz=2,528 B
roundtrip ok
encode=30.4s decode=30.3s
```

### Publish table

| corpus | deflate | zstd-19 | xz -9 | HALO GPT-2 | HALO Qwen2.5-0.5B |
|---|---:|---:|---:|---:|---:|
| enwik8 1MB | 2.846 b/B | 2.401 b/B | 2.326 b/B | 1.196 b/B | target: **<0.8 b/B** |

**Holy-shit threshold:** Qwen on enwik8 below **0.8 b/B**.

Why this matters:

- ~3× smaller than gzip/zip
- ~3× smaller than zstd-19
- ~3× smaller than xz

For lossless text, that is immediately legible.

---

## Benchmark 2 — Real source-code repo, total archive size

This is the benchmark normal developers will care about.

Use source-only trees, no build artifacts:

```text
bench-corpora/
  cpython/
  sqlite/
  redis/
  linux-docs-subtree/
  llvm-project-subtree/
  halo/
```

Baseline commands:

```bash
zip -9 -r repo.zip repo/
tar -cf - repo/ | zstd -19 -T0 -o repo.tar.zst
tar -cf - repo/ | xz -9 -T0 > repo.tar.xz
7z a -mx=9 repo.7z repo/

# Current wired container path: gpt2 llm-ac.
halo pack repo/ repo.halo --profile archive --codec llm-ac --model gpt2 --device cuda
halo unpack repo.halo repo.back
diff -qr repo repo.back

# Target headline path once Qwen is wired into the container codec.
halo pack repo/ repo-qwen.halo --profile archive --codec llm-ac --model Qwen/Qwen2.5-0.5B --device cuda
```

### Publish table

| repo | raw | zip -9 | tar.zst -19 | tar.xz -9 | 7z solid | `.halo` | win vs best classical |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPython source | X | X | X | X | X | X | target: **2× smaller** |
| SQLite source | X | X | X | X | X | X | target: **2× smaller** |
| Redis source | X | X | X | X | X | X | target: **2× smaller** |
| HALO repo | X | X | X | X | X | X | target: **beats tar.xz** |

**Holy-shit threshold:** `.halo` beats `7z` solid / `tar.xz` by **2×+** on at least two real repos.

Why this matters: people do not care that the codec beats xz in isolation if the container loses from overhead. The `.halo` file itself must win.

---

## Benchmark 3 — 100 versions of a codebase

This is where `.halo` can look magical because CDC + content addressing should beat normal archives.

Create corpus:

```bash
mkdir bench-corpora/cpython-versions
# download/copy 20–100 tagged CPython releases:
# cpython-3.9.0/
# cpython-3.9.1/
# ...
# cpython-3.12.0/
```

Compare:

```bash
zip -9 -r cpython-versions.zip cpython-versions/
tar -cf - cpython-versions/ | zstd -19 -T0 -o cpython-versions.tar.zst
tar -cf - cpython-versions/ | xz -9 -T0 > cpython-versions.tar.xz
7z a -mx=9 cpython-versions.7z cpython-versions/
halo pack cpython-versions/ cpython-versions.halo --profile archive --codec llm-ac
```

### Publish table

| corpus | raw | zip | tar.zst | tar.xz | 7z | `.halo` | exact dedup removed | win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 CPython releases | X | X | X | X | X | X | X GB | target: **3–10× vs tar.xz** |

**Holy-shit threshold:** `.halo` is **3×+ smaller than 7z solid** on many versions.

Why this is powerful: solid compressors compress repeated text across the stream, but content addressing can dedup repeated chunks globally and explicitly. If HALO also LLM-codes the unique chunks, this should be its best mainstream demo.

---

## Benchmark 4 — Massive docs / markdown / JSON corpus

This is the user-facing archive case.

Corpus examples:

```text
docs-corpus/
  all project READMEs from top 10k GitHub repos
  markdown docs
  API reference docs
  JSONL logs
  package metadata
  StackOverflow export sample
```

Good public-ish corpora:

- GitHub README dump
- arXiv metadata JSON
- npm package metadata
- documentation folders from many repos
- Wikipedia XML slices
- Common Crawl WARC text extraction

Bench:

```bash
halo pack docs-corpus docs.halo --codec llm-ac --model Qwen/Qwen2.5-0.5B --device cuda
tar -cf - docs-corpus | zstd -19 -T0 -o docs.tar.zst
tar -cf - docs-corpus | xz -9 -T0 > docs.tar.xz
7z a -mx=9 docs.7z docs-corpus
```

### Publish table

| corpus | raw | zip | zstd-19 | xz -9 | 7z | `.halo` | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| GitHub READMEs | X | X | X | X | X | X | target: **10–20× raw** |
| JSON metadata | X | X | X | X | X | X | target: **5–15× raw** |
| docs folders | X | X | X | X | X | X | target: **10×+ raw** |

**Holy-shit threshold:** `.halo` is **2–4× smaller than xz/7z** on a multi-GB text corpus.

Why this matters: this is the storage/distribution niche where slow neural decode is acceptable.

---

## Benchmark 5 — Search without decompression

This is the killer feature beyond size.

Task:

```text
Given a 5–50GB archive of docs/source, find files/chunks relevant to:
  "where does the project define checkpoint recovery?"
  "AES-GCM per-chunk encryption"
  "dataset label normalization"
  "CUDA memory allocator failure"
```

Baselines:

```bash
# classical path
time tar -xf corpus.tar.xz -C /tmp/extracted
time grep -R "checkpoint recovery" /tmp/extracted

# halo path
time halo search corpus.halo "checkpoint recovery"
time halo query corpus.halo "where does the project define checkpoint recovery?"
```

### Publish table

| task | archive | bytes read | time to first result | total time | extraction needed |
|---|---|---:|---:|---:|:---:|
| text query | tar.xz | full archive | minutes | minutes | yes |
| text query | `.halo` | tail index + matching chunks | seconds | seconds | no |

**Holy-shit threshold:**

- `.halo search` / `.halo query` returns useful results in **<1s–5s**
- classical archive requires full extraction or full scan
- `.halo` reads **<1%** of archive bytes

Why this matters: compression alone fights 40 years of tooling. Compression + agent-queryable archive receipts are qualitatively different.

---

## Benchmark 6 — Send over slow link wall-clock benchmark

This is how to sell compute-for-size.

Scenario:

```text
Upload a 10GB text/code/docs corpus over:
  10 Mbps link
  50 Mbps link
  100 Mbps link
```

Formula:

```text
total time = encode time + upload time + decode time
```

Compare:

- raw
- zip
- tar.zst
- tar.xz
- `.halo`

### Publish table

| method | archive size | encode time | transfer @10Mbps | decode time | total |
|---|---:|---:|---:|---:|---:|
| tar.zst | X | X | X | X | X |
| tar.xz | X | X | X | X | X |
| `.halo` | X | X | X | X | target: **wins at slow link** |

**Holy-shit threshold:** `.halo` has lower total wall-clock than xz/zstd at 10–50 Mbps despite slow neural coding.

Why this matters: users forgive slow encode if the total transfer finishes sooner.

---

## Benchmark 7 — Model/dataset archive benchmark

This is the big niche if done right.

Corpus:

```text
ml-dataset/
  labels.jsonl
  captions.txt
  metadata.parquet/json/csv
  prompts/
  configs/
  train/validation splits
  duplicate/near-duplicate text
```

For images/media, do **not** claim lossless neural magic yet unless fidelity ladder is implemented. But for text-heavy datasets, HALO should shine.

Bench:

```bash
halo pack ml-dataset dataset.halo --profile dataset --codec llm-ac --index hrr
halo verify dataset.halo
halo search dataset.halo "samples mentioning retinal hemorrhage"
```

Publish:

| dataset | raw | tar.zst | tar.xz | `.halo` | search works without extraction | contract |
|---|---:|---:|---:|---:|:---:|---|
| captions+metadata | X | X | X | X | ✓ | exact text |
| code+configs | X | X | X | X | ✓ | exact text |

**Holy-shit threshold:** smaller than xz and queryable.

---

## Benchmark 8 — Corruption recovery demo

This is not about size; it is about archive credibility.

Test:

```bash
halo pack corpus corpus.halo --profile archive --parity 10%
cp corpus.halo damaged.halo
# flip random bytes in one chunk
halo verify damaged.halo
halo repair damaged.halo repaired.halo
halo unpack repaired.halo out
diff -qr corpus out
```

Publish:

| archive | corruption | verify localizes chunk | repair succeeds | unpack exact |
|---|---:|:---:|:---:|:---:|
| zip | 1 flipped region | weak | usually no | maybe no |
| tar.xz | 1 flipped region | no useful chunk map | no | no |
| `.halo` | 1 flipped chunk | ✓ | ✓ | ✓ |

**Holy-shit threshold:** damaged `.halo` repairs and extracts byte-exact while `.tar.xz` fails whole-stream decode.

This sells the integrity layer.

---

## Benchmark 9 — Honesty-contract demo

This is how `.halo` avoids being dismissed as “AI zip hallucination.”

Command:

```bash
halo pack corpus corpus.halo --contract text=exact metadata=preserved images=exact
halo verify corpus.halo
halo inspect corpus.halo --contract
```

Publish output:

```yaml
contract:
  text: exact
  images: exact
  metadata: preserved
  model_hash: ...
  chunk_merkle_root: ...
  verification_receipts:
    - sha256 tree verified
    - model pin verified
    - all decoded files byte-identical
```

Then intentionally try a mismatched model:

```bash
halo unpack corpus.halo --model wrong-model
```

Expected:

```text
error: model hash mismatch; refusing decode
```

**Holy-shit threshold:** `.halo` fails closed when model differs. This counters the main fear.

---

## Benchmark 10 — One-file marketing demo

Make a single page:

```text
Input directory:
  1GB source/docs/wiki/json corpus
```

Show:

```text
raw:       1.00 GB
zip -9:    310 MB
zstd -19:  250 MB
xz -9:     230 MB
7z:        220 MB
.halo:      70 MB
```

Then:

```bash
halo search corpus.halo "where does it discuss memory corruption?"
# returns results without extracting
halo unpack corpus.halo out
sha256-tree corpus out
# exact match
```

That is the “holy shit” moment.

---

## Exact acceptance bars

For `.halo` to feel undeniable:

### Codec layer

On `enwik8_1mb`:

```text
HALO Qwen <= 0.8 b/B
xz -9     ~2.3 b/B
```

Win: **~3× smaller than xz**.

### Source code

On real code corpora:

```text
HALO Qwen <= 0.7–1.0 b/B
xz/7z      ~1.5–3.0 b/B
```

Win: **2×+ smaller than best classical**.

### Whole container

On real multi-file text/code/docs trees:

```text
.halo total archive <= 50% of tar.xz / 7z solid
```

Win: **2×+ smaller after all overhead**.

### Versioned trees

On many versions of same repo:

```text
.halo total archive <= 25–35% of tar.xz / 7z solid
```

Win: **3–4×+ smaller**.

### Search

```text
halo search reads <1% archive bytes
halo search returns first result in <5s
classical archive requires extraction or full scan
```

Win: qualitative, not just quantitative.

### Integrity

```text
model mismatch: refused
corrupt chunk: localized
parity enabled: repaired
decoded tree: sha256-identical
```

Win: trust.

---

## Run next, in order

### 1. Qwen enwik8

```bash
build/cmake-native/halo_llama_roundtrip encode \
  -m /path/to/qwen.gguf \
  -i benchmarks/enwik8_1mb \
  -o build/enwik8_1mb.hln \
  -ngl 99 --ctx 1025
```

This is the fastest way to get a new headline number.

### 2. Build a 10–100MB source corpus

```bash
mkdir -p benchmarks/corpora/source-mix
cp -r src tests benchmarks/corpora/source-mix/halo
# add CPython/SQLite/Redis source-only trees
```

Then:

```bash
halo pack benchmarks/corpora/source-mix source-mix.halo \
  --profile archive \
  --codec llm-ac \
  --model Qwen/Qwen2.5-0.5B \
  --device cuda

tar -cf - benchmarks/corpora/source-mix | zstd -19 -T0 -o source-mix.tar.zst
tar -cf - benchmarks/corpora/source-mix | xz -9 -T0 > source-mix.tar.xz
7z a -mx=9 source-mix.7z benchmarks/corpora/source-mix
```

This proves whole-container viability.

### 3. Versioned repo corpus

Use 20–50 releases of CPython, SQLite, or a docs-heavy project.

This is likely the first container benchmark where `.halo` can look absurdly good.

### 4. Search demo

Once `.halo` has HRR/full-text index wired into CLI:

```bash
halo search source-mix.halo "model hash mismatch"
halo search source-mix.halo "chunk parity recovery"
halo search source-mix.halo "AES GCM"
```

Show no extraction.

---

## Current biggest risk

Right now, the container benchmark shows:

```text
halo pack without llm-ac loses badly to tar.xz
```

So the benchmark that matters is **not** another standalone `.halo1` codec file. It is:

```text
halo pack real-dir --codec llm-ac --device cuda
```

If full `.halo` with LLM-AC beats `tar.xz` / `7z` after metadata/index overhead, people will care.

If only standalone `halo_llama_roundtrip` wins, it remains a cool codec demo.

---

## Final target headline

```text
Lossless archive benchmark, 10GB docs+source corpus:

raw:        10.0 GB
zip -9:      3.1 GB
zstd -19:    2.5 GB
xz -9:       2.2 GB
7z solid:    2.0 GB
HALO:        0.7 GB

HALO is 2.8× smaller than 7z, verifies byte-exact,
and answers semantic searches without extraction.
```

That is the “holy shit for everyone” benchmark.
