<div align="center">

# HALO

### The archive as a live object

**An AI-native archive format with typed codec lanes, in-place query, and machine-checkable exactness.**

</div>

---

Classical archives assume the reader is a person restoring files. The heaviest
reader of stored data today is a **program** — a retrieval pipeline, an agent, a
build system — that queries storage far more often than it writes it, and for
which `tar.xz` is a brick: to ask it anything you decompress everything, to trust
it you re-hash everything, to survive one flipped bit you hope.

HALO is built on the opposite contract: **the packed object stays live.** One
sectioned `.halo` container routes each data class to a typed codec lane that
must reproduce input bytes *exactly*, and carries — as first-class sections
beside the payload — full-text and semantic indexes, per-lane SHA-256/Merkle
receipts, Ed25519 signatures, optional AES-256-GCM encryption, and recovery
parity. The neural text lane is driven by **HDET1**, a zero-floating-point,
integer-only transformer whose archives decode *byte-identically* across
compilers and optimization levels — so a neural-compressed archive is not tied
to one GPU or one binary.

## Headline results (pinned corpora & real HuggingFace models, 100% SHA-256 bit-exact)

| What | HALO | Pinned reference | Result |
|---|---|---|---|
| **8B flagship BF16 vault: `Qwen3-8B` + `DeepSeek-R1-0528` Official 5-Model Family** (`Qwen3-8B-Base`, `Qwen3-8B`, `DeepSeek-R1-0528-Qwen3-8B` [2 shards], `Qwen3-Reranker-8B`, `Qwen3-Embedding-8B` [`layers.*`], **80.66 GB** raw) | **39.97 GB** (`--profile checkpoint`, auto-MST `HSN2+HSN3` + cross-shard multi-donor + canonical `model.` prefix, **0 Python**) | `tar + zstd -3` 63.34 GB (−21.47%); DFloat11 (`HSN2`) 53.74 GB (−33.37%) | **50.44% saved (2.02× lossless — 40.69 GB reclaimed)** — **23.37 GB (1.58×) smaller than `tar+zstd`**, **13.77 GB (1.34×) smaller than DFloat11**; `Qwen3-8B` **−58.15%** (`6.86 GB`), `DeepSeek-R1-0528` **−52.29%** (`7.82 GB`), `Qwen3-Embedding-8B` **−49.72%** (`7.61 GB`); full 21-shard `verify` + SHA-256 bit-exact `extract` |
| **#1 trending HF quantized GGUF vault: `Inkling-2-Mini` 3× `Q4_K_M`** (`lmstudio-community` + `Uncensored` + `Unbound`, **52.52 GB** raw) | **19.31 GB** (`--profile checkpoint`, auto-MST `HGN2+HGD2` nibble ZigZag4, **0 Python**) | `tar + zstd -3` 48.99 GB (−6.72%) | **63.24% saved (2.72× lossless — 33.21 GB reclaimed)** — **29.68 GB (2.54×) smaller than `tar+zstd` (9.4× more savings)**; `Uncensored` **17.48 GB → 2.11 GB (−87.9% / 8.27×)**, `Unbound` **17.56 GB → 1.43 GB (−91.9% / 12.29×)**; full `verify` + all-3 SHA-256 bit-exact `extract` |
| **Multi-model BF16 backup: `SmolLM2-135M` family** (Base + SFT + Instruct/DPO, 3 models, **807.2 MB** raw) | **304.15 MB** (`--profile checkpoint`, auto-MST `HSN2+HSN3`, zero Python) | `tar + zstd -3` 631.33 MB; `tar + zstd -19 --long` 487.39 MB; DFloat11 (`HSN2`) 536.53 MB | **62.32% saved (2.65× lossless)** — **2.08× smaller than `tar+zstd`**, **1.76× smaller than DFloat11**; DPO stage compresses **98.54% (68.7×)**; single-model `extract` in 3.9s |
| **4-model mixed BF16 + FP32 backup: `SmolLM2-135M` + SFT + Instruct + FP32 TLDR fine-tune** (**1.345 GB** raw) | **627.38 MB** (cross-dtype `BF16->F32` `HSN3`, **15.4s / 87.5 MB/s** parallel streaming + zero-copy `mmap`); **845.48 MB** with `--parity on` (`LRC(16,12,6)`) | Standalone `HSN2` 984.1 MB; `tar + zstd -3` ~1.05 GB | **53.36% saved (2.14× lossless)**, **4.75× faster** parallel pack (**81 MB/s** unpack); **37.15% smaller than raw even WITH self-healing LRC parity** (repaired 3× 64 KiB burst corruption 100% SHA-256 exact) |
| **Incremental "Git for Model Weights" (`halo append` + `halo lineage`)** (`SmolLM2-135M` 4-checkpoint lineage + dedup copy, **1.614 GB** raw) | **627.27 MB** vault; `append` Instruct = **+3.93 MB** (−98.5%, 68.5×); `append` dedup = **+38 B** in **0.97s**; `halo lineage` in **3.3 ms** (0 B decoded) | Full re-pack or raw copies (1.614 GB) | **Zero-repack incremental append** (copies existing chunks verbatim, auto-discovers `HSN3`/`HGD2` donors across existing vault + Ollama extensionless `sha256-*` GGUF blobs, preserves encryption & LRC parity) |
| **Cross-shard HF vault: 2× sharded SFT + unsharded Instruct** (**538.1 MB** raw) | **182.63 MB** (`--profile checkpoint`, multi-donor `HSN3` in 22.4s) | `tar + zstd -3` 420.9 MB; DFloat11 (`HSN2`) 357.7 MB | **66.06% saved (2.95× lossless)** across shard boundaries; single-model `extract` **6.14s** |
| **Multi-GGUF backup: `SmolLM2-135M` 2× `Q4_K_M` GGUFs** (Base + Instruct, **210.9 MB** raw) | **148.17 MB** (`--profile checkpoint`, auto-MST `HGN2+HGD2` nibble ZigZag4) | `tar + zstd -3` 204.16 MB (−3.2%); `HGN2` standalone 196.70 MB (−6.7%) | **29.75% saved (9.3× more savings than `tar+zstd`)**; cuts **52.7%** off derived `Q4_K_M` GGUF; `verify` 3.96s |
| **Multi-GGUF backup: `SmolLM2-135M` 2× `Q8_0` GGUFs** (Base + Instruct, **289.6 MB** raw) | **212.01 MB** (`--profile checkpoint`, auto-MST `HGN2+HGD2`) | `tar + zstd -3` 274.45 MB (−5.2%); `HGN2` standalone 267.84 MB (−7.5%) | **26.80% saved (5.1× more savings than `tar+zstd`)**; cuts **44.9%** off derived `Q8_0` GGUF; `verify` 5.33s |
| **4-model production BF16 family: `Qwen2.5-0.5B`** (Base + Instruct + Coder + Coder-Instruct, **3.952 GB** raw) | **2,407.73 MB** (`--profile checkpoint`, auto-MST `HSN2+HSN3`) | `tar + zstd -3` 3,078.44 MB; DFloat11 (`HSN2`) 2,621.91 MB | **39.08% saved (1.54 GB reclaimed)**, **671 MB smaller than `tar+zstd`**, **214 MB smaller than DFloat11**; single-model `extract` in 15.0s |
| **Single BF16 model: `SmolLM2-135M`** (269.1 MB `.safetensors`, zero-Python `HSN2` DFloat11) | **178.87 MB** (`10.64 bits/param`) | `zstd -3` 210.45 MB (`12.51 bpp`) | **33.52% saved**, bit-exact SHA-256 restore in 5.0s (54 MB/s) |
| Docs/JSON corpus (3.2 MB, 89 files) | **7,299 B** (`--profile max`: 6,517 B) | `tar.xz -9e` 13,572 B | **1.86× smaller** (max: 2.08×) |
| Versioned repo tree (5.2 MB, 720 files) | **41,851 B** (`--profile max`: 40,948 B) | `tar.xz -9e` 70,240 B | **1.68× smaller** (max: 1.72×) |
| Same docs corpus as a real GNU `gzip -9` `.tar.gz` (320,245 B) | **7,718 B**, restores the identical `.tar.gz` | `tar.xz -9e` of the contents 13,572 B | **41× smaller than the .tar.gz** |
| B5 compressed containers (11 files: tar.gz, zip, docx, jar, zlib, tar; 4.9 MB) | **66,879 B** | `tar.xz -9e` 266,484 B; zip 905,295 B | **4.0× smaller than tar.xz** |
| B3 newer versions, primed with older versions (`--prime`) | **3,646 B** (default `cm3-primed`, live demo run) + 2.45 MB prime the reader holds | unprimed 43,023 B; same tree self-contained `tar.xz -9e` 65,216 B | **91.4% smaller** than unprimed |
| `enwik8` (100 MB Wikipedia, LTCB / Hutter standard) — HCM3 | **19,133,360 B** (1.531 bits/char) | `xz -9e` 24,831,648 B | **22.9% smaller**; HCM2 19,309,846 B; paq8f 18,289,559 B, record phda9 15,242,496 B; built-in prior does *not* help at this size (+11,885 B) |
| Same repo tree with a seekable search index (`--index`) | **52,069 B** (index +24.4%) | `tar.xz -9e` 70,240 B | **1.35× smaller** and searchable in place (~8.8 KB read per query) |
| 195 MB of Linux shared libraries + C++ source (160 files), default profile | **41,740,682 B** (pack 28 min, unpack 13 min on 8 threads) | `tar.xz -9e` 58,386,744 B | **1.40× smaller**; HALO's own x86-64/ARM64 branch filters |
| Same 195 MB set, `--profile hot` | **71,402,398 B** (pack 13 s, unpack 3 s) | `zip -9` 80,712,138 B | **11.5% smaller than zip** |
| `enwik8_100k` — neural lane (`SmolLM2-135M`, `HLN6` pinned) | **16,143 B** | `xz -9e` 33,016 B | **2.045× smaller** |
| `enwik8_100k` — neural lane (`SmolLM2-1.7B-Q4_0`, `HLN7` `--kv-quarot --llm-block 4095`, external GGUF) | **8,763 B** payload (`0.701 bpb`) / **9,637 B** `.halo` (`0.771 bpb`) | `xz -9e` 33,012 B (`2.641 bpb`) | **3.43× smaller** full archive (**3.77×** payload); zero-float CUDA==x86==ARM64 |
| `enwik8_1mb` (1 MB Wikipedia, `SmolLM2-135M`, `HLN7` `--kv-quarot`, external GGUF) | **124,243 B** payload (`0.994 bpb`) / **125,136 B** `.halo` (`1.001 bpb`) | `xz -9e` 290,740 B (`2.326 bpb`) | **2.32× smaller** (RTX 4000: 132s pack / 135s unpack, byte-exact) |
| Qwen3.5-9B Q1_0 GGUF (1.97 GB) | **1,879,605,238 B** | `zstd -19` 1,940,474,280 B | 60.9 MB smaller |
| Full-text query on 130.7 MB corpus | **0.84 % of bytes read** | — | 9.4 ms, no extraction |

The B3/B4 rows come from HCM3 (codec 21 `cm3`, `native/halo_cm3.cpp`), HALO's default integer-only
context-mixing lane. It is chosen per solid group or text chunk only when smaller than every other
candidate. Over HCM2 it adds seven run-collapsed character-category contexts, word-gap and previous-line
token contexts, and count-adaptive SSE with a 31-bit post-map, which is −1.58% on a fixed four-file eval set.
`--profile max` (and `optimize`) also tries codec 23 `cm3-prior`: HCM3 warmed on a pinned 1 MiB
**built-in prior** of public-domain text and a public-domain C header. Provenance, hashes and licenses are in
[`docs/cm3-prior/`](docs/cm3-prior/). It is −2.99% on the eval set and −10.1% on held-out text that is not in the
prior. The prior costs ~13 s and ~430 MiB once per process (pack *and* unpack), so it is not the default.
Golden bitstreams are pinned under GCC and Clang. A bit-exact layout pass (flat state maps, 48-lane AVX2
context predict/update, one fused first-layer mixer pass) made HCM3 1.28–1.36× faster each way with
byte-identical output. Cost: about 0.1–0.15 MB/s each way on one core and up to ~400 MB RAM per stream.
`--profile hot` skips it.
HCM1/HCM2 (codecs 15/18) and their primed streams still decode and remain selectable with `--codec cm` / `--codec cm2`.

Every HALO archive above `verify`s and `unpack`s byte-exactly (100% SHA-256 exact across both the
133.2 GB `Qwen3-8B` / `DeepSeek-R1-0528` / `Inkling-2-Mini` model-weight vaults and the pinned
text/code corpora; see *What is / isn't proven*).
Current B3/B4/B10 measurements are recorded in
[`benchmarks/autoresearch.md`](benchmarks/autoresearch.md). The custom Qwen-text and
large-query rows remain historical results, not fresh reproductions.

## Install (Linux)

One line: builds the engine from source and puts `halo` on your PATH. HALO has **no third-party
dependencies**. Everything (DEFLATE, zstd, xz/LZMA2, SHA-256/512, AES-256-GCM, Ed25519, JSON,
context mixing, integer inference) is implemented in-tree, so a C++20 compiler and CMake are all
you need. The binaries link only libc and libstdc++. No model or GPU is needed for the classical engine:

```sh
curl -fsSL https://raw.githubusercontent.com/thebasedcapital/halo/main/install.sh | bash
```

Then: `halo pack ./any-folder out.halo`.

<details>
<summary>Prefer to build by hand?</summary>

```sh
# 1. Toolchain only (no libraries): Debian/Ubuntu shown
sudo apt-get install -y build-essential cmake git
#   Fedora/RHEL: sudo dnf install gcc-c++ cmake git
#   Arch:        sudo pacman -S base-devel cmake git

# 2. Get the code, build, and put `halo` on PATH
git clone https://github.com/thebasedcapital/halo.git halo && cd halo
cmake -S . -B build/cmake-native
cmake --build build/cmake-native -j --target halo_cli halo_archive_cli halo_container_cli
mkdir -p ~/.local/bin
ln -sf "$PWD/build/cmake-native/halo_cli" ~/.local/bin/halo
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
```
</details>

## Live demo (one command)

```sh
demo/hackathon/run.sh              # ~3 min of live acts: pack, MCP agent reads, --prime, tamper + repair
HALO_DEMO_FAST=1 demo/hackathon/run.sh   # rehearsal without pauses
```

Every number it prints is measured live. Setup and the talk track are in
[`demo/hackathon/README.md`](demo/hackathon/README.md).

## Quickstart (compress anything)

```sh
halo pack    ./my-models/ vault.halo --profile checkpoint   # lossless multi-model BF16/F16/F32/GGUF vault (auto-MST HSN2+HSN3/HGN2+HGD2)
halo append  vault.halo ./new-checkpoint.safetensors        # incremental Git-style delta append (0-repack of existing models, supports Ollama sha256-* GGUFs)
halo lineage vault.halo                                     # <5 ms zero-decode ASCII model lineage tree (--json for CI/agents)
halo extract vault.halo model-instruct.safetensors ./out/   # restore any single model SHA-256 bit-exact
halo pack   ./any-folder out.halo              # compress (auto-picks best classical lane)
halo pack   ./any-folder out.halo --profile hot # fastest path, smaller than tar.xz -9e
halo verify out.halo                            # integrity check (Merkle receipts)
halo pack   ./any-folder out.halo --profile max # smallest: also tries the built-in prior (slower, more RAM)
halo unpack out.halo ./restored                 # byte-exact restore
halo check  out.halo -o ./restored              # will it fit? exact space plan, changes nothing
halo unpack out.halo ./restored --in-place      # archive shrinks as files come out (needs ~output space only)
halo cat    out.halo path/in/archive.txt       # stream one file to stdout

# extras that work out of the box:
halo pack ./docs out.halo --index               # queryable (HIDX4 + BinaryFuse8):
halo query out.halo "some term"
halo pack ./docs out.halo --substr-index        # zero-decode Move-r RLBWT substring index:
halo grep out.halo "exact substring"
halo pack ./docs out.halo --profile agent       # random-access <=256 KiB groups + HIDX4
halo pack ./x out.halo --parity on              # LRC(16,12,6) corruption-repairable
halo pack ./x out.halo --password 's3cret'      # AES-256-GCM encrypted
halo optimize out.halo                          # idle-time re-encode; swaps in only a smaller, fully verified form
halo pack ./v2 out.halo --prime ./v1            # compress against bytes the reader already has (see below)
```

Indexes are opt-in. The compact MAN4/HIDX4 layout (front-coded paths and terms, zstd-19 blocks of
32 KiB) adds about 24% on the pinned corpora. By default the postings budget is 10% of the stored
payload, with pruning that keeps recurring words and identifiers, and per-file SHA-256s are omitted:
reads hash the decoded bytes, and `verify` recomputes the logical root. Use `--file-hashes` to store
them. To allow a larger index budget explicitly:

```sh
halo pack ./docs out.halo --index --index-budget-floor 4096
```

The pack-only option accepts an unsigned decimal byte count and sets the minimum
**budget**, not padding or reserved storage. The actual index can be smaller;
larger indexes can still be pruned. Explicit floors override profile defaults
regardless of argument order. Without this option, existing budgets and the
no-index compression scores are unchanged.

(If you skipped the PATH step, call the binary directly:
`build/cmake-native/halo_cli …`.)

### Already-compressed files: `.tar.gz`, `.zip`, `.docx`, `.jar` and tarballs

HALO recognises gzip, zlib and ZIP content (including `.docx`/`.xlsx`/`.jar`/`.apk`/`.whl`)
and inflates it. It keeps a *recipe* that rebuilds the original compressed bytes exactly, then
compresses the inflated contents with HCM2 (codec 20, `container-cm2`). `unpack` returns the
identical original file, SHA-256 included. HALO's own DEFLATE implementation reproduces zlib (all
1,800 level/window/memLevel/strategy combinations) and GNU gzip `-1/-6/-9` / Info-ZIP output
bit-for-bit from a **3-byte recipe**. Other encoders (7-Zip, pigz, zopfli) use predictive structural replay:
HALO predicts the token stream and stores only the corrections. On B4 that costs 0.7% (pigz -9) to 13.8% (7-Zip)
of the compressed size, down from 13.8–31.1%. Streams it can't model are kept verbatim.

| Real-world input (pinned corpora) | gzip/zip file | HALO before | **HALO now** |
|---|---|---|---|
| B4 docs, GNU `gzip -n -9` `.tar.gz` | 320,245 B | 237,125 B | **7,718 B** (HCM3) |
| B3 repo, GNU `gzip -n -9` `.tar.gz` | 1,091,405 B | 844,653 B | **42,500 B** (HCM3) |
| B4 docs, Info-ZIP `zip -9 -X` | — | 132,277 B | **8,607 B** (HCM3) |
| B4 docs as one plain `.tar` | 3,287,040 B | 64,266 B | **7,719 B** (HCM2; HCM3 eval 6,934 B payload) |
| B3 repo as one plain `.tar` | 5,816,320 B | 968,029 B | **42,426 B** (HCM3) |

A single file up to 8 MiB is now coded as one context-mixing stream instead of independent
chunks. Larger files share context across consecutive ranges of up to 8 MiB each, and repeated
ranges become checked references. The cost is context-mixing speed: packing these inputs takes
minutes, not seconds. `--container-inflated-mib N` (default 64, `0` disables expansion) bounds
how much HALO inflates per container.

### Knowledge packs (`--prime`)

`--prime PATH` (a file or directory, at most 64 MiB) lets HALO compress against
bytes the reader already holds: a previous release, a repo snapshot, an agent's
earlier sessions. The context-mixing model learns the prime first, then codes
the new data (codec 16, `cm-primed`, chosen only when strictly smaller).
Measured on B3: the newer half of the versions (v07–v14) packs to **3,648 B
primed with v00–v06, versus 43,023 B standalone**.

The dependency is never hidden. The archive pins the prime's SHA-256 and byte
count. `unpack`, `verify`, `cat` and `mcp` need the identical prime (`--prime`,
or `HALO_PRIME` for `mcp`), and fail with the required SHA-256 if it is missing
or different. `pack` reports the conditional archive bytes next to the prime
bytes. Directory primes are canonical: for each regular file sorted by relative
path, the path, a NUL, the bytes, and a newline. The model learns the prime once
per process. Each solid group then codes from a private copy of that trained
state (HCP2 stream), so the cost no longer grows with the number of groups:
with a 2.45 MB prime, four groups encode in 38 s instead of 140 s. Learning the
prime still takes ~30 s and ~390 MB, and that cost is paid again on decode. Priming
is therefore an opt-in archival mode, not a default. HCP1 archives from earlier
builds still decode.

### Unpack in place (`--in-place`)

A normal unpack needs room for the archive **and** everything in it. `halo unpack --in-place`
needs room for the output plus one small batch. HALO first copies the archive's metadata into a
journal (`ARCHIVE.halo-hatch`) and checks every payload hash before destroying anything. It then
decodes chunks from the end of the archive down: each batch is written into pre-sized sparse
output files and fsynced, recorded in the journal, and only then cut off the archive with
`truncate`. A batch is 1/64 of the archive, clamped to 1–64 MiB. Every HALO decode unit is
bounded (256 KiB content-defined chunks, solid groups ≤ 8 MiB), so there is no "one huge solid
block" case that has to be refused. When it finishes, the archive and journal are gone, and every
file has been re-hashed against the archive's logical root.

`halo check` prints the exact plan without changing anything: archive bytes, output bytes, free
space, and what a standard versus an in-place unpack needs. `--keep-free SIZE` (default 256 MiB)
is space HALO never uses.

Measured on 195 MB of real data (40 Linux shared libraries plus a C++ tree) on a 260 MiB disk
holding the 117 MB archive (`--profile hot`):

| | Standard unpack | `--in-place` |
|---|---|---|
| Extra space needed (`halo check`) | 204.7 MB, doesn't fit | 79.9 MB, fits |
| Result | Refused with "write failed (disk full?)" | All 160 files byte-identical, logical root verified, 3.4 s |
| `kill -9` at random points (20 trials, 7 killed twice) | n/a | 20/20 resumed to byte-identical output |

Crash safety: an unrecorded batch is still in the archive and is rewritten; a recorded batch that
wasn't yet truncated is truncated on resume. While a journal exists, a normal unpack refuses and
points to `--in-place`. Archives with `--delta` chunks (which decode from other files) are refused.

### Parallel pack and unpack (`--jobs N`)

The default profile codes binaries and large text as independent units: whole-file HCM3 streams for
files up to 8 MiB and range groups of up to 8 MiB for larger files. Each unit runs its entire
candidate competition (HCM3, BCJ-filtered HCM3, zstd, xz) on its own worker, longest first, and the
results are committed in the original order, so **the archive bytes do not depend on the worker
count**. Unpack and `verify` decode the independent chunks of an archive the same way
(`unpack --in-place` keeps its own ordering and ignores `--jobs`).

`--jobs N` (or `HALO_JOBS=N`) overrides the default of `min(CPU threads, available RAM / 700 MiB,
units)`; `--jobs 1` is serial. HCM3 holds roughly 400-650 MB per live stream, so peak memory grows
with the worker count. Model-backed lanes (`llm-ac-det`) always run serially. Encryption salts and
nonces are random, so a `--password` archive differs from run to run at any `--jobs`; its chunk
table and manifest are identical (`tests/parallel/test_parallel_units.py`).

Measured on the 195 MB set above (160 files, default profile, 4 cores / 8 threads): `pack --jobs 1`
and `--jobs 8` produced the same 41,740,682-byte archive (SHA-256 `3aeaa12f…`); `--jobs 8` took
28 min 14 s at 4.3 GB peak RSS. `unpack` took 13 min 13 s at `--jobs 8` (3.8 GB) against 59 min 22 s
at `--jobs 1` (0.7 GB), both byte-identical under `diff -r`.

For executables, the default profile runs HCM3 only on the branch-filtered bytes when a cheap zstd-3
probe shows the filter shrinks the data by at least 1%. Plain HCM3 runs only otherwise. On the
regenerated 195.6 MB set this cut pack work 1.71× by retired instructions (1.84× by cycles) with an
identical archive (`HALO_TRACE_SELECT=1` prints each decision). Of 16 other executables, none changed size.

### Semantic evidence indexes (`--hsem`, `--hsem-mode rabitq2|rabitq1|blockquant2|flyhash|int8`)

With `--codec llm-ac-det2 --hsem` (or `llm-ac-det --hsem`), the same deterministic model pass that compresses the neural payload also pools hidden states into an integer-only per-passage semantic index with line-aligned SHA-256 receipts (`halo semantic` and MCP `semantic_search` / `hybrid_search`). The payload stays bit-identical and decode never reads HSEM.

All four wire formats apply pure-integer ranking (zero floats) and decode transparently:
- **`HSEM2` (`--hsem-mode rabitq2` [default] / `rabitq1`)**: 3-pass exact rational Walsh-Hadamard rotation `P` on `R^576` (dispersing LLM outlier spikes in dims 199/507) + Extended RaBitQ bit-sliced POPCNT scoring (`148 B/passage` for B=2, `76 B/passage` for B=1).
- **`HSEM4` (`--hsem-mode blockquant2`)**: Greedy Hadamard Alignment (GHA) signed-permutation preconditioner + `P` + 2D Block-Sphere Vector Quantization (`p=2, B=2`, `arXiv:2605.19972`, offline 16-centroid 5-fold spherical Lloyd-Max codebook, `148 B/passage` with 18 KiB L1d ADC LUT scoring): `-9.0%` to `-19.6%` lower cosine MSE than `HSEM2 rabitq2` at the same byte budget (`R@10 77.7%` vs `76.1%` on 10K isotropic; matches full `HSEM1 int8` `37.9%`/`31.4%`/`25.3%` R@10 on `enwik8_100k` at `3.89×` smaller vector footprint).
- **`HSEM3` (`--hsem-mode flyhash`)**: rotated sparse `{+1, -1}` FlyHash expansion (`M = 1024`, fan-in `48`, zero multiplies) + `k = 16` winner-take-all packed into **`20 B/passage`** (`28.8×` smaller vector payload than `HSEM1`) with inverted postings and asymmetric weighted integer scoring (`~100M passages/sec` on 10K passages).
- **`HSEM1` (`--hsem-mode int8`)**: legacy centred `int8` vectors (`576 B/passage`).

Measured live with `SmolLM2-135M` on `enwik8_100k` (101 passages, 36 pre-registered queries in `tools/hsem/queries.json`):

| Mode | HSEM section | Full archive | Semantic R@10 (n=24) | Conceptual R@10 (n=12) | All-36 R@10 | All-36 Hit@10 |
|---|---:|---:|---:|---:|---:|---:|
| `HSEM1` (`int8`, 576 B/p) | 66,628 B | 82,912 B | 40.0% | 35.6% | 26.7% | 36.1% |
| `HSEM2` (`rabitq2`, 148 B/p) | **23,400 B** (2.85×) | 39,686 B | **42.1%** | **39.7%** | **28.1%** | 36.1% |
| `HSEM2` (`rabitq1`, 76 B/p) | **16,128 B** (4.13×) | 32,413 B | 41.2% | 38.1% | 27.5% | 36.1% |
| `HSEM3` (`flyhash`, 20 B/p) | **10,472 B** (6.36×) | **26,755 B** | 37.9% (+3.9 vs HRR) | 35.6% | **28.1%** | **38.9%** |

Use `hybrid_search` (fixed-point integer RRF over `HIDX4` + `HSEM`) or `halo grep` (`--substr-index`, zero-decode Move-r RLBWT `HMVR1`) when exact identifier recall is required alongside semantic retrieval.

### Frontier lanes & indexing subsystems (Waves 1–12)

All components below are pure C++20, zero third-party link dependencies, and verified byte-identically across x86_64, AArch64 (`tests/cross/run.py`), and CUDA SM ≥ 7.5:

- **HDET2 / HLN7 (`--codec llm-ac-det2`, `llm-ac-det2-adapt`, `--kv-quarot`, `--device cpu|cuda`)**: batched AVX-512 VNNI / AVX2 / scalar CPU and zero-dependency `dlopen("libcuda.so.1")` VRAM-resident PTX integer `dp4a` GPU deterministic transformer (`HALO_GPU=1` / `HALO_HDET1_KERNEL=cuda`, adaptive 2/3/4-plane `dp4a` + Split-K=4, full GPU-resident 128-bit RMSNorm / QK-Norm / NeoX & interleaved RoPE / KV cache / 128-bit GQA attention / SiLU-Mul, **GPU-resident exact `v4` softmax + `BpeCanonMask` + encode/decode symbol coding with 12 B/slot DtoH**, **GPU-resident QuaRot `H_64/8` `int16` KV cache**, VRAM-aware auto-batching, AVX-512 vectorized `v4` softmax + Barrett divmod + zero-weight skip + RAS prediction-guided top-1 rANS fast-path, zero `libcuda` link dep) with `2^22`/`2^24` rANS, canonical BPE transition masking, O(1) seekable block & byte-range decode, zero-float `int32` online adaptation, speculative block decode, optional QuaRot `H_64/8` `int16` KV-cache (`2.00×` KV RAM/VRAM reduction), and generalized `HWT1`/`llama`/`qwen3` geometry (`Q4_0` & `Q8_0`, `head_dim=64|128`, decoupled `q_dim`, arbitrary GQA ratios, Q19.12 high-dynamic-range norms up to `±524,288` for Qwen3, optional per-head QK-Norm, untied `output.weight`, and zero-float CORDIC RoPE). Measured live on a Quadro RTX 4000 (SM 7.5, `enwik8_100k`, 100% byte-identical payload SHA-256 to CPU):
  - `SmolLM2-135M-Instruct-Q8_0`: **13,020 B** (`12,126 B` payload / `1.0416 bpb`; **`12,455 B` / `0.9964 bpb`** full archive / `0.9266 bpb` payload with `-adapt --llm-block 2048` — sub-1.00 bpb zero-float!) in **`17.49 s`** pack / **`17.53 s`** unpack (`int32` KV, payload SHA-256 `ae093b41…d2f7`) and **`14.86 s`** pack / **`14.84 s`** unpack with **`--kv-quarot`** (`2.00×` smaller KV VRAM, **0 B** size delta, **`6.30×` faster** than Xeon W-2223 AVX-512 VNNI 8T, payload SHA-256 `c1da5b0b…fd32`).
  - `SmolLM2-360M-Instruct-Q8_0`: **11,494 B** (`0.9195 bpb`) in **`34.11 s`** pack / **`34.32 s`** unpack (`int32` KV) and **`29.10 s`** pack / **`29.14 s`** unpack with **`--kv-quarot`**; **`11,030 B` (`0.8824 bpb` full archive / `0.8126 bpb` payload — `2.99×` smaller than `xz -9e` `33,016 B`!)** with `-adapt --llm-block 2048` (`11,031 B` in `64.06 s` with `--kv-quarot`).
  - `Qwen3-0.6B-Q8_0` (`head_dim=128`, `q_dim=2*dim`, NeoX RoPE, QK-Norm, Q19.12 norms up to `192.0`): **14,310 B** (`1.1448 bpb`, **14,125 B** / `1.1300 bpb` with `-adapt`) in **`65.14 s`** pack / **`73.47 s`** unpack (matches pure float32 logits within `0.015` across all 28 layers).
- **HCM4 & HCM5 (`--codec cm4`, `--codec bcj-cm4`, `halo::cm3::encode_cba`)**: pure-integer parameter-free COCOB coin-betting mixer + Fixed-Share (`HCM4`, `-1.58%` on `b3_novel.txt`, `-0.98%` on `enwik8_100k` vs HCM3) and Conic-Lifting $\text{CBA}^+$ (`arXiv:2610.39531`) + 3-rate Fixed-Share bank (`arXiv:2609.20968`) (`HCM5`, bit-identical scalar/AVX-512, beats both HCM3 and HCM4 on versioned JSON `563 B < 564 B < 585 B` and heterogeneous streams `897 B < 899 B < 922 B`).
- **DFloat11 Lossless Weight Coding (`--codec safetensors-weight`, `HSN2`, `arXiv:2504.11651`)**: pure-integer bijective BF16/FP16/FP32 exponent bit-plane isolation + per-stream adaptive static 12-bit rANS / Zstd-19 / raw coding (keeping `HSN1` readable). Achieves **`10.73 bits/param` (`-32.98%`)** on BF16 LLM weights (`86 MB/s` unpack) and **`-16.3%` to `-17.2%`** (`10–11%` smaller than `zstd -19`, up to `186 MB/s` decode) on real trained `F32` LoRA adapters.
- **Zero-decode Length-Capped Move-r RLBWT (`--substr-index`, `HMVR1` flags=3 / legacy flags=1)**: pure-integer SA-IS + single-pass $O(r')$ length-capped Move-r (Brown & Langmead `arXiv:2602.11029`, `28%` faster build and `6.6%` smaller than `a`-balanced on repetitive corpora, `0.72 µs/query` on 3.23 MB B4) for exact `count` and `locate` with zero archive decompression (`halo grep` & MCP `grep_index` / `grep`).
- **LRC(16,12,6) + Deterministic 5-wise ZOR Filters (`--parity`, `--index`, `HZR1` + legacy `HBF3` compat)**: maximally-recoverable local+global GF(256) parity (halves single-chunk repair I/O while tolerating up to 3-chunk bursts) and 1-pass deterministic 5-wise ZOR filters (Limasset `arXiv:2602.03525`, `8.58 bits/key` at 100K keys — `9.7%–22.8%` smaller than `BinaryFuse8` with `0%` peel failure and `0%` false negatives, cutting negative-term `HIDX4` Zstd block inflations by `99.6%`).
- **Open-Closed Syncmer Randstrobe + Ex-FOCuS (`native/halo_sketch.hpp`)**: O(1) amortized integer changepoint polyglot segmentation and open-closed syncmer similarity sketches (`1.0000` byte-0 shift Jaccard on both prose and zero-padded periodic payloads, strict bounded window coverage, `0.83 ms/MB` strided).
- **Exact-integer PGM-Index & LaVector (`native/halo_pgm.hpp`)**: zero-float piecewise linear learned indexes (`2.07×` faster than `std::lower_bound`, wired into `hsem::Pooler` and `hsem::Section::doc_of`) and `HALOLAV1` monotone offset compression (`5.84×` smaller than raw `uint64_t[]`).

### Logical identity and `optimize`

`integrity.logical_root` commits to what the archive *means*: paths, sizes,
original SHA-256s and directories, independent of grouping, order and codecs.
`verify` recomputes it from decoded bytes and reports `logical_root_ok`.
`halo optimize ARCHIVE` unpacks privately, re-packs with the current best
settings plus a solid-group order search, verifies the candidate in full,
requires an identical `logical_root`, and atomically replaces the original only
when the candidate is strictly smaller. On any failure the original is untouched.

### Optional: the deterministic neural lane

```sh
# Fetch the pinned model anywhere; point HDET1_MODEL at it (no hard-coded paths).
export HDET1_MODEL="$HOME/models/SmolLM2-135M-Instruct-Q8_0.gguf"
mkdir -p "$(dirname "$HDET1_MODEL")"
curl -L -o "$HDET1_MODEL" \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
printf '%s  %s\n' 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 "$HDET1_MODEL" | sha256sum -c -

# Explicit deterministic codec (CPU or zero-dep integer dp4a GPU with identical archive SHA-256):
build/cmake-native/halo_archive_cli pack ./text-dir out.halo \
  --codec llm-ac-det2 --model "$HDET1_MODEL" --device cuda --llm-block 1024 \
  --no-index --no-context --parity off
```

**No pin, no claim.** If the model sha256 is not exactly the value above, the
determinism and neural-compression numbers do not apply — and the format enforces
it: `pack` embeds the model's sha256 in the container header and metadata, and
`unpack` re-hashes the model and refuses to decode against any other file
(`decoder model hash mismatch`).

## Use it from an agent (MCP)

Mount a `.halo` as read-only, hash-verified agent memory: `halo mcp` serves it over stdio, and nothing is extracted to disk.

| Tool | What it does |
|---|---|
| `archive_info` | Archive summary: sizes, modalities, codec lanes, capabilities, Merkle root |
| `list_files` | List entries with `glob` / `prefix` filters, paginated |
| `read_file` | Read a file by line range (text) or byte range (base64); every read is SHA-256 checked |
| `search` | Query the archive; uses the in-archive HIDX4 + BinaryFuse8 index when packed with `--index`, otherwise scans decoded text |
| `semantic_search` | Zero-decode passage search with line-aligned SHA-256 receipts (`--hsem`, HSEM1/2/3); `verify=true` checks decoded bytes |
| `hybrid_search` | Fixed-point integer Reciprocal Rank Fusion over `HIDX4` lexical + `HSEM` semantic search |
| `grep` | Regex or literal search (uses zero-decode Move-r `HMVR1` index when packed with `--substr-index`, otherwise scans decoded text) |
| `verify` | Re-check the archive's integrity receipts |

Claude Code:

```sh
claude mcp add halo-notes -- halo mcp /abs/path/notes.halo
```

Any JSON-configured MCP client:

```json
{"mcpServers":{"halo-notes":{"command":"halo","args":["mcp","/abs/path/notes.halo"]}}}
```

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.halo-notes]
command = "halo"
args = ["mcp", "/abs/path/notes.halo"]
```

- Encrypted archives: set `HALO_PASSWORD` in the environment for the password. It stays out of argv.
- Primed archives: set `HALO_PRIME` to the knowledge pack path.
- `search` reports which mode answered: `index` or `scan`.
- Files are also exposed as MCP resources at `halo:///<percent-encoded path>`.
- **Decode budgets.** `HALO_MCP_MAX_DECODE_BYTES` caps the raw bytes a session may
  decode. `list_files` and `read_file` report each file's `decode_unit` (codec,
  `unit_raw_bytes`, `shared_with_files`): one small file in a solid group can cost
  the whole group. Reads, grep, scan-search and `verify` that would exceed the
  remaining budget are refused with the unit size; cached units are free.
  `archive_info` reports `max_decode_bytes` and `bytes_decoded`.
- **Citations.** Text reads return `span_sha256` (SHA-256 of exactly the returned
  bytes) and a `citation_uri` such as `halo:///src/a.py#L10-L20`. `resources/read`
  replays that fragment exactly, and grep matches carry the same URIs.

## Capability matrix

| Capability | Status | Notes |
|---|---|---|
| Byte-exact pack / unpack / verify | **Supported** | SHA-256 + Merkle receipts, per lane |
| Classical lanes (native xz / zstd / csv-column / PNG structure / raw) | **Supported** | smallest verified stream wins; PNG source bytes preserved; all codecs implemented in-tree |
| Recompress gzip / zlib / ZIP (.tar.gz, .zip, .docx, .jar, …) | **Supported** | codec 24 `container-cm3` (20 `container-cm2` still decodes); original container bytes restored exactly; zlib/GNU/Info-ZIP streams via 3-byte recipes |
| Built-in prior (`--profile max`) | **Supported** | codec 23 `cm3-prior`; pinned 1 MiB public-domain prior, SHA-256 `5edf9239…6050`, provenance in `docs/cm3-prior/` |
| Zero third-party dependencies | **Supported** | C++20 stdlib + OS syscalls only; binaries link libc/libstdc++ only |
| Query without extraction (lexical) | **Supported** | MAN4/HIDX4 compact index: +24% on B3/B4, ~8.8 KB read per B3 query; < 1 % of a 130 MB archive |
| Agent access (MCP server, stdio) | **Supported** | `halo mcp`; read-only tools + resources, hash-checked reads, decode budgets, citeable spans |
| Knowledge-pack priming (`--prime`) | **Supported** | codec 16 `cm-primed`; prime pinned by SHA-256; conditional + prime bytes reported |
| Stable logical identity + `optimize` | **Supported** | `logical_root` independent of physical layout; verified, atomic, size-only swap |
| Model programs (HVM1, codec 17 `hvm`) | **Experimental** | archives reference a built-in model by hash, a patch to one, or a fully embedded program; checked against budgets before allocation; HCM1 program runs natively when its hash matches; `--codec hvm` only (never auto-selected) |
| Corruption localization + repair (parity) | **Supported** | `--parity`; names and repairs the bad chunk |
| Encryption (AES-256-GCM, PBKDF2 200k) | **Supported** | `--password`, per-chunk |
| Authenticity (Ed25519 signatures) | **Supported** | `sign` / `verify` over canonical metadata |
| Model pinning (sha256 in header) | **Supported** | enforced at decode |
| Deterministic neural lane (HDET1 / HDET2 / HLN7) | **Supported** | x86_64 CPU/CUDA PTX `dp4a` == static AArch64 (`qemu-aarch64`) bit-identical; verified on `SmolLM2-135M`, `360M`, `1.7B`, and `Qwen3-0.6B` |
| Multi-model weight vaults (`HSN2`/`HSN3`, `HGN2`/`HGD2`, `lineage`, `append`) | **Supported** | Auto-enabled on `halo pack` for ≥2 Safetensors/GGUF files; verified on 133.2 GB (`Qwen3-8B`, `DeepSeek-R1-0528`, `Inkling-2-Mini`); 100% SHA-256 exact |
| Semantic (HRR / HSEM) similarity search | **Experimental** | index is byte-exact; HSEM2–4 (`RaBitQ`, `FlyHash`, `BlockQuant2+GHA`) verified on `enwik8_100k` |
| Archive-level sync (HSY1) | **Experimental** | protocol v2 reconstructs exact archives; regenerate v1 summaries/patches |
| Cross-hardware determinism | **Verified (CI/QEMU + CUDA)** | Bit-identical across x86_64, AArch64, big-endian PowerPC64 (`tests/cross/`, 69/69), `-O3 -ffast-math`, UBSan, and CUDA SM 7.5 → AArch64 |
| POSIX metadata (modes, owners, times, symlinks, hardlinks, xattrs) | **Not supported** | HALO is a byte-exact **content bundle**, not a `tar` replacement |

### Format upgrades

```text
Existing archives -> current reader: readable
New HZD1 metadata / codec 14 HPS1 -> older reader: upgrade required
New HZM3 with logical-root trailer / codec 16 HCP2 / codec 17 hvm / codecs 18-24 -> older reader: upgrade required
HSY1 v1/v2 summary + patch -> regenerate as HSY1SUM3 / HSY1PAT3 (old v2 recompress-zstd19 extents now fail with a regenerate error)
Codecs 4 (llm-ac) / 11 (llm-ac-hrr): retired float-llama lanes, reserved; decode fails with an explicit error
```

Auto metadata uses compact HZM3 where eligible, otherwise schema-dictionary HZD1
when smaller than raw JSON. The frozen dictionary contains schema vocabulary,
not corpus paths or model names. HSY1 v2 preserves physical metadata framing,
literal bytes, offsets and receipts, even when a declared JSON codec label is
stale. It deliberately rejects v1 summaries/patches; its CLI is unchanged.

Codec 14 (`png-structure-xz`, HPS1) replays the original DEFLATE bits, PNG chunks,
IDAT boundaries and checksums, rather than depending on a future zlib encoder
or merely reproducing pixels. HPS1 caps decoded frames and cumulative inflation
work at 256 MiB and uses a single bounded CRC64 XZ stream. These new writers
require upgraded readers; current readers still accept old archive encodings.
Parity-enabled writers now also protect one-chunk archives and trailing
singleton chunks. Repack an older archive to add protection that its writer
omitted; upgrading the decoder cannot recreate absent redundancy.
See [the format and evidence details](benchmarks/autoresearch.md#format-upgrade-contract).

## Why this shape fits an agentic world

- **Background archival compute.** The pinned `enwik8_100k` neural archive is
  2.045× smaller than `xz -9e`; this is not a blanket claim about transcripts or
  high-entropy text. Neural packing pays substantial model-compute cost.
- **Encode once, verify everywhere.** A fleet shares one archive and one sha256;
  bit-identical decode means every machine reconstructs the same bytes.
- **Recall without unpacking.** The in-archive index answers queries reading < 1 %
  of bytes, so an agent consults cold memory without inflating it.
- **Archives that outlive their software.** The neural decoder is a fixed-point
  integer spec with committed tables — no float ABI, GPU driver, or framework
  version can change what the bytes mean.

## Reproduce the determinism result

```sh
HDET1_MODEL="$HOME/models/SmolLM2-135M-Instruct-Q8_0.gguf" \
  bash tests/hdet1-golden/run_matrix.sh
```

Golden hashes, byte-identical across gcc `-O0` / `-O2` / `-O3 -ffast-math` and UBSan:

| Golden | sha256 |
|---|---|
| G1 | `f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc` |
| G2 | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` |
| G3 | `da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde` |

If your hashes differ you are the cross-hardware test matrix: please open an issue
(`https://github.com/thebasedcapital/halo/issues/new?template=hash-mismatch.md`) with your
compiler/arch and the model `sha256sum`.

## Repository layout

| Path | Contents |
|---|---|
| `native/` | C++ implementation — container, archive CLI, codec lanes, HDET1 engine |
| `CMakeLists.txt` | Build for all native tools |
| `tests/hdet1-golden/` | Determinism conformance matrix + golden fixtures |
| `benchmarks/` | Committed verdict files — every experimental claim traces here |
| `benchmarks/corpora/PINNED.json` | sha256-pinned corpora and model |
| `paper/` | `halo-paper.tex/.pdf` (flagship) and `hdet1-paper.*` (companion) |
| `site/` | Project site (GitHub Pages) |
| `demo/` | Runnable demo |

## Honest limitations

- Cryptography (SHA-2, AES-256-GCM, PBKDF2, Ed25519) is now HALO's own code. It passes the official FIPS/NIST/RFC
  vectors and 100,000 AES-GCM + 100,000 Ed25519 differential cases against Python `cryptography`. Valgrind
  secret-taint checks of AES, GHASH, Ed25519 signing and tag comparison report 0 secret-dependent branches or indexes.
  It has **not** had an independent third-party audit.
- SHA-256 runs at ~187 MB/s (AVX2) vs OpenSSL ~249 MB/s on the same core. SHA-NI is dispatched when present but was
  only exercised under QEMU. PBKDF2-200k: 244 ms vs 163 ms. The native strong zstd level is slower than libzstd's.
- Container recompression and whole-file context mixing trade time for size: a 3 MB `.tar.gz` takes ~2 minutes to pack.
- Determinism is executed, not just claimed: HCM3/HPM3/HBP3 goldens are byte-identical on x86_64, AArch64 and
  big-endian PowerPC64 (static builds under QEMU; `tests/cross/`), with i686 unit tests. That work found and fixed
  three 32-bit bugs. It is still emulation, not an independent hardware lab.
- Every untrusted-input decoder is fuzzed (`fuzz/`, ASan+UBSan). The context-mixing targets ran far fewer inputs than
  the byte codecs in the 5-minute campaign, and longer runs are pending.
- Historical neural-kernel throughput was 56.2 tok/s encode / 49.1 tok/s decode
  (AVX-512 VNNI, `HDET1_THREADS=4`). Fresh full B10 pack/unpack took 320.521 /
  506.396 seconds under contention, not a controlled speed result; larger neural
  corpora and historical full-tree B2 remain unproven.
- An in-place query index costs about 24% on small corpora (B3 41,851 -> 52,069 B with `--index`). It still beats
  `tar.xz -9e`, but it is opt-in, and the default index budget prunes rare terms.
- Claims are bounded to the verified model-weight vaults (`Qwen3-8B` / `DeepSeek-R1-0528` 80.66 GB,
  `Inkling-2-Mini` 52.52 GB, `SmolLM2-135M` 1.345 GB), the pinned corpora, and the golden inputs above.

## Benchmark hill-climbing

```sh
bash scripts/autoresearch_setup.sh
bash scripts/hillclimb_baselines.sh
./autoresearch.sh
python3 scripts/autoresearch_extended.py
python3 scripts/hillclimb_suite.py --lane core
python3 scripts/hillclimb_suite.py --lane sync
python3 scripts/hillclimb_suite.py --lane search
python3 scripts/hillclimb_suite.py --lane images
python3 scripts/hillclimb_weights.py --lane all --layout file
python3 scripts/hillclimb_edges.py
# Optional model-backed full B10 and bounded B2-slice archive checks:
bash scripts/autoresearch_setup.sh --neural
python3 scripts/hillclimb_suite.py --lane neural
```

The fast loop scores complete archives on the pinned B3/B4 corpora, with
byte-exact restore, receipt, lexical-query, and corruption-repair gates.
Images, two available GGUFs, eight available LoRA adapters, query, sync, neural
archives and native safety guards run separately. Baseline setup reconstructs
reference revision `aa60a119ab2bac6201f74c198d2ea7ea8684aae6` in `build/`, without
checking out/resetting the worktree, and installs hash-pinned 7-Zip locally.
Run CPU-intensive lanes sequentially.

Fresh retained results: B3/B4 are smaller than all six restored classical
opponents; the eight-image archive is **10,022 B** versus best classical
**10,186 B** (7-Zip), with original source bytes and media metadata unchanged;
ten individual weight archives beat all six installed/restored opponents.
HSY1 summary plus patch is **64,621 B** versus **66,248 B** whole solid archive
and **93,714 B** best measured compressed rsync transfer on pinned B3.
The complete B10 archive is **16,143 B**, not its 15,323-byte neural payload.
These are bounded workload results, not all-paper-benchmark coverage or POSIX
metadata preservation. RAR was unavailable. Original B5, MEG, custom Qwen,
versioned PPM and full-tree B2 prerequisites remain missing.
See [`benchmarks/autoresearch.md`](benchmarks/autoresearch.md) for exact commands,
artifacts, simulated-link B6 timings, rejected experiments and coverage limits.
A completed roundtrip is not automatically a size win; no new iteration cap is
configured.

## Citing

If you use HALO, please cite the paper (`paper/halo-paper.pdf`) and the Zenodo
deposit. A `CITATION.cff` / DOI will be added at release.

## License

MIT — see [`LICENSE`](LICENSE). Security policy in [`SECURITY.md`](SECURITY.md).
