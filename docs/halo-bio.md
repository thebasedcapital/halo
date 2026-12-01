# Why Biology AI Still Runs on 1990s Gzip Text Files (and How HALO-Bio Beats `zstd -19` by 2–4×)

If you've ever wondered what data actually feeds biological AI models like AlphaFold, ESM, OpenFold, Protenix, scVI, or Geneformer, the surprising answer is mostly **giant ASCII text files wrapped in `gzip`** — file formats designed in the 1990s.

Open them up and they look very familiar to any software engineer:

| Biology AI File | What it actually is (in plain software terms) | Typical size & pain point |
|---|---|---|
| **3D Protein Structures** (`.cif` / `.pdb` / `.cif.gz`) | A text table of 3D coordinates (`x, y, z` to 3 decimal places) + confidence score, one line per atom. | Millions of structures stored as static `.gz` blobs; querying 50 residues means decompressing the whole file. |
| **Single-Cell Matrices** (`.mtx` / `.mtx.gz`) | A sparse integer matrix saved as millions of ASCII lines of `row column count`, where ~65% of counts are `1`. | Massive `.mtx.gz` files; pulling a subset of cells or genes forces a full sequential gunzip. |
| **Multiple Sequence Alignments** (`.a3m` / `.sto` / `.sto.gz`) | A big 2D ASCII grid of single-letter amino acid codes stacked vertically so models see which positions evolve together. | Horizontal `gzip` misses vertical column homology; subsampling top-K sequences still requires full decompression. |

Because these datasets live inside plain `gzip` blobs, labs pay twice:
1. **Wasted storage & bandwidth:** Generic compressors treat structured coordinates, sparse count matrices, and column-aligned grids as opaque text streams.
2. **No random access:** You can't pull a protein chain/residue slice, a cell range, or top-100 MSA sequences without unpacking the entire file from byte 0.

**HALO-Bio** adds lossless, directly queryable codecs for all three — alongside existing genomics codecs (`FASTQ`, `VCF`, `BED/GTF`, `SAM/BAM`) — inside a single zero-dependency, pure-integer C++20 binary (`ldd` links only `libc`/`libstdc++`, zero `float`/`double` instructions in any codec).

---

## Benchmarks on 15 Real Public Bio-AI Datasets

Every benchmark below was verified end-to-end on real public datasets from **AlphaFold DB v6**, **RCSB PDB**, **10x Genomics**, **OpenFold**, **Protenix**, and **Pfam**. Every single file beats both `gzip -9` and `zstd -19` and round-trips **100% SHA-256 bit-identical** — including exact byte-for-byte replay of `.cif.gz`, `.mtx.gz`, and `.sto.gz` inputs.

### 1. 3D Protein Structures (`HPD1` — `.cif`, `.pdb`, `.cif.gz`, `.pdb.gz`)

```text
AlphaFold DB v6 Human BRCA1 (14,550 atoms, 1.73 MB raw)
raw .cif    ████████████████████████████████████████  1,725 KB  (1.00x)
gzip -9     ████████▎                                   355 KB  (4.86x)
zstd -19    ██████▎                                     269 KB  (6.41x)
HALO HPD1   ██▋                                         113.5 KB (15.2x lossless · 3.13x < gzip · 2.37x < zstd)
```

- **RCSB `7b3b.cif.gz`:** **2.74× smaller** than the original `.cif.gz`, storing only **49 bytes** of deflate replay metadata to reproduce the exact original `.cif.gz` SHA-256.
- **AlphaFold TP53 `.pdb`:** **2.87× smaller** than `gzip -9` (`19.6 KB`, exact byte/EOF restoration).
- **Multi-Model Conformational Ensembles (2D Spatiotemporal Parallelogram Deltas + Periodic Topology Dedup):** Automatically aligns blocks to `MODEL` boundaries and picks the lowest-entropy pure-integer predictor (`(c[m][i]-c[m][i-1]) - (c[m-1][i]-c[m-1][i-1])`) across conformations — crushing real RCSB NMR / ensemble datasets **3.40×–3.99× smaller than `.pdb.gz`/`.cif.gz`** (`16×–17.5×` lossless, 100% SHA-256 exact `.gz` replay):
  - `1d3z.cif.gz` (10-model Ubiquitin, `1.12 MB` raw / `272 KB` `.gz`) → **`68.0 KB`** (**3.99×** < `.gz`, **2.15×** < `zstd -19`)
  - `2k39.cif.gz` (116-model Ubiquitin, `12.43 MB` raw / `2.75 MB` `.gz`) → **`709 KB`** (**3.87×** < `.gz`, **2.14×** < `zstd -19`)
  - `2k39.pdb.gz` (116-model Ubiquitin, `11.63 MB` raw / `2.34 MB` `.gz`) → **`689 KB`** (**3.40×** < `.gz`, **1.56×** < `zstd -19`)
  - `1xqq.pdb.gz` (128-model Ubiquitin, `12.82 MB` raw / `2.84 MB` `.gz`) → **`775 KB`** (**3.66×** < `.gz`, **1.56×** < `zstd -19`)
  - `2n0a.cif.gz` (10-model α-Synuclein fibril, `1.89 MB` raw / `418 KB` `.gz`) → **`113.6 KB`** (**3.68×** < `.gz`, **2.50×** < `zstd -19`)
- **Live slice query:** `halo bio-query --region A:100-102` decodes **1 / 4 blocks** without unpacking.
- **15 / 15** tested RCSB PDB, AlphaFold DB v6, and multi-model conformational ensemble fixtures beat both `gzip -9` and `zstd -19`.

### 2. Single-Cell Transcriptomics (`HSC1` — `.mtx`, `.mtx.gz`)

```text
10x Genomics PBMC 1k v3 (33,538 genes x 1,222 cells, 2.50M nonzeros, 29.5 MB raw)
orig .mtx.gz  ████████████████████████████████████████  9.30 MB  (1.00x)
gzip -9       █████████████████████████████████▏        7.70 MB  (1.21x)
zstd -19      ████████████████████████▏                 5.60 MB  (1.66x)
HALO HSC1     ██████████▏                               2.34 MB  (3.96x < .mtx.gz · 2.39x < zstd -19)
```

- **Exact `.mtx.gz` replay:** Reproduces the exact `9.30 MB` `.mtx.gz` byte-for-byte with only **56 bytes** of replay overhead.
- **10x HGMM 100 `.mtx`:** `2.93 MB` → **`246 KB`** (**3.44× smaller** than `gzip -9`).
- **Live slice query:** `halo bio-query --region col:1-1` decodes **1 / 19 blocks** with zero extraction.

### 3. Multiple Sequence Alignments (`HMS1` — `.a3m`, `.sto`, `.sto.gz`)

```text
Pfam PF00397 full (75,902 sequences, 12.6 MB raw)
orig .sto.gz  ████████████████████████████████████████  2.78 MB  (1.00x)
gzip -9       ███████████████████████████████████████   2.71 MB  (1.03x)
zstd -19      █████████████████▏                        1.19 MB  (2.34x)
HALO HMS1     █████████████▊                             956 KB  (2.91x < .sto.gz · 1.25x < zstd -19)
```

- **Protenix `7st3_pairing.a3m`:** **`647 KB`** (beats both `gzip -9` and `zstd -19`).
- **OpenFold `6KWC_1.sto`:** **`236 KB`** (`1.98×` smaller than `gzip -9`, 5 indexed blocks).
- **Live depth subsampling:** `halo bio-query --region seq:1-100` decodes **1 / 38 blocks** with only **44 bytes** of `.sto.gz` replay overhead.

### 4. All Modalities in One Self-Healing `.halo` Capsule

Packing AlphaFold BRCA1 (`1.73 MB`) + 10x single-cell (`2.93 MB`) + OpenFold MSA (`380 KB`) = **`5.04 MB` raw** together with optional `LRC(16,12,6)` bit-rot repair parity produces a single **`948 KB`** `.halo` file that verifies cryptographically, repairs bit-rot, and answers live slice queries via CLI or MCP (`halo mcp`) without extracting.

---

## How It Works (Without Bio Jargon)

1. **Integer 3D deltas (`HPD1`):** Instead of floating-point math, coordinates are parsed as exact integers in thousandths of an angstrom (`0.001 Å`). Adjacent atoms along a protein chain sit close together in 3D space, so consecutive deltas turn wide decimal strings into tiny signed integers. ZigZag + byte transposition separates low-entropy high bytes from fine-detail low bytes. Unlike lossy protein compressors (e.g. Foldcomp), every byte — headers, whitespace, formatting, and `.gz` wrapper — round-trips SHA-256 identical.
2. **Sparse matrix run-lengths + 4-way rANS (`HSC1`):** Stores column run-lengths, adaptive within-column descending row deltas, and 4-way interleaved 12-bit rANS coding tuned for the power-law UMI count distribution (`64.4%` of nonzeros equal `1`). Each column block stores a compact 512-bit row-bucket bitset so gene/row queries skip irrelevant blocks immediately.
3. **Vertical homology transposition (`HMS1`):** In a sequence alignment, letters match *down columns* across evolutionarily related sequences, not left-to-right along a row. Transposing match matrices to column-major order, peeling off the ~1% sparse lowercase insertions into a delta-position lane, and deduplicating Stockholm `#=GS` sequence IDs exposes the true structure to entropy coding.
4. **Byte-exact `.gz` replay:** Many bioinformatics pipelines verify SHA-256 checksums of the *original `.gz` file*, not just the decompressed text. Halo records ~44–56 bytes of deflate stream parameters (header, window/level, compression flags, and rare mismatch patches) so unpacking reproduces the exact `.cif.gz` / `.mtx.gz` / `.sto.gz` bytes.

---

## Architecture Note: Adding 3 Codecs by *Deleting* 694 Net Lines

Rather than bolting three separate codecs onto the existing genomics engine (`HFQ1`, `HVC1`, `HBG1`, `HBM1`), we extracted the shared primitives — varints, ZigZag, 4-way rANS, byte transposition, gzip header/prefix peeking, and block framing — into [`native/halo_bio_common.hpp`](../native/halo_bio_common.hpp) and unified all 7 bio codecs under a single table-driven registry in [`native/halo_bio_registry.hpp`](../native/halo_bio_registry.hpp).

Adding full support for 3D proteins, single-cell matrices, and MSAs **deleted 694 net lines** from the existing codec and CLI code while keeping every original genomics test 100% passing.

---

## Quick Start

```bash
git clone https://github.com/thebasedcapital/halo.git
cd halo
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Pack proteins + single-cell matrices + MSAs together with self-healing parity
./build/halo pack bio_ai.halo ./AF-P38398-F1-model_v6.cif ./matrix.mtx.gz ./alignment.sto.gz --parity

# Verify SHA-256 integrity across the entire archive
./build/halo verify bio_ai.halo

# Query slices directly out of the compressed archive (zero full unpack)
./build/halo bio-query bio_ai.halo AF-P38398-F1-model_v6.cif --region A:100-102
./build/halo bio-query bio_ai.halo matrix.mtx.gz --region col:1-1
./build/halo bio-query bio_ai.halo alignment.sto.gz --region seq:1-100

# Restore every file 100% SHA-256 bit-identical (including exact .gz bytes)
./build/halo unpack bio_ai.halo ./restored/
```

---

## Honest Trade-Offs

- **Strictly 100% bit-exact lossless:** If you don't need exact headers, formatting, or full coordinate precision, lossy protein formats like Foldcomp will produce smaller files.
- **Zero-float determinism:** Every codec uses pure integer arithmetic (`0` `float`/`double` instructions) and links only `libc`/`libstdc++`, trading off potential SIMD float shortcuts for bit-identical determinism across CPUs and toolchains.
- **License:** MIT ([github.com/thebasedcapital/halo](https://github.com/thebasedcapital/halo)).
