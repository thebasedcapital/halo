<div align="center">

# HALO

### Git for Model Weights — and an Archive That Stays Live for AI Agents

**Zero-dependency, pure-integer C++20 lossless compression for AI model families (Safetensors & GGUF), Bio-AI & genomics (3D proteins/ensembles, single-cell `.mtx`, MSAs, FASTQ/Paired-End/VCF/GTF/BED/SAM/BAM), zero-float deterministic LLM coding (`HDET2`/`HDET-CRT`), and live MCP agent access.**

[![CI](https://github.com/thebasedcapital/halo/actions/workflows/ci.yml/badge.svg)](https://github.com/thebasedcapital/halo/actions/workflows/ci.yml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#build-from-source-linux--macos)
[![Dependencies](https://img.shields.io/badge/dependencies-0-2ea44f?style=flat-square)](#architecture--how-it-works)
[![Floating Point](https://img.shields.io/badge/codec%20floats-0-8957e5?style=flat-square)](#cross-hardware-determinism)
[![Integrity](https://img.shields.io/badge/restore-100%25%20SHA--256%20bit--exact-1f6feb?style=flat-square)](#security--integrity)
[![MCP Native](https://img.shields.io/badge/MCP-native%20stdio%20server-f97316?style=flat-square)](#use-halo-with-your-own-ai-agent)
[![License: MIT](https://img.shields.io/badge/license-MIT-6e7681?style=flat-square)](LICENSE)

<p>
  <a href="#flagship-benchmarks"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a> &nbsp;·&nbsp;
  <a href="#use-halo-with-your-own-ai-agent"><strong>Use With Your AI Agent</strong></a> &nbsp;·&nbsp;
  <a href="#architecture--how-it-works"><strong>How It Works</strong></a> &nbsp;·&nbsp;
  <a href="#cli-reference"><strong>CLI Reference</strong></a> &nbsp;·&nbsp;
  <a href="#reproduce"><strong>Reproduce</strong></a> &nbsp;·&nbsp;
  <a href="#honest-limitations"><strong>Honest Limits</strong></a>
</p>

</div>

---

## Why HALO?

Classical archives (`tar`, `zstd`, `zip`, `xz`) treat every file as an opaque blob — and force you to decompress the entire archive just to inspect, search, or extract a single checkpoint.

**HALO treats storage as a live, typed, cryptographically verified object:**

1. **Lossless Multi-Model Weight Vaults (`HSN2`/`HSN3` & `HGN2`/`HGD2`)** — Pack entire HuggingFace Safetensors or GGUF model families (base + SFT + DPO + reasoning distills + embeddings + Ollama blobs) into one `.halo` vault. HALO automatically discovers the lineage tree across shards and dtypes, saving **50%–63% (2.0×–2.7× lossless)** with **100% SHA-256 bit-exact restoration** and **zero Python**.
2. **Lossless Bio-AI & Genomics Suite (`HPD1`, `HSC1`, `HMS1`, `HFQ1`/`HFQ1-PE`, `HVC1`, `HBG1`, `HBM1`)** — One unified 7-codec zero-float registry covering **3D protein structures & multi-model conformational ensembles** (`.cif`/`.pdb`/`.gz`, `15.2×` on AlphaFold BRCA1, `3.40×–3.99×` smaller than RCSB `.pdb.gz`/`.cif.gz` across 116–128-model NMR ensembles via 2D spatiotemporal parallelogram deltas), **single-cell transcriptomics** (`.mtx`/`.mtx.gz`, `3.96×` smaller than 10x PBMC `.mtx.gz`), **MSAs** (`.a3m`/`.sto`/`.sto.gz`, `2.91×` smaller than Pfam `.sto.gz`), plus Illumina/ONT FASTQ, 1000G VCF (`253×`), GENCODE GTF/BED (`67×`), and reference-free SAM/BAM (`1.57×` smaller than `.bam`). **100% SHA-256 bit-exact restore** (including byte-exact `.gz`/BGZF replay), sidecar-free `halo bio-query` / MCP `bio_query`, and optional `LRC(16,12,6)` bit-rot healing.
3. **Incremental `halo append` & Instant `halo lineage`** — Add a new fine-tune to an existing vault without repacking old models; inspect the full lineage DAG in **~3 ms** with zero bytes decoded.
4. **Native AI Agent Access (`halo mcp`)** — Mount any `.halo` archive directly into **Claude Code, Codex, Cursor, Windsurf, Antigravity, or any MCP client**. Your agent lists, searches, regex-greps, substring-searches, semantically queries, runs `bio_query`, and reads hash-verified line ranges (`halo:///path#L10-L40`) *without ever extracting the archive*.
5. **Zero Dependencies. Pure Integer. Machine-Checkable.** — Everything (`HSN2/3`, `HGN2/D2`, `HPD1`, `HSC1`, `HMS1`, `HFQ1`, `HVC1`, `HBG1`, `HBM1`, `HCM3/4`, `HDET2/HDET-CRT/HLN7`, `zstd`, `LZMA2`, `DEFLATE`, `BCJ`, `SHA-256/512`, `AES-256-GCM`, `Ed25519`, `LRC(16,12,6)`, `JSON`, `MCP`) is in-tree C++20 linking only `libc`/`libstdc++`. Zero `float`/`double` code tokens in any codec/decode path — including **`HDET-CRT`**, an exact combinatorial mixed-limb CRT GEMM planner over non-contiguous scaled `INT8`/`FP8`/`FP6`/`FP4` alphabets (`base-13 E2M1`, mod-89 Karatsuba, 6-way SHA-256 verified on `SmolLM2-360M` & live CUDA).

---

## Flagship Benchmarks

All numbers below were measured on live, unmodified HuggingFace models and pinned corpora. Every single shard and file passed **`halo verify`** and full **`halo extract` / `halo unpack`** with **100% SHA-256 bit-exact match**.

### 1. Official `Qwen3-8B` + `DeepSeek-R1-0528` 5-Model BF16 Family (`80.66 GB` → `39.97 GB`)

Five production BF16 models (21 Safetensors shards across mixed shard layouts and `layers.*` vs `model.layers.*` naming):

```text
Raw BF16 Safetensors  ████████████████████████████████████████  80.66 GB  (1.00×)
tar + zstd -3         ███████████████████████████████▍          63.34 GB  (−21.47%)
DFloat11 (HSN2 only)  ██████████████████████████▋               53.74 GB  (−33.37%)
HALO (HSN2 + HSN3)    ███████████████████▊                      39.97 GB  (−50.44% / 2.02× lossless)
                                                                          40.69 GB reclaimed
```

| Model (Official HuggingFace Weights) | Shards | Raw Size | HALO Stored | Savings | Ratio |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-8B-Base` | 5 | 16.38 GB | 9.20 GB | −43.83% | 1.78× |
| `Qwen/Qwen3-8B` | 5 | 16.38 GB | **6.86 GB** | **−58.15%** | **2.39×** |
| `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` *(2-shard cross-shard DAG)* | 2 | 16.38 GB | **7.82 GB** | **−52.29%** | **2.09×** |
| `Qwen/Qwen3-Embedding-8B` *(canonical `layers.*` match)* | 4 | 15.13 GB | **7.61 GB** | **−49.72%** | **1.99×** |
| `Qwen/Qwen3-Reranker-8B` | 5 | 16.38 GB | **8.49 GB** | **−48.18%** | **1.93×** |
| **Total (5-Model Vault, 0 Python)** | **21** | **80.66 GB** | **39.97 GB** | **−50.44%** | **2.02×** |

> **23.37 GB (1.58×) smaller than `tar + zstd -3`**, and **13.77 GB (1.34×) smaller than standalone DFloat11 (`HSN2`)**. Full 21-shard `verify` + SHA-256 bit-exact `extract` verified.

---

### 2. `#1 Trending HF` Quantized GGUF Family: `Inkling-2-Mini` 3× `Q4_K_M` (`52.52 GB` → `19.31 GB`)

Generic compressors barely touch 4-bit quantized GGUFs (`tar + zstd -3` saves just 6.72%). HALO deinterleaves GGUF quant super-blocks (`HGN2`) and delta-codes derived fine-tunes (`HGD2` nibble ZigZag4):

```text
Raw Q4_K_M GGUFs      ████████████████████████████████████████  52.52 GB  (1.00×)
tar + zstd -3         █████████████████████████████████████▎    48.99 GB  (−6.72%)
HALO (HGN2 + HGD2)    ██████████████▋                           19.31 GB  (−63.24% / 2.72× lossless)
                                                                          33.21 GB reclaimed (9.4× more savings)
```

| Model (`Q4_K_M` GGUF) | Lane | Raw Size | HALO Stored | Savings | Ratio |
|---|---|---:|---:|---:|---:|
| `Inkling-2-Mini-Q4_K_M.gguf` | `HGN2` root | 17.48 GB | 15.76 GB | −9.8% | 1.11× |
| `Inkling-2-Mini-Uncensored-Q4_K_M.gguf` | `HGD2` Δ | 17.48 GB | **2.11 GB** | **−87.9%** | **8.27×** |
| `Inkling-2-Mini-Unbound-Q4_K_M.gguf` | `HGD2` Δ | 17.56 GB | **1.43 GB** | **−91.9%** | **12.29×** |
| **Total (3-Model GGUF Vault, 0 Python)** | **`HGN2+HGD2`** | **52.52 GB** | **19.31 GB** | **−63.24%** | **2.72×** |

> **29.68 GB (2.54×) smaller than `tar + zstd -3`**. All 3 GGUFs `verify` + `extract` 100% SHA-256 bit-exact.

---

### 3. Real DNA Sequencing & Genomics (`HFQ1`, `HFQ1-PE`, `HVC1`, `HBG1` & `HBM1` SAM/BAM)

Lab pipelines drown in `.fastq.gz`, `.vcf.gz`, `.gtf.gz`, `.bam`, and `.tbi`/`.bai` sidecar files because `gzip` treats read headers, DNA bases, Phred qualities, multi-sample genotypes, exon annotations, and aligned reads as generic text. HALO auto-routes sequencing runs through **five zero-float native lanes** — **streaming multi-chunk `HFQ1`** (with homopolymer-conditioned long-read quality coding for Oxford Nanopore), **cross-file paired-end `HFQ1-PE`** (works on both `.fastq` and `.fastq.gz`, inheriting `R1`'s locus permutation for `R2` with 0 permutation bytes), **self-indexed Durbin Dual-PBWT `HVC1`** for multi-sample VCF/BGZF, **self-indexed columnar + per-key carryover `HBG1`** for `GFF3`/`GTF`/`BED`/`PAF`, and **self-indexed reference-free Sliding-Pileup Consensus `HBM1`** for `SAM`/`BAM` (no external reference FASTA!) — while restoring **100% SHA-256 bit-identical** source files and answering **Tabix/BAI-free genomic region queries (`halo bio-query` & MCP `bio_query`)** directly from the compressed archive:

```text
1000 Genomes Diploid chr22 (2,504 diploid human samples, 20,000 variants = 203.43 MB raw)
gzip -6                    ████████████████████████████████████████   3.24 MB  ( 62.71×,  2.11 s)
zstd -19                   █████████████████                          1.38 MB  (147.69×,  9.05 s)
xz -6                      █████████████████                          1.37 MB  (147.99×,  2.25 s)
HALO (HVC1 Dual-PBWT)      ██████████                                 0.80 MB  (253.30×,  0.76 s pack / 1.02 GB/s unpack)
                                                                                4.04× smaller than gzip -6 + 29.6 ms region query

1000 Genomes Human Exome BAM (HG00105 chr20, 1,163,972 reads = 119.16 MB BGZF .bam)
zstd -19 / xz -6 on .bam   ████████████████████████████████████████ 119.16 MB  ( 1.00×,  0.0% savings)
HALO (HBM1 Pileup, no ref) █████████████████████████▌                75.96 MB  ( 1.57× smaller than .bam, 43.2 MB saved!)
                                                                                0.377 bpb DNA (no FASTA) + 47 µs 0-decode index + BAM→SAM query
```

| Public ENA / 1000 Genomes / GENCODE Dataset | Raw Size | `gzip -6` | `zstd -19` | `xz -6` | **HALO** | Ratio / Head-to-Head | Pack / Unpack or Query |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1000G chr22` Diploid VCF *(2,504 samples, 20k variants)* | 203.43 MB | 3.24 MB | 1.38 MB | 1.37 MB | **0.80 MB** (`HVC1`) | **253.30×** (`1.71×` vs `xz`) | `269 / 1,017 MB/s`; query `29.6 ms` |
| `1000G ALL.chrY` Haploid VCF *(1,233 samples, 62k variants)* | 171.36 MB | 5.24 MB | 3.41 MB | 3.29 MB | **2.93 MB** (`HVC1`) | **58.57×** (`−11.1%` vs `xz`) | `21.6 / 871 MB/s`; query `36.2 ms` |
| `GENCODE v47` Human GTF *(2.23M annotations, full genome)* | 1,050.85 MB | 36.23 MB | 23.61 MB | 23.75 MB | **15.71 MB** (`HBG1`) | **66.89×** (`1.50×` vs `zstd`) | `17.6 / 1,186 MB/s`; query `29.0 ms` |
| `GENCODE v47` Human BED6 *(2.23M intervals)* | 154.77 MB | 13.53 MB | 9.14 MB | 8.69 MB | **6.15 MB** (`HBG1`) | **25.15×** (`1.41×` vs `xz`) | `9.0 / 632 MB/s`; query `68.6 ms` |
| `1000G HG00105` Human Exome `.bam` *(1.16M reads, BGZF)* | 119.16 MB `.bam` | 119.16 MB | 119.16 MB | 119.17 MB | **75.96 MB** (`HBM1`) | **1.57× smaller than `.bam`** *(no ref)* | `0.377 bpb` DNA; `47 µs` idx; `182 ms` query |
| `1000G HG00105` Human Exome `.sam` *(200k reads, 14 tags)* | 89.05 MB | 18.97 MB | 16.40 MB | 15.68 MB | **13.12 MB** (`HBM1`) | **6.79×** (`−16.3%` vs `xz`) | `231 MB/s` unpack; `5 µs` idx; `155 ms` query |
| `ERR10000012` Paired-End `R1+R2` *(NovaSeq SARS-CoV-2)* | 62.71 MB | 6.12 MB | 4.79 MB | 4.70 MB | **2.60 MB** (`HFQ1-PE`) | **24.10×** (vs `SPRING -l` 2.75 MB) | `43.9 / 110.0 MB/s` |
| `ERR18005721` Paired-End `R1+R2` *(NovaSeq E. coli WGS)* | 297.36 MB | 44.76 MB | 32.18 MB | 31.98 MB | **18.55 MB** (`HFQ1-PE`) | **16.03×** (vs `SPRING -l` 28.16 MB) | `32.6 / 76.8 MB/s` |
| `DRR018446_1.fastq` *(MiSeq E. coli, 40-bin Q, 238k reads)* | 79.12 MB | 28.66 MB | 21.49 MB | 21.06 MB | **14.61 MB** (`HFQ1`) | **5.42×** (`3.248 bpb`) | `33.8 / 103.5 MB/s` |
| `ERR2025963.fastq` *(Oxford Nanopore MinION, reads ≤280 kb)* | 33.72 MB | 16.09 MB | 14.40 MB | 13.90 MB | **12.31 MB** (`HFQ1` HPC) | **2.74×** (`−11.4%` vs `xz -6`) | `20.9 / 66.0 MB/s` |
| `ecoli_k12.fasta` *(E. coli K-12 reference)* | 4.72 MB | 1.44 MB | 1.47 MB | 1.28 MB | **1.14 MB** (`HFQ1`) | **4.14×** (`1.964 bpb`) | `64.6 / 172.0 MB/s` |
| `ERR10000012_{1,2}.fastq.gz` *(paired-end `.fastq.gz` replay)* | 6.12 MB `.gz` | 6.12 MB | 6.12 MB | 6.12 MB | **2.60 MB** (`HFQ1-PE`) | **2.35× smaller than `.fastq.gz`** | `R2.gz`: `2.72×`; SHA-256 exact |
| `1000G ALL.chrY.vcf.gz` *(byte-exact BGZF `.vcf.gz` replay)* | 5.66 MB `.gz` | 5.66 MB | 5.66 MB | 5.66 MB | **2.96 MB** (`HVC1`) | **1.91× smaller than `.vcf.gz`** | `64 µs` 0-decode idx; `34.8 ms` query |

> **Tabix/BAI-free genomic querying & zero-decode k-mer search:** Every `HVC1` VCF/`.vcf.gz`, `HBG1` GTF/GFF3/BED, and `HBM1` SAM/BAM archive embeds an 8 MiB genomic interval directory (`5–64 µs`, `0 B` decoded via `--info` / MCP `info_only=true`). Region queries (`halo bio-query` or MCP `bio_query`) decode **only overlapping blocks** (e.g. `1/126` blocks on 1.05 GB GENCODE v47 = **99.2% skipped**; `1/51` blocks on 119 MB `.bam` = **98.0% skipped**, returning SAM lines without `samtools` or `.bai`; `1/24` blocks on 203 MB `chr22` VCF = **95.9% skipped**) with optional VCF sample projection (`--samples HG00096,HG00097`). For FASTQ/FASTA k-mer search, pack with `--substr-index` and query via `halo grep` or MCP `substring_search` with `bytes_decoded == 0`. *(Note: `SPRING` head-to-head uses lossless order-preserving `spring -c -l -t 8`; `spring`'s default non-`-l` reordering mode crashed with SIGSEGV under GCC 16.2.1.)*

---

### 3b. Bio-AI Suite (`HPD1` 3D Proteins & Ensembles, `HSC1` Single-Cell `.mtx`, `HMS1` MSAs) + `HDET-CRT`

All 7 bio codecs share one zero-float substrate ([`native/halo_bio_common.hpp`](native/halo_bio_common.hpp)) and table-driven registry ([`native/halo_bio_registry.hpp`](native/halo_bio_registry.hpp)) — beating both `gzip -9` and `zstd -19` across **21/21** tested public Bio-AI datasets (15 single-structure/single-cell/MSA fixtures + 6 multi-model RCSB conformational ensembles) with **100% SHA-256 bit-exact `.gz` replay** and zero-unpack `bio-query`. Full plain-English walkthrough & CLI examples: [**`docs/halo-bio.md`**](docs/halo-bio.md).

| Public Bio-AI Dataset | Raw / Orig `.gz` | `zstd -19` | **HALO** | Ratio / Live Query |
|---|---:|---:|---:|---|
| AlphaFold DB v6 Human BRCA1 (`.cif`, 14,550 atoms) | 1.73 MB raw | 269 KB | **113.5 KB** (`HPD1`) | **15.2× lossless** (`3.13× < gzip -9`, `2.37× < zstd -19`); `1/4` blocks on `--region A:100-102` |
| RCSB `2k39.cif.gz` *(116-model Ubiquitin ensemble)* | 12.43 MB / 2.75 MB `.gz` | 1.52 MB | **709 KB** (`HPD1` 2D-Δ) | **3.87× < `.cif.gz`** (`2.14× < zstd`, `17.5×` lossless); exact `.cif.gz` SHA-256 |
| RCSB `1xqq.pdb.gz` *(128-model Ubiquitin ensemble)* | 12.82 MB / 2.84 MB `.gz` | 1.21 MB | **775 KB** (`HPD1` 2D-Δ) | **3.66× < `.pdb.gz`** (`1.56× < zstd`, `16.5×` lossless); exact `.pdb.gz` SHA-256 |
| RCSB `1d3z.cif.gz` *(10-model Ubiquitin ensemble)* | 1.12 MB / 272 KB `.gz` | 146 KB | **68.0 KB** (`HPD1` 2D-Δ) | **3.99× < `.cif.gz`** (`2.15× < zstd`, `16.4×` lossless); exact `.cif.gz` SHA-256 |
| 10x Genomics PBMC 1k v3 (`.mtx.gz`, 2.50M nonzeros) | 29.5 MB / 9.30 MB `.gz` | 5.60 MB | **2.34 MB** (`HSC1`) | **3.96× < `.mtx.gz`** (`2.39× < zstd`); `+56 B` replay; `1/19` blocks on `--region col:1-1` |
| Pfam PF00397 full (`.sto.gz`, 75,902 sequences) | 12.6 MB / 2.78 MB `.gz` | 1.19 MB | **956 KB** (`HMS1`) | **2.91× < `.sto.gz`** (`1.25× < zstd`); `+44 B` replay; `1/38` blocks on `--region seq:1-100` |
| Mixed Bio-AI capsule (`BRCA1 + 10x + OpenFold` + LRC) | 5.04 MB raw | — | **948 KB** (`.halo`) | Self-healing LRC parity + live CLI/MCP `bio-query` across all 3 formats |

> **`HDET-CRT` ([`native/halo_hdet_crt.cpp`](native/halo_hdet_crt.cpp)):** Zero-float combinatorial mixed-limb Chinese Remainder Theorem GEMM planner inspired by Mazumder, Calotoiu & Hoefler (ETH Zurich, Ozaki Scheme II) using **non-contiguous scaled OCP alphabets** (`FP4 E2M1` base-13 1-limb + mod-89 Karatsuba, `FP6 E3M2` up to mod 47, `FP8 E4M3` up to mod 71) — cutting `FP6` GEMMs by up to **47.1%**, `FP4` by **27.3%**, and `56-bit` `FP8` exact GEMMs to **12 single-limb GEMMs** (`−93.9%` vs naive), verified **6-way SHA-256 bit-identical** on `SmolLM2-360M` (`3f20e4f91291e8cf`) across CPU `int64`, live CUDA RTX 4000, and `INT8`/`FP8`/`FP6`/`FP4` CRT.

---

### 4. Live `halo lineage` Output (Zero Decompression, ~3 ms)

```text
$ halo pack ./smollm2-family smollm2.halo
$ halo lineage smollm2.halo

HALO Vault: smollm2.halo  (4 files | 1.35 GB -> 627.4 MB | -53.36% | 2.14x | parity: off | enc: off)

● SmolLM2-135M-Instruct.safetensors  [HSN2 root]  269.1 MB -> 178.8 MB  (-33.5%, 1.50x)
├── SmolLM2-135M-SFT.safetensors  [HSN3 Δ]  269.1 MB -> 3.9 MB  (-98.5%, 68.59x)
│   └── SmolLM2-135M-TLDR.safetensors  [HSN3 Δ]  538.1 MB -> 323.2 MB  (-39.9%, 1.66x)
└── SmolLM2-135M.safetensors  [HSN3 Δ]  269.1 MB -> 121.4 MB  (-54.9%, 2.22x)

Total: 1345272064 B raw -> 627376545 B vault (-53.36%, 717.9 MB saved)
```

*Packed in **14.38 s** (`93.6 MB/s`) and verified in **9.66 s** (`139.3 MB/s`) on 8 CPU cores — including cross-dtype `BF16 → FP32` lossless delta on the `538.1 MB` TLDR checkpoint.*

<details>
<summary><strong>Full Verified Benchmark Matrix (Model Weights, Code, Containers, enwik8, Neural HLN7 & Search)</strong></summary>

#### Additional Verified Model-Weight Benchmarks
| What | HALO | Pinned Reference | Result |
|---|---:|---:|---|
| `SmolLM2-135M` 3-model BF16 family (Base + SFT + Instruct, `807.2 MB`) | **304.15 MB** (`HSN2+HSN3`) | `tar+zstd -3` 631.33 MB; `tar+zstd -19 --long` 487.39 MB; DFloat11 536.53 MB | **−62.32% (2.65× lossless)**; DPO stage **−98.54% (68.7×)**; single-model `extract` 3.9 s |
| `Qwen2.5-0.5B` 4-model BF16 family (Base + Instruct + Coder + Coder-Instruct, `3.952 GB`) | **2.41 GB** (`HSN2+HSN3`) | `tar+zstd -3` 3.08 GB; DFloat11 2.62 GB | **−39.08% (1.54 GB saved)**; single-model `extract` 15.0 s |
| Cross-shard HF vault: 2× sharded SFT + unsharded Instruct (`538.1 MB`) | **182.63 MB** (multi-donor `HSN3`) | `tar+zstd -3` 420.9 MB; DFloat11 357.7 MB | **−66.06% (2.95× lossless)** across shard boundaries |
| `SmolLM2-135M` 2× `Q4_K_M` GGUFs (`210.9 MB`) | **148.17 MB** (`HGN2+HGD2`) | `tar+zstd -3` 204.16 MB (−3.2%) | **−29.75%** (**9.3×** more savings than `tar+zstd`); derived GGUF **−52.7%** |
| `SmolLM2-135M` 2× `Q8_0` GGUFs (`289.6 MB`) | **212.01 MB** (`HGN2+HGD2`) | `tar+zstd -3` 274.45 MB (−5.2%) | **−26.80%** (**5.1×** more savings than `tar+zstd`); derived GGUF **−44.9%** |
| Incremental `halo append` on 4-model vault + dedup copy (`1.614 GB`) | **627.27 MB**; Instruct append **+3.93 MB** (−98.5%); dedup **+38 B** in 0.97 s | Full repack or raw copies | Zero-repack verbatim chunk copy; works on Ollama extensionless `sha256-*` blobs (`144.8 MB → 1.3 MB`, **107.8×**) |
| 4-model `SmolLM2-135M` vault WITH self-healing `--parity on` (`1.345 GB`) | **845.48 MB** (`LRC(16,12,6)`) | Raw `1.345 GB` | Still **37.15% smaller than raw** while repairing 3× 64 KiB burst corruptions 100% SHA-256 exact |

#### Codebases, Containers, Binaries, Text & Neural Lane
| What | HALO | Pinned Reference | Result |
|---|---:|---:|---|
| B4 Docs/JSON corpus (`3.2 MB`, 89 files) | **7,299 B** (`--profile max`: 6,517 B) | `tar.xz -9e` 13,572 B | **1.86× smaller** (`max`: **2.08×**) |
| B3 Versioned repo tree (`5.2 MB`, 720 files) | **41,851 B** (`--profile max`: 40,948 B) | `tar.xz -9e` 70,240 B | **1.68× smaller** (`max`: **1.72×**) |
| Same repo tree WITH seekable search index (`--index`) | **52,069 B** | `tar.xz -9e` 70,240 B | **1.35× smaller** and searchable in place (~8.8 KB read/query) |
| GNU `gzip -9` `.tar.gz` (`320,245 B`) — exact container recompression | **7,718 B** (restores identical `.tar.gz`) | `tar.xz -9e` of contents 13,572 B | **41× smaller than `.tar.gz`** |
| B5 Compressed containers (`4.9 MB`: `.tar.gz`, `.zip`, `.docx`, `.jar`, `.zlib`) | **66,879 B** | `tar.xz -9e` 266,484 B; `zip` 905,295 B | **4.0× smaller than `tar.xz`** |
| B3 newer versions primed with older versions (`--prime`) | **3,646 B** (+ 2.45 MB reader prime) | Unprimed 43,023 B | **91.4% smaller** |
| `enwik8` (100 MB Wikipedia) — `HCM3` integer context mixer | **19,133,360 B** (`1.531 bpc`) | `xz -9e` 24,831,648 B | **22.9% smaller than `xz -9e`** |
| 195 MB Linux `.so` binaries + C++ source (default / `--profile hot`) | **41.74 MB** / **71.40 MB** (`13 s`) | `tar.xz -9e` 58.39 MB / `zip -9` 80.71 MB | **1.40× smaller than `tar.xz`** / **11.5% smaller than `zip`** |
| `enwik8_100k` — neural lane (`SmolLM2-1.7B-Q4_0`, `HLN7 --kv-quarot`) | **8,763 B** payload (`0.701 bpb`) / **9,637 B** `.halo` | `xz -9e` 33,012 B (`2.641 bpb`) | **3.43× smaller** full archive; zero-float CUDA == x86 == ARM64 |
| `enwik8_1mb` — neural lane (`SmolLM2-135M`, `HLN7 --kv-quarot`) | **124,243 B** payload (`0.994 bpb`) / **125,136 B** `.halo` | `xz -9e` 290,740 B (`2.326 bpb`) | **2.32× smaller** (RTX 4000: 132 s pack / 135 s unpack) |
| Full-text query on `130.7 MB` corpus (`HIDX4` + BinaryFuse8/ZOR) | **0.84% of bytes read** | Full unpack | **9.4 ms**, zero extraction |

</details>

---

## Quick Start

### Install (Linux & macOS — One Line)

HALO has **zero third-party dependencies** — just a C++20 compiler, CMake, and git:

```bash
curl -fsSL https://raw.githubusercontent.com/thebasedcapital/halo/main/install.sh | bash
```

### Build From Source (Linux & macOS)

```bash
git clone https://github.com/thebasedcapital/halo.git
cd halo
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target halo_cli halo_archive_cli halo_container_cli halo_core_cli
# Optional: symlink onto your PATH
ln -sf "$PWD/build/halo_cli" ~/.local/bin/halo
```

### Everyday Workflows

#### 1. Pack & Manage a Model-Weight Vault (Safetensors or GGUF)
```bash
# Auto-detects Safetensors (HSN2+HSN3) & GGUF (HGN2+HGD2) multi-model delta vaults by default!
halo pack ./my-qwen-models qwen-vault.halo

# Inspect the lineage DAG & per-model savings in ~3 ms (0 bytes decoded)
halo lineage qwen-vault.halo

# Append a new fine-tune later without repacking existing models
halo append qwen-vault.halo ./my-new-dpo-checkpoint --prefix dpo-v2

# Restore a single model byte-exactly (100% SHA-256 checked)
halo extract qwen-vault.halo dpo-v2/model.safetensors ./restored/

# Verify cryptographic integrity of the entire vault
halo verify qwen-vault.halo
```

#### 2. Deduplicate Local Ollama Models
```bash
# Automatically detects extensionless sha256-* GGUF blobs and delta-compresses fine-tunes
halo pack ~/.ollama/models/blobs ollama-backup.halo
halo lineage ollama-backup.halo
```

#### 3. Compress & Query DNA / Genomics Data (FASTQ, Paired-End R1+R2, VCF, BED/GTF & `.gz`)
```bash
# Auto-detects FASTQ/FASTA, paired-end R1+R2 (.fastq & .fastq.gz), Dual-PBWT VCF (HVC1), and BED/GFF3/GTF/PAF (HBG1)
halo pack ./sequencing-run run.halo --substr-index --parity on

# Inspect paired-end mate trees & per-file savings in ~3 ms (0 B decoded)
halo lineage run.halo

# Tabix-free genomic interval query (with optional VCF sample projection — decodes only overlapping blocks!)
halo bio-query run.halo --region chr22:16100000-16200000 --samples HG00096,HG00097 --limit 20
halo bio-query run.halo --path gencode.gtf --region chr22:20000000-20100000 --feature gene

# Search for an exact DNA k-mer without decompressing the sequencing archive
halo grep run.halo "AACAAACCAACCAACTTTCGA"

# Restore the original .fastq, .vcf, .gtf/.bed, or byte-identical .fastq.gz/.vcf.gz (100% SHA-256 verified)
halo unpack run.halo ./restored/
```

#### 4. Pack a Codebase / Docs Corpus for Live Search (No Extraction)
```bash
# Compress with full-text index (HIDX4) + exact Move-r substring index (HMVR1)
halo pack ./my-repo repo.halo --index --substr-index

# Search, grep, and read directly from the compressed archive
halo search repo.halo "merkle root"
halo grep repo.halo "sha256_hex"
halo cat repo.halo native/halo_crypto.cpp
```

#### 5. Encrypt, Sign & Self-Heal
```bash
# AES-256-GCM (PBKDF2 200k) + striped LRC(16,12,6) erasure parity
halo pack ./checkpoints vault.halo --password "strong-passphrase" --parity on

# Sign archive metadata with Ed25519
halo sign vault.halo vault-signed.halo --private-key key.pem

# Repair bit-rot or burst corruption automatically
halo recover vault.halo vault-repaired.halo --password "strong-passphrase"
```

---

## Use HALO With Your Own AI Agent

HALO is designed from day one to be operated by **your own AI coding or research agent** (Claude Code, Codex, Cursor, Windsurf, Antigravity, OpenClaw, or any custom agent) in two ways:

1. **As a native read-only MCP server (`halo mcp`)** — mount compressed archives directly as live knowledge bases so your agent never wastes disk space or context extracting gigabytes of docs, repos, or logs.
2. **As a CLI tool via an `AGENTS.md` / `CLAUDE.md` skill block** — teach your agent to pack model checkpoints, inspect weight lineages, extract single models, and search archives automatically.

---

### Option A: Connect HALO's Built-In MCP Server (`halo mcp`)

`halo mcp ARCHIVE.halo` speaks standard **MCP over stdio** (`tools/list`, `tools/call`, `resources/list`, `resources/read`) with zero extra daemons or Python packages. Every read is **read-only**, **bounded by decode budgets**, and **SHA-256 hash-verified** before returning bytes to your model.

#### Built-In MCP Tools Exposed to Your Agent
| MCP Tool | What Your Agent Can Do | Decodes Full Archive? |
|---|---|---|
| `archive_info` | Inspect file count, raw vs. stored bytes, codec lanes, indexes, signatures | No (footer only) |
| `list_files` | List paths, sizes, SHA-256 hashes, and modalities (supports `glob` & `prefix`) | No |
| `read_file` | Read exact hash-verified text line windows (`#L<a>-L<b>`) or base64 slices | Single target unit only |
| `search` | Ranked BM25/lexical search via `HIDX4` + BinaryFuse/ZOR filters | **No** (~0.8% bytes read) |
| `substring_search` | Exact arbitrary substring count + `{path, offset}` via Move-r `HMVR1` | **No** |
| `bio_query` | Tabix/BAI-free genomic interval, `rsID`, feature, alignment & VCF sample query (`HVC1`/`HBG1`/`HBM1`) | **0 B** (`info_only`) / overlapping sub-blocks only |
| `grep` | Line-level regex or literal search returning `{path, line, text}` | Matching text units |
| `semantic_search` | Meaning-based passage retrieval via `HSEM` with `halo:///path#L<a>-L<b>` URIs | **No** (opt-in `verify`) |
| `hybrid_search` | Deterministic Reciprocal Rank Fusion combining `HIDX4` lexical + `HSEM` semantic | **No** (opt-in `verify`) |
| `verify` | Run full SHA-256/Merkle + parity + Ed25519 verification | Full check |

> **Tip:** Pack archives meant for MCP with `--profile agent --index --substr-index` (fast, bounded 1 MiB seekable units, instant lexical + exact substring search).

#### 1. Claude Code (CLI)
```bash
# Mount an archive into Claude Code with one command
claude mcp add --transport stdio halo-docs -- halo mcp /abs/path/to/archive.halo
```
Or commit a project-local `.mcp.json` in your repository root:
```json
{
  "mcpServers": {
    "halo-docs": {
      "command": "halo",
      "args": ["mcp", "/abs/path/to/archive.halo"]
    }
  }
}
```

#### 2. Claude Desktop
Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `~/.config/Claude/claude_desktop_config.json` (Linux):
```json
{
  "mcpServers": {
    "halo-archive": {
      "command": "/home/YOU/.local/bin/halo",
      "args": ["mcp", "/abs/path/to/archive.halo"]
    }
  }
}
```

#### 3. Cursor
Add to `.cursor/mcp.json` (workspace) or `~/.cursor/mcp.json` (global):
```json
{
  "mcpServers": {
    "halo-archive": {
      "command": "halo",
      "args": ["mcp", "/abs/path/to/archive.halo"]
    }
  }
}
```

#### 4. Windsurf
Add to `~/.codeium/windsurf/mcp_config.json`:
```json
{
  "mcpServers": {
    "halo-archive": {
      "command": "halo",
      "args": ["mcp", "/abs/path/to/archive.halo"]
    }
  }
}
```

#### 5. OpenAI Codex CLI
Add to `~/.codex/config.toml`:
```toml
[mcp_servers.halo_archive]
command = "halo"
args = ["mcp", "/abs/path/to/archive.halo"]
```

#### 6. Antigravity / Any Generic Stdio MCP Client
```json
{
  "mcpServers": {
    "halo": {
      "command": "halo",
      "args": ["mcp", "/abs/path/to/archive.halo"]
    }
  }
}
```

> **Encrypted archives over MCP:** Append `"--password", "YOUR_PASS"` to `args` (or wrap `halo mcp` in a small local script that reads the passphrase from your secret manager so it never lives in plaintext config).
>
> **Multiple archives:** Register multiple entries (e.g., `halo-papers`, `halo-logs`, `halo-checkpoints`) pointing at different `.halo` files — each server is a lightweight, read-only native C++ process.

---

### Option B: Give Your Own Agent a Drop-In `AGENTS.md` / `CLAUDE.md` Skill Block

Paste this snippet directly into your project's `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, or system prompt so your agent knows how to use `halo` fluently on your machine:

````markdown
## HALO Archive & Model-Weight Vault Tooling (`halo`)

`halo` is installed locally for lossless model-weight vaults and live compressed archives.

- **Archive / deduplicate AI model folders (Safetensors, GGUF, or Ollama blobs):**
  - Pack: `halo pack <models_dir> <vault.halo>` (auto-enables `HSN3` Safetensors & `HGD2` GGUF multi-model delta compression; 100% SHA-256 bit-exact; pass `--delta-depth 0` to disable deltas).
  - Inspect lineage without decompressing: `halo lineage <vault.halo> --json`.
  - Append a new checkpoint without repacking: `halo append <vault.halo> <new_model_or_dir> [--prefix <dir>]`.
  - Extract a single model cleanly: `halo extract <vault.halo> <archive_path> <out_dir>`.
- **Archive & search DNA sequencing runs (FASTQ / FASTA / `.fastq.gz`):**
  - Pack with exact k-mer search + bit-rot parity: `halo pack <reads_dir> <run.halo> --substr-index --parity on` (auto-routes to `HFQ1`; ~2× smaller than `gzip -6` with 100% SHA-256 `.fastq`/`.fastq.gz` restore).
  - Query exact k-mers without decoding: `halo grep <run.halo> "<KMER>"`.
- **Archive & query codebases, datasets, or logs without extracting:**
  - Pack for fast agent queries: `halo pack <dir> <out.halo> --profile agent --index --substr-index`.
  - Inspect before extracting: `halo list <out.halo>`, `halo search <out.halo> "<query>"`, `halo grep <out.halo> "<pattern>"`, `halo cat <out.halo> <path>`.
- **Integrity & safety:**
  - Always run `halo verify <archive.halo>` after packing/appending critical checkpoints before deleting raw copies.
  - For archival durability or secrets, add `--parity on` (`LRC(16,12,6)`) and/or `--password <pass>` (`AES-256-GCM`).
````

---

## Architecture & How It Works

```mermaid
flowchart LR
    IN["Input Folder / Models / Reads<br/>(Safetensors, GGUF, FASTQ/FASTA, Code, .tar.gz)"] --> ROUTE["Typed Lane Router<br/>(Zero-Copy mmap + Sniffing)"]

    ROUTE --> ST["Safetensors Lane<br/>HSN2 (DFloat11) + HSN3 (Auto-MST Cross-Shard Δ)"]
    ROUTE --> GG["GGUF Lane<br/>HGN2 (Quant Deinterleave) + HGD2 (Nibble ZigZag4 Δ)"]
    ROUTE --> BIO["Genomics Lane<br/>HFQ1 / HFQ1-PE (FASTQ/R1+R2/ONT) + HVC1 (Dual-PBWT VCF/.vcf.gz)"]
    ROUTE --> CT["Container Lane<br/>Exact .tar.gz / .zip / .png Recompression"]
    ROUTE --> TX["Text / Binary Lane<br/>HCM3/4 + BCJ + zstd + LZMA2"]
    ROUTE --> NN["Neural Lane (Opt-In)<br/>HDET2 / HLN7 Zero-Float Integer Transformer"]

    ST & GG & BIO & CT & TX & NN --> STORE["Content-Addressed Chunk Store<br/>(SHA-256 + Optional AES-256-GCM + LRC Parity)"]
    STORE --> TRAILER["Sectioned .halo Trailer<br/>MAN4 Manifest · Merkle Root · Ed25519 · HIDX4 · HMVR1 · HSEM"]

    TRAILER --> CLI["halo lineage / extract / verify / append"]
    TRAILER --> MCP["halo mcp (Read-Only Stdio MCP Server)"]
```

### Key Technical Pillars
- **`HSN2` & `HSN3` (Safetensors Weight Codecs — `native/halo_safetensors_weight_codec.cpp`):**
  - Bijective DFloat11 BF16/FP16/FP32 exponent/mantissa bit-plane split coded with parallel division-free 12-bit rANS-o0 and fast `zstd`.
  - `HSN3` builds an automatic minimum spanning tree (MST) + cross-shard multi-donor DAG across arbitrary shardings and canonical tensor prefix differences (`layers.*` ↔ `model.layers.*` ↔ `language_model.*`), encoding monotone ULP deltas + cross-dtype `BF16 → FP32` projections + exact identical-tensor elision (0 bytes).
- **`HGN2` & `HGD2` (GGUF Quantized Weight Codecs — `native/halo_gguf_weight_codec.cpp`):**
  - Deinterleaves `Q4_K`, `Q6_K`, `Q5_K`, `Q4_0`, `Q4_1`, `Q8_0`, `F16`, `BF16`, and `F32` super-blocks into homogeneous scale/min/quant streams (`HGN2`).
  - `HGD2` computes nibble-level ZigZag4 deltas (`Q4_K`/`Q4_0`) and ZigZag8 deltas (`Q8_0`/`Q6_K`) against auto-discovered parent GGUFs — cutting derived fine-tunes by **88%–92%** losslessly.
- **`HFQ1` / `HFQ1-PE` & `HVC1` (Lossless DNA & Genomics Codecs — `native/halo_fastq_codec.cpp`, `native/halo_vcf_codec.cpp`):**
  - Pure-integer streaming multi-chunk FASTQ/FASTA codec combining structured header tokenization, Open-Closed Syncmer consensus DNA coding, homopolymer-conditioned long-read quality rANS (ONT/PacBio), cross-file paired-end `R1 → R2` permutation/header inheritance (`HFQ1-PE`, 0 perm bytes for `R2`), and byte-exact `.fastq.gz` DEFLATE replay.
  - Pure-integer **Durbin Dual-PBWT** VCF codec (`HVC1`) with allele + missingness PBWT bitplanes, template-tokenized columnar `INFO`, and byte-exact `.vcf.gz` / BGZF replay.
- **`HDET2` / `HLN7` (Zero-Float Deterministic Neural Compression — `native/halo_hdet1_*.cpp`):**
  - Pure-integer Q19.12/int8/Q4_0 transformer inference with AVX-512 VNNI, AVX2, ARM NEON, and zero-dependency CUDA PTX `dp4a`, plus `QuaRot` H₆₄/8 int16 KV-cache, canonical BPE masking, and O(1) seekable blocks.
- **In-Place Agent Indexes (`HIDX4`, `HMVR1`, `HSEM`):**
  - `HIDX4` compressed postings guarded by `ZOR` / `BinaryFuse8` membership filters (`99.6%` absent-term zero-inflation rejection).
  - `HMVR1` length-capped Move-r RLBWT index for exact arbitrary substring lookup without decompression.
  - `HSEM` deterministic semantic passage index (`RaBitQ`, `FlyHash-16`, `BlockQuant2 + GHA`) with exact line-span receipts.
- **Self-Healing Durability (`LRC(16,12,6)`) & Crypto (`native/halo_crypto.cpp`):**
  - Striped `LRC(16,12,6)` erasure coding over GF(2⁸) repairs local single-chunk failures reading only 6 stripes and survives arbitrary 3–4 simultaneous failures.
  - Per-chunk `SHA-256`, Merkle + logical roots, `PBKDF2-HMAC-SHA256` (200k) + `AES-256-GCM`, and `Ed25519` signatures.

---

## CLI Reference

### Core Commands
| Command | Purpose |
|---|---|
| `halo pack SOURCE OUT.halo [flags]` | Pack a file or directory (auto-enables `HSN3`/`HGD2` weight deltas for ≥2 models) |
| `halo lineage ARCHIVE.halo [--json]` | Print the multi-model weight lineage DAG and per-model savings (~3 ms, 0 B decoded) |
| `halo append ARCHIVE.halo SOURCE [--prefix DIR]` | Append new models/files without repacking existing chunks (preserves encryption & parity) |
| `halo extract ARCHIVE.halo PATH OUT_DIR` | Extract a single file/model byte-exactly (resolves delta donors automatically) |
| `halo unpack ARCHIVE.halo OUT_DIR [--in-place]` | Restore the full archive byte-exactly (topological DAG order; `--in-place` shrinks as it unpacks) |
| `halo verify ARCHIVE.halo` | Cryptographically verify all chunks, `logical_root`, parity stripes, and Ed25519 signatures |
| `halo mcp ARCHIVE.halo` | Start the read-only stdio MCP server for AI agents |
| `halo list` / `halo info` / `halo cat` | List manifest entries, inspect metadata, or stream one file to stdout |
| `halo search` / `halo grep` / `halo semantic` | Query `HIDX4`, `HMVR1`, or `HSEM` indexes without extraction |
| `halo sign` / `halo recover` / `halo optimize` | Ed25519 sign, LRC parity repair, or idle-time re-optimization |

### Packing Profiles (`--profile`)
| Profile | Best For | Behavior |
|---|---|---|
| *(default)* `archive` | General use & model-weight vaults | Auto `HSN3`/`HGD2` multi-model deltas, `HCM3` + `BCJ` + `zstd` + container recompression |
| `checkpoint` | Model-weight vaults with explicit checkpoint manifest | Same `HSN2/3` & `HGN2/D2` weight vault + structured `checkpoint_profile` metadata |
| `agent` | Live MCP & instant random-access agent corpora | Fast 1 MiB seekable units, skips slow `HCM3`, tuned for `--index --substr-index` |
| `hot` | Maximum speed (`zstd -3` + `BCJ`) | Skips `HCM3` & container recompression; ~15 MB/s–100+ MB/s |
| `max` | Absolute smallest archives on text/code | Enables `HCM4` COCOB + built-in 1 MiB prior (`--profile max`) |
| `dataset` | Tabular CSV/JSONL corpora | Columnar transcoding + dataset manifest + 20% index budget |

---

## Cross-Hardware Determinism

HALO enforces **0 `float`/`double` code tokens** across all codec and decode translation units:
- **Bare-Metal Cross-Arch Parity (x86_64 GCC ↔ Apple M4 arm64 Apple Clang):** Verified **100% byte-for-byte SHA-256 identical `.halo` archives** across **14/14 workloads** — Safetensors (`HSN2`), DNA sequencing (`HFQ1` FASTQ/FASTA/`.fastq.gz` replay, paired-end `HFQ1-PE` `.fastq` & `.fastq.gz`, ONT MinION homopolymer-conditioned long reads, self-indexed `HVC1` Dual-PBWT `1000G chrY` `.vcf.gz` BGZF replay, self-indexed `HBG1` `GENCODE v47` GTF, and self-indexed reference-free `HBM1` `1000G HG00105` `.sam` & BGZF `.bam`), context mixing (`HCM3`), and indexed archives (`HIDX4` + `HMVR1`), with **0 Apple Clang warnings** and **17/17 native + MCP test suites passing** on bare-metal Apple M4.
- **4-Architecture Matrix (`tests/cross/`, 69/69 pass):** `x86_64`, `AArch64`, big-endian `PowerPC64`, and `i686` produce byte-identical archives and goldens.
- **Compiler & Flag Matrix:** `gcc`/`clang` under `-O0`, `-O2`, `-O3`, `-O3 -ffast-math`, and UBSan produce bit-identical bitstreams.
- **GPU ↔ CPU Parity:** Zero-dependency CUDA PTX `dp4a` (`HDET2`/`HLN7`) produces **100% bit-identical** compressed streams to x86_64 CPU and `AArch64`.

---

## Security & Integrity

See [`SECURITY.md`](SECURITY.md) for the full threat model and private vulnerability reporting process.
- Archive inputs are treated as untrusted: path traversal (`..`, absolute paths, symlink escape) is rejected on both pack and extract, and decoders are fuzzed under ASan+UBSan ([`fuzz/`](fuzz/)).
- All crypto (`SHA-256/512` with SHA-NI/AVX2 dispatch, `AES-256-GCM`, `PBKDF2`, `Ed25519`) is implemented in-tree with zero external dependencies, validated against NIST/RFC test vectors (`halo_crypto_test`). It has **not** yet undergone an independent third-party cryptographic audit.

---

## Reproduce

```bash
# Build and run the native test suites
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target \
    halo_cli halo_archive_cli halo_container_cli halo_core_cli \
    halo_hsn3_test halo_hfq1_test halo_hvc1_test halo_hbg1_test halo_hbm1_test halo_living_archive_test halo_crypto_test \
    halo_zstd_test halo_lrc_fuse_test halo_hdet2_test

./build/halo_hsn3_test
./build/halo_hfq1_test
./build/halo_hvc1_test
./build/halo_living_archive_test ./build/halo_archive_cli ./build/halo_cli
./build/halo_crypto_test tests/fixtures/crypto
./build/halo_zstd_test
./build/halo_lrc_fuse_test
./build/halo_hdet2_test
```

Full hill-climbing & corpus reproduction harnesses live in [`scripts/`](scripts/) and [`benchmarks/autoresearch.md`](benchmarks/autoresearch.md).

---

## Honest Limitations

- **Not a `tar` replacement for OS backups:** HALO is a byte-exact **content bundle** — it does not preserve POSIX ownership, modes, timestamps, symlinks, hardlinks, or xattrs.
- **Peak RAM on giant vaults:** Multi-donor `verify`/`unpack` on 80 GB+ vaults uses topological DAG ordering and reference-counted eviction, but decoding a single 17.5 GB GGUF delta still requires ~35–46 GiB RAM (base + child + buffers).
- **Speed trade-offs by lane:** Model-weight vaults (`HSN2/3`, `HGN2/D2`) run at **50–140 MB/s** (`--profile hot` is fast on general files), whereas deep text context mixing (`HCM3`/`HCM4` on default/max profiles) runs at **~0.1–0.15 MB/s per core** in exchange for beating `xz -9e` by 23%–68%.
- **Cryptographic audit & big-endian hardware:** In-tree crypto passes standard vectors but has no third-party audit yet; `AArch64` is verified on bare-metal Apple Silicon (M4) and GitHub macOS runners, while big-endian `PowerPC64` is verified under static QEMU emulation.
- **Encrypted index leakage:** Index postings (`HIDX4`/`HSEM`) are not encrypted; treat indexed metadata as readable by anyone holding the archive.

---

## Papers & Documentation

- Authoritative repo engineering guide: [`AGENTS.md`](AGENTS.md)
- Security policy & threat model: [`SECURITY.md`](SECURITY.md)
- Measured experiment log: [`benchmarks/autoresearch.md`](benchmarks/autoresearch.md)
- Papers & specs: [`paper/`](paper/), [`docs/hvm1-spec.md`](docs/hvm1-spec.md), [`docs/cm3-prior/`](docs/cm3-prior/)

## License

[MIT](LICENSE)
