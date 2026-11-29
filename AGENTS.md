# AGENTS.md — HALO Authoritative Engineering Guide

HALO is a **zero-dependency, pure-integer C++20 lossless archive & AI model-weight vault format** (MIT).
This root `AGENTS.md` is the sole authoritative guide for agents working on this repo.

## Iron Invariants (Never Violate)
1. **Zero third-party runtime dependencies.** All codecs (`HSN2`/`HSN3`, `HGN2`/`HGD2`, `HFQ1`/`HFQ1-PE`, `HVC1`, `HBG1`, `HBM1`, `HCM3`/`HCM4`/`HCM5`, `HLN6`/`HLN7`, `zstd`, `LZMA2`, `DEFLATE`, `BCJ`, `LRC`), crypto (`SHA-256/512`, `AES-256-GCM`, `Ed25519`, `PBKDF2`), JSON, and integer neural inference live in-tree under `native/`. Binaries must link only `libstdc++`, `libm`, `libgcc_s`, `libc` (plus `dl`/`pthread`). Never re-introduce `llama.cpp` or external C/Python runtime deps.
2. **Zero floating-point code tokens in codec/decode-critical files.** Keep `0` `float`/`double` code tokens across all deterministic codec, inference, and weight-coding translation units so x86_64 == AArch64 == `-O3 -ffast-math` == CUDA SM 7.5 produce bit-identical payloads.
3. **Zero compiler warnings** under `-Wall -Wextra -Wpedantic` with `-O3`.
4. **100% SHA-256 bit-exact restore.** Every archive, weight vault, delta edge, append, and parity repair must verify and restore bit-identically. Never inflate or fabricate numbers; report exact measured sizes, times, RSS, and SHA-256 status.

## Product Focus & Core Lanes
- **Flagship wedge — Lossless Multi-Model Weight Vaults ("Git for Model Weights"):**
  - **Safetensors (`HSN2` standalone DFloat11 + `HSN3` auto-MST / cross-shard multi-donor delta):** `native/halo_safetensors_weight_codec.cpp`. Verified at scale on 80.66 GB of official `Qwen3-8B` + `DeepSeek-R1-0528-Qwen3-8B` (5 models, 21 shards) → **39.97 GB (−50.44% / 2.02× lossless)**, 100% SHA-256 exact.
  - **GGUF (`HGN2` standalone quant-block deinterleave + `HGD2` multi-GGUF delta):** `native/halo_gguf_weight_codec.cpp`. Verified on 52.52 GB of `Inkling-2-Mini` `Q4_K_M` fine-tunes (3 models) → **19.31 GB (−63.24% / 2.72× lossless)**, 100% SHA-256 exact.
  - **Auto-enabled by default:** `halo pack models/ vault.halo` automatically runs `HSN3`/`HGD2` multi-model delta vaults whenever ≥2 Safetensors or ≥2 GGUF files are present (disable with `--delta-depth 0`).
  - **Living vaults:** `halo lineage vault.halo [--json]` (zero-decode DAG inspection) and `halo append vault.halo NEW_MODEL` (zero-repack incremental delta + dedup preserving encryption and LRC parity).
- **Genomics & DNA Sequencing Lanes (`HFQ1` / `HFQ1-PE`, `HVC1` & `HBG1` + Tabix-Free `bio-query`):**
  - `native/halo_fastq_codec.{hpp,cpp}` (`kCodecBioFastq = 32`, `kCodecBioFastqPair = 34`, `halo_hfq1_test`): streaming multi-GB zero-copy mmap record-aligned FASTQ/FASTA, homopolymer-conditioned long-read quality coding (ONT MinION `2.74×`), cross-file paired-end `R1 → R2` permutation/header inheritance on BOTH `.fastq` (`16.03×–24.10×`) AND `.fastq.gz` (`2.35×` smaller than `.fastq.gz`, Mode 5), and byte-exact `.fastq.gz` DEFLATE replay.
  - `native/halo_vcf_codec.{hpp,cpp}` (`kCodecBioVcf = 33`, `halo_hvc1_test`): zero-float **Durbin Dual-PBWT** (allele + missingness bitplanes) + template-tokenized columnar `INFO` + self-indexed 8 MiB genomic block directory (`kModeVcfIndexedMultiBlock = 3`) + byte-exact `.vcf.gz` / BGZF replay (verified on 1000G diploid `chr22_20k.vcf` `203.43 MB → 0.80 MB`, `253.30×`, `1.02 GB/s` unpack; `ALL.chrY` `171.36 MB → 2.93 MB`, `58.57×`; `ALL.chrY.vcf.gz` `5.66 MB → 2.96 MB`, `1.91×`).
  - `native/halo_bed_codec.{hpp,cpp}` (`kCodecBioBedGff = 35`, `halo_hbg1_test`): zero-float columnar + per-key 1-bit consecutive-row attribute carryover + self-indexed 8 MiB genomic directory for `GFF3`/`GTF`/`BED`/`PAF` and `.gz` replay (verified on 1.05 GB `GENCODE v47` human GTF → `15.71 MB`, `66.89×`, `1.19 GB/s` unpack; `154.8 MB` BED6 → `6.15 MB`, `25.15×`).
  - `native/halo_bam_codec.{hpp,cpp}` (`kCodecBioSamBam = 36`, `halo_hbm1_test`): zero-float reference-free **Sliding-Pileup Consensus** (`0.377 bpb` DNA with zero external FASTA) + `HFQ1` Order-2 rANS Phred qualities + per-tag carryover + parallel BGZF byte-exact replay + self-indexed 8 MiB alignment blocks for `SAM`/`BAM` (verified on 1000G `HG00105` chr20 `.bam` `119.16 MB → 75.96 MB`, `1.57×` smaller than `.bam`; `.sam` `89.05 MB → 13.12 MB`, `6.79×`).
  - **Tabix/BAI-free genomic querying:** `halo bio-query` CLI and MCP `bio_query` tool inspect `HVC1`/`HBG1`/`HBM1` directories with `0 B` decoded (`--info` / `info_only=true`) and answer genomic region / `rsID` / feature / alignment / VCF sample-projected queries by decoding only overlapping 8 MiB blocks (95–99% skipped; returns SAM lines even from binary `.bam` archives).
- **Deterministic Integer Neural Lane (`HDET2` / `HLN7` + `HSEM`):** Pure-integer transformer arithmetic coding (`cpu` AVX-512 VNNI/AVX2/NEON and zero-dep `cuda` PTX `dp4a`), verified bit-identical across x86_64 CUDA and static AArch64 (`qemu-aarch64`).
- **General Archival & Agent Access:** `HCM3`/`HCM4` context mixing, container recompression (`.tar.gz`/`.zip`/`.png`), `MAN4`/`HIDX4` + `HMVR1` Move-r substring search, `halo mcp` read-only stdio server, `AES-256-GCM`, `Ed25519`, and `LRC(16,12,6)` parity repair.

## Build & Verification
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target halo_cli halo_archive_cli halo_container_cli halo_core_cli \
    halo_hsn3_test halo_hfq1_test halo_hvc1_test halo_hbg1_test halo_hbm1_test halo_living_archive_test halo_crypto_test halo_zstd_test
./build/halo_hsn3_test
./build/halo_hfq1_test
./build/halo_hvc1_test
./build/halo_hbg1_test
./build/halo_hbm1_test
./build/halo_living_archive_test ./build/halo_archive_cli ./build/halo_cli
./build/halo_crypto_test tests/fixtures/crypto
./build/halo_zstd_test
```

## Key Performance Rules
- Never run `zstd` optimal-parse (`level > 3`) on multi-megabyte weight streams or throwaway solid-comparison placeholders; use `FastParser` (`level 3`) for streams `> 16 KiB`.
- Keep weight-vault memory bounded (`mmap` + `drop_pages()`, `>= 64 MiB` disk spill in `pack`, topological DAG order + reference-counted donor eviction in `verify`/`unpack`, zero-copy `kCodecRaw` spans).
- Never duplicate full-file SHA-256 passes over verified single-chunk payloads.
