# HALO: A Byte-Exact, Searchable Archive Format with Structural Solid Compression and Neural Arithmetic Coding

Draft 1. Date: 2026-07-08.

Authors: TBD.

## Abstract

HALO is a prototype archive format that attempts to combine three properties that are usually evaluated separately: byte-exact archival roundtrip, search without extraction, and payload compression competitive with strong solid classical compressors. The current v0.2 prototype uses a native container with verified payload hashes, an optional seekable lexical index, structural solid grouping for text-like files, columnar transforms for simple CSV and JSONL, native weight transforms for model artifacts, and an experimental LLM-assisted arithmetic coder.

This draft reports the state of the implementation and the local benchmark evidence as of 2026-07-08. The benchmark suite is now pinned in `benchmarks/corpora/PINNED.json`; old-corpus numbers are historical unless restated against those pinned corpora. On the pinned 15-version B3 corpus, the MAN2 no-index solid manifest changes the result from a 101,911 B failure to a 67,474 B pass against the 70,240 B `tar.xz -9e` bar, while preserving byte-exact unpack. On the pinned B4 docs corpus, the same MAN2 path produces a 14,337 B no-index archive with a 12,928 B payload, still 765 B above the 13,572 B `tar.xz -9e` bar. With a search index, the refreshed B4/B10 corpus is 55,583 B and answers a lexical query without extraction, consulting 4,580 B. On a 17.50 MB real dataset metadata corpus, HALO stores an indexed archive in 550,079 B, compared with 693,068 B for `tar.zstd -19` and 610,652 B for `tar.xz -9e`. The current prototype also proves recovery, integrity receipts, sub-1% byte-read search on selective large-index queries, and a new HSY1 archive-sync path that transfers 255,294 B, 17.39% of a 1,467,689 B whole-archive transfer, on the pinned B3 update.

The headline compression claim is not yet proven. B3 is now a narrow pinned-corpus pass because MAN2 removes manifest bytes, not because HALO discovered a stronger payload stream; B4 no-index remains 765 B larger than its pinned `tar.xz -9e` bar; indexed B4 is larger still; and the slow-link wall-clock benchmark loses because xz-backed structural solid encode/decode dominates runtime. LLM arithmetic coding shows promising size on bounded text slices but remains much too slow and misses the target entropy threshold at scale. Donor-delta for B3 is now a falsified hypothesis: even an oracle same-path previous-version bound is 151,409 B, because a solid window beats single-donor per-file delta on this multi-version corpus. This paper therefore presents HALO as a research prototype with several verified components, not as a finished archive format.

Keywords: archival format, lossless compression, solid compression, searchable archives, neural compression, arithmetic coding, data integrity.

## 1. Introduction

General-purpose archive formats optimize for different points in the design space. `tar.xz` and solid `7z` optimize size by sharing context across files, but they do not provide native query over archived contents. Search systems provide retrieval, but they usually live beside archives rather than inside byte-exact containers. Neural compression systems can produce strong predictions on text, but they are often slow, model-dependent, or difficult to integrate into a portable archival contract.

HALO explores a combined target:

1. Store files byte-exactly.
2. Verify archives without trusting generative reconstruction.
3. Search selected content without full extraction.
4. Use profile-aware compression for text, datasets, model weights, and structured records.
5. Remain honest about overhead from metadata, indexes, recovery, model context, and contracts.

The project benchmark bar is intentionally aggressive: real `.halo` archives should materially beat `tar.xz` or solid `7z`, unpack byte-exactly, and remain searchable without extraction. At the time of this draft, HALO has verified several subgoals but has not achieved the final headline.

## 1.1 Baseline: What `tar.xz` Is Doing

The `tar.xz` baseline is two systems composed in sequence. `tar` first serializes a directory tree into one byte stream with file headers and payloads. `xz` then compresses that single stream using XZ Utils, whose core compressor is based on the LZMA SDK and adapted for the `.xz` format. LZMA/LZMA2 is effective here because it uses a large sliding dictionary to find long repeated byte strings, encodes literals and match decisions with context models, and range-codes the resulting symbols. The practical result is that related files in a tar stream share compression context across file boundaries.

HALO cannot beat that by chunking every file independently. The route that competes is to keep `tar.xz`'s useful property, long cross-file context, while removing or reducing costs that tar cannot avoid:

1. Group related small files into solid payloads so dictionary matches cross file boundaries.
2. Use structural transforms for data where the byte format has columns or records.
3. Store only enough manifest information to reconstruct exact files.
4. Keep the optional search index under an explicit payload-relative byte budget.

## 2. Design Goals

HALO is built around an exactness-first contract. A decoded archive must reproduce original bytes, not plausible regenerated content. The current implementation treats non-original previews, semantic routes, and model predictions as auxiliary data. They can help retrieval or compression, but they are never the data of record.

The core goals are:

| goal | current state |
|---|---|
| Byte-exact unpack | Implemented and verified in focused benchmarks |
| Payload integrity | Per-payload SHA-256, decoded chunk SHA-256, file SHA-256, Merkle root |
| Search without extraction | Implemented through MAN1 + HIDX2; selective big-query byte moat passes |
| Solid compression | Implemented for zstd, lzma, structural JSONL, structural CSV, forced llm-ac text |
| Dataset profile | Implemented and passes on a real local metadata corpus |
| LLM compression | Implemented as HLN1/HLN2/HLN3, but still too slow and below target quality |
| Recovery | Optional parity path implemented and verified on a focused corruption benchmark |
| Final size headline | Not proven |

## 3. Container Overview

The v0.2 container layout is:

```text
[64 B HALO header][payload chunks + binary sections][metadata][16 B footer]
```

The header records the fixed magic, version, model hash field, profile flags, and metadata offset. The footer records metadata size and a footer magic. Metadata is JSON and should be zlib-compressed as `HZJ1` when smaller than raw JSON.

Each chunk record includes:

| field | purpose |
|---|---|
| `hash` | SHA-256 of decoded bytes |
| `offset`, `stored_size` | stored payload extent |
| `original_size` | decoded byte size |
| `codec`, `codec_name` | codec identifier |
| `payload_sha256` | SHA-256 of stored payload |
| `solid` | optional solid-group descriptor |

The verification chain is:

```text
stored payload sha256 -> decoded chunk sha256 -> reconstructed file sha256 -> Merkle root
```

This chain is what allows HALO to use aggressive transforms while still making exactness auditable.

## 4. Compression Components

### 4.1 CDC Chunking

Large files may be split by content-defined chunking before per-chunk codec selection. File records keep ordered chunk refs, and reconstruction concatenates decoded chunks. CDC is useful when repeated or shifted content appears in large files, but it can also weaken compression if it prevents a stronger whole-file transform.

### 4.2 Solid Groups

Solid groups concatenate eligible files and encode the concatenation as one chunk. Each original file points to a slice of the decoded solid group. The reader verifies both the group hash and the per-file slice hash.

Implemented solid formats:

| solid format | chunk codec | intended input |
|---|---|---|
| `solid-zstd-v1` | zstd | fast fallback |
| `solid-lzma-v1` | xz | text/binary groups where LZMA wins |
| `solid-jsonl-lzma-v1` | JSONL column transform + xz | repeated JSONL files |
| `solid-csv-lzma-v1` | CSV column transform + xz | simple CSV files |
| `solid-llm-v1` | llm-ac | forced LLM text grouping |

The key B4 improvement came from allowing larger text-like solid groups and grouping JSONL files structurally instead of compressing each JSONL file independently.

### 4.3 Structural JSONL and CSV

HALO includes exact transposition transforms for simple structured text. For JSONL, the `HJSL2` frame stores rows as columns while preserving key order and observed separator style. For CSV, the `HCSV1` frame stores simple unquoted CSV by column. Encoders must roundtrip-check the transformed frame before accepting it.

These transforms are intentionally conservative. If records contain unsupported syntax, irregular keys, CR, NUL, or quoting that the simple parser cannot model exactly, HALO falls back to another codec.

### 4.4 Native Weight Codecs

HALO has native exact transforms for selected ML weight containers, including GGUF and safetensors. These transforms are not generative; the original bytes are reconstructed exactly. Current evidence shows modest but consistent wins on several model-weight corpora, including a focused safetensors LoRA set.

### 4.5 LLM Arithmetic Coding

HALO's experimental neural codec uses a language model to predict token probabilities and arithmetic-codes the token stream. Three frame profiles exist:

| frame | profile | behavior |
|---|---|---|
| `HLN1` | reset size-first | neural rANS payload, no sidecar |
| `HLN2` | fast sidecar | neural payload plus token sidecar for fast decode |
| `HLN3` | prefix size-first | prefix continuation across blocks |

`HLN3` was added to reduce the scale regression caused by context resets at chunk boundaries. It improves size on the 100 KiB enwik8 probe, but it remains sequential and slow.

## 5. Search Without Extraction

Search is implemented through two compact sections:

| section | role |
|---|---|
| MAN1 | binary file manifest; maps doc IDs to paths and file metadata |
| HIDX2 | seekable lexical postings blocks |

HIDX2 postings are range-readable. Queries only need to read blocks that can contain the requested terms, then hydrate ranked doc IDs through MAN1. The current archive profile caps HIDX2 stored bytes at 30% of stored payload bytes, and the dataset profile caps it at 20%. The cap is strict; the old byte floor was removed because it allowed small archives to exceed the intended budget.

On the big selective corpus, HALO reads less than 1% of archive bytes for selective query cases. On the refreshed indexed B4 docs corpus, the query `"memory corruption"` returns five hits without extraction, with 4,580 B consulted from a 55,583 B archive.

## 6. Methodology

All numbers in this draft are local benchmark artifacts recorded on 2026-07-08. Results are not cross-machine performance claims. The benchmark suite compares HALO against installed classical tools such as zip, zstd, and xz. `7z` was skipped where no `7z`, `7zz`, or `7za` binary was present.

The main benchmark axes are:

| ID | corpus or task | purpose |
|---|---|---|
| B1 | enwik8 slices and small text | codec-axis neural compression |
| B2 | source-code container | full archive overhead accounting |
| B3 | 15-version synthetic repo | CDC + solid compression on versioned files |
| B4 | docs/markdown/JSON corpus | real-ish docs compression and indexed archive |
| B5 | search byte moat | query without extraction |
| B6 | slow-link wall-clock | encode + transfer + decode |
| B7 | model/dataset archives | weight and dataset profile evidence |
| B8 | corruption recovery | parity and repair behavior |
| B9 | honesty contract | exactness contract surface |
| B10 | one-file marketing stack | public-facing headline check |

HALO results are counted only when verify and unpack/diff succeed where applicable.

## 7. Results

### 7.1 Rollup

Current evidence-backed status:

```text
Evidence-backed verdicts: 10/10
Full passes:              5/10
Broken today:             2/10
Partial / pending:        3/10
Final headline pass:      0/1
```

### 7.2 B1: Neural Codec Axis

| run | raw | HALO/neural | classical baseline | status |
|---|---:|---:|---:|---|
| Qwen 100 KiB | 100,000 B | 10,984 B, 0.8787 b/B | xz 33,016 B, zstd 33,744 B | byte-exact, below target |
| SmolLM2 HLN5 λ=0 prefix 100 KiB | 100,000 B | 11,227 B | xz 33,016 B | byte-exact, new best prefix |
| SmolLM2 HLN5 retrieval 100 KiB | 100,000 B | 11,228 B | λ=0 prefix 11,227 B | byte-exact, retrieval neutral |
| SmolLM2 HLN4 HRR routed 100 KiB | 100,000 B | 12,640 B | reset/batch 12,112 B, prefix 11,227 B | byte-exact, route miss |
| SmolLM2 HLN1 batch8 1 MB | 1,000,000 B | 123,840 B, 0.9907 b/B | xz 290,692 B | byte-exact, target miss |

The neural codec beats xz/zstd size on some bounded text probes but misses the target of less than 0.8 bits per byte at headline scale. The best 100 KiB SmolLM2 prefix path is now 11,227 B; HLN5 retrieval adds 1 B rather than improving compression, and HRR routing remains worse than reset/batch and prefix baselines.

### 7.3 B2: Source-Code Container

The bounded source-text preflight now beats `tar.xz`:

| method | bytes | notes |
|---|---:|---|
| raw | 14,231 | 3 file slices |
| `tar.xz` | 5,524 | baseline |
| old Qwen3.5 preflight | 17,505 | valid data, process aborted after CUDA cleanup |
| SmolLM2 HLN3 preflight | 4,104 | verify/unpack byte-exact, clean exit |

Breakdown for the current HALO archive:

| component | bytes |
|---|---:|
| llm-ac payloads | 2,609 |
| metadata + footer | 1,431 |
| fixed header | 64 |
| context/index/parity | 0 |

This is a bounded preflight pass, not a full source-tree B2 pass.

### 7.4 B3: Versioned Repo Corpus

The current B3 result is based on the pinned `b3_halo_versions_small` corpus in `benchmarks/corpora/PINNED.json`: 5,224,797 raw bytes, 720 files, 15 synthetic versions, canonical tar SHA-256 `b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467`.

| method | bytes | result |
|---|---:|---|
| raw pinned B3 corpus | 5,224,797 | 720 files, 15 synthetic versions |
| `tar.xz -9` | 71,940 | pinned classical baseline |
| `tar.xz -9e` | 70,240 | pinned pass bar |
| `tar.zstd -19` | 77,076 | pinned zstd baseline |
| HALO legacy whole solid/no-index | 101,911 | byte-exact, failed before MAN2 |
| HALO MAN2 no-index solid | 67,474 | byte-exact, PASS |

B3 now passes narrowly on the pinned corpus: 67,474 B is 2,766 B below the 70,240 B `tar.xz -9e` bar. The restrained interpretation is important. The earlier solid-gap verdict showed HALO's payload was already smaller than the tar stream payload: 65,124 B for the whole-corpus solid xz payload versus 70,240 B for the pinned `tar.xz -9e` archive. The failure was metadata: the old archive was 101,911 B, including 36,707 B of encoded metadata plus 80 B of header/footer. The manifest-slim verdict changed the default no-index solid manifest from `solid_files_v1` rows with per-file hashes and offsets to MAN2; the B3 MAN2 residual stores 27,423 raw manifest bytes as 1,168 B and leaves 1,102 B of archive metadata. This is a pinned-corpus pass for the no-index solid path, not a broad claim that all versioned repositories beat `tar.xz`.

### 7.5 B4: Docs/Markdown/JSON Corpus

The pinned B4 corpus has 89 files and 3,233,189 raw bytes. Its canonical tar SHA-256 is `64d077f5b114782a674a448ce3bfff7e35fa29ef0a263a3f75c69dda628dde3c`. Current B4 status uses the pinned `tar.xz -9e` bar from `benchmarks/corpora/PINNED.json` and the MAN2 measurement from `benchmarks/b3-manifest-slim-verdict.md`.

| method | bytes | verify / basis |
|---|---:|---|
| zip -9 | 464,030 | refreshed B4/B10 verdict |
| `tar.zstd -19` pinned | 19,191 | pinned baseline |
| `tar.xz -9` pinned | 13,868 | pinned baseline |
| `tar.xz -9e` pinned | 13,572 | pinned pass bar |
| `7z -mx=9` refreshed | 14,060 | refreshed B4/B10 verdict |
| HALO legacy whole solid/no-index | 18,397 | OK |
| HALO MAN2 no-index solid | 14,337 | OK |
| HALO whole solid/indexed | 55,583 | OK, query OK |

B4 is partial. The payload is good: the one-solid xz payload is 12,928 B, smaller than the 13,572 B pinned `tar.xz -9e` archive. The complete MAN2 no-index archive is still 14,337 B, which is 765 B above the pinned pass bar. MAN2 reduced no-index metadata from the old 5,389 B encoded metadata / 80 B header+footer shape to 1,067 B of metadata in the measured archive, but not enough to make the full archive pass. The indexed archive remains a separate search-capable artifact: it is 55,583 B and answers the `memory corruption` query without extraction, consulting 4,580 B according to the B4/B10 refresh verdict.

### 7.6 B5: Search Without Extraction

Selective query evidence:

| corpus | archive | byte-read result |
|---|---:|---:|
| small moat | 344,367 B | 7,605 B read, 2.2084% |
| big moat | 2,929,024 B | 24,525 B read, 0.8373% |
| big selective term | 2,929,024 B | 24,083 B read, 0.8222% |

The big selective cases meet the less-than-1% target. Small and common-query cases remain corpus-dependent.

### 7.7 B6: Slow-Link Wall-Clock

The slow-link formula is:

```text
total = encode + transfer + decode
```

The archived B6 run used the then-current B4 docs archive:

| method | bytes | total at 10 Mbps | total at 50 Mbps | total at 100 Mbps |
|---|---:|---:|---:|---:|
| `tar.xz -9` | 208,688 | 0.672 s | 0.539 s | 0.522 s |
| HALO structural solid/no-index | 208,376 | 6.287 s | 6.153 s | 6.137 s |

That run narrowly won transfer size but lost total wall-clock because structural solid encode/decode used slow xz-backed paths. The refreshed B4/B10 size rerun no longer has a no-index size win, so B6 remains broken rather than merely CPU-bound after a size flip.

### 7.8 B7: Dataset and Model Archives

Dataset profile on local Braindrop MEG metadata, rerun after the whole-solid and compact-manifest changes:

| method | bytes | raw ratio |
|---|---:|---:|
| raw | 17,495,412 | 1.00x |
| `tar.zstd -19` | 693,068 | 25.24x |
| `tar.xz -9e` | 610,652 | 28.65x |
| HALO dataset + index | 550,079 | 31.81x |

The indexed HALO dataset archive verifies and unpacks byte-exactly. The archive contains 534,285 B of stored payload, 3,132 B of compressed footer metadata, and 9,894 B of HIDX postings under the 20% dataset index budget. This is a modest pass: 1.11x smaller than `tar.xz -9e` and 1.26x smaller than `tar.zstd`, not a 2-4x headline.

### 7.9 B8 and B9: Recovery and Honesty Contract

Focused corruption recovery passes: a damaged archive localizes a payload hash mismatch, recovery reconstructs the damaged chunk, verify returns OK, and unpack/diff is exact. The honesty contract surfaces exact text, preserved metadata, exact binary, and a Merkle-root receipt.

### 7.10 B10: Marketing Stack

Bounded docs stack:

| item | bytes |
|---|---:|
| raw | 3,233,189 |
| zip -9 | 464,030 |
| zstd -19 | 19,123 |
| xz -9 | 14,180 |
| xz -9e | 13,812 |
| 7z -mx=9 | 14,060 |
| HALO whole solid/no-index | 18,397 |
| HALO whole solid/indexed | 55,583 |

HALO no longer crosses the `tar.xz -9e` line on the refreshed B4/B10 corpus. The indexed archive still answers `memory corruption --limit 5 --no-hrr` with five hits and 4,580 B consulted, but the final 2-4x marketing headline remains broken.

## 8. Discussion

The current results suggest that a searchable exact archive can approach strong solid classical compression on structured text corpora if it uses equivalent cross-file context and conservative structural transforms, but the refreshed B4 run does not beat `tar.xz -9e`. The B4 improvement path did not come from a neural model. It came from doing the same thing strong archivers do well: grouping related files and eliminating repeated syntactic structure.

The dataset result is more encouraging because HALO beats both `tar.zstd` and `tar.xz -9e` while carrying an index. The profile-aware CSV and JSONL transforms are a good fit for metadata-style corpora, where repeated columns and stable record structure dominate entropy.

The LLM codec is the least product-ready component. It shows real compression signal, but the runtime is severe and the quality target is unmet at scale. The B1 refresh improves the best 100 KiB prefix result to 11,227 B, but HLN5 retrieval is neutral and HRR routing does not beat the prefix path.

Search is one of the cleaner wins. MAN1 + HIDX2 can answer selective queries without extraction and with bounded index bytes. The strict index cap is important: without it, the index can silently erase any size win on small archives.

## 9. Limitations

The main limitations are:

1. The final headline pass is not achieved.
2. B4 no-index is still 765 B larger than the pinned `tar.xz -9e` bar: 14,337 B for HALO MAN2 versus 13,572 B.
3. Indexed B4 archives are larger than `tar.xz -9e`, even though query without extraction works.
4. B6 wall-clock loses badly after structural solid compression because xz encode/decode dominates runtime.
5. LLM compression is byte-exact but too slow and below the target entropy threshold at 100 KiB and 1 MB scale.
6. Donor-delta for B3 is falsified under the measured mechanism: the best in-container delta archive is 177,336 B, and even the oracle same-path previous-version bound is 151,409 B, so solid-window compression beats single-donor per-file delta on this multi-version corpus.
7. HSY1 archive sync passes its <25% whole-transfer target at 255,294 B, but rsync is still smaller for the measured tree update at 109,120 B.
8. The dataset corpus is local and should be expanded with public reproducible corpora.
9. The current structural parsers are conservative and do not support full CSV or arbitrary JSON formatting.
10. The benchmark environment is local; performance numbers should not be treated as general hardware claims.
11. `7z` comparisons are incomplete where no `7z`, `7zz`, or `7za` binary is installed.

## 10. Future Work

High-priority engineering work:

1. Close the remaining B4 framing gap: 14,337 B MAN2 no-index versus the 13,572 B pinned `tar.xz -9e` bar leaves 765 B to remove without weakening integrity.
2. Make B6 pass by replacing slow external xz calls with faster in-process LZMA or alternative structural coding paths.
3. Scale full B2 llm-ac from the bounded 3-file preflight to the full source tree.
4. Optimize HLN3 prefix continuation with batched or cached context reuse.
5. Add public dataset corpora for JSONL, CSV, and Parquet.
6. Keep HIDX2 budget enforcement strict and test recall under pruning.
7. Expand sanitizer and mutation fuzzing into corpus-guided fuzzing before format freeze.
8. Add reproducible scripts for every table in this paper.

Research questions:

1. Can neural prediction beat structural classical compression after model and metadata overhead?
2. What is the best split between exact structural transforms and learned probability models?
3. Can search indexes be compressed jointly with payload structure instead of appended as overhead?
4. Can exact archive contracts coexist with useful semantic indexes without confusing generated previews with original data?

## 11. Conclusion

HALO demonstrates that a byte-exact searchable archive can combine solid compression, structural text transforms, integrity receipts, recovery, targeted query, and archive-level sync. The current prototype has real evidence: B3 now narrowly beats the pinned `tar.xz -9e` bar with MAN2 on the no-index solid path, B7 beats strong classical baselines on a dataset metadata corpus, B5 proves selective search without extraction, B8/B9 verify recovery and exactness contracts, and B4/B10 still verify and search correctly even though B4 remains 765 B short of its pinned no-index size bar.

The honest conclusion is still restrained. HALO is not yet a finished replacement for `tar.xz` or `7z`, and it has not earned the final holy-shit headline. Its best compression wins are narrow or corpus-specific, B4 and B6 remain blockers, and its neural path is too slow. The next milestone is to convert the current B3, B7, B5, recovery, sync, and exactness wins into broad, reproducible, indexed, wall-clock-competitive compression wins.

## Appendix A: Current Benchmark Status

```text
Evidence-backed verdicts: 10/10
Full passes:              5/10
Broken today:             2/10
Partial / pending:        3/10
Final headline pass:      0/1
```

| benchmark | status |
|---|---|
| B1 codec-axis | Partial; best SmolLM2 prefix is 11,227 B, retrieval/HRR do not improve it |
| B2 source-code container | Partial / bounded preflight pass |
| B3 versioned repo | Pass on pinned corpus with MAN2 no-index solid archive |
| B4 docs/markdown/JSON | Partial; payload beats xz, archive is 765 B short |
| B5 search without extraction | Pass |
| B6 slow-link wall-clock | Broken |
| B7 model/dataset archive | Pass, modest size win |
| B8 corruption recovery | Pass |
| B9 honesty contract | Pass |
| B10 one-file marketing demo | Broken |

## Appendix B: Source Artifacts

Primary status and spec artifacts:

```text
benchmarks/benchmark-status.md
benchmarks/corpora/PINNED.json
benchmarks/b3-solid-gap-verdict.md
benchmarks/b3-manifest-slim-verdict.md
benchmarks/hdd1-b3-verdict.md
benchmarks/hsy1-sync-verdict.md
benchmarks/b4-b10-refresh-verdict.md
benchmarks/hln5-retrieval-codec.md
benchmarks/hrr-routed-codec.md
archive/markdown/HALO_V0_2_SPEC.md
archive/markdown/AGENTS.md
```

## Appendix C: External References

1. XZ Utils official project documentation: https://tukaani.org/xz/

This draft should be regenerated after the next benchmark refresh rather than edited into a stronger claim by hand.
