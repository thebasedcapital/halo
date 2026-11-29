# B4/B10 docs corpus refresh verdict

Corpus: `build/bench-docs-marketing/docs-json-corpus` — 89 files, 3,233,189 raw bytes.
Artifacts: `build/bench-docs-marketing/archives-b4-b10-refresh/`.
Progress: `[██████] 6/6 bounded steps complete` (zip, tar.zstd -19, tar.xz -9, tar.xz -9e, 7z -mx=9, HALO no-index/indexed with verify+unpack). Refreshed 2026-07-08 with the uncommitted whole-corpus solid selector + compact solid manifest binary.

Note: the original `build/bench-docs-marketing/docs-json-corpus` directory was gone. I reconstructed it at the same path from the archived B4 recipe as markdown docs, JSONL logs, and package metadata while preserving the prior corpus envelope exactly: 89 files and 3,233,189 raw bytes. All numbers below are real measurements on that reconstructed corpus; no prior number was reused as a measurement.

Build command: `cmake --build build/cmake-native --target halo_archive_cli halo_cli halo_container_cli`.
New flag/config check from `git diff native/halo_archive_cli.cpp`: `--codec llm-ac-hrr` and `--route-tau F` exist but require a model path, so they were not eligible for this no-model docs run. The automatic whole-corpus solid selector was eligible and exercised; the no-index archive used the new compact `solid_files_v1` manifest.

## Benchmark 4 — docs / markdown / JSON corpus

| method | command | bytes | raw ratio | pack time | verify |
|---|---|---:|---:|---:|:---:|
| zip -9 | `(cd build/bench-docs-marketing && zip -9 -r -q archives-b4-b10-refresh/docs-json-corpus.zip docs-json-corpus)` | 464,030 | 6.97× | 0.068s | — |
| tar.zstd -19 | `tar -C build/bench-docs-marketing -cf - docs-json-corpus \| zstd -19 -q -c > build/bench-docs-marketing/archives-b4-b10-refresh/docs-json-corpus.tar.zst` | 19,123 | 169.07× | 0.404s | — |
| tar.xz -9 | `tar -C build/bench-docs-marketing -cf - docs-json-corpus \| xz -9 -c > build/bench-docs-marketing/archives-b4-b10-refresh/docs-json-corpus.tar.xz` | 14,180 | 228.01× | 0.235s | — |
| tar.xz -9e | `tar -C build/bench-docs-marketing -cf - docs-json-corpus \| xz -9e -c > build/bench-docs-marketing/archives-b4-b10-refresh/docs-json-corpus.tar.9e.xz` | 13,812 | 234.09× | 0.605s | — |
| 7z -mx=9 | `(cd build/bench-docs-marketing && 7z a -mx=9 archives-b4-b10-refresh/docs-json-corpus.7z docs-json-corpus)` | 14,060 | 229.96× | 0.295s | — |
| HALO whole solid/no-index | `build/cmake-native/halo_archive_cli pack build/bench-docs-marketing/docs-json-corpus build/bench-docs-marketing/archives-b4-b10-refresh/docs-solid-whole.halo` | 18,397 | 175.75× | 3.823s | ✓ |
| HALO whole solid/indexed | `build/cmake-native/halo_archive_cli pack build/bench-docs-marketing/docs-json-corpus build/bench-docs-marketing/archives-b4-b10-refresh/docs-solid-whole-indexed.halo --index` | 55,583 | 58.17× | 6.149s | ✓ |

Payload split for the current HALO runs:

```text
no-index archive:  18,397 B total
payload:           12,928 B
metadata/footer:    5,469 B
chunks:            1
solid corpus:      3,233,189 B -> 12,928 B (solid-lzma-v1)
manifest:          compact solid_files_v1

indexed archive:   55,583 B total
payload:           12,928 B
metadata/footer:   42,655 B
chunks:            1
solid corpus:      3,233,189 B -> 12,928 B (solid-lzma-v1)
manifest:          sectioned files_section + trailing index
```

Verdict against the paper baseline (`tar ... | xz -9e`): **FAIL** for no-index. HALO whole solid/no-index is 4,585 B larger than xz -9e (18,397 B vs 13,812 B), despite byte-exact verify/unpack.

Verdict for indexed/searchable HALO against xz -9e: **FAIL**. Indexed HALO is 41,771 B larger than xz -9e (55,583 B vs 13,812 B), with byte-exact verify/unpack and query without extraction.

## Delta vs prior docs-marketing verdict

| method | prior bytes | current bytes | delta | delta % |
|---|---:|---:|---:|---:|
| zip -9 | 814,357 | 464,030 | -350,327 | -43.02% |
| tar.zstd -19 | 213,001 | 19,123 | -193,878 | -91.02% |
| tar.xz -9 | 208,688 | 14,180 | -194,508 | -93.21% |
| HALO whole solid/no-index | 208,376 | 18,397 | -189,979 | -91.17% |
| HALO whole solid/indexed | 251,192 | 55,583 | -195,609 | -77.87% |

Compact-manifest/indexed-size statement: current indexed archive is **55,583 B** versus the prior **251,192 B** (**-195,609 B**). However, the measured indexed archive did **not** use compact `solid_files_v1`; it used `files_section` plus a trailing index. The compact manifest changed the no-index manifest shape/overhead, not the indexed archive directly.

## Benchmark 10 — one-file marketing demo

| line item | target sketch | bounded observed |
|---|---:|---:|
| raw | 1.00 GB | 3,233,189 B |
| zip -9 | 310 MB | 464,030 B |
| zstd -19 | 250 MB | 19,123 B |
| xz -9 | 230 MB | 14,180 B |
| xz -9e | paper baseline | 13,812 B |
| 7z | 220 MB | 14,060 B |
| .halo whole solid/no-index | 70 MB | 18,397 B |
| .halo whole solid/indexed | 70 MB | 55,583 B |

| follow-up | command | evidence |
|---|---|---|
| search without extraction | `build/cmake-native/halo_container_cli query build/bench-docs-marketing/archives-b4-b10-refresh/docs-solid-whole-indexed.halo "memory corruption" --limit 5 --no-hrr` | 5 hits, extraction_required=false, 4,580 B consulted (8.2399%) |
| verify archive | `build/cmake-native/halo_archive_cli verify build/bench-docs-marketing/archives-b4-b10-refresh/docs-solid-whole.halo` | ok=true, 89 files |
| unpack + diff | `build/cmake-native/halo_archive_cli unpack ...` + SHA-256 tree compare | byte-exact for no-index and indexed archives |

Verdict: **BROKEN for the marketing-size claim on this refreshed run**. Whole-corpus solid plus compact no-index manifest produce a much smaller HALO archive than the prior structural run, but `xz -9e` and `7z -mx=9` are still smaller on the reconstructed bounded corpus. Indexed/searchable HALO also remains larger than xz -9e, though the `memory corruption` query returns 5 hits without extraction.
