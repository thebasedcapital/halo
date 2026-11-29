# Docs corpus + one-file marketing verdict

Corpus: `build/bench-docs-marketing/docs-json-corpus` — 89 files, 3,233,189 raw bytes.
Artifacts: `build/bench-docs-marketing/archives/`.
Progress: `[█████] 5/5 bounded steps complete` (`7z` checked and skipped: no `7z`/`7zz`/`7za` on PATH). Refreshed 2026-07-08 with native structural solid grouping.

## Benchmark 4 — docs / markdown / JSON corpus

| method | command | bytes | raw ratio | pack time | verify |
|---|---|---:|---:|---:|:---:|
| zip -9 | `zip -9 -r -q build/bench-docs-marketing/archives/docs-json-corpus.zip docs-json-corpus` | 814,357 | 3.97× | 0.137s | — |
| tar.zstd -19 | `tar -C build/bench-docs-marketing -cf - docs-json-corpus \| zstd -19 -q -c > build/bench-docs-marketing/archives/docs-json-corpus.tar.zst` | 213,001 | 15.18× | 1.071s | — |
| tar.xz -9 | `tar -C build/bench-docs-marketing -cf - docs-json-corpus \| xz -9 -c > build/bench-docs-marketing/archives/docs-json-corpus.tar.xz` | 208,688 | 15.49× | 0.522s | — |
| 7z -mx=9 | `7z a -mx=9 docs-json-corpus.7z docs-json-corpus` | skipped | — | — | no binary |
| HALO no-llm | legacy Python `pack_archive(... enable_llm=False)` result, superseded by native `halo_cli pack` | 3,290,223 | 0.98× | 79.005s | ✓ |
| HALO native solid/no-index | `build/cmake-native/halo_cli pack build/bench-docs-marketing/docs-json-corpus build/solid-refresh/archives/docs-solid.halo --no-context` | 780,626 | 4.14× | 0.170s | ✓ |
| HALO native solid/indexed | `build/cmake-native/halo_cli pack build/bench-docs-marketing/docs-json-corpus build/solid-refresh-index/docs-solid-index.halo --no-context --index` | 1,039,874 | 3.11× | 2.200s | ✓ |
| HALO structural solid/no-index | `build/cmake-native/halo_cli pack build/bench-docs-marketing/docs-json-corpus build/b4-struct-refresh-v4/docs.halo` | 208,376 | 15.52× | 3.75s | ✓ |
| HALO structural solid/indexed | `build/cmake-native/halo_cli pack build/bench-docs-marketing/docs-json-corpus build/b4-struct-refresh-index-v2/docs-indexed.halo --index` | 251,192 | 12.87× | 5.28s | ✓ |

Payload split for the structural solid pass:

```text
payload:         201,788 B
metadata/footer:   6,524 B
chunks:          2
solid text:      1,869,725 B -> 15,308 B (solid-lzma-v1)
solid JSONL:     1,363,464 B -> 186,480 B (solid-jsonl-lzma-v1)
```

Verdict: **PASS, but by a thin margin**. Native structural solid/no-index is 312 B smaller than tar.xz and 4,625 B smaller than tar.zstd, with byte-exact verify/unpack. Indexed/searchable HALO is 251,192 B; HIDX2 is capped at 30% of payload (`9,826 B <= 60,536 B`) and the `memory corruption` query returns 5 hits without extraction.

## Benchmark 6 — slow-link wall-clock on docs corpus

Formula: `total = encode + transfer + decode`; transfer uses decimal Mbps.

| method | archive bytes | encode | decode | total @10Mbps | total @50Mbps | total @100Mbps | verify |
|---|---:|---:|---:|---:|---:|---:|:---:|
| zip -9 | 814,357 | 0.138s | 0.031s | 0.820s | 0.299s | 0.234s | ✓ |
| tar.zstd -19 | 213,001 | 0.913s | 0.014s | 1.097s | 0.961s | 0.944s | ✓ |
| tar.xz -9 | 208,688 | 0.466s | 0.040s | 0.672s | 0.539s | 0.522s | ✓ |
| HALO native solid/no-index | 780,626 | 0.170s | 0.090s | 0.885s | 0.385s | 0.322s | ✓ |
| HALO structural solid/no-index | 208,376 | 3.750s | 2.370s | 6.287s | 6.153s | 6.137s | ✓ |

Verdict: **BROKEN for wall-clock**. The structural archive size now narrowly flips transfer-only against tar.xz, but pack/unpack cost dominates. HALO loses at 10/50/100 Mbps until structural solid encode/decode is made faster or cached.

## Benchmark 10 — one-file marketing demo

| line item | target sketch | bounded observed |
|---|---:|---:|
| raw | 1.00 GB | 3,233,189 B |
| zip -9 | 310 MB | 814,357 B |
| zstd -19 | 250 MB | 213,001 B |
| xz -9 | 230 MB | 208,688 B |
| 7z | 220 MB | skipped: no binary |
| .halo native structural/no-index | 70 MB | 208,376 B |
| .halo native structural/indexed | 70 MB | 251,192 B |

| follow-up | command | evidence |
|---|---|---|
| search without extraction | `build/cmake-native/halo_container_cli query build/b4-struct-refresh-index-v2/docs-indexed.halo "memory corruption" --limit 5 --no-hrr` | 5 hits, extraction_required=false, 3,177 B consulted (1.2648%) |
| verify archive | `build/cmake-native/halo_cli verify build/b4-struct-refresh-v4/docs.halo` | ok=true, 89 files |

Verdict: **PARTIAL for the marketing-size claim**. Native HALO is now slightly smaller than tar.xz on this bounded corpus, but the win is 312 B, not the promised 2-4x headline. Indexed/searchable HALO remains larger than tar.xz.
