# B3 solid-stream gap verdict

## Verdict

The 101,911 B vs 70,240 B B3 gap is **not** an xz stream-construction failure. The current default HALO B3 payload is one whole-corpus solid stream encoded by external `xz -9e`, in the same lexicographic file order as the pinned tar name order, and it is **smaller** than the tar stream payload comparison.

Dominant measured cause: **HALO metadata / compact solid manifest overhead**.

No code change was made in `native/halo_archive_cli.cpp`: the contained fixes allowed by the assignment (preset/flags, group splitting, ordering) are already satisfied by the current code path. Closing the remaining gap requires a metadata/container-format change or dropping/compacting per-file integrity data, not a safe solid-stream change.

## Pinned corpus and current HALO reality

| item | B3 value | B4 value |
|---|---:|---:|
| corpus | `build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small` | `build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus` |
| files | 720 | 89 |
| raw bytes | 5,224,797 | 3,233,189 |
| pinned `tar --sort=name ... | xz -9e` | 70,240 B | 13,572 B |
| HALO default archive | 101,911 B | 18,397 B |
| HALO payload store | 65,124 B | 12,928 B |
| HALO encoded metadata | 36,707 B | 5,389 B |
| header + footer | 80 B | 80 B |
| verify + unpack + `diff -qr` | PASS | PASS |

B3 current-default timing on this workstation:

| operation | seconds |
|---|---:|
| pack | 6.751 |
| verify | 36.957 |
| unpack | 40.676 |

B4 current-default timing:

| operation | seconds |
|---|---:|
| pack | 3.826 |
| verify | 3.007 |
| unpack | 2.906 |

## Code-path facts recorded

From `native/halo_archive_cli.cpp`:

- Entry collection sorts by `archive_path` lexicographically (`collect_entries`, lines 632-650 in the snapshot read during diagnosis).
- Whole-solid planning is enabled up to `kSolidWholeCorpusMaxRaw = 8 * 1024 * 1024`; B3 is 5,224,797 B, so it fits one whole group.
- `plan_solid_groups` returned a single whole plan because `whole_group->stored_payload.size() + 64 < current_bytes`.
- The solid encoder tries zstd first, then `xz_encode_external(group.raw)` and keeps xz when smaller.
- `xz_encode_external` shells out to `xz -9e -c`; this is **not** in-process liblzma and not plain `-9`.
- CDC does not transform the solid bytes here: solid candidates require `entry.chunks.size() == 1`, and the largest B3 file is only 24,007 B (below the 256 KiB CDC threshold).
- Compact solid manifest is active (`manifest.solid_files_v1`), with 720 B3 rows and 89 B4 rows.
- Recent git context observed before writing: last relevant `native/halo_archive_cli.cpp` commits include `c733c14 Add structural solid archive wins` and `6f2f3f8 Default solid archives for indexed packs`; the working diff for this file already contained the whole-solid additions (`kSolidWholeCorpusMaxRaw`, compact manifest, delta/HRR work). I did not add further code changes.

B3 solid group:

| group | raw bytes | stored bytes | codec | format | files |
|---:|---:|---:|---|---|---:|
| 0 | 5,224,797 | 65,124 | xz | solid-lzma-v1 | 720 |

B3 first files in stream order:

1. `v00/00_.soulforge__sessions__b19c3521-3c4a-4a87-845e-2b2e375a34e5__meta.json`
2. `v00/01_CMakeLists.txt`
3. `v00/02_benchmark-src.json`
4. `v00/03_benchmarks__container-axis.json`
5. `v00/04_benchmarks__docs-marketing-verdict.json`

The measured HALO order equals the raw file-name-sorted order used for the concatenation ladder.

## Controlled ladder on identical B3 corpus bytes

| ladder step | bytes | isolates |
|---|---:|---|
| (a) canonical `tar --sort=name ... | xz -9e` | 70,240 | pinned reference including tar headers/padding |
| (b) concatenate files in HALO solid order -> `xz -9e` | 65,124 | HALO raw stream with no container metadata |
| (c) concatenate files in tar/name-sorted order -> `xz -9e` | 65,124 | ordering check |
| (d) HALO exact per-group raw streams -> `xz -9e` | 65,124 | group-split check |
| (e) HALO actual preset on (c) | 65,124 | preset/flag check; HALO preset is external `xz -9e` |
| control: (c) -> `xz -9` | 65,780 | confirms `-9e` is 656 B better here |

Measured stream components:

| component | bytes |
|---|---:|
| ordering loss: (b) - (c) | 0 |
| group-split loss: (d) - (b) | 0 |
| preset loss: (e) - (c) | 0 |
| CDC loss | 0 |
| tar framing effect: (a) - (c) | +5,116 against tar; HALO raw concatenation is smaller |

## Gap decomposition

The top-line gap is:

`101,911 - 70,240 = 31,671 B`.

Exact measured decomposition:

| component | bytes | note |
|---|---:|---|
| HALO solid payload vs tar reference | -5,116 | HALO raw concatenation xz stream is 65,124 B, tar stream is 70,240 B |
| HALO fixed header | +64 | fixed 64-byte archive header |
| HALO zlib metadata | +36,707 | includes compact solid manifest |
| HALO footer | +16 | fixed footer |
| **sum** | **31,671** | exact; error 0 B |

Metadata detail for B3:

| metadata item | bytes |
|---|---:|
| encoded metadata (zlib) | 36,707 |
| uncompressed metadata JSON | 92,064 |
| manifest JSON inside metadata | 89,914 |
| `solid_files_v1.files` rows JSON | 89,126 |
| marginal compressed manifest contribution | 35,821 |
| chunks JSON | 465 |
| marginal compressed chunks contribution | 170 |

So the compact manifest is compact structurally versus full per-file records, but it still carries 720 path/size/sha/offset rows. The random per-file SHA-256 hex strings and path table dominate the compressed metadata.

## B4 guardrail

No default-path code change was made, so B4 cannot regress. Current B4 still verifies and unpacks byte-exactly:

| item | bytes |
|---|---:|
| B4 `tar | xz -9e` | 13,572 |
| B4 HALO default | 18,397 |
| B4 one solid xz payload | 12,928 |
| B4 encoded metadata | 5,389 |
| B4 fixed header+footer | 80 |

## PASS/FAIL

| corpus | before HALO | after HALO | xz -9e target | result |
|---|---:|---:|---:|---|
| B3 | 101,911 | 101,911 | 70,240 | FAIL vs tar.xz because metadata dominates |
| B4 | 18,397 | 18,397 | 13,572 | FAIL vs tar.xz; no regression |

## Artifacts

- Raw working artifacts: `build/b3-solid-gap/`
- Machine-readable verdict: `benchmarks/b3-solid-gap-verdict.json`
