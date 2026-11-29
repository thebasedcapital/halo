# B3 manifest slim verdict
## Verdict
B3 **PASS**: current default no-index solid MAN2 + slim-v3 footer metadata archive is 66,616 B, 3,624 B under the pinned `tar.xz -9e` target of 70,240 B.
B4 **PASS**: current default no-index solid MAN2 + slim-v3 footer metadata archive is 12,720 B, 852 B under the pinned `tar.xz -9e` target of 13,572 B.
Integrity semantics are preserved by retaining the solid chunk payload SHA-256, decoded solid chunk SHA-256/Merkle receipt, MAN2 section payload SHA-256, and deterministic per-file byte ranges. Per-file SHA-256 entries remain omitted by default and available with `--file-hashes`; old HZJ1/zlib metadata and MAN2 sections are still read.
## Before: B3 compact `solid_files_v1` metadata composition
| item | bytes | note |
|---|---:|---|
| archive | 101,911 | legacy no-index solid archive packed before this change |
| encoded metadata (HZJ1/zlib) | 36,707 | footer-referenced metadata blob |
| uncompressed metadata JSON | 92,064 | decoded metadata JSON |
| `solid_files_v1` JSON object | 89,248 | compact manifest object inside metadata |
| `solid_files_v1.files` rows JSON | 89,126 | 720 `[path,size,sha256,offset]` rows |
| row paths, JSON string encoded | 29,340 | uncompressed row column bytes |
| row sizes, decimal JSON | 3,075 | uncompressed row column bytes |
| row per-file SHA-256 strings | 47,520 | dominant uncompressed column |
| row solid offsets, decimal JSON | 4,870 | redundant with prefix sums in MAN2 |
| row JSON framing | 4,321 | brackets, commas, quotes beyond values |
| marginal compressed cost: full `solid_files_v1` | 35,722 | encoded metadata shrink if the object is removed |
| marginal compressed cost: SHA strings | 29,094 | encoded metadata shrink if hashes are blanked |
| marginal compressed cost: offsets | 3,243 | encoded metadata shrink if offsets are zeroed |
| marginal compressed cost: paths | 2,565 | encoded metadata shrink if paths are blanked |
| marginal compressed cost: sizes | 290 | encoded metadata shrink if sizes are zeroed |

## After: MAN2 residual + slim-v3 footer composition
| corpus | MAN2 raw | MAN2 stored | MAN2 codec kept | payload | footer metadata | header+footer | unaccounted |
|---|---:|---:|---|---:|---:|---:|---:|
| B3 | 27,423 | 1,168 | `halo-solid-files-v2-xz` | 65,124 | 244 | 80 | 0 |
| B4 | 1,075 | 262 | `halo-solid-files-v2-zlib` | 12,176 | 202 | 80 | 0 |

The MAN2 encoder still chooses the smaller of zlib/xz/raw for the binary file table. The footer metadata is now HZM3/slim-v3 for eligible one-solid no-index archives; decode expands it back to the normal JSON contract/manifest/chunk view for existing readers. MAN2 flags are `0` for both default archives: sorted path order equals solid chunk order, so no permutation table is stored, and per-file hashes are not stored. The xz solid payload path now uses the faster `xz -3` only for medium-size raw streams (64 KiB to <4 MiB), keeping B4 at 12,176 B payload while preserving B3's `xz -9e` 65,124 B payload and small MAN2 xz sections.

## B3/B4 measurements vs pinned baselines
| corpus | files | pinned `tar.xz -9e` target | previous MAN2 | current HALO | payload | MAN2 section | metadata | pack s | verify s | unpack s | verify | diff | result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| B3 | 720 | 70,240 | 67,474 | 66,616 | 65,124 | 1,168 | 244 | 1.44 | 0.49 | 0.49 | ok=true files=720 chunks=1 | byte-exact | PASS |
| B4 | 89 | 13,572 | 14,337 | 12,720 | 12,176 | 262 | 202 | 0.74 | 0.10 | 0.10 | ok=true files=89 chunks=1 | byte-exact | PASS |

## Integrity and compatibility checks
| check | command | observed result |
|---|---|---|
| B3 verify | `./build/cmake-native/halo_archive_cli verify build/b4-close/b3-after.halo` | rc=0, ok=true, files=720, chunks=1 |
| B3 unpack diff | `diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/b4-close/b3-unpack` | rc=0, byte-exact |
| B4 verify | `./build/cmake-native/halo_archive_cli verify build/b4-close/b4-after.halo` | rc=0, ok=true, files=89, chunks=1 |
| B4 unpack diff | `diff -qr build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/b4-close/b4-unpack` | rc=0, byte-exact |
| B4 contract | `./build/cmake-native/halo_cli contract build/b4-close/b4-after.halo` | text=exact, metadata=preserved, binary=exact, receipt=sha256-merkle-l4-exact |
| legacy HZJ1/MAN2 verify | `./build/cmake-native/halo_archive_cli verify build/b4-close/b4-before.halo` | rc=0, ok=true, files=89, chunks=1 |

## Exact commands
- `cmake --build build/cmake-native --target halo_archive_cli halo_container_cli halo_cli -j8`
- `/usr/bin/time -f 'pack_seconds=%e' ./build/cmake-native/halo_archive_cli pack build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/b4-close/b3-after.halo --no-index`
- `/usr/bin/time -f 'verify_seconds=%e' ./build/cmake-native/halo_archive_cli verify build/b4-close/b3-after.halo`
- `/usr/bin/time -f 'unpack_seconds=%e' ./build/cmake-native/halo_archive_cli unpack build/b4-close/b3-after.halo build/b4-close/b3-unpack --overwrite`
- `diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/b4-close/b3-unpack`
- `/usr/bin/time -f 'pack_seconds=%e' ./build/cmake-native/halo_archive_cli pack build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/b4-close/b4-after.halo --no-index`
- `/usr/bin/time -f 'verify_seconds=%e' ./build/cmake-native/halo_archive_cli verify build/b4-close/b4-after.halo`
- `/usr/bin/time -f 'unpack_seconds=%e' ./build/cmake-native/halo_archive_cli unpack build/b4-close/b4-after.halo build/b4-close/b4-unpack --overwrite`
- `diff -qr build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/b4-close/b4-unpack`
- `./build/cmake-native/halo_cli contract build/b4-close/b4-after.halo`

## PASS/FAIL
- B3 PASS: 66,616 B <= 70,240 B; margin 3,624 B.
- B4 PASS: 12,720 B <= 13,572 B; margin 852 B.
