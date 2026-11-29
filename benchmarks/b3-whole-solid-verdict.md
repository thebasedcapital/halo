# B3 Whole-Solid + Compact Manifest Verdict

Date: 2026-07-08

```text
[██████░░░░] FAIL: best byte-exact HALO does not beat tar.xz -9e
corpus:       build/bench3-versioned/corpus/halo-versions-small
raw:          5,224,797 B | 720 files | 15 synthetic versions
tar.xz -9:       73,944 B | 70.66x | 0.99s
tar.xz -9e:      72,112 B | 72.45x | 1.58s
best HALO:      101,911 B | 51.27x | 1.41x tar.xz -9e | verify/unpack OK
delta:          +29,799 B vs tar.xz -9e | +27,967 B vs tar.xz -9
```

## Corpus note

The archived B3 verdict names `build/bench3-versioned/corpus/halo-versions-small` and records 5,224,797 B, 720 files, 15 synthetic versions, but that tree was not present on disk and the archived verdict did not include a complete deterministic generator. I reconstructed a versioned source/doc tree at the same path, with the same raw byte count and file count, then reran every classical baseline and HALO row on that exact tree. This makes the table apples-to-apples for the current run, but it is not claimed to be byte-identical to the missing old tree. Reconstruction details are in `build/bench3-versioned/reconstruction-manifest.json`.

Prior archived reference: tar.xz -9 was 98,920 B and HALO CDC+solid was 117,084 B on the old missing corpus.

## Size table

| method | bytes | raw ratio | vs tar.xz -9e | time | verify | notes |
|---|---:|---:|---:|---:|:---:|---|
| tar.xz -9 | 73,944 | 70.66x | 1.03x | pack 0.99s | n/a | baseline |
| tar.xz -9e | 72,112 | 72.45x | 1.00x | pack 1.58s | n/a | baseline |
| tar.zstd -19 | 77,170 | 67.71x | 1.07x | pack 0.47s | n/a | baseline |
| halo default --no-context | 101,911 | 51.27x | 1.41x | pack 6.71s / unpack 33.30s | OK | 1 chunk; compact `solid_files_v1`; solid-lzma-v1; 720 rows; payload 65,124 B; metadata+footer 36,723 B |
| halo explicit --solid --no-context | 101,911 | 51.27x | 1.41x | pack 6.66s / unpack 34.44s | OK | 1 chunk; compact `solid_files_v1`; solid-lzma-v1; 720 rows; payload 65,124 B; metadata+footer 36,723 B |
| halo --solid --no-index --no-context | 101,911 | 51.27x | 1.41x | pack 6.84s / unpack 34.41s | OK | 1 chunk; compact `solid_files_v1`; solid-lzma-v1; 720 rows; payload 65,124 B; metadata+footer 36,723 B |
| halo --no-solid --no-context | 1,467,586 | 3.56x | 20.35x | pack 3.31s / unpack 0.12s | OK | 720 chunks; full file manifest; payload 1,332,324 B; metadata+footer 135,198 B |

## Verdict

**FAIL vs `tar.xz -9e`**: best byte-exact HALO is `halo default --no-context` at 101,911 B, which is 29,799 B larger than `tar.xz -9e` (72,112 B).

**FAIL vs `tar.xz -9`**: best byte-exact HALO is 27,967 B larger than `tar.xz -9` (73,944 B).

The new whole-solid selector did trigger on this 5.2 MB eligible reconstructed tree: the default/solid archives have one stored chunk, `solid-lzma-v1`, and a compact `solid_files_v1` manifest with 720 rows. The compact manifest keeps metadata+footer to 36,723 B, but the whole-solid archive still loses because tar.xz -9e compresses the same tar stream to 72,112 B while HALO stores 65,124 B payload plus container metadata/footer.

80-file smoke context from the paper: whole-solid selected one solid chunk and round-tripped byte-exactly, but the tiny smoke archive was 13,737 B vs 9,404 B for `tar.xz -9e`; fixed metadata dominated there too.

## Exact commands

```bash
cmake --build build/cmake-native --target halo_archive_cli halo_cli halo_container_cli
tar -C build/bench3-versioned/corpus -cf - halo-versions-small | xz -9 -c > build/b3-whole-solid-rerun/b3.tar.xz9
tar -C build/bench3-versioned/corpus -cf - halo-versions-small | xz -9e -c > build/b3-whole-solid-rerun/b3.tar.xz9e
tar -C build/bench3-versioned/corpus -cf - halo-versions-small | zstd -19 -q -c > build/b3-whole-solid-rerun/b3.tar.zst19
build/cmake-native/halo_archive_cli pack build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/default.halo --no-context
build/cmake-native/halo_archive_cli verify build/b3-whole-solid-rerun/default.halo
build/cmake-native/halo_archive_cli unpack build/b3-whole-solid-rerun/default.halo build/b3-whole-solid-rerun/default_out --overwrite
diff -qr build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/default_out
build/cmake-native/halo_archive_cli pack build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/solid.halo --solid --no-context
build/cmake-native/halo_archive_cli verify build/b3-whole-solid-rerun/solid.halo
build/cmake-native/halo_archive_cli unpack build/b3-whole-solid-rerun/solid.halo build/b3-whole-solid-rerun/solid_out --overwrite
diff -qr build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/solid_out
build/cmake-native/halo_archive_cli pack build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/solid-noindex.halo --solid --no-index --no-context
build/cmake-native/halo_archive_cli verify build/b3-whole-solid-rerun/solid-noindex.halo
build/cmake-native/halo_archive_cli unpack build/b3-whole-solid-rerun/solid-noindex.halo build/b3-whole-solid-rerun/solid-noindex_out --overwrite
diff -qr build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/solid-noindex_out
build/cmake-native/halo_archive_cli pack build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/nosolid.halo --no-solid --no-context
build/cmake-native/halo_archive_cli verify build/b3-whole-solid-rerun/nosolid.halo
build/cmake-native/halo_archive_cli unpack build/b3-whole-solid-rerun/nosolid.halo build/b3-whole-solid-rerun/nosolid_out --overwrite
diff -qr build/bench3-versioned/corpus/halo-versions-small build/b3-whole-solid-rerun/nosolid_out
```
