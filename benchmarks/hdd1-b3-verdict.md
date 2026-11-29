# HDD1 B3 Verdict

Date: 2026-07-08

```text
[██████░░░░] FAIL: best byte-exact HALO does not beat pinned tar.xz -9e
corpus:       build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small
pin sha:      b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467
raw:          5,224,797 B | 720 files | 15 versions
tar.xz -9:       71,940 B | 72.63x
tar.xz -9e:      70,240 B | 74.38x | pass bar
tar.zstd -19:    77,076 B | 67.79x
best HALO:      101,911 B | 51.27x | 1.45x tar.xz -9e | verify/unpack OK
delta:          31,671 B vs tar.xz -9e
```

## Corpus pin

Pinned B3 came from `benchmarks/corpora/PINNED.json`: generator `python3 benchmarks/corpora/gen/generate_corpus.py b3_halo_versions_small build/corpora-pin/b3_halo_versions_small-run1 --overwrite`, canonical tar sha256 `b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467`, 5,224,797 raw bytes, 720 files. Classical rows below are the pinned baseline bytes from that JSON.

## Verdict table

| method | bytes | raw ratio | vs tar.xz -9e | time | verify | notes |
|---|---:|---:|---:|---:|:---:|---|
| tar.xz -9 | 71,940 | 72.63x | 1.02x | pinned | n/a | baseline |
| tar.xz -9e | 70,240 | 74.38x | 1.00x | pinned | n/a | baseline; pass bar |
| tar.zstd -19 | 77,076 | 67.79x | 1.10x | pinned | n/a | baseline |
| halo default (no delta) | 101,911 | 51.27x | 1.45x | pack 6.55s / unpack 40.06s | OK | 1 chunks; payload 65,124 B; metadata+footer 36,723 B; codecs {'10': 1}; manifest solid_files_v1 |
| halo --delta (tau 0.80 default) | 177,537 | 29.43x | 2.53x | pack 9.66s / unpack 16.23s | OK | 435 chunks; payload 75,742 B; metadata+footer 101,731 B; codecs {'12': 434, '10': 1}; manifest files |
| halo --delta --delta-tau 0.70 | 178,299 | 29.30x | 2.54x | pack 9.44s / unpack 16.09s | OK | 437 chunks; payload 76,235 B; metadata+footer 102,000 B; codecs {'12': 436, '10': 1}; manifest files |
| halo --delta --delta-tau 0.90 | 177,336 | 29.46x | 2.52x | pack 9.62s / unpack 16.94s | OK | 434 chunks; payload 75,727 B; metadata+footer 101,545 B; codecs {'12': 433, '10': 1}; manifest files |
| oracle same-path previous-version bound | 151,409 | 34.51x | 2.16x | zstd pass 3.38s | n/a | out-of-container bound: 114,622 B zstd patches + 36,787 B no-delta HALO header/metadata/footer |

## Verdict

**FAIL vs pinned `tar.xz -9e`**: best byte-exact HALO is `b3_halo_default` at 101,911 B, which is 31,671 B larger than pinned `tar.xz -9e` (70,240 B).

Best in-container `--delta` row is `b3_halo_delta_tau090` at 177,336 B. It is 75,425 B larger than no-delta default, because this implementation's delta path emitted hundreds of per-file chunks and a full manifest (101,545 B metadata+footer) instead of the compact one-solid manifest used by default.

Every HALO row in the table was `halo_archive_cli verify` OK and `diff -qr` exact after unpack.

## Oracle ablation

The B3 layout is well-defined for the requested oracle: `v00`..`v14`, 48 files per version, stable same relative path names. The oracle maps `vNN/path` to `v(NN-1)/path` for `NN > 0`; the first version has no previous version, so its 48 files were compressed standalone with `zstd -19`.

DonorDelta did not expose a CLI hook to force donor indices, so this verdict uses the requested approximation: `zstd -19 --patch-from=<prev> <cur>` outside the container, summed per file, plus the no-delta HALO header/metadata/footer overhead. The oracle payload sum is 114,622 B across 672 paired files plus 48 standalone first-version files; adding 36,787 B overhead gives 151,409 B.

Routing-vs-oracle gap for best measured `--delta`: 177,336 B - 151,409 B = **25,927 B**. The bound itself still fails the pinned xz -9e pass bar by 81,169 B, so routing quality alone would not flip B3 under this approximation.

## B4 delta check

| corpus | method | bytes | raw ratio | vs default | time | verify | notes |
|---|---|---:|---:|---:|---:|:---:|---|
| B4 pinned | halo default | 18,397 | 175.75x | 0 B | pack 3.94s / unpack 3.06s | OK | 1 chunk; metadata+footer 5,405 B |
| B4 pinned | halo --delta tau 0.80 | 40,060 | 80.71x | 21,663 B | pack 3.92s / unpack 0.13s | OK | 89 chunks; metadata+footer 14,234 B |

B4 delta gain is **-21,663 B** (-117.75%). This is a negative gain: `--delta` made B4 21,663 B larger than default.

## Exact commands

```bash
cmake --build build/cmake-native --target halo_archive_cli
tar --sort=name --mtime=@0 --owner=0 --group=0 -C build/corpora-pin/b3_halo_versions_small-run1 -cf - halo-versions-small | xz -9 -c > build/corpora-pin/baselines/b3_halo_versions_small.tar_xz_9
tar --sort=name --mtime=@0 --owner=0 --group=0 -C build/corpora-pin/b3_halo_versions_small-run1 -cf - halo-versions-small | xz -9e -c > build/corpora-pin/baselines/b3_halo_versions_small.tar_xz_9e
tar --sort=name --mtime=@0 --owner=0 --group=0 -C build/corpora-pin/b3_halo_versions_small-run1 -cf - halo-versions-small | zstd -19 -q -c > build/corpora-pin/baselines/b3_halo_versions_small.tar_zstd_19
build/cmake-native/halo_archive_cli pack build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_default.halo
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b3_halo_default.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b3_halo_default.halo build/hdd1-b3-verdict/b3_halo_default_out --overwrite
diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_default_out
build/cmake-native/halo_archive_cli pack build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau080.halo --delta
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b3_halo_delta_tau080.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b3_halo_delta_tau080.halo build/hdd1-b3-verdict/b3_halo_delta_tau080_out --overwrite
diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau080_out
build/cmake-native/halo_archive_cli pack build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau070.halo --delta --delta-tau 0.70
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b3_halo_delta_tau070.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b3_halo_delta_tau070.halo build/hdd1-b3-verdict/b3_halo_delta_tau070_out --overwrite
diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau070_out
build/cmake-native/halo_archive_cli pack build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau090.halo --delta --delta-tau 0.90
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b3_halo_delta_tau090.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b3_halo_delta_tau090.halo build/hdd1-b3-verdict/b3_halo_delta_tau090_out --overwrite
diff -qr build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small build/hdd1-b3-verdict/b3_halo_delta_tau090_out
# Oracle ablation used one zstd command per file; full list: build/hdd1-b3-verdict/oracle-zstd-patch-rows.json
zstd -19 --patch-from build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small/v00/00_.soulforge__sessions__b19c3521-3c4a-4a87-845e-2b2e375a34e5__meta.json -q -f build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small/v01/00_.soulforge__sessions__b19c3521-3c4a-4a87-845e-2b2e375a34e5__meta.json -o build/hdd1-b3-verdict/oracle-zstd-patch/v01__00_.soulforge__sessions__b19c3521-3c4a-4a87-845e-2b2e375a34e5__meta.json.zst
build/cmake-native/halo_archive_cli pack build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/hdd1-b3-verdict/b4_halo_default.halo
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b4_halo_default.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b4_halo_default.halo build/hdd1-b3-verdict/b4_halo_default_out --overwrite
diff -qr build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/hdd1-b3-verdict/b4_halo_default_out
build/cmake-native/halo_archive_cli pack build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/hdd1-b3-verdict/b4_halo_delta_tau080.halo --delta
build/cmake-native/halo_archive_cli verify build/hdd1-b3-verdict/b4_halo_delta_tau080.halo
build/cmake-native/halo_archive_cli unpack build/hdd1-b3-verdict/b4_halo_delta_tau080.halo build/hdd1-b3-verdict/b4_halo_delta_tau080_out --overwrite
diff -qr build/corpora-pin/b4_docs_json_corpus-run1/docs-json-corpus build/hdd1-b3-verdict/b4_halo_delta_tau080_out
```

Raw measurement JSON: `build/hdd1-b3-verdict/raw-halo-results.json`; oracle summary: `build/hdd1-b3-verdict/oracle-zstd-patch-summary.json`.
