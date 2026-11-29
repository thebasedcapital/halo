# B7 Dataset Profile Verdict

Date: 2026-07-08

Corpus: local Braindrop MEG dataset metadata from `/home/admin/braindrop`.

```text
[████████░░] dataset profile/index size win on this corpus
raw:       17,493,863 B | 7 files | JSONL + CSV + Parquet
tar.zstd:     692,199 B | 25.27x
tar.xz:       779,320 B | 22.45x
halo:         549,236 B | 31.85x | verify/unpack/query OK
```

| method | bytes | raw ratio | time | verify/search |
|---|---:|---:|---:|---|
| tar.zstd -19 | 692,199 | 25.27x | 18.66s | n/a |
| tar.xz -9 | 779,320 | 22.45x | 2.79s | n/a |
| HALO `--profile dataset --index --no-context` | 549,236 | 31.85x | pack 12.39s / unpack 0.37s | verify OK; unpack diff OK; query OK |

Dataset profile metadata:

```text
profiles:        archive,dataset
files:           7
sample_count:    3
label_files:     4
payload bytes:   533,374
codecs:          zstd=10, csv-column-lzma=2, jsonl-column-lzma=1, raw=1
HIDX2 bytes:     9,893 <= 20% dataset cap (106,674)
MAN1 bytes:      2,104
HRR bytes:       680
metadata+footer: 3,121
index terms:     1,308 retained after numeric/ID-heavy budget pruning
```

Search proof:

```bash
build/cmake-native/halo_container_cli query \
  build/b7-dataset-refresh-v2/dataset.halo \
  "asistencia direccion" --limit 5 --no-hrr
```

Result: 3 hits without extraction; 7,782 B consulted = 1.4169% of archive.

Verdict: **PASS for B7 dataset half, modest not holy-shit**. The real local JSONL/CSV/Parquet metadata corpus roundtrips byte-exact, searches without extraction, and the indexed `.halo` is 142,963 B smaller than tar.zstd and 230,084 B smaller than tar.xz. This is a 1.26x win over tar.zstd, not a 2-4x headline win.
