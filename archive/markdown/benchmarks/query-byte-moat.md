# Query Byte-Moat Measurement

Date: 2026-07-07

Build:

```text
cmake --build build/cmake-native --target halo_cli halo_archive_cli halo_container_cli
```

Verdict:

```text
[██████████] PASS: current indexed big-corpus `halo archive --no-hrr` consults 0.8373% of the archive, below the B5 <1% byte-moat target. HIDX2 compressed postings and HRR2 compact semantic sections are now in the measured path.
```

The HIDX2/MAN1 path is now the moat: query consults the compact metadata/footer tail, compressed postings blocks, and only the MAN1 records needed to materialize result paths. On the repeated big corpus, the target query dropped from the old 71.84% scan baseline to 0.8373%. The selective-term and absent-term floor are lower still.

## Corpus and archive sizes

| corpus | construction | corpus bytes | `.halo` bytes | `.zip -9` bytes | status |
|---|---|---:|---:|---:|---|
| small | 20 copies of `native/` | 9,786,520 | 344,367 | 2,413,366 | PASS roundtrip/diff; PARTIAL byte-moat |
| big | 220 shards of `native/` plus `benchmarks/*.md` | 130,668,780 | 2,929,024 | n/a | PASS byte-moat |
| MAN1 check | `build/native20_bench_sectioned/manifest_slim_idx.halo` | n/a | 656,981 | n/a | PASS targeted manifest lookup |
| legacy | `benchmarks/search-demo.halo` | n/a | 11,968 | n/a | PASS legacy read path |

## Roundtrip and zip timing

| corpus | HALO pack | HALO verify | HALO unpack | HALO diff | zip -9 pack | unzip/diff |
|---|---:|---:|---:|---|---:|---|
| small indexed | 6.050s | 0.133s | 0.167s | exact | 0.389s | exact |
| big indexed | 98.356s | n/a | n/a | n/a | n/a | n/a |

Focused commands exercised:

```text
build/cmake-native/halo_cli pack build/moat_corpus_small build/moat_small.halo --codec deflate --index
build/cmake-native/halo_cli verify build/moat_small.halo
build/cmake-native/halo_cli unpack build/moat_small.halo build/moat_small_unpack --overwrite
diff -r build/moat_corpus_small build/moat_small_unpack
cd build && zip -9 -qr moat_small.zip moat_corpus_small
cd build && unzip -q moat_small.zip -d moat_zip_unpacked
cd build && diff -r moat_corpus_small moat_zip_unpacked/moat_corpus_small
build/cmake-native/halo_cli pack build/moat_corpus_big build/moat_big.halo --codec deflate --index
```

## Bytes consulted

| archive | query | mode | archive size | metadata/footer | postings | MAN1 | HRR | total | ratio | verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `build/moat_small.current.halo` | `halo archive` | lexical `--no-hrr` | 344,367 | 4,721 | 2,177 | 707 | 0 | 7,605 | 2.2084% | PARTIAL |
| `build/moat_small.current.halo` | `halo archive` | HRR included | 344,367 | 4,721 | 2,177 | 116,079 | 3,980 | 126,957 | 36.8668% | FAIL for byte moat |
| `build/moat_big.current.halo` | `halo archive` | lexical `--no-hrr` | 2,929,024 | 10,121 | 13,667 | 737 | 0 | 24,525 | 0.8373% | PASS |
| `build/moat_big.current.halo` | `nonce` | selective lexical `--no-hrr` | 2,929,024 | 10,121 | 13,260 | 702 | 0 | 24,083 | 0.8222% | PASS |
| `build/moat_big.current.halo` | `zzzznonexistentmoat` | absent-term floor `--no-hrr` | 2,929,024 | 10,121 | 13,270 | 32 | 0 | 23,423 | 0.7997% | PASS |
| `build/native20_bench_sectioned/manifest_slim_idx.halo` | `halo archive` | lexical `--no-hrr`, MAN1 check | 656,981 | 4,356 | 9,737 | 692 | 0 | 14,785 | 2.2504% | PARTIAL |
| `benchmarks/search-demo.halo` | `model hash mismatch` | legacy query | 11,968 | 11,100 | n/a | n/a | n/a | 11,100 | 92.7473% | PASS legacy |

```text
B5 target query:       [██████████] PASS    0.8373% consulted (<1%)
Selective term floor:  [██████████] PASS    0.8222% consulted
Absent term floor:     [██████████] PASS    0.7997% consulted
Small corpus query:    [██░░░░░░░░] PARTIAL 2.2084% consulted; archive denominator is small
HRR included query:    [██░░░░░░░░] FAIL    36.8668% consulted; HRR is not the byte-moat mode despite HRR2 section bytes dropping to 3,980 B
Legacy read path:      [██████████] PASS    returns 2 paths without extraction
```

For the big B5 target query, the current HIDX2 run consults 13,667 B of postings, 10,121 B of trailing metadata/footer, and 737 B of MAN1 records. The MAN1 binary manifest/index change removed the old footer-size cliff, and HIDX2 compressed postings reduced the big-corpus target query from 69,692 B to 24,525 B consulted.

The small indexed corpus still misses the <1% byte-moat threshold because its archive is only 344,367 B. It remains a roundtrip/legacy smoke, not a headline size or query-ratio win. The HRR-included query is explicitly not counted as a B5 size win because it consults HRR and many manifest records; HRR2 shrank semantic section bytes sharply, but MAN1 reads for HRR results still dominate.

## Query commands

```text
build/halo_container_cli query build/moat_small.current.halo "halo archive" --limit 5 --no-hrr
build/halo_container_cli query build/moat_small.current.halo "halo archive" --limit 5
build/halo_container_cli query build/moat_big.current.halo "halo archive" --limit 5 --no-hrr
build/halo_container_cli query build/moat_big.current.halo nonce --limit 5 --no-hrr
build/halo_container_cli query build/moat_big.current.halo zzzznonexistentmoat --limit 5 --no-hrr
build/cmake-native/halo_container_cli query build/native20_bench_sectioned/manifest_slim_idx.halo "halo archive" --limit 5 --no-hrr
build/cmake-native/halo_container_cli query benchmarks/search-demo.halo "model hash mismatch" --limit 2
```

Legacy regression result: PASS. The query returned two results (`src/model.py`, `README.md`) with `extraction_required=false`.

## Machine-readable artifact

Raw numbers are recorded in `benchmarks/query-byte-moat.json`.
