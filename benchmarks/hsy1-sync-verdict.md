# HSY1 sync verdict — B3 cross-archive archive sync

Date: 2026-07-08

## Native Zstandard cutover

The historical measurements below predate the native codec. New summaries and
patches use `HSY1SUM3` / `HSY1PAT3`, metadata `version: 3`, and HALO's own RFC 8878
encoder/decoder (`native/halo_zstd.*`). The envelope layout and stored-payload
receipts are unchanged. Only the canonical compression implementation changes.
New transcoded extents use `wire_codec: "recompress-halo-zstd19"` with
`recompression_halo_zstd_version: 1`; opaque extents retain their original bytes.
Encoder changes that alter canonical frames must increment that version.

Version 2 summaries, envelopes, dictionaries, opaque patches, and original
`.halo` archives containing libzstd frames remain readable. The native deflate
encoder also reconstructs canonical legacy zlib-dictionary metadata; the
old-build opaque-patch fixture verifies whole-archive SHA-256 identity.

The deliberate exception is a version 2 patch containing `recompress-zstd19`
extents: it discarded original compressed bytes and pinned reconstruction to a
particular libzstd encoder version. HALO no longer links that encoder. Applying
such an extent reports its target offset and asks the user to regenerate the
patch from source (`halo sync summary` / `halo sync patch`, or
`halo_sync_cli estimate` / `diff`). It never substitutes different compressed
bytes and silently invalidates the archive receipt. New version 3 patches pin
native zstd transcoding separately from that old libzstd recipe.

`tests/test_zstd_sync.py` preserves fixtures produced by the old executables and
checks old-envelope reading, byte-exact opaque patch application with both literal
and canonical metadata, old zstd archive extraction, native v3 transcoding, and
the actionable legacy-recompression error.

The native codec has bounded output/window options, raw and formatted
dictionaries, all RFC block/entropy modes, and XXH64 checksums. Levels through
3 use a row-based 8-byte hash, short/repeat probes, lazy parsing, and geometric
literal-run acceleration; higher levels use a bounded binary tree and an
iteratively priced optimal parse with repeat-offset state. Huffman codes and
compact FSE encode transforms are precomputed; entropy costs use integer Q8
arithmetic for canonical cross-platform bytes. Archive `--profile hot` selects level 3
for zstd payloads; archival/weight/sync paths retain the strong level 19 intent.
`tests/test_zstd.py` supplies independent CLI compatibility checks,
deterministic B3/B4 tar benchmarks and a real 20,000,000-byte binary slice from
`build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf`. Raw measurements and
input SHA-256 receipts live in `tests/fixtures/zstd/benchmark.json`.
Both measured encoders omit content checksums, matching HALO's production calls;
separate compatibility fixtures exercise both checksum settings.

The one-shot encoder uses 32-bit match positions and rejects input plus dictionary
sizes above `UINT32_MAX`. Decoder output and window budgets are explicit
`DecodeOptions` values (defaults: 4 GiB output, 1 GiB window); frame headers never
trigger an allocation of their claimed content/window size. The mutation test
uses stricter 1 MiB budgets.


## Verdict

PASS. On the pinned B3 15-version corpus, HSY1 transferred **255,294 bytes** total for the summary+patch round versus **1,467,689 bytes** for whole `new.halo` transfer: **17.39%** of whole-archive transfer, below the 25% target. The reconstructed archive verified and unpacked byte-exact against the target tree.

## CLI shape and round structure

I avoided `native/halo_archive_cli.cpp` to prevent contention with DonorDelta and exposed sync as a separate small binary:

```text
halo_sync_cli estimate OLD.halo OLD.hsy1sum
halo_sync_cli diff NEW.halo OLD.hsy1sum PATCH.hsy1 [--force-cells N]
halo_sync_cli apply OLD.halo PATCH.hsy1 OUT.halo
```

Round structure is a two-phase file exchange:

1. Side A writes an HSY1 summary file containing chunk count, strata/minwise sketch, and an exact sorted hash list for this file-based v0 round.
2. Side B reads A's summary, estimates/reconciles the set difference, writes an HSY1 patch blob containing:
   - IBLT summary (`i64` count, 32-byte XOR key sum, 8-byte key-check XOR, 3 hash functions),
   - CRC32 over the recovered sorted diff,
   - target archive metadata,
   - raw stored payload extents for chunks A is missing.
3. Side A applies the patch by copying shared chunk payloads from `old.halo`, inserting missing stored payloads from the patch, rewriting metadata offsets/footer through the existing `halo_container` metadata machinery, then verifies/unpacks normally.
4. If peeling fails, HSY1 deterministically falls back to the full sorted hash-list difference and refuses apply on CRC mismatch.

Blob formats are self-describing magic-prefixed files:

- `HSY1SUM1 + u64(compressed-json-metadata length) + compressed JSON metadata`
- `HSY1PAT1 + u64(compressed-json-metadata length) + compressed JSON metadata + raw payload extents`

The compressed JSON metadata is encoded/decoded with existing `halo::encode_metadata` / `halo::decode_metadata`; archive metadata and manifest readers are from `halo_container` (`read_footer_metadata`, `manifest1_read_all` where needed), not a separate archive parser.

## Corpus

Corpus path confirmed by CorpusPin:

```text
build/corpora-pin/b3_halo_versions_small-run1/halo-versions-small
sha256 b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467
```

The pinned reconstructed layout is 15 version directories `v00..v14`; there is no separate `v15`. I used:

- old tree: `v00..v13` (14 dirs, 672 files)
- new tree: `v00..v14` (15 dirs, 720 files)

Pack commands used `--no-solid --no-index` so the sync benchmark reconciles archive chunk sets rather than a single solid archive blob:

```text
build/cmake-native/halo_archive_cli pack build/hsy1-sync-bench/old-tree build/hsy1-sync-bench/old.halo --no-solid --no-index
build/cmake-native/halo_archive_cli pack build/hsy1-sync-bench/new-tree build/hsy1-sync-bench/new.halo --no-solid --no-index
```

## Measurements

| Metric | Bytes / value |
|---|---:|
| `old.halo` | 1,370,222 |
| `new.halo` whole-transfer baseline | 1,467,689 |
| HSY1 summary (`old.hsy1sum`) | 28,258 |
| HSY1 patch (`new.hsy1pat`) | 227,036 |
| **HSY1 total sync bytes** | **255,294** |
| HSY1 / whole `new.halo` | **17.39%** |
| Target `< 25%` | **PASS** |
| Reconstructed archive | 1,467,689 |
| IBLT cells | 80 |
| IBLT bytes | 3,840 |
| IBLT peeled | true |
| Positive diff chunks (new missing on old side) | 48 |
| Negative diff chunks | 0 |
| Diff CRC32 | 207,527,414 |

## rsync baseline

Dry equivalent command requested by the design:

```text
rsync -az --stats --dry-run --delete build/hsy1-sync-bench/new-tree/ build/hsy1-sync-bench/old-tree/
```

Observed dry-run stats:

- total bytes sent: 30,432
- total bytes received: 184
- regular files transferred: 48
- total transferred file size: 346,909 bytes

I also ran the actual same transfer against a copied target tree:

```text
rsync -az --stats --delete build/hsy1-sync-bench/new-tree/ build/hsy1-sync-bench/rsync-target/
```

Observed actual stats:

- total bytes sent: 108,164
- total bytes received: 956
- actual wire bytes (`sent + received`): 109,120
- literal data: 346,909 bytes
- regular files transferred: 48

## Peel-failure fallback exercise

Forced tiny-table command:

```text
build/cmake-native/halo_sync_cli diff build/hsy1-sync-bench/new.halo build/hsy1-sync-bench/old.hsy1sum build/hsy1-sync-bench/fallback.hsy1pat --force-cells 3
build/cmake-native/halo_sync_cli apply build/hsy1-sync-bench/old.halo build/hsy1-sync-bench/fallback.hsy1pat build/hsy1-sync-bench/fallback-reconstructed.halo
build/cmake-native/halo_archive_cli verify build/hsy1-sync-bench/fallback-reconstructed.halo
```

Fallback result:

- forced IBLT cells: 3
- peel result: failed
- fallback used: `full-sorted-list`
- fallback patch bytes: 227,045
- fallback total bytes including summary: 255,303
- fallback reconstructed archive bytes: 1,467,689
- fallback `halo_archive_cli verify`: ok, 720 files, 720 chunks, no errors

## Verification evidence

Commands run:

```text
cmake --build build/cmake-native --target halo_sync_cli
build/cmake-native/halo_sync_cli estimate build/hsy1-sync-bench/old.halo build/hsy1-sync-bench/old.hsy1sum
build/cmake-native/halo_sync_cli diff build/hsy1-sync-bench/new.halo build/hsy1-sync-bench/old.hsy1sum build/hsy1-sync-bench/new.hsy1pat
build/cmake-native/halo_sync_cli apply build/hsy1-sync-bench/old.halo build/hsy1-sync-bench/new.hsy1pat build/hsy1-sync-bench/reconstructed.halo
build/cmake-native/halo_archive_cli verify build/hsy1-sync-bench/reconstructed.halo
build/cmake-native/halo_archive_cli unpack build/hsy1-sync-bench/reconstructed.halo build/hsy1-sync-bench/reconstructed-tree --overwrite
```

`halo_archive_cli verify` result for the normal patch:

```json
{
  "chunks": 720,
  "errors": [],
  "files": 720,
  "ok": true
}
```

Tree compare over unpacked `new-tree` and unpacked `reconstructed-tree`:

- tree digest: `17ed5189b64755d89c3eb9d9a620f2e748300d2c552ef1cf3eb7e63a2dce528a`
- files: 720
- bytes: 5,224,797
- compare result: exact match

## Notes

- `halo_sync_cli` target builds successfully.
- `halo_archive_cli` target also rebuilds successfully after DonorDelta's concurrent changes landed; I did not edit `halo_archive_cli.cpp`.
