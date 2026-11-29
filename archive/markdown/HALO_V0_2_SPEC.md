# HALO v0.2 Container Spec

Status: draft freeze for native prototype evidence as of 2026-07-08.

## Container Layout

```text
[64 B HALO header][payload chunks + binary sections][metadata][16 B footer]
```

All offsets stored in metadata sections are absolute archive offsets. A reader MUST reject any section whose extent overlaps the fixed header, metadata, or footer.

Header:

| field | bytes | meaning |
|---|---:|---|
| magic | 4 | `HALO` |
| format_major | 1 | currently `0` |
| format_minor | 1 | currently `1` for the binary header |
| model_hash | 32 | all zero for native exact codecs; model hash for llm-ac |
| inference_spec_version | 4 | deterministic model/codec contract version |
| profile_flags | 8 | archive/dataset/media/checkpoint/preview bitset |
| block_map_offset | 8 | absolute offset of metadata |
| reserved | 6 | zero |

Footer:

| field | bytes | meaning |
|---|---:|---|
| metadata_size | 8 | big-endian size of stored metadata |
| magic | 8 | `HALOFOOT` |

Metadata is JSON. It SHOULD be stored as `HZJ1` + zlib-compressed JSON when smaller than raw JSON. Legacy raw JSON metadata remains valid.

## Profiles

Every v0.2 archive includes `archive`. Additional profile flags refine metadata:

| profile | required metadata |
|---|---|
| `dataset` | `dataset_profile.enabled=true`, exact-L4 labels, roles, duplicate/near-duplicate candidates |
| `checkpoint` | `checkpoint_profile.enabled=true`, weight/config/optimizer role inventory |
| `media` | file modality and media ladder records |
| `preview` | explicit non-original preview levels; L4 remains exact |

Profiles do not relax exactness. The current native product contract is still L4 byte-exact roundtrip.

## Chunk Records

Metadata `chunks` maps chunk hash to:

| field | meaning |
|---|---|
| `hash` | SHA-256 of decoded chunk bytes |
| `offset` / `stored_size` | absolute stored payload extent |
| `original_size` | decoded chunk byte length |
| `codec` / `codec_name` | raw, zstd, xz, llm-ac, gguf-weight, safetensors-weight, csv-column-lzma, jsonl-column-lzma |
| `payload_sha256` | SHA-256 of stored payload bytes |
| `solid` | optional solid group descriptor |

Chunk payloads MUST verify `payload_sha256` before decode and `hash` after decode.

## CDC Chunk Records

Native pack may split large files by content-defined chunking before per-chunk codec selection. File records keep an ordered `chunks` array:

```json
{"hash": "<chunk-sha256>", "size": 65536}
```

The decoded file is the byte concatenation of its chunk refs. File SHA-256 and size MUST be checked after reconstruction.

## Solid Groups

Solid groups concatenate eligible files and store one coded group chunk. Current native formats:

| solid format | chunk codec | intended input |
|---|---|---|
| `solid-zstd-v1` | zstd | fast general fallback |
| `solid-lzma-v1` | xz | text/binary groups where LZMA wins |
| `solid-jsonl-lzma-v1` | jsonl-column-lzma | exact JSONL batches with shared keys/style |
| `solid-csv-lzma-v1` | csv-column-lzma | simple unquoted CSV batches |
| `solid-llm-v1` | llm-ac | forced llm-ac text groups |

Default archive packing may group text-like files up to 128 KiB each and group payloads up to 2 MiB total. Each solid-backed file record uses a slice ref:

```json
{
  "hash": "<solid-group-sha256>",
  "size": 1234,
  "solid_offset": 5678,
  "solid_size": 1234,
  "sha256": "<file-sha256>",
  "solid_format": "solid-zstd-v1"
}
```

Readers MUST decode the group chunk, slice `[solid_offset, solid_offset + solid_size)`, then verify the slice hash against `sha256`. The decoded group bytes are the exact concatenation of original file bytes in pack order. MAN1 MUST preserve full solid refs in per-file extra JSON.

## Structural Text Frames

`jsonl-column-lzma` stores a transposed JSONL frame compressed with xz. The frame magic is `HJSL2`; readers SHOULD also accept legacy `HJSL1`.

```text
5B "HJSL2" | u8 final_newline | u32 row_count | u32 column_count |
u32 colon_separator_len | colon_separator |
u32 comma_separator_len | comma_separator |
column_count x (u32 key_len | key | u32 values_len | newline-delimited JSON values)
```

Rows MUST be one JSON object per line, have identical keys, and reconstruct byte-exact with the recorded separators and key order. Encoders MUST roundtrip-check the frame before accepting the transform.

`csv-column-lzma` uses the existing `HCSV1` transposed frame compressed with xz. The native prototype only accepts simple unquoted CSV with stable column counts; files containing quotes, CR, NUL, or irregular rows MUST fall back to another codec.

## LLM-AC Payload Frames

Size-first neural arithmetic coding uses native `HLN*` frames:

| magic | profile | behavior |
|---|---|---|
| `HLN1` | reset size-first | neural rANS payload, no token sidecar |
| `HLN2` | fast sidecar | neural payload plus token sidecar for fast decode |
| `HLN3` | prefix size-first | neural rANS payload with prior-token prefix continuation across blocks |

Readers MUST auto-detect the magic. `HLN3` decode MUST reconstruct each block after priming model state with the recorded prior prefix implied by earlier decoded tokens. The current implementation is byte-exact but sequential and slow; it is not a B6 wall-clock profile.

## MAN1 Manifest

MAN1 is the binary file manifest section referenced by `layout.sections.manifest` and `manifest.files_section`.

```text
8B "HALOMAN1" | u32 file_count | u32 record_size |
u64 path_table_offset | u64 extra_table_offset |
file_count x fixed records | path table | extra JSON table
```

Fixed record:

```text
u64 path_offset | u32 path_len | u64 size | 32B file_sha256 |
32B first_chunk_hash | u64 first_chunk_size | u64 extra_offset | u32 extra_len
```

Extra JSON carries fields not representable in the fixed record, including modality, media ladder, multi-chunk refs, and solid slice refs.

## HIDX2 Postings

HIDX2 is the seekable lexical postings section. The metadata codec label remains `halo-hidx1` for compatibility; the section magic distinguishes `HALOIDX2`.

```text
8B "HALOIDX2" | u32 doc_count | u32 term_count | u32 block_count |
u32 block_index_bytes | block index | compressed blocks
```

Block index entry:

```text
varint(first_term_len) first_term varint(block_offset) varint(block_size)
```

Each zlib-compressed block decodes to repeated postings:

```text
varint(term_len) term varint(postings_count)
postings_count x (varint doc_id_delta, varint count)
```

Doc IDs are MAN1 file order. Readers SHOULD range-read only the blocks that can contain query terms. Native pack caps HIDX2 stored bytes at 30% of stored payload bytes for archive/checkpoint profiles and 20% for dataset profile. This cap is strict: there is no minimum byte floor. Budget enforcement MAY drop stopwords, short tokens, numeric-only tokens, and numeric/ID-heavy tokens before pruning postings or human-readable terms.

## HRR2

HRR2 is the compact semantic routing section:

```text
8B "HALOHRR2" | u32 dimensions | u32 chunk_count | u32 file_count=0 |
chunk_count x (u32 chunk_order_index, dims/8 packed sign bytes)
```

File-level HRR bundles are pruned in HRR2. Search can rank through chunk vectors and hydrate file paths through MAN1. HRR is never the data of record; a bad semantic route can reduce recall but MUST NOT affect exact extraction.

## Integrity And Recovery

Required exactness checks:

```text
stored payload sha256 -> decoded chunk sha256 -> reconstructed file sha256 -> Merkle root
```

Recovery parity is optional and recorded under `integrity.recovery`. Size benchmarks MUST state whether parity is enabled.

## Compatibility

Readers MUST continue to accept:

| legacy form | behavior |
|---|---|
| raw JSON metadata | parse directly |
| JSON manifest files | use without MAN1 |
| HIDX1 magic | read uncompressed legacy postings blocks |
| `repair` CLI | alias to `recover` |
| `inspect --contract` CLI | compatibility shim to `contract` |
