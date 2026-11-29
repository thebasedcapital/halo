# HSEM1: dual-use HDET1 semantic evidence index

One deterministic HDET1 pass over a document produces the unchanged lossless HLN6 payload **and** a
per-passage semantic index. Nothing is computed twice: the HLN6 encoder already runs the model over every
token, and a read-only observer pools the hidden states it has in hand.

```
text --tokenize--> [HDET1 forward pass per token] --logits--> rANS --> HLN6 payload   (unchanged)
                          |
                          +-- final normalised hidden vector (read-only tap) --> pool per passage
                                  --> corpus-centre --> int8 --> HSEM1 section (appended after the chunk store)
```

Opt-in: `halo_archive_cli pack SRC OUT --codec llm-ac-det --model GGUF --hsem [--hsem-tap N]`.

## Files

| path | role |
| --- | --- |
| `native/halo_hdet1_engine.*`, `native/halo_det_infer.*` | read-only export: `hidden_final_q16_15()`, optional `set_tap_layer(L)` / `hidden_tap_q16_15()` |
| `native/halo_det_codec.*` | `HiddenObserver`; `hln6_encode_bytes(..., observer)` calls it with every state it already computed |
| `native/halo_hsem.*` | passage plan, pooling, centring, int8 quantisation, section codec, integer ranking |
| `native/halo_archive_cli.cpp` | `--hsem`, `semantic` command, `HsemRuntime` (MCP backend) |
| `native/halo_mcp.*` | `semantic_search` tool (listed only when the archive has an HSEM1 section) |
| `tests/hsem/` | `halo_hsem_test.cpp` (model-free), `test_hsem.py` (parity, identity, decode independence, citations) |
| `tools/hsem/` | `passages.py` (reference plan), `queries.json` (pre-registered), `eval.py`, `identity.py`, `mcp_demo.py`, `run_demo.sh` |

## HSEM1 section (little endian, `layout.sections.hsem`, codec `halo-hsem1`)

```
"HALOHSE1" u32 version=1 u32 dim=576 u32 tap(0xffffffff = final hidden) u32 plan_target=800 u32 flags=0
u8 model_sha256[32]  u32 doc_count  u32 passage_count  i32 mean[576]   (Q16.15 corpus mean, used for centring)
doc_count    x { u32 doc_id (manifest file index)  u64 file_size  u32 first_passage  u32 passage_count }
passage_count x { u64 byte_start  u64 byte_end  u32 pooled_states  u32 first_line  u32 last_line  u8 span_sha256[32] }
passage_count x i8 vector[576]
```

`first_line..last_line` are the whole lines holding the file-relative byte range and `span_sha256` is the sha256 of exactly those
bytes (line endings kept): the receipt `read_file` / `resources/read` return for `halo:///<path>#L<a>-L<b>`. `semantic_search` answers
from it without decoding anything; `verify=true` decodes the cited files and re-checks every receipt.

The decoder bounds every count by the bytes present, checks that documents tile the passages, that passage ranges
are ordered and inside their file, and that the length matches exactly. The query side additionally refuses a
section whose pinned model hash differs from the loaded model. Decoding an archive never reads this section.

## Determinism

Pooling (int64 sums, round-half-away mean), centring, quantisation (`round(v*127/max|v|)`), int8 dot products and
the ranking comparison (`sign(dot)*dot^2 / ||p||^2`, cross-multiplied in 128-bit integers, ties by passage index)
are all integer. The only double is the cosine printed for humans. Section bytes are identical across runs and
across `--jobs`/`HDET1_THREADS` (addition order does not matter for integers).

## Passage plan

Lines (with their `\n`) accumulate into a passage until it holds >= 800 bytes, or the next line would exceed 1600
bytes; a line longer than 4000 bytes is cut at its last space; a final passage under 200 bytes merges into its
predecessor. Passages never span files (solid HLN6 groups are planned per file). `tools/hsem/passages.py` is the
reference implementation; `test_hsem.py` checks byte-for-byte parity.

## Pooling

The state delivered to the coder before token *i* is the state after token *i-1*. It is pooled into the passage that
holds token *i-1*; block-start states (BOS only) are skipped, so the last token of each 1024-token HLN6 block is
the one token not pooled. Queries pool the state after every query token.
