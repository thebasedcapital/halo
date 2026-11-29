# HLN4: HRR-Routed Context Selection for the LLM Entropy Codec

Status: DESIGN / prototype contract. 2026-07-08.

## Thesis

Fuse HALO's two disconnected AI axes. Today `llm_encode_bytes` either resets KV
per block (cold start, entropy spike at every boundary) or runs sequential
prefix context (better size, unusable wall-clock, strictly serial). HLN4
replaces both with **hologram routing**: each chunk's HRR hypervector
(`hrr_embed_bytes`, already computed at pack time) selects the most similar
*earlier* chunk as its KV context donor. Similar content primes the model, so
block boundaries stop being cold — and because each chunk's donor is known up
front, encoding/decoding parallelizes as a DAG instead of a chain.

This makes the hologram layer load-bearing for compression, not a search
accessory.

## Routing rule (normative)

Given chunks `c_0..c_{n-1}` in archive chunk order, each with a 1024-bit HRR
vector `v_i = hrr_embed_bytes(raw_i)`:

1. Donor candidates for `c_i` are `c_j` with `j < i` ONLY. (Guarantees the
   decode dependency graph is a forest rooted at c_0; no cycles, any
   topological order works, waves of independent chunks batch together.)
2. `donor(i) = argmax_j hrr_similarity(v_i, v_j)` if the max similarity
   `>= tau` (default `tau = 0.55`, tunable via `--route-tau`); otherwise
   `donor(i) = NONE` (cold start, identical to today's reset path).
3. Ties break to the smallest `j` (determinism).
4. `donor(0) = NONE` always.

The encoder computes routing; the decoder does NOT recompute it. The choice is
serialized (below). Rationale: recomputing on decode would work (donor bytes
are already decoded) but couples decode correctness to bit-exact float
similarity across builds. Storing it costs ~2–5 B/chunk and removes the risk.

## Context priming (normative)

For chunk `c_i` with donor `d`:

- `clear_kv()`, feed BOS, then feed the LAST `K` tokens of the donor's token
  stream (tail, not head — recency is what conditions next-token prediction),
  where `K = min(donor_tokens, ctx_capacity/2)`. Then encode/decode `c_i`'s
  tokens exactly as the existing HLN1 block path does, with positions offset
  by the primer length.
- Primer tokens are NEVER entropy-coded; they are free context on both sides
  (encoder has raw donor bytes; decoder has decoded donor bytes — tokenize
  with the same tokenizer settings as the payload path so token streams match
  byte-for-byte).
- Donor NONE ⇒ exact HLN1 reset-block behavior.

## Blob format

```
HLN4 := magic "HLN4" | u8 flags | uvarint chunk_count |
        per chunk: uvarint donor_field | uvarint payload_len | payload
donor_field := 0 for NONE, else (i - j)  (backward distance, small ints)
payload    := existing HLN1 rANS token payload for that chunk
```

Single-chunk use inside the container keeps one HLN4 record per archive chunk;
`donor_field` then references the archive chunk-order index delta. Container
metadata gains `"codec": "llm-ac-hrr"` and stores nothing new — donor lives in
the blob.

## Decode order / parallelism

Dependencies form a forest (donor index < chunk index). Decoder processes in
chunk order (always valid) or in waves: all chunks whose donor is already
materialized decode in one batch via the existing `batch_step` machinery
(batch_width lanes). Encoder identically. This is the wall-clock story the
sequential prefix path cannot have.

## API contract (what gets built)

In `native/halo_llm_codec.hpp/cpp`:

```cpp
struct HrrRoutePlan {                    // computed by caller (pack pipeline)
    // donor[i] = index of donor chunk, or -1 for cold start
    std::vector<int32_t> donor;
};

// Pure, deterministic, no llama dependency. Lives in halo_llm_codec.cpp
// (or halo_core.cpp if linking is cleaner) and is unit-testable without a model:
HrrRoutePlan hrr_route_chunks(const std::vector<std::string>& chunk_hrr_hex,
                              double tau);

// HLN4 encode/decode over a set of chunks sharing one session:
[[nodiscard]] std::vector<uint8_t> llm_encode_chunks_routed(
    LlamaSession& session,
    const std::vector<std::vector<uint8_t>>& chunks,
    const HrrRoutePlan& plan,
    int block);
[[nodiscard]] std::vector<std::vector<uint8_t>> llm_decode_chunks_routed(
    LlamaSession& session,
    const std::vector<uint8_t>& blob,
    int block);
```

`hrr_similarity` and `hrr_embed_bytes` already exist in `halo_core.hpp`.

## Acceptance (benchmark, not vibes)

Corpus: `benchmarks/enwik8_100k` (exists) + the bounded 3-file repo-text B2
corpus. Model: the SmolLM2-135M GGUF used by prior B1/B2 runs (grep
`benchmarks/*.md` for its path). All runs byte-exact roundtrip or they don't
count.

| run | baseline | target |
|---|---|---|
| enwik8_100k HLN4 | reset/batch8 = 12,112 B; prefix = 11,506 B | ≤ prefix size at ≤ reset-mode wall-clock |
| repo-text B2 slice | HLN3 4,104 B | ≤ 4,104 B |
| routing quality | — | report donor hit-rate, mean similarity, size delta vs forced-NONE plan on same build |

Output: `benchmarks/hrr-routed-codec.md` + `.json` in the existing verdict
style (raw bytes, blob bytes, enc/dec seconds, byte-exact flag, per-mode
table).

## Non-goals (v0)

- No cross-archive donor pools, no learned embeddings, no lossy tier.
- No change to default pack codec; exposed as `--codec llm-ac-hrr` only.
- No GPU scheduling work beyond reusing existing batch lanes.
