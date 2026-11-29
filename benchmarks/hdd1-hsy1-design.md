# HDD1 + HSY1: Holographic Donor Delta (pack) and Holographic Set Sync (cross-archive)

Status: DESIGN / build contract. 2026-07-08.
Grounding: `benchmarks/hrr-like-concepts-research.md` (lit sweep), `benchmarks/b3-whole-solid-verdict.md` (B3 FAIL 101,911 vs 72,112 B), `benchmarks/hln5-retrieval-codec.md` (hologram = donor/codebook difference coder, not token predictor).

## Placement principle (normative)

- In-archive coding: encoder possesses every donor byte → explicit delta is
  information-optimal. IBLT/Slepian-Wolf are PROHIBITED in the pack path
  (their overhead pays only under two-sided uncertainty).
- Cross-archive sync: neither side knows the other's chunk set → IBLT set
  reconciliation is the right tool. This is HSY1.
- The hologram's load-bearing job in BOTH: similarity discovery over binary
  keys (Hamming), not entropy coding.

## Part 0 — Corpus pinning (prerequisite; nothing counts without it)

- `benchmarks/corpora/gen/` gains deterministic, seeded generators (C++ or
  POSIX-sh + python3, no network) for: B3 15-version/720-file corpus, B4
  89-file docs corpus, B2 3-file slice. Use TODAY's reconstructed corpora as
  the reference output where they exist on disk.
- `benchmarks/corpora/PINNED.json`: per corpus — generator cmd, seed, file
  count, raw bytes, sha256 of `tar --sort=name --mtime=@0 --owner=0 --group=0`
  canonical tarball. Regeneration MUST reproduce the sha256 exactly.
- Classical baselines (xz -9, xz -9e, zstd -19) recorded in the same JSON,
  measured once on the pinned trees.

## Part 1 — HDD1: donor-delta in the pack path

Target benchmark: pinned B3. PASS = best byte-exact `.halo` ≤ pinned
`tar.xz -9e` bytes.

### Donor routing
- Per file (post-CDC), a 1024-bit file sketch: majority-bundle of per-chunk
  `hrr_embed_bytes` vectors (both already exist in halo_core).
- Candidates: earlier files only (archive order) → acyclic donor DAG.
- `donor(f) = argmax Hamming-similarity(sketch_f, sketch_g)`, threshold
  `--delta-tau` (default 0.80), ties → smallest index. Donor chain depth cap
  `--delta-depth` default 4 (donor may itself be delta-coded; decoder
  materializes transitively; cap bounds unpack latency).
- Deterministic: donor file index stored in chunk/file metadata
  (`codec: "delta-zstd"`, `donor: <file_index>`). Decoder NEVER recomputes
  routing.

### Delta coding
- In-process libzstd with `ZSTD_c_refPrefix` (donor raw bytes as prefix) —
  i.e. `--patch-from` semantics without shelling out. Level: same as the
  group's solid level. Window ≥ donor size (`ZSTD_c_windowLog` accordingly).
- Emit delta only if `delta_bytes < plain_bytes` for that file (measured, not
  assumed); else fall through to the existing path. Byte-exact verify/unpack
  machinery unchanged — decoded bytes feed the same hash checks.
- Files below 4 KiB raw skip routing (sketch too noisy, overhead dominates).

### Acceptance
- Pinned B3: `.halo` with `--delta` ≤ 72,112-equivalent pinned xz -9e bytes,
  verify ok, unpack diff-exact, pack/unpack seconds recorded.
- Ablation table: no-delta (today's 101,911-equivalent) | delta with hologram
  routing | delta with oracle routing (donor = same path in previous version,
  cheap to compute for the synthetic corpus) — the oracle column bounds how
  much routing quality costs vs perfect knowledge.
- Also run pinned B4 (expect smaller gain; report honestly).

## Part 2 — HSY1: IBLT cross-archive sync

New subcommand: `halo sync ESTIMATE|DIFF|APPLY` (exact CLI shape up to the
implementer, but one-round semantics):

1. Side A emits a summary: chunk-count, strata/minwise sketch of chunk-hash
   set (for diff-size estimation), plus optional file-sketch list.
2. Side B computes estimated symmetric difference d̂, builds an IBLT over its
   chunk-hash set with `ceil(1.5 * d̂) + 8` cells (cell: count i64, keySum
   32B xor, keyCheck 8B xor of sip-hashed key), 3 hash functions, sends it
   plus the payload bytes of chunks A is missing (B can't know exactly which —
   send after peel round; a strict one-round variant may inline payloads for
   all chunks whose hash A's bloom-summary lacks; implementer picks ONE and
   documents it).
3. A peels: recovers exact symmetric difference of hash sets, requests/applies
   missing chunk payloads, rebuilds files via existing manifest machinery.
4. Peel failure (undecodable IBLT): deterministic fallback — full sorted hash
   list exchange. CRC32 over the recovered diff before any apply. Byte-exact
   or refuse.

### Acceptance
- Bench: pack pinned B3 versions 1-14 as `old.halo`, versions 1-15 as
  `new.halo`. Measure sync bytes (both directions of metadata + payloads) vs
  (a) transferring `new.halo` whole, (b) `rsync -z` between unpacked trees
  (record command). Target: sync bytes < 25% of whole-archive transfer on
  this corpus, exact reconstruction (sha256 tree compare).
- Peel-failure path exercised at least once (force tiny table) and recovers
  via fallback.

## Non-goals (v0)
- No SW syndromes, no VSA codebooks, no LLM in either path.
- No change to default pack behavior: `--delta` is opt-in until B3 passes.
- No network transport for sync — file-based patch blobs are fine; transport
  is a later product layer.
