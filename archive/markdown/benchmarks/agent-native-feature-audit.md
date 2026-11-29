# HALO Agent-Native Feature Audit

Date: 2026-07-06
Scope: what an *agent-native* archive format needs, what HALO (C++ port) has
today, and the gap. Evidence-grounded (file:line cited).

## Verdict up front

HALO already has a **genuinely agent-oriented query layer** (`query` returns
`extraction_required` + `bytes_consulted` + `contract` + `hrr_results` in one
JSON, all machine-readable). The **integrity/contract/search foundation is
strong**. What's missing is the **agent workflow layer** — the day-to-day
primitives an agent reaches for (read-one-file, grep, summarize, append, diff)
and two **spec-critical completeness gaps** (deterministic-inference
portability, real media ladder). The format is "archive-native"; it is not yet
"agent-native" in the operating sense.

---

## A. What's solidly agent-native already (foundation)

| Capability | CLI | Evidence |
|---|---|---|
| Machine-readable JSON everywhere | `metadata/list/query/contract/determinism` | all emit JSON |
| Query without extraction | `query ARCHIVE QUERY` | returns `extraction_required`, `bytes_consulted{archive_size,ratio,trailing_metadata}`, `contract`, `hrr_results`, `matched_terms` |
| Full-text + HRR hypervector routing search | `search`, `query --no-hrr/--hrr` | `halo_container_cli.cpp:23-24` |
| Compression contract (machine-verifiable) | `contract` | `text/binary/images/audio exact…`, `verification{merkle_root,receipt_type}` |
| Integrity: Merkle + per-chunk sha256 | `verify` | byte-exact, localizes corruption |
| Recovery: GF(2^8) two-symbol parity | `recover` | B8 PASS |
| Encryption: AES-256-GCM per-chunk | `pack --password` | selective-layer keys designed in |
| Signatures | `sign --private-key` | ed25519-style |
| Content-addressed dedup (CDC) | automatic in `pack` | exact dedup across whole archive |
| Single-file extract / preview | `extract`, `preview` | random access |
| Determinism self-report | `determinism` | labels integer-rans, gf256, sha256 |

This is more agent-facing machinery than zip/tar/7z expose in aggregate.

---

## B. Spec promises NOT yet delivered (remaining work)

These are things HALO_SPEC.md commits to that the C++ port does not yet do.

### B1. Deterministic cross-hardware decode — STUB (highest spec risk)
- Spec §3.1, §11.3: "integer-op-level" inference, bit-exact across hardware,
  "the hardest engineering problem in the format."
- Reality: `halo determinism` returns a **hardcoded self-label** JSON
  (`native/halo_archive_cli.cpp:979 {"determinism","native-cpp-exact"}`).
  There is **no cross-hardware / cross-build bit-exactness test suite**.
- Agent impact: an archive pinned to model hash H + build X may not decode
  bit-exact elsewhere → non-portable artifacts. This breaks the "archive
  outlives the toolchain" promise for the LLM-AC path (RAW/deflate paths are
  already portable).

### B2. Image fidelity ladder L0–L3 — NOT BUILT
- Spec §4: a truncatable pyramid; chop at any layer, still decodes.
- Reality: raster L0–L3 are hardcoded `"preview-not-implemented"`
  (`halo_archive_cli.cpp:431-432`); only **PNM** has real preview rungs.
  L4 is always byte-exact. So the "one archive, thumbnail→archive" claim
  holds only for PNM.
- Agent impact: no `halo preview` cheap-look for PNG/JPEG/WebP/GIF — agents
  must full-extract to see an image.

### B3. Profiles beyond `archive` — NOT WIRED
- Spec §8 defines `archive, dataset, checkpoint, media, preview`.
- Reality: only `archive` is implemented; grep for `dataset/checkpoint/media/
  preview` profile selection in `halo_archive_cli.cpp`/`halo_core.cpp` → none.
- Agent impact: no `--profile dataset` (task-preserving contract + near-dup
  dedup) or `--profile checkpoint` (base+delta) — the ML-weight and
  training-data archive stories are incomplete as first-class modes.

### B4. Model registry / availability — PLACEHOLDER
- Spec §10: "once written against hash H, H must remain obtainable forever."
- Reality: `builtin_registry()` is a placeholder
  (`halo_core.cpp:630 "Native registry placeholder until neural table hash is
  fully ported"`); `registry` lists locally-known hashes, lookup returns
  `available:false, error:"model hash not found in local registry"` if absent.
  **No hash→fetch/download**.
- Agent impact: a cold agent given an LLM-AC archive with an unknown model
  hash cannot obtain the decode key. No `halo models --fetch HASH`.

### B5. Semantic-equivalence mode — correctly DEFERRED
- Spec §7.1 explicitly excludes text-semantic mode from v0.1 (no enforceable
  judge). This is a *correct* non-goal, not a gap. Listed for completeness.

---

## C. Agent-native features MISSING that SHOULD be there (the opportunity)

Ranked by daily agent friction. These are not in the spec; they are what makes
a format "agent-native" in practice.

### C1. `halo cat` — read one file to stdout  ★ highest friction
- Today: `extract` writes to a **path**; an agent must extract-to-disk then
  read the file back. No stdout, no piping.
- Want: `halo cat ARCHIVE PATH` → bytes/content to stdout, decode one file,
  zero temp files. `halo cat ARCHIVE PATH | jq …`.
- Why: this is the single most-used file operation for an agent reasoning over
  an archive. Every other gap is occasional; this is constant.

### C2. `halo grep` — content search returning matched lines + context
- Today: `query`/`search` return **file refs + matched_terms**, not the
  matching text. Agent must extract to see *why* a file matched.
- Want: `halo grep ARCHIVE PATTERN [--context N]` → matched lines with file
  path + line number + surrounding context, decoded on demand, no full extract.
- Why: "where is X defined across the archive" is the core code-navigation ask;
  the index already routes to chunks, just surface the lines.

### C3. `halo summary` — token-budget digest of a cold archive
- Today: `metadata` dumps the *entire* chunk table (verbose, blows token
  budget on big archives); `list` is a flat file table.
- Want: `halo summary ARCHIVE [--tokens N]` → synthesized digest:
  file-type/modality histogram, top-level directory tree, total/raw/compressed
  sizes, dedup savings, contract one-liner, a sampled table-of-contents,
  optionally N sampled content snippets. Sized to fit a context window.
- Why: the first thing an agent does with an unknown archive is understand it
  cheaply. No such primitive exists.

### C4. Range / partial decode — context-window budgeting
- Today: `extract`/`cat` would decode a whole file.
- Want: `halo cat ARCHIVE PATH --offset N --limit M` or `--head N` / `--tail N`.
- Why: agents reading a 50MB log or a huge JSON need the first/last N bytes, not
  the whole file.

### C5. `halo symbols` — surface the structure index already built
- `halo_text_structure.cpp` builds an HMT1 structure index (LineClass, symbol
  outline) — but it is **internal to the text codec, not exposed** in the CLI.
- Want: `halo symbols ARCHIVE PATH` → AST/outline (functions, classes, sections
  with line ranges) for code & structured text.
- Why: "list the functions in this file" without extraction is a top code-nav
  ask; the data is already computed at pack time.

### C6. Append / incremental pack
- Today: to add one file you **repack the whole archive**.
- Want: `halo append ARCHIVE FILE...` — content-addressing makes this cheap
  (new chunks appended, manifest updated, trailing metadata rewritten).
- Why: agents build up archives incrementally (collecting artifacts, logs,
  checkpoints); repack-from-scratch kills that workflow.

### C7. `halo diff` — content-aware archive diff
- Content-addressed chunks make file-level + chunk-level diff nearly free.
- Want: `halo diff A.halo B.halo` → added/removed/changed files, shared-chunk
  count, byte delta.
- Why: version-aware reasoning (the B3 versioned corpus exists; no tool to
  compare versions). Spec §10 defers VCS branching, but diff ≠ branching.

### C8. MCP server — the native agent tool interface
- Today: `demo_server.cpp` is a **comparison demo** (POST /api/compare), not an
  agent tool surface.
- Want: an MCP server exposing `pack/unpack/cat/extract/query/grep/summary/
  verify/list` as tools with JSON schemas.
- Why: this is what "agent-native" literally means in 2026 — agents call tools.
  Without an MCP surface, every agent must shell out and parse CLI text.

### C9. stdin/stdout streaming pack
- Today: `pack SOURCE OUT.halo` takes a directory path only.
- Want: `echo data | halo pack - out.halo`; `halo pack - -` round-trips a stream.
- Why: agents pipe generated content into archives without staging temp dirs.

---

## D. Priority recommendation

```text
TIER 1 — daily agent friction (unblocks real use):
  C1 cat-to-stdout      C2 grep+context      C3 summary digest
  → after these three, an agent can explore/read/search an archive
    without ever touching the filesystem.

TIER 2 — workflow:
  C4 range/partial      C6 append            C7 diff      C9 stdin/stdout

TIER 3 — reach:
  C8 MCP server         C5 symbols (data already built)

TIER 4 — spec completeness (correctness, not workflow):
  B1 deterministic-inference spec   B2 image ladder L0-L3
  B3 profiles (dataset/checkpoint)  B4 model fetch
```

## E. How to read this against the holy-shit rollup

The size benchmarks (B1–B4, B10) and slow-link (B6) are about **compression
ratio** — orthogonal to this audit. The search benchmark (B5) is the one
agent-native axis already passing ("FUNCTIONAL PASS / SCALE UNPROVEN"). Tier 1
above is what turns B5 from "search works" into "an agent can fully operate on
a HALO archive without extraction" — and the scale-proven version of that is
the real agent-native headline.
