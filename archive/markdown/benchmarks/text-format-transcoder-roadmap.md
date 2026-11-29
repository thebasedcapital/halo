# HALO Text / Data Format Transcoder Roadmap

Date: 2026-07-06

```text
[██████████] neural text path: Qwen/native GGUF llm-ac for prose/code/Markdown
[██████████] structural data path: JSONL / CSV column transforms
[██████░░░░] repeated tree path: compact solid framing + content addressing
[██░░░░░░░░] line dictionary default: rejected by current benchmark
```

## Ground Rule

```text
original file -> HALO encode -> HALO decode -> original file
cmp must pass
```

For text/data formats, “semantic equivalence” is not enough. Whitespace, key
order, quoting, comments, newline style, and trailing bytes are part of the
archive contract unless the codec is explicitly in a canonical strict mode and
proves parse + canonical dump reproduces the original bytes exactly.

## Implementation Order

| order | route | first pass | why |
|---:|---|---|---|
| 1 | Markdown / code / prose | keep Qwen/native GGUF llm-ac as size-first payload path | already beats classical by ~2-3x on codec-axis |
| 2 | JSONL canonical column codec | strict parse + canonical dump equality, then columns | benchmark: 5,624 B vs best installed classical 29,250 B |
| 3 | CSV canonical column codec | strict csv parse + canonical writer equality, then columns | benchmark: 12,060 B vs best installed classical 32,963 B |
| 4 | repeated text trees | compact solid frame + container overhead reduction | good for versioned docs/source trees |
| 5 | logs | template mining + column streams + timestamp deltas | common operational corpus |
| 6 | YAML / TOML | strict canonical subset only; otherwise raw/llm-ac fallback | comments/spacing make exactness hard |
| 7 | XML / HTML | tokenized tags/attrs/text with exact whitespace fallback | DOM equivalence is not byte-exact |
| 8 | notebooks / manifests | JSON codec plus binary/base64 side streams | common ML/project artifacts |

## Format Routes

### Markdown / Code / Prose

```text
[██████████] use llm-ac/Qwen/native GGUF when deterministic model pin is available
```

Symbol stream:

- tokenizer ids under a pinned model/tokenizer;
- arithmetic/rANS-coded next-token probabilities;
- byte-exact detokenization proof;
- optional sidecar only for fast decode, not size-first claims.

Current evidence:

| corpus | raw | Qwen llm-ac | ratio |
|---|---:|---:|---:|
| `v1.md` | 14,013 B | 1,025 B | 13.67x |
| `native/halo_archive_cli.cpp` | native C++ archive implementation | measured by `halo_cli bench-text-math` |

Next work:

- scale Qwen full-container path to B2/B4 corpora;
- keep HLN1 size-first separate from HLN2 fast-sidecar;
- reduce container metadata/index/context overhead so payload wins survive.

### JSONL

```text
[██████████] first structural codec to productize
```

Exact mode:

- parse every line as JSON;
- require canonical reconstruction to match original bytes exactly;
- store sorted key list and per-key value columns;
- fallback to llm-ac/raw when canonical check fails.

Streams:

- schema/key list;
- primitive value columns;
- enum dictionaries for repeated strings;
- numeric delta/varint columns;
- string columns routed to llm-ac or dictionary coding.

### CSV / TSV

```text
[████████░░] second structural codec
```

Exact mode:

- strict dialect detection or configured dialect;
- parse + canonical writer must reproduce original bytes exactly;
- store header, row count, and per-column streams;
- fallback for irregular quoting/newline/comment cases.

Streams:

- column values;
- enum dictionaries;
- integer/float delta streams;
- timestamp deltas;
- nullable/missing bitmaps.

### Logs

```text
[██████░░░░] high-value operational data route
```

Exact model:

- preserve original line bytes;
- infer templates only when reconstruction is exact;
- store template id stream plus parameter columns;
- timestamp deltas, severity enums, service/source columns.

First experiment:

```text
log-template-v0:
line -> template with holes -> template ids + param columns -> rebuild -> cmp
```

### YAML / TOML

```text
[███░░░░░░░] useful, but exactness is tricky
```

YAML comments, anchors, whitespace, quoting style, and key order are byte-visible.
Do not canonicalize unless the canonical dump equals the original bytes. Default
route should be llm-ac for human-written config, not structural parse.

TOML is easier than YAML but still preserves comments/spacing in real files.

### XML / HTML

```text
[███░░░░░░░] tokenize syntax but preserve byte layout
```

DOM-equivalent output is not enough. Exact mode must preserve:

- tag/attribute order;
- quote style;
- whitespace;
- entity spelling;
- comments/CDATA/doctype;
- raw text and script/style bodies.

First pass should tokenize tags/attrs/text as byte slices and compress streams;
avoid normalized DOM serialization.

### Notebooks / Manifests

```text
[█████░░░░░] JSON codec plus side streams
```

Jupyter notebooks, package lockfiles, npm/yarn/pnpm manifests, Cargo.lock, and
model cards are mostly JSON/TOML/text. Route them through JSONL/JSON structural
codec only when exact canonical mode passes; otherwise use llm-ac.

## Benchmark Policy

```text
[bench] always report raw bytes, compressed bytes, ratio, verify status
[verify] cmp original reconstructed bytes, not parsed semantic equality
[honesty] if canonical strict mode rejects a file, report fallback count
```

Do not claim “AI-native compression for everything” until each format has:

- byte-exact decode;
- fallback behavior;
- corpus-level size table versus `zip` / `gzip` / `bzip2` / `zstd` / `xz` / `7z` / `rar`;
- full `.halo` container accounting after metadata/index/context overhead.
