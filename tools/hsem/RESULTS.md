# HSEM1 demo: measured results (2026-10-24)

Corpus: `enwik8_100k` (first 100,000 B of enwik8, sha256 `581bee97…2a9072`), 101 passages (mean 990 B).
Model: pinned `SmolLM2-135M-Instruct-Q8_0.gguf`, HDET1 integer engine. 36 queries (12 exact, 12 paraphrase,
12 conceptual) with hand-written relevance labels; `tools/hsem/queries.json` sha256
`11f6ee65d1ede185edede91e518eda6c33712267ba833972621e93a61e0043b8` was written and hashed (`tests/hsem/queries.sha256`)
before any system produced a ranking. Raw output: `tools/hsem/results/results.{txt,json}`.
Reproduce: `tools/hsem/run_demo.sh` (about an hour single-threaded; the document pass dominates).

## Verdict

| gate | result | |
| --- | --- | --- |
| HLN6 payload bit-identical | chunk store `[64,15387)` sha256 `1c5f9c16…eef327cdd` with and without HSEM; archives differ only by the appended section and the metadata offsets | **pass** |
| decode never needs HSEM | unpack of the HSEM archive byte-exact; unpack with the HSEM bytes destroyed byte-exact | **pass** |
| document-pass overhead <= 10% | user CPU, paired single-thread packs of the same 100 KB: +1.2% (1540.6 -> 1559.6 s), -4.1% (1546.3 -> 1482.6 s), and -1.6% for the final receipt build (1516.2 s vs 1540.6 s); i.e. at most +1.2%, inside run-to-run noise | **pass** |
| semantic-class recall@10 >= +10 points over HRR | HSEM1 40.0 vs HRR 34.0 = **+6.0 points** (95% bootstrap CI -14.2..+26.1, P(>= +10) = 0.34) | **FAIL** |
| no exact-query regression vs HIDX4 | pure HSEM1 exact recall@10 0.0 vs 66.7; hybrid RRF(HIDX4,HSEM1) 66.7 vs 66.7 (nDCG 54.0 vs 63.6); routing exact queries to HIDX4 is unchanged by construction | only by routing |

**The semantic claim is killed**: the relevance gate (+10 points over HRR) is not met, and the data cannot even separate
HSEM1 from HRR (the paired CI spans zero with n = 24 semantic queries). The engineering gates (identity, decode
independence, overhead) pass; what remains is free in CPU but weak in quality and costs 4.1x the HLN6 archive in bytes.

## Retrieval quality (k = 10, binary relevance, 101 passages)

| class (queries) | system | recall@10 | nDCG@10 | hit@10 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| exact (12) | HIDX4 | 66.7 | 63.6 | 66.7 | 62.5 |
| | HRR | 58.3 | 44.9 | 58.3 | 42.5 |
| | HSEM1 (final hidden) | 0.0 | 0.0 | 0.0 | 0.0 |
| | HSEM1 tap 15 (exploratory) | 41.7 | 23.4 | 41.7 | 17.7 |
| | RRF(HIDX4, HSEM1) | 66.7 | 54.0 | 66.7 | 49.5 |
| paraphrase (12) | HIDX4 | 12.5 | 9.9 | 25.0 | 13.4 |
| | HRR | 37.5 | 28.8 | 58.3 | 33.0 |
| | HSEM1 | 44.4 | 36.2 | 58.3 | 39.7 |
| | HSEM1 tap 15 (exploratory) | 52.8 | 38.8 | 75.0 | 44.8 |
| conceptual (12) | HIDX4 | 20.4 | 15.2 | 50.0 | 20.6 |
| | HRR | 30.6 | 23.7 | 58.3 | 35.7 |
| | HSEM1 | 35.6 | 25.0 | 50.0 | 22.4 |
| | HSEM1 tap 15 (exploratory) | 32.5 | 19.4 | 41.7 | 15.9 |
| **semantic = paraphrase + conceptual (24)** | HIDX4 | 16.5 | 12.5 | 37.5 | 17.0 |
| | HRR | 34.0 | 26.3 | 58.3 | 34.3 |
| | **HSEM1** | **40.0** | **30.6** | 54.2 | 31.0 |
| | HSEM1 tap 15 (exploratory) | 42.6 | 29.1 | 58.3 | 30.3 |
| | RRF(HIDX4, HSEM1) | 28.8 | 22.6 | 50.0 | 28.5 |

Primary configuration (declared before ranking): final RMS-normalised hidden vector, mean-pooled per passage,
corpus-centred, int8, cosine. The tap-15 row (residual stream after block 15 of 30) is exploratory, run in the same
session; even it only reaches +8.6 points (CI -12.9..+30.6). Neither was tuned on the queries.

Notes that qualify the numbers:
* HIDX4 is the shipped, budgeted index: it kept 2,206 terms of the roughly 3,400 distinct ones in the corpus (packed
  with `--index-budget-floor 100000000`; the section reports `removed_terms: 0`, and I did not trace where the rest went), so it returns nothing for 4/12 exact identifiers
  (`Le Libertaire`, `echolalia`, `Nouveaux voyages`, `Starhawk`). Decode-based `grep` covers those; an unpruned lexical
  index would score higher on the exact class.
* HRR is a hashed bag-of-tokens, so it is partly lexical; that is why it beats HIDX4 on paraphrases.
* Final-layer states are tuned to predict the next token, not to summarise the input: HSEM1 finds none of the 12 rare
  identifiers, tap 15 finds 5. Sanity check (not part of the registered eval): querying with a 300-character excerpt of
  each passage returns that passage at rank 1 for 59/101 (final) and 74/101 (tap 15), rank <= 5 for 83 and 93, so the
  pooling and offsets are aligned; many passages are near-identical XML redirect boilerplate.
* 36 queries on one 100 KB corpus with two topics (anarchism, autism) is a small sample: the semantic-class CI is +-20 points.

## Costs

| item | plain HLN6 pack | with `--hsem` |
| --- | ---: | ---: |
| archive bytes | 16,215 | 82,912 (+66,697; section 66,628 B = 101 x (576 B int8 vector + 60 B record with byte range, token count, line range and span sha256) + 2,304 B corpus mean + 88 B header/document table; **4.11x** the HLN6 archive) |
| user CPU, single thread (3 paired runs) | 1540.56 / 1546.25 s | 1559.55 / 1482.64 / 1516.21 s (+1.2% / -4.1% / -1.6%) |
| max RSS | 360,428 KB | 361,564 KB / 360,816 KB / 360,880 KB (about +0.4 MB) |

The pooler adds one mutex-guarded 576-int64 accumulate per token and one tokenizer-piece lookup per token; the forward pass
it taps costs about 15 ms of CPU per byte, so the measured differences are noise, not signal. Archives are byte-identical
across runs and across `HDET1_THREADS` 1/2/3 (checked on a 2-file, multi-block corpus; sha256 `663b4fc4…944386`).

Query: HDET1 query embedding (`HDET1_THREADS=1`, short natural-language queries): median **366 ms**, min 151 ms, max 715 ms
per query at load average ~3-5 (the earlier run at load ~14 gave median 1,037 ms, min 297 ms, max 1,752 ms); a 5-token query
at `HDET1_THREADS=2` took 125 ms. `halo_archive_cli semantic` for all 36 queries including model load: wall 14.1 s, user 13.9 s,
max RSS 357 MB. Brute-force int8 cosine is 101 x 576 multiply-adds (not timed separately). `semantic_search` through MCP answers
from the pack-time receipts without decoding any file (initialize + tools/list + one search + exit: 1.3 s wall). Resolving a
citation through `resources/read`, or `verify=true`, decodes the whole HLN6 file first (HLN6 decode costs about as much as the
encode). Measured on the 100 KB archive: `semantic_search` (verify=true) plus `resources/read` on the top citation
`halo:///enwik8_100k#L726-L728` returned `verified: true` and matching `span_sha256`, but took 27 m 44 s wall (decode of the whole
file at `HDET1_THREADS=3`, under load). That top hit for "workers laying down their tools to topple the existing order"
is an autism passage ("Repetitive behaviors"), a plain illustration of the quality verdict.

## Regression checks (classical lanes untouched)

`pack --no-index --no-context --parity off --solid --codec auto` on the harness inputs, HEAD binary vs this tree:
B3 41,851 B vs 41,851 B, B4 7,385 B vs 7,385 B, B5 66,898 B vs 66,898 B; archives byte-identical (same sha256).
(B4/B5 sizes differ from the 7,299 / 66,879 quoted in the brief because HEAD itself produces these sizes on this checkout.)
`halo_det_golden` G1 logits hashes equal `tests/hdet1-golden/g1-expected.sha256` with the export hook in place.
