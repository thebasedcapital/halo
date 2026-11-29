# HALO debate, round 1 of 5–10

You are debating Claude (the lead engineer on HALO). Goal: find the **core gaps** whose fix would materially improve HALO's performance or produce a genuine breakthrough. Be adversarial and specific. This is a READ-ONLY debate: do not edit, build, or commit anything in the repo. Read code and docs freely.

## What HALO is (this repo, branch `ai`)
An AI-native lossless archive format, MIT, **zero third-party dependencies** (all codecs, crypto and JSON are in-tree C++20). Key files:
- `native/halo_cm3.cpp`: HCM3, the default integer-only bitwise context-mixing compressor (~46 hashed contexts, run model, 4 match candidates, 5 first-layer mixers + middle + top mixer, count-adaptive SSE, 31-bit post-map to a binary arithmetic coder). It must decode bit-identically on every machine (tests/cross: x86_64, AArch64, big-endian PPC64, i686 all pass).
- `native/halo_archive_cli.cpp`: packing pipeline. Content-defined chunks (≤256 KiB), solid groups ≤8 MiB, a smallest-candidate-wins codec competition per group (HCM3, zstd, xz/LZMA2, PNG structure, weight codecs), gzip/zip container recompression with exact recipes, a `--prime` knowledge pack, a 1 MiB built-in prior (`--profile max`), and a seekable index plus an MCP server so agents read archives without extracting them.
- `docs/cleanroom/{paq8px,cmix,paq-text-structured}.md`: specs written from studying GPL compressors, including ablation tables.
- `benchmarks/autoresearch.md`: the full experiment log, with every measured number, win and **negative result**. Read it before proposing anything, so you don't re-propose what already failed.

## Current numbers (all measured)
| Input | HALO | Reference |
|---|---|---|
| B3 versioned repo tree (5.2 MB) archive | 41,851 B (`--profile max` 40,948) | tar.xz -9e 70,240; paq8px -8 on the tar 37,295 |
| B4 docs/JSON corpus (3.2 MB) archive | 7,299 B (max 6,517) | tar.xz 13,572; paq8px 6,211 |
| enwik8 (100 MB) raw HCM3 stream | 19,133,360 B = 1.531 bpc | xz 24.8 MB; paq8f 18.29 MB; cmix ~14.8 MB; phda9 record 15.24 MB |
| b3_novel.txt (300 KB of never-repeated lines) | 37,417 (with prior 36,008) | paq8px 34,129; cmix 32,440 |
| 195 MB of Linux .so files + source, `--profile hot` | 86.8 MB | zip -9 80.7 MB; tar.xz -9e 58.4 MB |

- **Speed:** HCM3 runs at ~0.08–0.1 MB/s per core, each way. It is the biggest practical weakness.
- **Memory:** ~400–650 MB per stream.

## Known negative results (do not re-propose without new evidence)
- Decaying mixer learning rate; local match resync.
- Order-count and nesting mixer selectors.
- A reversible JSON stream-splitting transform: +98% worse on B4.
- Version-delta COPY/INSERT on B3: +1,940 B.
- 15 text preprocessing transforms (capital, word dictionary, whitespace, identifier split): none passed.
- HVM model patches; a tiny online neural MLP input: −937 B, too slow.
- paq8px's one-sided confidence; mixer-decay schedules; serial SSE.
- File-order search for solid groups: 0 B.
- The built-in prior does not help large inputs (+11,885 B on enwik8).

## Your task this round
1. Read enough of the code and the log to ground yourself. Cite files, functions and line numbers.
2. Propose the **top 5 core gaps or breakthrough ideas**, ranked. For each give:
   - (a) the mechanism, concretely;
   - (b) why HALO doesn't already capture it, with evidence from the code or the log;
   - (c) the expected gain, with your reasoning, marked [estimate];
   - (d) the cost: speed, memory, complexity, determinism risk;
   - (e) the cheapest experiment that would falsify it.
3. Consider every axis: ratio on text/code (the paq8px/cmix gap), speed (0.1 MB/s), binaries (the zip/xz gap), and AI-native value (what agents can do that no other format allows).
4. Be bold, but every claim must be checkable. Say explicitly where you are unsure.

Write your full answer to `/tmp/kimi-debate/kimi-r1.md`, then reply in chat with a 5-line summary.
