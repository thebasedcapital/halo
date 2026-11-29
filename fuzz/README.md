# HALO robustness fuzzing

Every decoder that reads untrusted bytes has a libFuzzer target in one harness
(`halo_fuzz.cpp`): HCM1/HCM2/HCM3 (plain, primed, built-in prior), zstd,
xz/LZMA2, raw inflate, DEFLATE replay recipes, zlib, the gzip/ZIP container lane
(HCL1 and HCT1), PNG structure, HVM1 programs, JSON, and the MCP JSON-RPC server.
Decoders must reject malformed input with an exception. Sanitizer reports,
aborts, allocations above the budget, and timeouts count as findings.

Tooling only: libFuzzer, ASan and UBSan ship with clang. HALO itself has no
dependencies.

```sh
CXX=clang++ cmake -S . -B build/fuzz -DHALO_FUZZ=ON -DHALO_OPT_FLAGS=-O1
cmake --build build/fuzz --target halo_fuzz halo_fuzz_seeds
fuzz/run.sh build/fuzz 300            # every target, 5 minutes each
fuzz/run.sh build/fuzz 600 cm3 zstd   # selected targets
```

`halo_fuzz_seeds` writes valid seed inputs made by HALO's own encoders. Findings
land in `$HALO_FUZZ_WORK/findings/<target>/` (default `/tmp/halo-fuzz-work`). Fix
the bug, then copy the input to `tests/fuzz-regressions/<target>/`. Every normal
build replays those inputs through `halo_fuzz_replay` in CTest.

Limits per run: `-malloc_limit_mb=1024 -rss_limit_mb=3072 -timeout=20` (600 s for
`cm3-prior`, whose 1 MiB prior trains once per process). Decoder output budgets
are 64 MiB, which is above any real HALO unit: solid groups are at most 8 MiB.

## Campaign 2026-10-21 (ASan + UBSan, 300 s per target)

| Target | Executions | Result |
|---|---:|---|
| cm / cm-primed / cm2 / cm3 / cm3-prior | 470 / 799 / 699 / 712 / 548 | clean |
| zstd | 1,560,265 | clean |
| lzma | 1,507,152 | clean |
| inflate | 1,774,174 | clean |
| replay | 402,419 | clean |
| zlib | 823,063 | clean |
| container / container-hct1 | 1,319 / 404,305 | clean |
| png (no seed corpus) | 6,344,970 | clean |
| vm | 1,413 | clean |
| mcp | 121,264 | clean |
| json | 945,307 (after fix) | 1 finding, **fixed**; clean re-run, plus a 100,000-level stress input |

**Finding (fixed):** deeply nested JSON (4,128 bytes of `[`/`{`) parsed without error.
`halo::json`'s parser is iterative, but destruction, `dump()` and comparison of
the result recurse, so they overflowed the stack. This was reachable from a
crafted `.halo` (archive metadata is JSON) and from MCP requests. The parser now
rejects nesting deeper than 512 levels (`json::kMaxDepth`) with a `parse_error`.
Regression input: `tests/fuzz-regressions/json/deep-nesting-stack-overflow`.

Context-mixing targets execute slowly (each input allocates and trains a full
model), so 300 s covers far fewer inputs than the byte-oriented codecs. Longer
runs are the next step for those.
