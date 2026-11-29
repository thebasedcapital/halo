# HRR-routed LLM codec verdict

Model: `/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf`.
Artifacts: `build/hrr-routed-enwik8_100k.json`, `build/hrr-routed-b2.json`, and this combined verdict JSON.
Progress: `[███████░░░]` harness built and both bounded corpora ran byte-exact; HLN4 routing did not hit the frozen size/wall-clock targets.

## Benchmark — HLN4 HRR-routed context selection

| corpus | raw B | chunks | HLN4 B | reset/batch B | forced-NONE HLN4 B | prefix / target baseline | HLN4 enc | HLN4 dec | byte-exact | donor hit-rate | mean donor sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `enwik8_100k` | 100,000 | 13 | 12,640 | 12,112 | 12,646 | 11,506 / 12,112 B | 177.111s | 176.516s | ✓ | 0.615 | 0.648 |
| `bounded B2 repo-text slice` | 14,231 | 3 | 2,702 | 2,668 | 2,702 | 4,104 B HLN3 | 22.547s | 22.249s | ✓ | 0.000 | 0.000 |

## Commands

```text
cmake --build build/cmake-native --target halo_llama_roundtrip
build/cmake-native/halo_llama_roundtrip bench-hrr -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf -i benchmarks/enwik8_100k --ctx 1025 --block 1024 --batch-width 8 --route-tau 0.55 --chunk-bytes 8192 --json-out build/hrr-routed-enwik8_100k.json --md-out build/hrr-routed-enwik8_100k.md
build/cmake-native/halo_llama_roundtrip bench-hrr -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf -i build/b2-qwen-preflight-corpus --ctx 1025 --block 1024 --batch-width 8 --route-tau 0.55 --json-out build/hrr-routed-b2.json --md-out build/hrr-routed-b2.md
```

## Corpus notes

- `enwik8_100k` exists under `benchmarks/`; this harness split the single file into 8,192-byte routing chunks for HLN4 and used reset/batch8 on the concatenated bytes for the reset control.
- The bounded B2 repo-text slice was reconstructed as the prior 3-file preflight corpus: first 5,002 B of `archive/markdown/AGENTS.md`, first 5,229 B of `archive/markdown/HALO_SPEC.md`, and first 4,000 B of `archive/markdown/benchmarks/native-roundtrip-timing.md` into `build/b2-qwen-preflight-corpus`.
- Baseline enwik8 figures 11,506 B prefix and 12,112 B reset/batch8 are quoted from `benchmarks/benchmark-status.md`; B2 baseline 4,104 B HLN3 is quoted from `benchmarks/benchmark-status.md` / `benchmarks/container-axis.md`.

## Verdicts

- **enwik8_100k: MISS** — HLN4 <= 11,506 B prefix size at <= reset/batch wall-clock on enwik8_100k. HLN4 routed 12640 B, enc/dec 177.111/176.516s; reset/batch 12112 B, enc/dec 38.040/37.735s; prefix baseline 11,506 B and reset baseline 12,112 B from benchmark-status.
- **bounded-b2-repo-text: PASS** — HLN4 <= 4,104 B on bounded 3-file B2 repo-text slice. HLN4 routed 2702 B, reset/batch 2668 B, forced-NONE 2702 B; bounded B2 HLN3 baseline is 4,104 B.

Verdict: **MISS for the design-doc targets**. The implementation is byte-exact on both bounded corpora, and routing metadata is measurable, but the routed HLN4 blob is larger than the enwik8 prefix baseline (12,640 B vs 11,506 B), slower than reset/batch wall-clock (177.111/176.516s vs 38.040/37.735s), and only 6 B smaller than forced-NONE on enwik8. On the B2 slice, tau=0.55 found no donors, so routed HLN4 equals forced-NONE at 2,702 B and the experiment isolates pure HLN4 framing overhead rather than a routing gain.
