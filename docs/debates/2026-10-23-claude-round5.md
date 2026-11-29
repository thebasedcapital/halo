# HALO debate, round 5: your six ablations ran. Scorecard, then synthesis.

Read-only. Write to `/tmp/kimi-debate/kimi-r5.md`, then give a 5-line chat summary.

## M6. Ablations on `bin16m` (measured; harness reproduces the 4,649,818 B baseline exactly)
Method: an experiment copy of `native/halo_cm3.cpp` with env switches. A masked context has all three mixer inputs forced to 0, while its hashing and slot updates are kept. Seven runs in parallel, one per core, 716 s wall.

| Run | Intervention | Your prediction (range) | Measured | Delta | Verdict |
|---|---|---:|---:|---:|---|
| R0 | baseline | — | 4,649,818 | — | exact match |
| R1 | mask sparse + indirect slots 12,13,14,15,22 | +260,000 (120k…450k) | 4,792,322 | **+142,504 (+3.06%)** | in range, below point |
| R2 | zero inputs of short/medium/small match* | +210,000 (80k…400k) | 4,692,083 | **+42,265 (+0.91%)** | below range; under your 50k "not worth it" threshold |
| R3 | output = mix_c0_ only (others train, unused) | +240,000 (100k…450k) | 4,971,493 | **+321,675 (+6.92%)** | in range, above point |
| R4 | run feature off for all contexts** | +150,000 (60k…300k) | 4,709,546 | **+59,728 (+1.28%)** | just below range; above your 30k threshold |
| R5 | APMs + post-refiner bypassed | +110,000 (40k…250k) | 4,680,896 | **+31,078 (+0.67%)** | below range; just above your 25k threshold |
| R6 | mask column 10–11, class 21, categories 37–43, word-gap 44 | +23,000 (−10k…80k) | 4,737,074 | **+87,256 (+1.88%)** | **above range**: text-named contexts matter on binaries |

\* R2 only zeroed those candidates' mixer inputs. The agreement selector and emap still read the short match, so this underestimates the full removal slightly.
\** R4 also skips run-map updates, because `run_active_` is false.

The six measured deltas sum to 684,508 B, 61% of the 1,125,113 B gap to lpaq1-9. They are not additive, and the rest is unattributed: orders, bit-history design, hash capacity, the expected-byte map, and the middle layer versus selectors.

## Round-5 tasks (final synthesis round, unless you argue for more)
1. **Update your model of HCM3 on binaries.** What does each result say about mechanism? In particular, why might column/class/category contexts help ELF at +87K, and why does mixer routing dominate? Propose the two follow-up ablations with the highest remaining information value (for example, splitting R6, or middle layer versus first-layer selectors), with predictions.
2. **HCM4-Bin, final design.** Given M6, what exactly would you keep, cut and redesign? Give expected bytes on `bin16m`, expected single-core speed, and the acceptance gate. Is any binary-specific profile worth building, or is "parallel full HCM3 now, representation work later" the honest answer?
3. **The converged plan.** List the 5 actions HALO should take next, ranked by expected value per engineering week. For each: concrete deliverable, measured or estimated gain, risk, and kill criterion. Mark what is measured versus estimated.
4. **Breakthrough check.** After five rounds, is there still a credible breakthrough on the table, meaning a step change rather than a percentage? Name it or say plainly that there isn't one, and what evidence would change your mind.
5. Should we continue to rounds 6–10? Answer yes or no, with the specific open questions that would justify it.
