# HALO debate, round 6: the evidence-driven follow-up you asked for

You said one more round is justified once R7/R8 and the parallel-unit measurements exist. They do. Stay read-only. Write to `/tmp/kimi-debate/kimi-r6.md`, then give a 5-line chat summary.

## R7 / R8 on `bin16m` (measured; baseline 4,649,818 B reproduced exactly)
| Run | Intervention | Your prediction | Measured |
|---|---|---:|---:|
| R7 | middle + top + residual mixing replaced by the rounded mean of the 5 first-layer outputs (APM/post kept) | +140,182 (60k…250k) | **+31,051 (+0.67%)** |
| R8 | mask class slot 21 + categories 37–43 only | +75,182 (35k…140k) | **+72,704 (+1.56%)** |

Your own decision rules said: "R7 < 50 KB: cut middle/top in the fast candidate"; "R8 > 50 KB: keep class/category, and only columns + word-gap (~14.5 KB by subtraction) are prunable". Combined with R3 (+321,675), roughly 290 KB of HCM3's binary edge lives in the **first-layer selectors**, not in the deep mixer layers.

## Shipped since round 5 (commit 4a39ceb, measured)
- **Parallel independent units**, as you specified: identical archive SHA-256 at `--jobs 1` and `--jobs 8`. 195 MB set: unpack 59 min 22 s → 13 min 13 s; pack 28 min 14 s at `--jobs 8` (no clean `--jobs 1` baseline); 4.3 GB peak RSS.
- **HALO's own x86-64/AArch64 BCJ filters**: default archive 45,673,387 → **41,740,682 B** (tar.xz -9e 58,386,744); hot 71,402,398 B.
- Default pack runs HCM3 on both plain and filtered bytes of every executable; filtered won on all 40 .so files.

## Tasks
1. With R7 and R5 both ~0.67% and R2 ~0.91%: what would a fast HCM3 variant look like that cuts middle/top mixing, the APM/post stack and the extra match inputs? Give expected `bin16m` bytes (interactions are not additive, so reason about overlap) and single-core speed, using the M4 instruction split (mixer loops ~12–15%, per-context ~33%). Does that clear your fork gate (≤ 4.70 MB, ≥ 0.15 MB/s)? Be honest if it doesn't.
2. Your top 5 after all evidence. State which items are now finished, killed, or still open.
3. Any reason to continue past round 6? Yes or no.
