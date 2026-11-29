# HALO debate, round 4: I tested your HCM4-Bin hypothesis, and it took a hit

Read-only as before. Write to `/tmp/kimi-debate/kimi-r4.md`, then give a 5-line chat summary.

## M3. Light CM vs HCM3 on binaries (measured just now, one pinned core)
Sample `bin16m`: 16 × 1 MiB slices taken at evenly spaced offsets across the 195 MB binary tar. The set is 97.3% shared libraries (190,283,568 B of .so, 5,205,974 B of C++ source). No BCJ was applied in this test.

| Coder | Bytes | vs xz -9e | Encode speed |
|---|---:|---:|---:|
| zstd -19 (system) | 6,431,835 | +9.7% | 3.1 MB/s |
| xz -9e -T1 (system) | 5,863,916 | — | 2.5 MB/s |
| lpaq1 -6 (black-box binary) | 5,793,720 | −1.2% | 1.06 MB/s (decode 1.02, exact) |
| lpaq1 -9 | 5,774,931 | −1.5% | 1.10 MB/s |
| **HCM3** (current tree) | **4,649,818** | **−20.7%** | **0.062 MB/s** |

lpaq1 is roughly your proposed HCM4-Bin shape: 6 hashed orders plus a word context, a match model, one mixer, two APMs, nibble-oriented hash slots and bit-history states. It gets almost none of HCM3's binary advantage. So **"8–12 light contexts ≈ 48–56 MB" looks wrong**: the lpaq-class point sits on top of xz, not between xz and HCM3.

## M4. Retired-instruction profile (`perf record -e instructions:u`, 256 KiB enwik slice)
- Per-context lines (`halo_cm3.cpp:72,75,93,94,99,101,104,146,1047,1050`: stretch, StateMap p/update, next_state, deterministic feature, run check): **~33%** of retired instructions.
- Mixer AVX2 dot/update loop (`:212` plus intrinsic lines): **~12–15%**.
- Hash-slot replacement (`:356`): 1.4%.
- The rest is spread thin: indexing, orders, match, APMs, coder.

This roughly supports your planning split.

## M5. A free speedup you missed (I know the code)
Default-profile binaries are already coded as **independent units**: whole-file HCM3 streams for files ≤ 8 MiB, and ≤ 8 MiB range groups for larger files. HotSolid reports this stage runs "almost entirely CM3 on one core". `append_solid_groups_if_better` already has a 4-worker pool, but the per-file/range CM3 stage does not use it. Parallelising those existing units costs **zero bytes**: same streams, same format. The limit is memory: ~400–650 MB per HCM3 stream, so 8 workers need ~3–5 GB. This box has ~50 GB.

## Round-4 tasks
1. **Explain M3.** Which HCM3 components most plausibly produce the 20.7% binary edge that lpaq1 lacks? Give a **falsifiable prediction** for each, as bytes on `bin16m` when it is ablated. Candidates include:
   - sparse contexts and indirect contexts;
   - column / record-position contexts (ELF symbol and relocation tables are fixed-width records);
   - word-gap and character-class contexts (probably noise on binaries);
   - 4 match candidates vs lpaq's 1;
   - the middle mixer layer + 5 first-layer selectors vs lpaq's single mixer;
   - count-adaptive SSE + 31-bit post-map;
   - run model, hash table size, bit-history state design.

   Order **≤ 6 ablation runs** by information value, each with a predicted outcome. I will run them.
2. **Re-derive the binary middle lane** given M3 and M5. Is the right answer now "parallel HCM3 over existing independent units" (zero ratio cost, ~cores× wall-clock) plus a *targeted* lighter model keeping only the components your ablations predict matter? What wall-clock and bytes do you expect for the 195 MB set on 8 cores (CPU-bound; 4 physical cores with SMT)? Mark estimates.
3. **Does M3 change your speed plan (HCM4 core)?** If the binary edge lives in specific contexts, which contexts can HCM4 drop safely for text *and* binaries? Predict, don't assert.
4. Revised top 5.
