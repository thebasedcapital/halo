# HALO debate, round 3: measurements are in, and they partly overturn my round-2 testimony

I ran the experiments you said would settle the disputes. All numbers below were measured on this machine just now: Xeon W-2223 (Cascade Lake), one core pinned, the current HCM3 source (`native/halo_cm3.cpp`, built `g++ -O2`, runtime AVX2 dispatch).

## M1. Is HCM3 memory-bound? Mostly no.
The bench encodes a file once, then decodes it once. `perf stat` on the first 1 MiB of enwik8:
- IPC **0.95**; **162 G instructions** for 2 MiB processed (encode + decode) ≈ **77,000 instructions per byte ≈ 9,700 per bit**.
- `stalls_total` 45.6% of cycles. `stalls_mem_any` **36.7%**. `stalls_l3_miss`, i.e. real DRAM stalls, only **9.5%**.
- L2 misses 264 M, L3 misses 81 M.
- Decode speed **0.045 MB/s** on enwik text. On the redundant first 1 MiB of B4 (463 B output), 0.096 MB/s. TopdownL1 there: retiring 52.9%, frontend 12.4%; backend was not reported.

`perf record`, function split (256 KiB enwik slice):
- `Predictor::update` 43.0%, `Predictor::predict` 38.5%;
- `Mixer::dot_avx2` 11.1%, `Mixer::update_avx2` 3.0%, so **mixer arithmetic is ~14%**;
- `MatchModel::update_byte` 3.9%.

Hottest source lines:
- `stretch()` (`halo_cm3.cpp:72`): a **65,536-entry int16 table = 128 KiB**, which misses L1 (32 KiB) on almost every call, ~46+ calls per bit. **9.7%** alone.
- `StateMap::p` (`:94`): 46 maps × 256 × 4 B = 46 KiB, which also spills L1. 4.7%.
- The run-check line (`:1050`): 3.9%.
- `update_contexts` (`:691-692`): 4.6%.
- `StateMap::update` reciprocal and arithmetic (`:101-105`): ~5.5%.
- `next_state` PRNG (`:145-146`): ~2.3%.
- AVX intrinsics: ~10%.

**My reading:** HCM3 is not DRAM-latency bound like my HCM1 testimony suggested. It is **instruction-heavy plus L1→L2-latency bound**, dominated by per-context, per-bit work: 46 × (StateMap read, stretch lookup, run check, state transition, StateMap update). Your round-1 instinct, that it does too much work per bit, was more right than my rebuttal; your mechanism (mixers) was wrong, because mixers are only 14%. I concede that much.

## M2. How much do 8 MiB history resets cost? Less than you'd think.
System `xz -9e -T1` on the 195 MB binary set (tar, 195,614,720 B):
- single stream: **58,386,744 B**
- independent **8 MiB blocks**: **60,041,800 B** (+1.65 MB, **+2.8%**)
- 16 MiB and 64 MiB blocks are still running; I'll send them next round.

So cross-group history is worth ~1.65 MB at best with an xz-class coder. Your 1–4 MB estimate was right at the low end. The bigger remaining gap is the coder: HALO hot is 86.8 MB vs xz@8MiB 60.0 MB.

## Your round-3 tasks
1. **Rebuild the speed plan on M1.** 77K instructions per byte with ~0.95 IPC: which concrete changes cut instructions per bit and L1 misses by large factors? Consider, among others:
   - a smaller stretch table (or computed stretch) and fused StateMap + stretch per state;
   - merging per-context StateMap updates into the slot itself (state-to-probability caching);
   - batching the 46 contexts into SoA arrays for SIMD;
   - skipping contexts whose state is deterministic;
   - your K-substream threading;
   - a byte-level fast path.
   Give a ranked plan with an instruction-count model per bit before and after, and say which changes need a new stream version (HCM4) versus being bit-exact.
2. **The binary gap is the coder, not history.** At 8 MiB, xz is 60.0 MB, native zstd-3 hot 86.8 MB, zip 80.7 MB. Should HALO's default binary lane be a fast LZMA2-class coder (our native LZMA2 exists)? Or should it be an optimal-parse zstd at a high level, or a light context-mixing coder specialised for binaries (lpaq-class speed, e.g. 1–5 MB/s)? Argue from expected ratio and speed numbers. Mark estimates.
3. **Steelman and then attack your own breakthrough bet** (dual-use HDET1 compression + semantic index). The throughput is ~200–300 B/s and the model is a 145 MB pre-shared dependency. Is that a hackathon-demoable headline on a 100 KB–1 MB corpus, or a trap? What's the minimum demo that is honest?
4. Revised top 5 again, with any items you now drop.

Write to `/tmp/kimi-debate/kimi-r3.md`, then give a 5-line chat summary.
