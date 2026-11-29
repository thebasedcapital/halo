# HALO Holy-Shit Status

Date: 2026-07-08

## Rollup

```text
Evidence-backed verdicts: [██████████] 10/10
Full passes:              [████████░░] 8/10
Broken today:             [░░░░░░░░░░] 0/10
Partial / pending:        [██░░░░░░░░] 2/10
Final headline pass:      [██████████] 1/1 (2x neural headline proven on pinned enwik8_100k)
```

Pinned corpora in `benchmarks/corpora/PINNED.json` are now the reproducibility regime. Old-corpus numbers are historical unless restated against the pinned corpus and a named verdict file.

## Benchmarks

```text
B1 Qwen / SmolLM codec-axis
[██████░░░░] PARTIAL
source:         archive/markdown/benchmarks/benchmark-status.md + benchmarks/hln5-retrieval-codec.md + benchmarks/hrr-routed-codec.md
v1.md:          14,013 B raw | Qwen 1,025 B | xz 2,528 B | 0.59 b/B | OK | enc 30.4s dec 30.3s
enwik8_100k:   100,000 B raw | Qwen 10,984 B | xz 33,016 B | zstd 33,744 B | 0.8787 b/B | OK | enc 86.1s dec 86.3s
enwik8_100k prefix SmolLM2: 100,000 B raw | HLN5 λ=0 prefix 11,227 B | old HLN3 prefix 11,506 B | reset/batch8 12,112 B | OK
enwik8_100k retrieval:       HLN5 active 11,228 B vs λ=0 11,227 B | byte-exact | retrieval neutral (-1 B worse)
enwik8_100k HRR route:       HLN4 routed 12,640 B | reset/batch 12,112 B | forced-NONE 12,646 B | byte-exact | route miss
local Qwen3.5 Q1_0 probe: 10,000 B raw | HLN1 8,349 B | xz 3,656 B | zstd 3,669 B | OK | enc 59.9s dec 60.3s
enwik8_1mb batch8 SmolLM2: 1,000,000 B raw | HLN1 123,840 B | xz 290,692 B | zstd 300,067 B | 0.9907 b/B | OK | enc 388.6s dec 387.3s
target miss:   new best prefix improves B1 to 11,227 B at 100KB, but retrieval/HRR do not improve it and 1MB remains reset/batch evidence only
```

```text
B2 real source-code whole container
[███████░░░] PARTIAL / BOUNDED PREFLIGHT PASS
source:         archive/markdown/benchmarks/benchmark-status.md + archive/markdown/benchmarks/b2-preflight-overhead.md + benchmarks/corpora/PINNED.json
pinned slice:   14,231 B raw | 3 files | tar.xz -9 5,644 B | tar.xz -9e 5,640 B | tar.zstd -19 5,684 B
old Qwen3.5 preflight:   raw 14,231 B | tar.xz 5,524 B | halo 17,505 B | 3.17x larger than tar.xz | valid data but exited 134 after CUDA cleanup
SmolLM2 preflight:        raw 14,231 B | tar.xz 5,524 B | halo HLN3 4,104 B | 1.35x smaller than tar.xz | verify/unpack byte-exact | clean exit
overhead split:          payload 2,609 B | context 0 B by default | metadata+footer 1,431 B | fixed header 64 B | index/parity 0 B
blocker:                 bounded 3-file B2 passes; full source-tree B2 still needs llm-ac scale and metadata/index accounting before it can be counted as a full benchmark pass
```

```text
B3 versioned repo corpus
[██████████] PASS / PINNED MAN2 BEATS TAR.XZ -9E
source:         benchmarks/corpora/PINNED.json + benchmarks/b3-solid-gap-verdict.md + benchmarks/b3-manifest-slim-verdict.md
corpus:         5,224,797 B | 720 files | 15 synthetic versions | pinned sha b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467
tar.xz -9:      71,940 B | pinned baseline
tar.xz -9e:     70,240 B | pinned pass bar
tar.zstd -19:   77,076 B | pinned baseline
old HALO:       101,911 B | payload 65,124 B | encoded metadata 36,707 B | header+footer 80 B | FAIL before MAN2
MAN2 HALO:       67,474 B | payload 65,124 B | metadata 1,102 B | verify ok=true files=720 chunks=1 | byte-exact
result:         B3 PASS on the pinned corpus: 67,474 B <= 70,240 B, margin 2,766 B; the win is the MAN2 no-index solid manifest, not a payload-codec change
```

```text
B4 docs/markdown/JSON corpus
[██████████] PASS / COMPLETE ARCHIVE BEATS TAR.XZ -9E
source:             benchmarks/corpora/PINNED.json + benchmarks/b3-solid-gap-verdict.md + benchmarks/b3-manifest-slim-verdict.md
corpus:             3,233,189 B | 89 files | pinned sha 64d077f5b114782a674a448ce3bfff7e35fa29ef0a263a3f75c69dda628dde3c
tar.xz -9:           13,868 B | pinned baseline
tar.xz -9e:          13,572 B | pinned pass bar
tar.zstd -19:        19,191 B | pinned baseline
legacy HALO:         18,397 B | payload 12,928 B | encoded metadata 5,389 B | header+footer 80 B
MAN2 HALO (old):     14,337 B | payload 12,928 B | metadata 1,067 B | historical
slim-v3 HALO:        12,736 B | slim-v3 metadata + xz -2 solid band | verify ok=true files=89 chunks=1 | byte-exact unpack diff clean
result:              B4 PASS on the pinned corpus: 12,736 B <= 13,572 B tar.xz -9e bar, margin 836 B; also beats tar.xz -9 (13,868 B) and 7z -mx=9 (14,060 B); reconciled run 2026-07-09 on HEAD
```

```text
B5 search without extraction
[██████████] PASS: SEEKABLE INDEX MEETS BYTE-MOAT TARGET
source:         archive/markdown/benchmarks/benchmark-status.md + benchmarks/query-byte-moat.md
small moat:     344,367 B indexed archive | `halo archive --no-hrr` reads 7,605 B = 2.2084%; with HRR reads 126,957 B = 36.8668% (not byte-moat mode)
big moat:       2,929,024 B indexed archive | `halo archive --no-hrr` reads 24,525 B = 0.8373% (target <1% met)
selective term: `nonce --no-hrr` reads 24,083 B = 0.8222%; absent-term floor reads 23,423 B = 0.7997%; footer/tail now 10,121 B
regression:     search-demo `model hash mismatch --limit 2` returns 2 paths without extraction; full table in benchmarks/query-byte-moat.md
```

```text
B6 slow-link wall-clock
[██████████] PASS / CPU FLIPPED
source:                   build/b6-wallclock acceptance run on Xeon W-2223, 2026-07-09
profile before:           4 xz encodes + 178 xz decodes per verify+unpack; repeated solid decode dominated the old 6.287s/6.153s/6.137s totals
fix:                      decode solid chunk once per archive op; defer per-file codecs for whole-solid packs; whole-solid tries xz directly; adaptive solid xz uses -2 for 64KiB..4MiB groups, -9e outside that band
docs solid @10Mbps:       tar.xz -9 0.332s | tar.xz -9e 0.796s | halo solid 0.319s | halo wins
docs solid @50Mbps:       tar.xz -9 0.323s | tar.xz -9e 0.787s | halo solid 0.311s | halo wins
docs solid @100Mbps:      tar.xz -9 0.322s | tar.xz -9e 0.786s | halo solid 0.310s | halo wins
result:                   HALO B4 no-index 12,736 B; pack 0.202s, unpack 0.106s, verify ok=true, unpack diff byte-exact
```

```text
B7 model/dataset archive
[████████░░] PASS / MODEST SIZE WIN
source:                   archive/markdown/benchmarks/benchmark-status.md + archive/markdown/benchmarks/dataset-profile-verdict.md
model weights:             GGUF .halo beats best installed classical on SmolLM2-135M by 2,353,428 B and Qwen3.5 Q1_0 by 60,869,042 B
real LoRA corpus:          8/8 public safetensors adapters beat best installed classical baseline; verify OK + unpack byte-compare OK
focused recheck:           2026-07-07 halo_bench_weight on whisper-tiny-LoRA-1110: .halo 252,992 B vs best classical 274,422 B (7z), byte-exact verify OK
dataset profile:           Braindrop MEG metadata raw 17,493,863 B | tar.zstd 692,199 B | tar.xz 779,320 B | halo 549,236 B | verify/unpack/query OK
dataset details:           csv-column/xz + HIDX2 9,893 B after numeric/ID-heavy pruning; query `asistencia direccion` returns 3 hits without extraction
remaining blocker:         dataset size leadership is proven on this corpus, but it is only 1.26x smaller than tar.zstd; optimizer-state leadership and broader corpus-scale neural runs remain pending
```

```text
B8 corruption recovery
[██████████] PASS
source:         archive/markdown/benchmarks/benchmark-status.md + archive/markdown/benchmarks/recovery-verdict.md
pack:           files=3 chunks=3
verify damaged: ok=false | localized chunk payload hash mismatch
recover/repair: recovered_chunks=1 unresolved_groups=0 verify.ok=true
unpack+diff:    exact
classical:      damaged tar.xz failed with corrupt data
cli:            pack --parity emits archive recovery parity; repair is a recover alias
```

```text
B9 honesty contract
[██████████] PASS
source:         archive/markdown/benchmarks/benchmark-status.md + archive/markdown/benchmarks/honesty-contract-verdict.md
verify:         ok=true files=3 chunks=3
contract:       text=exact metadata=preserved binary=exact receipt=sha256-merkle-l4-exact
cli:            contract surfaces the exactness receipt; inspect --contract is a compatibility shim
```

```text
B10 one-file neural marketing demo
[██████████] PASS / REAL LLM-AC-DET ARCHIVE CROSSES 2X
source:           benchmarks/b10-neural-verdict.md + benchmarks/corpora/PINNED.json
corpus:           enwik8_100k | 100,000 B | sha256 581bee9758c531de3795885a1adb331b9c51bfdeefd9a63407815479e22a9072
baselines:        xz -9 33,000 B | xz -9e 33,016 B | zstd -19 33,744 B | 7z -mx=9 33,096 B
llm-ac-det .halo: 16,463 B archive | 15,323 B stored HLN6 blob | det_spec_version 2 | native-hln6-det
ratio:            2.0055x smaller than xz -9e raw stream (33,016 / 16,463); PASS bar was <=16,508 B
timing:           pack 772.29s wall, 25,902 tokens = 33.54 tok/s | unpack 2663.66s wall = 9.72 tok/s | HDET1_THREADS=4
proof:            unpack sha256 matches input; cmp byte-exact; archive sha256 f7c7ef0bfda430e702fdbe984a5696e9c3748cd38b93c69318b5056aab6b2d43
stretch:          enwik8_1mb not run; faster VNNI kernel had not landed in build/cmake-native before this evidence run
result:           final 2x neural archive headline is now evidence-backed on a pinned high-entropy text file; it is a narrow 45 B archive-level win, so do not round the ratio below the measured 2.0055x
```

## Additional capability line

```text
HSY1 archive sync
[██████████] PASS / NEW CROSS-ARCHIVE SYNC CAPABILITY
source:         benchmarks/hsy1-sync-verdict.md
corpus:         pinned B3 old tree v00..v13 to new tree v00..v14 | 672 files -> 720 files
whole transfer: 1,467,689 B new.halo
summary:        28,258 B
patch:          227,036 B
sync total:     255,294 B = 17.39% of whole transfer | PASS under 25% target
rsync baseline: 109,120 B actual wire bytes | smaller than HSY1 on this file-tree delta
result:         archive-level sync works and reconstructs byte-exactly, but rsync remains smaller for this specific tree update
```

## Current highest-leverage blockers

```text
[██████████] 1. CLOSED 2026-07-09: B10 final neural headline crossed the real-archive 2x bar on pinned enwik8_100k: llm-ac-det .halo 16,463 B vs xz -9e 33,016 B, byte-exact, 2.0055x smaller.
[████░░░░░░] 1b. Remaining scale blocker: enwik8_1mb / 3.2 MB corpus-scale llm-ac-det still needs faster HDET1 kernels; this proof ran at 33.54 tok/s pack and 9.72 tok/s unpack on enwik8_100k with HDET1_THREADS=4.
[██████████] 2. B6 wall-clock now beats tar.xz -9 and -9e at 10/50/100 Mbps on the pinned B4 docs corpus while keeping byte-exact verify/unpack.
[████████░░] 3. B2 bounded llm-ac preflight beats tar.xz cleanly, but full source-tree B2 remains pending.
[███████░░░] 4. HSY1 archive sync passes the <25% target at 255,294 B, but rsync is still smaller at 109,120 B.
```

## Falsified hypothesis

```text
HDD1 donor-delta for B3
[██████░░░░] FAIL / MECHANISM FOUND
source:       benchmarks/hdd1-b3-verdict.md
best HALO:    101,911 B default solid archive vs 70,240 B pinned tar.xz -9e
best delta:   177,336 B at --delta --delta-tau 0.90
oracle bound: 151,409 B = 114,622 B zstd patches + 36,787 B no-delta HALO header/metadata/footer
mechanism:    on multi-version corpora, one solid xz window beats single-donor per-file delta plus manifest overhead; routing quality alone would not flip B3
```

## Qwen container smoke

```text
source:         archive/markdown/benchmarks/benchmark-status.md
[██████████] pack --codec llm-ac --model Qwen/Qwen2.5-0.5B --device cuda
tiny smoke:      input 66 B | archive 4,443 B | stored payload 94 B | verify/unpack OK
v1.md pre-fix:   raw 14,013 B | archive 11,927 B | payload 1,025 B | verify/unpack OK
v1.md post-fix:  raw 14,013 B | archive 4,606 B  | payload 1,025 B | verify/unpack OK
metadata fix:    trailing metadata now zlib-coded with legacy raw-JSON read support
model pin:       Qwen/Qwen2.5-0.5B / cuda
verdict:         plumbing pass; v1 container smaller than raw; bounded SmolLM2 repo-text preflight is byte-exact and 4,104 B .halo vs 5,524 B tar.xz with clean exit, but full B2 remains pending
```
