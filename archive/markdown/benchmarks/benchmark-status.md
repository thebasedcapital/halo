# HALO Holy-Shit Status

Date: 2026-07-08

## Rollup

```text
Evidence-backed verdicts: [██████████] 10/10
Full passes:              [█████░░░░░] 5/10
Broken today:             [███░░░░░░░] 3/10
Partial / pending:        [██░░░░░░░░] 2/10
Final headline pass:      [░░░░░░░░░░] 0/1
```

## Benchmarks

```text
B1 Qwen codec-axis
[██████░░░░] PARTIAL
v1.md:          14,013 B raw | Qwen 1,025 B | xz 2,528 B | 0.59 b/B | OK | enc 30.4s dec 30.3s
enwik8_100k:   100,000 B raw | Qwen 10,984 B | xz 33,016 B | zstd 33,744 B | 0.8787 b/B | OK | enc 86.1s dec 86.3s
enwik8_100k prefix SmolLM2: 100,000 B raw | HLN3 11,506 B | reset/batch8 12,112 B | 0.9205 b/B | OK | enc 204.7s dec 204.6s
local Qwen3.5 Q1_0 probe: 10,000 B raw | HLN1 8,349 B | xz 3,656 B | zstd 3,669 B | OK | enc 59.9s dec 60.3s
enwik8_1mb batch8 SmolLM2: 1,000,000 B raw | HLN1 123,840 B | xz 290,692 B | zstd 300,067 B | 0.9907 b/B | OK | enc 388.6s dec 387.3s
target miss:   prefix context helps size at 100KB but is much slower and still misses <0.8 b/B; 1MB remains reset/batch evidence only
```

```text
B2 real source-code whole container
[███████░░░] PARTIAL / BOUNDED PREFLIGHT PASS
halo-repo no-llm:        tar.xz 36,864 B | halo 290,603 B | 7.88x larger | verify OK
old Qwen3.5 preflight:   raw 14,231 B | tar.xz 5,524 B | halo 17,505 B | 3.17x larger than tar.xz | valid data but exited 134 after CUDA cleanup
SmolLM2 preflight:        raw 14,231 B | tar.xz 5,524 B | halo HLN3 4,104 B | 1.35x smaller than tar.xz | verify/unpack byte-exact | clean exit
overhead split:          payload 2,609 B | context 0 B by default | metadata+footer 1,431 B | fixed header 64 B | index/parity 0 B
blocker:                 bounded 3-file B2 now passes; full source-tree B2 still needs llm-ac scale and metadata/index accounting before it can be counted as a full benchmark pass
```

```text
B3 versioned repo corpus
[██████████] PASS
corpus:         5,224,797 B | 720 files | 15 synthetic versions
tar.xz -9e:     70,240 B | 74.38x
halo MAN2+HZM3: 66,616 B | 78.43x | payload 65,124 B + MAN2 1,168 B + metadata 244 B + header/footer 80 B | pack 1.44s unpack 0.49s
result:         default no-index HALO is now 3,624 B under the pinned tar.xz -9e bar; verify/unpack byte-exact
```

```text
B4 docs/markdown/JSON corpus
[██████████] PASS / SIZE WIN
corpus:             3,233,189 B | 89 files
tar.xz -9e:         13,572 B | 238.22x
halo MAN2+HZM3:     12,720 B | 254.18x | payload 12,176 B + MAN2 262 B + metadata 202 B + header/footer 80 B | pack 0.74s unpack 0.10s
halo indexed solid: 55,583 B | query OK | HIDX2 9,826 B <= 30% payload cap
result:             default no-index HALO is 852 B smaller than pinned tar.xz -9e with verify/unpack byte-exact; indexed/searchable remains separate B5/B10 scope
```

```text
B5 search without extraction
[██████████] PASS: SEEKABLE INDEX MEETS BYTE-MOAT TARGET
small moat:     344,367 B indexed archive | `halo archive --no-hrr` reads 7,605 B = 2.2084%; with HRR reads 126,957 B = 36.8668% (not byte-moat mode)
big moat:       2,929,024 B indexed archive | `halo archive --no-hrr` reads 24,525 B = 0.8373% (target <1% met)
selective term: `nonce --no-hrr` reads 24,083 B = 0.8222%; absent-term floor reads 23,423 B = 0.7997%; footer/tail now 10,121 B
regression:     search-demo `model hash mismatch --limit 2` returns 2 paths without extraction; full table in benchmarks/query-byte-moat.md
```

```text
B6 slow-link wall-clock
[███░░░░░░░] BROKEN / SIZE FLIPPED, CPU DID NOT
docs solid @10Mbps:       tar.xz 0.672s | halo solid 6.287s | halo loses
docs solid @50Mbps:       tar.xz 0.539s | halo solid 6.153s | halo loses
docs solid @100Mbps:      tar.xz 0.522s | halo solid 6.137s | halo loses
result:                   transfer-only size now narrowly favors halo, but xz-backed solid encode/decode dominates wall-clock
```

```text
B7 model/dataset archive
[████████░░] PASS / MODEST SIZE WIN
model weights:             GGUF .halo beats best installed classical on SmolLM2-135M by 2,353,428 B and Qwen3.5 Q1_0 by 60,869,042 B
real LoRA corpus:          8/8 public safetensors adapters beat best installed classical baseline; verify OK + unpack byte-compare OK
focused recheck:           2026-07-07 halo_bench_weight on whisper-tiny-LoRA-1110: .halo 252,992 B vs best classical 274,422 B (7z), byte-exact verify OK
dataset profile:           Braindrop MEG metadata raw 17,493,863 B | tar.zstd 692,199 B | tar.xz 779,320 B | halo 549,236 B | verify/unpack/query OK
dataset details:           csv-column/xz + HIDX2 9,893 B after numeric/ID-heavy pruning; query `asistencia direccion` returns 3 hits without extraction
remaining blocker:         dataset size leadership is proven on this corpus, but it is only 1.26x smaller than tar.zstd; optimizer-state leadership and the final 2-4x headline remain unproven
```

```text
B8 corruption recovery
[██████████] PASS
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
verify:         ok=true files=3 chunks=3
contract:       text=exact metadata=preserved binary=exact receipt=sha256-merkle-l4-exact
cli:            contract surfaces the exactness receipt; inspect --contract is a compatibility shim
```

```text
B10 one-file marketing demo
[██████░░░░] PARTIAL / NO-INDEX SIZE LINE CROSSED
bounded docs marketing stack:
raw               3,233,189 B
tar.xz -9e            13,572 B
.halo no-index        12,720 B
.halo indexed         55,583 B
result:             no-index HALO now beats pinned tar.xz -9e by 852 B and verifies/unpacks byte-exact; indexed/searchable HALO is still larger, so the one-file marketing/search headline remains partial
```

## Current highest-leverage blockers

```text
[██████████] 1. B4 default no-index MAN2+HZM3 now beats pinned tar.xz -9e by 852 B; indexed/B10 remains the searchable-size blocker.
[██████████] 2. B3 default no-index MAN2+HZM3 now beats pinned tar.xz -9e by 3,624 B.
[██████████] 3. B2 bounded llm-ac preflight beats tar.xz cleanly, but full source-tree B2 remains pending.
[████████░░] 4. B6 wall-clock is being attacked separately; B4's medium-solid xz preset now uses `xz -3` while B3/manifest xz keeps `-9e`.
```

## Qwen container smoke

```text
[██████████] pack --codec llm-ac --model Qwen/Qwen2.5-0.5B --device cuda
tiny smoke:      input 66 B | archive 4,443 B | stored payload 94 B | verify/unpack OK
v1.md pre-fix:   raw 14,013 B | archive 11,927 B | payload 1,025 B | verify/unpack OK
v1.md post-fix:  raw 14,013 B | archive 4,606 B  | payload 1,025 B | verify/unpack OK
metadata fix:    trailing metadata now zlib-coded with legacy raw-JSON read support
model pin:       Qwen/Qwen2.5-0.5B / cuda
verdict:         plumbing pass; v1 container smaller than raw; bounded SmolLM2 repo-text preflight is byte-exact and 4,104 B .halo vs 5,524 B tar.xz with clean exit, but full B2 remains pending
```

## Active side quest

```text
Herdr w1 pane 2: omp glm-5.2 image-file support agent started in pane w1:p5.
```
