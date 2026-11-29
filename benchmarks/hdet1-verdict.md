# HDET1 verdict

Status: **PASS — HDET1 Level 1 standalone zero-float DetSession cutover on available host cells** (2026-07-09)

Scope note: this verdict grades the HDET1 Level 1 DetSession backend swap on the available local cells. `DetSession` now uses the standalone integer transformer and standalone GGUF BPE for HLN6 v2. Cross-hardware proof remains Step 7; clang and aarch64 were unavailable on this host and are reported below, not silently counted.

Gate B prerequisite: PASS — `hdet1_standalone_ref --steps 64` reported `184/192` top-1 agreement = `95.833%` (target >= 95%) on the Q8_0 pin.

Gate C on G2: PASS — `halo_det_roundtrip --golden=check` on `tests/hdet1-golden/g2-block.txt`, block 1024, emitted HLN6 v2 `467` B / `4096` B = `0.114013671875` (11.40%), blob sha256 `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7`, roundtrip byte-exact and golden check true. Delta vs Level 0's 468 B is `-1` B (`-0.21%`).

V1 back-compat gate: PASS — preserved v1 G2 blob `33c27ea127fbf6e7c42858ad037815c854e35ec26be1693f0e07cf479231a913` decoded byte-exact to `tests/hdet1-golden/g2-block.txt` (`4096` B, `1876` tokens) with the Level 0 Q4_K_M pin.

## Pinned inputs

| input | path/source | bytes | sha256 / pin |
|---|---|---:|---|
| model | `/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf` | — | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| B2 three-file slice | `build/b2-qwen-preflight-corpus` | 14,231 | canonical tar `d75753c88273aaa02185e19c028c5c047d990e7253a42c6554ef0da3cc6bacbf` |
| enwik8 20 KiB | `benchmarks/enwik8_100k` offset `0..20480`; materialized `build/hdet1-matrix/enwik8_20k_0_20480.bin` | 20,480 | `3b782879dbc3379119e920d6d790257227aacffee979adca9e8d48112929675a` |

## Toolchains

- x86-64 gcc: available — g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- x86-64 clang: **not available** (`clang++` not found).
- aarch64: **not available** (`aarch64-linux-gnu-g++` and `qemu-aarch64` not found).

## Compiler matrix

| compiler | flags | G1 hash | G2 hash | G3 hash | expected/golden check | match? |
|---|---|---|---|---|---|---|
| gcc | `-O0` | `f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc` | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` | `da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde` | G1 expected=True, G2 golden=True, G3 roundtrip=True | PASS |
| gcc | `-O2` | `f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc` | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` | `da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde` | G1 expected=True, G2 golden=True, G3 roundtrip=True | PASS |
| gcc | `-O3 -ffast-math` | `f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc` | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` | `da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde` | G1 expected=True, G2 golden=True, G3 roundtrip=True | PASS |

All available cells match: G1=True, G2=True, G3=True. `-O3 -ffast-math` invariance: True.

## UBSan

PASS in `gcc-O0-ubsan`; hashes matched matrix (`G1 f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc`, `G2 f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7`, `G3 da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde`).

## Float audit

PASS: built-in grep found no `float` or `double` tokens in `native/halo_det_infer.cpp` or `native/halo_det_infer.hpp`. `halo_det_roundtrip` link audit showed no llama/ggml dependency in the decode-critical binary.

## Ratio benchmark

| corpus | raw B | HLN6 B | float HLN5 λ0 B | xz -9e B | portability tax vs float | throughput |
|---|---:|---:|---:|---:|---:|---|
| b2_three_file_slice | 14,231 | 3,249 | 2,516 | 5,480 | +733 B (29.13%) | HLN6 enc 7.19 tok/s, dec 7.20 tok/s; float enc 42.003s, dec 42.038s |
| enwik8_20k | 20,480 | 3,316 | 2,395 | 7,564 | +921 B (38.46%) | HLN6 enc 7.22 tok/s, dec 7.24 tok/s; float enc 47.841s, dec 47.656s |

HLN6 roundtrip was byte-exact on both pinned slices (`roundtrip_ok=true` in `halo_det_roundtrip`). Throughput is reported only, not graded.

## Acceptance against `benchmarks/hdet1-design.md` items 1-3

| item | verdict | evidence |
|---|---|---|
| 1. Golden suite matrix + zero-float audit | PASS | gcc x `-O0`, `-O2`, `-O3 -ffast-math` all matched G1/G2/G3; UBSan pass; fast-math invariant; float audit clean; clang/aarch64 unavailable and reported. |
| 2. HLN6 roundtrip byte-exact on B2 and enwik8 20 KiB | PASS | B2 `roundtrip_ok=true`, HLN6 3,249 B; enwik8 `roundtrip_ok=true`, HLN6 3,316 B. |
| 3. Ratio cost measured vs float HLN5 λ0 | PASS | B2 +733 B (29.13%); enwik8 +921 B (38.46%). |
| v1 archive back-compat | PASS | Preserved HLN6 v1 G2 blob sha `33c27ea1...` decoded byte-exact to the 4096-byte G2 block. |
