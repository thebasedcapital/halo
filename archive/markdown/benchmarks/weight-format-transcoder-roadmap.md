# HALO AI Weight Format Roadmap

Date: 2026-07-06

```text
[████████░░] GGUF tensor-aware compression measured against zip/7z/rar/xz/zstd/gzip/bzip2
[██████░░░░] GGUF quant-block split: exact and currently best on small local model
[████████░░] quant-split stream losses mapped
[███████░░░] quant-position split: exact and current local best
[████████░░] selective split ablation: code-only split loses to all-component split
[███████░░░] Qwen Q1_0 1.96 GB scale probe: exact win over zstd -19
[██░░░░░░░░] whole-file byte-plane transform: tiny win only, not enough
[░░░░░░░░░░] safetensors codec: not implemented yet
[░░░░░░░░░░] headline claim "best way to compress AI weights": not proven
```

## Claim Bar

HALO should only claim "best way to compress AI weights" after exact `.halo`
archives beat the best installed daily-use baselines on real model corpora:

| baseline family | examples |
|---|---|
| everyday archives | `zip -9`, `7z -mx=9 solid`, `rar -m5` |
| stream compressors | `zstd -19`, `xz -9e`, `gzip -9`, `bzip2 -9` |
| model containers | raw GGUF, raw safetensors |
| non-exact transforms | quantization/requantization must be reported separately, never as byte-exact compression |

## Current Evidence

Source: `benchmarks/weight-math-experiments.md`

| model | raw | best classical | best observed | result |
|---|---:|---:|---:|---|
| `SmolLM2-135M-Instruct-Q4_K_M.gguf` | 105,454,432 B | `zstd -19` 101,902,308 B | `gguf-quant-possplit+zstd` 99,554,828 B | 2,347,480 B / 1.0236x smaller than best classical |

The exact tensor-aware GGUF route is now a real measured win on the first local
model. It is still not enough for the world-best claim: the benchmark covers one
small Q4_K_M model, not a corpus, and the result is an experiment frame rather
than a full `.halo` archive with production metadata/index accounting.

Stream analysis source: `benchmarks/weight-stream-analysis.md`

| largest remaining stream | raw | xz -9e | readout |
|---|---:|---:|---|
| `tensor/q5_0/qs` | 39,038,976 B | 39,036,532 B | generic tools see near-random packed codes |
| `tensor/q8_0/qs` | 29,859,840 B | 28,240,196 B | some compressible structure remains |
| `tensor/q5_0/qh` | 9,759,744 B | 9,760,288 B | high-bit stream is currently a hard target |
| `tensor/q4_K/qs` | 7,077,888 B | 6,914,376 B | small but real structure remains |

Ablation source: `benchmarks/weight-ablation.md`

| route | bytes | streams | manifest | readout |
|---|---:|---:|---:|---|
| `gguf-quant-possplit+zstd` | 99,554,828 B | 417 | 608,773 B | best current exact route |
| `gguf-quant-codepos+xz` | 99,853,300 B | 385 | 567,030 B | fewer streams, but 298,472 B larger |
| `gguf-quant-split+xz` | 100,016,836 B | 19 | 70,205 B | lower overhead, but 462,008 B larger |

Scale probe source: `benchmarks/weight-scale-probe.md`

| model | raw | best baseline in probe | best HALO in probe | result |
|---|---:|---:|---:|---|
| Qwen Q1_0 GGUF | 1,965,516,800 B | `zstd -19` 1,940,474,280 B | `gguf-quant-possplit+zstd` 1,879,629,753 B | 60,844,527 B / 1.0324x smaller than zstd |

## Tensor-Aware Route

```text
[done] parse exact GGUF -> split tensors/quant blocks -> rebuild -> cmp
[next] native entropy/bitplane streams -> safetensors -> larger corpus -> .halo container
```

Implementation order:

| order | route | exact payload idea | why it can beat generic tools |
|---:|---|---|---|
| 1 | GGUF parser | header/KV/tensor directory + tensor bytes as separate streams | done in `native/halo_gguf_weight_codec.cpp` and native weight benchmarks |
| 2 | block-quant split | split Q4/Q5/Q8 blocks into scale/min/code streams | done; first real win |
| 3 | quant-position split | split each quant component by byte position inside its block | done; current local best route |
| 4 | native bitplane/entropy streams | packed bitplanes and rANS per quant component | target `q5_0/qs`, `q5_0/qh`, `q8_0/qs`, `q4_K/qs` first |
| 5 | dtype byte planes | per-tensor byte-plane coding for F16/BF16/F32/I8 | partial exact frame support exists |
| 6 | tensor grouping | group tensors by dtype, shape role, and layer index | repeated layer structure gives cross-tensor context |
| 7 | safetensors parser | JSON header + tensor payload streams | common modern weight container |
| 8 | LoRA/delta weights | route small adapters with base-model-aware optional mode | adapters are sparse/repeated and often compress better |

## Product Rule

Do not present quantization as compression unless the mode is explicitly lossy.
The byte-exact HALO claim requires:

- original model bytes reconstruct with `cmp`;
- archive includes model metadata/index overhead;
- benchmark includes at least GGUF and safetensors;
- table reports `zip`, `7z`, `rar`, `xz`, `zstd`, `gzip`, and `bzip2`;
- decode path works without needing the original raw model file.
