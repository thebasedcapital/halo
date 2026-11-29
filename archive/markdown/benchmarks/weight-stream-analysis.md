# HALO GGUF Weight Stream Analysis

Date: 2026-07-06

```text
[████████░░] quant-split stream losses mapped
model:              /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf
mode:               GGUF quant-split frame
streams:            19
raw stream sum:     105,454,432 B
zstd stream sum:    100,288,248 B
xz stream sum:      100,005,432 B
```

## Largest Streams By `xz -9e` Size

| stream | raw | xz -9e | byte entropy | entropy floor | xz gap | bit density |
|---|---:|---:|---:|---:|---:|---:|
| `tensor/q5_0/qs` | 39,038,976 | 39,036,532 | 7.973 b/B | 38,908,282 | 1.003x | 0.487 |
| `tensor/q8_0/qs` | 29,859,840 | 28,240,196 | 7.473 b/B | 27,893,874 | 1.012x | 0.497 |
| `tensor/q5_0/qh` | 9,759,744 | 9,760,288 | 7.994 b/B | 9,752,346 | 1.001x | 0.516 |
| `tensor/q4_K/qs` | 7,077,888 | 6,914,376 | 7.716 b/B | 6,826,743 | 1.013x | 0.495 |
| `tensor/q6_K/ql` | 6,193,152 | 6,193,520 | 7.967 b/B | 6,167,623 | 1.004x | 0.476 |
| `tensor/q5_0/d` | 4,879,872 | 3,850,784 | 6.759 b/B | 4,122,846 | 0.934x | 0.459 |
| `tensor/q6_K/qh` | 3,096,576 | 2,950,176 | 7.510 b/B | 2,906,886 | 1.015x | 0.476 |
| `tensor/q8_0/d` | 1,866,240 | 1,061,324 | 5.977 b/B | 1,394,345 | 0.761x | 0.433 |
| `tensor/q6_K/scales` | 774,144 | 708,332 | 7.259 b/B | 702,456 | 1.008x | 0.478 |
| `tensor/q4_K/scales` | 663,552 | 601,288 | 7.195 b/B | 596,816 | 1.007x | 0.626 |

## Readout

The largest remaining payload is quant code data, not metadata. Next native work
should target `q5_0/qs`, `q8_0/qs`, `q4_K/qs`, and `q6_K/ql/qh` with packed
bitplane or rANS streams. Per-stream standalone compression is diagnostic only;
the headline benchmark remains `benchmarks/weight-math-experiments.md`.
