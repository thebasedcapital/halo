# HALO GGUF Weight Transform Ablation

Date: 2026-07-06

```text
[████████░░] selective position split ablation
model:          /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf
raw:            105,454,432 B
best observed:  gguf-quant-possplit+zstd at 99,554,828 B
verify:         byte-exact frame decode checked for every row
```

| method | bytes | raw ratio | seconds | verify | streams | manifest |
|---|---:|---:|---:|:---:|---:|---:|
| `gguf-quant-possplit+zstd` | 99,554,828 | 1.059x | 28.998 | OK | 417 | 608,773 |
| `gguf-quant-possplit+xz` | 99,732,420 | 1.057x | 47.224 | OK | 417 | 608,773 |
| `gguf-quant-codepos+xz` | 99,853,300 | 1.056x | 47.593 | OK | 385 | 567,030 |
| `gguf-quant-codepos+zstd` | 99,982,700 | 1.055x | 29.830 | OK | 385 | 567,030 |
| `gguf-quant-split+xz` | 100,016,836 | 1.054x | 46.911 | OK | 19 | 70,205 |
| `gguf-quant-split+zstd` | 100,266,723 | 1.052x | 29.581 | OK | 19 | 70,205 |
| `gguf-type-solid+zstd` | 101,859,690 | 1.035x | 29.094 | OK | 8 | 38,198 |
| `gguf-type-solid+xz` | 102,111,004 | 1.033x | 46.537 | OK | 8 | 38,198 |

## Readout

`quant-codepos` splits only packed quant-code components (`qs`, `ql`, `qh`,
`hmask`) by byte position. `quant-possplit` splits every quant component,
including scales and half-scale fields, so it has a much larger manifest. The
better product route is whichever keeps the size win with fewer streams and less
metadata.
