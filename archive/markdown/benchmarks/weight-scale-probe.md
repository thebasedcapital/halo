# HALO GGUF Weight Scale Probe

Date: 2026-07-06

```text
[██████░░░░] larger GGUF scale probe
models:       1
modes:        quant-split, quant-possplit
baseline:     zstd -19 original file
verify:       exact HALO frame decode checked for each HALO row
```

| model | method | bytes | ratio | seconds | verify | streams | manifest |
|---|---|---:|---:|---:|:---:|---:|---:|
| `Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf` | `zstd -19 original` | 1,940,474,280 | 1.013x | 544.424 | OK |  |  |
| `Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf` | `gguf-quant-split+zstd` | 1,891,361,015 | 1.039x | 585.946 | OK | 13 | 102,726 |
| `Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf` | `gguf-quant-possplit+zstd` | 1,879,629,753 | 1.046x | 588.019 | OK | 235 | 363,988 |

## Readout

This is a scale probe, not the full world-best claim suite. It intentionally
uses the strongest fast baseline from the small-model run (`zstd -19`) and
selected HALO GGUF frame modes. Full claims still need the complete baseline
matrix (`zip`, `7z`, `rar`, `xz`, `zstd`, `gzip`, `bzip2`), safetensors, and
full `.halo` container accounting.
