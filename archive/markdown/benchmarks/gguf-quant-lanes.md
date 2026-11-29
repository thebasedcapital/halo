# HALO GGUF Quant-Lane Experiment

Date: 2026-07-06

```text
[███████░░░] GGUF quant lanes extracted and reversible transforms tested
model:              /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf
raw:                105,454,432 B
tensors:            272 tensors / {'f32': 61, 'q4_K': 16, 'q5_0': 166, 'q6_K': 14, 'q8_0': 15}
best observed:      quant-lanes-raw+zstd at 99,554,401 B
best quant-lane:    quant-lanes-raw+zstd at 99,554,401 B
verify:             byte-exact full GGUF reconstruction checked for every quant-lane row
```

| method | bytes | raw ratio | seconds | verify | streams | lanes | manifest |
|---|---:|---:|---:|:---:|---:|---:|---:|
| `quant-lanes-raw+zstd` | 99,554,401 | 1.059x | 30.453 | OK | 414 | 9,406 | 1,597,964 |
| `original+zstd` | 101,902,308 | 1.035x | 31.533 | OK |  |  |  |

## Readout

Best quant-lane row beats best original-byte compressor by 2,347,907 B.

This is a benchmark-only lane frame. It reuses the existing GGUF parser, splits
quant blocks into component byte lanes, applies reversible raw/delta/XOR/bitplane
families, then compresses the exact frame with available classical backends.
No product codec behavior is changed.

## Next Experiment

Move the best lane family into a native streaming prototype only if it beats
`quant-possplit+zstd` after manifest and container overhead. Otherwise target
the largest high-entropy streams (`q5_0/qs`, `q8_0/qs`, `q4_K/qs`, `q6_K/ql/qh`)
with a real entropy coder over lane predictors instead of standalone zstd/xz.
