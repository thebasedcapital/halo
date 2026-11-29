# HALO AI Weight Compression Experiments

Date: 2026-07-06

```text
[███████░░░] exact GGUF tensor-aware lane benchmarked
model:              /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf
raw:                105,454,432 B
tensors:            272 tensors / {'f32': 61, 'q4_K': 16, 'q5_0': 166, 'q6_K': 14, 'q8_0': 15}
best classical:     zstd -19 at 101,902,308 B
best observed:      gguf-quant-possplit+zstd at 99,554,828 B
win/loss vs best classical: 1.0236x
verify:             byte-exact reconstruction checked for HALO transforms
```

## Results

| method | bytes | ratio | seconds | verify | scope |
|---|---:|---:|---:|:---:|---|
| gguf-quant-possplit+zstd | 99,554,828 | 1.059x | 29.569 | OK | GGUF tensor-aware frame |
| gguf-quant-possplit+xz | 99,732,420 | 1.057x | 48.064 | OK | GGUF tensor-aware frame |
| gguf-quant-split+xz | 100,016,836 | 1.054x | 48.218 | OK | GGUF tensor-aware frame |
| gguf-quant-split+zstd | 100,266,723 | 1.052x | 30.131 | OK | GGUF tensor-aware frame |
| gguf-type-solid+zstd | 101,859,690 | 1.035x | 29.492 | OK | GGUF tensor-aware frame |
| byteplane2+zstd | 101,887,565 | 1.035x | 29.317 | OK | reversible byte-plane payload + 16B header |
| zstd -19 | 101,902,308 | 1.035x | 29.731 | OK | original bytes |
| gzip -9 | 101,982,881 | 1.034x | 3.962 | OK | original bytes |
| gguf-type-solid+xz | 102,111,004 | 1.033x | 48.208 | OK | GGUF tensor-aware frame |
| byteplane4+zstd | 102,112,620 | 1.033x | 29.097 | OK | reversible byte-plane payload + 16B header |
| zip -9 | 102,113,479 | 1.033x | 2.950 | OK | original bytes |
| xz -9e | 102,145,668 | 1.032x | 48.131 | OK | original bytes |
| 7z -mx=9 solid | 102,204,278 | 1.032x | 18.116 | OK | original bytes |
| rar -m5 | 102,264,030 | 1.031x | 5.751 | OK | original bytes |
| byteplane2+xz | 102,270,784 | 1.031x | 48.196 | OK | reversible byte-plane payload + 16B header |
| byteplane8+zstd | 102,352,114 | 1.030x | 28.887 | OK | reversible byte-plane payload + 16B header |
| byteplane4+xz | 102,424,876 | 1.030x | 47.564 | OK | reversible byte-plane payload + 16B header |
| byteplane16+zstd | 102,545,980 | 1.028x | 29.275 | OK | reversible byte-plane payload + 16B header |
| byteplane8+xz | 102,560,276 | 1.028x | 47.880 | OK | reversible byte-plane payload + 16B header |
| byteplane16+xz | 102,757,032 | 1.026x | 48.104 | OK | reversible byte-plane payload + 16B header |
| bzip2 -9 | 103,450,204 | 1.019x | 10.533 | OK | original bytes |
| raw GGUF | 105,454,432 | 1.000x | 0.000 | OK | original bytes |

## Verdict

This does not yet prove the headline claim "best way to compress AI weights."
It establishes the baseline and now includes exact GGUF tensor-aware frames
against installed daily-use tools (`zip`, `7z`, `rar`, `xz`, `zstd`, `gzip`,
`bzip2`).

The next winning route needs stronger modeling inside each tensor stream:

- entropy-code quant component streams instead of only preconditioning them for
  generic compressors;
- model per-layer repeated tensor structure;
- add safetensors and LoRA adapter corpora;
- preserve byte-exact model file reconstruction, including headers, padding,
  tensor ordering, and trailing bytes.
