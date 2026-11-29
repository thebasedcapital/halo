# HALO Native GGUF Weight Container Smoke

Date: 2026-07-06

```text
[█████████░] real .halo GGUF weight path is native-backed
small GGUF:   105,454,432 B raw -> 99,548,880 B .halo
Qwen Q1_0:    1,965,516,800 B raw -> 1,879,605,238 B .halo
exact:        verify OK + unpack cmp OK for both
```

| model | method | bytes | ratio vs raw | seconds | verify | exact | scope |
|---|---|---:|---:|---:|:---:|:---:|---|
| SmolLM2-135M Q4_K_M GGUF | HALO `.halo --codec gguf-weight` | 99,548,880 | 1.059x | 26.92 pack / 2.17 verify / 1.67 unpack | OK | cmp OK | real HALO container, native C++ GGUF transform, libzstd |
| SmolLM2-135M Q4_K_M GGUF | `zstd -19` | 101,902,308 | 1.035x | 29.731 | OK | n/a | original GGUF bytes |
| SmolLM2-135M Q4_K_M GGUF | `xz -9e` | 102,145,668 | 1.032x | 48.131 | OK | n/a | original GGUF bytes |
| SmolLM2-135M Q4_K_M GGUF | `7z -mx=9 solid` | 102,204,278 | 1.032x | 18.116 | OK | n/a | original GGUF bytes |
| SmolLM2-135M Q4_K_M GGUF | `rar -m5` | 102,264,030 | 1.031x | 5.751 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | HALO `.halo --codec gguf-weight` | 1,879,605,238 | 1.046x | 528.61 pack / 31.13 verify / 31.66 unpack | OK | cmp OK | real HALO container, native C++ GGUF transform, libzstd |
| Qwen3.5-9B Q1_0 GGUF | `zstd -19` | 1,940,474,280 | 1.013x | 544.424 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `gzip -9` | 1,942,541,748 | 1.012x | 66.97 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `zip -9` | 1,942,541,945 | 1.012x | 63.45 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `rar -m5` | 1,947,201,497 | 1.009x | 129.83 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `xz -9e` | 1,953,314,824 | 1.006x | 1035.83 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `7z -mx=9 solid` | 1,953,401,294 | 1.006x | 152.42 | OK | n/a | original GGUF bytes |
| Qwen3.5-9B Q1_0 GGUF | `bzip2 -9` | 1,962,367,003 | 1.002x | 194.61 | OK | n/a | original GGUF bytes |

## Wins

| model | best compared classic | HALO win |
|---|---:|---:|
| SmolLM2-135M Q4_K_M GGUF | `zstd -19` at 101,902,308 B | 2,353,428 B / 1.0236x smaller |
| Qwen3.5-9B Q1_0 GGUF | `zstd -19` at 1,940,474,280 B | 60,869,042 B / 1.0324x smaller |

## Commands

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic \
  native/halo_gguf_weight_codec.cpp -lzstd \
  -o build/halo_gguf_weight_codec

build/cmake-native/halo_cli pack \
  /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  build/weight-libzstd-smoke/smollm2.halo \
  --codec gguf-weight

build/cmake-native/halo_cli verify build/weight-libzstd-smoke/smollm2.halo

build/cmake-native/halo_cli unpack \
  build/weight-libzstd-smoke/smollm2.halo \
  build/weight-libzstd-smoke/out \
  --overwrite

cmp \
  /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  build/weight-libzstd-smoke/out/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

## Readout

This proves one real `.halo` container win on a GGUF weight file against the
best installed classical compressor from the current small-model matrix, plus
one larger 1.96 GB real `.halo` container win against a full daily-use baseline
matrix (`zstd`, `gzip`, `zip`, `rar`, `xz`, `7z`, `bzip2`). It is not yet the
full world-best claim: the remaining gates are a broader model matrix,
safetensors/LoRA coverage, and faster streaming native pack/unpack that avoids
full-frame RAM materialization.
