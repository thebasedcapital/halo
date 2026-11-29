# Native Model Runtime Benchmark

No Python. Runtime: `/home/admin/tools/llama.cpp-cuda-build/bin/llama-batched-bench` against local GGUF models.

Purpose: establish the no-Python model throughput side of the HALO L1 path before wiring logits into native quantization + rANS.

## SmolLM2-135M Q4_K_M

Command:

```bash
/home/admin/tools/llama.cpp-cuda-build/bin/llama-batched-bench \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -ngl 99 -c 8192 -b 512 -ub 128 \
  -npp 128 -ntg 128 -npl 1,8,32 --output-format md
```

Observed:

| PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 1 | 256 | 0.018 | 7009.47 | 0.260 | 491.37 | 0.279 | 918.37 |
| 128 | 128 | 8 | 2048 | 0.084 | 12141.48 | 0.512 | 1998.84 | 0.597 | 3432.57 |
| 128 | 128 | 32 | 8192 | 0.328 | 12490.66 | 0.849 | 4822.35 | 1.177 | 6958.27 |

## Qwen 9B Q4_K_M

Command:

```bash
/home/admin/tools/llama.cpp-cuda-build/bin/llama-batched-bench \
  -m /home/admin/models/qwen-heretic/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q4_K_M.gguf \
  -ngl 99 -c 4096 -b 512 -ub 128 -ctk q4_0 -ctv q4_0 \
  -npp 128 -ntg 128 -npl 1,4,8 --output-format md
```

Observed:

| PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 1 | 256 | 0.117 | 1095.17 | 2.449 | 52.26 | 2.566 | 99.76 |
| 128 | 128 | 4 | 1024 | 0.475 | 1078.61 | 5.236 | 97.79 | 5.711 | 179.32 |
| 128 | 128 | 8 | 2048 | 0.942 | 1087.21 | 9.574 | 106.96 | 10.516 | 194.76 |

## Interpretation

Native model runtime is viable on the RTX 4000:

- Small GGUF: thousands of tokens/sec in batched mode.
- Local 9B Q4 model: ~100 tok/s single-stream decode, ~195 aggregate tok/s at B=8.
- Native rANS from `benchmarks/native-core.md` is faster than model inference by orders of magnitude.

Therefore the next bottleneck is the missing bridge:

```text
llama.cpp logits -> fixed-point HALO quantizer -> native rANS
```

Not Python. Not rANS.
