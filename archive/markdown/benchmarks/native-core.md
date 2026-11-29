# Native HALO L1 Core

This is the first no-Python hot-path cut: `native/halo_l1_core.cpp`.

It currently implements:

- deterministic HALO frequency quantization (`TOT = 1 << 22`)
- native rANS encoder/decoder matching the Python reference interval math
- self-test over changing probability tables
- fixed-table rANS throughput bench for GPT/Qwen-like vocab sizes

Build without Python:

```bash
mkdir -p build
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic native/halo_l1_core.cpp -o build/halo_l1_core
```

## Verification

```bash
./build/halo_l1_core --self-test
```

Observed:

```text
self-test ok: 4096 symbols, 4728 encoded bytes
```

## Fixed-table rANS throughput

These benches isolate the entropy-coder hot loop. They do **not** include model inference or per-step softmax/quantization.

### GPT-2-like vocab

Command:

```bash
./build/halo_l1_core --bench-fixed 1000000 50257
```

Observed:

```text
fixed_table steps=1000000 vocab=50257 payload_bytes=2095873
setup_s=0.010281 encode_s=0.018855 encode_Msym_s=53.037545
 decode_s=0.085951 decode_Msym_s=11.634514
```

### Qwen-like vocab

Command:

```bash
./build/halo_l1_core --bench-fixed 1000000 151936
```

Observed:

```text
fixed_table steps=1000000 vocab=151936 payload_bytes=2282669
setup_s=0.020899 encode_s=0.027661 encode_Msym_s=36.152149
 decode_s=0.098738 decode_Msym_s=10.127847
```

## Takeaway

The Python prototype was spending seconds to minutes around token loops. Native rANS itself is not the blocker:

| vocab | encode throughput | decode throughput |
|---:|---:|---:|
| 50,257 | 53.0 Msym/s | 11.6 Msym/s |
| 151,936 | 36.2 Msym/s | 10.1 Msym/s |

The next no-Python work is not more benchmarking. It is wiring native core to a native model runtime so logits never round-trip through Python/numpy.
