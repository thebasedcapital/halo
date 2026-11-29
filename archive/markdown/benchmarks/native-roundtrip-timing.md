# Native HALO Roundtrip + Timing Benchmark

Objective: prove native HALO payload can decompress back to the exact original bytes and measure speed against classical formats.

No Python was used for the codec path or measurements.

Native codec binary:

```text
build/halo_llama_roundtrip
```

Build command:

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic native/halo_llama_roundtrip.cpp \
  -I/home/admin/tools/llama.cpp-cuda-src/include \
  -I/home/admin/tools/llama.cpp-cuda-src/ggml/include \
  -L/home/admin/tools/llama.cpp-cuda-build/bin \
  -Wl,-rpath,/home/admin/tools/llama.cpp-cuda-build/bin \
  -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
  -fopenmp -ldl -pthread \
  -o build/halo_llama_roundtrip
```

Model:

```text
/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

Test corpus:

```text
benchmarks/enwik8_100k
raw size: 100,000 B
```

---

## Native HALO encode

Command:

```bash
./build/halo_llama_roundtrip encode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i benchmarks/enwik8_100k \
  -o build/enwik8_100k.hln \
  -ngl 99 --ctx 1025
```

Observed:

```text
encoded raw=100000 tokens=25902 payload=12107 archive=12135 seconds=211.953 tok_s=122.206
```

---

## Native HALO decode

Command:

```bash
./build/halo_llama_roundtrip decode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i build/enwik8_100k.hln \
  -o build/enwik8_100k.decoded \
  -ngl 99 --ctx 1025
```

Observed:

```text
decoded raw=100000 tokens=25902 seconds=212.593 tok_s=121.838
```

Verification:

```bash
cmp benchmarks/enwik8_100k build/enwik8_100k.decoded
wc -c build/enwik8_100k.hln build/enwik8_100k.decoded
```

Observed:

```text
 12135 build/enwik8_100k.hln
100000 build/enwik8_100k.decoded
112135 total
```

`cmp` passed with no output. The decoded data is byte-identical and exactly 100,000 B.

---

## Classical timing baselines

All classical outputs were also verified with `cmp` after decompression.

### gzip -9

```bash
/usr/bin/time -f 'gzip_compress_seconds=%e' gzip -9 -c benchmarks/enwik8_100k > build/enwik8_100k.gz
/usr/bin/time -f 'gzip_decompress_seconds=%e' gzip -d -c build/enwik8_100k.gz > build/enwik8_100k.gunzip
cmp benchmarks/enwik8_100k build/enwik8_100k.gunzip
wc -c build/enwik8_100k.gz
```

Observed:

```text
gzip_compress_seconds=0.00
gzip_decompress_seconds=0.00
36074 build/enwik8_100k.gz
```

### bzip2 -9

```text
bzip2_compress_seconds=0.01
bzip2_decompress_seconds=0.00
31372 build/enwik8_100k.bz2
```

### zstd -19

```text
zstd19_compress_seconds=0.06
zstd19_decompress_seconds=0.00
33744 build/enwik8_100k.zst
```

### zstd --ultra -22

```text
zstd22_compress_seconds=0.04
zstd22_decompress_seconds=0.00
33744 build/enwik8_100k.zst22
```

### xz -9e

```text
xz9e_compress_seconds=0.05
xz9e_decompress_seconds=0.00
33016 build/enwik8_100k.xz
```

---

## Comparison table

| method | archive B | ratio | compress s | decompress s | cmp verified |
|---|---:|---:|---:|---:|:---:|
| gzip -9 | 36,074 | 2.77x | 0.00 | 0.00 | yes |
| bzip2 -9 | 31,372 | 3.19x | 0.01 | 0.00 | yes |
| zstd -19 | 33,744 | 2.96x | 0.06 | 0.00 | yes |
| zstd --ultra -22 | 33,744 | 2.96x | 0.04 | 0.00 | yes |
| xz -9e | 33,016 | 3.03x | 0.05 | 0.00 | yes |
| native HALO HLN1 + SmolLM2 | **12,135** | **8.24x** | **211.953** | **212.593** | **yes** |
| native HALO HLN3 prefix + SmolLM2 | **11,506** | **8.69x** | **204.71** | **204.58** | **yes** |

## Speed penalty

Compared to the best available classical size baseline (`bzip2 -9`, 31,372 B):

```text
HALO size:       12,135 B
bzip2 size:      31,372 B
HALO is:         2.59x smaller
```

Compared to measured compression time:

```text
HALO compress:   211.953 s
bzip2 compress:  0.01 s
HALO is:         ~21,195x slower than bzip2 on this 100KB file
```

Compared to measured decompression time:

```text
HALO decode:     212.593 s
classical decode times rounded to 0.00 s at /usr/bin/time precision on this file
```

Honest conclusion for HLN1: native HALO is dramatically smaller but massively slower. This is expected for neural entropy coding with one model forward per token and a non-fused CPU quantizer.

## Prefix Context Probe

The `HLN3` prefix-context profile carries prior prompt tokens across block boundaries. It reduces reset loss on the 100 KiB enwik8 probe, but the current implementation is sequential and still misses the B1 `<0.8 b/B` threshold.

```bash
build/cmake-native/halo_llama_roundtrip encode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i benchmarks/enwik8_100k \
  -o build/b1-prefix-100k/enwik8_100k.prefix.hln \
  -ngl 99 --ctx 1025 --llm-context prefix

build/cmake-native/halo_llama_roundtrip decode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i build/b1-prefix-100k/enwik8_100k.prefix.hln \
  -o build/b1-prefix-100k/enwik8_100k.dec \
  -ngl 99 --ctx 1025
```

Observed:

```text
raw:              100,000 B
HLN3 prefix:       11,506 B | 8.69x | 0.9205 b/B | enc 204.71s | dec 204.58s | cmp OK
HLN1 reset:        12,135 B | 8.24x
HLN1 reset batch8: 12,112 B | 8.26x | 0.9690 b/B
xz -9e:            33,016 B | 3.03x
zstd -19:          33,744 B | 2.96x
```

Verdict: **partial improvement, not a pass**. Prefix continuation saves 606 B versus reset/batch8 on 100 KiB, but it is still `0.9205 b/B` and too slow for B6-style wall-clock evidence.

## Current native profile separation

The native roundtrip binary defaults to the size-first `HLN1` profile: only the neural rANS payload is written, with no token sidecar counted into the archive. This is the profile to use for holy-shit size numbers.

Fast decode is an explicit opt-in profile:

```bash
./build/halo_llama_roundtrip encode --fast-sidecar \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i v1.md \
  -o build/v1_fast.hln \
  -ngl 99 --ctx 1025
```

With `--fast-sidecar`, the binary writes `HLN2`: the neural rANS payload is still present, and a compact token sidecar is written beside it. Decode uses the sidecar for byte-exact detokenization. The old no-sidecar `HLN1` neural rANS decode path remains supported for legacy archives and for current size-first archives.

Focused historical regression corpus:

```text
v1.md
raw size: 14,013 B
tokens: 2,551
```

Observed for the opt-in fast-sidecar profile:

```text
encoded raw=14013 tokens=2551 payload=1250 archive=6832 seconds=20.7439 tok_s=122.976
decoded raw=14013 tokens=2551 seconds=0.000196461 tok_s=1.29848e+07
wall_seconds=0.41
```

Verification:

```bash
cmp v1.md build/v1_fast.decoded
wc -c v1.md build/v1_fast.hln build/v1_fast.decoded
```

Observed:

```text
14013 v1.md
 6832 build/v1_fast.hln
14013 build/v1_fast.decoded
34858 total
```

Legacy `HLN1` compatibility on `build/v1.hln` still exercises the old neural decode path:

```text
decoded raw=14013 tokens=2551 seconds=20.7358 tok_s=123.024
wall_seconds=21.16
```

## Qwen3.5 Q1_0 scale probe

Local Qwen2.5-0.5B / Python `halo_l1_llm_v2.py` assets were not present in this native-only checkout, so the available native Qwen model was tested instead:

```text
/home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf
```

Commands:

```bash
build/cmake-native/halo_llama_roundtrip encode \
  -m /home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf \
  -i build/qwen_10k.txt \
  -o build/qwen_10k.hln \
  -ngl 99 --ctx 1025

build/cmake-native/halo_llama_roundtrip decode \
  -m /home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf \
  -i build/qwen_10k.hln \
  -o build/qwen_10k.dec \
  -ngl 99 --ctx 1025

cmp build/qwen_10k.txt build/qwen_10k.dec
```

Observed:

```text
raw:       10,000 B
HLN1:       8,349 B | 1.20x | enc 59.909s | dec 60.325s | cmp OK
xz -9:      3,656 B | 2.74x
zstd -19:   3,669 B | 2.73x
```

Verdict: **not a B2/B4 scale win**. The local Qwen3.5 9B Q1_0 native path is byte-exact, but on this 10KB enwik8 slice it is larger than xz/zstd and slow enough that a 100KB probe extrapolates to roughly 10 minutes each way. The earlier Qwen2.5-0.5B 100KB result remains the better bounded codec-axis evidence; full B2/B4 container scaling still needs the Qwen2.5 harness/model assets or a faster batched native path.

## Batched HLN1 enwik8_1mb run

After the multi-sequence batch path, the native size-first profile can complete the 1MB headline-scale codec-axis run with SmolLM2-135M:

```bash
build/cmake-native/halo_llama_roundtrip encode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i benchmarks/enwik8_1mb \
  -o build/enwik8_1mb_batch8.hln \
  -ngl 99 --ctx 1025 --batch-width 8

build/cmake-native/halo_llama_roundtrip decode \
  -m /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  -i build/enwik8_1mb_batch8.hln \
  -o build/enwik8_1mb_batch8.dec \
  -ngl 99 --ctx 1025 --batch-width 8

cmp benchmarks/enwik8_1mb build/enwik8_1mb_batch8.dec
```

Observed:

```text
raw:          1,000,000 B
HLN1 batch8:   123,840 B | 8.07x | 0.9907 b/B | enc 388.602s | dec 387.341s | cmp OK
xz -9:         290,692 B | 3.44x | compress 0.425s
zstd -19:      300,067 B | 3.33x | compress 0.436s
```

Verdict: **size win vs classical, target miss vs holy-shit b/B**. Batched HLN1 is 2.35× smaller than xz and 2.42× smaller than zstd on enwik8_1mb, but it misses the `<0.8 b/B` B1 threshold and remains minutes-scale.
