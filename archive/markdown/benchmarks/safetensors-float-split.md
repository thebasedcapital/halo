# HALO Safetensors Float Split Experiment

Date: 2026-07-06

```text
[██████░░░░] benchmark-only safetensors stream split
source:        /home/admin/halo/benchmarks/safetensors-float-split-fixture.safetensors
raw:           29,024 B
tensors:       4
best observed: byteplane+zstd-streams at 3,208 B (9.047x)
verify:        byte-exact diagnostic rebuild checked for every split mode
```

## Dtypes

| dtype | tensors | bytes | elements |
|---|---:|---:|---:|
| `BF16` | 1 | 8,192 | 4,096 |
| `F16` | 1 | 8,192 | 4,096 |
| `F32` | 1 | 8,192 | 2,048 |
| `U8` | 1 | 4,096 | 4,096 |

## Results

| method | bytes | raw ratio | seconds | verify |
|---|---:|---:|---:|:---:|
| `byteplane+zstd-streams` | 3,208 | 9.047x | 0.438 | OK |
| `byteplane+xz-streams` | 3,774 | 7.691x | 0.035 | OK |
| `original-file+xz` | 4,348 | 6.675x | 0.018 | n/a |
| `original-file+7z` | 4,428 | 6.555x | 0.012 | n/a |
| `dtype-solid+xz-streams` | 5,599 | 5.184x | 0.038 | OK |
| `original-file+zstd` | 7,875 | 3.686x | 0.039 | n/a |
| `float-semantic+zstd-streams` | 7,984 | 3.635x | 2.111 | OK |
| `dtype-solid+zstd-streams` | 8,683 | 3.343x | 0.228 | OK |
| `float-semantic+xz-streams` | 10,467 | 2.773x | 0.087 | OK |

## Readout

`float-semantic` splits F16/BF16/F32 tensors into sign, exponent, and mantissa
bitplanes. `byteplane` keeps element byte positions together. These are
benchmark frames only, not a HALO container format.
