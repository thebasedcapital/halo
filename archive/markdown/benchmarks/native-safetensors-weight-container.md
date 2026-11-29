# HALO Native Safetensors Weight Container Smoke

Date: 2026-07-06

```text
[███████░░░] native safetensors weight path wired into .halo
source:       synthetic float/int safetensors fixture
raw:          29,024 B
native payload: 1,669 B
.halo:        2,897 B
ratio:        10.019x vs raw
verify:       OK
unpack/cmp:   OK
```

| method | bytes | ratio vs raw | seconds | verify | exact | scope |
|---|---:|---:|---:|:---:|:---:|---|
| HALO `.halo --codec safetensors-weight` | 2,897 | 10.019x | 0.65 pack / 0.62 verify / 0.09 unpack | OK | cmp OK | real HALO container, native C++ safetensors transform, libzstd |
| native safetensors payload | 1,669 | 17.390x | 0.01 encode / 0.00 decode | OK | cmp OK | native payload before HALO metadata |
| `original-file+xz` | 4,348 | 6.675x | 0.018 | n/a | n/a | benchmark fixture baseline |
| `original-file+7z` | 4,428 | 6.555x | 0.012 | n/a | n/a | benchmark fixture baseline |
| `original-file+zstd` | 7,875 | 3.686x | 0.039 | n/a | n/a | benchmark fixture baseline |

## Readout

This proves the safetensors native codec is wired through the real `.halo`
container path and reconstructs bytes exactly on a synthetic fixture. It does
not prove broad safetensors/LoRA leadership yet; the next gate is a real model
or adapter corpus with the same daily-use baseline matrix used for GGUF.
