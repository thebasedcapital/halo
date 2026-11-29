# HALO Native Weight CLI Smoke

Date: 2026-07-06

```text
[█████████░] native C++ .halo weight path
python:       not used for pack / verify / unpack
binary:       build/halo_weight
codec calls:  linked in-process; no codec subprocess; no temp payload files
wrapper I/O:  streamed archive header/payload reads and writes
verify:       native decode + sha256 + byte cmp OK
```

| file | codec | raw bytes | native `.halo` bytes | ratio vs raw | verify | exact |
|---|---|---:|---:|---:|:---:|:---:|
| `whisper-tiny-lora-1110-adapter_model.safetensors` | `safetensors-weight` | 301,496 | 252,008 | 1.196x | OK | cmp OK |
| `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `gguf-weight` | 105,454,432 | 99,547,743 | 1.059x | OK | cmp OK |

## Commands

```bash
scripts/build_native_weight_codecs.sh

build/halo_weight pack \
  benchmarks/corpora/real-safetensors-lora/whisper-tiny-lora-1110-adapter_model.safetensors \
  build/native-weight-cli-smoke/adapter.halo \
  --codec safetensors-weight
build/halo_weight verify build/native-weight-cli-smoke/adapter.halo
build/halo_weight unpack build/native-weight-cli-smoke/adapter.halo build/native-weight-cli-smoke/out
cmp \
  benchmarks/corpora/real-safetensors-lora/whisper-tiny-lora-1110-adapter_model.safetensors \
  build/native-weight-cli-smoke/out/whisper-tiny-lora-1110-adapter_model.safetensors

build/halo_weight pack \
  /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  build/native-weight-gguf-smoke/model.halo \
  --codec gguf-weight
build/halo_weight verify build/native-weight-gguf-smoke/model.halo
build/halo_weight unpack build/native-weight-gguf-smoke/model.halo build/native-weight-gguf-smoke/out
cmp \
  /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  build/native-weight-gguf-smoke/out/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

## Readout

This removes the Python orchestration tax from the user-facing weight path under test.
It also removes the earlier native subprocess/temp-payload wrapper tax by linking the GGUF and safetensors codec implementations directly into `build/halo_weight`.
The archive wrapper now streams header/payload reads and writes instead of building a second full archive buffer.
The next performance gate is streaming the codec frame construction itself instead of holding whole source, frame, and payload buffers in memory.
