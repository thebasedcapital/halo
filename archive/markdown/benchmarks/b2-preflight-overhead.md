# B2 LLM Preflight Overhead Decomposition

Date: 2026-07-08

```text
[███████░░░] B2 bounded preflight now beats tar.xz cleanly
raw:        14,231 B
tar.xz:      5,524 B
old halo:   17,505 B | Qwen3.5 Q1_0 | context on | exited 134 after success
new halo:    4,104 B | SmolLM2 HLN3 prefix | context off by default | verify/unpack OK
```

Old loss decomposition:

| component | bytes | notes |
|---|---:|---|
| llm-ac chunk payloads | 9,305 | 3 file chunks |
| cross-modal context | 6,216 | enabled in the preflight archive |
| metadata + footer | 1,920 | zlib metadata |
| manifest/index sections | 0 | no HIDX/MAN section in this preflight |
| recovery parity | 0 | parity disabled |
| fixed header / residual | 64 | fixed HALO header |
| total | 17,505 | archive size |

Current clean run:

| component | bytes | notes |
|---|---:|---|
| llm-ac chunk payloads | 2,609 | 3 file chunks, SmolLM2-135M Q4_K_M, HLN3 prefix context |
| cross-modal context | 0 | native pack now defaults context off; `--context` opts in |
| metadata + footer | 1,431 | zlib metadata |
| manifest/index sections | 0 | no HIDX/MAN section in this preflight |
| recovery parity | 0 | default off |
| fixed header | 64 | fixed HALO header |
| total | 4,104 | archive size |

Focused verification:

```bash
build/cmake-native/halo_cli pack \
  build/b2-qwen-preflight-corpus build/b2-smollm-prefix.halo \
  --codec llm-ac \
  --model /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  --device cuda \
  --llm-context prefix

build/cmake-native/halo_cli verify build/b2-smollm-prefix.halo
build/cmake-native/halo_cli unpack build/b2-smollm-prefix.halo build/b2-smollm-prefix-unpack --overwrite
diff -qr build/b2-qwen-preflight-corpus build/b2-smollm-prefix-unpack
```

Result: pack 38.15s, verify 38.34s, unpack 38.10s, all exit 0. The archive is 1,420 B smaller than tar.xz (4,104 B vs 5,524 B), with byte-exact unpack.

Verdict: **bounded B2 preflight passes, full B2 still pending**. The immediate loss was fixed by size-first context policy, the smaller SmolLM2 path, HLN3 prefix continuation, and avoiding the llama.cpp CUDA teardown destructor. This does not yet prove the full source-tree B2 corpus beats tar.xz after metadata/index overhead.
