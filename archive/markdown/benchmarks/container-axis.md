# Container-Axis Benchmark (HALO_SPEC.md §11.1, roadmap item 6)

Date: 2026-07-08. Whole-tree archive size, index/contract/parity overhead
included in every HALO total. The original 2026-07-06 full-tree rows were
CPU-only, with llm-ac disabled for HALO packs; the 2026-07-07 B2 Qwen preflight
below used the available native Qwen GGUF llm-ac path on CUDA, bounded to three
repo-text files because the full-scale path is still too slow/unstable to publish.
The 2026-07-08 refresh adds a clean SmolLM2 size-first run after disabling
default context overhead, adding prefix continuation, and avoiding the llama.cpp CUDA teardown abort.

## halo-repo — 169,647 raw bytes, 29 files

The HALO repo itself: `src/` + `tests/` + top-level `*.md`, gitignored junk excluded (file list from `git ls-files`).

| tool | archive bytes | ratio | verify ok | pack s |
|---|---:|---:|:---:|---:|
| zip -9 -r | 54,664 | 3.10× | ✓ | 0.0 |
| tar | zstd -19 | 37,629 | 4.51× | ✓ | 0.2 |
| tar | xz -9 | 36,864 | 4.60× | ✓ | 0.1 |
| 7z a (solid) | — | — | skipped: no 7z/7zz/7za binary on PATH | — |
| halo pack (archive profile, llm-ac disabled) | 290,603 | 0.58× | ✓ | 5.1 |

HALO section breakout (bytes): header 64, chunk store 48,406, context block 13,058, RS parity 0, metadata+index+contract+footer 178,271.

Exact CDC dedup: 29 chunk refs → 29 unique chunks (0 deduped); 169,647 logical bytes stored as 169,647 unique chunk bytes (**0 bytes removed by dedup before coding**).

Codec selection: {"deflate": 25, "neural-byte-prior-huffman": 4}


## B2 LLM repo-text preflight — 14,231 raw bytes, 3 files

Representative repo text slices: `AGENTS.md` first 5,002 B,
`HALO_SPEC.md` first 5,229 B, and `benchmarks/native-roundtrip-timing.md` first
4,000 B. Parity disabled (`--parity off`) for the size-first archive profile.
Local Qwen2.5/Python assets were not present. The old run used the available
native Qwen3.5 9B Q1_0 GGUF path; the clean refresh uses the local
SmolLM2-135M Q4_K_M GGUF.

| tool | archive bytes | ratio | verify ok | pack s |
|---|---:|---:|:---:|---:|
| tar \| xz -9 | 5,524 | 2.58× | ✓ | 0.1 |
| halo pack `--codec llm-ac --model /home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf --device cuda --parity off` | 17,505 | 0.81× | data OK, process exits 134 | 112.7 |
| halo pack `--codec llm-ac --model /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf --device cuda --llm-context prefix` | 4,104 | 3.47× | ✓ | 38.2 |

Old Qwen3.5 breakout from `halo_cli info`: header 64, chunk store 9,305
(llm-ac 4,166 + 3,707; zstd 1,432), cross-modal context 6,216,
metadata/index/contract/footer 1,920.

Current SmolLM2 breakout: header 64, chunk store 2,609 (three llm-ac chunks),
cross-modal context 0 by default, metadata/index/contract/footer 1,431.

Focused verification:

```text
cmake --build build/cmake-native --target halo_cli halo_archive_cli halo_container_cli halo_llama_roundtrip
tar -cJf build/b2-qwen-preflight.tar.xz -C build b2-qwen-preflight-corpus
./build/cmake-native/halo_cli pack build/b2-qwen-preflight-corpus build/b2-qwen-preflight.halo --codec llm-ac --model /home/admin/models/qwen-heretic/requants/Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf --device cuda --parity off
./build/cmake-native/halo_cli verify build/b2-qwen-preflight.halo
./build/cmake-native/halo_cli unpack build/b2-qwen-preflight.halo build/b2-qwen-preflight-unpack --overwrite
diff -qr build/b2-qwen-preflight-corpus build/b2-qwen-preflight-unpack
./build/cmake-native/halo_cli pack build/b2-qwen-preflight-corpus build/b2-smollm-prefix.halo --codec llm-ac --model /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf --device cuda --llm-context prefix
./build/cmake-native/halo_cli verify build/b2-smollm-prefix.halo
./build/cmake-native/halo_cli unpack build/b2-smollm-prefix.halo build/b2-smollm-prefix-unpack --overwrite
diff -qr build/b2-qwen-preflight-corpus build/b2-smollm-prefix-unpack
```

Observed result: pack wrote a valid 17,505 B archive and printed
`files=3 chunks=3 bytes=17505`; verify printed `ok: true`; unpack extracted all
three files; `diff -qr` was clean. However pack/verify/unpack each exited 134
after printing success with a llama.cpp CUDA teardown abort at
`ggml_backend_cuda_host_buffer_free_buffer`, so this is a bounded plumbing proof,
not a publishable full B2 run. Size result is also a loss: the full `.halo`
container is 3.17× larger than tar.xz (17,505 vs 5,524 B) after overhead.

The current SmolLM2 prefix run writes a 4,104 B archive, verify/unpack/diff all exit 0,
and the full `.halo` is 1.35× smaller than tar.xz on this bounded preflight.

## synthetic-project — 1,416,958 raw bytes, 52 files

Synthetic project with natural duplication: a vendored dep copied twice (`vendor/dep-a` == `vendor/dep-b`), three near-identical ~170KB reports (v1.md ×12 with small edits), seeded-random binary blobs with one exact duplicate, and the same README dropped in two places.

| tool | archive bytes | ratio | verify ok | pack s |
|---|---:|---:|:---:|---:|
| zip -9 -r | 724,025 | 1.96× | ✓ | 0.1 |
| tar | zstd -19 | 391,443 | 3.62× | ✓ | 0.2 |
| tar | xz -9 | 392,168 | 3.61× | ✓ | 0.3 |
| 7z a (solid) | — | — | skipped: no 7z/7zz/7za binary on PATH | — |
| halo pack (archive profile, llm-ac disabled) | 1,064,002 | 1.33× | ✓ | 13.4 |

HALO section breakout (bytes): header 64, chunk store 411,237, context block 16,551, RS parity 0, metadata+index+contract+footer 286,836.

Exact CDC dedup: 61 chunk refs → 33 unique chunks (28 deduped); 1,416,958 logical bytes stored as 1,010,430 unique chunk bytes (**406,528 bytes removed by dedup before coding**).

Codec selection: {"deflate": 25, "raw": 7, "neural-byte-prior-huffman": 1}

## Honest notes

- Baseline `7z a (solid)` skipped: no 7z/7zz/7za binary on PATH.
- llm-ac (codec 4) was disabled for the 2026-07-06 full-tree rows because that run was CPU-only; the 2026-07-08 bounded SmolLM2 preflight uses the native CUDA path, proves byte-exact data, exits cleanly, and beats tar.xz.
- On `halo-repo` HALO loses to tar | xz -9 (290,603 vs 36,864 bytes). Why: (1) without llm-ac its strongest per-chunk codec is a static byte-prior coder, far weaker than zstd-19/xz-9 cross-file solid compression; (2) HALO carries 191,329 bytes of context/parity/index/contract overhead that tar pipelines simply don't have; (3) chunk-level content addressing dedups exact repeats but cannot exploit cross-file redundancy *within* non-identical chunks, which solid compressors do exploit.
- On the B2 bounded preflight, the SmolLM2 prefix size-first `.halo` now beats tar.xz (4,104 vs 5,524 bytes). This is still not a full B2 source-tree pass.
- On `synthetic-project` HALO loses to tar | zstd -19 (1,064,002 vs 391,443 bytes). Why: (1) without llm-ac its strongest per-chunk codec is a static byte-prior coder, far weaker than zstd-19/xz-9 cross-file solid compression; (2) HALO carries 303,387 bytes of context/parity/index/contract overhead that tar pipelines simply don't have; (3) chunk-level content addressing dedups exact repeats but cannot exploit cross-file redundancy *within* non-identical chunks, which solid compressors do exploit.
- HALO pack time is dominated by pure-Python per-byte entropy coders trying every codec candidate per chunk in the non-llm run; the bounded LLM preflight is instead dominated by native llama.cpp arithmetic coding.
