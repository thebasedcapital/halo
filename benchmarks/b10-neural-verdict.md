# B10 neural archive verdict — enwik8_100k

Date: 2026-07-09
Host: Intel Xeon W-2223, Linux 6.8.0-124-generic

## Verdict

PASS on the pinned 100,000-byte `benchmarks/enwik8_100k` input.

`llm-ac-det` produced a real `.halo` archive of 16,463 B. The same input compressed as raw `xz -9e` is 33,016 B, so the archive is **2.0055x smaller** (`33,016 / 16,463`). The stored HLN6 payload alone is 15,323 B, but the PASS number uses the full archive bytes.

No stretch `enwik8_1mb` run was taken; the faster VNNI kernel had not landed in `build/cmake-native` before this run, and the contract prohibited rebuilding after the initial build.

## Pinned input

| Item | Value |
|---|---:|
| Path | `benchmarks/enwik8_100k` |
| Bytes | 100,000 |
| SHA-256 | `581bee9758c531de3795885a1adb331b9c51bfdeefd9a63407815479e22a9072` |
| Model | `/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf` |
| Model SHA-256 | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |

## Baselines on the same single file

Single-file baselines use the raw file directly; no tar wrapper is needed for this B10 evidence. `7z` is included as the relevant single-file container baseline.

| Codec | Command | Bytes | SHA-256 | Wall time |
|---|---|---:|---|---:|
| `xz -9` raw stream | `xz -9 -c benchmarks/enwik8_100k > build/b10-neural/enwik8_100k.xz9.timecheck` | 33,000 | `c55734f2f6c8d339ac3da05f41e488da73c7bf1bc4b5a683d9231e4f92773bd6` | 0.06 s |
| `xz -9e` raw stream | `xz -9e -c benchmarks/enwik8_100k > build/b10-neural/enwik8_100k.xz9e.timecheck` | 33,016 | `f7839890d4243dc4772bfd07f07127f933d883dbf62a47bac549e3680459d8d0` | 0.05 s |
| `zstd -19` raw stream | `zstd -19 -q -c benchmarks/enwik8_100k > build/b10-neural/enwik8_100k.zst19.timecheck` | 33,744 | `58bf6362389d8cabc6e5b9614abb398dc0d9c897b30b623e49b4764819ef7c39` | 0.07 s |
| `7z -mx=9` container | `cd benchmarks && 7z a -bd -bb0 -t7z -mx=9 -mmt=1 /home/admin/halo/build/b10-neural/enwik8_100k.basename.7z enwik8_100k` | 33,096 | `700356d2b28914b30e3ac82e27f3c2301290c1fd1d609060b8c95aa6d3e719b9` | 0.02 s |

## Real archive evidence

### Build

Built once at the start, before benchmark runs:

```sh
cmake --build build/cmake-native --target halo_archive_cli halo_det_roundtrip
```

Output ended with:

```text
[100%] Built target halo_archive_cli
[100%] Built target halo_det_roundtrip
```

### Pack

```sh
HDET1_THREADS=4 /usr/bin/time -p \
  build/cmake-native/halo_archive_cli pack \
  benchmarks/enwik8_100k \
  build/b10-neural/enwik8_100k.llm-ac-det.halo \
  --codec llm-ac-det \
  --model /home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf \
  --llm-block 1024 \
  --no-index \
  --no-context
```

Observed output:

```text
packed archive="build/b10-neural/enwik8_100k.llm-ac-det.halo" files=1 chunks=1 bytes=16463
real 772.29
user 3070.56
sys 8.86
```

### Archive metadata

`halo_container_cli metadata build/b10-neural/enwik8_100k.llm-ac-det.halo` reported:

| Field | Value |
|---|---:|
| Archive bytes | 16,463 |
| Archive SHA-256 | `f7c7ef0bfda430e702fdbe984a5696e9c3748cd38b93c69318b5056aab6b2d43` |
| Chunk codec | `llm-ac-det` (`codec`: 13) |
| Chunk offset | 64 |
| Chunk stored size | 15,323 |
| Chunk payload SHA-256 | `1c5f9c162561e1c8ad7f189132074b8dec6dc3b08dc8422cd6849b6eef327cdd` |
| Original size | 100,000 |
| `det_spec_version` | 2 |
| Container codec | `native-hln6-det` |
| Fixed header | 64 B |
| Metadata offset | 15,387 |
| Footer | 16 B |

Parsing the stored HLN6 blob header at chunk offset 64 gives:

| HLN6 field | Value |
|---|---:|
| Magic | `HLN6` |
| Spec version | 2 |
| Raw bytes | 100,000 |
| Token count | 25,902 |
| rANS payload bytes | 15,294 |
| Blob bytes | 15,323 |

### Unpack / decode

```sh
HDET1_THREADS=4 /usr/bin/time -p \
  build/cmake-native/halo_archive_cli unpack \
  build/b10-neural/enwik8_100k.llm-ac-det.halo \
  build/b10-neural/unpack_llm_ac_det \
  --overwrite
```

Observed output:

```text
{
  "extracted": [
    "enwik8_100k"
  ]
}
real 2663.66
user 3126.25
sys 7.37
```

### Byte-exact proof

```sh
sha256sum benchmarks/enwik8_100k \
  build/b10-neural/unpack_llm_ac_det/enwik8_100k \
  build/b10-neural/enwik8_100k.llm-ac-det.halo
cmp -s benchmarks/enwik8_100k build/b10-neural/unpack_llm_ac_det/enwik8_100k && echo cmp_byte_exact_ok
```

Observed output:

```text
581bee9758c531de3795885a1adb331b9c51bfdeefd9a63407815479e22a9072  benchmarks/enwik8_100k
581bee9758c531de3795885a1adb331b9c51bfdeefd9a63407815479e22a9072  build/b10-neural/unpack_llm_ac_det/enwik8_100k
f7c7ef0bfda430e702fdbe984a5696e9c3748cd38b93c69318b5056aab6b2d43  build/b10-neural/enwik8_100k.llm-ac-det.halo
cmp_byte_exact_ok
```

## Ratios and throughput

| Measurement | Value |
|---|---:|
| `xz -9e` raw stream | 33,016 B |
| Full `.halo` archive | 16,463 B |
| Stored HLN6 blob | 15,323 B |
| Full archive ratio vs `xz -9e` | **2.0055x smaller** |
| Payload-only ratio vs `xz -9e` | 2.1547x smaller |
| Pack wall-clock | 772.29 s |
| Unpack wall-clock | 2663.66 s |
| Token count | 25,902 |
| Pack throughput, wall-clock | 33.54 tok/s |
| Unpack throughput, wall-clock | 9.72 tok/s |

PASS bar: `33,016 / 2 = 16,508 B`. The real `.halo` archive is 16,463 B, beating the 2x-smaller bar by 45 B.
