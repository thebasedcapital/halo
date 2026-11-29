# B3 CDC + Solid Refresh

Date: 2026-07-08

```text
[███████░░░] CDC + structural solid materially improved B3
corpus:       build/bench3-versioned/corpus/halo-versions-small
raw:          5,224,797 B | 720 files | 15 synthetic versions
tar.xz:          98,920 B | 52.82x
halo old:      2,875,152 B | 1.82x | 29.07x larger than tar.xz
halo solid:      117,084 B | 44.62x | 1.18x larger than tar.xz | verify/unpack OK
target:           32,973 B | needs 3x smaller than tar.xz
```

| method | bytes | raw ratio | vs tar.xz | time | verify |
|---|---:|---:|---:|---:|:---:|
| tar.xz -9 | 98,920 | 52.82x | 1.00x | prior artifact | n/a |
| HALO old no-llm | 2,875,152 | 1.82x | 29.07x larger | prior artifact | OK |
| HALO default CDC+solid | 117,084 | 44.62x | 1.18x larger | pack 1.01s / unpack 7.72s | OK |

Payload split:

```text
stored payload: 104,054 B
metadata/footer: 12,966 B
chunks: 4
largest solid text/binary groups: 654,142 B -> 29,068 B and 106,031 B -> 40,880 B
```

Verdict: **BROKEN but much closer**. Default CDC+solid reduces the old B3 HALO archive by 24.56x and proves the combined path on the 15-version corpus, but it still loses to tar.xz by 18,164 B and misses the B3 holy-shit target.

Command:

```bash
build/cmake-native/halo_cli pack build/bench3-versioned/corpus/halo-versions-small build/b3-struct-refresh-v2/b3.halo --no-context
build/cmake-native/halo_cli verify build/b3-struct-refresh-v2/b3.halo
build/cmake-native/halo_cli unpack build/b3-struct-refresh-v2/b3.halo build/b3-struct-refresh-v2/out --overwrite
diff -qr build/bench3-versioned/corpus/halo-versions-small build/b3-struct-refresh-v2/out
```
