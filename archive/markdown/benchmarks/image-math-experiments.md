# HALO Image Math Experiments

Date: 2026-07-06

```text
[██████████] best experimental signal: PPM image-set planar delta
raw PPM corpus:    3,145,968 B
tar.xz -9e:        743,368 B
ppm-delta-planar+xz: 4,312 B
win over tar.xz:   172.40x smaller
verify:            byte-exact PPM reconstruction OK
```

## Existing Encoded Image Corpus

Corpus: `benchmarks/corpora/images` (8 files, 14,547 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| compact-frame+xz | 10,144 | 1.43x | OK | original bytes |
| tar.xz -9e | 10,344 | 1.41x | OK | original bytes |
| exact-dedup+xz | 10,368 | 1.40x | OK | original bytes |
| compact-frame+zstd19 | 10,412 | 1.40x | OK | original bytes |
| compact-frame+zlib | 10,487 | 1.39x | OK | original bytes |
| raw files | 14,547 | 1.00x | OK | original bytes |

Verdict: compact byte-exact framing beats `tar.xz` by 200 B on this tiny corpus, mostly by avoiding tar framing overhead. Exact dedup is not worth it here.

## PNG Semantic Streams

Corpus: PNG subset of `benchmarks/corpora/images` (5 files, 12,335 B source PNG bytes).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| PNG pixels+xz | 5,672 | 2.17x | OK | pixels, not original PNG bytes |
| PNG filtered-stream+xz | 5,772 | 2.14x | OK | pixel stream, not original PNG bytes |
| source PNG bytes | 12,335 | 1.00x | OK | original bytes |
| PNG pixels+zlib | 12,382 | 1.00x | OK | pixels, not original PNG bytes |

Verdict: PNG pixels/filter streams are highly compressible, but this is **not** original PNG byte-exact yet. It is a research route for a future format-aware PNG transcoder.

## GIF Exact LZW Streams

Corpus: GIF subset of `benchmarks/corpora/images` (1 files, 1,134 B source GIF bytes).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| GIF compact-frame+xz | 788 | 1.44x | OK | original bytes |
| GIF LZW-codes+xz | 788 | 1.44x | OK | original bytes |
| GIF LZW-codes+zlib | 999 | 1.14x | OK | original bytes |
| source GIF bytes | 1,134 | 1.00x | OK | original bytes |

Verdict: the GIF LZW code parser/rebuilder is byte-exact on the current corpus. On this tiny single-file case, generic compact framing wins on size; the LZW path is now ready for animated and multi-GIF corpora where syntax streams may matter.

## Raw PPM Image-Set Delta

Corpus: generated `build/image-math/ppm-versioned` (16 related frames, 3,145,968 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| ppm-delta-planar+xz | 4,312 | 729.58x | OK | original bytes |
| ppm-delta-mst-planar+xz | 4,388 | 716.95x | OK | original bytes |
| ppm-delta-mst-planar+zlib | 19,591 | 160.58x | OK | original bytes |
| ppm-delta-prev+xz | 62,240 | 50.55x | OK | original bytes |
| ppm-delta-prev+zlib | 205,878 | 15.28x | OK | original bytes |
| compact-frame+xz | 734,828 | 4.28x | OK | original bytes |
| tar.xz -9e | 743,368 | 4.23x | OK | original bytes |
| tar.zstd -19 | 2,822,190 | 1.11x | OK | original bytes |
| raw PPM files | 3,145,968 | 1.00x | OK | original bytes |

Verdict: this is the strongest route from this sprint. It is byte-exact for raw PPM files and shows HALO's archive-native advantage: encode related images as a base frame plus residual streams before entropy coding. MST parent selection is implemented and verified; on this already-ordered synthetic sequence, the simple planar chain is slightly smaller.

## Go-Forward Choice

```text
[██████████] implement next: planar image-set delta codec for raw raster / PNM / BMP-like inputs
[████████░░] keep MST parent selection for unordered image-set corpora
[██████░░░░] keep: compact exact image profile for already-encoded images
[████░░░░░░] research: PNG exact transcoder = canonical pixels + exact reconstruction side info
```
