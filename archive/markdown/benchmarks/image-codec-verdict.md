# HALO Image Codec Verdict

Date: 2026-07-06
Corpus: `benchmarks/corpora/images` (8 files, 14,547 B raw)
Mix: PNG / JPEG / WebP / GIF, including one exact duplicate (`near_dup.png` =
`gradient.png`) to exercise content-addressed dedup.

## Result

```text
Image corpus benchmark
corpus: benchmarks/corpora/images  files=8  raw=14547 B
[##########] verify exact

method             bytes    ratio   encode_s   decode_s  verify
raw                14547    1.00x          -          -  OK
zip -9             14332    1.02x      0.005      0.004  OK
tar.zstd -19       10583    1.37x      0.059      0.004  OK
tar.xz -9          10356    1.40x      0.031      0.005  OK
halo               26018    0.56x      1.041      0.002  OK
```

(`ratio` = raw / archive; >1.00x means smaller than raw. Timings are wall-clock
on this host and are not cross-hardware comparable.)

## Verdict

```text
[##########] exact image archive + metadata: WORKS (byte-exact unpack verified)
[░░░░░░░░░░] image compression win: NOT PROVEN — .halo is larger than raw here
```

### What works
- Every image extracts **byte-exact** (sha256 tree equality for all 5 methods).
- Image type + dimensions are detected and surfaced in `halo list`
  (`modality: image`, `media_type`, `width`, `height`).
- L4 is the exact original; no image bytes are made lossy.

### Why .halo loses on this corpus (honest)
1. **Images are already entropy-coded.** PNG/JPEG/WebP/GIF are compressed
   formats; the neural/deflate priors gain nothing on them, so every method is
   near 1.0x or below on the encoded bytes. xz/zstd's small win comes from
   cross-file dictionary + container friction, not pixel compression.
2. **Container overhead dominates a tiny corpus.** HALO stores per-chunk
   metadata, a Merkle tree, Reed-Solomon recovery groups, an HRR index, and a
   cross-modal context block. On 8 small files this fixed overhead (≈11 KB)
   outweighs any dedup. The exact duplicate IS deduped at the chunk layer, but
   that saves payload, not the fixed metadata/index cost.

### What would change the picture (not done here)
- A corpus of **uncompressed** pixels (PNM/BMP/RAW), where the chunk codec's
  deflate/zstd fallback can actually compress — that is the regime where an
  archive format competes on images, and it is out of scope for "encoded image
  archive support".
- Larger corpora dilute the fixed metadata overhead.
- A real image codec (e.g. lossless PNG-rgba re-compression, or a neural image
  prior) is a separate Layer-2 project; HALO does not have one today.

## Reproduce

```bash
build/cmake-native/halo_cli bench-image
# -> writes benchmarks/native-image-codec-verdict.{json,md}
```

Regenerate the corpus (needs ffmpeg):

```bash
mkdir -p benchmarks/corpora/images && cd benchmarks/corpora/images
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "gradients=size=128x128:duration=1" -frames:v 1 gradient.png
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "gradients=size=128x128:duration=1" -frames:v 1 gradient.jpg
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "gradients=size=128x128:duration=1" -frames:v 1 -pix_fmt yuv420p gradient.webp
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "testsrc2=size=128x128:duration=1" -frames:v 1 testsrc.png
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "smptebars=size=160x120:duration=1" -frames:v 1 smptebars.png
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "color=c=0x0088ff:size=64x64:duration=1" -frames:v 1 solid_blue.gif
ffmpeg -hide_banner -loglevel error -y -f lavfi -i "gradients=size=128x128:duration=1" -frames:v 1 gradient2.png
cp gradient.png near_dup.png
```
