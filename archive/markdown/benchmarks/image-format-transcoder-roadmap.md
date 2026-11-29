# HALO Image Format Transcoder Roadmap

Date: 2026-07-06

```text
[██████████] research swarm complete: JPEG/JXL, PNG/APNG, WebP/GIF, HEIC/AVIF, raw/TIFF/BMP
[██████████] invariant: archive success means original file bytes round-trip, not just pixels
[████████░░] first implementation bet: PNM/BMP-style planar image-set delta
[██████░░░░] second bet: GIF exact LZW stream extraction
[██████░░░░] third bet: JPEG oracle benchmark around JXL/Lepton/PackJPG
```

## Ground Rule

```text
original.ext -> HALO encode -> HALO decode -> original.ext
cmp must pass
```

Pixel-lossless or visually identical output is not sufficient for archive claims.
Every format route below must preserve container syntax, metadata, padding,
encoder choices, and any weird trailing bytes needed to rebuild the original file.

## Recommended Implementation Order

| order | route | why now | first pass |
|---:|---|---|---|
| 1 | PNM / BMP planar image-set delta | already produced a 13.52x win over tar.xz on generated raw PPM set | turn `ppm-delta-planar+xz` into a codec-shaped prototype |
| 2 | GIF exact LZW streams | simpler than WebP/PNG/JPEG; byte-stream oriented; good syntax-aware test | parse LZW code integers + sub-block layout, rebuild exact GIF |
| 3 | JPEG oracle benchmark | JXL/Lepton/PackJPG already prove exact recompression savings | benchmark external exact transcoders before native DCT modeling |
| 4 | PNG precomp-lite | chunk structure is simple, but exact deflate reconstruction is hard | chunk manifest + IDAT split map + exact IDAT fallback |
| 5 | WebP RIFF exact | container easy, VP8/VP8L payloads harder | preserve RIFF chunks, then parse VP8L later |
| 6 | AVIF/HEIC BMFF exact | complex container and codec/licensing concerns | box-tokenization + raw payload fallback only |
| 7 | TIFF/RAW conservative | format family is huge and private-tag heavy | transform only proven uncompressed raster planes |

## Format Routes

### PNM / BMP / TIFF / RAW

```text
[██████████] first target: raw PPM / PNM image sets
[██████░░░░] next target: uncompressed BMP
[███░░░░░░░] later: uncompressed TIFF strips/tiles
[█░░░░░░░░░] last: camera RAW, conservative only
```

Byte-exact model:

- PNM: store exact header bytes/comments/whitespace; transform raster payload only.
- BMP: store file/DIB headers, palette, masks, ICC/profile bytes, row orientation, stride, and padding exactly; transform pixel array.
- TIFF: preserve endian, IFD graph, tag order, offset/value choices, strip/tile offsets, private tags, and orphan/trailing data. Transform only blocks proven to be uncompressed raster.
- RAW: treat as proprietary container first; transform only identified raw planes if exact inverse is proven.

Streams to code:

- planar channels: `R... G... B...`, or BMP `B... G... R... A...`;
- residual against reference image: `(cur - ref) mod 256`;
- per-channel spatial predictors, bitplanes for 16-bit samples;
- reference graph / MST edges for image sets.

First experiment:

```text
ppm-delta-planar+xz chain -> MST parent selection using sampled SAD / thumbnail hash
```

Sources:

- Netpbm PPM spec: https://netpbm.sourceforge.net/doc/ppm.html
- Microsoft BMP storage: https://learn.microsoft.com/en-us/windows/win32/gdi/bitmap-storage
- TIFF 6.0: https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf
- LibRaw docs: https://www.libraw.org/docs
- VCDIFF RFC 3284: https://datatracker.ietf.org/doc/html/rfc3284

### GIF

```text
[██████░░░░] implement before WebP
```

Byte-exact model:

- preserve `GIF87a` / `GIF89a`, logical screen descriptor, global/local palettes;
- preserve extension blocks, Graphic Control Extension fields, app/comment/plain-text/unknown extensions;
- parse image descriptors and LZW image data;
- store LZW minimum code size, emitted code integers, clear-code placement, code-width transitions;
- store exact data sub-block lengths and trailer byte.

First experiment:

```text
gif-exact-lzw-v0:
parse GIF -> LZW integer stream + structure streams -> entropy-code -> rebuild -> cmp
```

Baselines:

- `tar.xz -9 -e`
- `7z -mx=9 -ms=on`
- `gifsicle -O3` as pixel-lossless optimizer only, not original-byte archive proof.

Sources:

- GIF89a spec: https://www.w3.org/Graphics/GIF/spec-gif89a.txt
- GIFLIB: https://giflib.sourceforge.net/
- gifsicle: https://www.lcdf.org/gifsicle/man.html

### JPEG / JPEG XL

```text
[██████░░░░] benchmark exact external transcoders before native JPEG codec
```

Byte-exact model:

- preserve JPEG syntax layer: markers, APP/COM metadata, DQT/DHT/DAC/DRI, SOF/SOS, scan layout, restart markers, padding, byte stuffing, tail data;
- decode entropy-coded scans into quantized DCT coefficient symbols;
- entropy-code DC deltas, AC run-length events, EOB positions, magnitudes/signs, progressive refinement bits;
- rebuild original entropy byte stream exactly, including quirks.

Fastest experiment:

```text
image/jpeg-exact-oracle:
cjxl/djxl lossless JPEG, Lepton, PackJPG -> cmp original restored -> size table
```

Potential wrapper modes:

| mode | behavior |
|---|---|
| `jxl-repack` | store JXL lossless JPEG transcode only when `djxl` restores exact bytes |
| `lepton-repack` | optional exact Lepton payload |
| `raw-fallback` | store original bytes when exact recompressor fails |

Sources:

- ITU-T T.81 JPEG: https://www.w3.org/Graphics/JPEG/itu-t81.pdf
- JPEG XL: https://jpeg.org/jpegxl/
- libjxl: https://github.com/libjxl/libjxl
- Lepton: https://github.com/dropbox/lepton
- Dropbox Lepton writeup: https://dropbox.tech/infrastructure/lepton-image-compression-saving-22-losslessly-from-images-at-15mbs
- PackJPG: https://github.com/packjpg/packJPG
- Learned JPEG recompression, CVPR 2022: https://openaccess.thecvf.com/content/CVPR2022/papers/Guo_Practical_Learned_Lossless_JPEG_Recompression_With_Multi-Level_Cross-Channel_Entropy_Model_CVPR_2022_paper.pdf
- Efficient learned JPEG recompression: https://arxiv.org/abs/2308.13287

### PNG / APNG

```text
[████░░░░░░] start with exact precomp-lite, not pixel re-encode
```

Byte-exact model:

- preserve PNG signature and ordered chunk manifest;
- preserve chunk type casing, lengths, unknown/private chunks, ancillary metadata;
- preserve IDAT/fdAT split offsets because chunk boundaries are arbitrary;
- either store original zlib/deflate stream bytes, or parse enough deflate symbols to recreate identical zlib bytes;
- recompute CRCs only if rebuilt type+data bytes are exact; otherwise preserve invalid CRC cases explicitly.

First experiment:

```text
png-exact-precomp-lite:
chunk manifest + non-IDAT streams + concatenated IDAT fallback + split map -> rebuild -> cmp
```

Second experiment:

```text
deflate-symbol mode:
zlib header + deflate blocks + dynamic Huffman trees + LZ77 symbols + extra bits + Adler32
```

Sources:

- PNG spec: https://w3c.github.io/png/
- PNG chunks: https://www.w3.org/TR/PNG-Chunks.html
- RFC 2083 PNG: https://datatracker.ietf.org/doc/html/rfc2083
- zlib RFC 1950: https://www.rfc-editor.org/info/rfc1950/
- deflate RFC 1951: https://datatracker.ietf.org/doc/html/rfc1951
- oxipng: https://github.com/oxipng/oxipng
- ZopfliPNG: https://github.com/google/zopfli/blob/master/README.zopflipng

### WebP

```text
[███░░░░░░░] after GIF; RIFF exact first, VP8L syntax later
```

Byte-exact model:

- preserve RIFF header, declared size, chunk order, FourCC, chunk sizes, and odd-byte padding;
- preserve `VP8X`, `ALPH`, `ANIM`, `ANMF`, `ICCP`, `EXIF`, `XMP `, unknown chunks;
- keep `VP8 ` lossy payload raw initially;
- for `VP8L`, later parse transform chain, Huffman descriptions, LZ77 literals/lengths/distances, color-cache indexes, and ARGB residual symbols.

First experiment:

```text
webp-riff-exact-v0:
split RIFF chunks -> compress structure/metadata separately -> raw VP8/VP8L payload fallback -> cmp
```

Sources:

- WebP RIFF container: https://developers.google.com/speed/webp/docs/riff_container
- RFC 9649 WebP: https://datatracker.ietf.org/doc/rfc9649/
- WebP lossless bitstream: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification
- VP8 RFC 6386: https://datatracker.ietf.org/doc/rfc6386/

### HEIC / HEIF / AVIF

```text
[██░░░░░░░░] structured container exactness first; no pixel decode; no HEVC re-encode
```

Byte-exact model:

- parse ISO BMFF boxes preserving order, exact size form, type, UUID, unknown boxes, padding/free space;
- preserve `ftyp`, `meta`, `iinf`, `iloc`, `iprp`, `ipco`, `ipma`, `iref`, `pitm`, `idat`, `mdat`;
- split item extents from `iloc` only when exact reinsertion is proven;
- store AV1 OBUs / HEVC NAL payloads raw initially;
- preserve Exif/XMP/ICC/maker-note bytes exactly.

First experiment:

```text
avif-bmff-exact-v0:
box tokenizer + raw payload fallback + metadata stream compression -> rebuild -> cmp
```

Expected result: probably not smaller than `tar.xz` until AV1/HEVC payload syntax is modeled. The first pass is correctness and coverage.

Sources:

- AVIF spec: https://aomediacodec.github.io/av1-avif/v1.1.0.html
- HEIF technical notes: https://nokiatech.github.io/heif/technical.html
- ISO HEIF: https://www.iso.org/standard/66067.html
- libavif: https://github.com/AOMediaCodec/libavif
- libheif: https://github.com/strukturag/libheif
- GPAC MP4Box: https://github.com/gpac/gpac/wiki/mp4box

## Next Benchmarks To Run

```text
[██████████] 1. Extend image-math bench: chain vs MST for PPM planar deltas.
[██████░░░░] 2. Add GIF exact LZW parser benchmark.
[██████░░░░] 3. Add JPEG oracle harness; install or detect cjxl/Lepton/PackJPG.
[████░░░░░░] 4. Add PNG precomp-lite parser/rebuilder benchmark.
[██░░░░░░░░] 5. Add AVIF BMFF box roundtrip benchmark.
```

Do not claim general image compression until a full `.halo` archive beats
`tar.xz` / `7z` on byte-exact extraction for that specific format corpus.
