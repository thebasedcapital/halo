# StaticPrior provenance and contamination boundary

## Construction fixed before evaluation

`static_prior_blob.hpp` contains a pinned 1,048,576-byte numeric byte array. The 64 KiB and 256 KiB variants consume its first 65,536 and 262,144 bytes respectively. Each 8 KiB unit consists of 4 KiB of SQLite's public-domain C API header followed by 4 KiB of public-domain literary prose. Thus every size has exactly 50% header and 50% prose by source bytes. Source selection, order and mixture were fixed before any evaluation results. `build_corpus.py` reproduces this array from the pinned source snapshots. `MANIFEST.json` records SHA-256 values.

No bytes were sourced from HALO, any evaluation input, enwik8/enwik9, GPL compressors or other workers' directories. Evaluation inputs are opened only by measurement code as coding targets. HALO's original MIT compressor implementation is copied only as program code, never as training data. The only cmix/paq algorithm description consulted was `docs/cleanroom/cmix.md`; no GPL source, dictionaries, tables or weights were read.

## Prior sources

| Source | Provenance | License / status | Bytes selected |
|---|---|---|---|
| `sources/sqlite3.h` | Snapshot of `/usr/include/sqlite3.h`, authoritative SQLite public C API header; source SHA-256 `068f6e5a74f493589d53db85ae489c9e29793e39a4a6d6777f0b109a2fd73a5e` | Public-domain dedication in header lines 1–9; packaged SQLite public-domain notice pinned as `sources/SQLITE-LICENSE.txt`. Header is deliverable library code, not separately licensed build/documentation files. | First 32,768 / 131,072 / 524,288 bytes |
| `sources/persuasion.txt` | Jane Austen, *Persuasion* (1818), Project Gutenberg ebook 105; https://www.gutenberg.org/ebooks/105.txt.utf-8 ; downloaded 2026-10-20 | Public-domain literary work; Gutenberg wrapper/license preserved in source snapshot, excluded from trained bytes. Austen died 1817. | Beginning of normalized body, within each prose quota |
| `sources/roughing-it.txt` | Mark Twain, *Roughing It* (1872), Project Gutenberg ebook 3177; https://www.gutenberg.org/ebooks/3177.txt.utf-8 ; downloaded 2026-10-20 | Public-domain literary work; Gutenberg wrapper/license preserved in source snapshot, excluded from trained bytes. Twain died 1910. | Only remainder of 524,288-byte prose quota after Austen; smaller priors do not reach this source |

Book normalization replaces CRLF with LF, selects between the Gutenberg START/END markers (excluding markers), strips surrounding whitespace and adds one trailing LF. The prose stream is Austen followed by Twain. Reproduction and exact selected ranges are specified by the generator. Gutenberg publications were downloaded with their complete notices retained; only public-domain book bodies are compiled into the prior. Public-domain status should be assessed for distribution jurisdictions; no third-party executable/library dependency is introduced.

## Held-out sources (never training bytes)

| Target | Provenance | License / status | Selection |
|---|---|---|---|
| `heldout/dubliners.txt` | James Joyce, *Dubliners* (1914), https://www.gutenberg.org/ebooks/2814.txt.utf-8 ; downloaded 2026-10-20, complete download pinned as `sources/holdout-dubliners.txt` | Public-domain book (Joyce died 1941); source Gutenberg license retained | First 262,144 normalized body bytes |
| `heldout/uv.h` | Snapshot of installed `/usr/include/uv.h`; https://github.com/libuv/libuv ; full header retained | MIT; Joyent/Node contributors header notice retained, packaged libuv notice pinned at `sources/LIBUV-LICENSE.txt` | Entire 73,038-byte header |
| `heldout/stations.json` | Original deterministic synthetic weather-station records authored for this experiment in `build_corpus.py`; no corpus-derived identifiers or data | To the extent copyright subsists, dedicated to the public domain under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/); same dedication for the generator's synthetic record construction | Entire 202,712-byte JSON |

The held-out source projects/authors differ from the prior sources. The JSON is intentionally synthetic and structurally repetitive; its result must not be represented as a natural-JSON benchmark. No held-out bytes were added to a subsequent prior.

## Deployment accounting

The built-in array costs 64 KiB / 256 KiB / 1 MiB of uncompressed read-only program data for a size-specific build, separately from compressed stream bytes. The experimental binary includes the complete 1 MiB array so one executable can measure every prefix. A deployed winner should compile only its selected prefix. Model construction replays the selected prefix exactly once per process, then `PrimedModel` deep-clones the learned predictor for each nonempty encode/decode stream; input history contains the same prior prefix, allowing the existing match models to refer to it. The existing HPM2 stream header carries the prime length, FNV-1a digest, and table bits; the prior itself is never emitted per stream.

## HALO HCM3 deployment

HALO stores the complete 1,048,576-byte prior in
`native/halo_cm3_prior.bin`. The pure-CMake build generator validates its size
and SHA-256, then emits C++ array literals in the build directory; the small
`native/halo_cm3_prior.cpp` wrapper defines the array declared in
`native/halo_cm3_prior.hpp`. Native and cross builds use the same generator.
Its SHA-256 is
`5edf9239332cce41dc72502e0a3e332b5cd3f95ef2becc1c291a77b48d0d6050`.
The frozen HBP3 stream stores target size and prior size as unsigned varints,
the first eight SHA-256 bytes in digest order (`5e df 92 39 33 2c ce 41`),
then the table-bits byte and arithmetic body. The process-wide HCM3 snapshot
uses tables selected from prior size + 8 MiB and is constructed by a
thread-safe function-static, then deep-cloned per nonempty stream.
HPM3 remains a separate external-prime format using FNV-1a in its header.
The original experimental accounting above describes the source experiment,
not the deployed HCM3 stream magic.

`licenses/SQLITE-LICENSE.txt` retains the upstream SQLite notice;
`licenses/persuasion-GUTENBERG.txt` and
`licenses/roughing-it-GUTENBERG.txt` retain the downloaded book notices.
`licenses/LIBUV-LICENSE.txt` pertains only to the held-out experiment and is
retained for provenance, not because libuv bytes are compiled into the prior.
