# Exact DEFLATE replay fixtures

`generate.py` uses external tools only to produce test streams. HALO's encoder,
inflater, recipe analysis and reconstruction have no runtime dependencies on
those tools. The manifest records the commands and hashes of the checked-in
16 KiB prefix and 128 KiB GNU block-policy slice. The same generator also
measures the full input tar and its first 1,000,000 bytes in its work directory.

## Recipe compatibility

Modes 1 (native parameters) and 2 (literal-free structural programs, optionally
raw-DEFLATE compressed) retain their existing representations and decoders.
Mode 3 is a predictive structural recipe. Its byte layout is:

- mode byte `3`, then predictor level byte (`6` or `9`);
- canonical base-128 integers: compressed extent, structural program size,
  uncompressed correction size;
- one native raw-DEFLATE stream containing the correction program.

The predictor is HALO's existing deterministic encoder, window 15, memory 8,
default strategy and native block policy. Analysis tries levels 6 and 9 under
shared 32 MiB input / 256 Mi-operation match-search limits and chooses the
smallest complete recipe, including the old structural alternative. Native
parameter recipes still take precedence.

Corrections align token decisions by inflated byte offset, not by token ordinal
or predicted block boundaries. Each original block records its exact header
bit count and header XOR against the corresponding predicted block (zero bit
count means unchanged). Thus tree encodings, block types, final flags and stored
alignment bits survive, even when different trees describe identical lengths.
Compressed blocks then record their inflated byte extent and alternating runs
of correct predicted decisions and explicit replacements. Replacements are
literal runs or original length-code / extra-bit / signed distance corrections.
Literal values are never stored: they come from the inflated payload. A match's
length code is retained rather than normalized, including the alternative code
284 representation of length 258. Terminal padding is also retained.

Reconstruction regenerates the predictor, applies the bounded corrections to
recover the old structural program, then uses the existing validating replay
engine. Output extents, canonical integers, allocation sizes, block and token
counts, match validity, compressed correction consumption, and terminal padding
remain checked. Analysis also requires byte-identical structural-program and
compressed-stream reconstruction before returning a predictive recipe.

`halo_deflate_replay_test` covers old recipes, forced predictive literal/match
edits, alternative length 258, nonzero padding, truncation, malformed sizes and
output budgets. `halo_deflate_replay_vectors.py` checks the zlib parameter matrix,
preset dictionaries, GNU flavor fixtures and the external encoder fixtures.

## Measured comparison

Input: `/tmp/hcm-eval/b4_docs_json_corpus.tar`, 3,287,040 bytes, SHA-256
`da2ba31cdb826d3ee14a6c92b52facf4a5d94809240fe80e68ff72fa0c5a3892`.
The slice is its first 1,000,000 bytes. Both runs use the same regenerated
streams, with the exact tool invocations in `generate.py` (single-threaded
7-Zip/pigz). This remeasurement, not historical rounded figures, supplies the
before column. All eight before/after pairs reconstructed byte-exactly.
Machine-readable numbers are in `replay_measurements.json`.

| Input | Encoder | Compressed bytes (unchanged) | Before recipe | After recipe | Delta bytes | Before overhead | After overhead |
|---|---|---:|---:|---:|---:|---:|---:|
| b4-tar | 7zip-9 | 305,092 | 94,915 | 41,961 | -52,954 | 31.11% | 13.75% |
| b4-tar | pigz-9 | 316,601 | 43,638 | 2,209 | -41,429 | 13.78% | 0.70% |
| b4-tar | pigz-11 | 304,763 | 70,287 | 24,723 | -45,564 | 23.06% | 8.11% |
| b4-tar | zopfli | 304,698 | 50,689 | 13,824 | -36,865 | 16.64% | 4.54% |
| b4-prefix-1MB | 7zip-9 | 13,873 | 1,609 | 1,002 | -607 | 11.60% | 7.22% |
| b4-prefix-1MB | pigz-9 | 13,695 | 1,475 | 525 | -950 | 10.77% | 3.83% |
| b4-prefix-1MB | pigz-11 | 13,379 | 1,848 | 1,131 | -717 | 13.81% | 8.45% |
| b4-prefix-1MB | zopfli | 13,024 | 1,107 | 529 | -578 | 8.50% | 4.06% |

All after recipes use mode 3. Recipe total: 265,568 -> 85,904 bytes, a
179,664-byte (67.65%) reduction across these eight streams. This sums two
overlapping inputs for comparison, not independent corpus coverage.

Throughput uses inflated decimal MB per wall-clock second, one observed run
per cell, Release build. Measurements acquired a shared heavy-process lock;
other workers may occupy the second shared slot. These are not speedup claims.

| Input | Encoder | Analyze before MB/s | Analyze after MB/s | Reconstruct before MB/s | Reconstruct after MB/s |
|---|---|---:|---:|---:|---:|
| b4-tar | 7zip-9 | 7.92 | 4.76 | 179.81 | 25.23 |
| b4-tar | pigz-9 | 8.37 | 4.81 | 198.97 | 21.06 |
| b4-tar | pigz-11 | 7.91 | 4.72 | 190.13 | 20.52 |
| b4-tar | zopfli | 7.62 | 4.68 | 180.61 | 21.69 |
| b4-prefix-1MB | 7zip-9 | 2.32 | 2.14 | 984.07 | 59.34 |
| b4-prefix-1MB | pigz-9 | 2.32 | 2.28 | 997.88 | 59.88 |
| b4-prefix-1MB | pigz-11 | 1.58 | 2.18 | 560.01 | 46.31 |
| b4-prefix-1MB | zopfli | 1.38 | 2.30 | 599.63 | 58.00 |

Tradeoff: the smaller recipe requires regenerating a native prediction during
reconstruction. On the full tar this reduces reconstruction from 180-199 MB/s
to 21-25 MB/s. Exact parameter recipes do not enter the new predictor search,
and structural mode 2 remains the fallback when corrections are not smaller
or the deterministic predictor work budget is exhausted.

Reproduction (baseline executable must be built from the pre-change source):

```sh
cmake -S . -B /tmp/halo-build-DeflateRecipe2 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/halo-build-DeflateRecipe2 --target halo_deflate_replay_test -j2
flock /tmp/hcm3-measure-0.lock python tests/fixtures/deflate/generate.py \
  --tar /tmp/hcm-eval/b4_docs_json_corpus.tar \
  --work /tmp/halo-build-DeflateRecipe2/fixtures \
  --runner /tmp/halo-build-DeflateRecipe2/baseline_replay_test
# Preserve results.json before the second run.
flock /tmp/hcm3-measure-0.lock python tests/fixtures/deflate/generate.py \
  --tar /tmp/hcm-eval/b4_docs_json_corpus.tar \
  --work /tmp/halo-build-DeflateRecipe2/fixtures \
  --runner /tmp/halo-build-DeflateRecipe2/halo_deflate_replay_test --reuse
ctest --test-dir /tmp/halo-build-DeflateRecipe2 -R halo_deflate_replay \
  --output-on-failure -j1
```

