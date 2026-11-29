# HRR/PQ Search Side-Index Prototype

Benchmark-only side-index experiment for text search/routing. These bytes are
metadata/index bytes, not compressed archive payload bytes.

## Corpus

- path: `/home/admin/halo/benchmarks/enwik8_1mb`
- raw bytes indexed: 1000000
- chunks indexed: 977
- chunk bytes: 1024
- passage queries: 256

## Results

| method | index bytes | bytes/indexed MiB | R@1 | R@5 | R@10 | top10 lexical FP | negative accept @~95R | build s | query ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simhash256 | 35236 | 36948 | 0.559 | 0.770 | 0.828 | 0.384 | 0.004 | 0.60 | 0.383 |
| hdc1024 | 129028 | 135296 | 0.793 | 0.895 | 0.922 | 0.334 | 0.000 | 1.18 | 0.797 |
| pq128x16-k16 | 15948 | 16723 | 0.387 | 0.652 | 0.734 | 0.360 | 0.168 | 0.26 | 0.263 |

## Best Observed

`hdc1024` was the smallest measured index with recall@10 >= 0.90: 129028 bytes, 135296 bytes/indexed MiB, R@10=0.922, negative accept=0.000.

## Notes

- Source recall means the sampled query passage returned to the chunk it came from.
- Lexical false positives are top-10 results sharing less than 25% of unique query tokens.
- Negative accept rate uses synthetic out-of-corpus token queries and a same-run threshold; it is a routing smoke metric, not a calibrated product threshold.
- PQ codebook bytes are counted as fp16-equivalent metadata bytes; this favors realistic storage over numpy in-memory size.
