# HRR Bundle Recall vs Capacity Load

HALO_SPEC.md roadmap item 2 (Prototype B measurement). Binary hypervectors,
XNOR role binding (`chunk_pos:{p}`), majority-rule bundling, nearest-neighbor
cleanup against a 4608-item table (>= 4096 distractors per query),
as ported to `native/halo_bench_research.cpp hrr`. Seed 42, >= 256 queries per cell.

## D = 1024

| N (bindings) | queries | top-1 recall | mean sim (correct item) | mean margin |
|---:|---:|---:|---:|---:|
| 2 | 256 | 1.000 | +0.502 | +0.1946 |
| 4 | 256 | 1.000 | +0.375 | +0.1305 |
| 8 | 256 | 1.000 | +0.274 | +0.0805 |
| 16 | 256 | 0.996 | +0.198 | +0.0418 |
| 32 | 256 | 0.785 | +0.141 | +0.0132 |
| 64 | 256 | 0.336 | +0.103 | -0.0060 |
| 128 | 256 | 0.094 | +0.071 | -0.0219 |
| 256 | 256 | 0.016 | +0.050 | -0.0317 |
| 512 | 512 | 0.000 | +0.037 | -0.0388 |

## D = 4096

| N (bindings) | queries | top-1 recall | mean sim (correct item) | mean margin |
|---:|---:|---:|---:|---:|
| 2 | 256 | 1.000 | +0.500 | +0.2217 |
| 4 | 256 | 1.000 | +0.374 | +0.1586 |
| 8 | 256 | 1.000 | +0.272 | +0.1077 |
| 16 | 256 | 1.000 | +0.196 | +0.0692 |
| 32 | 256 | 1.000 | +0.140 | +0.0414 |
| 64 | 256 | 1.000 | +0.100 | +0.0212 |
| 128 | 256 | 0.770 | +0.071 | +0.0069 |
| 256 | 256 | 0.309 | +0.050 | -0.0037 |
| 512 | 512 | 0.084 | +0.035 | -0.0109 |

## D = 16384

| N (bindings) | queries | top-1 recall | mean sim (correct item) | mean margin |
|---:|---:|---:|---:|---:|
| 2 | 256 | 1.000 | +0.500 | +0.2357 |
| 4 | 256 | 1.000 | +0.375 | +0.1732 |
| 8 | 256 | 1.000 | +0.274 | +0.1229 |
| 16 | 256 | 1.000 | +0.197 | +0.0840 |
| 32 | 256 | 1.000 | +0.140 | +0.0556 |
| 64 | 256 | 1.000 | +0.099 | +0.0354 |
| 128 | 256 | 1.000 | +0.070 | +0.0209 |
| 256 | 256 | 1.000 | +0.050 | +0.0104 |
| 512 | 512 | 0.814 | +0.035 | +0.0034 |

## Conclusion

Recall degrades gracefully with load, exactly as the spec's "routing structure" framing assumes: the unbound vector's similarity to the true item falls roughly as 1/sqrt(N) while the 4096+ distractors stay near zero, so recall holds at 1.0 until the signal margin crosses the distractor noise floor and then rolls off sharply. At the package's shipped D=1024, top-1 recall is >= 0.99 up to N = 16 bindings per bundle; D=4096 extends that to N = 64, D=16384 extends that to N = 256 (capacity scales roughly linearly with dimension, about D/64 bindings at the 99% level against this table size). Practical guidance: with 64 KiB average CDC chunks, a D=1024 per-file bundle routes reliably for files up to ~16 chunks (~1 MiB); larger files or directory-level bundles should either split into multiple bundles or move to D=4096/16384. Beyond capacity the index only loses precision, never correctness of the archive — a cleanup miss routes to a wrong chunk candidate, which the optional exact-recall ANN tier or a chunk-hash check catches, consistent with HALO's rule that the HRR index is never the data of record.
