# All-capability profile verdict (B3 / B4, pinned corpora)

Date: 2026-07-10. This is the experiment the paper's limitations section named as
"the most important missing experiment": one archive with the lexical index, parity,
and per-file hash receipts all enabled, with the total overhead charged against the
size wins. Model-pinning header change (model_sha256 in header + metadata) was in
the build; these corpora use no neural lane, so it does not affect sizes.

## Protocol

- Corpora regenerated from `benchmarks/corpora/PINNED.json` generators; canonical
  tar sha256 verified byte-exact against the pinned values before measurement.
- Binary: `build/cmake-native/halo_archive_cli` (this commit).
- Every cell: pack, `verify` (must pass), `unpack`, recursive tree comparison
  against the source (must be byte-exact). All 8 cells passed all three.
- Baseline: pinned `tar.xz -9e` bytes from PINNED.json (B3: 70,240 B; B4: 13,572 B).

## Results

| corpus | config | flags | bytes | pack s | vs tar.xz -9e |
|---|---|---|---:|---:|---:|
| B3 (720 files, 5.2 MB) | noindex | `--no-index` | 66,616 | 1.47 | 0.948 |
| B3 | indexed | `--index` | 405,785 | 5.10 | 5.777 |
| B3 | parity | `--no-index --parity on` | 67,489 | 1.66 | 0.961 |
| B3 | full | `--index --parity on --file-hashes` | 405,801 | 5.03 | 5.777 |
| B4 (89 files, 3.2 MB) | noindex | `--no-index` | 12,736 | 0.20 | 0.938 |
| B4 | indexed | `--index` | 54,850 | 2.52 | 4.041 |
| B4 | parity | `--no-index --parity on` | 13,613 | 0.24 | 1.003 |
| B4 | full | `--index --parity on --file-hashes` | 54,865 | 2.36 | 4.043 |

## Verdict

- **The size win and the query capability do not coexist at these corpus sizes.**
  The lexical index costs ~339 kB on B3 and ~42 kB on B4 — it dominates the archive
  and pushes the full profile to 5.8x / 4.0x the tar.xz -9e baseline. "Simultaneously
  smaller and more useful" is FALSE for the all-enabled profile; capabilities are
  priced per profile, and the paper must claim them that way.
- **Parity is nearly free.** +873 B (+1.3%) on B3; +877 B on B4 (which tips B4 to
  1.003x tar.xz -9e — parity alone costs the size win on the small corpus, barely).
- **File-hash receipts on top of the index are noise:** +16 B (B3), +15 B (B4).
- The headline no-index sizes reproduce exactly (66,616 B / 12,736 B), matching the
  paper's abstract, and B4 indexed (54,850 B) is consistent with the refresh-era
  55,583 B data point cited in the limitations section.
- Index overhead is a fixed-ish per-term/posting cost against small corpora; whether
  it amortizes at larger corpus sizes is unmeasured and must not be claimed.

## Raw

`build/all-capability/*.halo` plus unpacked trees; results JSON mirrored in
`benchmarks/all-capability-verdict.json`.
