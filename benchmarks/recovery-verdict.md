# B8 corruption recovery verdict (re-run)

Date: 2026-07-10
Purpose: regenerate the B8 evidence with a committed verdict file; the prior
`recovery-verdict.md` cited by the status rollup was archived and lost.
Artifacts: `build/b8-recovery-2026-07-10/`.

## Corpus

Deterministic 3-file tree (seed 20260710): `README.md` 11,708 B,
`docs/spec.md` 18,498 B, `data.bin` 65,536 B seeded-random bytes.
Total raw 95,742 B.

## Protocol and results

| step | command | observed |
|---|---|---|
| pack with parity | `halo_archive_cli pack corpus a.halo --parity --no-context` | rc=0, files=3 chunks=3, archive 198,960 B, sha256 `e43c1bc8d6db2627…` |
| verify clean | `halo_archive_cli verify a.halo` | rc=0, ok=true |
| inject fault | flip 1 byte at offset len/3 (inside chunk store) | `damaged.halo` |
| verify damaged | `halo_archive_cli verify damaged.halo` | rc=1, ok=false, **localized**: `payload hash mismatch for chunk 46e22017…` |
| recover | `halo_archive_cli recover damaged.halo repaired.halo` | rc=0, recovered_chunks=[`46e22017…`], unresolved_groups=[], verify.ok=true |
| unpack + diff | `unpack repaired.halo out --overwrite && diff -qr corpus out` | rc=0, **byte-exact** |

## Classical control (same corpus, same relative fault position)

`tar -cf - corpus | xz -9` → 67,264 B; flip 1 byte at offset len/3;
`tar -xJf` → rc=2, `xz: Compressed data is corrupt`, `tar: Error is not
recoverable`. Outcome: files ordered before the damage point extract
(2 of 3 byte-exact); the file at the damage point is truncated
(20,992 of 65,536 B); nothing after the damage point is recoverable.

## Verdict

PASS. A parity-carrying `.halo` archive localizes an injected single-byte
fault to the damaged chunk by hash, repairs it from parity
(1 chunk recovered, 0 unresolved), and round-trips byte-exactly. The
equivalent solid `tar.xz` stream aborts at the damage point: partial prefix
recovery only, one truncated file, remainder lost.

Note: the parity archive costs 198,960 B for a 95,742 B corpus in this
worst-case configuration (small incompressible-heavy corpus, parity on,
3 chunks); parity overhead economics at realistic scales are not measured
here — this verdict is about localization and repair semantics.
