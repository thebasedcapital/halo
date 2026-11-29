# Cross-file solid groups for binary data

`halo_archive_cli pack` content-defines chunks of large files (16-256 KiB, mean 64 KiB).
Before this change every chunk that had no structural lane (executables, shared
objects, game assets, anything non-text) was stored as its own zstd frame, so each frame
restarted its match history. On 40 shared objects plus a source tree (195 MB) that meant
2,225 independent frames averaging 86 KiB.

`plan_binary_chunk_groups` (native/halo_archive_cli.cpp) now concatenates consecutive
first-seen chunks, across file boundaries and in archive order, into contexts of at most
8 MiB (`kSolidWholeCorpusMaxRaw`) and codes each as one frame.

* Codec: whatever `encode_prepared_chunk` picks for the context (zstd, bcj-zstd, bcj-xz;
  CM3 variants outside `--profile hot`). `--profile hot` uses zstd level 3 on the context
  (`kHotGroupZstdLevel`): levels >= 4 select the optimal parser, which ran at about
  0.5 MB/s on this machine, far outside a hot budget.
* Plain vs BCJ-filtered HCM3 (default/archival profiles): a unit with detected executable
  regions runs plain HCM3 only when the branch filter shrinks a native zstd-3 proxy by less
  than 1% (`plain_cm3_candidate_needed`); otherwise only the filtered HCM3 candidate competes
  with the zstd/xz lanes (a context headed for filtered HCM3 also skips its plain zstd-19 frame; the
  filtered zstd frame is the incumbent). Units without executable regions are unchanged. The proxy depends only
  on the bytes, so archives do not depend on `--jobs`. `HALO_TRACE_SELECT=1` prints each
  decision to stderr; `tests/binary/test_bcj_selection.py` covers the rule.
* Deduplication is unchanged: a chunk that occurs again (same file twice, two files sharing
  a region) keeps pointing at the slice of the first copy; no second copy is stored.
* A group is kept only if it beats the sum of the independent frames by at least 64 bytes
  per slice, so incompressible data (already raw chunks) is never grouped by itself.
* Manifest: members reference `{hash: group, solid_offset, solid_size, sha256}`; this is the
  same slice reference the per-file contexts of the default profile already use, so old
  readers and `unpack --in-place` need no change. Old archives decode exactly as before.
* `--profile hot` skips the per-chunk frames for multi-chunk files (they are only produced
  on demand if a group is rejected), so grouping does not pay for encoding twice.

## Tradeoff

Reading one file (or one chunk) out of a group decodes the whole group, at most 8 MiB, instead
of only that file's chunks: a few milliseconds at zstd speed, but more than the roughly 86 KiB
a lone chunk cost. Every decode unit stays <= 8 MiB, the bound `unpack --in-place` relies on.
Group size barely matters for ratio on this data (hot, 195 MB set, level 3: groups of 1, 2, 4 and
8 MiB gave 75.35, 75.10, 75.73 and 75.61 MB, a spread under 1 %), so 8 MiB is kept: it is the
bound the format already uses and gives stronger levels the most context to work with.

The default (non-hot) profile already coded each file (or each <= 8 MiB range of a larger
file) as one CM3/zstd-19 context, so it never had the 2,225-small-frame problem: on the 195 MB
set it measured 45,987,186 B before this change (78 chunks, 29 of them independent zstd frames)
and 45,673,387 B after (52 chunks, 1 independent frame); only the leftover CDC frames go through
the planner there. Its cost is time: roughly 66-80 minutes to pack and 50-54 minutes to unpack
on one core, because CM3 is symmetric.
