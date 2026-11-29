# HALO: the archive is the interface

```text
15 versions -> full indexed .halo -> MCP indexed search + bytes_consulted
one source file -> separate live .halo -> grep/read + verified citations
B4 .tar.gz -> smaller .halo -> original .tar.gz, bit-for-bit
v00-v06 shared prime -> deliver full v07-v14 history -> exact tree + missing-prime refusal
one flipped payload byte -> verify fails -> recover -> identical tree
```

From the repository root:

```bash
demo/hackathon/run.sh
# Unattended acceptance/rehearsal:
HALO_DEMO_FAST=1 demo/hackathon/run.sh
```

The command builds `halo_cli`, `halo_archive_cli`, and `halo_container_cli` if
missing, in `build/cmake-native` by default (`-j2`). Existing executables are
used as-is: rebuild them yourself when changing native source. Set
`HALO_DEMO_BUILD_DIR=/tmp/halo-build-Showcase` or another build directory to
use an isolated build. The run does real compression, SDK requests, restoration,
corruption, verification, and parity recovery. It does not replay a transcript.
All demonstration data and archive files live in one temporary directory,
removed on success, failure, or Ctrl-C. Build outputs and the existing uv cache
are intentionally retained. `NO_COLOR=1` disables terminal colors; non-TTY output
is automatically plain. Interactive pauses are skipped with `HALO_DEMO_FAST=1`.

## Before going on stage

Have a C++20 compiler and CMake (HALO itself has no third-party dependencies and
builds offline), plus Python 3, `uv`, GNU `tar`, `xz`, `zip`, `diff`, and `cmp`
for live comparisons against other formats. `gzip` and `readelf` are optional:
Python gzip is the fallback; dependency inspection is skipped explicitly when
readelf is absent.

Prepare the official Python SDK in uv's cache **before disconnecting**:

```bash
uv run --no-project --with mcp python -c 'import mcp'
```

During the demo every SDK invocation uses `uv run --offline --no-project --with
mcp`; it fails visibly if the prerequisite was not prepared. There is no
hand-written protocol substitute. Have the pinned B3 and B4 source trees available:

```bash
python3 benchmarks/corpora/gen/generate_corpus.py b3_halo_versions_small build/autoresearch-inputs/b3_halo_versions_small
python3 benchmarks/corpora/gen/generate_corpus.py b4_docs_json_corpus build/autoresearch-inputs/b4_docs_json_corpus
```

The normal core demonstration has no network activity. If `claude` is installed,
`HALO_DEMO_CLAUDE=1` enables a clearly optional network-backed question using
`claude -p --mcp-config`. This can send archive source spans to the configured
Claude provider: opt in only when appropriate. Missing CLI/authentication,
nonzero exit, or the 30-second timeout never fails the core demo.

## Talk track (target: at most 180 seconds of unattended live acts)

1. **History, counted rather than hyped.** “This is the pinned B3 corpus: 15
   synthetic versions of a real-source snapshot. Here are actual complete ZIP,
   tar.xz, and HALO bytes from this run.” The earlier HCM3 no-index result is
   41,851 B; indexed HCM3 measured 52,069 B. Point at the exact live bytes,
   ratios, and signed deltas. Live flags are `--index --no-context --parity off
   --solid --codec auto`; this is not the smaller no-index benchmark profile.
   The full B3 and B4 `.tar.gz` packs and the full next-eight priming workflow
   start in the background immediately. Priming packs, asserts automatic
   `cm3-primed` selection, unpacks with the prime, and runs `diff -r` while the
   other acts proceed. No prerecorded archive is passed off as a live result.
2. **Ask the archive.** “Not an extracted directory, not an HTTP service.”
   The official MCP SDK starts `halo mcp` on **that same full B3 indexed
   archive**, calls `archive_info`, and searches for `compression`. The
   client requires actual results, `mode: "index"`, and positive
   `bytes_consulted.total`; scan fallback fails the act. Show that count, not a
   claim of zero I/O.

   A second SDK session explicitly targets a **separate one-file archive**
   made live from B3's pinned v14 `halo_cli.cpp` (6,871 raw B, with actual
   archive bytes printed). It greps for `int main` and reads five lines
   around the hit. This small specimen proves span semantics without
   spending another full solid-history decode on stage; it is not the
   indexed-search target. Point to the `halo:///...#L...` citation and
   SHA-256. The client independently checks the span hash and resolves the
   citation resource back to the same text. Empty server-working-directory
   listings before and after demonstrate no extraction there. Content
   decodes in memory; no claim of zero decode work or no OS/cache writes
   anywhere is made.
2.5. **Your existing compressed artifact, returned exactly.** “This starts as a
   `.tar.gz`, not an uncompressed directory.” At startup Python `tarfile`
   constructs a deterministic GNU-format B4 tar with fixed uid/gid/mtime,
   normalized modes, and sorted paths. The runner uses `gzip -n -9` if installed,
   otherwise Python `gzip.compress(compresslevel=9, mtime=0)`, and announces which.
   Its HALO encode starts immediately in the background, alongside history and
   priming. Show actual `.tar.gz`, contents tar.xz -9e, and complete HALO bytes
   plus both ratios; the “41x” headline is an earlier result, not a promised
   constant. Unpack and run real `cmp`, then show SHA-256 for both compressed
   files. The exact compressed wrapper is restored, not merely equivalent tar
   contents. The xz control compresses the same uncompressed tar bytes.
3. **Shared knowledge changes delivery.** “The receiver already has v00-v06.
   Only v07-v14 are new.” This is the full pinned eight-version subtree,
   not a reduced source specimen. The earlier headline was about 3,646 B
   conditional versus 43,023 B unprimed; trust the exact live result shown.
   The worker uses the default `--prime older --no-index` path, without a
   forced codec, and asserts that every chunk actually selected `cm3-primed`.
   Packing, unpacking with the prime, and recursive `diff -r` all start in
   the background at launch and must finish successfully before this act
   reports a match. Show conditional archive bytes, canonical prime bytes,
   and the cold-receiver total. The xz/ZIP controls are self-contained;
   priming is not free. Deliberately omit the prime and show the required
   prime SHA-256 refusal.
4. **A payload byte flips.** A small actual archived C++ source file keeps this
   act fast. Pack with `--parity on`, read the native metadata to select a real
   chunk payload (not the header/footer), and flip exactly one byte in Python.
   The real verify report must say `ok: false`. The exact native repair command
   is `halo recover damaged.halo repaired.halo` (archive CLI: `recover`). Show
   recovered chunk identity, verify again, unpack, and `diff -r`. The size table
   includes parity overhead against xz and ZIP. This demonstrates one payload
   fault, not recovery from arbitrary metadata or multi-byte corruption.
5. **Close on evidence and interface.** The final enwik8/B3/B4 scoreboard is
   explicitly labeled **measured on this machine earlier**, not freshly rerun.
   enwik8 rows are full HCM3/HBP3 raw streams, not complete archives: plain
   HCM3 is 19,133,360 B (1.5306688 bits/char); HBP3 is 19,145,245 B
   (1.5316196 bits/char). Both restore all 100,000,000 bytes exactly. Say the
   honest loss out loud: the built-in prior makes this corpus 11,885 B larger.
   Timings and process peak RSS are printed, including cold-prior construction
   for encode and a warm same-process prior for decode; these frozen-source
   measurements ran under contention, not isolated-core conditions.
   B3/B4 are complete no-index archives versus canonical tar.xz, unlike the
   indexed live history artifact. “An archive that an agent can ask, cite,
   verify, and repair—not merely unpack.” Encryption/signatures/optimization
   are listed as shipped features, not claimed to have been exercised here.
   Live `readelf -d halo_archive_cli` NEEDED entries substantiate the zero
   third-party dynamic-dependency claim when available. libc/libstdc++ and
   standard libm/libgcc compiler-runtime support are distinguished from
   third-party format/crypto libraries; unexpected libraries fail the claim.

Wall time depends on contention and the current codec. The script prints an
act summary and live act time, excluding any initial build; it is a compression
demonstration, not a speed benchmark. Background packs run concurrently;
there are no workstation-specific measurement locks in the demo. The final
timing table shows preparation and each act so contention remains visible. There is no fake fast
path: `HALO_DEMO_FAST=1` removes only pauses. The MCP span specimen is small;
priming always uses all eight newer versions in both interactive and unattended modes. An offline, unattended run
must finish all acts and exit zero before a presentation. All printed live
archive sizes include their full container and features; no payload-only size
is substituted.

## Recorded unattended rehearsal

The current-tree indexed build completed all acts with exit **0**:

```bash
taskset -c 0-2,4-6 env HALO_DEMO_FAST=1 \
  HALO_DEMO_BUILD_DIR=/tmp/halo-build-Showcase/current demo/hackathon/run.sh
```

Measured under contention on the shared workstation, not an idle-laptop promise:

| Live phase | Wall seconds |
|---|---:|
| Preparation before Act 1 | 1.3 |
| Act 1: full indexed B3 history | 114.3 |
| Act 2: indexed MCP search + small-span proof | 1.4 |
| Act 2.5: exact `.tar.gz` restoration | 63.8 |
| Act 3: full next-eight priming, background unpack + diff | 82.3 |
| Act 4: payload tamper + repair | 0.0 (rounded) |
| Act 5: scoreboard + readelf | 0.0 (rounded) |
| **Total live acts, build excluded** | **263.0** |

The runner's entire command wall time was 264.31 s. This full-next-eight rehearsal
supersedes the 171.8 s reduced-prime rehearsal: the reduced priming specimen is
no longer used. It exceeds the 180 s show target under measured contention;
no idle-laptop timing is claimed. The earlier full demo was recorded at 267.8 s.
Size/compression work is real in both modes; only pauses depend on `HALO_DEMO_FAST`.
The full priming workflow overlaps the earlier acts, but the last 82.3 s of
its completion and the next-eight comparison controls remain visible in Act 3.

```text
ACT SUMMARY | history packed | MCP cited, 0 extracted | .tar.gz cmp MATCH
            | --prime diff MATCH + missing-prime refusal | tamper detected + repair MATCH
            | scoreboard + live readelf dependency proof
```

Observed bytes: full indexed B3 52,069; MCP indexed search consulted 8,810;
separate span specimen 6,871 raw / 2,439 archived; B4 `.tar.gz` 319,337 / 7,717
archived (41.38x, exact compressed file back); **full v07-v14 conditional archive
3,646 B for 384 files / 2,785,877 raw B**, plus **2,452,612 canonical prime B**
from v00-v06, cold total **2,456,258 B**. Automatic selection of `cm3-primed`
was asserted for every chunk; background unpack and recursive diff matched;
omitting the prime failed with the required SHA-256 identity. Same-newer-tree
controls were 65,216 B tar.xz and 804,858 B ZIP. The parity specimen was 4,148 B.
Its overhead and the priming cold-receiver costs remain visible on screen.

Live NEEDED entries were `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, and
`libc.so.6`, with no third-party dynamic library.
