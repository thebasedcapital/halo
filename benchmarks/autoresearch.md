# Autoresearch: measured compression, separate capability evidence

```text
Pinned B3 + B4 -> fresh complete archives -> verify -> unpack -> exact tree compare
                                                           |
                                                           v
                                               geometric-mean size score

Images + two GGUFs + eight LoRAs + query + sync + native guards -> separate evidence
Pinned Q8 model -> bounded B2 slice + full pinned B10 archive (not the fast score)
Historical paper verdicts --------------------------> references, not new passes
```

This protocol separates a practical classical hill-climbing objective from the broader claims in `paper/halo-paper.tex` and the HDET1 companion paper. A successful small capability smoke does **not** reproduce a historical paper workload, establish a size win against an unmeasured baseline, or demonstrate semantic retrieval quality.

## Setup and commands

Run from the repository root. Python uses only the standard library. Native packing also invokes installed external codecs; Python's lack of third-party dependencies does not make the native codec toolchain optional.

```bash
# Fetch/check the private pinned JSON header and build Release native tools.
bash scripts/autoresearch_setup.sh

# Rebuild full reference aa60a119ab2bac6201f74c198d2ea7ea8684aae6 in build/,
# and fetch/check official 7-Zip 26.04 locally (no sudo or worktree checkout).
bash scripts/hillclimb_baselines.sh

# Root entrypoint builds the fast-run binaries before executing its harness.
./autoresearch.sh

# Direct fast invocation is useful only after that build is current.
python3 scripts/autoresearch_bench.py

# Legacy extended capability cases (does not build or fetch inputs).
python3 scripts/autoresearch_extended.py

# Resumed lanes: run sequentially; core materializes B3/B4 used by sync.
python3 scripts/hillclimb_suite.py --lane core
python3 scripts/hillclimb_suite.py --lane sync
python3 scripts/hillclimb_suite.py --lane search
python3 scripts/hillclimb_suite.py --lane images
python3 scripts/hillclimb_weights.py --lane all --layout file
python3 scripts/hillclimb_edges.py

# Standalone native demo: same tiny corpus, explicit minimum index budget.
build/autoresearch-native/halo_bench_search \
  --json build/native-search.json --md build/native-search.md

# Exact PNG bitstream boundaries and malformed native-frame behavior.
python3 scripts/hillclimb_png.py --mutations 64
cmake --build build/autoresearch-native --target halo_png_structure_probe_asan -j 4
python3 scripts/hillclimb_png.py \
  --probe build/autoresearch-native/halo_png_structure_probe_asan --mutations 64

# Model-backed full B10 and bounded B2 slice, using the pinned Q8 model.
bash scripts/autoresearch_setup.sh --neural
python3 scripts/hillclimb_suite.py --lane neural
```

The configured native tree is `build/autoresearch-native`, Release, with LLAMA support off. The setup supplies `build/autoresearch-deps/include/nlohmann/json.hpp`; its pinned SHA-256 is `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63`. Do not silently fall back to pre-existing `build/cmake-native` executables: their presence is not freshness evidence. The extended runner does not build, fetch models/corpora, run compiler matrices, or import the fast harness.

System prerequisites include a C++ toolchain, CMake, curl, tar, zlib, Zstandard, OpenSSL and liblzma development packages, plus `xz`, `zstd`, `gzip`, `bzip2`, `zip` and `rsync` for the measured matrix. Setup does not install system packages; see the README's distribution-specific dependency commands. `bash scripts/hillclimb_reference.sh` prepares only the reference binaries. Its source snapshot is materialized with `git archive`, never checkout/reset. Baseline setup also checks the 7-Zip release archive SHA-256 `fc0327ba27e89bd086cf426dff17d77de582953cdbbc10a6576540a06853ffcd` and places `7zz` under `build/autoresearch-tools/bin`; runners search that directory themselves.

The resumed suite freezes archive/query/sync executables and its driver in each run directory. The weights runner separately freezes binaries, source snapshots and tool identities. Its observed `worktree_changed_during_run=true` records concurrent source research, not corruption of those frozen executable/input pins. Results remain attributable to their retained executable hashes, not to an assumption that the live worktree never changed.

Fast artifacts live in a fresh directory under `build/autoresearch-runs`; generated input snapshots live under `build/autoresearch-inputs`. Extended artifacts live in a unique `build/autoresearch-extended/<run>/` directory. Both runners print `ASI <results.json path>`. Retain JSON together with archives, inputs, unpacked trees, and command logs; a detached success line is not sufficient evidence.

## Fast score and acceptance

Inputs and historical classical baselines come from `benchmarks/corpora/PINNED.json`, not whatever files happen to be in the working tree:

| Input | Files | Raw bytes | Canonical tar SHA-256 | tar.xz -9e bytes |
|---|---:|---:|---|---:|
| B3 `b3_halo_versions_small` | 720 | 5,224,797 | `b6dcd4572149e138cca6cdbdbd1b176555c59fcc512d3e4ee14cd7ad59702467` | 70,240 |
| B4 `b4_docs_json_corpus` | 89 | 3,233,189 | `64d077f5b114782a674a448ce3bfff7e35fa29ef0a263a3f75c69dda628dde3c` | 13,572 |

The primary metric is higher-is-better:

```text
archive_ratio_geomean = sqrt((70240 / B3_archive_bytes) *
                            (13572 / B4_archive_bytes))
```

`B3_archive_bytes` and `B4_archive_bytes` are the **entire actual `.halo` file sizes**: payload, header, metadata, manifest, footer, and any enabled sections. They are not raw codec blobs, estimates, rounded ratios, or totals that omit metadata. A score above 1 means a geometric-mean advantage against those pinned tar.xz baselines; it does not imply that both individual corpora won. Report each corpus separately.

The score profile is fixed:

```text
--no-index --no-context --parity off --solid --codec auto
```

Do not turn an indexed, parity-enabled, neural, or lossy profile into the same score row. Inputs must match the canonical pins and expected file/byte totals. Every candidate must successfully pack, verify, unpack, and compare the complete relative path set and file bytes. Missing/extra files and wrong bytes are failures, regardless of a smaller artifact. Emit `correctness_failures=0` only after **all** correctness guards have passed; incomplete runs are not zero-failure successes. Emit `b3_bytes`, `b4_bytes`, `pack_seconds`, and `unpack_seconds` alongside the primary metric. Operation timings are local elapsed times, not controlled multi-machine throughput results.

The canonical tar pin includes metadata as well as payload bytes: notably the generated tree's root directory mode is `0775`, independent of the caller's umask. Restore the pinned metadata when materializing snapshots rather than changing the expected pin or accepting a different hash. This is input canonicalization, not permission preservation evidence from archive unpack.

The classical reference explicitly uses `xz --threads=1 -9e -c`. XZ 5.8.3's default multithread framing added 8 bytes on the pinned B3 stream: 70,248 instead of 70,240; explicit single-thread mode reproduced the committed byte count without changing the corpus or denominator.

The initial segment completed **six scored runs, baseline included**, then stopped; the measurements below distinguish that history from the resumed research. Preserve baseline and candidate artifacts, make one defensible optimization at a time, and retain an improvement only after its gates pass. A better score cannot override incorrect reconstruction. No new iteration cap is configured, and no corpus/profile change is permitted to improve the score. Larger benchmark coverage remains separate.

## Extended runner contract

`python3 scripts/autoresearch_extended.py` runs the following independent cases, continuing to write evidence even if a case fails:

1. **Images:** snapshot the local `benchmarks/corpora/images` tree; create a complete lossless archive with the fast-profile flags; verify and unpack it; compare every relative path/type and every file byte. The JSON records the actual snapshot identities. This is not a new image corpus/fidelity benchmark or a rerun of every baseline in `image-codec-verdict.json`.
2. **Eight LoRAs:** read identities from `benchmarks/real-safetensors-lora-container.json`; require eight distinct adapter filenames, exact source SHA-256, and raw size. Snapshot each adapter separately and run full pack/verify/unpack with `--no-index --no-context --parity off --no-solid --codec safetensors-weight`. Compare the complete extracted tree directly, not just a codec blob. The runner records historical best-classical references explicitly as **not rerun**; current complete archive bytes alone do not establish a current 8/8 baseline win. These large local third-party files may not ship in a public checkout: missing files are `unavailable`, never fetched or marked passed.
3. **Indexed query:** generate a known four-file mixed tree, including a deterministic 16-KiB binary payload, and pack with `--index --no-context --parity off --no-solid --codec auto`. The payload gives the index a nontrivial byte budget; production pruning remains unchanged. Verify/unpack/exact-compare, then query `memory corruption` with `--no-hrr` and the default HRR-enabled query path. Require the lexical result `docs/needle.md`, `extraction_required=false`, and valid archive byte accounting; require `--no-hrr` to report HRR excluded. Preserve whether HRR actually participated. There is no <1% byte-read bar on this fixture.
4. **HSY1 sync:** generate known old/new snapshot trees containing an unchanged file, a changed file, a removal, and an addition. Fully roundtrip both archives, then run `estimate`, `diff`, and `apply`. Require the reconstructed archive to equal the newly packed archive by hash **and direct byte comparison**, verify it, unpack it, and compare the entire new tree. Record summary bytes, patch bytes, and full-new-archive bytes; do not call this a B3 workload or an rsync win.
5. **Existing native guards:** execute `halo_container_malformed_smoke`, `halo_container_mutation_fuzz 1000 1212238927`, and `halo_hdet1_int_smoke` from the configured build tree. Keep exit codes, logs, JSON output where available, and executable hashes. Mutation validity counts are observations, not a requirement that every bit flip be rejected. `TMPDIR` is isolated inside the fresh evidence directory so native guard fixtures are retained without sharing stale temp paths. These are normal native guards, not ASan/UBSan or compiler-matrix runs; no source-text shell tests are used.

Every command uses the real native executables, logs exact argv/stdout/stderr/elapsed time/exit status, and has a 1,800-second timeout. Each normal archive case records whole archive bytes and SHA-256, source/output inventory, direct byte-comparison success, and pack/verify/unpack timing. The retained LoRA snapshots and outputs can consume substantial disk space.

Exit status is 0 when all scheduled local cases pass, 1 when any case fails, and 2 when cases are unavailable but none fail. Top-level `status=pass` means only **scheduled extended cases** passed: `coverage_limits` still explicitly lists unavailable or unrun paper lanes. It never means all B1–B10 claims were reproduced. An input pin mismatch is a failure, not an unavailable input. Read `failed_cases` as case failures (which can include subprocess/timeouts), not as a count of corrupted bytes.

## Paper coverage map

These historical claims are cited for scope, not copied into current-run results. The table distinguishes callable native capabilities from faithful workload/protocol reproduction.

| Claim | Current runnable coverage | What remains outside this protocol |
|---|---|---|
| **B1 neural codec axis** | Existing native tools and committed text fixtures; integer primitive smoke in extension | Full model-backed codec-axis comparisons are not run. HLN codec blobs and complete `.halo` sizes have different denominators. Retrieval/HRR routing did not universally improve compression in the historical evidence. |
| **B2 full source-code container** | Real neural pack/verify/unpack of pinned three-file, 14,231-byte slice: 4,459 B vs 5,640 B canonical tar.xz | Full-tree source corpus pin and acceptance contract are missing. A three-file preflight is not full B2. |
| **B3 versioned source** | Fresh pinned 15-version, 720-file complete archive: 66,248 B; all six classical opponents restored | Index/parity profiles need their own measurements. Historical slim-manifest results remain separate. |
| **B4 docs/Markdown/JSON** | Fresh pinned 89-file complete archive: 12,612 B; all six classical opponents restored | Indexed query profile differs from no-index size score. |
| **B5 search without extraction** | Known-result query; 18 mixed-fixture differential cases and 27 paged-query cases preserve results | Exact historical small/big corpus revisions/manifests are missing. These fixtures do not reproduce the historical <1% claim or semantic quality. |
| **B6 slow-link wall clock** | Fresh matched pinned B4, median of three local pack/unpack subprocess runs plus simulated 10/50/100-Mbps transfer | Not a controlled network or global throughput claim; timings include local process/tool overhead. |
| **B7 model/dataset archives** | Two small GGUFs plus eight pinned LoRAs: ten full HALO archives, all six installed opponents decoded and compared, 10/10 strict size wins | Custom large Qwen and seven-file Braindrop MEG inputs remain missing; no optimizer-state or unavailable-RAR win. |
| **B8 corruption recovery** | Fast guard plus retained original three-file fixture: exact archive/tree repair after XOR1 at `floor(archive_bytes/3)`; damaged tar.xz aborts | HALO's protected 198,639-B archive vs 67,248-B tar.xz is not an equal-size compression competition; only one tar.xz file restored exactly. |
| **B9 honesty contract** | Fast evaluator asserts exactness, receipt type, Merkle-root shape, and file/chunk counts for every roundtrip | This does not establish unsupported POSIX metadata preservation or a new security audit. |
| **B10 pinned neural headline** | Full pinned `enwik8_100k` `llm-ac-det` archive: 16,143 B vs 33,016 B raw-file XZ9e; verify/unpack/direct byte comparison passed | Single pinned Q8 model and workload, no-index/context/parity; not enwik8-1MB or a general neural-text result. |
| **Image compression / fidelity** | Exact eight-image archive: 10,022 B; six matched classical archives restored; image modality/fidelity/hash/media-ladder metadata unchanged | Original versioned PPM experiment remains unavailable. No preview/generative reconstruction or perceptual-quality claim. |
| **HRR / semantic retrieval** | Default indexed query response and accounting retained separately from `--no-hrr` | Semantic relevance, approximate retrieval recall, HRR participation when no HRR index exists, and compression-routing benefit are not established. MEG semantic-query evidence needs the actual dataset. |
| **HSY1 cross-archive sync** | Pinned B3 v00..v13 -> v00..v14, whole summary+patch 64,621 B, exact archive/tree; best measured compressed rsync 93,714 B | rsync moves the content tree, not HALO receipts. Historical verdict totals and HSY1 v1 are not this new protocol/run. |
| **HDET1 companion paper** | Existing integer-kernel smoke; a separately run bounded golden check can use the pinned Q8 model | Full G1/G2/G3/compiler/UBSan matrix, quality agreement, cross-architecture conformance, and larger-corpus throughput are separate evidence. A 4,096-byte golden block is not the 100,000-byte B10 archive. |

Historical source map: `benchmark-status.md`, `b3-manifest-slim-verdict.md`, `b3-solid-gap-verdict.md`, `b10-neural-verdict.md`, `query-byte-moat.md`, `hsy1-sync-verdict.md`, `recovery-verdict.md`, `image-codec-verdict.json`, `real-safetensors-lora-container.json`, `hdet1-verdict.md`, and `paper/hdet1-paper.md`. Some older verdicts use different corpora/profiles and must not be combined with the canonical pins as if they were one run.

## Neural prerequisites and separate bounded checks

The parent setup has supplied and SHA-verified the exact Q8 model at:

```text
build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf
sha256: 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83
```

The extended runner independently records this candidate's size/hash when present and labels it `available_not_run` only if the pin matches. It does not consume the model or silently turn its presence into a neural pass. In another checkout, supply this exact pinned model before attempting model-backed checks. The existing roughly 105-MB `build/pin-smoke/model.gguf` fixture was reported as Q4 and is **not** the Q8 identity pin; its hash/size are recorded if present and it is never substituted.

Bounded model-backed G2/G3 checks use the committed 4,096-byte golden fixture, the pinned Q8 model, matching deterministic settings, and real codec output plus direct decoded-byte comparison:

```bash
bash scripts/autoresearch_setup.sh --neural
env HDET1_THREADS=4 build/autoresearch-native/halo_det_roundtrip --golden=check \
  build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf \
  tests/hdet1-golden/g2-block.txt 1024
```

The optional setup path supplies the pinned model and builds `halo_det_roundtrip`, `halo_det_golden`, and `hdet1_bench`. The LLAMA-off archive CLI now also includes the standalone HDET1 deterministic archive codec (`--codec llm-ac-det`); LLAMA off does **not** exclude B10 packing. The separate `--lane neural` runner selects codec 13 explicitly, checks that neural chunks were actually used, and performs full verify/unpack/direct tree comparison. A pending command is not a pass, and a valid roundtrip without the expected G2 compressed-blob identity is not full golden conformance.

The full existing HDET1 compiler/golden procedure can be invoked separately when intentionally requested; it builds and runs its own matrix rather than consuming the autoresearch build:

```bash
HDET1_MODEL="$PWD/build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf" \
  tests/hdet1-golden/run_matrix.sh
```

The full compiler matrix is not part of the initial six-run fast segment or the resumed neural archive lane. The latter uses `HDET1_THREADS=4`, `--codec llm-ac-det --model build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf --llm-block 1024 --no-index --no-context --parity off`. Its complete B10 archive and bounded B2 slice results are recorded below, separately from golden-block evidence. The historical large GGUF, MEG and B5 workloads remain missing prerequisites; no guessed substitute is counted for them.

## Initial segment measurements

GCC 16.2.1, XZ 5.8.3, fixed B3/B4 pins and score profile. Every scored run passed all exactness/capability gates:

| Run | Encoder change | B3 bytes | B4 bytes | Geometric score | Decision |
|---|---|---:|---:|---:|---|
| 16 | Baseline, platform-default XZ threading | 66,632 | 12,744 | 1.059546134 | baseline |
| 17 | Explicit single-thread XZ framing | 66,616 | 12,736 | 1.060006128 | keep |
| 18 | LZMA2 `pb=0,lc=4`; existing size-band presets | 66,224 | 12,672 | 1.065820061 | keep |
| 19 | LZMA2 `pb=0,lc=3` | 66,248 | 12,612 | 1.068158769 | **best retained** |
| 20 | LZMA2 `pb=0,lc=2` | 66,376 | 12,624 | 1.066621038 | discard |
| 21 | LZMA2 `pb=1,lc=3` | 66,440 | 12,672 | 1.064086131 | discard |

The best aggregate score improves **0.81286%** over this machine's baseline, with 384 fewer B3 bytes and 132 fewer B4 bytes. Run 19 trades 24 additional B3 bytes for 60 fewer B4 bytes versus run 18; the predefined geometric mean, not a post-hoc corpus choice, selects it. These reused development corpora are reconstructed workloads, not an unseen final holdout or general compression-superiority proof.

Baseline artifact: `build/autoresearch-runs/20261019T013037.643896Z-6mb1h3s5/results.json`.
Best artifact: `build/autoresearch-runs/20261019T013737.999856Z-bysg0g4v/results.json`.
The session launcher is `/home/dell/autoresearch.sh`; captured session logs are under `/home/dell/.omp/autoresearch/--home-dell--/runs/0016` through `0021`. The original paper verdict files and corpus pins were not rewritten.

The first extended run, `build/autoresearch-extended/20261019T012951Z-9sb1dh27/results.json`, retained two failures as well as passing all eight LoRA roundtrips, the eight-image roundtrip, and the three native guards:

- The original highly compressible query fixture had a 44-byte postings budget and pruned all 19 terms. An attempted `--codec raw` fixture still compressed via the existing smaller-payload fallback and did not fix that budget. The known-hit fixture now includes a deterministic 16-KiB binary payload and uses the original auto codec, so it exercises search without asserting completeness from a deliberately pruned index. No production pruning or codec policy was changed.
- Sync reconstruction verified and restored content, but its archive differed at header byte 5: format minor `3` became `1`. The sync apply path now derives the version fields from the new archive's declared format instead of hardcoding `0.1`; the full archive byte-equality assertion remains. Two JSON `.items()` loops also retain their owning objects to avoid dangling proxies.

After these corrections, targeted query and sync execution both passed; artifact: `build/autoresearch-extended/20261019T014616Z-u4zt1rsm/results.json`. The preceding full rerun (`20261019T014130Z-79m6wqle`) independently confirmed exact sync archive reconstruction, all eight LoRA and image roundtrips, and native guards; its failed query remains recorded rather than reclassified.

The initial complete extended run passed **14/14 scheduled cases**, with zero failed or unavailable cases: `build/autoresearch-extended/20261019T014620Z-zwswc8ad/results.json`. That includes fresh eight-image and eight-LoRA exact roundtrips, the known-result query both without and with an actually included HRR index, byte-identical sync reconstruction, and all three native guards. Those capability checks did not themselves rerun matched compression baselines; the resumed measurements below supply separate broader evidence.

After discarding runs 20/21, the retained production encoder source and rebuilt archive/query executables matched run 19's SHA-256 identities. The rebuilt decoder also verified both retained B3/B4 archives (`ok=true`, 720/89 files, no errors). No seventh scored experiment was run in that initial segment; this is not a cap on resumed research.

The bounded standalone G2/G3 command above ran with GCC 16.2.1 and `HDET1_THREADS=4`; its observed result is retained in `build/autoresearch-neural/g2-g3.json`:

| Field | Parent-observed result |
|---|---|
| Raw golden input / encoded blob | 4,096 / 467 bytes |
| Encoded blob SHA-256 | `f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7` |
| Tokens | 1,876 |
| `golden_ok` / `roundtrip_ok` | `true` / `true` |
| Encode | 27.4896776 seconds; 68.2437978 tokens/second |
| Decode | 33.8895466 seconds; 55.3563028 tokens/second |

This is fresh bounded golden/roundtrip evidence, **not** the full compiler matrix, float-reference agreement, a full B10 archive, or a larger-corpus throughput result. The extended runner's neural coverage label still says that it did not run neural workloads itself; this parent-run observation is separate evidence.

## Resumed measurements

```text
Whole HALO archive -> verify -> unpack -> direct path/type/byte comparison
Classical archive  -> decode / extract -> the same content comparison
HSY1 summary + patch -> byte-identical target archive -> exact restored tree
Unavailable historical inputs ---------------------> not a pass
```

The following are retained observations, not a claim that all paper benchmarks were beaten. All HALO sizes include the entire container, metadata and enabled sections. B3/B4/images use the fixed no-index/context/parity solid profile. Weight rows use full single-file HALO containers with no index/context/parity/solid; XZ/Zstd/gzip/bzip2 opponents compress the original file directly (no artificial tar overhead), while 7-Zip/ZIP count their full single-member wrappers. The tree matrix uses canonical tar streams for stream codecs and native wrappers for 7-Zip/ZIP. All six available opponents were actually restored, not merely encoded or inferred from old verdicts. None of these comparisons establishes POSIX metadata preservation.

### B3/B4 and six classical opponents

Artifact: `build/autoresearch-runs/20261019T035453.028253Z-rj94caxa/results.json` (GCC 16.2.1, XZ/liblzma 5.8.3).

| Complete archive bytes | HALO | tar.xz9e | tar.zstd19 | tar.gzip9 | tar.bzip2-9 | 7zmx9 | zip9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B3 | **66,248** | 70,240 | 76,525 | 1,091,158 | 478,411 | 70,469 | 1,529,942 |
| B4 | **12,612** | 13,572 | 19,315 | 320,018 | 50,999 | 13,865 | 464,030 |

Both retained size frontiers are unchanged from run 19 and strictly smaller than each measured opponent. Exactness, query and repair guards passed. Shared solid-extent decode reuse changes reader work, not archive size: on these same archives, three-run median B3 verify fell from 0.370373 to 0.050079 seconds and unpack from 0.405180 to 0.113548 seconds; B4 verify fell from 0.051681 to 0.025705 seconds and unpack from 0.055175 to 0.027489 seconds. The before reader is the preserved reference revision, not a guessed old build. These are local subprocess timings, not controlled cross-machine measurements.

### B6: matched local work plus simulated transfer

The same core artifact records three repetitions per method on pinned B4. Classical encode includes canonical tar creation; decode includes XZ decompression and tar extraction. Each restored tree was compared exactly. Transfer seconds are calculated as `archive_bytes * 8 / (Mbps * 1_000_000)`, added to median pack and unpack times; no network was exercised.

| Method | Pack median (s) | Unpack median (s) | Bytes | Total at 10 Mbps (s) | 50 Mbps (s) | 100 Mbps (s) |
|---|---:|---:|---:|---:|---:|---:|
| HALO | 0.134603 | 0.027504 | 12,612 | **0.172196** | **0.164124** | **0.163115** |
| tar.xz -9 | 0.203901 | 0.015258 | 13,868 | 0.230253 | 0.221377 | 0.220268 |
| tar.xz -9e | 0.604423 | 0.012840 | 13,572 | 0.628121 | 0.619435 | 0.618349 |

HALO wins this specified local encode + simulated transfer + decode comparison at all three rates; that is not a universal wall-clock claim.

### HSY1: count both directions

Artifact: `build/autoresearch-runs/20261019T035453.029904Z-nvzhoc3w/results.json`. The source transition is pinned B3 v00..v13 to v00..v14, with identical legacy-encoded target bytes for the old/new sync readers.

| Protocol / alternative | Summary bytes | Patch bytes | Total bytes |
|---|---:|---:|---:|
| Preserved v1 reference, this rerun | 28,332 | 226,937 | 255,269 |
| Current v2 | 22,677 | 41,944 | **64,621** |
| Whole current solid archive | — | — | 66,248 |
| Actual rsync compressed-default | — | — | 108,505 |
| Actual rsync compressed-zstd19 | — | — | 93,714 |

The current full exchange is 190,648 bytes below the measured v1 reference, 1,627 bytes below whole-solid transfer and 29,093 bytes below the strongest measured rsync transfer. Both reference/current reconstructed archives were exact. These are the final JSON totals, superseding intermediate 64,636-byte exchanges. rsync counts actual sent plus received bytes using `-az --delete --no-whole-file --stats`, with an additional `--compress-choice=zstd --compress-level=19` run; both content trees were restored exactly. rsync does not transfer the HALO archive/receipts, so the semantic contracts are not identical.

### Exact eight-image archives

Artifact: `build/autoresearch-runs/20261019T034612.432645Z-171t2avc/results.json`.

| HALO | tar.xz9e | tar.zstd19 | tar.gzip9 | tar.bzip2-9 | 7zmx9 | zip9 |
|---:|---:|---:|---:|---:|---:|---:|
| **10,022 B** | 10,304 B | 10,589 B | 10,778 B | 12,416 B | 10,186 B | 15,002 B |

The complete eight-image source tree roundtripped byte-exactly through HALO and all six classical opponents. One codec-14 chunk exercises the structural PNG decoder. Reference/current `list` output is identical, including modality, fidelity, hashes and `media_ladder` metadata. The HPS1 structural payload is 8,486 bytes reconstructing the 11,329-byte solid input; these payload sizes are **not** the scored archive sizes. HALO is 164 bytes smaller than the best measured classical archive (7-Zip). This is the available eight-image corpus, not the missing versioned PPM workload; no adversarial PNG or sanitizer result is inferred from this roundtrip.

### Full neural archives

Artifact: `build/autoresearch-runs/20261019T030046.001161Z-llh254n7/results.json`. The runner explicitly verifies codec-13 use, then verifies/unpacks and compares the complete input tree.

| Input | Complete HALO bytes | Neural payload bytes | Classical bytes / scope | Acceptance |
|---|---:|---:|---|---|
| Pinned B2 three-file slice | **4,459** | 3,302 | 5,640, canonical tar.xz9e | strict size win; not full-tree B2 |
| Pinned `enwik8_100k` (B10) | **16,143** | 15,323 | 33,016, raw original-file XZ9e | strict `<16,508 B`; 2.04522× smaller |

The frozen schema-metadata encoding reduces container overhead; the B10 neural payload remains 15,323 bytes. An earlier 16,509-byte complete archive did not meet the strict bar and is not relabeled a win (`build/autoresearch-runs/20261019T021514.238323Z-_c40b9v_/results.json`). Fresh B10 pack/unpack took 320.521 / 506.396 seconds under contention; this is not a speed headline. Model identity is exactly `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`. No model substitution, corpus change or payload-only accounting supplies the win.

The pinned 144,811,360-byte Q8 model is a pre-shared decoder dependency.
These ratios count complete `.halo` files, not the model cache or its download.

### Ten individual weight archives

Artifact: `build/hillclimb-weights/20261019T031301Z-_2er0k0q/results.json`; invocation `python3 scripts/hillclimb_weights.py --lane all --layout file`.

| Pinned input | Complete HALO bytes | Best restored classical method | Best classical bytes | Classical minus HALO |
|---|---:|---|---:|---:|
| q8 | 134,111,373 | zstd19 | 137,169,996 | 3,058,623 |
| q4 | 99,543,945 | zstd19 | 101,947,534 | 2,403,589 |
| whisper-tiny-LoRA-1104 | 503,905 | 7zmx9 | 546,258 | 42,353 |
| Falcon-H1-Tiny-90M-lora | 2,167,838 | 7zmx9 | 2,355,117 | 187,279 |
| whisper-tiny-LoRA-1110 | 252,557 | 7zmx9 | 274,341 | 21,784 |
| t5-small-amazon-8bit-lora | 990,383 | 7zmx9 | 1,087,971 | 97,588 |
| talant-tiny-extra | 59,177,117 | 7zmx9 | 64,348,776 | 5,171,659 |
| plateforme-ia-lora | 81,784,160 | xzT1-9e | 88,321,800 | 6,537,640 |
| tiny-aya-earth-em-code | 202,706,132 | 7zmx9 | 219,681,808 | 16,975,676 |
| tiny-aya-water-em-medical | 202,801,687 | 7zmx9 | 219,914,624 | 17,112,937 |

All ten complete HALO archives verified and restored; all six installed methods (Zstd19, single-thread XZ9e, gzip9, bzip2-9, 7-Zip mx9, ZIP9) also restored exactly. All ten HALO sizes are strict wins against the best measured opponent, not ties. RAR is recorded as unavailable in each case; the top-level zero unavailable *input cases* is not evidence that RAR ran. Q4 is a separate weight fixture, never a replacement neural-model pin. Frozen binaries/source snapshots and exact input identities are retained despite concurrent worktree source changes.

The current native executable subsequently repacked all ten inputs into
byte-identical complete archives, then verified and restored them again:
`build/autoresearch-runs/20261019T040426.629682Z-we2bc29c/results.json`.
That replay reuses the already-restored classical artifacts; it does not claim
another six-tool baseline run.

### Query, recovery and sync edge evidence

- `build/autoresearch-runs/20261019T035502.963320Z-urrcc7pv/results.json`: 18 mixed-fixture differential queries preserve exact result equivalence. Corrected footer reread accounting can increase reported byte totals; a reported increase is not hidden or relabeled a physical-I/O improvement.
- `build/autoresearch-runs/20261019T035503.350964Z-iuvb1ddy/results.json`: 27 paged-query cases and all nine scheduled edge cases pass, including exact sync with indexed/context/parity features, malformed-input rejection, input-alias rejection, raw-dictionary magic, expansion-budget reservation, encrypted sync without a sync password, retained B8 recovery and literal metadata with stale labels. Dictionary/expansion/literal regressions retain failing-before/passing-after witnesses. The paged-query artifact's `files=606` label counts 604 files plus two directories, i.e. 606 entries, not 606 files; it is not original B5.
- Retained B8 repairs the exact archive and complete three-file tree after one XOR1 fault at `floor(archive_bytes/3)`. Damaged tar.xz rejects extraction and only one file is byte-exact. HALO uses 198,639 bytes including parity versus 67,248-byte tar.xz; this is recovery evidence, not an equal-size compression win.
- The corrected paged-query report records **604 files / 606 entries**:
  `build/autoresearch-runs/20261019T040426.639304Z-13_j8wb_/results.json`.
- Native integer guards, 1,000 fixed-seed container mutations, and committed
  G1/G2 goldens at both one and four threads passed:
  `build/autoresearch-runs/20261019T040426.627767Z-0skgenwn/results.json`.
  Both G2 runs retained the 467-byte blob and original SHA-256. This is not
  a compiler or architecture matrix.
- The PNG boundary suite passed **122 cases** on the normal probe and on the
  ASan/UBSan-instrumented probe, including 64 recompressed inner-frame
  mutations without crashes or sanitizer diagnostics:
  `build/autoresearch-runs/20261019T040609.955840Z-czydmc1f/results.json` and
  `build/autoresearch-runs/20261019T040609.959880Z-3imze0ds/results.json`.
  Stored alignment, nonzero padding, dynamic repeats 16/17/18, both length-258
  symbols, all five filters, Adam7 empty passes, palettes and IDAT splits
  restore byte-exactly. This instruments the PNG boundary, not the whole archive
  engine, and is not exhaustive conformance or coverage-guided fuzzing.
- An archive-level test first exposed missing singleton parity:
  `build/autoresearch-runs/20261019T040609.925924Z-dl5m_tcy/results.json`.
  After the fix, both a one-chunk archive and a five-chunk archive's final
  singleton repaired byte-exactly. Indexed and password-encrypted solid-image
  archives also repaired exactly; all 16 L4 extractions matched original files,
  two indexed path queries succeeded, and all eight unsupported lower-preview
  requests failed without inventing output:
  `build/autoresearch-runs/20261019T040919.998418Z-jqsfa3vn/results.json`.
  A separate frozen-binary comparison measured protected chunks **0/1 -> 1/1**
  and **4/5 -> 5/5** on identical inputs:
  `build/hillclimb-parity-before-after/1fe547492e774bb683e808bc40d2587a/results.json`.

### Tiny native-query profile, not original B5

The original four-file, **481-byte** demo corpus and full-scan correctness check
are unchanged. The caller now requests an index and an explicit 4 KiB minimum
index budget rather than inheriting deferred, size-first defaults:

| Packing profile | Expected source paths | Returned paths | Correct |
|---|---:|---:|---|
| Original deferred index | 2 | 0 | no |
| Explicit index, default budget | 2 | 0 | no |
| Explicit index, 4 KiB budget floor | 2 | 2 | yes |

The failures remain in `build/hillclimb-native-search-final.json`,
`build/hillclimb-native-search-indexed.json` and the unsuccessful independent-chunk
attempt `build/hillclimb-native-search-independent.json`. The successful native
caller, both profile-argument orders, uint64 maximum and seven invalid-argument
rejections are retained in
`build/autoresearch-runs/20261019T043034.248914Z-2a6x5qwi/results.json`.
Its archive is 3,363 bytes and reads 3,226 bytes including rereads: **95.93%**,
not a `<1%` moat. Pack flags are emitted in JSON and Markdown.

`pack --index-budget-floor BYTES` exposes the existing optional budget floor;
it does not enable indexing implicitly, reserve/pad those bytes, or change
default budgets. Explicit values override profile defaults in either argument
order. A larger index may still be pruned. The pinned no-index compression
profiles, corpora and classical denominators are unchanged.

### Integrated checkpoint replay

After the optional index-floor change, the fast runner still reported
`archive_ratio_geomean=1.068158768803216`, B3/B4 **66,248 / 12,612 B** and
`correctness_failures=0`:
`build/autoresearch-runs/20261019T043406.797884Z-it3fk9ub/results.json`.
All twelve then-scheduled edge cases passed together, including the three
failing-before sync witnesses:
`build/autoresearch-runs/20261019T043410.945051Z-d9e0urm1/results.json`.
The final six-opponent image rerun again produced 10,022 B with unchanged media
metadata and exact restores:
`build/autoresearch-runs/20261019T043430.120851Z-mcr8p2dv/results.json`.

The broader integrated replay also passed the full B3/B4 six-tool matrix and
matched B6 simulated links
(`build/autoresearch-runs/20261019T041205.656314Z-psw58lvn/results.json`),
the 64,621-byte exact sync exchange
(`build/autoresearch-runs/20261019T041224.731473Z-g3bipgo4/results.json`),
and the legacy extended runner's **14/14** scheduled cases
(`build/autoresearch-extended/20261019T041252Z-c5eymddt/results.json`).
These are separate retained executions, not one fabricated aggregate run.

The public `halo_cli` front end also packed the eight-image corpus into a
10,022-byte archive, verified all eight files, and extracted `gradient.png` at
L4 with a direct `cmp` match. Artifacts are `build/hillclimb-public-images.halo`
and `build/hillclimb-public-gradient.png`; this is actual command execution,
not a forwarding-only test.

An additional signed-footer case passed after that twelve-case replay:
`build/autoresearch-runs/20261019T043855.744829Z-0cijmpf3/results.json`.
It creates a real ephemeral Ed25519 signature, verifies it, syncs the signed
archive byte-exactly, restores its image tree, and rejects metadata tampering.
The private test key is removed. This validates an embedded signature, not
external signer identity or a trust store.

## Format upgrade contract

```text
Current reader <- old HZM3 / HZJ1 / JSON archives: accepted
Old reader     <- new HZD1 metadata or codec 14 HPS1: upgrade required
HSY1 v1 summary + patch -> discard/regenerate together as v2
```

**Metadata.** Default `auto` uses HZM3 when the schema is eligible; otherwise it writes HZD1 if smaller than raw JSON. HZD1 is zlib with a frozen 1,604-byte schema-only dictionary: SHA-256 `6abcf0206238338960f1781079c622dcb5d1c81809989985ca3fe8e70b1ffc47`, Adler-32 `0x3d2326ec`. It contains no corpus filenames, paths, hashes or model names. Dictionary changes require new format magic. Current readers retain HZJ1 and raw JSON support; old readers do not understand HZD1. Physical `metadata_encoding` is independent of any declared JSON codec label; sync explicitly preserves HZM3/HZD1/HZJ1/JSON framing and transmits literal metadata bytes when canonical re-encoding would differ. Unknown extensions and stale labels therefore need not be normalized away to reconstruct the target.

**Sync.** HSY1 v2 uses `HSY1SUM2` / `HSY1PAT2`; v1 inputs are deliberately rejected, so regenerate both summary and patch with upgraded binaries. Existing estimate/diff/apply APIs and CLI arguments are unchanged. Count the whole summary plus patch. Stored SHA-256 keys and decoded-content receipts are checked; at most 4,096 shared keys contribute a <=1-MiB raw dictionary. The `HSY1DICT` prefix prevents accidental interpretation as a trained Zstd dictionary. Individual candidate frames are <=8 MiB with a shared 64-MiB dictionary-decode budget; decoded protocol frames and individually read extents are <=256 MiB. Expansion work reserves capacity for later chunks. Canonical native Zstd19 chunks can be transmitted decoded only after sender-side exact recompression proof, with identical libzstd version and receipt verification at apply; other chunks stay opaque. Header, footer, physical metadata, literal gaps and offsets remain exact. Diff/extent/archive receipts are checked before publication; temporary output retains its exclusive original file descriptor, output aliases are rejected and existing destinations survive failure.

**PNG structure.** Codec 14 is `png-structure-xz` with `solid-png-v1` layout and HPS1 payload magic. HPS1 consists of magic, canonical ULEB decoded-frame size and exactly one CRC64 XZ stream; concatenated streams, stream padding and trailing bytes are rejected. Native liblzma uses preset 9e, `pb=0,lc=0,lp=0`, with next-power-of-two dictionary clipped to 4 KiB..64 MiB; decoding uses a 256-MiB liblzma memory limit and requires exact input/output sizes. Frames contain literal segments or the original PNG shell plus literal bytes and an exact DEFLATE replay program. Original zlib headers, stored alignment, dynamic-tree RLE choices, length symbols (including distinct 284+31 versus 285), distances, final padding and Adler-32 are retained; PNG chunk ordering, IDAT splits and CRCs are preserved. Replay uses canonical Huffman coding, not a future zlib encoder. Filter geometry/selectors, Adam7, palette rules, window bounds, CRC and Adler are checked. Original extents, decoded frame and cumulative declared inflation are bounded to 256 MiB; encoding charges failed inflate attempts before allocation. Limits are 65,536 segments, 65,536 chunks per PNG and 1,048,576 cumulative DEFLATE blocks per call. Source PNGs whose structural parse fails remain literal; this is not a full PNG semantic validator. A nonwinning candidate is not selected. Current readers retain old codec support, but pre-codec-14 readers need upgrading for new structural archives.

**Parity coverage.** `--parity on` now protects every stored chunk, including a
one-chunk solid archive and a final singleton after full four-chunk groups.
A singleton stores one P copy, not a redundant identical Q copy; larger groups
retain P/Q. Existing readers already accept P-only groups. Old archives that
omitted singleton protection must be repacked to gain it; the fix cannot recover
redundancy that was never stored. Compression score profiles still use parity
off, so their archive sizes and acceptance contracts are unchanged.

## Rejected directions and remaining prerequisites

- LZMA `lc=2` and `pb=1` lost the fixed B3/B4 aggregate score.
- The offline path dictionary saved only **16 B / 52 B in complete stored MAN2
  section payloads**, not whole archives. Footer/dispatch integration cost was
  not modeled and no production format was adopted. Reproduce the negative
  measurement with `python3 scripts/hillclimb_path_dictionary.py` after the fast
  harness has generated its pinned archives.
- Full filtered-PNG-plus-program coding compressed to 13,023 B versus 9,944 B
  for the previous grouped XZ body; unfilter/planar variants were also larger.
  Literal/program three-column coding was retained instead.
- A 48-KiB-per-thread arithmetic quotient cache slowed encode from 26.223 to
  29.816 seconds and decode from 31.565 to 31.919 seconds. It was reverted;
  no rejected source kernel is retained.

Missing original workloads remain separate from runnable fixtures:

- **B5:** small native-tree 20-copy corpus (9,786,520 raw bytes) and big 220-shard native-plus-benchmark-Markdown corpus (130,668,780 raw bytes): exact revisions and complete manifests are unavailable.
- **Braindrop MEG:** original seven files totaling 17,493,863 bytes from `/home/admin/braindrop`, including authoritative identities, are unavailable.
- **Custom Qwen:** original 1,965,516,800-byte `Qwen3.5-9B-Claude-4.6-HighIQ-THINKING-HERETIC-UNCENSORED.Q1_0.gguf` from `/home/admin/models/qwen-heretic/requants/` lacks an authoritative hash/fetch source here.
- **Versioned PPM:** original files plus version/order manifest are unavailable.
- **Full-tree B2:** input pin and acceptance contract remain undefined; the pinned three-file slice is explicitly narrower.

Local, backup and source/SSH prerequisite investigation did not recover these inputs; no SSH hosts are configured. They are not silently regenerated, replaced with similarly named datasets, or counted as passes. Historical papers, verdicts and corpus/model pins remain unchanged.

## HCM1 context-mixing lane (2026-10-19)

New codec 15 (`cm`, solid format `solid-cm-v1`): `native/halo_cm.cpp`, clean-room, MIT, integer-only.
Bitwise logistic mixing of 31 hashed contexts (orders 1-8/12/16/20/24, word/word-pair/word-trigram,
column, indirect o1/o2/o3, sparse, bracket nesting + string state, indentation, line-leading token,
JSON key+value prefix, char-class pattern, number, case-folded o4, order 0) plus a per-context run model,
two match models (min 32 / 5, mismatch recovery, 4-way candidate buckets) and an expected-byte map.
Four first-layer mixer sets (match state, c0, c1+bitpos, char classes), a gated middle layer with skip
terms, and six SSE stages. 16-bit probabilities and 22-bit SSE entries; mixer updates skip |err| < 896/65536.
Tried in pack after every LZMA/structural candidate; kept only when smaller.

Fast runner: `build/autoresearch-runs/20261019T172234.525434Z-uwhqbb6m/results.json`

| Metric | Before | HCM1 |
|---|---|---|
| archive_ratio_geomean | 1.0682 | **1.6933** |
| B3 bytes | 66,248 | **44,334** |
| B4 bytes | 12,612 | **7,499** |
| pack / unpack s | — | 86.2 / 85.2 |
| correctness_failures | 0 | 0 |

References on the same tars: paq8px -8 B3 37,295 / B4 6,211 (≈20 min); lpaq1 -9 61,921 / 10,707.
Measured ablations kept: error-gated mixer updates (largest single gain), learning-rate retune, per-context
determinism input, middle mixer layer, three structural contexts. Measured and dropped: decaying mixer
learning rate, local match resync, order/nesting mixer selectors, two raw-stretch inputs, three extra contexts.
Determinism: `halo_cm_test` pins a golden bitstream; identical under g++ -O0, g++ -O3 -march=native
-ffast-math, clang++ -O2/-O3 -march=native. Not yet measured on aarch64 or 32-bit builds.

### HCM1 on enwik8 (standard LTCB / Hutter Prize file)

enwik8 sha256 `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8`, 100,000,000 B, `halo_cm_tool` (raw HCM1 stream, no archive framing),
Xeon W-2223, one core: **19,666,225 B = 1.573 bits/char**, encode 1,258 s, decode 1,242 s (≈0.08 MB/s), peak RSS 605 MB, exact roundtrip.
Same machine: `xz -9e -T1` 24,831,648 B; `zstd --ultra -22 --long=27` 25,272,471 B.
Published references (http://prize.hutter1.net/): paq8f -7 archive 18,289,559 B (2006 baseline); phda9 archive 15,242,496 B (enwik8 record, 1.225 bpc).

## Parallel round: knowledge packs, logical identity, HCM1 speed, HVM1, MCP budgets (2026-10-20)

Six slices built in parallel by GPT-6.1 Sol workers, integrated and verified by the lead.

- **HCM1 speed (bitstream unchanged).** Runtime-dispatched AVX2 mixer (exact int64 products, scalar fallback),
  compile-time logistic tables, precomputed bit-history transitions, hash/run prefetch, word-at-a-time match verify.
  Single core, paired median of 3: B3 encode 0.0991 → 0.1304 MB/s (+31.5%), decode +32.5%; B4 +31.6% / +34.6%.
  `cmp`-identical output on B3/B4 tars, 4 MiB random, 1 MiB zeros and an HCP1 case; golden test passes under
  GCC 16.2.1, Clang 22.1.8 and forced scalar. Peak RSS unchanged (~400 MB).
- **Knowledge packs (`--prime`, codec 16 `cm-primed`, HCP1 stream).** B3 newer half (v07–v14) primed with v00–v06:
  43,023 → **3,648 B** (−91.5%), prime 2,452,612 B; pack 67.4 → 153.4 s. `native/` snapshot primed with HEAD~1:
  945,299 → 841,315 B (−11.0%). Prime replay is paid per primed solid group, so priming is opt-in.
  Found and fixed: compact HZM3 metadata silently dropped unknown top-level fields (the `prime` record).
- **Logical identity + `optimize`.** `integrity.logical_root` (paths, sizes, original SHA-256s, directories)
  costs +32 B per archive (HZM3 trailer). Solid-group order search (basename, extension, reverse, 8-gram
  nearest-neighbour, zstd-19 proxy) saved **0 B on B3 and B4** while raising pack time from ~86 to 145 s, so it now
  runs only under `optimize`. Found and fixed: `solid_files_v2` gave duplicate-content paths distinct stream
  indices, producing wrong offsets for dedup aliases.
- **HVM1 model VM (experimental, not an archive codec).** `docs/hvm1-spec.md`; HCM1 expressed as a 7,557-byte
  program reproduces native HCM1 byte-for-byte on all fixtures and the B4 tar (7,209 B); interpreter
  ~0.063 MB/s vs native ~0.128 MB/s; verifier rejects over-budget and malformed programs.
- **MCP budgets and citations.** Decode-unit receipts, `HALO_MCP_MAX_DECODE_BYTES` (covers verify too),
  `span_sha256` + `halo:///path#La-Lb` citation URIs.
- **Negative result, code removed: reversible JSON lexical/column transform before HCM1.** Byte-exact on 10,000
  fuzzed inputs, but HCM1 got worse: B4 JSON/JSONL files 85,268 → 89,182 B (+4.6%), whole B4 tar 7,220 → 14,275 B
  (+97.7%). HCM1's in-place contexts already model JSON structure; splitting streams destroys cross-stream context.

Integrated tree, fast runner: `build/autoresearch-runs/20261019T231954.636403Z-i3r5ggdd/results.json`:
`archive_ratio_geomean=1.6891`, B3/B4 **44,366 / 7,531 B** (+32 B each: logical-root digest), pack **66.4 s**
(was 86.2 s before this round; 144.8 s with order search in default pack), unpack **64.5 s** (was 85.2 s),
`correctness_failures=0`. Full ctest (6 suites incl. HVM1 bit-identity and prime round trips) passes on a clean build.

## Next-candidate round: HCP2 prime cache, HVM1 codec, version deltas (2026-10-20)

- **HCP2 primed snapshot (codec 16 now writes HCP2; HCP1 still decodes).** `halo::cm::PrimedModel` replays the prime
  once and deep-clones its state per solid group; table bits depend only on the prime
  (`table_bits_for(prime + 8 MiB)`). 2,452,612-byte prime, 65,536-byte targets: 4 groups encode 140.1 s (HCP1) →
  38.2 s including the one-time 31.8 s snapshot. B3 v07–v14 primed with v00–v06: pack 153.4 → 123.2 s, unpack 61.6 s,
  3,644 B. Snapshot 389 MiB; four concurrent primed encoders peaked ~2.0 GB RSS. Goldens: HCP1 476 B
  `8d5457b1c8439648`, HCP2 470 B `25fa54f2cc39881b`, HCM1 unchanged.
- **HVM1 codec 17 `hvm` (HVC1 envelope).** BUILTIN (37 B reference), PATCH (44 B for one parameter) and
  EMBEDDED (7,564 B) references; budgets verified before allocation; builtin hcm1 hash
  `489acf91…028b1` dispatches to native HCM1. The measured automatic PATCH search lost on both corpora
  (B3 43,031 / 43,245 vs 42,864 B payload; B4 6,995 / 7,110 vs 6,960 B) and cost 169 s / 117 s of interpreted
  encoding, so it was removed; `--codec hvm` stays explicit.
- **Negative result, nothing integrated: version-family deltas on B3.** The tar is 5,816,320 B, sha256 `b6dcd457…702467`.
  Current solid HCM1 payload: 42,864 B.

  | Scheme | Bytes |
  |---|---|
  | Best COPY/INSERT line delta (relative ops, streams coded separately with HCM1) | 44,804 (+1,940) |
  | v00 + per-version HCP1 chain | 46,379 (+3,515) |
  | Block deltas (8–32-byte anchors) | 48,421–51,834 |
  | Path-family order only | 43,757 |

  The delta copies 4.85 MB, but its ops cost 4,078 B. That is more than the ~4 KB HCM1 already spends on repeated content.
- Clang build fix: `[[nodiscard]]` must precede `__attribute__((target))` in `native/halo_hdet1_int.cpp`.

Integrated tree after this round, fast runner: `build/autoresearch-runs/20261020T012538.506219Z-f7f8ens5/results.json`:
`archive_ratio_geomean=1.6891`, B3/B4 **44,366 / 7,531 B** (unchanged; no new auto-selected lane won), pack 66.8 s,
unpack 64.7 s, `correctness_failures=0`. Clean build; full ctest 7/7 passes.

## HCM2 exploration (2026-10-20, six parallel GPT-6.1 Sol workers)

Fixed eval set `/tmp/hcm-eval` (b3_novel 300,278 B; B4 tar; B3 tar; first 3 MB of enwik8). Baseline HCM1: 39,951 / 7,220 /
44,577 / 631,888 B (sum 723,636). A win had to lose no more than 0.3% on any file.

| Worker | Winning change | Sum delta |
|---|---|---|
| MixerSSE | 5th mixer selected by hashed (previous byte, partial byte); APM updates both interpolation neighbours | -3,978 B (-0.55%) |
| ContextSearch | +7 discovered contexts (identifier segment, opener x token, line prefix, JSON key x word, prev-prev word x word, position-in-word x prev word, number shape) | -4,865 B (-0.67%) |
| NeuralExpert | online integer embedding MLP (32 hidden, 820 KB params) as one mixer input, skipped inside long matches | -1,540 B (-0.21%) |
| MatchModel2 | 4 match candidates (min 32/4/16/8), last-miss-distance StateMap context, 2 expected-sequence contexts | -824 B (-0.11%) |
| BitHistory | halve mature StateMap confidence after a strongly contradicted prediction | -669 B (-0.09%) |
| TextPrep | 15 reversible transforms (capital runs, word dictionaries, whitespace, identifier split) | no qualifying win |

All five winners combined (`/tmp/hcm-combo-best/hcm2_candidate.patch`): 38,748 / 7,035 / 42,930 / 623,385 B, sum
712,098 B (**-1.59%**), every file better, exact round trips, byte-identical under g++ -O2 and clang++ -O3 -march=native.
Paired single-core timing vs HCM1: novel encode 2.44 -> 4.03 s (+65%), B4 22.7 -> 31.8 s (+40%). Not integrated:
needs a new HCM2 stream version. ContextSearch also found a pruned 27-context set (-0.56%, 15% faster) not yet
combined with the others. Remaining gap to paq8px -8: B3 tar 42,930 vs 37,295 B; B4 7,035 vs 6,211 B.

### Weissman score (measured 2026-10-19, HCM1 build, Xeon W-2223)

W = (r / r_std) * (ln T_std / ln T), alpha = 1, T = wall-clock compression time in milliseconds (median of 3, sequential runs),
r = raw bytes / compressed bytes; HALO = `halo_archive_cli pack DIR out.halo --no-index --no-context --parity off`, verified + diff -r.

| Corpus | W vs gzip -9 | W vs xz -9e -T1 | zstd -19 vs gzip -9 |
|---|---|---|---|
| B3 versioned repo tree | 13.22 | 1.04 | 14.46 |
| B4 docs/JSON | 15.76 | 1.11 | 10.03 |

Weissman is a TV-born metric (HBO Silicon Valley) that weights speed heavily; on B3 zstd -19 outscores HALO vs gzip despite
HALO being 42% smaller. Raw measurement files were not retained.

## HCM2 shipped as the default archival lane (2026-10-20)

Codec 18 `cm2` (stream `HCM2`) and 19 `cm2-primed` (`HPM2`) in `native/halo_cm2.cpp`; auto packs try cm2 instead of cm.
Final predictor (Hcm2Speed): orders 1-8, 37 hashed contexts, no neural input (its 937 B did not justify the time),
fifth mixer + both-neighbour APM updates, 7 discovered contexts, 4 match candidates, adaptive confidence.
Eval set sum 711,704 B vs HCM1 723,636 (-1.65%): 38,694 / 7,031 / 43,043 / 622,936. Same-core encode: novel
2.51 -> 3.38 s, B4 23.2 -> 30.2 s. Goldens HCM2 582 B `0x813fe6aa25bf7739`, HPM2 415 B `0x0349e6d03b799164`,
identical under g++ -O2 and clang++ -O3 -march=native. Full ctest 8/8 on a clean build.

Fast runner `build/autoresearch-runs/20261020T163247.901495Z-xc6zs89c/results.json`: `archive_ratio_geomean=1.7291`
(was 1.6891), B3/B4 **43,107 / 7,397 B** (was 44,366 / 7,531), pack 82.4 s, unpack 81.7 s, `correctness_failures=0`.
Live demo (`demo/hackathon/run.sh`, exit 0, 164 s): `--prime` next-8 = 3,686 B with cm2-primed (HCM1 cm-primed: 3,644 B,
so priming regressed 42 B); same newer-only tree as tar.xz -9e: 65,216 B.

Also fixed: MCP read_file reported an empty sha256 for compact solid manifests; it now hashes the decoded bytes and
rejects a mismatch with any manifest-pinned hash.

### HCM2 on enwik8

Same file and machine as the HCM1 run (`/tmp/cm2size`, raw HCM2 stream, single core): **19,309,846 B = 1.545 bits/char**,
exact roundtrip, encode+decode 2,429 s wall, peak RSS 645 MB. vs HCM1 19,666,225 B (-1.81%); vs xz -9e 24,831,648 B (-22.2%);
paq8f 18,289,559 B still 5.3% smaller; record phda9 15,242,496 B.

## Zero-dependency cutover + container recompression (2026-10-20)

HALO libraries and CLIs now use only the C++20 standard library and OS syscalls. `readelf -d` on halo_cli / halo_archive_cli /
halo_container_cli / halo_sync_cli: libstdc++, libm, libgcc_s, libc only. In-tree replacements (all written from specs; GPL
sources were only read, never copied):

| Removed | Replacement | Evidence |
|---|---|---|
| OpenSSL | `halo_crypto`: SHA-256/512, HMAC, PBKDF2, constant-time AES-256-GCM, Ed25519, PEM/PKCS#8, getrandom | FIPS/RFC/NIST vectors; old encrypted+signed fixtures decrypt/verify; PEM byte-identical; SHA-256 39 vs 87 MB/s, PBKDF2-200k 690 vs 674 ms |
| zlib | `halo_deflate_replay` + `halo_zlib` + `halo_checksum` | 1,800/1,800 zlib parameter combos bit-exact (3-byte recipes), preset dictionaries 40/40, legacy archives + PNG HPS1 exact |
| zstd | `halo_zstd` (RFC 8878 decoder + encoder) | 24 golden frames, native->`zstd -d`, 5,000 fuzzed under ASan/UBSan; level 3: 532 MB/s text, 235 MB/s binary |
| liblzma + `xz` CLI | `halo_lzma` (.xz/LZMA2) | 38 real streams from 4,612 archives, 5,000 fuzzed; xz never wins a data chunk in auto packs |
| nlohmann/json | `halo_json` | 0 dump mismatches in 103,770 differential comparisons; Grisu2 doubles |
| llama.cpp/ggml | removed; HDET1 is the only model lane | codecs 4 (llm-ac) and 11 (llm-ac-hrr) reserved with explicit errors |

Container lane (codec 20 `container-cm2`, HCT1/HCL1): gzip/zlib/ZIP inflated with exact recipes, contents coded with HCM2.
GNU gzip -1/-6/-9 and Info-ZIP -9 bit-exact with 3-byte recipes (clean-room GNU block policy); 7z/pigz/zopfli use exact
structural replay (8-31% recipe overhead). B4 .tar.gz (GNU -9) 237,125 -> 7,786 B; B3 .tar.gz 844,653 -> 43,744 B; B4 zip 132,277
-> 8,633 B. Tar lane: single files <= 8 MiB coded as one HCM2 context; B4 .tar 64,266 -> 7,719 B, B3 .tar 968,029 -> 43,623 B.

Fresh build, full ctest 23/23. Fast runner `build/autoresearch-runs/20261020T205546.056447Z-visn5mc5/results.json`:
`archive_ratio_geomean=1.7287`, B3/B4 43,123 / 7,397 B (+16 B on B3 from the native LZMA2 metadata wrapper), pack 90.4 s,
unpack 88.1 s, `correctness_failures=0`. New B5 compressed-container corpus (11 files, 4,899,116 B, SHA-pinned, reported
separately): **67,565 B** vs tar.xz -9e 266,484 B and zip 905,295 B; pack 119.9 s, unpack 164.2 s.

Compatibility breaks: legacy HSY1 `recompress-zstd19` sync extents fail with a regenerate-the-patch error (they need libzstd
encoder output); codecs 4/11 (float llama) are reserved. Everything else old decodes.

Clean-room readers (specs in session artifacts, no code): cmix beats paq8px by 1,689 B on b3_novel, 91.7% of it from
preprocessing plus a 411,996-byte dictionary prior not counted in its output; LSTM 0.2-0.6% for 24-32% CPU.

## HCM3 phase 1 (2026-10-20, six parallel GPT-6.1 Sol workers)

HCM3 implementers worked only from `docs/cleanroom/` specs (no GPL source access). Eval set `/tmp/hcm-eval`, HCM2 baseline
38,694 / 7,031 / 43,043 / 622,936 B (sum 711,704).

| Family | Winning change | Sum | Delta |
|---|---|---|---|
| CharClass | 7 run-collapsed punctuation-preserving character-category contexts (depths 2/4/6/8/12 + 2 hybrids) | 703,154 | -1.20% |
| StaticPrior | 1 MiB built-in prior (public-domain Austen/Twain + SQLite header), PrimedModel snapshot | 701,102 | -1.49%; held-out -10.1% |
| WordLine | word-gap + previous-line first token x word position (34 configs; size-best mask67 failed the speed gate) | 709,381 | -0.33% |
| ProbRefine | count-adaptive nearest-knot SSE + 16-bit-bin post-map, 31-bit coder probabilities | 709,492 | -0.31% |

Did not transfer from the paq8px spec: one-sided confidence, mixer-decay schedules, serial SSE, 511-count StateMap limit.

Combined (lead, slot collision CharClass/WordLine resolved: WordLine moved to slots 44-45):

| File | HCM2 | HCM3 | HCM3 + prior | paq8px -8 |
|---|---|---|---|---|
| b3_novel | 38,694 | 37,417 | 36,008 | 34,129 |
| B4 tar | 7,031 | 6,934 | **6,124** | 6,211 |
| B3 tar | 43,043 | 41,717 | 40,817 | 37,295 |
| enwik8_3m | 622,936 | 614,421 | 607,510 | 559,713 |
| sum | 711,704 | 700,489 (-1.58%) | 690,459 (-2.99%) | |

Prior cost: ~12.8 s and ~430 MiB once per process (snapshot), clone ~95 ms per stream; the 1 MiB blob ships in the binary.

Also this round:
- DeflateRecipe2: predictive structural replay (recipe mode 3). Recipe bytes on 8 non-zlib streams 265,568 -> 85,904 (-67.7%):
  B4 tar 7-Zip 31.1% -> 13.8% overhead, pigz -9 13.8% -> 0.7%, pigz -11 23.1% -> 8.1%, zopfli 16.6% -> 4.5%; reconstruct
  ~20-60 MB/s (was 180-1000). Old recipe modes still reconstruct.
- CryptoHarden: SHA-256 AVX2 8-block schedule 111 -> 187 MB/s same core (OpenSSL 249); SHA-NI dispatch (QEMU-verified only);
  100,000 AES-GCM + 100,000 Ed25519 differential cases vs python cryptography; valgrind secret-taint: 0 findings.

## HCM3 shipped (2026-10-21)

Codecs 21 `cm3` (HCM3), 22 `cm3-primed` (HPM3), 23 `cm3-prior` (HBP3: pinned 1 MiB prior, SHA-256 `5edf9239332cce41...6050`),
24 `container-cm3`. Auto packs use cm3 wherever cm2 was tried; `--profile max` and `optimize` also try cm3-prior. Goldens
(51,675-byte fixture): HCM3 585 B `72f4640c325c5765`, HPM3 423 B `571138e2660da910`, HBP3 557 B `6f5321545e38ed9a`, byte-identical
under g++ -O2 and clang++ -O3 -march=native. Fresh build, full ctest 25/25.

Fast runner `build/autoresearch-runs/20261021T035543.313258Z-fk7g2wh7/results.json`: `archive_ratio_geomean=1.7666` (was 1.7287),
B3/B4 **41,851 / 7,299 B** (was 43,123 / 7,397), B5 **66,879 B** (was 67,565), pack 102.3 s, unpack 101.9 s, B5 pack/unpack
120.7 / 191.5 s, `correctness_failures=0`. `--profile max` (Hcm3Ship run): B3 40,948 B (pack 162.6 s), B4 6,517 B (98.1 s).
Re-measured containers with HCM3: B4 GNU gzip -9 .tar.gz 7,718 B, B4 Info-ZIP zip -9 8,607 B, both byte-exact.
Live demo on the HCM3 build: exit 0, 267.8 s; `--prime` next-8 = 3,646 B (cm3-primed; HCM2 3,701 B); .tar.gz act 7,717 B.

## Show-readiness round (2026-10-21/22)

- **Compact seekable index (MAN4/HIDX4).** Front-coded paths/terms, delta postings, zstd-19 blocks of 32 KiB, per-file
  digests optional (`--file-hashes`), postings budget 10% of payload with word/identifier-aware pruning. `--index`
  archives: B3 371,007 -> **52,069 B** (+24.4% over no-index 41,851), B4 47,362 -> **9,020 B** (+23.6%). Indexed B3 still
  beats tar.xz -9e (70,240 B). 5-query checks per corpus: all 30 previously found hits retained with identical scores;
  3 previously empty queries gain hits; B3 queries read ~8.8 KB. Legacy MAN1/MAN3 and HIDX1/2/3 still read.
- **Fuzzing (new `fuzz/`, `-DHALO_FUZZ=ON`).** 16 libFuzzer targets under ASan+UBSan, 300 s each: every decoder clean
  except JSON. Finding: 4,128 bytes of nested brackets parsed, then destruction/dump recursed past the stack (reachable
  from archive metadata and MCP). Fix: 512-level nesting limit; regression input replayed in CTest; 945,307 clean
  re-runs plus a 100,000-level stress input. Decoders also gained `checked_size()` for 64-bit declared sizes on 32-bit hosts.
- **Cross-architecture execution (`tests/cross/`).** AArch64 and big-endian PowerPC64 (static builds under QEMU) ran all
  unit tests with HCM3/HPM3/HBP3 goldens byte-identical to x86_64. i686 execution found three real bugs that 64-bit
  round trips could not: a `size_t << 40` in HCM1/2/3 context hashing (wrong golden, 638 vs 639 B), a DEFLATE output
  budget wrongly capped by the input bit bound, and a zstd default `max_output` of 0 (`size_t{1} << 32`). All fixed
  without changing 64-bit output.
- **HCM3 speed pass.** Bit-identical micro-optimizations only; paired median-of-5 on a reserved core: B4 encode +3.2%,
  B3 encode -1.5%. Broader SIMD/fusion variants regressed B4 by ~8% and were removed. No real speedup yet.
- **Ratio research (not integrated).** Config 15 (learning rate 16, doubled context/run tables, insertion/deletion match
  recovery): eval sum 700,489 -> 693,464 (-1.00%), with prior 690,459 -> 681,976 (-1.23%), but +320 MiB snapshot memory.
  Needs a new stream version; held back for memory.
- **Full enwik8 with HCM3:** 19,133,360 B = 1.5307 bits/char (exact; enc 2,165 s, dec 1,606 s, 670 MB peak, under
  contention). With the built-in prior: 19,145,245 B (+11,885 B), so the prior does not help large inputs.
- **Weissman refresh** (ms, median of 3): vs xz -9e B3 1.104, B4 1.160; vs gzip -9 B3 13.90, B4 16.18.
- **Demo:** full acts incl. indexed B3 (52,069 B, MCP index search reading 8,810 B), 41.38x .tar.gz restore, full
  next-8-versions prime (3,646 B), tamper+repair: exit 0, 263.0 s live under contention.

Fresh build after a host reboot: full ctest 28/28. Fast runner `build/autoresearch-runs/20261022T193410.091077Z-_s2cpu9t/results.json`:
geomean 1.7666, B3/B4/B5 41,851 / 7,299 / 66,879 B, pack 96.9 s, unpack 94.4 s, `correctness_failures=0`.

## In-place unpack + full-disk write fix (2026-10-23)

Prompted by hatchzip (extract-from-the-end, truncate-as-you-go; viral 2026-10-22). New `halo unpack --in-place` and
`halo check`: metadata moved to a journal, all payload hashes checked before anything is destroyed, chunks decoded in
descending physical offset into pre-sized sparse outputs, batch fsync -> journal -> truncate (batch = archive/64, clamped
1-64 MiB), final re-hash against the logical root.

195,489,542 B of real data (40 /usr/lib shared objects + the HALO source tree), `--profile hot` archive 116,836,972 B,
on a 260 MiB tmpfs (155,791,360 B free): `check` -> standard needs 204,664,582 B (does not fit), in-place 79,866,197 B;
in-place unpack of all 160 files byte-identical, logical root ok, 3.41 s, 57 MB RSS. `kill -9` at random times: 20/20
resumes byte-identical (7 trials killed twice; kills landed from "nothing written" to "64-byte header left").
`tests/hatch/test_hatch.py` (CTest `halo_hatch_test`) covers plan, refusals, clean run and 4 crash points.

**Bug found by the same test, fixed:** a normal `halo unpack` onto a full disk exited 0 while 127 of 160 files were
truncated (`write_file` never checked the stream after writing). Now it fails with "write failed (disk full?)". The same
unchecked-close pattern was fixed in `sign` (could rename a truncated temp over the signed archive), `copy_prefix` and
halo_sync's `write_all`.

Head-to-head on the same data and disk, hatchzip 0.1.2 (release binary): zip -9 input 80,712,138 B, `check` needs
115.5 MB beyond the archive, extract 0.19 s, byte-identical. Peak disk use is about equal for both tools (output + one
unit). **HALO's archive is larger here:** hot profile 116,836,972 B vs zip -9 80,712,138 B and tar.xz -9e 58,386,744 B.
Cause: HALO's native zstd fast level is weak on binaries (256 KiB blocks: native level 3 0.568 vs libzstd -3 0.419;
native level 19 0.371 is fine). Fixed for levels 1-3 only (levels >= 4 byte-identical, so sync/index/weight frames
are unchanged; system `zstd -d` decodes the new frames): Huffman literal tables rebuilt instead of falling back to raw, and
a 4-byte probe plus denser match insertion on binary input. Level 3 on 256 KiB blocks: 111,092,254 -> 85,611,889 B
(0.568 -> 0.438; libzstd -3 0.419), at 85 -> 44 MB/s. Hot archive of the 195 MB set: 116,836,972 -> **86,841,433 B**
(-25.7%), still 7.6% above zip -9 and far above tar.xz -9e on binaries.

## Kimi K3.1 Pro (high) debate, rounds 1-5, plus the measurements it asked for (2026-10-23/24)

Read-only adversarial review (rounds 1-2 in opencode until its quota ran out, rounds 3-5 in an omp session); full
transcripts of both sides in `docs/debates/`. Kimi recommended stopping at round 5: the remaining questions are cheaper
to settle by experiment.
Measurements taken to settle the disputes (Xeon W-2223, one pinned core, current HCM3, g++ -O2, AVX2 dispatch):

- **HCM3 is instruction-heavy and L1->L2 bound, not DRAM bound.** enwik8 first 1 MiB, encode+decode: IPC 0.95, 162 G
  instructions for 2 MiB processed (~77,000 instructions/byte, ~9,700/bit); stalls 45.6% of cycles, memory stalls 36.7%,
  DRAM (L3-miss) stalls only 9.5%. Function split: Predictor::update 43.0%, Predictor::predict 38.5%, mixer dot 11.1%,
  mixer update 3.0% (mixers ~14% total), match model 3.9%. Hottest line: `stretch()` on a 128 KiB int16 table (9.7%),
  then StateMap::p (4.7%; 46 maps x 1 KiB spill L1), run checks, per-context state updates. Implication: the speed lever is
  per-context-per-bit work and L1 footprint (needs an HCM4 stream version), not mixer arithmetic and not hash-slot DRAM misses.
- **8 MiB history resets cost little.** System `xz -9e -T1` on the 195 MB binary tar: single stream 58,386,744 B; independent
  blocks 64 MiB 58,798,024, 16 MiB 59,299,496, 8 MiB 60,041,800 (+2.8%). The binary gap is the coder, not the unit bound.
- Kimi's ranked proposals (estimates, unmeasured): (1) memory-local/parallel HCM3 incl. two-outcome nibble prefetch and K
  independent substreams; (2) default binary lane with plain-XZ competition and bounded donor-history epochs; (3) "dual-use"
  HDET1: one deterministic model pass emits the lossless payload and a semantic evidence index from its hidden states;
  (4) token-domain HDET1+CM mixing (0-3% below HDET1); (5) three relational contexts (key->token association, multi-line
  continuation, third-previous-word). Rejected by evidence: sparse mixer routing as the main speed fix; XZ in `--profile hot`.

### Rounds 3-5 measurements

**M3: a light CM is not a middle lane on binaries.** `bin16m` = 16 x 1 MiB slices evenly spaced across the 195 MB binary
tar (97.3% shared libraries), no BCJ, one pinned core:

| Coder | Bytes | vs xz -9e | Speed |
|---|---:|---:|---:|
| zstd -19 | 6,431,835 | +9.7% | 3.1 MB/s |
| xz -9e -T1 | 5,863,916 | — | 2.5 MB/s |
| lpaq1 -6 / -9 (black-box binary, measurement only) | 5,793,720 / 5,774,931 | -1.2% / -1.5% | ~1.1 MB/s |
| **HCM3** | **4,649,818** | **-20.7%** | 0.062 MB/s |

An lpaq-shaped predictor (6 orders + word + 1 match + 1 mixer + 2 APMs) lands on xz, so a generic "8-12 light contexts"
HCM4-Bin was rejected. M4 (retired instructions, `perf -e instructions:u`): named per-context lines ~33%, mixer AVX2 loops
~12-15%, hash replacement 1.4%.

**M6: ablations on `bin16m`.** Experiment copy of HCM3 with env switches; masked contexts get all three mixer inputs
forced to 0 while hashing and updates continue. The baseline reproduced 4,649,818 B exactly. Kimi predicted before each run.

| Run | Intervention | Predicted | Measured delta |
|---|---|---:|---:|
| R3 | final probability from `mix_c0_` only | +240,000 | **+321,675 (+6.92%)** |
| R1 | sparse + indirect contexts (slots 12-15, 22) | +260,000 | **+142,504 (+3.06%)** |
| R6 | column 10-11, class 21, categories 37-43, word-gap 44 | +23,000 | **+87,256 (+1.88%)** |
| R8 | class 21 + categories 37-43 only | +75,182 | **+72,704 (+1.56%)** |
| R4 | run feature (and run-map updates) off | +150,000 | **+59,728 (+1.28%)** |
| R2 | short/medium/small match inputs zeroed | +210,000 | **+42,265 (+0.91%)** |
| R7 | middle + top mixers replaced by the mean of the 5 first-layer outputs | +140,182 | **+31,051 (+0.67%)** |
| R5 | 5 APMs + post-refiner bypassed | +110,000 | **+31,078 (+0.67%)** |

Readings:
- HCM3's binary edge comes from regime routing in the five first-layer selectors (R3 minus R7 ~ 290 KB), from
  sparse/indirect contexts, and from punctuation-preserving class/category histories, which are not text-only.
- The deep mixer layers, the calibration stack and the three extra match candidates are each worth under 1%.
- Kimi scorecard: 3 of 8 within range (R1, R3, R8); it overestimated R2, R4, R5 and R7 and underestimated R6.

**Converged plan (Kimi round 5, agreed):**
1. Parallelise existing independent default units: zero bytes changed, estimated 4-5x wall time. In progress.
2. Keep full HCM3 as the default; no binary-specific fork. A fast fork cutting middle/top + APM/post + extra match
   inputs would be ~2% larger for little speed, since those parts are a small share of instructions.
3. Common representation pass (L1 stretch, active-state/run layout): an estimated 1.15-1.35x single-core.
4. A byte match/escape mode is the only remaining large single-core speed idea, ratio-gated.
5. Dual-use HDET1 (one pass gives a lossless payload and a semantic index) as a gated 100 KB demo.

No evidence-backed algorithmic breakthrough remains on the table.

## Binary gap closed: grouping, branch filters, faster native zstd, parallel units (2026-10-24)

Set: 195,489,542 B, 160 files (40 /usr/lib shared objects + a C++ tree). Four Sonnet workers:

| Profile | Start of round | Now | Reference |
|---|---:|---:|---|
| `--profile hot` | 86,841,433 B | **71,402,398 B** (pack 13.1 s) | zip -9 80,712,138 |
| default | 45,673,387 B | **41,740,682 B** | tar.xz -9e 58,386,744 |

- **HotSolid:** consecutive first-seen chunks in hot are coded as one zstd-3 frame of up to 8 MiB (2,225 frames became 25);
  grouping alone gave -10.3%. `docs/binary-groups.md`; CTest `halo_binary_groups_test`.
- **BinFilter:** HALO's own x86-64 (E8/E9, FF15/FF25, RIP-relative, 25-bit window) and AArch64 (BL, ADRP) branch filters,
  regions taken from ELF/PE section tables. Codecs 25 `bcj-zstd`, 26 `bcj-xz`, 27 `bcj-cm3`, each kept only when
  strictly smaller. On the 40 .so files: native zstd-3 -8.56%, zstd-19 -9.13%, LZMA2 -9.28% (system `xz --x86` -2.90%).
  The filtered candidate won on all 40 files. A 5,000-case fuzz found and fixed an encoder/decoder decision mismatch.
- **ZstdSpeed:** native zstd fast levels faster; levels >= 4 byte-identical.
- **ParallelUnits:** default pack/unpack/verify run independent units on a worker pool (`--jobs N`, `HALO_JOBS`; default
  min(threads, RAM/700 MiB, units)), committing results in original order. Archive bytes are identical (SHA-256
  `3aeaa12f...`) at `--jobs 1` and `--jobs 8`. `--jobs 8`: pack 28 min 14 s on an idle machine (4.3 GB RSS); unpack
  13 min 13 s vs 59 min 22 s at `--jobs 1` (4.5x). CTest `halo_parallel_units_test`.
- **Open:** default pack still runs HCM3 on both the plain and the filtered bytes of every executable. Trying only the
  filtered variant when executable regions are detected would roughly halve default pack time on binaries.

B5 unpack on the integrated tree: 53.2 s (was 191.5 s), from parallel decode. Fast runner 20261024T081445.267719Z-f8p6hwg9:
geomean 1.7666, B3/B4/B5 41,851 / 7,299 / 66,879 B, correctness_failures 0. Fresh build, ctest 32/32.

### Debate round 6 (closing)

R7/R8 sent back to Kimi. Its verdict: a fast HCM3 variant cutting middle/top mixing, the APM/post stack and the extra
match inputs would land at ~4.75-4.79 MB on `bin16m` [estimate] (fork gate <= 4.70 MB) and ~0.070-0.080 MB/s
[estimate] (gate >= 0.15 MB/s). It fails both gates, so it is not built. The cut stages are a small share of
instructions, and the 46-context bank plus five first-layer selectors (which carry the binary edge) remain.
Final ranking: BCJ filters and parallel units finished; next is skipping the redundant plain-HCM3 candidate on detected
executables ([estimate] same bytes, pack ~28 -> 14-17 min); then representation work / a byte-domain fast path; then
the gated dual-use HDET1 demo. Debate closed at round 6 of a maximum 8.

## Debate follow-ups executed (2026-10-24/25, four Sonnet workers)

Host rebooted (13:42), wiping /tmp. Datasets regenerated with the same recipe into `/home/dell/halo-bench` (persistent):
the 195.6 MB set now has 163 files (native/ grew), so it is not byte-comparable with the old 160-file set. HCM3 on the
new `bin16m`: 4,651,024 B; `b3_novel` 37,417 B (identical to before).

| Item | Result | Verdict |
|---|---|---|
| Skip plain HCM3 on executables (zstd-3 proxy: plain HCM3 runs only if BCJ shrinks the proxy < 1%) | default pack 38.43 T -> 22.51 T instructions (**1.71x**, 1.84x cycles); archive 41,752,488 B, identical SHA-256 before/after; 16 other executables unchanged | **Shipped** |
| Bit-exact HCM3 layout pass (flat [state][lane] maps, 48-lane AVX2 predict/update, fused first-layer mixers, prefetch) | encode/decode **1.28x / 1.32x** (b3_novel), **1.36x / 1.29x** (4 MiB binary) on CPU 3; bytes identical on all inputs; goldens 585/423/557 B; g++ = clang++ = scalar | **Shipped** |
| Byte match/escape mode | eligible time 98% (B4 tar), 92% (B3 tar) but 7.8% on bin16m; Variant A ratio loss +80% (B4), +20.5% (B3), +0.57% (bin16m): the full model codes matched bytes almost free | **Killed** |
| Dual-use HDET1 semantic index (HSEM1) | payload bit-identical, pack overhead <= 1.2%; semantic recall@10 40.0 vs HRR 34.0 (+6.0, gate +10; bootstrap CI -14..+26); exact queries 0/12; section 4.1x the archive | **Semantic claim killed**; code kept opt-in (`--hsem`) |

The official harness on the committed HEAD (before these changes) still gives B3/B4/B5 41,851 / 7,299 / 66,879 B
(run 20261025T021131.459194Z-hisuyd2c). A worker's manual B4 pack of 7,385 B comes from its own packing procedure, not
from a regression; the harness is authoritative.
Integrated: fast runner 20261025T024459.657265Z-7gkyskp7: geomean 1.7666, B3/B4/B5 41,851 / 7,299 / 66,879 B (identical),
pack 98.8 -> 85.1 s, unpack 96.1 -> 83.6 s, B5 pack/unpack 86.0/53.2 -> 74.0/44.9 s, correctness_failures 0. Fresh build ctest 35/35.
