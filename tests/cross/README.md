# Executed cross-architecture determinism

```
x86_64 native <-- identical HCM3/HPM3/HBP3 streams --> static target + QEMU
      |                                                    |
      +-- pack -- byte-identical .halo -- unpack/verify -----+
```

HALO has no target-side third-party dependencies. Cross compilers, QEMU,
Python, `file`, `readelf`, and `flock` are host-side test tools only. The
harness builds at `-j2`, validates ELF machine/class/byte order and absence of
an interpreter, executes each test under QEMU explicitly (not binfmt), compares
all three frozen stream files byte-for-byte against native output, and compares
whole archive bytes. It then unpacks and verifies archives in both directions,
checking every restored filename and file byte. The fixture includes an empty
file, every byte value, UTF-8 text, structured text, and a nested directory.
Archive comparisons disable index/context/parity, force the named codec, disable
solid grouping, and use a shared source tree with fixed permissions/timestamps.

## Portability defects found by execution

The first i686 HCM1 run failed its frozen golden: **638 bytes** instead of
639, despite a same-build round trip passing. The legacy HCP1 golden also
failed. HCP2 passed, so round-trip testing alone would have missed the bug.
The initial-context hash in HCM1/2/3 shifted `std::size_t pos` left by 40,
which is undefined for a 32-bit `size_t`. All three expressions now widen
`pos` to `std::uint64_t` **before** shifting. The expression and frozen
bitstreams on 64-bit targets are unchanged; no new format or compatibility
alias is introduced.

The i686 DEFLATE test also rejected a tiny valid stream when the caller
allowed 1 GiB of output. The shared parser incorrectly applied the compressed
input's `SIZE_MAX / 8` bit-position bound to the output's **byte** budget.
The input bit bound is retained; output budgets remain byte budgets.
Token-budget addition now saturates without overflow, and token increments
are checked before incrementing. A new regression decodes the same small
stream with `SIZE_MAX` as its caller budget, without preallocating that budget.

The i686 Zstandard test then exposed a zero default output budget:
`std::size_t{1} << 32` is undefined on a 32-bit target. The default is now
4 GiB on wider targets and `SIZE_MAX` on 32-bit targets. The shift uses
`std::uint64_t`; a compile-time regression pins the representable default.
The existing 64-bit default and Zstandard frame format are unchanged.


## Reproduce

On an Arch Linux host with sudo permission:

```sh
./tests/cross/install-arch.sh /tmp/halo-build-CrossArch
# halo_vm_test also exercises the existing deterministic B4 tar benchmark.
# Generate its pinned fixture if this checkout has not run autoresearch yet:
test -d build/autoresearch-inputs/b4_docs_json_corpus/docs-json-corpus || \
  python3 benchmarks/corpora/gen/generate_corpus.py b4_docs_json_corpus \
    build/autoresearch-inputs/b4_docs_json_corpus
python3 tests/cross/run.py \
  --work-dir /tmp/halo-build-CrossArch \
  --architectures aarch64 powerpc64 i686 \
  --unit-only i686 \
  --powerpc64-cxx /tmp/halo-build-CrossArch/toolchains/powerpc64-power8--musl--stable-2024.05-1/bin/powerpc64-linux-g++ \
  --full-native-ctest
```

`aarch64` uses Arch's `aarch64-linux-gnu-g++` and glibc; `i686` uses the host
GCC's `-m32` multilib and glibc. `powerpc64` uses Bootlin's **big-endian** POWER8
musl toolchain (GCC 13.3.0), pinned to
[stable-2024.05-1](https://toolchains.bootlin.com/downloads/releases/toolchains/powerpc64-power8/tarballs/powerpc64-power8--musl--stable-2024.05-1.tar.xz)
with SHA-256
`d5f928ed99dd4f7dae5c4b3d47c0f463a990b7744866d89ba82e08a7ee9f9a8a`.
`qemu-aarch64-static`, `qemu-ppc64-static`, and `qemu-i386-static` execute the
statically linked target binaries without a target root filesystem.

The i686 archive CLI build was attempted and **failed**: the separately linked
HDET1 integer neural engine requires GCC `__int128`, which GCC does not expose
for `-m32`. This is a compiler/engine support limitation, not an observed
bitstream mismatch. `--unit-only i686` explicitly selects the nine successfully
built codec/VM/crypto/JSON tests, including all HCM3/HPM3/HBP3 goldens; it does
not claim a 32-bit archive CLI or 32-bit neural lane. Omit that flag to reproduce
the compile failure. Full archive checks execute on AArch64 and big-endian
PowerPC64.

The default `--lock /tmp/hcm3-measure-1.lock` wraps **each** test or CLI process
individually; there is no batch of processes inside a measurement lock. Logs,
exact commands/exit statuses/timings (`results.json`), golden streams, archives,
and restored trees stay under `--work-dir`, outside the repository. Missing
tools, failed tests, unequal bytes, dynamic linkage, or the wrong ELF identity
stop the harness with a nonzero exit code. `--skip-build` reuses built binaries.
Omit `--full-native-ctest` for the nine named unit tests plus archive checks only.
For a staged rerun, `--unit-architectures i686` executes only those unit tests
and reuses the other architectures' existing golden dumps; archive checks
still cover every architecture not explicitly marked `--unit-only`. The
default runs all nine unit tests on every selected architecture.
`--unit-tests` can restrict those reruns to named tests; it does not narrow
the default matrix or change the frozen goldens.

For the optional CMake target (AArch64 only):

```sh
cmake -S . -B /tmp/halo-build-CrossArch/driver -DHALO_ENABLE_CROSS_TESTS=ON
cmake --build /tmp/halo-build-CrossArch/driver --target cross-test
```

For a standalone static cross build, use `cmake/LinuxStaticCross.cmake`, passing
`HALO_CROSS_CXX`, `HALO_CROSS_PROCESSOR`, and optionally `HALO_CROSS_FLAGS=-m32`.
No target executable is run during configuration or prior generation.

## Executed matrix (latest run)

Command (run from the repository root, with `PATH` providing a `sudo` that
accepts the local password; `install-arch.sh` calls `sudo pacman` non-interactively):

```sh
./tests/cross/install-arch.sh /tmp/halo-build-CrossArch
python3 tests/cross/run.py --work-dir /tmp/halo-build-CrossArch \
  --architectures aarch64 powerpc64 i686 --unit-only i686 \
  --lock /tmp/hcm3-measure-3.lock \
  --powerpc64-cxx /tmp/halo-build-CrossArch/toolchains/powerpc64-power8--musl--stable-2024.05-1/bin/powerpc64-linux-g++
```

`--full-native-ctest` was **not** passed, so the x86_64 CTest sweep is not
part of this run; the x86_64 native column below is the native reference build
of the nine unit tests and archive CLI only. The B4 fixture
`build/autoresearch-inputs/b4_docs_json_corpus/docs-json-corpus` was already present.
`install-arch.sh` reported `gcc-multilib` as "nothing to do" (the package is
already satisfied by the installed GCC multilib), and `-m32` executes a 32-bit
binary (`sizeof(void*) == 4`). The PowerPC64 toolchain was downloaded and its
SHA-256 verified (`OK`); it reports `powerpc64-linux-g++` GCC 13.3.0.

Result: **69 of 69 commands PASS**, exit status 0. Total wall time of
`run.py`: **5407.32 s** (about 90 min), with install-arch.sh about 9 s.
The x86_64 native build alone took 172.5 s; the emulated builds took
204.4 s (AArch64), 107.5 s (PowerPC64), and 59.2 s (i686).

Unit tests (seconds, from `results.json`; every one PASS):

```
test                       x86_64   aarch64   powerpc64   i686
halo_cm_test                 7.9      39.7        41.9      55.9
halo_cm2_test                9.9      49.6        54.1      70.6
halo_cm3_test               31.1     143.4       154.3     191.6
halo_vm_test               143.8     634.8      1190.5     929.9
halo_deflate_replay_test    19.3     196.5       242.6     120.4
halo_zstd_test               1.3       7.0         8.3       7.7
halo_lzma_test               0.5       1.9         2.2       2.1
halo_crypto_test             0.5       3.6         2.3       3.4
halo_json_test               0.2       2.3         3.2       2.2
```

The i686 zstd default-output-budget fix described above is now executed:
`halo_zstd_test` PASSes on i686 (and on the other architectures), and the
JSON 512-level nesting limit change in `halo_json_test` PASSes on all four.

Golden identity (each `GOLDEN` line in the logs; the harness asserts the
bytes equal the x86_64 golden):

```
stream    bytes  sha256 (identical on x86_64, aarch64, powerpc64, i686)
hcm3.bin    585  2dc14e45f56e09a9fe06531f946a1b558d51696f9d9af48cb824f6877e46798f
hpm3.bin    423  068518e22c7a8ecea225a1eb32fd839a201e46cf5d36355a83ee13a3a572f93c
hbp3.bin    557  c6d9d1e97d45e23189678ab78e27d813ab85f8313d6d718767981325586f2d83
```

Archive checks (AArch64 and big-endian PowerPC64; i686 is unit-only):

```
codec       bytes  sha256 (x86_64 = aarch64 = powerpc64, asserted equal)
cm3          1408  e886d7cf2d7b30a1eab67395bef531c6dc7f51b1275f96b7c26793a6a80a6949
cm3-prior    1451  dda9bf9dc4586ecd6ba474e6e8ae15756f97bcced5c78ac659b6f7eb1e15ff53
```

For each codec, all eight unpack/verify steps PASS in both directions: x86_64
to/from AArch64 and x86_64 to/from PowerPC64, each with an unpack that
compares every restored filename and file byte to the fixture, followed by
`verify`. Unpack times for `cm3-prior` ranged from 15.1 s (x86_64) to 70.5 s
(PowerPC64 under QEMU).

Artifacts: `results.json` at `/tmp/halo-build-CrossArch/results.json`; per-command
logs at `/tmp/halo-build-CrossArch/<label>.log`; golden streams under
`/tmp/halo-build-CrossArch/goldens/<arch>/`; archives at
`/tmp/halo-build-CrossArch/<arch>-<codec>.halo`.

No new portability defects were found in this run.

## Prior representation

The old checked-in decimal C++ array occupied 3,813,158 bytes. The binary prior
is exactly 1,048,576 bytes; the replacement C++ wrapper is 282 bytes. The byte
payload is unchanged, SHA-256
`5edf9239332cce41dc72502e0a3e332b5cd3f95ef2becc1c291a77b48d0d6050`.
`cmake/GenerateCm3Prior.cmake` checks size and SHA-256, reads the binary as hex,
and writes portable array literals into the build directory. Both native and
cross builds use this same pure-CMake custom command. No assembler, `objcopy`,
Python, host-endian word conversion, target execution, or runtime file access
is involved. Changing the binary or generator regenerates the include.

The full prior integration test now reads the binary directly and independently
checks its complete SHA-256. HCM3/HPM3/HBP3 golden tests still pin their original
lengths and FNV-1a hashes; the cross harness also compares their actual bytes.
