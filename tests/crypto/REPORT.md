# Crypto hardening results

## Changes

- Added runtime-dispatched SHA-NI using compiler intrinsics in a
  `target("sha,sse4.1")` function. SHA/SSE4.1 capability detection is cached;
  no global ISA flags or production dependencies were added.
- Added an AVX2 eight-block message-schedule path, with serial SHA-256 chaining
  and an eight-round unrolled scalar compression loop. SHA-NI has priority;
  AVX2 is used for batches of at least eight blocks on other AVX2 CPUs.
- Kept the original scalar compression algorithm unchanged. Partial batches,
  padding, and unsupported CPUs still use it. Streaming layout/API and digest
  bytes are unchanged.
- Added missing empty-message and 56-byte FIPS SHA-256 vectors to the native
  test, a private-primitive probe, randomized cryptography differential tests,
  a same-core benchmark runner, and reproducibility instructions.

## Measured throughput

Host: Intel Xeon W-2223, x86-64, 8 logical CPUs, AVX2 available, **no SHA
extensions**. Compiler: GCC 16.2.1, C++20, `-O3`; CMake Release build directory:
`/tmp/halo-build-CryptoHarden`. Rates below are decimal MB/s.

The final comparison was run back-to-back with inherited affinity to CPU 2
under one `/tmp/hcm3-measure-0.lock` acquisition. OpenSSL 3.6.4 used
`openssl speed -elapsed -bytes 16384 -seconds 3 sha256`; HALO processed
512,000,000 bytes per size/path. `-elapsed` matches HALO's wall-clock timer.
Another worker could run under the second shared measurement lock; these
are not idle-machine peak measurements.

| Buffer | Original scalar MB/s | AVX2 dispatch MB/s | Delta MB/s | Gain | System OpenSSL MB/s |
|---|---:|---:|---:|---:|---:|
| 16,384 bytes | 111.019 | 187.248 | +76.229 | +68.66% | 249.119 |
| 1,000,000 bytes | 111.573 | 189.086 | +77.513 | +69.47% | Not measured at this size |

PBKDF2-HMAC-SHA256, password `password`, salt `salt`, 200,000 iterations,
32-byte output, average of five runs in that same locked/core-pinned session:

| Implementation | ms |
|---|---:|
| HALO | 243.874 |
| Python `hashlib.pbkdf2_hmac` | 162.738 |

Both derived exactly
`ca64cfe28ca5559c62fba4afcb19f26889a67d5b135e571bffb087647e01becd`.
PBKDF2's short dependent hash operations do not use the eight-block AVX2
batch; this work does not claim a PBKDF2 acceleration on non-SHA CPUs.

For completeness, the existing unpinned native test printed 223.551 MB/s
before edits and 352.427 MB/s after edits; PBKDF2 was 129.945 ms before and
130.002 ms after. These separate runs were not controlled for machine load
and must not replace the paired comparison above. Earlier paired exploratory
runs reported 203.868/333.565 and 219.772/342.061 scalar/dispatch MB/s.
The historical 39/87 MB/s figures were not used as comparable baselines.

**Native SHA-NI throughput cannot be measured on this CPU.** QEMU timings
are not hardware SHA-NI performance and are deliberately excluded.

## Correctness and compatibility

All following checks completed successfully:

- CMake build of `halo_crypto_test` and `halo_archive_cli`, using `-j2`.
- `halo_crypto_test tests/fixtures/crypto`: official SHA-256/SHA-512, HMAC,
  PBKDF2, NIST AES-256-GCM, RFC 8032 Ed25519, streaming, mutation rejection,
  and fixture PEM compatibility checks passed.
- A separately compiled `HALO_CRYPTO_SCALAR_SHA256` native vector executable
  passed the same tests.
- `tests/crypto/test_crypto_archives.py` passed: native CLI accepted old
  encrypted/signed fixtures and newly generated encrypted, signed, and
  signed-encrypted archives. The optional historical-CLI argument was not used.
- Native `crypto_probe --sha`: **10,000 random lengths/content cases** passed
  scalar versus dispatched, direct AVX2, and randomly chunked streaming
  comparisons; CPU report was `SHA-NI available=0 AVX2 available=1`.
- QEMU user 11.1.1 with `-cpu max`: the same **10,000 cases** passed scalar
  versus SHA-NI dispatch, direct SHA-NI, direct AVX2, and streaming comparisons;
  CPU report was `SHA-NI available=1 AVX2 available=1`.
- The official native crypto vector executable also passed under QEMU.

## Constant-time evidence

Valgrind 3.25.1 Memcheck, public `memcheck.h` client requests, GCC `-O3 -g`:

| Secret-tainted operation | Result |
|---|---|
| AES-256 key expansion and block encryption | No secret-dependent branch/index reported |
| GHASH GF(2^128) multiplication, both operands tainted | No secret-dependent branch/index reported |
| Ed25519 public-key generation and full signing, private seeds tainted | No secret-dependent branch/index reported |
| Equal-length tag comparison, both operands tainted | No secret-dependent branch/index reported |

Eight input patterns were exercised. Outputs were declassified only after
computation. The run exited successfully with
`ERROR SUMMARY: 0 errors from 0 contexts (suppressed: 0 from 0)`.
No production secret-dependent branch/index was found in these tested paths,
so no constant-time production fix was needed.

A deliberate test-only negative control (`--ct-negative`) did produce
`Conditional jump or move depends on uninitialised value(s)`, with its origin
at the secret client request, and exited with the configured status **99**.
Thus the zero-error result is not from disabled secret annotations.

The host has a stripped glibc loader whose mandatory `memcmp` redirection
prevented the initial dynamically linked Valgrind launch. Loader debuginfo
lookup returned HTTP 404. Rebuilding **only the test probe** with `-static`
avoided the loader prerequisite, and the calibrated positive/negative checks
above then ran successfully. Nothing was installed system-wide; Valgrind,
its public headers, QEMU and Capstone were unpacked locally under the temporary
build directory. Production HALO remains dependency-free and built normally.

This is dynamic evidence for the tested compiled paths, not a formal proof,
not a timing-statistics result, and not a claim about other compilers/CPUs,
power/EM leakage, or variable-latency instructions. The final tag accept/reject
branch intentionally exposes the complete authentication result; the compared
bytes do not control early exit. Public-input Ed25519 verification is outside
the secret-signing constant-time claim.

## Randomized differential results

Reference: Python `cryptography` **50.0.1**. Fixed random seed makes failures
reproducible. Each family received 100,000 independent random cases, including
empty inputs, boundary lengths, random keys/seeds, random AAD/nonces, random
contents, and occasional messages up to 4,096 bytes.

| Family | Cases passed | Measured elapsed seconds |
|---|---:|---:|
| AES-256-GCM | 100,000 | 77.491 |
| Ed25519 | 100,000 | 1,609.744 |

AES checks included exact ciphertext/tag bytes, HALO encryption/decryption
round trips, reference decryption, and random single-bit ciphertext/tag
mutation rejection. Ed25519 checks included exact public-key and deterministic
signature bytes, native and reference verification, and random signature-bit
mutation rejection. There were no differential failures. A prior 100-case
calibration also passed (AES 0.103 seconds; Ed25519 2.044 seconds).

Reproduction commands and tool boundaries are in [README.md](README.md).
