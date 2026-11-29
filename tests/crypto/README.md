# Native crypto hardening checks

Production HALO remains C++20 with no third-party dependencies. Python
`cryptography`, Valgrind's public client-request headers, and QEMU are optional
test tools only. `crypto_probe.cpp` deliberately includes the implementation in
one test-only translation unit so private primitives remain private.

SHA-256 dispatch order is SHA-NI (SHA + SSE4.1), AVX2 (eight-block batches),
then the original scalar compressor. The AVX2 schedule expands eight blocks
in parallel, but the chaining state is compressed sequentially. Partial batches
and padding use scalar compression on non-SHA CPUs. The scalar algorithm,
digest encoding, streaming interface, and archive format are unchanged.

## Build and run

From the repository root (use `-j2` for the CMake build):

```sh
cmake -S . -B /tmp/halo-build-CryptoHarden -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/halo-build-CryptoHarden --target halo_crypto_test halo_archive_cli -j2
/tmp/halo-build-CryptoHarden/halo_crypto_test tests/fixtures/crypto
python tests/crypto/test_crypto_archives.py /tmp/halo-build-CryptoHarden/halo_archive_cli

g++ -std=c++20 -O3 -g tests/crypto/crypto_probe.cpp -o /tmp/halo-build-CryptoHarden/crypto_probe
g++ -std=c++20 -O3 -fPIC -shared tests/crypto/crypto_probe.cpp -o /tmp/halo-build-CryptoHarden/crypto_probe.so
/tmp/halo-build-CryptoHarden/crypto_probe --sha
/tmp/halo-build-CryptoHarden/crypto_probe --bench
python tests/crypto/test_crypto_differential.py /tmp/halo-build-CryptoHarden/crypto_probe.so
valgrind --tool=memcheck --error-exitcode=99 --track-origins=yes /tmp/halo-build-CryptoHarden/crypto_probe --ct
```

If Valgrind headers are outside the system include path, add `-I<include>` when
compiling the executable. Without headers, `--ct` explicitly fails rather than
silently running without secret annotations. `HALO_CRYPTO_SCALAR_SHA256` is a
compile-time test switch that disables accelerated SHA dispatch.
If a stripped host loader prevents Valgrind's mandatory startup redirects,
compile the probe with `-static` and use that executable under Valgrind;
the production library must remain built normally. This avoids requiring
system loader debug packages and retains the secret client requests.

For a back-to-back comparison on CPU 2 under one measurement lock:

```sh
flock /tmp/hcm3-measure-0.lock python tests/crypto/bench_crypto.py /tmp/halo-build-CryptoHarden/crypto_probe --core 2
```

This runs system OpenSSL SHA-256 with a 16,384-byte buffer for three seconds,
then HALO scalar/dispatch at 16,384 and 1,000,000 bytes, then HALO and Python
`hashlib` PBKDF2-HMAC-SHA256 (200,000 iterations, 32-byte output, five runs).
All child processes inherit the same CPU affinity. OpenSSL uses `-elapsed`
to match the other tools' wall-clock measurements. Its displayed `k` units
are thousands of bytes/second, so divide by 1,000 for decimal MB/s.

`--sha` compares 10,000 deterministic random message lengths (including all
lengths 0–255) and random contents against the unchanged scalar compressor,
using one-shot and randomly chunked streaming updates. It also calls each
available accelerated compressor directly, including AVX2 on SHA-capable CPUs.
Official FIPS vectors remain in `halo_crypto_test`.

`test_crypto_differential.py` defaults to **100,000 cases per family**, not
100,000 divided between them. It checks AES-256-GCM ciphertext/tag bytes,
both implementations' decryption, and mutated ciphertext rejection. It checks
Ed25519 public keys and deterministic signatures byte-for-byte, native and
reference verification, and mutated-signature rejection. Random seeds are
fixed for reproducibility; messages cover block/padding boundaries, empty
inputs, random lengths, and occasional 4,096-byte messages. `--family aes`
and `--family ed` split the workload; `--cases` supports short calibration.

For a CPU without SHA extensions, QEMU user emulation can expose them:

```sh
qemu-x86_64 -cpu max /tmp/halo-build-CryptoHarden/crypto_probe --sha
qemu-x86_64 -cpu max /tmp/halo-build-CryptoHarden/halo_crypto_test tests/fixtures/crypto
```

QEMU validates instruction semantics and dispatch only; its timing must not be
reported as native SHA-NI performance. Share the two measurement locks
`/tmp/hcm3-measure-0.lock` and `/tmp/hcm3-measure-1.lock` with other benchmark
workers when running heavy commands.

## Constant-time scope

The Memcheck probe marks AES keys and plaintext blocks, both GHASH operands,
Ed25519 private seeds, and both tag-comparison operands undefined using
Valgrind client requests. Outputs are marked defined only after computation.
It exercises AES-256 key expansion/encryption, GF(2^128) multiplication,
Ed25519 public-key generation and full signing (including secret scalar
multiplications), and equal-length tag comparison across eight patterns.
Public fixed basepoint constants are warmed before tainting.
The `--ct-negative` mode intentionally branches on an undefined secret and
must exit with Memcheck's configured error status (99 in the command above).
It calibrates the checker; it is never part of production HALO.

A zero-error run is dynamic evidence that these tested compiled paths do not
branch or index memory on secret data. It is not a formal constant-time proof,
does not establish behavior on other compiler/architecture combinations, and
does not cover power/EM leakage or operand-dependent instruction latency.
The final authentication accept/reject branch is intentionally outside the
comparison primitive's constant-time boundary: it reveals only whether the
full tag matched, never the matching-prefix length. Signature verification
handles public inputs and is not claimed to be secret-independent.
