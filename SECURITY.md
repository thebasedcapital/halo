# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately, **not** as a public issue.
Open a [GitHub security advisory](https://github.com/thebasedcapital/halo/security/advisories/new)
or email the maintainer listed on the repository profile. We aim to acknowledge
within a few days and to coordinate disclosure once a fix is available.

## Scope and threat model

HALO treats **archive input as untrusted**. The format's guarantees:

- **Integrity** — every lane records SHA-256 payload hashes under a Merkle root;
  `halo_archive_cli verify` detects any modified byte and names the affected chunk.
- **Authenticity** — `halo_archive_cli sign` signs the canonical metadata with
  Ed25519; `verify` re-checks the signature and public-key fingerprint. Receipts
  prove an archive is *intact*; signatures prove *who produced it*.
- **Confidentiality** — `pack --password` derives a key with PBKDF2-HMAC-SHA256
  (200,000 iterations) and encrypts each payload chunk with AES-256-GCM.
- **Malformed-input safety** — extraction rejects absolute paths, `..` traversal,
  and symlink escape (`validate_archive_path`, applied on both pack and extract).
  Committed `halo_container_malformed_smoke` and `halo_container_mutation_fuzz`
  targets exercise this surface; the fuzzer also builds under ASan+UBSan.

Archive metadata and MCP messages use HALO's standard-library-only JSON parser.
It rejects malformed UTF-8 and invalid Unicode surrogate pairs, uses an explicit
stack for nested containers, and distinguishes syntax errors from numeric overflow.
Metadata serialization retains sorted object keys and historical floating-point
and escaping bytes, since those bytes are covered by signatures. The
`halo_json_test` target checks committed baseline dumps, malformed strings, API
conversions, and deterministic randomized documents. MCP's replacement mode
replaces malformed output text with U+FFFD; archive metadata uses strict mode.

## Not yet covered (do not rely on)

- Resource-exhaustion defenses (decompression bombs, allocation limits) are not
  yet demonstrated.
- Cross-hardware determinism of the neural lane is verified across x86_64 CPU, CUDA SM 7.5 PTX `dp4a`, and static AArch64 (`qemu-aarch64`), not yet on bare-metal Apple Silicon or RISC-V hardware.
- Index postings and semantic signatures may leak information about archived
  content; treat an indexed archive's metadata as readable by anyone holding it.
