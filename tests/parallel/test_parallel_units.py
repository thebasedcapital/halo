#!/usr/bin/env python3
"""Pack/unpack worker count must never change archive bytes.

Usage: test_parallel_units.py HALO_ARCHIVE_CLI HALO_CONTAINER_CLI

Packs one mixed fixture (several multi-chunk binaries, an ELF slice, big text,
small solid-group files, dedup aliases, incompressible noise, an empty file) with
--jobs 1, 2 and 8 and requires byte-identical archives (sha256) for the plain and parity
variants. Encryption salt/nonces are random, so the password variant must match in chunk
table (offsets, sizes, codecs) and manifest instead. Then unpacks and verifies with --jobs 1 and 8.
"""
import filecmp
import json
import hashlib
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLI = sys.argv[1]
CONTAINER = sys.argv[2]


def run(*args, check=True, env=None):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True, env=env)
    if check and result.returncode != 0:
        raise AssertionError(f"{args} failed: {result.stderr.strip()}")
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_tree(a, b):
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(Path(a) / d, Path(b) / d) for d in cmp.common_dirs)


def encrypted_layout(archive):
    """Chunk table and manifest with the random per-pack encryption fields removed."""
    result = subprocess.run([CONTAINER, "metadata", str(archive)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    meta = json.loads(result.stdout)
    chunks = {}
    for hash_, chunk in meta["chunks"].items():
        chunk = dict(chunk)
        chunk.pop("payload_sha256", None)
        chunk.pop("encryption", None)
        chunks[hash_] = chunk
    return {"chunk_order": meta["chunk_order"], "chunks": chunks, "manifest": meta["manifest"]}


def structured_blob(rng, size, vocabulary):
    out = bytearray()
    while len(out) < size:
        out += rng.choice(vocabulary) + rng.randbytes(rng.randrange(1, 5))
    return bytes(out[:size])


def make_source(root: Path):
    rng = random.Random(23)
    vocabulary = [rng.randbytes(rng.randrange(6, 40)) for _ in range(300)]
    (root / "lib").mkdir(parents=True)
    (root / "src" / "deep").mkdir(parents=True)
    (root / "empty-dir").mkdir()
    shared = structured_blob(rng, 300_000, vocabulary)
    # > 256 KiB: content-defined chunks, whole-file and range-group candidates.
    (root / "lib" / "liba.so").write_bytes(structured_blob(rng, 330_000, vocabulary))
    (root / "lib" / "libb.so").write_bytes(structured_blob(rng, 260_000, vocabulary) + shared)
    (root / "lib" / "libc.so").write_bytes(shared + structured_blob(rng, 200_000, vocabulary))
    (root / "lib" / "libb-copy.so").write_bytes((root / "lib" / "libb.so").read_bytes())  # dedup alias
    (root / "lib" / "noise.bin").write_bytes(rng.randbytes(280_000))
    (root / "lib" / "tiny.bin").write_bytes(bytes(range(256)) * 3)
    # Executable regions exercise the BCJ candidates.
    elf = Path(CLI).read_bytes()
    (root / "lib" / "exe-slice").write_bytes(elf[:300_000])
    (root / "empty.bin").write_bytes(b"")
    text = "".join(f"line {i}: the quick brown fox {i * 7 % 13} jumps\n" for i in range(9_000)).encode()
    (root / "src" / "big.txt").write_bytes(text)
    (root / "src" / "deep" / "copy-of-big.txt").write_bytes(text)
    for i in range(12):
        (root / "src" / f"small{i}.c").write_text(f"int f{i}(int x) {{ return x * {i} + 1; }}\n" * 20)


VARIANTS = {
    "plain": [],
    "password": ["--password", "parallel-secret"],
    "parity": ["--parity", "on"],
}
# The plain variant also covers --jobs 2; the others keep the matrix (and wall time) small.
JOBS = {"plain": (1, 2, 8), "password": (1, 8), "parity": (1, 8)}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "tree"
        src.mkdir()
        make_source(src)

        def pack(variant, jobs):
            archive = tmp / f"{variant}-j{jobs}.halo"
            run("pack", src, archive, "--no-index", "--no-context", *VARIANTS[variant], "--jobs", jobs)
            return variant, jobs, archive

        # Independent processes: run the whole matrix concurrently to keep wall time down.
        with ThreadPoolExecutor(max_workers=4) as pool:
            packed = list(pool.map(lambda args: pack(*args), [(v, j) for v in VARIANTS for j in JOBS[v]]))

        for variant in VARIANTS:
            archives = {jobs: archive for v, jobs, archive in packed if v == variant}
            if variant == "password":
                # Salt and per-chunk nonces are random by design, so ciphertext bytes (and the
                # compressed metadata size) differ between ANY two packs. Everything else must
                # match: chunk order, offsets, stored sizes, codecs and the manifest.
                layouts = {jobs: encrypted_layout(archive) for jobs, archive in archives.items()}
                assert all(layout == layouts[1] for layout in layouts.values()), f"{variant}: chunk layout depends on --jobs"
                print(f"ok {variant}: --jobs {', '.join(map(str, JOBS[variant]))} -> identical chunk table (offsets, sizes, codecs) and manifest")
                continue
            digests = {jobs: sha256(archive) for jobs, archive in archives.items()}
            assert len(set(digests.values())) == 1, f"{variant}: archive bytes depend on --jobs: {digests}"
            print(f"ok {variant}: --jobs {', '.join(map(str, JOBS[variant]))} -> sha256 {digests[1][:16]} "
                  f"({archives[1].stat().st_size} bytes)")

        # HALO_JOBS selects the same worker pool as --jobs.
        env_archive = tmp / "plain-env.halo"
        run("pack", src, env_archive, "--no-index", "--no-context", env={**os.environ, "HALO_JOBS": "3"})
        assert sha256(env_archive) == sha256(tmp / "plain-j1.halo"), "HALO_JOBS changed archive bytes"
        for bad in ("0", "x", "-1"):
            assert run("pack", src, tmp / "bad.halo", "--jobs", bad, check=False).returncode != 0, f"--jobs {bad} accepted"

        # Parallel decode: identical tree, verify ok, errors still reported.
        for variant in VARIANTS:
            archive = tmp / f"{variant}-j1.halo"
            extra = VARIANTS[variant] if variant == "password" else []
            for jobs in (1, 8):
                out = tmp / f"{variant}-out-j{jobs}"
                run("unpack", archive, out, "--jobs", jobs, *extra)
                assert same_tree(src, out), f"{variant}: unpack --jobs {jobs} tree differs"
                run("verify", archive, "--jobs", jobs, *extra)
            print(f"ok {variant}: unpack/verify --jobs 1 and 8 exact")

        # Corrupt one payload byte: parallel verify must still fail like serial verify.
        data = bytearray((tmp / "plain-j1.halo").read_bytes())
        data[len(data) // 3] ^= 0xFF
        corrupt = tmp / "corrupt.halo"
        corrupt.write_bytes(bytes(data))
        results = [run("verify", corrupt, "--jobs", jobs, check=False) for jobs in (1, 8)]
        assert all(r.returncode != 0 for r in results), "corrupt archive verified"
        assert results[0].stdout == results[1].stdout, "verify errors differ between --jobs 1 and 8"
        print("ok corruption: --jobs 1 and 8 report the same verify failure")
    print("all parallel unit checks passed")


main()
