#!/usr/bin/env python3
"""Cross-file solid zstd groups for binary data (halo_archive_cli pack).

Usage: test_binary_groups.py HALO_ARCHIVE_CLI HALO_CONTAINER_CLI

Covers: grouping round trips (hot and default profile), dedup aliases into group
slices, mixed text + binary trees, random access into a group, the 8 MiB decode
unit bound, and `unpack --in-place` of a grouped archive.
"""
import filecmp
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

CLI = sys.argv[1]
CONTAINER = sys.argv[2]
MAX_DECODE_UNIT = 8 * 1024 * 1024
CDC_MAX_CHUNK = 256 * 1024


def run(*args, check=True):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise AssertionError(f"{args} failed: {result.stderr.strip()}")
    return result


def same_tree(a, b):
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(Path(a) / d, Path(b) / d) for d in cmp.common_dirs)


def metadata(archive):
    result = subprocess.run([CONTAINER, "metadata", str(archive)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def structured_blob(rng, size, vocabulary):
    """Compressible, executable-like bytes: repeated records with varying fields."""
    out = bytearray()
    while len(out) < size:
        record = rng.choice(vocabulary)
        out += record + rng.randbytes(rng.randrange(1, 5))
    return bytes(out[:size])


def make_source(root: Path, scale=1.0):
    rng = random.Random(11)
    vocabulary = [rng.randbytes(rng.randrange(6, 40)) for _ in range(400)]
    (root / "lib").mkdir(parents=True)
    (root / "src" / "deep").mkdir(parents=True)
    (root / "empty-dir").mkdir()
    shared = structured_blob(rng, int(700_000 * scale), vocabulary)
    # Binary files beyond the 256 KiB CDC threshold become several chunks each.
    (root / "lib" / "liba.so").write_bytes(structured_blob(rng, int(1_300_000 * scale), vocabulary))
    (root / "lib" / "libb.so").write_bytes(structured_blob(rng, int(900_000 * scale), vocabulary) + shared)
    (root / "lib" / "libc.so").write_bytes(shared + structured_blob(rng, int(500_000 * scale), vocabulary))
    # Exact duplicate: every chunk is a dedup alias of libb.so's chunks.
    (root / "lib" / "libb-copy.so").write_bytes((root / "lib" / "libb.so").read_bytes())
    # Incompressible payload stays raw and must not be pulled into a group.
    (root / "lib" / "noise.bin").write_bytes(rng.randbytes(int(600_000 * scale)))
    (root / "lib" / "tiny.bin").write_bytes(bytes(range(256)) * 3)
    (root / "empty.bin").write_bytes(b"")
    text = "".join(f"line {i}: the quick brown fox {i * 7 % 13} jumps\n" for i in range(int(30_000 * scale))).encode()
    (root / "src" / "big.txt").write_bytes(text)  # > 256 KiB text chunks too
    (root / "src" / "deep" / "copy-of-big.txt").write_bytes(text)
    for i in range(12):
        (root / "src" / f"small{i}.c").write_text(f"int f{i}(int x) {{ return x * {i} + 1; }}\n" * 20)


def chunk_layout(meta):
    chunks = meta["chunks"]
    groups = {h: c for h, c in chunks.items() if isinstance(c.get("solid"), dict) and c["solid"].get("format")}
    return chunks, groups


def check_profile(tmp: Path, src: Path, label: str, pack_args):
    archive = tmp / f"{label}.halo"
    run("pack", src, archive, *pack_args, "--no-index", "--no-context", "--parity", "off")
    run("verify", archive)
    out = tmp / f"{label}-out"
    run("unpack", archive, out)
    assert same_tree(src, out), f"{label}: unpacked tree differs"
    meta = metadata(archive)
    chunks, groups = chunk_layout(meta)
    assert chunks, f"{label}: no chunk metadata"
    for hash_, chunk in groups.items():
        assert chunk["original_size"] <= MAX_DECODE_UNIT, f"{label}: decode unit {chunk['original_size']} exceeds 8 MiB"
    return archive, meta, chunks, groups


def file_rows(meta):
    files = meta["manifest"]["files"]
    return {row["path"]: row for row in files}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "tree"
        src.mkdir()
        make_source(src)

        # --- hot profile: grouped binary chunks --------------------------------
        archive, meta, chunks, groups = check_profile(tmp, src, "hot", ["--profile", "hot"])
        big_groups = [c for c in groups.values() if c["original_size"] > CDC_MAX_CHUNK]
        assert big_groups, "hot: expected a solid group larger than one CDC chunk"
        assert all(c["codec_name"] in ("zstd", "bcj-zstd", "bcj-xz") for c in big_groups), [c["codec_name"] for c in big_groups]
        rows = file_rows(meta)
        sliced = {p: [r for r in row["chunks"] if "solid_offset" in r] for p, row in rows.items()}
        assert any(len(v) > 1 for v in sliced.values()), "hot: no file reads multiple slices of a group"
        # Dedup aliases: the duplicate names the very same slices as its original.
        orig = [(r["hash"], r.get("solid_offset"), r["size"]) for r in rows["lib/libb.so"]["chunks"]]
        copy = [(r["hash"], r.get("solid_offset"), r["size"]) for r in rows["lib/libb-copy.so"]["chunks"]]
        assert orig == copy, "hot: duplicate file does not alias the original's chunks"
        # Content-defined chunks shared by two different files resolve to one group slice.
        slices = lambda path: {(r["hash"], r.get("solid_offset")) for r in rows[path]["chunks"]}
        assert slices("lib/libb.so") & slices("lib/libc.so"), "hot: no shared chunk between libb.so and libc.so"
        # (Incompressible chunks that sit between compressible ones ride in the group as zstd raw blocks.)
        stored = sum(c["stored_size"] for c in chunks.values())
        raw_unique = sum(c["original_size"] for c in chunks.values())
        assert stored < raw_unique, (stored, raw_unique)
        print(f"ok hot: {len(groups)} groups ({len(big_groups)} multi-chunk), {len(chunks)} stored chunks, dedup aliases share slices")

        # Encryption and parity keep working over group slices.
        variants = (
            ("pw", ["--password", "s3cret", "--parity", "off"], ["--password", "s3cret"]),
            ("parity", ["--parity", "on"], []),
        )
        for label, pack_extra, unpack_extra in variants:
            variant = tmp / f"{label}.halo"
            run("pack", src, variant, "--profile", "hot", "--no-index", "--no-context", *pack_extra)
            out = tmp / f"{label}-out"
            run("unpack", variant, out, *unpack_extra)
            assert same_tree(src, out), f"{label}: unpacked tree differs"
        print("ok hot: password and parity variants round trip")

        # Random access into a group.
        extracted = tmp / "libc-extracted.so"
        run("extract", archive, "lib/libc.so", extracted)
        got = extracted
        assert got.read_bytes() == (src / "lib" / "libc.so").read_bytes()
        cat = subprocess.run([CLI, "cat", str(archive), "lib/libb-copy.so"], capture_output=True)
        assert cat.returncode == 0 and cat.stdout == (src / "lib" / "libb.so").read_bytes()
        print("ok hot: extract/cat of a grouped file")

        # --- default profile: mixed text + binary --------------------------------
        # The default profile runs context mixing over each file, so keep this tree small.
        small = tmp / "small-tree"
        small.mkdir()
        make_source(small, scale=0.45)
        check_profile(tmp, small, "default", [])
        print("ok default profile: mixed text+binary round trip")

        # --- in-place unpack of a grouped archive --------------------------------
        inplace = tmp / "inplace.halo"
        inplace.write_bytes(archive.read_bytes())
        out = tmp / "inplace-out"
        report = json.loads(run("unpack", inplace, out, "--in-place", "-y", "--keep-free", "0").stdout)
        assert report["archive_removed"] and report["logical_root_ok"] is True, report
        assert not inplace.exists()
        assert same_tree(src, out)
        print("ok in-place unpack of a grouped archive")

        # --- group boundary: a corpus bigger than one 8 MiB context ---------------
        big = tmp / "big"
        (big / "d").mkdir(parents=True)
        rng = random.Random(5)
        vocabulary = [rng.randbytes(rng.randrange(6, 40)) for _ in range(400)]
        for i in range(5):
            (big / "d" / f"f{i}.so").write_bytes(structured_blob(rng, 2_300_000, vocabulary))
        archive, meta, chunks, groups = check_profile(tmp, big, "bigset", ["--profile", "hot"])
        sizes = sorted(c["original_size"] for c in groups.values())
        assert len(groups) >= 2 and sizes[-1] <= MAX_DECODE_UNIT, sizes
        print(f"ok group split at the 8 MiB bound: {sizes}")

        # --- incompressible only: no group may be stored larger than raw chunks -----
        noise = tmp / "noise"
        noise.mkdir()
        rng = random.Random(9)
        for i in range(3):
            (noise / f"n{i}.bin").write_bytes(rng.randbytes(900_000))
        archive, meta, chunks, groups = check_profile(tmp, noise, "noise", ["--profile", "hot"])
        stored = sum(c["stored_size"] for c in chunks.values())
        raw_unique = sum(c["original_size"] for c in chunks.values())
        assert not groups and stored <= raw_unique, (len(groups), stored, raw_unique)
        print(f"ok incompressible tree: {len(chunks)} raw chunks, no group")
    print("all binary group checks passed")


if __name__ == "__main__":
    main()
