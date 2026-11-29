#!/usr/bin/env python3
"""Plain-vs-filtered HCM3 selection rule (halo_archive_cli pack, default profile).

Rule under test (native/halo_archive_cli.cpp, plain_cm3_candidate_needed): a unit with
detected executable regions runs plain HCM3 only when the BCJ filter does NOT shrink a
zstd-3 proxy by at least 1%; otherwise plain HCM3 is skipped and the filtered HCM3 candidate
competes with the cheap classical candidates. Units without executable regions are untouched.

The CLI prints one `halo-select:` line per decision when HALO_TRACE_SELECT is set.

usage: test_bcj_selection.py <halo_archive_cli> <halo_container_cli>
"""
import filecmp
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CLI = sys.argv[1]
CONTAINER = sys.argv[2]
TEXT_ALPHABET = b"abcdefghijklmnopqrstuvwxyz ,.\n"


def run(*args, env=None):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True,
                            env={**os.environ, **(env or {})})
    assert result.returncode == 0, f"{args}: {result.stderr}"
    return result


def metadata(archive):
    result = subprocess.run([CONTAINER, "metadata", str(archive)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def elf64(code: bytes, vaddr=0x401000) -> bytes:
    """Minimal x86-64 ELF: header, one SHF_EXECINSTR .text section, .shstrtab, section table."""
    text_off = 64
    shstr = b"\0.text\0.shstrtab\0"
    shstr_off = text_off + len(code)
    sh_off = (shstr_off + len(shstr) + 7) & ~7
    header = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    header += struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, vaddr, 0, sh_off, 0, 64, 0, 0, 64, 3, 2)
    sections = bytes(64)
    sections += struct.pack("<IIQQQQIIQQ", 1, 1, 0x6, vaddr, text_off, len(code), 0, 0, 16, 0)
    sections += struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
    image = header + code + shstr
    image += bytes(sh_off - len(image)) + sections
    return image


def call_heavy_code(rng, size, vaddr=0x401000):
    """Pseudo x86-64: E8 rel32 calls to a small set of absolute targets amid filler.

    The same target gives different rel32 bytes at different sites, which is exactly what the
    branch filter normalises, so the filtered bytes compress clearly better.
    """
    targets = [0x402000 + 0x40 * k for k in range(48)]
    out = bytearray()
    while len(out) < size:
        if rng.random() < 0.55:
            rel = (rng.choice(targets) - (vaddr + len(out) + 5)) & 0xFFFFFFFF
            out += b"\xe8" + struct.pack("<I", rel)
        else:
            out += bytes(rng.choice(b"\x00@ABCDEFGHIJKLMNOP") for _ in range(rng.randrange(2, 6)))
    return bytes(out[:size])


def neutral_code(rng, size):
    """Executable section holding ASCII only: no branch/RIP-relative pattern, filter is a no-op."""
    return bytes(rng.choice(TEXT_ALPHABET) for _ in range(size))


def decisions(stderr):
    return re.findall(r"halo-select: raw=(\d+) regions=(\d+) zstd3 plain=(\d+) filtered=(\d+) -> (run|skip) plain HCM3", stderr)


def pack_check(tmp, name, files, expect):
    src = tmp / name
    src.mkdir()
    for fname, data in files.items():
        (src / fname).write_bytes(data)
    archive = tmp / f"{name}.halo"
    result = run("pack", src, archive, "--no-index", "--no-context", "--parity", "off",
                 env={"HALO_TRACE_SELECT": "1"})
    run("verify", archive)
    out = tmp / f"{name}-out"
    run("unpack", archive, out)
    for fname in files:
        assert filecmp.cmp(src / fname, out / fname, shallow=False), f"{name}: {fname} differs after unpack"
    rows = decisions(result.stderr)
    verdicts = {row[4] for row in rows}
    assert verdicts == expect, f"{name}: decisions {rows} (expected only {expect})"
    codecs = sorted({c["codec_name"] for c in metadata(archive)["chunks"].values()})
    print(f"ok {name}: {len(rows)} decision(s) {sorted(verdicts) or '-'}; stored codecs {codecs}")
    return rows, codecs


def main():
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. Call-heavy executables in a solid group: the filter wins the proxy by far -> skip plain.
        code_files = {f"c{i}.elf": elf64(call_heavy_code(rng, 9000 + 200 * i)) for i in range(6)}
        rows, codecs = pack_check(tmp, "code-group", code_files, {"skip"})
        for _, _, plain, filtered, _ in rows:
            assert int(filtered) * 100 <= int(plain) * 99, rows
        assert "bcj-cm3" in codecs or "bcj-zstd" in codecs or "bcj-xz" in codecs, codecs

        # 2. Executable regions the filter cannot improve -> plain HCM3 still competes.
        flat_files = {f"n{i}.elf": elf64(neutral_code(rng, 9000 + 200 * i)) for i in range(6)}
        rows, codecs = pack_check(tmp, "neutral-group", flat_files, {"run"})
        for _, _, plain, filtered, _ in rows:
            assert int(filtered) * 100 > int(plain) * 99, rows

        # 3. One large call-heavy ELF (CDC chunked, whole-file HCM3 context) -> skip, and a large
        #    neutral one -> run.
        big_code = elf64(call_heavy_code(rng, 300_000))
        rows, _ = pack_check(tmp, "code-large", {"big.elf": big_code}, {"skip"})
        big_flat = elf64(neutral_code(rng, 300_000))
        pack_check(tmp, "neutral-large", {"big.elf": big_flat}, {"run"})

        # 4. No executable regions: no decision is made at all (plain HCM3 path unchanged).
        plain_files = {f"t{i}.bin": bytes(rng.choice(TEXT_ALPHABET) for _ in range(9000 + 100 * i)) for i in range(6)}
        plain_files["raw.elf"] = b"\x7fELF" + bytes(rng.randrange(256) for _ in range(9000))  # truncated header: no regions
        pack_check(tmp, "no-regions", plain_files, set())
    print("all bcj selection checks passed")


if __name__ == "__main__":
    main()
