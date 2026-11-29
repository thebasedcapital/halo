#!/usr/bin/env python3
"""Compare the native cutover against archived legacy CLI/probe output."""
import pathlib
import subprocess
import sys
import tempfile

archive_cli, png_probe = sys.argv[1:]
fixtures = pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="halo-zlib-fixtures-") as tmp:
    tmp = pathlib.Path(tmp)
    subprocess.run([archive_cli, "unpack", str(fixtures.parent / "zlib_legacy.halo"), str(tmp / "unpacked")], check=True)
    actual = list((tmp / "unpacked").rglob("test.txt"))
    assert len(actual) == 1 and actual[0].read_bytes() == (fixtures.parent / "test.txt").read_bytes()
    subprocess.run([png_probe, "encode", str(fixtures / "legacy.png"), str(tmp / "frame"), "0", "520"], check=True)
    print("PNG encoded bytes:", (fixtures / "legacy-png.frame").stat().st_size, "->", (tmp / "frame").stat().st_size)
    subprocess.run([png_probe, "decode", str(tmp / "frame"), str(tmp / "new-image")], check=True)
    assert (tmp / "new-image").read_bytes() == (fixtures / "legacy.png").read_bytes()
    subprocess.run([png_probe, "decode", str(fixtures / "legacy-png.frame"), str(tmp / "image")], check=True)
    assert (tmp / "image").read_bytes() == (fixtures / "legacy.png").read_bytes()
print("legacy archive and PNG lane compatibility passed")
