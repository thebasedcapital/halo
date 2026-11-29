#!/usr/bin/env python3
"""Tooling-only XZ oracle interoperability and optional corpus measurements.

Usage: test_compat.py /path/to/halo_lzma_test [--benchmark]
The real xz executable and Python's lzma are used only as test oracles.
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import random
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("codec", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--payload-dir", type=Path)
    args = parser.parse_args()
    codec = args.codec.resolve()
    root = Path(__file__).resolve().parents[2]
    fixtures = root / "tests/fixtures/lzma"
    report = {"fixtures": 0, "payloads": 0, "generated_streams": 0, "encoder_oracles": 0}
    with tempfile.TemporaryDirectory(prefix="halo-lzma-compat-") as tmp:
        tmp = Path(tmp)
        source, packed, output = tmp / "source", tmp / "packed.xz", tmp / "decoded"

        def run(mode, src, dest):
            proc = subprocess.run([str(codec), mode, str(src), str(dest)], check=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return float(proc.stdout.split("seconds=")[-1])

        def decode_oracle(blob, expected):
            packed.write_bytes(blob)
            run("decode", packed, output)
            assert output.read_bytes() == expected

        expected = (fixtures / "source.bin").read_bytes()
        for fixture in fixtures.glob("*.xz"):
            decode_oracle(fixture.read_bytes(), expected)
            report["fixtures"] += 1
        payload_dirs = [fixtures / "payloads"]
        if args.payload_dir:
            payload_dirs.append(args.payload_dir)
        for directory in payload_dirs:
            for fixture in directory.glob("*.xz"):
                decode_oracle(fixture.read_bytes(), fixture.with_suffix(".raw").read_bytes())
                report["payloads"] += 1

        rng = random.Random(0x585a)
        large = rng.randbytes(720000) + b"repeat-pattern-123" * 160000 + rng.randbytes(140000)
        for options in [["-0"], ["-6"], ["-9e"],
                        ["--lzma2=preset=9e,lc=4,lp=0,pb=0"],
                        ["-6", "--block-size=256KiB"], ["--threads=2", "-6", "--block-size=256KiB"]]:
            blob = subprocess.run(["xz", *options, "-c"], input=large, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, check=True).stdout
            decode_oracle(blob, large)
            report["generated_streams"] += 1
        # Exercise uncompressed->compressed->uncompressed LZMA2 chunks, empty
        # streams and inputs straddling both parser and packed-chunk boundaries.
        for raw in [b"", b"a", expected, large, rng.randbytes(65537), b"a" * 200000]:
            source.write_bytes(raw)
            run("encode", source, packed)
            encoded = packed.read_bytes()
            oracle = subprocess.run(["xz", "-d", "-c"], input=encoded,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
            assert oracle == raw and lzma.decompress(encoded) == raw
            run("decode", packed, output)
            assert output.read_bytes() == raw
            report["encoder_oracles"] += 1

        if args.benchmark:
            report["benchmark"] = {}
            pins = json.loads((root / "benchmarks/corpora/PINNED.json").read_text())["corpora"]
            for name in ["b3_halo_versions_small", "b4_docs_json_corpus"]:
                parent = tmp / name
                parent.mkdir()
                subprocess.run(["tar", "-xJf", str(root / "benchmarks/corpora/gen/assets" / (name + ".tar.xz")),
                                "-C", str(parent)], check=True)
                tree = parent / pins[name]["tree_name"]
                tree.chmod(0o775)
                raw = subprocess.run(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
                                      "-C", str(parent), "-cf", "-", tree.name],
                                     stdout=subprocess.PIPE, check=True).stdout
                assert hashlib.sha256(raw).hexdigest() == pins[name]["canonical_tar_sha256"]
                source.write_bytes(raw)
                native_seconds = run("encode", source, packed)
                native_blob = packed.read_bytes()
                native_decode = run("decode", packed, output)
                assert output.read_bytes() == raw
                start = time.monotonic()
                old = subprocess.run(["xz", "--threads=1", "-9e", "-c"], input=raw,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
                xz_seconds = time.monotonic() - start
                start = time.monotonic()
                result = subprocess.run(["xz", "-d", "-c"], input=old,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
                xz_decode = time.monotonic() - start
                assert result == raw
                assert subprocess.run(["xz", "-d", "-c"], input=native_blob,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout == raw
                report["benchmark"][name] = {
                    "raw_bytes": len(raw), "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "native_bytes": len(native_blob), "xz_9e_bytes": len(old),
                    "native_size_delta_bytes": len(native_blob) - len(old),
                    "native_size_delta_percent": (len(native_blob) / len(old) - 1) * 100,
                    "native_ratio": len(raw) / len(native_blob), "xz_9e_ratio": len(raw) / len(old),
                    "native_encode_seconds": native_seconds, "xz_encode_seconds": xz_seconds,
                    "native_encode_MB_s": len(raw) / native_seconds / 1e6,
                    "xz_encode_MB_s": len(raw) / xz_seconds / 1e6,
                    "native_decode_MB_s": len(raw) / native_decode / 1e6,
                    "xz_decode_MB_s": len(raw) / xz_decode / 1e6,
                    "measurement": "single run; native codec-only steady_clock, xz wall time including process launch; shared machine"
                }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
