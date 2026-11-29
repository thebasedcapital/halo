#!/usr/bin/env python3
"""Independent DEFLATE vectors; Python zlib is test tooling, never a HALO dependency."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib


def main():
    runner = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="halo-deflate-vectors-") as temporary:
        root = Path(temporary)
        inputs = [
            b"HALO byte-exact native deflate replay: repeated text and numbers 0123456789.\n" * 40,
            random.Random(42).randbytes(2048),
            b"",
            b"\xff",
        ]
        count = 0
        with (root / "matrix.bin").open("wb") as output:
            for level in range(10):
                for window in (9, 12, 15):
                    for memory in (1, 8, 9):
                        for strategy in range(5):
                            for raw in inputs:
                                encoder = zlib.compressobj(level, zlib.DEFLATED, -window, memory, strategy)
                                compressed = encoder.compress(raw) + encoder.flush()
                                output.write(struct.pack("<III", count, len(raw), len(compressed)))
                                output.write(raw)
                                output.write(compressed)
                                count += 1
        subprocess.run([runner, "--vectors", str(root / "matrix.bin")], check=True)

        raw = (b"The HALO native RFC1951 encoder must preserve the exact original stream.\n" * 1024
               + random.Random(7).randbytes(8192))
        probes = {}
        for level in (6, 9):
            encoder = zlib.compressobj(level, zlib.DEFLATED, -15)
            probes[f"python-zlib{level}"] = encoder.compress(raw) + encoder.flush()
        probes["python-gzip9"] = gzip.compress(raw, compresslevel=9, mtime=0)[10:-8]
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
            output.writestr("source.bin", raw)
        wire = archive.getvalue()
        name_size, extra_size = struct.unpack_from("<HH", wire, 26)
        size = struct.unpack_from("<I", wire, 18)[0]
        start = 30 + name_size + extra_size
        probes["python-zip9"] = wire[start:start + size]
        # Valid RFC streams no conventional encoder emits: force replay rather
        # than parameter prediction, including the alternate length-258 code.
        probes["nonzero-empty-fixed"] = bytes.fromhex("03fc")
        probes["nonzero-empty-stored"] = bytes.fromhex("f90000ffff")
        probes["alternate-length258"] = bytes.fromhex("731cf900f0")
        for name, compressed in probes.items():
            path = root / (name + ".deflate")
            path.write_bytes(compressed)
            subprocess.run([runner, "--probe", str(path)], check=True)
        # Independent Python inflater verifies native compressor output too.
        source = root / "source.bin"
        encoded = root / "native.deflate"
        source.write_bytes(raw)
        subprocess.run([runner, "--encode", str(source), str(encoded)], check=True)
        assert zlib.decompress(encoded.read_bytes(), -15) == raw
        print(f"PYTHON_VECTORS count={count} runtime_zlib={zlib.ZLIB_RUNTIME_VERSION} native_decode=exact")
        rng = random.Random(415)
        dictionary_file = root / "dictionary.raw"
        for case in range(40):
            size = (1, 54, 1604, 32768, 40000)[case % 5]
            dictionary = (rng.randbytes(4096) * 10)[:size]
            payload = ((dictionary[-min(size, 512):]
                        + b'{"path":"test/file","original_size":1048576,"codec":18}\n')
                       * (1 + case % 7) + rng.randbytes(case * 3))
            dictionary_file.write_bytes(dictionary)
            source.write_bytes(payload)
            subprocess.run([runner, "--encode", str(source), str(encoded), str(dictionary_file)], check=True)
            encoder = zlib.compressobj(9, zlib.DEFLATED, -15, 8, 0, zdict=dictionary)
            expected = encoder.compress(payload) + encoder.flush()
            assert encoded.read_bytes() == expected, f"dictionary vector {case} is not bit-identical"
        print("DICTIONARY_VECTORS count=40 level=9 bit_exact=40")
        fixtures = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "zlib"
        for raw_name, dictionary_name, compressed_name in (
            ("schema.raw", "schema-dictionary.raw", "schema.zlib"),
            ("legacy.raw", "dictionary.raw", "legacy-dict.zlib"),
        ):
            subprocess.run([runner, "--encode", str(fixtures / raw_name), str(encoded),
                            str(fixtures / dictionary_name)], check=True)
            assert encoded.read_bytes() == (fixtures / compressed_name).read_bytes()[6:-4]
        print("LEGACY_DICTIONARY_FIXTURES count=2 bit_exact=2")
        external = fixtures.parent / "deflate"
        manifest = json.loads((external / "manifest.json").read_text())
        raw_inputs = {}
        for filename, metadata in manifest["inputs"].items():
            payload = (external / filename).read_bytes()
            assert len(payload) == metadata["raw_bytes"]
            assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]
            raw_inputs[filename] = payload
        with (root / "external.bin").open("wb") as output:
            for index, entry in enumerate(manifest["encoders"]):
                payload = raw_inputs[entry["raw_file"]]
                compressed = (external / entry["file"]).read_bytes()
                assert hashlib.sha256(compressed).hexdigest() == entry["sha256"]
                assert zlib.decompress(compressed, -15) == payload
                output.write(struct.pack("<III", index, len(payload), len(compressed)))
                output.write(payload)
                output.write(compressed)
                if "gnu_level" in entry:
                    subprocess.run([runner, "--gnu-fixture", str(external / entry["raw_file"]),
                                    str(external / entry["file"]), str(entry["gnu_level"])], check=True)
        subprocess.run([runner, "--replay-vectors", str(root / "external.bin")], check=True)
        print(f'EXTERNAL_ENCODER_FIXTURES count={len(manifest["encoders"])} exact=all')


if __name__ == "__main__":
    main()
