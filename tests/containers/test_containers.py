#!/usr/bin/env python3
"""Native lane conformance; Python codecs generate independent input vectors only."""
import gzip
import io
import pathlib
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib


def main():
    probe = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="halo-containers-") as directory:
        root = pathlib.Path(directory)
        content = (b"<document><paragraph>Exact compressed containers preserve every byte.</paragraph></document>\n" * 100)
        fixtures = {}
        fixtures["zlib"] = (zlib.compress(content, 9) + b"trailing zlib bytes", "factor")
        first = gzip.compress(content, compresslevel=9, mtime=0)
        second = gzip.compress(content[::-1], compresslevel=6, mtime=123)
        fixtures["gzip"] = (first + b"trailing gzip bytes", "codec")
        fixtures["multimember"] = (first + second + b"trailing bytes", "factor")
        encoder = zlib.compressobj(level=9, wbits=-15)
        stream = encoder.compress(content[:4000]) + encoder.flush(zlib.Z_SYNC_FLUSH)
        stream += encoder.compress(content[4000:]) + encoder.flush()
        fixtures["structural"] = (first[:10] + stream + struct.pack("<II", zlib.crc32(content), len(content)), "structural")
        invalid_crc = bytearray(first)
        invalid_crc[-8] ^= 1
        fixtures["opaque-member"] = (bytes(invalid_crc) + second, "factor")
        # Optional FEXTRA, FNAME, FCOMMENT, FHCRC are preserved verbatim.
        header = b"\x1f\x8b\x08\x1e" + first[4:10] + b"\x04\x00abcdname\x00comment\x00"
        header += struct.pack("<H", zlib.crc32(header) & 65535)
        fixtures["gzip-options"] = (header + first[10:], "factor")
        fixtures["truncated"] = (first[:12], "opaque")
        fixtures["bad-crc"] = (bytes(invalid_crc), "opaque")
        fixtures["random"] = (bytes(range(256)) * 3, "opaque")
        fixtures["inflation-budget"] = (gzip.compress(b"x" * (64 * 1024 * 1024 + 1), compresslevel=9, mtime=0), "opaque")

        def make_zip(descriptors=False, zip64=False, stored_only=False):
            class Unseekable(io.BytesIO):
                def seekable(self): return False
                def seek(self, *args): raise io.UnsupportedOperation("not seekable")
            out = Unseekable() if descriptors else io.BytesIO()
            with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
                for name, data in [("word/document.xml", content), ("META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\r\n\r\n"), ("binary.dat", bytes(range(256)))]:
                    info = zipfile.ZipInfo(name, (2020, 1, 2, 3, 4, 6))
                    info.compress_type = zipfile.ZIP_STORED if stored_only or name == "binary.dat" else zipfile.ZIP_DEFLATED
                    with archive.open(info, "w", force_zip64=zip64) as target:
                        target.write(data)
                archive.comment = b"zip comment with trailing metadata"
            return out.getvalue()

        fixtures["zip"] = (make_zip(), "codec")
        fixtures["descriptor"] = (make_zip(descriptors=True), "factor")
        fixtures["zip64"] = (make_zip(zip64=True), "factor")
        fixtures["zip64-descriptor"] = (make_zip(descriptors=True, zip64=True), "factor")
        fixtures["sfx"] = (b"MZ\x00self extracting prefix" + make_zip() + b"suffix", "factor")
        fixtures["stored-only"] = (make_zip(stored_only=True), "opaque")
        for name, (data, mode) in fixtures.items():
            path = root / name
            path.write_bytes(data)
            result = subprocess.run([str(probe), str(path), mode], capture_output=True, text=True)
            if result.returncode:
                raise AssertionError(f"{name}: {result.stdout}{result.stderr}")
            print(name, result.stdout.strip())
        print(f"container fixtures passed: {len(fixtures)}")


if __name__ == "__main__":
    main()
