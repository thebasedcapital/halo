#!/usr/bin/env python3
"""Compare a preserved baseline and current CLI on deterministic containers.

Usage: benchmark_containers.py BASELINE CLI PROBE B3_DIR B4_DIR OUTPUT_DIR
Python's standard-library codecs are fixture generators, never runtime HALO deps.
"""
import base64
import gzip
import hashlib
import importlib.util
import io
import json
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from xml.sax.saxutils import escape


def tar_bytes(root):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            data = path.read_bytes()
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


def zip_bytes(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files):
            info = zipfile.ZipInfo(name, (2020, 1, 2, 3, 4, 6))
            info.compress_type = zipfile.ZIP_DEFLATED
            info._compresslevel = 9
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return out.getvalue()


def run(args):
    start = time.monotonic()
    result = subprocess.run([str(a) for a in args], capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args}: {result.stdout.decode(errors='replace')}{result.stderr.decode(errors='replace')}")
    return time.monotonic() - start, result.stdout


def check_mcp(cli, archive, files):
    path = pathlib.Path(__file__).resolve().parents[1] / "mcp" / "test_mcp.py"
    spec = importlib.util.spec_from_file_location("halo_mcp_test_helpers", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    helpers.REPLY_TIMEOUT_S = 600.0
    server = helpers.McpServer(str(cli), archive)
    try:
        helpers.initialize(server)
        for name, data in files.items():
            decoded = bytearray()
            while len(decoded) < len(data):
                result = server.call("read_file", {"path": name, "encoding": "base64",
                    "byte_offset": len(decoded), "byte_length": min(65536, len(data) - len(decoded))})
                if result.get("isError"):
                    raise AssertionError(f"MCP read failed: {result}")
                part = base64.b64decode(result["content"][1]["text"])
                if not part:
                    raise AssertionError("MCP read made no progress")
                decoded.extend(part)
            if bytes(decoded) != data:
                raise AssertionError(f"MCP bytes differ: {name}")
        server.finish()
    finally:
        server.kill()


def measure_cases(baseline, cli, probe, cases, out, phase, query_reads=True):
    out.mkdir(parents=True, exist_ok=True)
    saved = {}
    if phase == "after":
        saved = {row["case"]: row for row in json.loads((out / "measurements.json").read_text())}
    report = list(saved.values())
    for name, files in cases.items():
        source = out / name / "source"
        source.mkdir(parents=True, exist_ok=True)
        for filename, data in files.items():
            (source / filename).write_bytes(data)
        row = saved.get(name, {"case": name, "input_bytes": sum(map(len, files.values()))})
        if name not in saved:
            report.append(row)
        if phase != "before":
            row["streams"] = {"parameter": 0, "structural": 0, "opaque": 0}
            for filename in files:
                _, stats = run([probe, source / filename, "stats"])
                for item in stats.decode().split():
                    key, value = item.split("=")
                    row["streams"][key] += int(value)
        executables = [("before", baseline), ("after", cli)]
        for label, executable in executables:
            if phase != "both" and phase != label:
                continue
            archive = out / name / (label + ".halo")
            unpacked = out / name / (label + "-unpacked")
            if unpacked.exists():
                shutil.rmtree(unpacked)
            pack_seconds, _ = run([executable, "pack", source, archive, "--no-index", "--no-context", "--parity", "off"])
            unpack_seconds, _ = run([executable, "unpack", archive, unpacked])
            run(["diff", "-r", source, unpacked])
            _, verified = run([executable, "verify", archive])
            if not json.loads(verified).get("ok"):
                raise AssertionError(f"{name}/{label}: verify not ok: {verified!r}")
            if query_reads:
                for filename, data in files.items():
                    _, cat = run([executable, "cat", archive, filename])
                    if hashlib.sha256(cat).digest() != hashlib.sha256(data).digest():
                        raise AssertionError(f"{name}/{filename}: cat differs")
            row[label] = {"archive_bytes": archive.stat().st_size, "pack_seconds": round(pack_seconds, 3), "unpack_seconds": round(unpack_seconds, 3), "verify": verified.decode().strip()}
            if label == "after" and query_reads:
                check_mcp(executable, archive, files)
                row[label]["mcp_byte_exact"] = True
        (out / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)


def main():
    baseline, cli, probe, b3, b4, out = [pathlib.Path(p).resolve() for p in sys.argv[1:7]]
    phase = sys.argv[7] if len(sys.argv) > 7 else "both"
    out.mkdir(parents=True, exist_ok=True)
    b4files = [(p.relative_to(b4).as_posix(), p.read_bytes()) for p in sorted(b4.rglob("*")) if p.is_file()]
    text = escape(b"\n".join(data for _, data in b4files[:12]).decode("utf-8", errors="replace"))
    word = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>' + text + '</w:t></w:r></w:p></w:body></w:document>').encode()
    docx = zip_bytes([
        ("[Content_Types].xml", b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'),
        ("_rels/.rels", b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'),
        ("word/document.xml", word),
    ])
    jar = zip_bytes([("META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\r\nCreated-By: HALO deterministic fixture\r\n\r\n")] + [("docs/" + name, data) for name, data in b4files[:20]])
    tgz4 = gzip.compress(tar_bytes(b4), compresslevel=9, mtime=0)
    zipped = zip_bytes(b4files)
    cases = {
        "b4-tgz": {"docs.tar.gz": tgz4},
        "b4-zip": {"docs.zip": zipped},
        "b3-tgz": {"versions.tar.gz": gzip.compress(tar_bytes(b3), compresslevel=9, mtime=0)},
        "docx": {"document.docx": docx},
        "jar": {"documentation.jar": jar},
        "mixed": {"docs.tar.gz": tgz4, "docs.zip": zipped, "plain.txt": b4files[0][1], "document.docx": docx, "documentation.jar": jar},
    }
    if len(sys.argv) > 8:
        cases = {name: cases[name] for name in sys.argv[8:]}
    measure_cases(baseline, cli, probe, cases, out, phase)


if __name__ == "__main__":
    main()
