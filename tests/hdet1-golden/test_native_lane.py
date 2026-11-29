#!/usr/bin/env python3
"""Retired codec errors and pre-cutover HDET1 payload/archive compatibility."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

archive_cli, container_cli = map(Path, sys.argv[1:3])
root = Path(__file__).resolve().parents[2]
fixtures = root / "tests/fixtures/hdet1"
model = Path(os.environ.get("HDET1_MODEL", root / "build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf"))


def run(*args, ok=True):
    result = subprocess.run(list(map(str, args)), capture_output=True, text=True,
                            env={**os.environ, "HDET1_THREADS": "1"})
    if ok and result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result


def metadata(path):
    return json.loads(run(container_cli, "metadata", path).stdout)


with tempfile.TemporaryDirectory(prefix="halo-native-lane-") as temp:
    temp = Path(temp)
    original = fixtures / "integer.halo"
    old_meta = metadata(original)
    data = original.read_bytes()
    old_chunk = next(iter(old_meta["chunks"].values()))
    assert old_chunk["codec"] == 13
    start, size = old_chunk["offset"], old_chunk["stored_size"]
    assert data[start:start + size] == (fixtures / "payload.hln6").read_bytes()

    for codec, name in [(4, "llm-ac"), (11, "llm-ac-hrr")]:
        target = temp / f"encode-{codec}.halo"
        result = run(archive_cli, "pack", fixtures / "input.txt", target,
                     "--codec", name, "--model", temp / "absent.gguf", ok=False)
        assert result.returncode and f"codec {codec} ({name})" in result.stderr
        assert "retired float llama lane" in result.stderr
        assert not target.exists()
        # A structurally valid archive with a retired codec id must identify
        # that codec before trying to open the absent historical model.
        altered = json.loads(json.dumps(old_meta))
        chunk = next(iter(altered["chunks"].values()))
        chunk["codec"], chunk["codec_name"] = codec, name
        altered["model"]["llm"]["model_path"] = str(temp / "absent.gguf")
        offset = old_meta["_metadata_offset"]
        altered.pop("_metadata_offset", None)
        raw = json.dumps(altered, separators=(",", ":")).encode()
        target = temp / f"decode-{codec}.halo"
        target.write_bytes(data[:offset] + raw + struct.pack(">Q", len(raw)) + b"HALOFOOT")
        result = run(archive_cli, "unpack", target, temp / f"out-{codec}", ok=False)
        assert result.returncode and f"codec {codec} ({name})" in result.stderr, result.stderr
        assert "retired float llama lane" in result.stderr
    print("PASS reserved codec 4/11 encode/decode errors")
    result = run(archive_cli, "unpack", fixtures / "retired-hln4.halo",
                 temp / "historical-out", ok=False)
    assert result.returncode and "codec 11 (llm-ac-hrr)" in result.stderr, result.stderr
    assert "retired float llama lane" in result.stderr
    print("PASS preserved historical HLN4 archive identifies its retired codec")

    if not model.is_file():
        print(f"SKIP model-backed HDET1 fixture checks: missing {model}")
        sys.exit(77)
    assert hashlib.sha256(model.read_bytes()).hexdigest() == "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"
    # Override the fixture's machine-local model path without changing payload.
    portable = json.loads(json.dumps(old_meta))
    portable.pop("_metadata_offset", None)
    portable["model"]["llm"]["model_path"] = str(model.resolve())
    raw = json.dumps(portable, separators=(",", ":")).encode()
    target = temp / "portable.halo"
    target.write_bytes(data[:old_meta["_metadata_offset"]] + raw + struct.pack(">Q", len(raw)) + b"HALOFOOT")
    run(archive_cli, "verify", target)
    run(archive_cli, "unpack", target, temp / "restored")
    assert (temp / "restored/input.txt").read_bytes() == (fixtures / "input.txt").read_bytes()
    for codec in ("llm-ac-det", "auto"):
        target = temp / f"new-{codec}.halo"
        run(archive_cli, "pack", fixtures / "input.txt", target, "--codec", codec,
            "--model", model.resolve(), "--llm-block", "1024", "--no-index",
            "--no-context", "--parity", "off")
        meta = metadata(target)
        chunk = next(iter(meta["chunks"].values()))
        assert chunk["codec"] == 13
        assert meta["model"]["llm"]["backend"] == "standalone-hdet1-level1"
        stream = target.read_bytes()[chunk["offset"]:chunk["offset"] + chunk["stored_size"]]
        assert stream == (fixtures / "payload.hln6").read_bytes()
    print("PASS old archive verify/unpack and byte-identical explicit/auto HLN6 payloads")
