#!/usr/bin/env python3
"""Generate fixture data with external encoders; HALO never links or executes them."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile
import zlib


ENCODERS = ("gzip-1", "gzip-6", "gzip-9", "infozip-9", "7zip-9", "pigz-9", "pigz-11", "zopfli")


def encode(name, source, directory):
    if name.startswith("gzip-"):
        command = ["gzip", "-n", "-c", "-" + name.split("-")[1], str(source)]
    elif name.startswith("pigz-"):
        command = ["pigz", "-n", "-p", "1", "-" + name.split("-")[1], "-c", str(source)]
    elif name == "zopfli":
        command = ["zopfli", "--gzip", "-c", str(source)]
    else:
        archive = directory / (name + ".zip")
        if archive.exists():
            archive.unlink()
        if name == "infozip-9":
            command = ["zip", "-q", "-9", "-j", str(archive), str(source)]
        else:
            command = ["7z", "a", "-tzip", "-mx=9", "-mm=Deflate", "-mmt=1", str(archive), str(source)]
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        wire = archive.read_bytes()
        with zipfile.ZipFile(io.BytesIO(wire)) as reader:
            member = next(info for info in reader.infolist() if not info.is_dir())
            assert member.compress_type == zipfile.ZIP_DEFLATED
            assert reader.read(member) == source.read_bytes()
            name_size, extra_size = struct.unpack_from("<HH", wire, member.header_offset + 26)
            start = member.header_offset + 30 + name_size + extra_size
            return wire[start:start + member.compress_size], command
    wire = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    assert wire[:3] == b"\x1f\x8b\x08" and wire[3] == 0
    assert gzip.decompress(wire) == source.read_bytes()
    return wire[10:-8], command


def probe(runner, path, compressed):
    completed = subprocess.run([str(runner), "--probe", str(path)], text=True, capture_output=True)
    if completed.returncode:
        return {"path": "nullopt", "compressed": len(compressed), "exact": False,
                "error": completed.stderr.strip()}
    fields = dict(item.split("=", 1) for item in completed.stdout.strip().split()[1:])
    return {"path": fields["mode"], "predictor": fields["predictor"], "raw": int(fields["raw"]), "compressed": int(fields["compressed"]),
            "recipe": int(fields["recipe"]), "recipe_overhead_pct": 100 * int(fields["recipe"]) / int(fields["compressed"]),
            "analyze_MBps": float(fields["analyze_MBps"]), "reconstruct_MBps": float(fields["reconstruct_MBps"]),
            "exact": fields["exact"] == "1"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--reuse", action="store_true", help="re-probe existing streams without regenerating slow encoders")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    fixtures = Path(__file__).resolve().parent
    raw = args.tar.read_bytes()
    cases = {"b4-tar": raw, "b4-prefix-1MB": raw[:1000000], "fixture-16KiB": raw[:16384],
             "fixture-gnu-blocks": raw[2000000:2131072]}
    raw_files = {"fixture-16KiB": "b4-prefix.raw", "fixture-gnu-blocks": "b4-gnu-blocks.raw"}
    results = []
    previous = json.loads((fixtures / "manifest.json").read_text()) if args.reuse else {"encoders": []}
    previous_commands = {entry["file"]: entry["command"] for entry in previous["encoders"]}
    manifest = {"input": "deterministic B4 USTAR: 16384-byte prefix and 131072-byte slice at offset 2000000",
                "inputs": {}, "encoders": []}
    for case, filename in raw_files.items():
        (fixtures / filename).write_bytes(cases[case])
        manifest["inputs"][filename] = {"raw_bytes": len(cases[case]), "sha256": hashlib.sha256(cases[case]).hexdigest()}
    for case, payload in cases.items():
        directory = args.work / case
        directory.mkdir(exist_ok=True)
        source = directory / "input.raw"
        source.write_bytes(payload)
        for name in (ENCODERS[:3] if case == "fixture-gnu-blocks" else ENCODERS):
            filename = ("gnu-blocks-" if case == "fixture-gnu-blocks" else "") + name + ".deflate"
            destination = fixtures / filename if case in raw_files else directory / filename
            if args.reuse and destination.exists():
                compressed = destination.read_bytes()
                command = previous_commands[destination.name] if case in raw_files else []
            else:
                compressed, command = encode(name, source, directory)
                destination.write_bytes(compressed)
            assert zlib.decompress(compressed, -15) == payload
            result = {"input": case, "encoder": name, **probe(args.runner, destination, compressed)}
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
            if case in raw_files:
                entry = {"name": name, "file": destination.name, "raw_file": raw_files[case],
                         "compressed_bytes": len(compressed),
                         "command": [part if part not in (str(source), str(directory / (name + ".zip"))) else "<fixture-path>" for part in command],
                         "sha256": hashlib.sha256(compressed).hexdigest()}
                if case == "fixture-gnu-blocks":
                    entry["gnu_level"] = int(name.split("-")[1])
                manifest["encoders"].append(entry)
            (args.work / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (fixtures / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
