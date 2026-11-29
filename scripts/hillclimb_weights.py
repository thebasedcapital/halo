#!/usr/bin/env python3
"""Fresh complete weight archives versus the installed classical matrix.

Examples (run from any directory):
  python3 scripts/hillclimb_weights.py
  python3 scripts/hillclimb_weights.py --lane gguf --input q8
  python3 scripts/hillclimb_weights.py --lane lora --input whisper-tiny-LoRA-1110
  python3 scripts/hillclimb_weights.py --input q4 --layout both

Default: two pinned small GGUFs and all eight pinned LoRAs, individually.
File layout compares a complete .halo with compressed original-file streams and
single-member 7z/zip/rar archives. Directory layout packs an isolated directory
containing that same file; stream compressors receive a canonical tar containing
exactly the same relative member. All measured sizes include their actual wrapper
and footer bytes. Results from different layouts are never pooled. This is not
large-GGUF, optimizer-state, or the historical full B7 dataset reproduction.
Exit 1: correctness/command failure or HALO larger than any verified baseline;
exit 2: missing inputs/native executable or no verifiable classical baseline;
exit 0: all selected cases complete, exact, and no larger than the installed matrix.
Missing optional classical tools are recorded as unavailable, never as passes.
No downloads, builds, stale wrappers, or changes to pinned source assets.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build/autoresearch-native/halo_archive_cli"
MANIFEST = ROOT / "benchmarks/real-safetensors-lora-container.json"
TIMEOUT = 1800
PACK_FLAGS = ["--no-index", "--no-context", "--parity", "off", "--no-solid"]
METHODS = {
    "zstd19": (["zstd"], ".zst", ["-19", "-T1", "-q", "-c"], ["-d", "-q", "-c"]),
    "xzT1-9e": (["xz"], ".xz", ["-T1", "-9e", "-c"], ["-d", "-c"]),
    "gzip9": (["gzip"], ".gz", ["-9", "-n", "-c"], ["-d", "-c"]),
    "bzip2-9": (["bzip2"], ".bz2", ["-9", "-c"], ["-d", "-c"]),
    "7zmx9": (["7z", "7zz", "7za"], ".7z", None, None),
    "zip9": (["zip"], ".zip", None, None),
    "rar-m5": (["rar"], ".rar", None, None),
}


class Unavailable(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def same_bytes(left, right):
    if left.stat().st_size != right.stat().st_size:
        raise RuntimeError(f"size mismatch: {left} != {right}")
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            block = a.read(1024 * 1024)
            if block != b.read(1024 * 1024):
                raise RuntimeError(f"byte mismatch: {left} != {right}")
            if not block:
                return


def exact_tree(source, restored):
    expected = {p.relative_to(source).as_posix(): p for p in source.rglob("*")}
    actual = {p.relative_to(restored).as_posix(): p for p in restored.rglob("*")}
    if expected.keys() != actual.keys():
        raise RuntimeError(f"tree mismatch: missing={sorted(expected.keys() - actual.keys())}, "
                           f"extra={sorted(actual.keys() - expected.keys())}")
    for name, original in expected.items():
        output = actual[name]
        if original.is_symlink() or output.is_symlink():
            raise RuntimeError(f"unexpected symlink: {name}")
        if original.is_file() != output.is_file() or original.is_dir() != output.is_dir():
            raise RuntimeError(f"entry type mismatch: {name}")
        if original.is_file():
            same_bytes(original, output)
    return {"exact": True, "relative_paths": sorted(expected),
            "scope": "relative path/type and direct file bytes; not POSIX metadata"}


def source_identities():
    paths = [ROOT / "CMakeLists.txt", Path(__file__).resolve()]
    paths += sorted(p for p in (ROOT / "native").rglob("*")
                    if p.is_file() and p.suffix in (".cpp", ".hpp", ".h", ".c"))
    return [identity(p) for p in paths]


class Evidence:
    def __init__(self, args):
        global CLI
        base = ROOT / "build/hillclimb-weights"
        base.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(
            prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"), dir=base))
        (self.path / "commands").mkdir()
        (self.path / "tmp").mkdir()
        frozen = self.path / "bin"
        frozen.mkdir()
        if CLI.is_file():
            shutil.copy2(CLI, frozen / CLI.name)
            CLI = frozen / CLI.name
        self.data = {
            "schema": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": "fresh-pinned-individual-weight-classical-matrix",
            "arguments": vars(args), "timeout_per_command_seconds": TIMEOUT,
            "size_objective": "whole HALO archive <= every exact installed classical result",
            "tie_policy": "ties pass non-loss objective; ties are not strict wins",
            "pack_flags": PACK_FLAGS, "commands": [], "cases": [], "tools": {},
            "sources": source_identities(), "host": {"platform": sys.platform,
                "python": sys.version, "uname": list(os.uname())},
            "coverage": "selected small Q4/Q8 GGUF and/or real LoRA inputs only; no full B7 claim",
            "wrapper_policy": {
                "file": "raw file to stream compressors; single-member archives to 7z/zip/rar",
                "directory": "same relative member in canonical tar for stream compressors; "
                             "native archive member for 7z/zip/rar; source directory for HALO",
                "accounting": "entire on-disk archives, not codec payloads; no wrapper subtraction",
                "metadata": "byte/path/type exactness only; no POSIX-metadata claim"},
        }
        self.data["binary_snapshot_is_authoritative"] = True
        self.data["source_snapshots"] = []
        for source in self.data["sources"]:
            original = Path(source["path"])
            destination = self.path / "source" / original.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)
            self.data["source_snapshots"].append(identity(destination))
        search_path = str(ROOT / "build/autoresearch-tools/bin") + os.pathsep + os.environ.get("PATH", "")
        for name, (candidates, _, _, _) in METHODS.items():
            found = (shutil.which(candidate, path=search_path) for candidate in candidates)
            executable = next((path for path in found if path), None)
            self.data["tools"][name] = ({"status": "available", **identity(Path(executable).resolve())}
                                         if executable else {"status": "unavailable",
                                             "reason": "not installed: " + "/".join(candidates)})
        self.save()

    def save(self):
        (self.path / "results.json").write_text(json.dumps(self.data, indent=2) + "\n")
        with (self.path / "rows.jsonl").open("w") as stream:
            for case in self.data["cases"]:
                for row in case.get("rows", []):
                    stream.write(json.dumps({"input": case["input"], "layout": case["layout"],
                                             **row}) + "\n")

    def command(self, name, argv, cwd=ROOT, stdin=None, stdout=None, required=True):
        prefix = self.path / "commands" / f"{len(self.data['commands']):04d}-{name}"
        outpath = stdout or prefix.with_suffix(".stdout")
        errpath = prefix.with_suffix(".stderr")
        record = {"name": name, "argv": [str(x) for x in argv], "cwd": str(cwd),
                  "stdin": str(stdin) if stdin else None, "stdout": str(outpath),
                  "stderr": str(errpath), "timeout_seconds": TIMEOUT}
        self.data["commands"].append(record)
        self.save()
        start = time.perf_counter()
        with ExitStack() as stack:
            incoming = stack.enter_context(stdin.open("rb")) if stdin else subprocess.DEVNULL
            outgoing = stack.enter_context(outpath.open("wb"))
            errors = stack.enter_context(errpath.open("wb"))
            # Kill the entire process group on timeout, not just an archiver parent.
            process = subprocess.Popen(record["argv"], cwd=cwd, stdin=incoming,
                                       stdout=outgoing, stderr=errors, start_new_session=True,
                                       env=dict(os.environ, LC_ALL="C", TZ="UTC",
                                                TMPDIR=str(self.path / "tmp")))
            try:
                record["returncode"] = process.wait(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                record.update(timed_out=True, returncode=process.returncode)
            finally:
                record["seconds"] = time.perf_counter() - start
                self.save()
        if required and (record.get("timed_out") or record["returncode"] != 0):
            raise RuntimeError(f"{name}: timeout/exit {record['returncode']}; see {errpath}")
        return record

    def measure(self, case, method, function):
        row = {"method": method, "status": "running"}
        case["rows"].append(row)
        self.save()
        try:
            function(row)
            row["status"] = "pass"
        except Unavailable as error:
            row.update(status="unavailable", reason=str(error))
        except Exception as error:
            row.update(status="fail", error=f"{type(error).__name__}: {error}")
        self.save()
        return row


def inputs(args):
    manifest = json.loads(MANIFEST.read_text())
    models = manifest["models"]
    filenames = [Path(model["path"]).name for model in models]
    if len(models) != 8 or len(set(filenames)) != 8 or len({m["sha256"] for m in models}) != 8:
        raise RuntimeError("LoRA manifest must contain eight distinct pinned adapters")
    result = [
        {"id": "q8", "lane": "gguf", "codec": "gguf-weight",
         "path": str(ROOT / "build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf"),
         "sha256": "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"},
        {"id": "q4", "lane": "gguf", "codec": "gguf-weight",
         "path": str(ROOT / "build/pin-smoke/model.gguf"), "raw_bytes": 105454432,
         "sha256": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"},
    ]
    result += [{"id": m["name"], "lane": "lora", "codec": "safetensors-weight",
                "path": str(ROOT / "benchmarks/corpora/real-safetensors-lora" / Path(m["path"]).name),
                "sha256": m["sha256"], "raw_bytes": m["raw_bytes"],
                "source_url": m.get("source"), "download_url": m.get("download")}
               for m in models]
    eligible = [item for item in result if args.lane == "all" or item["lane"] == args.lane]
    if args.input:
        matches = set()
        chosen = []
        for item in eligible:
            aliases = {item["id"], Path(item["path"]).name, item["path"]}
            selected = aliases.intersection(args.input)
            if selected:
                matches.update(selected)
                chosen.append(item)
        unknown = set(args.input) - matches
        if unknown:
            raise RuntimeError("unknown input(s) in selected lane: " + ", ".join(sorted(unknown)))
        return chosen
    return eligible


def canonical_tar(snapshot, target):
    # Record only the relative file member, not an extra containing-directory root.
    with tarfile.open(target, "w", format=tarfile.USTAR_FORMAT) as archive:
        for path in sorted(snapshot.iterdir()):
            info = tarfile.TarInfo(path.name)
            info.size, info.mode, info.uid, info.gid, info.mtime = path.stat().st_size, 0o644, 0, 0, 0
            with path.open("rb") as stream:
                archive.addfile(info, stream)


def halo(evidence, case, row, snapshot, source, work, codec):
    if not CLI.is_file() or not os.access(CLI, os.X_OK):
        raise Unavailable(f"missing executable: {CLI}")
    archive = work / "weight.halo"
    packed = evidence.command("halo-pack", [CLI, "pack", source, archive, *PACK_FLAGS, "--codec", codec])
    row.update(archive=identity(archive), bytes=archive.stat().st_size, encode_seconds=packed["seconds"],
               scope="complete .halo including manifest/header/footer; no index/context/parity/solid")
    verified = evidence.command("halo-verify", [CLI, "verify", archive])
    receipt = json.loads(Path(verified["stdout"]).read_text())
    if receipt.get("ok") is not True:
        raise RuntimeError(f"native verify did not report ok=true: {receipt}")
    row["verify_receipt"] = receipt
    restored = work / "halo-restored"
    unpacked = evidence.command("halo-unpack", [CLI, "unpack", archive, restored])
    row.update(verify_seconds=verified["seconds"], decode_seconds=unpacked["seconds"],
               comparison=exact_tree(snapshot, restored))


def classical(evidence, row, method, snapshot, file, stream_input, work, layout):
    tool = evidence.data["tools"][method]
    if tool["status"] == "unavailable":
        raise Unavailable(tool["reason"])
    executable = tool["path"]
    _, suffix, compress, decompress = METHODS[method]
    archive = work / ("weight" + (".tar" if layout == "directory" and compress else "") + suffix)
    if compress:
        packed = evidence.command(method + "-encode", [executable, *compress, stream_input],
                                  stdout=archive)
    elif method == "7zmx9":
        packed = evidence.command(method + "-encode",
            [executable, "a", "-t7z", "-mx=9", "-ms=on", "-mmt=1", "-y", archive, file.name], cwd=snapshot)
    elif method == "zip9":
        packed = evidence.command(method + "-encode",
            [executable, "-9", "-X", "-q", archive, file.name], cwd=snapshot)
    else:
        packed = evidence.command(method + "-encode",
            [executable, "a", "-m5", "-mt1", "-idq", "-y", archive, file.name], cwd=snapshot)
    row.update(archive=identity(archive), bytes=archive.stat().st_size, encode_seconds=packed["seconds"],
               scope=("canonical tar + compressed stream, all wrapper bytes included" if layout == "directory" and compress
                      else "compressed original-file stream, complete stream header/footer" if compress
                      else "single-member native archive, all wrapper bytes included"))
    if compress:
        restored = work / "decoded-stream"
        decoded = evidence.command(method + "-decode", [executable, *decompress], stdin=archive, stdout=restored)
        same_bytes(stream_input, restored)
        row.update(decode_seconds=decoded["seconds"], comparison={"exact": True,
                   "scope": "direct bytes of original file" if layout == "file" else "direct bytes of canonical tar"})
        if layout == "directory":
            # Verify the tar membership and actual member bytes too; do not trust tar size alone.
            with tarfile.open(restored, "r:") as tar:
                members = tar.getmembers()
                if len(members) != 1 or members[0].name != file.name or not members[0].isfile():
                    raise RuntimeError("canonical tar member mismatch")
                with tar.extractfile(members[0]) as member, file.open("rb") as expected:
                    while True:
                        block = expected.read(1024 * 1024)
                        if block != member.read(1024 * 1024):
                            raise RuntimeError("tar member byte mismatch")
                        if not block:
                            break
            row["comparison"]["relative_paths"] = [file.name]
    elif method == "zip9":
        # stdlib ZipFile checks CRC while streaming; exact_tree also checks bytes.
        start = time.perf_counter()
        restored = work / "restored"
        restored.mkdir()
        with zipfile.ZipFile(archive) as zip_archive:
            if zip_archive.namelist() != [file.name]:
                raise RuntimeError("zip member mismatch")
            with zip_archive.open(file.name) as incoming, (restored / file.name).open("wb") as output:
                shutil.copyfileobj(incoming, output, 1024 * 1024)
        row.update(decode_seconds=time.perf_counter() - start,
                   decoder="Python standard-library ZipFile (CRC + full direct byte comparison)",
                   comparison=exact_tree(snapshot, restored))
    else:
        restored = work / "restored"
        restored.mkdir()
        argv = ([executable, "x", "-y", f"-o{restored}", archive] if method == "7zmx9"
                else [executable, "x", "-idq", "-y", archive, str(restored) + os.sep])
        decoded = evidence.command(method + "-decode", argv)
        row.update(decode_seconds=decoded["seconds"], comparison=exact_tree(snapshot, restored))


def run_case(evidence, item, layout, index):
    case = {"input": item["id"], "lane": item["lane"], "layout": layout,
            "pin": item, "status": "running", "rows": []}
    evidence.data["cases"].append(case)
    evidence.save()
    try:
        original = Path(item["path"])
        if not original.is_file():
            raise Unavailable(f"missing pinned input: {original}")
        case["observed_input"] = identity(original)
        if original.is_symlink() or case["observed_input"]["sha256"] != item["sha256"]:
            raise RuntimeError("input identity mismatch (or unsupported symlink); refusing substitution")
        if "raw_bytes" in item and case["observed_input"]["bytes"] != item["raw_bytes"]:
            raise RuntimeError("input byte-size pin mismatch")
        work = evidence.path / f"case-{index:02d}-{layout}"
        snapshot = work / "input"
        snapshot.mkdir(parents=True)
        file = snapshot / original.name
        shutil.copyfile(original, file)
        if sha256(file) != item["sha256"]:
            raise RuntimeError("snapshot identity mismatch; input changed during copy")
        case["snapshot"] = identity(file)
        stream_input = file
        if layout == "directory":
            stream_input = work / "input.tar"
            canonical_tar(snapshot, stream_input)
            case["tar_input"] = identity(stream_input)
        source = file if layout == "file" else snapshot
        halo_work = work / "halo"
        halo_work.mkdir()
        halo_row = evidence.measure(case, "halo", lambda row:
            halo(evidence, case, row, snapshot, source, halo_work, item["codec"]))
        for method in METHODS:
            method_work = work / method
            method_work.mkdir()
            evidence.measure(case, method, lambda row, method=method, method_work=method_work:
                classical(evidence, row, method, snapshot, file, stream_input, method_work, layout))
        baselines = [row for row in case["rows"] if row["method"] != "halo" and row["status"] == "pass"]
        if baselines and halo_row["status"] == "pass":
            best = min(baselines, key=lambda row: row["bytes"])
            delta = best["bytes"] - halo_row["bytes"]
            case["comparison"] = {"best_classical_method": best["method"], "best_classical_bytes": best["bytes"],
                                  "halo_bytes": halo_row["bytes"], "classical_minus_halo_bytes": delta,
                                  "strict_win": delta > 0, "tie": delta == 0, "loses": delta < 0}
            for row in baselines:
                row["classical_minus_halo_bytes"] = row["bytes"] - halo_row["bytes"]
        if any(row["status"] == "fail" for row in case["rows"]):
            case["status"] = "fail"
        elif case.get("comparison", {}).get("loses"):
            case.update(status="fail", error="complete HALO archive loses to a verified installed baseline")
        elif halo_row["status"] == "unavailable" or not baselines:
            case.update(status="unavailable", reason="native executable or all classical baselines unavailable")
        else:
            case["status"] = "pass"
    except Unavailable as error:
        case.update(status="unavailable", reason=str(error))
    except Exception as error:
        case.update(status="fail", error=f"{type(error).__name__}: {error}")
    evidence.save()
    print(f"{item['id']} [{layout}]: {case['status']} {json.dumps(case.get('comparison', {}))}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane", choices=("all", "gguf", "lora"), default="all")
    parser.add_argument("--input", action="append", help="repeatable exact id, filename, or pinned absolute path; q4/q8 for GGUF")
    parser.add_argument("--layout", choices=("file", "directory", "both"), default="file",
                        help="directory uses matched tar-stream baselines; default file never adds tar overhead")
    args = parser.parse_args()
    evidence = Evidence(args)
    print(f"Evidence: {evidence.path}", flush=True)
    try:
        evidence.data["manifest"] = identity(MANIFEST)
        evidence.data["native_binary"] = identity(CLI) if CLI.is_file() else {"path": str(CLI), "status": "unavailable"}
        # Capture versions, but nonzero informational invocations are not measurements.
        for method, tool in evidence.data["tools"].items():
            if tool["status"] == "available":
                flags = [] if method in ("7zmx9", "rar-m5") else ["--version"]
                evidence.command(method + "-version", [tool["path"], *flags], required=False)
        selected = inputs(args)
        evidence.data["selected_inputs"] = selected
        layouts = ("file", "directory") if args.layout == "both" else (args.layout,)
        for index, (item, layout) in enumerate((item, layout) for item in selected for layout in layouts):
            run_case(evidence, item, layout, index)
        # Measurements use the immutable executable copy, not whatever a
        # concurrent research direction later builds in the working tree.
        evidence.data["worktree_changed_during_run"] = source_identities() != evidence.data["sources"]
        if CLI.is_file() and identity(CLI) != evidence.data["native_binary"]:
            raise RuntimeError("native executable changed during matrix")
        if identity(MANIFEST) != evidence.data["manifest"]:
            raise RuntimeError("LoRA pin manifest changed during matrix")
        for tool in evidence.data["tools"].values():
            if tool["status"] == "available" and identity(Path(tool["path"])) != {k: tool[k] for k in ("path", "bytes", "sha256")}:
                raise RuntimeError("classical executable changed during matrix")
        statuses = [case["status"] for case in evidence.data["cases"]]
        exit_code = 1 if "fail" in statuses else 2 if "unavailable" in statuses or not statuses else 0
        evidence.data.update(status="fail" if exit_code == 1 else "unavailable" if exit_code == 2 else "pass",
                             exit_code=exit_code, failed_cases=statuses.count("fail"),
                             unavailable_cases=statuses.count("unavailable"), passed_cases=statuses.count("pass"))
    except Exception as error:
        exit_code = 1
        evidence.data.update(status="fail", exit_code=exit_code, error=f"{type(error).__name__}: {error}")
    finally:
        evidence.data["finished_utc"] = datetime.now(timezone.utc).isoformat()
        evidence.save()
    print(f"{evidence.data['status']}: {evidence.path / 'results.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
