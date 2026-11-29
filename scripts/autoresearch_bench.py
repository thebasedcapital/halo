#!/usr/bin/env python3
"""Offline B3/B4 evaluator with a separately reported pinned B5 container corpus.

Build the native binaries first (normally via ./autoresearch.sh). Every invocation
keeps its commands, streams, inputs' manifests, archives and result in build/.
The denominator and input pins are immutable protocol constants, not calibration.
The frozen assets omit their root directory entry. Restore only that root's
original mode (0775) before canonical tar hashing; leave all children unchanged.
B5 uses the same exactness guards, but never changes the frozen B3/B4 score or
timing totals. Its tar.xz -9e and ZIP baselines use Python's standard library.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import lzma
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("HALO_AUTORESEARCH_BUILD", ROOT / "build/autoresearch-native")).resolve()
GENERATOR = ROOT / "benchmarks/corpora/gen/generate_corpus.py"
PINNED = ROOT / "benchmarks/corpora/PINNED.json"
GENERATOR_SHA = "91c5ff384c7e2fb33115f040758a41e42fa1b43727fd0343960f1fedc4aeda5e"
PINNED_SHA = "b6b22b783550231971bfce77546a036641ca4cac64574477fd8400687f5c3a9f"
CORPORA = (
    ("b3_halo_versions_small", "b3", 70240,
     "50ae65bb09b09251bf1701a63f51f84d35d0690b552129be14f5782a6331645e"),
    ("b4_docs_json_corpus", "b4", 13572,
     "f24f34909eab680459b79736f49f0e59f30d9404c3f9eb1ac7e46fb449b28b48"),
)
B5_CORPUS = "b5_compressed_containers"
B5_TREE = "compressed-containers"
B5_CANONICAL_SHA = "a35baada8d78700aa7bda8c9aeef76aa1ebff7ee9570bfc709ebd90aeef3b3ca"
B5_FILES = 11
B5_RAW_BYTES = 4899116
SCORE_FLAGS = ["--no-index", "--no-context", "--parity", "off", "--solid", "--codec", "auto"]
TIMEOUT = 600


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(tree: Path) -> dict:
    """All relative paths, directories (including empty ones), types and bytes."""
    require(tree.is_dir() and not tree.is_symlink(), f"not a real directory: {tree}")
    entries = {".": {"type": "directory"}}
    for path in sorted(tree.rglob("*")):
        relative = path.relative_to(tree).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            entries[relative] = {"type": "directory"}
        elif stat.S_ISREG(mode):
            entries[relative] = {"type": "file", "bytes": path.stat().st_size, "sha256": sha256(path)}
        else:
            raise RuntimeError(f"unsupported input/output path type: {path}")
    return entries


def totals(entries: dict) -> tuple[int, int]:
    files = [entry for entry in entries.values() if entry["type"] == "file"]
    return len(files), sum(entry["bytes"] for entry in files)



def generator_module():
    spec = importlib.util.spec_from_file_location("halo_pinned_corpora", GENERATOR)
    require(spec is not None and spec.loader is not None, "cannot import pinned corpus generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def b5_baselines(tree: Path, directory: Path) -> dict:
    """Comparison artifacts only: these never recalibrate the B3/B4 score."""
    generator = generator_module()
    canonical = generator.canonical_tar(tree)
    require(hashlib.sha256(canonical).hexdigest() == B5_CANONICAL_SHA,
            "B5 Python canonical tar SHA256 mismatch")
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    entries = snapshot(tree)
    files = {name: (tree / name).read_bytes() for name, entry in entries.items()
             if entry["type"] == "file"}
    for name in ("tar.xz -9e", "zip"):
        started = time.perf_counter()
        if name == "tar.xz -9e":
            data = lzma.compress(canonical, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64,
                                 preset=9 | lzma.PRESET_EXTREME)
            require(lzma.decompress(data) == canonical, "B5 XZ baseline roundtrip mismatch")
            filename = "b5.tar.xz"
            settings = "Python lzma, FORMAT_XZ, CHECK_CRC64, preset=9|PRESET_EXTREME"
        else:
            data = generator.fixed_zip(files, 6)
            filename = "b5.zip"
            settings = "Python zipfile, ZIP_DEFLATED, level=6, fixed 1980-01-01 timestamps"
        path = directory / filename
        path.write_bytes(data)
        if name == "zip":
            with zipfile.ZipFile(path) as archive:
                require(archive.testzip() is None, "B5 ZIP baseline CRC mismatch")
                require({name: archive.read(name) for name in archive.namelist()} == files,
                        "B5 ZIP baseline roundtrip mismatch")
        results[name] = {"bytes": len(data), "sha256": sha256(path), "path": str(path),
                         "seconds": time.perf_counter() - started, "settings": settings}
    return results

class Run:
    def __init__(self) -> None:
        parent = ROOT / "build/autoresearch-runs"
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-")
        self.path = Path(tempfile.mkdtemp(prefix=stamp, dir=parent))
        self.result = self.path / "results.json"
        self.data = {
            "schema": 1, "protocol": "halo-b3-b4-exact-v1", "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "score_flags": SCORE_FLAGS, "command_timeout_seconds": TIMEOUT,
            "fixed_denominators": {label: denominator for _, label, denominator, _ in CORPORA},
            "supplemental_corpora": {
                "b5": "reported separately; excluded from frozen B3/B4 archive_ratio_geomean and timing totals",
            },
            "input_root_mode": "0775",
            "input_root_mode_reason": "frozen assets omit the tree-root entry; restore original pinned tar metadata",
            "input_root_mode_restorations": {},
            "commands": [], "corpora": {}, "guards": {},
        }
        self.env = os.environ.copy()
        for key in ("TAR_OPTIONS", "XZ_OPT", "XZ_DEFAULTS", "POSIXLY_CORRECT"):
            self.env.pop(key, None)
        self.env.update({"LC_ALL": "C", "TZ": "UTC"})
        self.save()

    def save(self) -> None:
        temporary = self.result.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.result)

    def command(self, argv: list, *, timeout: int = TIMEOUT, stdin: Path | None = None,
                binary: bool = False, expected: int = 0) -> tuple[dict, Path]:
        argv = [str(value) for value in argv]
        number = len(self.data["commands"]) + 1
        stdout = self.path / f"command-{number:03d}.stdout"
        stderr = self.path / f"command-{number:03d}.stderr"
        record = {
            "argv": argv, "cwd": str(ROOT), "timeout_seconds": timeout,
            "stdin_path": str(stdin) if stdin else None,
            "stdout_path": str(stdout), "stderr_path": str(stderr),
            "expected_returncode": expected,
        }
        self.data["commands"].append(record)
        self.save()
        started = time.perf_counter()
        error = None
        source = None
        try:
            source = stdin.open("rb") if stdin else None
            with stdout.open("wb") as out, stderr.open("wb") as err:
                completed = subprocess.run(argv, cwd=ROOT, env=self.env,
                                           stdin=source or subprocess.DEVNULL,
                                           stdout=out, stderr=err, timeout=timeout, check=False)
            record["returncode"] = completed.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = exc
            record["error"] = str(exc)
        finally:
            if source:
                source.close()
            record["seconds"] = time.perf_counter() - started
            for name, path in (("stdout", stdout), ("stderr", stderr)):
                if path.exists():
                    record[name + "_bytes"] = path.stat().st_size
                    record[name + "_sha256"] = sha256(path)
                    if name == "stderr" or not binary:
                        record[name] = path.read_text(encoding="utf-8", errors="replace")
            self.save()
        if error:
            raise RuntimeError(f"command {number} failed: {argv!r}: {error}") from error
        require(record["returncode"] == expected,
                f"command {number} exited {record['returncode']}, expected {expected}: {argv!r}; "
                f"stderr: {record.get('stderr', '')}")
        return record, stdout

    def json_command(self, argv: list, *, expected: int = 0) -> tuple[dict, dict]:
        record, stdout = self.command(argv, expected=expected)
        try:
            value = json.loads(stdout.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError(f"invalid JSON from {argv!r}: {exc}") from exc
        require(isinstance(value, dict), f"expected JSON object from {argv!r}")
        return value, record

    def write_json(self, name: str, value: dict) -> str:
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return str(path)

    def canonical_tar(self, tree: Path) -> Path:
        _, archive = self.command([
            "tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
            "-C", tree.parent, "-cf", "-", tree.name,
        ], binary=True)
        return archive

    def receipt(self, archive: Path, file_count: int, chunk_count: int) -> dict:
        receipt, _ = self.json_command([BUILD / "halo_container_cli", "contract", archive])
        contract = receipt.get("contract", {})
        expected = {
            "text": "exact", "binary": "exact", "metadata": "preserved",
            "images": "exact-if-present", "audio": "exact-if-present",
            "media_previews": "labeled-non-original-if-present",
            "generative_layers": "none", "encryption": "none",
        }
        for key, value in expected.items():
            require(contract.get(key) == value, f"{archive}: receipt {key} != {value!r}")
        verification = receipt.get("verification", {})
        require(verification == contract.get("verification"), f"{archive}: inconsistent receipt")
        require(verification.get("receipt_type") == "sha256-merkle-l4-exact",
                f"{archive}: unexpected receipt type")
        require(verification.get("file_count") == file_count, f"{archive}: receipt file count mismatch")
        require(verification.get("chunk_count") == chunk_count, f"{archive}: receipt chunk count mismatch")
        require(re.fullmatch(r"[0-9a-f]{64}", verification.get("merkle_root", "")) is not None,
                f"{archive}: invalid Merkle root")
        return receipt

    def roundtrip(self, label: str, tree: Path, flags: list[str]) -> dict:
        before = snapshot(tree)
        archive = self.path / f"{label}.halo"
        packed, _ = self.command([BUILD / "halo_archive_cli", "pack", tree, archive, *flags])
        return self.check_archive(label, tree, before, archive, packed["seconds"])

    def check_archive(self, label: str, tree: Path, before: dict, archive: Path,
                      pack_seconds: float | None = None) -> dict:
        verified, _ = self.json_command([BUILD / "halo_archive_cli", "verify", archive])
        count, raw_bytes = totals(before)
        require(verified.get("ok") is True and verified.get("errors") == [],
                f"{label}: verification did not return ok with no errors")
        require(verified.get("files") == count, f"{label}: verify file count mismatch")
        require(isinstance(verified.get("chunks"), int) and verified["chunks"] > 0,
                f"{label}: verify missing chunk count")
        receipt = self.receipt(archive, count, verified["chunks"])
        output = self.path / f"{label}-unpacked"
        _, unpacked = self.json_command([BUILD / "halo_archive_cli", "unpack", archive, output])
        after = snapshot(output)
        before_path = self.write_json(f"{label}-input-manifest.json", before)
        after_path = self.write_json(f"{label}-output-manifest.json", after)
        require(after == before,
                f"{label}: recursive paths/types/directory/SHA256 mismatch; "
                f"compare {before_path} and {after_path}")
        require(snapshot(tree) == before, f"{label}: source mutated during benchmark")
        return {
            "input": str(tree), "archive": str(archive), "archive_bytes": archive.stat().st_size,
            "archive_sha256": sha256(archive), "file_count": count, "raw_bytes": raw_bytes,
            "pack_seconds": pack_seconds, "unpack_seconds": unpacked["seconds"],
            "input_manifest": before_path, "output_manifest": after_path,
            "verify": verified, "receipt": receipt, "byte_exact": True,
        }

    def provenance(self) -> None:
        files = sorted(path for path in (ROOT / "native").rglob("*")
                       if path.is_file() and path.suffix in (".cpp", ".hpp"))
        hashes = {str(path.relative_to(ROOT)): sha256(path) for path in files}
        require(bool(hashes), "no native .cpp/.hpp provenance files found")
        digest = hashlib.sha256()
        for name, value in hashes.items():
            digest.update(f"{name}\0{value}\n".encode("utf-8"))
        self.data["provenance"] = {
            "evaluator_sha256": sha256(Path(__file__)), "generator_sha256": sha256(GENERATOR),
            "pinned_json_sha256": sha256(PINNED), "native_sha256": hashes,
            "native_digest_sha256": digest.hexdigest(),
            "native_digest_encoding": "sorted relative-path + NUL + hex SHA256 + newline",
            "python": sys.version, "python_executable": sys.executable,
            "binaries": {}, "deterministic_environment": {
                "LC_ALL": "C", "TZ": "UTC",
                "unset": ["TAR_OPTIONS", "XZ_OPT", "XZ_DEFAULTS", "POSIXLY_CORRECT"],
            },
        }
        for name in ("halo_archive_cli", "halo_container_cli"):
            path = BUILD / name
            require(path.is_file() and os.access(path, os.X_OK),
                    f"missing executable {path}; run ./autoresearch.sh to build it first")
            self.data["provenance"]["binaries"][name] = sha256(path)
        for command in ([sys.executable, "--version"], ["tar", "--version"], ["xz", "--version"]):
            self.command(command, timeout=30)
        cache = BUILD / "CMakeCache.txt"
        if cache.is_file():
            self.data["provenance"]["cmake_cache_sha256"] = sha256(cache)
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.startswith(("CMAKE_CXX_COMPILER:FILEPATH=", "CMAKE_CXX_COMPILER:STRING=")):
                    self.command([line.split("=", 1)[1], "--version"], timeout=30)
                    break
        self.save()

    def scored_corpora(self) -> None:
        require(sha256(GENERATOR) == GENERATOR_SHA, "pinned generator SHA256 mismatch")
        require(sha256(PINNED) == PINNED_SHA, "PINNED.json SHA256 mismatch; baseline cannot auto-change")
        pins = json.loads(PINNED.read_text(encoding="utf-8"))["corpora"]
        for corpus, label, denominator, asset_sha in CORPORA:
            pin = pins[corpus]
            asset = GENERATOR.parent / "assets" / f"{corpus}.tar.xz"
            require(sha256(asset) == asset_sha, f"{corpus}: frozen generator asset SHA256 mismatch")
            require(pin["baselines"]["tar.xz -9e"]["bytes"] == denominator,
                    f"{corpus}: fixed denominator changed")
            parent = ROOT / "build/autoresearch-inputs" / corpus
            tree = parent / pin["tree_name"]
            generated = not tree.exists()
            if generated:
                self.command([sys.executable, GENERATOR, corpus, parent])
            require(tree.is_dir() and not tree.is_symlink(), f"not a real input directory: {tree}")
            restoration = {"primary_before": oct(stat.S_IMODE(tree.stat().st_mode))}
            tree.chmod(0o775)
            restoration["primary_after"] = oct(stat.S_IMODE(tree.stat().st_mode))
            self.data["input_root_mode_restorations"][corpus] = restoration
            self.save()
            if generated:
                replay_parent = self.path / "generator-replay" / corpus
                self.command([sys.executable, GENERATOR, corpus, replay_parent])
                replay = replay_parent / pin["tree_name"]
                require(replay.is_dir() and not replay.is_symlink(), f"not a real replay directory: {replay}")
                restoration["replay_before"] = oct(stat.S_IMODE(replay.stat().st_mode))
                replay.chmod(0o775)
                restoration["replay_after"] = oct(stat.S_IMODE(replay.stat().st_mode))
                self.save()
                replay_tar = self.canonical_tar(replay)
                require(sha256(replay_tar) == pin["canonical_tar_sha256"],
                        f"{corpus}: second generator canonical SHA256 mismatch")
                require(snapshot(tree) == snapshot(replay), f"{corpus}: generator is not reproducible")
            entries = snapshot(tree)
            count, raw_bytes = totals(entries)
            require(count == pin["file_count"] and raw_bytes == pin["raw_bytes"],
                    f"{corpus}: pinned file/byte count mismatch: {count} files, {raw_bytes} bytes")
            canonical = self.canonical_tar(tree)
            require(sha256(canonical) == pin["canonical_tar_sha256"],
                    f"{corpus}: canonical tar SHA256 mismatch")
            # Match the paper's single-thread XZ framing explicitly: newer XZ
            # defaults add multithread block metadata even for one small block.
            baseline_command, baseline = self.command(["xz", "--threads=1", "-9e", "-c"], stdin=canonical, binary=True)
            require(baseline.stat().st_size == denominator,
                    f"{corpus}: current tar.xz -9e is {baseline.stat().st_size} bytes, expected {denominator}; "
                    "refusing to recalibrate the denominator")
            result = self.roundtrip(label, tree, SCORE_FLAGS)
            result.update({"corpus": corpus, "canonical_tar_sha256": sha256(canonical),
                           "asset_sha256": asset_sha, "fixed_baseline_bytes": denominator,
                           "root_mode": oct(stat.S_IMODE(tree.stat().st_mode)),
                           "current_tar_xz_9e_bytes": baseline.stat().st_size,
                           "current_tar_xz_9e_sha256": sha256(baseline),
                           "current_tar_xz_9e_path": str(baseline),
                           "baseline_seconds": baseline_command["seconds"]})
            self.data["corpora"][label] = result
            self.save()

    def compressed_container_corpus(self) -> None:
        # Always regenerate twice: stale cached B5 inputs must not bypass pins.
        parent = ROOT / "build/autoresearch-inputs" / B5_CORPUS
        provenance = self.path / "b5-generator-provenance.json"
        self.command([sys.executable, GENERATOR, B5_CORPUS, parent,
                      "--overwrite", "--provenance", provenance])
        replay_parent = self.path / "generator-replay" / B5_CORPUS
        self.command([sys.executable, GENERATOR, B5_CORPUS, replay_parent,
                      "--provenance", self.path / "b5-replay-provenance.json"])
        tree = parent / B5_TREE
        replay = replay_parent / B5_TREE
        entries = snapshot(tree)
        require(entries == snapshot(replay), "B5 generator is not reproducible")
        require(totals(entries) == (B5_FILES, B5_RAW_BYTES), "B5 pinned file/byte count mismatch")
        generator = generator_module()
        for candidate in (tree, replay):
            require(generator.canonical_sha(candidate) == B5_CANONICAL_SHA,
                    "B5 canonical tar SHA256 mismatch")
        baselines = b5_baselines(tree, self.path / "b5-baselines")
        result = self.roundtrip("b5", tree, SCORE_FLAGS)
        result.update({
            "corpus": B5_CORPUS, "canonical_tar_sha256": B5_CANONICAL_SHA,
            "generator_replay_byte_exact": True,
            "generator_provenance": json.loads(provenance.read_text(encoding="utf-8")),
            "baselines": baselines, "included_in_archive_ratio_geomean": False,
        })
        self.data["corpora"]["b5"] = result
        self.save()

    def capability_guards(self) -> None:
        tree = self.path / "guard-input"
        (tree / "empty directory" / "nested empty").mkdir(parents=True)
        (tree / "unicode λ and spaces").mkdir()
        binary = bytes(range(256)) + b"".join(
            hashlib.sha256(f"halo-fixed-guard-{i}".encode("ascii")).digest() for i in range(256))
        (tree / "binary.bin").write_bytes(binary)
        (tree / "unicode λ and spaces" / "repeated bytes.bin").write_bytes(binary)
        (tree / "empty file").write_bytes(b"")
        needle = "haloguardlexicalneedle"
        (tree / "lexical note.txt").write_text((needle + "\n") * 64, encoding="utf-8")
        self.data["guards"]["binary_paths_empty_duplicate_roundtrip"] = self.roundtrip("guard-exact", tree, SCORE_FLAGS)
        indexed_flags = ["--index", "--no-context", "--parity", "off", "--solid", "--codec", "auto"]
        indexed = self.roundtrip("guard-indexed", tree, indexed_flags)
        indexed_archive = Path(indexed["archive"])
        queries = {}
        for term, expected_paths in ((needle, ["lexical note.txt"]), ("haloguardabsentterm", [])):
            response, _ = self.json_command([BUILD / "halo_container_cli", "query", indexed_archive,
                                             term, "--no-hrr"])
            require(response.get("extraction_required") is False, "query unexpectedly requires extraction")
            require(response.get("indexes", {}).get("hrr_included") is False,
                    "--no-hrr query included HRR")
            require("hrr_results" not in response, "--no-hrr returned HRR results")
            results = response.get("results")
            require(isinstance(results, list), "query missing lexical results array")
            require([hit.get("path") for hit in results] == expected_paths,
                    f"lexical query {term!r}: expected {expected_paths}, got {results!r}")
            if expected_paths:
                require(all(term in hit.get("matched_terms", []) and hit.get("score", 0) > 0
                            for hit in results), "lexical result has no positive matched term")
            queries[term] = response
        indexed["queries"] = queries
        self.data["guards"]["indexed_query"] = indexed
        parity_flags = ["--no-index", "--no-context", "--parity", "on", "--solid", "--codec", "auto"]
        parity = self.roundtrip("guard-parity", tree, parity_flags)
        archive = Path(parity["archive"])
        metadata, _ = self.json_command([BUILD / "halo_container_cli", "metadata", archive])
        recovery = metadata.get("integrity", {}).get("recovery", {})
        require(recovery.get("enabled") is True, "parity archive has no recovery metadata")
        groups = recovery.get("groups", [])
        require(bool(groups) and bool(groups[0].get("chunks")), "parity archive has no protected chunks")
        chunk_hash = groups[0]["chunks"][0]
        chunk = metadata["chunks"][chunk_hash]
        offset, size = chunk["offset"], chunk["stored_size"]
        require(isinstance(offset, int) and isinstance(size, int) and size > 0,
                "invalid chunk payload range for damage guard")
        require(0 <= offset < offset + size <= metadata["_metadata_offset"],
                "chunk payload overlaps trailing metadata")
        damaged = self.path / "guard-damaged.halo"
        shutil.copyfile(archive, damaged)
        position = offset + size // 2
        with damaged.open("r+b") as stream:
            stream.seek(position)
            original = stream.read(1)
            require(len(original) == 1, "cannot read damage position")
            stream.seek(position)
            stream.write(bytes([original[0] ^ 1]))
        rejected, _ = self.json_command([BUILD / "halo_archive_cli", "verify", damaged], expected=1)
        require(rejected.get("ok") is False and bool(rejected.get("errors")),
                "payload corruption was not rejected by verify")
        repaired = self.path / "guard-repaired.halo"
        report, _ = self.json_command([BUILD / "halo_archive_cli", "recover", damaged, repaired])
        require(report.get("verify", {}).get("ok") is True and report["verify"].get("errors") == [],
                "recovery did not report clean verification")
        require(report.get("recovered_chunks") == [chunk_hash] and report.get("unresolved_groups") == [],
                "recovery did not restore exactly the damaged chunk")
        require(sha256(repaired) == sha256(archive), "repair did not restore the original archive bytes")
        restored = self.check_archive("guard-repaired", tree, snapshot(tree), repaired)
        self.data["guards"]["parity_repair"] = {
            "pristine": parity, "damage": {"chunk_hash": chunk_hash, "payload_offset": offset,
                                           "payload_bytes": size, "damaged_offset": position,
                                           "xor_mask": 1, "original_byte": original[0]},
            "rejected_verify": rejected, "recover": report, "restored": restored,
        }
        self.save()

    def execute(self) -> None:
        self.provenance()
        self.scored_corpora()
        self.compressed_container_corpus()
        self.capability_guards()
        b3, b4 = self.data["corpora"]["b3"], self.data["corpora"]["b4"]
        b5 = self.data["corpora"]["b5"]
        self.data["metrics"] = {
            "archive_ratio_geomean": math.sqrt((70240 / b3["archive_bytes"]) * (13572 / b4["archive_bytes"])),
            "b3_bytes": b3["archive_bytes"], "b4_bytes": b4["archive_bytes"],
            "b5_bytes": b5["archive_bytes"],
            "b5_tar_xz_9e_bytes": b5["baselines"]["tar.xz -9e"]["bytes"],
            "b5_zip_bytes": b5["baselines"]["zip"]["bytes"],
            "b5_pack_seconds": b5["pack_seconds"],
            "b5_unpack_seconds": b5["unpack_seconds"],
            "pack_seconds": b3["pack_seconds"] + b4["pack_seconds"],
            "unpack_seconds": b3["unpack_seconds"] + b4["unpack_seconds"],
            "correctness_failures": 0,
        }
        self.data["status"] = "passed"


def main() -> int:
    run = Run()
    try:
        run.execute()
    except Exception as exc:
        run.data.pop("metrics", None)
        run.data["status"] = "failed"
        run.data["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        run.data["finished_at"] = datetime.now(timezone.utc).isoformat()
        run.save()
        print(f"ASI results_json={run.result.relative_to(ROOT)}", flush=True)
    if run.data["status"] != "passed":
        return 1
    for name, value in run.data["metrics"].items():
        print(f"METRIC {name}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
