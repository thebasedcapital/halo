#!/usr/bin/env python3
"""Retain fresh, separate capability evidence; never substitute it for the fast score."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/autoresearch-native"
PACK_FLAGS = ["--no-index", "--no-context", "--parity", "off", "--solid", "--codec", "auto"]


class Unavailable(Exception):
    """A required local prerequisite is absent, rather than a failed correctness check."""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    entries = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise RuntimeError(f"unexpected symlink: {path}")
        if path.is_dir():
            entries[relative] = {"kind": "directory"}
        elif path.is_file():
            entries[relative] = {"kind": "file", "bytes": path.stat().st_size, "sha256": sha256(path)}
        else:
            raise RuntimeError(f"unsupported input type: {path}")
    return entries


def compare_trees(expected, actual):
    left, right = inventory(expected), inventory(actual)
    if left != right:
        raise RuntimeError(json.dumps({
            "missing_paths": sorted(set(left) - set(right)),
            "extra_paths": sorted(set(right) - set(left)),
            "different_entries": [name for name in sorted(set(left) & set(right)) if left[name] != right[name]],
        }))
    # Hashes identify artifacts; correctness also requires direct byte comparisons.
    for name, entry in left.items():
        if entry["kind"] != "file":
            continue
        with (expected / name).open("rb") as a, (actual / name).open("rb") as b:
            while True:
                block = a.read(1024 * 1024)
                if block != b.read(1024 * 1024):
                    raise RuntimeError(f"byte comparison failed: {name}")
                if not block:
                    break
    return {"exact": True, "files": sum(e["kind"] == "file" for e in left.values()),
            "raw_bytes": sum(e.get("bytes", 0) for e in left.values()), "entries": left}


def query_fixture(source):
    """Known hits plus enough real payload to exercise budgeted postings."""
    (source / "docs").mkdir(parents=True)
    (source / "docs/needle.md").write_text("Memory corruption detection uses a canary.\n" * 32)
    (source / "docs/other.md").write_text("Archive packing preserves input bytes.\n" * 32)
    (source / "settings.json").write_text('{"version": 1, "codec": "auto"}\n')
    (source / "binary payload.bin").write_bytes(b"".join(
        hashlib.sha256(f"halo-query-payload-{i}".encode()).digest() for i in range(512)))
    return source


class Evidence:
    def __init__(self):
        base = ROOT / "build/autoresearch-extended"
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        self.directory = Path(tempfile.mkdtemp(prefix=stamp, dir=base))
        self.logs = self.directory / "commands"
        self.logs.mkdir()
        self.temporary = self.directory / "tmp"
        self.temporary.mkdir()
        self.data = {"schema": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
                     "protocol": "extended-capability-smoke-not-paper-reproduction",
                     "build_directory": str(BUILD.relative_to(ROOT)), "commands": [], "cases": [],
                     "binaries": {}, "coverage_limits": {
                         "neural_b1_b10_hdet1_golden": {
                             "status": "unavailable", "required_model": "SmolLM2-135M-Instruct-Q8_0.gguf",
                             "required_sha256": "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
                             "reason": "Pinned Q8 model not supplied to this protocol; no neural runs or downloads performed."},
                         "large_gguf": {"status": "unavailable", "reason": "Historical large GGUF inputs and matching corpus identities not supplied."},
                         "meg_dataset": {"status": "unavailable", "reason": "Historical Braindrop MEG metadata tree not supplied."},
                         "big_query_byte_moat": {"status": "unavailable", "reason": "Historical big-moat corpus/protocol not reconstructed; small query smoke has no <1% acceptance bar."},
                         "b8_recovery": {"status": "not_run", "reason": "Malformed/mutation reader guards are not parity corruption-and-repair evidence."},
                         "image_fidelity_ladder": {"status": "not_run", "reason": "Only exact source-file roundtrips; no lossy preview, fidelity metric, or generative reconstruction."},
                         "b6_slow_link": {"status": "not_run", "reason": "Local operation timings are not a matched end-to-end transfer comparison."},
                         "hrr_semantic_quality": {"status": "not_run", "reason": "Small HRR query smoke checks execution and accounting, not semantic retrieval quality."},
                     }}
        fixture = ROOT / "build/pin-smoke/model.gguf"
        if fixture.is_file():
            self.data["unqualified_model_fixture"] = {
                "path": str(fixture.relative_to(ROOT)), "bytes": fixture.stat().st_size,
                "sha256": sha256(fixture), "used": False,
                "reason": "Unqualified local fixture, reported as Q4; not the pinned Q8 model and not a large-GGUF benchmark input."}
        pinned = ROOT / "build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        neural = self.data["coverage_limits"]["neural_b1_b10_hdet1_golden"]
        if pinned.is_file():
            identity = sha256(pinned)
            neural.update(path=str(pinned.relative_to(ROOT)), observed_sha256=identity,
                          observed_bytes=pinned.stat().st_size)
            if identity == neural["required_sha256"]:
                neural.update(status="available_not_run",
                              reason="Pinned Q8 model is available; this runner does not execute model-backed neural workloads. Parent runs bounded G2/G3 separately; full B10 remains a separate experiment.")
            else:
                neural.update(status="unavailable", reason="Local Q8 candidate does not match the required model SHA-256.")

    def binary(self, name):
        path = BUILD / name
        if not path.is_file() or not os.access(path, os.X_OK):
            raise Unavailable(f"build executable first: {path.relative_to(ROOT)}")
        if name not in self.data["binaries"]:
            self.data["binaries"][name] = {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                                           "sha256": sha256(path)}
        return path

    def command(self, name, args, parse_json=False):
        stdout = self.logs / f"{len(self.data['commands']):03d}-{name}.stdout"
        stderr = stdout.with_suffix(".stderr")
        record = {"name": name, "argv": [str(arg) for arg in args],
                  "stdout": str(stdout.relative_to(self.directory)),
                  "stderr": str(stderr.relative_to(self.directory))}
        self.data["commands"].append(record)
        start = time.perf_counter()
        environment = dict(os.environ, TMPDIR=str(self.temporary))
        with stdout.open("wb") as out, stderr.open("wb") as err:
            try:
                result = subprocess.run(record["argv"], cwd=ROOT, env=environment,
                                        stdout=out, stderr=err, timeout=1800, check=False)
            except subprocess.TimeoutExpired:
                record.update(seconds=time.perf_counter() - start, timed_out=True)
                raise RuntimeError(f"{name}: exceeded 1800 seconds") from None
        record.update(seconds=time.perf_counter() - start, returncode=result.returncode)
        if result.returncode != 0:
            raise RuntimeError(f"{name}: exit {result.returncode}; see {stderr}")
        if parse_json:
            record["json"] = json.loads(stdout.read_text())
        return record

    def case(self, name, function):
        row = {"name": name, "status": "running"}
        self.data["cases"].append(row)
        try:
            row.update(function())
            row["status"] = "pass"
        except Unavailable as error:
            row.update(status="unavailable", reason=str(error))
        except Exception as error:
            row.update(status="fail", error=f"{type(error).__name__}: {error}")
        self.save()

    def save(self):
        (self.directory / "results.json").write_text(json.dumps(self.data, indent=2) + "\n")

    def roundtrip(self, name, source, flags=None):
        archive_cli = self.binary("halo_archive_cli")
        directory = self.directory / name
        directory.mkdir()
        archive, output = directory / "archive.halo", directory / "unpacked"
        expected = inventory(source)
        count = sum(e["kind"] == "file" for e in expected.values())
        if count == 0:
            raise Unavailable(f"no source files in {source}")
        pack = self.command(name + "-pack", [archive_cli, "pack", source, archive, *(PACK_FLAGS if flags is None else flags)])
        verified = self.command(name + "-verify", [archive_cli, "verify", archive], parse_json=True)
        if verified["json"].get("ok") is not True or verified["json"].get("files") != count:
            raise RuntimeError(f"{name}: verify did not confirm every input file")
        unpack = self.command(name + "-unpack", [archive_cli, "unpack", archive, output])
        comparison = compare_trees(source, output)
        if inventory(source) != expected:
            raise RuntimeError(f"{name}: input changed during measurement")
        return {"archive": str(archive.relative_to(self.directory)), "archive_bytes": archive.stat().st_size,
                "archive_sha256": sha256(archive), "flags": PACK_FLAGS if flags is None else flags,
                "pack_seconds": pack["seconds"], "verify_seconds": verified["seconds"],
                "unpack_seconds": unpack["seconds"], "comparison": comparison}

    def images(self):
        source = ROOT / "benchmarks/corpora/images"
        if not source.is_dir():
            raise Unavailable("missing benchmarks/corpora/images")
        files = sorted(source.rglob("*"))
        snapshot = self.directory / "inputs/images"
        snapshot.mkdir(parents=True)
        for path in files:
            if path.is_symlink():
                raise RuntimeError(f"unexpected image symlink: {path}")
            if path.is_file():
                destination = snapshot / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        return self.roundtrip("images", snapshot)

    def lora(self, model):
        filename = Path(model["path"]).name
        source = ROOT / "benchmarks/corpora/real-safetensors-lora" / filename
        if not source.is_file():
            raise Unavailable(f"missing LoRA input: {filename}; runner never downloads")
        if source.is_symlink() or sha256(source) != model["sha256"] or source.stat().st_size != model["raw_bytes"]:
            raise RuntimeError(f"LoRA identity mismatch: {filename}")
        snapshot = self.directory / "inputs" / source.stem
        snapshot.mkdir(parents=True)
        shutil.copyfile(source, snapshot / filename)
        if sha256(snapshot / filename) != model["sha256"]:
            raise RuntimeError(f"LoRA snapshot hash mismatch: {filename}")
        flags = ["--no-index", "--no-context", "--parity", "off", "--no-solid", "--codec", "safetensors-weight"]
        row = self.roundtrip("lora-" + source.stem, snapshot, flags)
        row["input_sha256"] = model["sha256"]
        row["historical_baseline_reference_only"] = model["best_classical"]
        row["baseline_rerun"] = False
        return row

    def query(self):
        container = self.binary("halo_container_cli")
        source = query_fixture(self.directory / "inputs/query")
        flags = ["--index", "--no-context", "--parity", "off", "--no-solid", "--codec", "auto"]
        row = self.roundtrip("indexed-query", source, flags)
        archive = self.directory / row["archive"]
        responses = {}
        for mode, extra in (("lexical", ["--no-hrr"]), ("with-hrr", [])):
            response = self.command("query-" + mode, [container, "query", archive, "memory corruption", "--limit", "5", *extra], True)["json"]
            if response.get("extraction_required") is not False:
                raise RuntimeError("query requires extraction")
            if "docs/needle.md" not in {hit.get("path") for hit in response.get("results", [])}:
                raise RuntimeError("known indexed query path missing")
            consulted = response.get("bytes_consulted", {})
            if consulted.get("archive_size") != archive.stat().st_size or not isinstance(consulted.get("total"), int) or consulted["total"] <= 0:
                raise RuntimeError("invalid query byte accounting")
            if mode == "lexical" and response.get("indexes", {}).get("hrr_included") is not False:
                raise RuntimeError("--no-hrr query unexpectedly included HRR")
            responses[mode] = response
        contract = self.command("indexed-contract", [container, "contract", archive], True)["json"]
        row.update(queries=responses, contract_observation=contract,
                   scope="small known tree; not historical B5 <1% or B9 receipt-contract conformance")
        return row

    def sync(self):
        sync_cli = self.binary("halo_sync_cli")
        archive_cli = self.binary("halo_archive_cli")
        inputs = self.directory / "inputs/sync"
        old, new = inputs / "old", inputs / "new"
        for tree, version in ((old, 1), (new, 2)):
            (tree / "docs").mkdir(parents=True)
            (tree / "docs/stable.md").write_text("Shared archive synchronization text.\n" * 1024)
            (tree / "docs/change.md").write_text(f"Snapshot revision {version}.\n" * 128)
        (old / "removed.txt").write_text("Only in old snapshot.\n")
        (new / "added.txt").write_text("Only in new snapshot.\n")
        flags = ["--no-index", "--no-context", "--parity", "off", "--no-solid", "--codec", "auto"]
        before = self.roundtrip("sync-old", old, flags)
        after = self.roundtrip("sync-new", new, flags)
        directory = self.directory / "sync"
        directory.mkdir()
        summary, patch, reconstructed = directory / "old.hsy1sum", directory / "new.hsy1", directory / "reconstructed.halo"
        old_archive, new_archive = self.directory / before["archive"], self.directory / after["archive"]
        self.command("sync-estimate", [sync_cli, "estimate", old_archive, summary])
        self.command("sync-diff", [sync_cli, "diff", new_archive, summary, patch])
        self.command("sync-apply", [sync_cli, "apply", old_archive, patch, reconstructed])
        if reconstructed.stat().st_size != new_archive.stat().st_size or sha256(reconstructed) != sha256(new_archive):
            raise RuntimeError("sync reconstructed archive differs from new archive")
        with reconstructed.open("rb") as a, new_archive.open("rb") as b:
            while True:
                block = a.read(1024 * 1024)
                if block != b.read(1024 * 1024):
                    raise RuntimeError("sync archive byte comparison failed")
                if not block:
                    break
        verified = self.command("sync-verify", [archive_cli, "verify", reconstructed], True)["json"]
        if verified.get("ok") is not True:
            raise RuntimeError("sync reconstructed archive verify failed")
        self.command("sync-unpack", [archive_cli, "unpack", reconstructed, directory / "unpacked"])
        comparison = compare_trees(new, directory / "unpacked")
        return {"old": before, "new": after, "reconstructed_archive_exact": True,
                "comparison": comparison, "summary_bytes": summary.stat().st_size,
                "patch_bytes": patch.stat().st_size, "summary_plus_patch_bytes": summary.stat().st_size + patch.stat().st_size,
                "full_new_archive_bytes": new_archive.stat().st_size,
                "scope": "small synthetic add/change/delete tree; no historical B3 sync or rsync comparison"}

    def smoke(self, name):
        args = [self.binary(name)]
        if name == "halo_container_mutation_fuzz":
            args += ["1000", str(0x48414C4F)]
        record = self.command(name, args, parse_json=name != "halo_container_malformed_smoke")
        if name == "halo_hdet1_int_smoke" and record["json"].get("ok") is not True:
            raise RuntimeError("integer smoke did not report ok=true")
        if name == "halo_container_mutation_fuzz" and record["json"].get("status") != "ok":
            raise RuntimeError("mutation smoke did not report status=ok")
        return {"command": record, "scope": "existing native guard; not compiler-matrix, model-backed golden, ASan, or parity-repair evidence"}


def main():
    evidence = Evidence()
    evidence.case("image-exact-archive", evidence.images)
    try:
        manifest = ROOT / "benchmarks/real-safetensors-lora-container.json"
        models = json.loads(manifest.read_text())["models"]
        if len(models) != 8 or len({Path(model["path"]).name for model in models}) != 8:
            raise RuntimeError("LoRA reference must identify exactly eight distinct adapters")
        evidence.data["lora_identity_manifest_sha256"] = sha256(manifest)
    except Exception as error:
        evidence.data["cases"].append({"name": "lora-identities", "status": "fail", "error": str(error)})
        models = []
    for model in models:
        evidence.case("lora-" + Path(model["path"]).stem, lambda model=model: evidence.lora(model))
    evidence.case("indexed-query-roundtrip", evidence.query)
    evidence.case("sync-estimate-diff-apply", evidence.sync)
    for name in ("halo_container_malformed_smoke", "halo_container_mutation_fuzz", "halo_hdet1_int_smoke"):
        evidence.case(name, lambda name=name: evidence.smoke(name))
    cases = evidence.data["cases"]
    failures = sum(row["status"] == "fail" for row in cases)
    unavailable = sum(row["status"] == "unavailable" for row in cases)
    evidence.data.update(finished_utc=datetime.now(timezone.utc).isoformat(), failed_cases=failures,
                         unavailable_cases=unavailable,
                         status="fail" if failures else "incomplete" if unavailable else "pass")
    evidence.save()
    print("ASI " + str((evidence.directory / "results.json").relative_to(ROOT)))
    print(f"EXTENDED status={evidence.data['status']} failed_cases={failures} unavailable_cases={unavailable}")
    return 1 if failures else 2 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
