#!/usr/bin/env python3
"""Pinned Halo acceptance tracks. Missing historical inputs never become wins.

Run one CPU-intensive lane at a time: --lane core|neural|sync|search|images.
The original B3/B4 evaluator and its immutable denominators are reused, not tuned.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

from autoresearch_bench import Run, ROOT, BUILD, SCORE_FLAGS, snapshot, sha256, require
from autoresearch_extended import query_fixture

MODEL = ROOT / "build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf"
MODEL_SHA = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"
BASELINE = ROOT / "build/hillclimb-baseline"


class Suite:
    def __init__(self, lane):
        self.run = Run()
        global BUILD
        # Long neural runs must not accidentally verify with a later rebuilt
        # executable while independent experiments continue in the worktree.
        source_build = BUILD
        frozen = self.run.path / "bin"
        frozen.mkdir()
        for name in ("halo_archive_cli", "halo_container_cli", "halo_sync_cli", "CMakeCache.txt"):
            shutil.copy2(source_build / name, frozen / name)
        BUILD = frozen
        shutil.copy2(__file__, frozen / "hillclimb_suite.py")
        shutil.copy2(ROOT / "scripts/autoresearch_extended.py", frozen / "autoresearch_extended.py")
        import autoresearch_bench
        autoresearch_bench.BUILD = frozen
        self.run.data.update(protocol="halo-benchmark-wide-v1", lane=lane, cases={}, precise_commands=[])
        self.run.data["suite_sha256"] = sha256(Path(__file__))
        self.run.env["HDET1_THREADS"] = "4"
        self.run.provenance()
        print(f"Evidence: {self.run.result}", flush=True)

    def precise(self, argv, *, stdin=None, timeout=1800, cwd=ROOT):
        """Pipes wake on process completion; file-backed Popen.wait can poll late."""
        argv = list(map(str, argv))
        number = len(self.run.data["precise_commands"])
        prefix = self.run.path / f"timed-{number:03d}"
        with (stdin.open("rb") if stdin else open(os.devnull, "rb")) as source:
            started = time.perf_counter()
            result = subprocess.run(argv, cwd=cwd, env=self.run.env, stdin=source,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    timeout=timeout, check=False)
            elapsed = time.perf_counter() - started
        output = prefix.with_suffix(".stdout")
        error = prefix.with_suffix(".stderr")
        output.write_bytes(result.stdout)
        error.write_bytes(result.stderr)
        row = {"argv": argv, "cwd": str(cwd), "seconds": elapsed, "returncode": result.returncode,
               "stdin": str(stdin) if stdin else None, "stdout": str(output),
               "stderr": str(error), "stdout_sha256": sha256(output)}
        self.run.data["precise_commands"].append(row)
        self.run.save()
        require(result.returncode == 0, f"command failed: {argv}; see {error}")
        return row, output

    def json_command(self, argv, timeout=1800):
        row, output = self.precise(argv, timeout=timeout)
        return json.loads(output.read_text()), row

    def case(self, name, function):
        try:
            value = function()
            value.setdefault("status", "pass")
        except Exception as exc:
            value = {"status": "fail", "error": f"{type(exc).__name__}: {exc}"}
        self.run.data["cases"][name] = value
        self.run.save()
        print(name + ": " + json.dumps({k: v for k, v in value.items() if k != "details"}), flush=True)

    def reference_roundtrip(self, label, source, flags):
        """Hold target bytes readable by both old and new query/sync readers."""
        import autoresearch_bench as bench
        frozen = self.run.path / "reference-bin"
        if not frozen.exists():
            frozen.mkdir()
            for name in ("halo_archive_cli", "halo_container_cli"):
                require((BASELINE / name).is_file(), "run bash scripts/hillclimb_reference.sh first")
                shutil.copy2(BASELINE / name, frozen / name)
            self.run.data["reference"] = {
                "revision": "aa60a119ab2bac6201f74c198d2ea7ea8684aae6",
                "binaries": {name: sha256(frozen / name) for name in ("halo_archive_cli", "halo_container_cli")},
                "purpose": "fixed legacy target encoding, identical bytes for both reader generations",
            }
        current = bench.BUILD
        bench.BUILD = frozen
        try:
            return self.run.roundtrip(label, source, flags)
        finally:
            bench.BUILD = current

    def core(self):
        self.run.scored_corpora()
        self.run.capability_guards()
        b3, b4 = self.run.data["corpora"]["b3"], self.run.data["corpora"]["b4"]
        require(b3["archive_bytes"] <= 66248 and b4["archive_bytes"] <= 12612,
                "retained B3/B4 size frontier regressed")
        replay = {}
        for label, row in (("b3", b3), ("b4", b4)):
            replay[label] = {}
            for role, binary in (("before", BASELINE / "halo_archive_cli"),
                                 ("after", BUILD / "halo_archive_cli")):
                require(binary.is_file(), f"missing preserved baseline {binary}")
                timings = []
                for repeat in range(3):
                    verified, verification = self.json_command([binary, "verify", row["archive"]])
                    require(verified["ok"] is True, "retained archive verification failed")
                    output = self.run.path / f"replay-{label}-{role}-{repeat}"
                    unpacked, _ = self.precise([binary, "unpack", row["archive"], output])
                    require(snapshot(output) == snapshot(Path(row["input"])), "replay byte/tree mismatch")
                    timings.append({"verify_seconds": verification["seconds"], "unpack_seconds": unpacked["seconds"]})
                replay[label][role] = {"binary_sha256": sha256(binary), "repeats": timings,
                    "median_verify_seconds": statistics.median(x["verify_seconds"] for x in timings),
                    "median_unpack_seconds": statistics.median(x["unpack_seconds"] for x in timings)}
        return {"b3_bytes": b3["archive_bytes"], "b4_bytes": b4["archive_bytes"],
                "exactness_query_repair_guards": "pass", "details": replay}

    def wallclock(self):
        pin = json.loads((ROOT / "benchmarks/corpora/PINNED.json").read_text())["corpora"]["b4_docs_json_corpus"]
        tree = ROOT / "build/autoresearch-inputs/b4_docs_json_corpus" / pin["tree_name"]
        require(tree.is_dir(), "run core lane first to materialize pinned B4")
        before = snapshot(tree)
        measurements = {"halo": [], "xz-9": [], "xz-9e": []}
        for repeat in range(3):
            for method in measurements:
                output = self.run.path / f"b6-{method}-{repeat}-out"
                if method == "halo":
                    archive = self.run.path / f"b6-{method}-{repeat}.halo"
                    packed, _ = self.precise([BUILD / "halo_archive_cli", "pack", tree, archive, *SCORE_FLAGS])
                    unpacked, _ = self.precise([BUILD / "halo_archive_cli", "unpack", archive, output])
                    restored = output
                    enc, dec = packed["seconds"], unpacked["seconds"]
                else:
                    tarred, raw_tar = self.precise(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
                                                   "-C", tree.parent, "-cf", "-", tree.name])
                    packed, archive = self.precise(["xz", "--threads=1", "-9e" if method == "xz-9e" else "-9", "-c"], stdin=raw_tar)
                    inflated, restored_tar = self.precise(["xz", "-d", "-c", archive])
                    output.mkdir()
                    extracted, _ = self.precise(["tar", "-C", output, "-xf", restored_tar])
                    restored = output / tree.name
                    enc, dec = tarred["seconds"] + packed["seconds"], inflated["seconds"] + extracted["seconds"]
                require(snapshot(restored) == before, "B6 restored tree mismatch")
                measurements[method].append({"pack_seconds": enc, "unpack_seconds": dec, "bytes": archive.stat().st_size})
        medians = {method: {field: statistics.median(row[field] for row in rows)
                            for field in ("pack_seconds", "unpack_seconds", "bytes")}
                   for method, rows in measurements.items()}
        links = {}
        for mbps in (10, 50, 100):
            total = {method: row["pack_seconds"] + row["unpack_seconds"] + row["bytes"] * 8 / (mbps * 1_000_000)
                     for method, row in medians.items()}
            links[str(mbps)] = {"seconds": total, "halo_wins": total["halo"] < min(total["xz-9"], total["xz-9e"])}
        return {"status": "win" if all(row["halo_wins"] for row in links.values()) else "unbeaten",
                "simulated_link_mbps": links, "details": {"medians": medians, "repeats": measurements},
                "scope": "matched pinned B4, median of three local subprocess runs; transfer time simulated"}

    def neural(self):
        require(MODEL.is_file() and sha256(MODEL) == MODEL_SHA, "missing or mismatched pinned neural model")
        pins = json.loads((ROOT / "benchmarks/corpora/PINNED.json").read_text())["corpora"]
        result = {}
        for name in ("b2_three_file_slice", "enwik8_100k"):
            spec = pins[name]
            if name == "enwik8_100k":
                source = ROOT / "benchmarks/enwik8_100k"
                require(sha256(source) == spec["file_sha256"], "enwik8 pin mismatch")
                expected_tree = self.run.path / "b10-input"
                expected_tree.mkdir()
                shutil.copyfile(source, expected_tree / source.name)
                _, classical = self.precise(["xz", "--threads=1", "-9e", "-c", source])
                pass_bar = classical.stat().st_size / 2
            else:
                parent = self.run.path / "b2-materialized"
                self.run.command([sys.executable, ROOT / "benchmarks/corpora/gen/generate_corpus.py", name, parent])
                source = expected_tree = parent / spec["tree_name"]
                source.chmod(0o775)
                canonical = self.run.canonical_tar(source)
                require(sha256(canonical) == spec["canonical_tar_sha256"], "B2 canonical pin mismatch")
                _, classical = self.precise(["xz", "--threads=1", "-9e", "-c"], stdin=canonical)
                pass_bar = classical.stat().st_size
            archive = self.run.path / f"{name}.halo"
            packed, _ = self.precise([BUILD / "halo_archive_cli", "pack", source, archive,
                "--codec", "llm-ac-det", "--model", MODEL.relative_to(ROOT), "--llm-block", "1024",
                "--no-index", "--no-context", "--parity", "off"], timeout=3600)
            metadata, _ = self.json_command([BUILD / "halo_container_cli", "metadata", archive])
            neural_chunks = [chunk for chunk in metadata["chunks"].values() if chunk["codec"] == 13]
            require(neural_chunks, "archive silently selected a classical lane; not neural evidence")
            verified, _ = self.json_command([BUILD / "halo_archive_cli", "verify", archive], timeout=3600)
            require(verified["ok"] is True, "neural verify failed")
            restored = self.run.path / f"{name}-restored"
            unpacked, _ = self.precise([BUILD / "halo_archive_cli", "unpack", archive, restored], timeout=3600)
            require(snapshot(expected_tree) == snapshot(restored), "neural restore mismatch")
            result[name] = {"archive_bytes": archive.stat().st_size, "classical_bytes": classical.stat().st_size,
                "required_max_archive_bytes": pass_bar, "wins": archive.stat().st_size < pass_bar,
                "pack_seconds": packed["seconds"], "unpack_seconds": unpacked["seconds"],
                "neural_payload_bytes": sum(chunk["stored_size"] for chunk in neural_chunks),
                "archive_sha256": sha256(archive), "model_sha256": MODEL_SHA, "exact": True}
        return {"status": "win" if all(row["wins"] for row in result.values()) else "unbeaten", "details": result,
                "scope": "pinned bounded B2 preflight and full pinned B10 archive; not historical full-tree B2"}

    def sync(self):
        source = ROOT / "build/autoresearch-inputs/b3_halo_versions_small/halo-versions-small"
        require(source.is_dir(), "run core lane first")
        old_tree = self.run.path / "sync-old-tree"
        shutil.copytree(source, old_tree)
        shutil.rmtree(old_tree / "v14")
        flags = ["--no-solid", "--no-index", "--no-context", "--parity", "off", "--codec", "auto"]
        old = self.reference_roundtrip("sync-old", old_tree, flags)
        new = self.reference_roundtrip("sync-new", source, flags)
        solid = self.run.roundtrip("sync-new-solid", source, SCORE_FLAGS)
        rows = {}
        for role, binary in (("before", BASELINE / "halo_sync_cli"), ("after", BUILD / "halo_sync_cli")):
            summary = self.run.path / f"{role}.hsy1sum"
            patch = self.run.path / f"{role}.hsy1pat"
            restored = self.run.path / f"{role}-reconstructed.halo"
            self.json_command([binary, "estimate", old["archive"], summary])
            self.json_command([binary, "diff", new["archive"], summary, patch])
            self.json_command([binary, "apply", old["archive"], patch, restored])
            require(restored.read_bytes() == Path(new["archive"]).read_bytes(), "sync archive bytes differ")
            checked = self.run.check_archive(f"sync-{role}-checked", source, snapshot(source), restored)
            rows[role] = {"summary_bytes": summary.stat().st_size, "patch_bytes": patch.stat().st_size,
                          "exchange_bytes": summary.stat().st_size + patch.stat().st_size,
                          "exact": checked["byte_exact"]}
        rsync_rows = {}
        if shutil.which("rsync"):
            import re
            methods = {
                "compressed-default": ["-az"],
                "compressed-zstd19": ["-az", "--compress-choice=zstd", "--compress-level=19"],
            }
            for name, options in methods.items():
                target = self.run.path / ("rsync-" + name)
                shutil.copytree(old_tree, target)
                _, stats = self.precise(["rsync", *options, "--delete", "--no-whole-file", "--stats",
                                         str(source) + "/", str(target) + "/"])
                require(snapshot(source) == snapshot(target), "rsync restore mismatch")
                report = stats.read_text()
                sent = re.search(r"Total bytes sent:\s*([\d,]+)", report)
                received = re.search(r"Total bytes received:\s*([\d,]+)", report)
                require(sent and received, "rsync wire statistics missing")
                rsync_rows[name] = int(sent[1].replace(",", "")) + int(received[1].replace(",", ""))
        rsync_bytes = min(rsync_rows.values()) if rsync_rows else None
        whole = solid["archive_bytes"]
        exchange = rows["after"]["exchange_bytes"]
        wins = exchange < whole and rsync_bytes is not None and exchange < rsync_bytes
        return {"status": "win" if wins else "unbeaten", "whole_solid_bytes": whole,
                "rsync_actual_wire_bytes": rsync_bytes, "rsync_methods": rsync_rows, "details": rows,
                "scope": "same pinned B3 v00..v13 to v00..v14, whole summary+patch; minimum of actual compressed rsync transfers; rsync moves content tree, not HALO receipts"}

    def classical_archives(self, label, source):
        """Complete, restored archives on the same path/type/content contract."""
        before = snapshot(source)
        canonical = self.run.canonical_tar(source)
        rows, unavailable = {}, []
        methods = {
            "tar.xz9e": (["xz", "--threads=1", "-9e", "-c"], ["xz", "-d", "-c"]),
            "tar.zstd19": (["zstd", "-19", "-T1", "-q", "-c"], ["zstd", "-d", "-q", "-c"]),
            "tar.gzip9": (["gzip", "-9", "-n", "-c"], ["gzip", "-d", "-c"]),
            "tar.bzip2-9": (["bzip2", "-9", "-c"], ["bzip2", "-d", "-c"]),
        }
        for name, (encoder, decoder) in methods.items():
            executable = shutil.which(encoder[0])
            if not executable:
                unavailable.append(name)
                continue
            self.run.data.setdefault("classical_tools", {})[name] = {
                "path": executable, "sha256": sha256(Path(executable))}
            _, archive = self.precise([executable, *encoder[1:]], stdin=canonical)
            _, raw_tar = self.precise([executable, *decoder[1:], archive])
            output = self.run.path / (label + "-" + name + "-out")
            output.mkdir()
            self.precise(["tar", "-C", output, "-xf", raw_tar])
            require(snapshot(output / source.name) == before, "classical stream restored tree differs")
            rows[name] = {"bytes": archive.stat().st_size, "archive": str(archive),
                          "sha256": sha256(archive), "exact": True}
        search_path = str(ROOT / "build/autoresearch-tools/bin") + os.pathsep + os.environ.get("PATH", "")
        seven = next((path for name in ("7zz", "7z", "7za") if (path := shutil.which(name, path=search_path))), None)
        archives = {"7zmx9": seven, "zip9": shutil.which("zip")}
        for name, executable in archives.items():
            if not executable:
                unavailable.append(name)
                continue
            self.run.data.setdefault("classical_tools", {})[name] = {
                "path": str(Path(executable).resolve()), "sha256": sha256(Path(executable))}
            archive = self.run.path / (label + (".7z" if name == "7zmx9" else ".zip"))
            output = self.run.path / (label + "-" + name + "-out")
            if name == "7zmx9":
                self.precise([executable, "a", "-bd", "-bb0", "-t7z", "-mx=9", "-mmt=1",
                              archive, source.name], cwd=source.parent)
                self.precise([executable, "x", "-y", "-bd", "-bb0", archive, "-o" + str(output)])
            else:
                self.precise([executable, "-q", "-9", "-r", archive, source.name], cwd=source.parent)
                with zipfile.ZipFile(archive) as packed:
                    packed.extractall(output)
            require(snapshot(output / source.name) == before, "classical container restored tree differs")
            rows[name] = {"bytes": archive.stat().st_size, "archive": str(archive),
                          "sha256": sha256(archive), "exact": True}
        require(rows, "no installed classical baseline")
        return rows, unavailable

    def compression_matrix(self):
        results = {}
        for label in ("b3", "b4"):
            halo = self.run.data["corpora"][label]
            rows, unavailable = self.classical_archives(label, Path(halo["input"]))
            best = min(rows, key=lambda name: rows[name]["bytes"])
            results[label] = {"halo_bytes": halo["archive_bytes"], "best_method": best,
                             "best_bytes": rows[best]["bytes"], "strict_win": halo["archive_bytes"] < rows[best]["bytes"],
                             "unavailable": unavailable, "baselines": rows}
        return {"status": "win" if all(row["strict_win"] for row in results.values()) else "unbeaten",
                "details": results, "scope": "fresh installed six-tool matrix; complete archives and exact restores; not POSIX preservation"}

    def images(self):
        source = ROOT / "benchmarks/corpora/images"
        halo = self.run.roundtrip("images", source, SCORE_FLAGS)
        rows, unavailable = self.classical_archives("images", source)
        reference = self.reference_roundtrip("images-reference", source, SCORE_FLAGS)
        old, _ = self.json_command([BASELINE / "halo_container_cli", "list", reference["archive"]])
        new, _ = self.json_command([BUILD / "halo_container_cli", "list", halo["archive"]])
        require(old == new, "image modality, fidelity, hashes or media-ladder metadata changed")
        metadata, _ = self.json_command([BUILD / "halo_container_cli", "metadata", halo["archive"]])
        structural = sum(chunk["codec"] == 14 for chunk in metadata["chunks"].values())
        require(structural > 0, "image lane did not exercise the structural PNG decoder")
        baselines = {name: row["bytes"] for name, row in rows.items()}
        best = min(baselines.values())
        return {"status": "win" if halo["archive_bytes"] < best else "unbeaten",
                "halo_bytes": halo["archive_bytes"], "baselines": baselines, "unavailable_tools": unavailable,
                "png_structural_chunks": structural, "media_metadata_equal": True,
                "details": {"halo": halo, "baselines": rows},
                "scope": "local exact eight-image corpus; all installed opponents restored; not missing versioned PPM experiment"}

    def search(self):
        # The historical B5 byte snapshots are missing: use an explicitly new,
        # pinned-by-manifest mixed fixture for differential semantics, not B5 claims.
        baseline = BASELINE / "halo_container_cli"
        require(baseline.is_file(), "missing independently built baseline query executable")
        source = query_fixture(self.run.path / "search-input")
        indexed = self.reference_roundtrip("search-indexed", source,
            ["--index", "--no-context", "--parity", "off", "--no-solid", "--codec", "auto"])
        rows = []
        for query in ("memory corruption", "archive", "zzzzhalonotpresent"):
            for limit in (0, 1, 5):
                for extra in ([], ["--no-hrr"]):
                    old, old_t = self.json_command([baseline, "query", indexed["archive"], query, "--limit", limit, *extra])
                    new, new_t = self.json_command([BUILD / "halo_container_cli", "query", indexed["archive"], query, "--limit", limit, *extra])
                    for key in ("results", "hrr_results", "extraction_required"):
                        require(old.get(key) == new.get(key), f"semantic/lexical result mismatch: {query}, {limit}, {extra}, {key}")
                    rows.append({"query": query, "limit": limit, "lexical_only": bool(extra),
                                 "before_bytes": old["bytes_consulted"]["total"], "after_bytes": new["bytes_consulted"]["total"],
                                 "before_seconds": old_t["seconds"], "after_seconds": new_t["seconds"]})
        return {"exact_result_equivalence": True, "details": rows,
                "scope": "new mixed-fixture differential; corrected footer reread accounting can increase reported totals; not original B5"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", required=True, choices=("core", "neural", "sync", "search", "images"))
    args = parser.parse_args()
    suite = Suite(args.lane)
    if args.lane == "core":
        suite.case("B3-B4-B8-B9", suite.core)
        suite.case("B6-wallclock", suite.wallclock)
        suite.case("B3-B4-classical-matrix", suite.compression_matrix)
    else:
        suite.case(args.lane, getattr(suite, args.lane))
    statuses = [value["status"] for value in suite.run.data["cases"].values()]
    suite.run.data["status"] = "fail" if "fail" in statuses else "unbeaten" if "unbeaten" in statuses else "passed"
    suite.run.data["missing_historical_prerequisites"] = [
        "B5 original small/big source snapshots or revision+complete manifest",
        "B7 original seven-file Braindrop MEG metadata tree and hashes",
        "B7 exact custom Qwen3.5-9B Q1_0 GGUF and authoritative identity",
        "Original versioned PPM files and version/order manifest",
        "Historical full-tree B2 input pin and acceptance contract",
    ]
    suite.run.save()
    print(f"ASI results_json={suite.run.result.relative_to(ROOT)}", flush=True)
    return 1 if suite.run.data["status"] == "fail" else 2 if suite.run.data["status"] == "unbeaten" else 0


if __name__ == "__main__":
    raise SystemExit(main())
