#!/usr/bin/env python3
"""Exercise old archives and compare native/reference auto packs (tooling only)."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive_cli", type=Path)
    parser.add_argument("metadata_cli", type=Path)
    parser.add_argument("reference_archive_cli", type=Path)
    parser.add_argument("reference_metadata_cli", type=Path)
    parser.add_argument("--corpora", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    report = {"legacy_archives": [], "auto_packs": {}}
    cpus = set(sorted(os.sched_getaffinity(0))[:2])

    def run(command):
        start = time.monotonic()
        proc = subprocess.run([str(x) for x in command], check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True,
                              preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        return proc.stdout, time.monotonic() - start

    def snapshot(tree):
        entries = {}
        for p in tree.rglob("*"):
            if p.is_dir():
                entries[str(p.relative_to(tree))] = {"type": "directory"}
            elif p.is_file():
                entries[str(p.relative_to(tree))] = {"type": "file", "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            else:
                raise AssertionError("unexpected output path type: " + str(p))
        return entries

    def file_count(entries):
        return sum(entry["type"] == "file" for entry in entries.values())

    def verify_unpack(cli, archive, output):
        verified, _ = run([cli, "verify", archive])
        assert json.loads(verified)["ok"] is True
        run([cli, "unpack", archive, output])
        return snapshot(output)

    with tempfile.TemporaryDirectory(prefix="halo-lzma-archive-") as tmp:
        tmp = Path(tmp)
        for archive in (root / "tests/fixtures/lzma").glob("*.halo"):
            old = verify_unpack(args.reference_archive_cli, archive, tmp / (archive.stem + "-reference"))
            new = verify_unpack(args.archive_cli, archive, tmp / (archive.stem + "-native"))
            assert new == old
            report["legacy_archives"].append({"name": archive.name, "bytes": archive.stat().st_size,
                                              "files": file_count(new), "original_bytes_exact": True})
        if args.corpora:
            pins = json.loads((root / "benchmarks/corpora/PINNED.json").read_text())["corpora"]
            for corpus in ["b3_halo_versions_small", "b4_docs_json_corpus"]:
                parent = tmp / corpus
                parent.mkdir()
                subprocess.run(["tar", "-xJf", str(root / "benchmarks/corpora/gen/assets" / (corpus + ".tar.xz")),
                                "-C", str(parent)], check=True)
                tree = parent / pins[corpus]["tree_name"]
                tree.chmod(0o775)
                expected = snapshot(tree)
                results = {}
                for label, cli, metadata_cli in [
                    ("reference", args.reference_archive_cli, args.reference_metadata_cli),
                    ("native", args.archive_cli, args.metadata_cli),
                ]:
                    archive = tmp / (corpus + "-" + label + ".halo")
                    _, seconds = run([cli, "pack", tree, archive, "--no-index", "--no-context",
                                      "--parity", "off", "--solid", "--codec", "auto"])
                    metadata, _ = run([metadata_cli, "metadata", archive])
                    metadata = json.loads(metadata)
                    chunks = metadata["chunks"].values()
                    counts = Counter(chunk["codec"] for chunk in chunks)
                    payload_bytes = Counter()
                    for chunk in chunks:
                        payload_bytes[chunk["codec"]] += chunk["stored_size"]
                    restored = verify_unpack(args.archive_cli, archive, tmp / (corpus + "-" + label + "-restored"))
                    assert restored == expected
                    results[label] = {
                        "archive_bytes": archive.stat().st_size, "pack_seconds": seconds,
                        "chosen_chunk_codecs": dict(counts), "chosen_codec_payload_bytes": dict(payload_bytes),
                        "xz_chunk_count": sum(counts[c] for c in [8, 9, 10, 14]),
                        "solid_files_v2_section_codec": metadata.get("layout", {}).get("sections", {}).get("solid_files_v2", {}).get("codec"),
                        "file_count": file_count(restored), "original_bytes_exact": True,
                    }
                results["archive_delta_bytes"] = results["native"]["archive_bytes"] - results["reference"]["archive_bytes"]
                results["archive_delta_percent"] = (results["native"]["archive_bytes"] / results["reference"]["archive_bytes"] - 1) * 100
                report["auto_packs"][corpus] = results
    report["measurement"] = "Shared machine; both reference and native processes restricted to the same two available CPUs; timings are wall-clock."
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
