#!/usr/bin/env python3
"""Real query/sync boundaries and retained B8 recovery, with exact artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import hillclimb_suite as hs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", help="repeatable exact case name")
    parser.add_argument("--before-dictionary", type=Path, help="optional pre-prefix sync executable for failing-before proof")
    parser.add_argument("--before-expansion", type=Path, help="optional greedy-expansion sync executable for failing-before proof")
    parser.add_argument("--before-literal", type=Path, help="optional strict-probe sync executable for failing-before proof")
    args = parser.parse_args()
    suite = hs.Suite("edges")
    root, cli, query, sync = suite.run.path, hs.BUILD / "halo_archive_cli", hs.BUILD / "halo_container_cli", hs.BUILD / "halo_sync_cli"
    suite.run.data["edge_commands"] = []

    def rejected(argv, expected=1):
        result = subprocess.run(list(map(str, argv)), cwd=hs.ROOT, env=suite.run.env,
                                capture_output=True, timeout=120)
        number = len(suite.run.data["edge_commands"])
        prefix = root / f"rejection-{number:03d}"
        prefix.with_suffix(".stdout").write_bytes(result.stdout)
        prefix.with_suffix(".stderr").write_bytes(result.stderr)
        suite.run.data["edge_commands"].append({"argv": list(map(str, argv)),
            "returncode": result.returncode, "expected_returncode": expected,
            "stdout": str(prefix.with_suffix(".stdout")),
            "stderr": str(prefix.with_suffix(".stderr"))})
        suite.run.save()
        hs.require(result.returncode == expected,
                   f"operation did not fail cleanly with exit {expected}: {argv}, got {result.returncode}")

    def paged_query():
        source = root / "paged-input"
        docs = source / "docs"
        docs.mkdir(parents=True)
        for i in range(600):
            text = ("memory corruption" if i % 3 == 0 else "archive integrity")
            text += f" document {i:06d} " + hashlib.shake_256(str(i).encode()).hexdigest(512) + "\n"
            (docs / f"{i:06d}.md").write_text(text)
        shutil.copyfile(docs / "000000.md", docs / "duplicate.md")
        (docs / "δelta-🧪.md").write_text("memory corruption unicode path\n")
        (docs / "multichunk.md").write_text("".join(
            f"memory corruption record {i:07d} archive integrity\n" for i in range(16000)))
        (source / "budget.bin").write_bytes(hashlib.shake_256(b"edge query budget").digest(65536))
        archive = suite.reference_roundtrip("paged", source,
            ["--index", "--no-context", "--parity", "off", "--no-solid", "--codec", "auto"])["archive"]
        metadata, _ = suite.json_command([query, "metadata", archive])
        hs.require(metadata["manifest"]["files_section"]["codec"] == "halo-manifest1", "MAN1 path was not exercised")
        hs.require(metadata["manifest"]["file_count"] > 512, "fixture did not cross record pages")
        rows = []
        for mode, suffix in (("query", []), ("query", ["--no-hrr"]), ("search", ["--hrr"])):
            for term in ("memory corruption", "archive integrity", "zzzzhalonotpresent"):
                for limit in (0, 1, 5):
                    args = [mode, archive, term, "--limit", limit, *suffix]
                    old, old_t = suite.json_command([hs.BASELINE / "halo_container_cli", *args])
                    new, new_t = suite.json_command([query, *args])
                    if isinstance(old, list):
                        hs.require(old == new, f"search result mismatch: {args}")
                    else:
                        for key in ("results", "hrr_results", "extraction_required"):
                            hs.require(old.get(key) == new.get(key), f"query mismatch: {args}, {key}")
                    rows.append({"mode": mode, "suffix": suffix, "query": term, "limit": limit,
                        "before_seconds": old_t["seconds"], "after_seconds": new_t["seconds"],
                        "before_bytes": old.get("bytes_consulted") if isinstance(old, dict) else None,
                        "after_bytes": new.get("bytes_consulted") if isinstance(new, dict) else None})
        return {"files": metadata["manifest"]["file_count"], "entries": len(hs.snapshot(source)),
                "exact_result_equivalence": True, "details": rows,
                "scope": "new deterministic >512-record, deduplicated, multi-chunk and Unicode fixture; not original B5"}

    fixtures = {}

    def sync_features():
        old_tree, new_tree = root / "sync-old-input", root / "sync-new-input"
        hs.query_fixture(old_tree)
        shutil.copytree(old_tree, new_tree)
        (new_tree / "docs/needle.md").write_text("memory corruption changed archive payload\n")
        (new_tree / "added.md").write_text("new exact file\n")
        flags = ["--index", "--context", "--parity", "on", "--no-solid", "--codec", "auto"]
        old = Path(suite.run.roundtrip("feature-old", old_tree, flags)["archive"])
        new = Path(suite.run.roundtrip("feature-new", new_tree, flags)["archive"])
        summary, patch, restored = root / "features.sum", root / "features.patch", root / "features-restored.halo"
        suite.json_command([sync, "estimate", old, summary])
        receipt, _ = suite.json_command([sync, "diff", new, summary, patch, "--force-cells", 1])
        hs.require(receipt["fallback"] == "full-sorted-list", "forced undersized IBLT did not exercise fallback")
        suite.json_command([sync, "apply", old, patch, restored])
        hs.require(new.read_bytes() == restored.read_bytes(), "indexed/parity/context archive differs")
        suite.run.check_archive("features-restored", new_tree, hs.snapshot(new_tree), restored)
        metadata, _ = suite.json_command([query, "metadata", new])
        hs.require(metadata["integrity"]["recovery"]["enabled"], "parity not enabled")
        before, _ = suite.json_command([query, "query", new, "memory corruption"])
        after, _ = suite.json_command([query, "query", restored, "memory corruption"])
        hs.require(before["results"] == after["results"] and before["hrr_results"] == after["hrr_results"], "reconstructed query differs")
        fixtures.update(old=old, new=new, summary=summary, patch=patch)
        return {"exact_archive": True, "exact_tree": True, "forced_fallback": True, "query_equivalent": True}

    def malformed():
        hs.require(fixtures, "sync feature prerequisite failed")
        patch_bytes = fixtures["patch"].read_bytes()
        variants = {"truncated-header": patch_bytes[:39], "truncated-frame": patch_bytes[:-1],
                    "old-version": b"HSY1PAT1" + patch_bytes[8:],
                    "corrupted-payload": patch_bytes[:-1] + bytes([patch_bytes[-1] ^ 255])}
        for label, data in variants.items():
            path, output = root / (label + ".patch"), root / (label + ".halo")
            path.write_bytes(data)
            output.write_bytes(b"existing destination must survive")
            rejected([sync, "apply", fixtures["old"], path, output])
            hs.require(output.read_bytes() == b"existing destination must survive", "failed apply changed existing destination")
        rejected([sync, "apply", fixtures["new"], fixtures["patch"], root / "wrong-old.halo"])
        return {"rejected_cases": list(variants) + ["wrong-old-archive"], "existing_destinations_preserved": True}

    def aliases():
        hs.require(fixtures, "sync feature prerequisite failed")
        old = root / "alias-old.halo"
        shutil.copyfile(fixtures["old"], old)
        before = old.read_bytes()
        output = root / "alias-output.halo"
        Path(str(output) + ".tmp").hardlink_to(old)
        # A stale predictable temporary-file alias must never truncate an input.
        suite.json_command([sync, "apply", old, fixtures["patch"], output])
        hs.require(output.read_bytes() == fixtures["new"].read_bytes(), "exclusive temporary output differs")
        hs.require(old.read_bytes() == before, "temporary hardlink truncated old input")
        hardlink, symlink = root / "output-hardlink.halo", root / "output-symlink.halo"
        hardlink.hardlink_to(old)
        symlink.symlink_to(old)
        for alias in (hardlink, symlink, old.parent / "." / old.name):
            rejected([sync, "apply", old, fixtures["patch"], alias])
            hs.require(old.read_bytes() == before, "output alias damaged old input")
        return {"input_preserved": True, "temporary_alias_ignored": True, "output_aliases_rejected": 3}

    def sync_boundary(label, old_tree, new_tree, before=None):
        flags = ["--no-index", "--no-context", "--no-solid", "--parity", "off", "--codec", "zstd"]
        old = suite.reference_roundtrip(label + "-old", old_tree, flags)["archive"]
        new = suite.reference_roundtrip(label + "-new", new_tree, flags)["archive"]
        if before:
            summary, patch = root / (label + "-before.sum"), root / (label + "-before.patch")
            suite.json_command([before, "estimate", old, summary])
            rejected([before, "diff", new, summary, patch])
        summary, patch, restored = (root / (label + suffix) for suffix in (".sum", ".patch", "-restored.halo"))
        suite.json_command([sync, "estimate", old, summary])
        receipt, _ = suite.json_command([sync, "diff", new, summary, patch])
        suite.json_command([sync, "apply", old, patch, restored])
        hs.require(Path(new).read_bytes() == restored.read_bytes(), f"{label} archive differs")
        suite.run.check_archive(label + "-restored", new_tree, hs.snapshot(new_tree), restored)
        return {"exact_archive_and_tree": True, "exchange_bytes": summary.stat().st_size + patch.stat().st_size,
                "before_binary_sha256": hs.sha256(before) if before else None,
                "before_rejected": bool(before), "details": receipt["extents"]}

    def dictionary_magic():
        source = root / "dictionary-magic-input"
        source.mkdir()
        (source / "trained-dictionary-magic.bin").write_bytes(bytes.fromhex("37a430ec") + bytes(16384))
        return sync_boundary("dictionary-magic", source, source, args.before_dictionary)

    def expansion_budget():
        old, new = root / "expansion-old-input", root / "expansion-new-input"
        old.mkdir()
        new.mkdir()
        (old / "old.txt").write_text("old content\\n")
        with (new / "a-zero.bin").open("wb") as stream:
            stream.truncate(256 * 1024 * 1024)
        (new / "b-remaining.txt").write_text("a nonempty trailing extent must survive\\n")
        return sync_boundary("expansion-budget", old, new, args.before_expansion)

    def encrypted_sync():
        old, new = root / "encrypted-old-input", root / "encrypted-new-input"
        old.mkdir()
        new.mkdir()
        (old / "file.bin").write_bytes(bytes(range(256)) * 64)
        (new / "file.bin").write_bytes(bytes(range(255, -1, -1)) * 64)
        (new / "added.txt").write_text("encrypted exact addition\\n")
        password = ["--password", "public-test-fixture-not-a-secret"]
        archives = []
        for label, source in (("old", old), ("new", new)):
            archive, output = root / ("encrypted-" + label + ".halo"), root / ("encrypted-" + label + "-out")
            suite.precise([cli, "pack", source, archive, "--no-index", "--no-context", "--no-solid",
                                "--parity", "on", *password])
            verified, _ = suite.json_command([cli, "verify", archive, *password])
            hs.require(verified["ok"], "encrypted archive verification failed")
            suite.precise([cli, "unpack", archive, output, *password])
            hs.require(hs.snapshot(source) == hs.snapshot(output), "encrypted archive restore differs")
            archives.append(archive)
        summary, patch, restored = root / "encrypted.sum", root / "encrypted.patch", root / "encrypted-restored.halo"
        suite.json_command([sync, "estimate", archives[0], summary])
        suite.json_command([sync, "diff", archives[1], summary, patch])
        suite.json_command([sync, "apply", archives[0], patch, restored])
        hs.require(restored.read_bytes() == archives[1].read_bytes(), "encrypted sync archive differs")
        output = root / "encrypted-restored-out"
        suite.precise([cli, "unpack", restored, output, *password])
        hs.require(hs.snapshot(output) == hs.snapshot(new), "encrypted sync restore differs")
        return {"exact_archive_and_tree": True, "password_not_required_for_sync": True}

    def literal_metadata():
        source = hs.query_fixture(root / "literal-metadata-input")
        original = Path(suite.run.roundtrip("literal-metadata-base", source,
            ["--no-index", "--no-context", "--parity", "off", "--no-solid", "--codec", "auto"])["archive"])
        metadata, _ = suite.json_command([query, "metadata", original])
        prefix = original.read_bytes()[:metadata.pop("_metadata_offset")]
        metadata["opaque_extension"] = {"message": "preserve ☃ exactly", "large_integer": 2**60 + 7}
        rows = []
        for label in ("legacy", "slim-v3"):
            metadata["layout"]["metadata_codec"] = label
            raw = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            target = root / ("literal-" + label + ".halo")
            target.write_bytes(prefix + raw + len(raw).to_bytes(8, "big") + b"HALOFOOT")
            checked, _ = suite.json_command([cli, "verify", target])
            hs.require(checked["ok"], "raw JSON archive is not otherwise readable")
            if args.before_literal:
                summary, patch = root / ("before-" + label + ".sum"), root / ("before-" + label + ".patch")
                suite.json_command([args.before_literal, "estimate", original, summary])
                rejected([args.before_literal, "diff", target, summary, patch])
            summary, patch, restored = (root / ("literal-" + label + suffix) for suffix in (".sum", ".patch", "-restored.halo"))
            suite.json_command([sync, "estimate", original, summary])
            suite.json_command([sync, "diff", target, summary, patch])
            suite.json_command([sync, "apply", original, patch, restored])
            hs.require(target.read_bytes() == restored.read_bytes(), "opaque raw metadata bytes changed")
            suite.run.check_archive("literal-" + label, source, hs.snapshot(source), restored)
            observed, _ = suite.json_command([query, "metadata", restored])
            hs.require(observed["opaque_extension"] == metadata["opaque_extension"], "unknown metadata fields changed")
            hs.require(observed["layout"]["metadata_codec"] == label, "declared legacy metadata label changed")
            rows.append({"declared_codec": label, "exact_archive_tree_and_extension": True})
        return {"details": rows, "before_rejected": bool(args.before_literal)}

    def retained_recovery():
        source = hs.ROOT / "build/b8-recovery-2026-07-10/corpus"
        witness = source.parent / "a.halo"
        if not source.is_dir() or not witness.is_file():
            return {"status": "unavailable", "required": str(source.parent),
                    "scope": "original retained B8 input and archive witness, not a generated replacement"}
        before = hs.snapshot(source)
        expected = {"README.md": 11708, "docs/spec.md": 18498, "data.bin": 65536}
        hs.require({name: row["bytes"] for name, row in before.items() if row["type"] == "file"} == expected,
                   "retained B8 corpus sizes differ")
        suite.run.check_archive("b8-old-witness", source, before, witness)
        packed = suite.run.roundtrip("b8-fresh", source, ["--parity", "--no-context"])
        archive = Path(packed["archive"])
        metadata, _ = suite.json_command([query, "metadata", archive])
        fault = archive.stat().st_size // 3
        hs.require(any(c["offset"] <= fault < c["offset"] + c["stored_size"] for c in metadata["chunks"].values()),
                   "relative B8 fault is no longer inside a chunk")
        damaged = root / "b8-damaged.halo"
        data = bytearray(archive.read_bytes())
        data[fault] ^= 1
        damaged.write_bytes(data)
        invalid, _ = suite.run.json_command([cli, "verify", damaged], expected=1)
        hs.require(invalid["ok"] is False and invalid["errors"], "B8 fault not detected")
        repaired = root / "b8-repaired.halo"
        recovered, _ = suite.json_command([cli, "recover", damaged, repaired])
        hs.require(recovered["verify"]["ok"] and not recovered["unresolved_groups"], "B8 recovery failed")
        hs.require(repaired.read_bytes() == archive.read_bytes(), "B8 repair archive differs")
        suite.run.check_archive("b8-repaired", source, before, repaired)
        canonical = suite.run.canonical_tar(source)
        _, control = suite.precise(["xz", "--threads=1", "-9", "-c"], stdin=canonical)
        clean_out = root / "b8-control-clean"
        clean_out.mkdir()
        suite.precise(["tar", "-xJf", control, "-C", clean_out])
        hs.require(hs.snapshot(clean_out / source.name) == before, "clean classical control differs")
        bad_control, partial = root / "b8-control-damaged.tar.xz", root / "b8-control-partial"
        data = bytearray(control.read_bytes())
        data[len(data) // 3] ^= 1
        bad_control.write_bytes(data)
        partial.mkdir()
        rejected(["tar", "-xJf", bad_control, "-C", partial], expected=2)
        after = hs.snapshot(partial / source.name) if (partial / source.name).is_dir() else {}
        hs.require(after != before, "damaged classical control unexpectedly restored exact tree")
        return {"source": before, "historical_witness_sha256": hs.sha256(witness),
                "halo_bytes": archive.stat().st_size, "classical_bytes": control.stat().st_size,
                "relative_fault": "floor(archive_bytes/3), XOR1", "exact_repair": True,
                "classical_rejected": True, "classical_byte_exact_files": sum(
                    row["type"] == "file" and after.get(name) == row for name, row in before.items()),
                "scope": "retained original three-file B8 fixture, checked against its prior archive witness"}

    def singleton_parity():
        rows = []
        for count in (1, 5):
            label = f"parity-{count}"
            source = root / (label + "-input")
            source.mkdir()
            for i in range(count):
                (source / f"part-{i}.bin").write_bytes(hashlib.shake_256(
                    f"singleton parity {i}".encode()).digest(1024))
            packed = suite.run.roundtrip(label, source,
                ["--no-index", "--no-context", "--no-solid", "--parity", "on", "--codec", "raw"])
            archive = Path(packed["archive"])
            metadata, _ = suite.json_command([query, "metadata", archive])
            covered = [h for group in metadata["integrity"]["recovery"]["groups"] for h in group["chunks"]]
            hs.require(sorted(covered) == sorted(metadata["chunk_order"]),
                       "parity does not cover every stored chunk exactly once")
            tail = metadata["chunks"][metadata["chunk_order"][-1]]
            data = bytearray(archive.read_bytes())
            data[tail["offset"] + tail["stored_size"] // 2] ^= 1
            damaged, repaired = root / (label + "-bad.halo"), root / (label + "-repaired.halo")
            damaged.write_bytes(data)
            invalid, _ = suite.run.json_command([cli, "verify", damaged], expected=1)
            hs.require(not invalid["ok"] and invalid["errors"], "singleton damage was not detected")
            receipt, _ = suite.json_command([cli, "recover", damaged, repaired])
            hs.require(receipt["verify"]["ok"] and not receipt["unresolved_groups"] and
                       repaired.read_bytes() == archive.read_bytes(), "singleton repair differs")
            suite.run.check_archive(label + "-repaired", source, hs.snapshot(source), repaired)
            rows.append({"chunks": len(metadata["chunk_order"]), "tail_repaired_byte_exact": True})
        return {"details": rows, "scope": "one-chunk archive and five-chunk archive with trailing singleton"}

    def image_capabilities():
        source = hs.ROOT / "benchmarks/corpora/images"
        before = hs.snapshot(source)
        previews, recoveries = 0, 0
        for encrypted in (False, True):
            label = "png-encrypted" if encrypted else "png-indexed"
            password = ["--password", "public-image-fixture-not-a-secret"] if encrypted else []
            archive = root / (label + ".halo")
            suite.precise([cli, "pack", source, archive, "--solid", "--codec", "auto",
                           "--no-context", "--parity", "on",
                           "--no-index" if encrypted else "--index", *password])
            metadata, _ = suite.json_command([query, "metadata", archive])
            chunks = [c for c in metadata["chunks"].values() if c["codec"] == 14]
            hs.require(chunks, "image capability fixture did not exercise codec14")
            verified, _ = suite.json_command([cli, "verify", archive, *password])
            hs.require(verified["ok"] and verified["files"] == 8, "image verification differs")
            for path in sorted(source.iterdir()):
                if not path.is_file():
                    continue
                output = root / (label + "-L4") / path.name
                receipt, _ = suite.json_command([cli, "preview", archive, path.name, output,
                                                "--level", "L4", *password])
                hs.require(receipt["exact_original"] and output.read_bytes() == path.read_bytes(),
                           "L4 image is not the original byte stream")
                previews += 1
            for level in ("L0", "L1", "L2", "L3"):
                output = root / (label + "-" + level + ".png")
                rejected([cli, "preview", archive, "gradient.png", output,
                          "--level", level, *password])
                hs.require(not output.exists(), "unsupported preview created an invented image")
            if not encrypted:
                for suffix in ([], ["--no-hrr"]):
                    receipt, _ = suite.json_command([query, "query", archive, "gradient", "--limit", "8", *suffix])
                    hs.require(not receipt["extraction_required"] and
                               "gradient.png" in {hit["path"] for hit in receipt["results"]},
                               "indexed solid PNG path is not queryable")
            damaged = root / (label + "-damaged.halo")
            data = bytearray(archive.read_bytes())
            chunk = chunks[0]
            data[chunk["offset"] + chunk["stored_size"] // 2] ^= 1
            damaged.write_bytes(data)
            invalid, _ = suite.run.json_command([cli, "verify", damaged, *password], expected=1)
            hs.require(not invalid["ok"] and invalid["errors"], "damaged PNG payload was accepted")
            repaired = root / (label + "-repaired.halo")
            receipt, _ = suite.json_command([cli, "recover", damaged, repaired, *password])
            hs.require(receipt["verify"]["ok"] and not receipt["unresolved_groups"] and
                       repaired.read_bytes() == archive.read_bytes(), "PNG parity repair differs")
            output = root / (label + "-repaired-out")
            suite.precise([cli, "unpack", repaired, output, *password])
            hs.require(hs.snapshot(output) == before, "repaired image tree differs")
            recoveries += 1
        return {"l4_exact_files": previews, "exact_parity_repairs": recoveries,
                "indexed_path_queries": 2, "unsupported_preview_levels_rejected": 8,
                "scope": "codec14 solid images with index, parity and password encryption; exact L4, never generated previews"}

    def tiny_full_index():
        for name in ("halo_cli", "halo_bench_search"):
            shutil.copy2(hs.ROOT / "build/autoresearch-native" / name, hs.BUILD / name)
        suite.run.data["tiny_index_binaries"] = {
            name: hs.sha256(hs.BUILD / name) for name in ("halo_cli", "halo_bench_search")}
        report = root / "native-search.json"
        suite.precise([hs.BUILD / "halo_bench_search", "--json", report,
                       "--md", root / "native-search.md"])
        receipt = json.loads(report.read_text())
        hs.require(receipt["verified"] and receipt["native_paths"] == receipt["scan_paths"],
                   "unchanged native demo does not match its full-scan baseline")
        source = root / "floor-order-input"
        source.mkdir()
        (source / "wanted.txt").write_text("needle must remain findable\n")
        settings = (
            ["--profile", "dataset", "--index-budget-floor", "4096"],
            ["--index-budget-floor", "4096", "--profile", "dataset"],
            ["--index-budget-floor", "18446744073709551615"],
        )
        for i, flags in enumerate(settings):
            archive = root / f"floor-order-{i}.halo"
            suite.precise([cli, "pack", source, archive, "--index", "--no-context",
                           "--parity", "off", *flags])
            response, _ = suite.json_command([query, "query", archive, "needle", "--no-hrr"])
            hs.require([hit["path"] for hit in response["results"]] == ["wanted.txt"],
                       "explicit index floor lost to profile defaults or integer overflow")
            output = root / f"floor-order-{i}-out"
            suite.precise([cli, "unpack", archive, output])
            hs.require(hs.snapshot(output) == hs.snapshot(source), "floor option changed archived bytes")
        output = root / "floor-invalid.halo"
        output.write_bytes(b"existing destination must survive")
        bad_values = ("-1", "+4096", "4096x", " 4096", "", "18446744073709551616")
        for value in bad_values:
            rejected([cli, "pack", source, output, "--index-budget-floor", value])
            hs.require(output.read_bytes() == b"existing destination must survive",
                       "invalid index-floor argument modified existing output")
        rejected([cli, "pack", source, output, "--index-budget-floor"])
        hs.require(output.read_bytes() == b"existing destination must survive",
                   "missing index-floor value modified existing output")
        return {"native_demo": receipt, "profile_order_and_uint64_boundary_cases": 3,
                "invalid_arguments_rejected": len(bad_values) + 1,
                "scope": "unchanged tiny demo with explicit 4KiB floor, not original B5 or a <1% read claim"}

    def signed_sync():
        source = hs.ROOT / "benchmarks/corpora/images"
        base = Path(suite.run.roundtrip("signing-base", source, hs.SCORE_FLAGS)["archive"])
        key, signed = root / "ephemeral-test-key.pem", root / "signed-images.halo"
        suite.precise(["openssl", "genpkey", "-algorithm", "ED25519", "-out", key])
        try:
            signature, _ = suite.json_command([cli, "sign", base, signed, "--private-key", key])
        finally:
            key.unlink(missing_ok=True)
        hs.require(signature["signature_count"] == 1, "signed archive has no unique test signature")
        verified, _ = suite.json_command([cli, "verify", signed])
        hs.require(verified["ok"], "fresh embedded Ed25519 signature is invalid")
        summary, patch, restored = root / "signed.sum", root / "signed.patch", root / "signed-restored.halo"
        suite.json_command([sync, "estimate", base, summary])
        suite.json_command([sync, "diff", signed, summary, patch])
        suite.json_command([sync, "apply", base, patch, restored])
        hs.require(restored.read_bytes() == signed.read_bytes(), "sync changed signed metadata bytes")
        suite.run.check_archive("signed-restored", source, hs.snapshot(source), restored)
        metadata, _ = suite.json_command([query, "metadata", signed])
        prefix = signed.read_bytes()[:metadata.pop("_metadata_offset")]
        label = metadata["layout"]["metadata_codec"]
        metadata["layout"]["metadata_codec"] = "json" if label != "json" else "zlib-dict1"
        raw = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        tampered = root / "signature-metadata-tampered.halo"
        tampered.write_bytes(prefix + raw + len(raw).to_bytes(8, "big") + b"HALOFOOT")
        invalid, _ = suite.run.json_command([cli, "verify", tampered], expected=1)
        hs.require(not invalid["ok"] and invalid["errors"], "signature accepted changed metadata")
        return {"embedded_signature_valid": True, "sync_archive_and_tree_exact": True,
                "metadata_tampering_rejected": True, "ephemeral_private_key_removed": not key.exists(),
                "scope": "real Ed25519 signature and literal signed-footer sync; not an external trust-store claim"}

    operations = {
        "paged-query": paged_query, "sync-features": sync_features,
        "sync-malformed": malformed, "sync-input-alias": aliases,
        "dictionary-magic": dictionary_magic, "expansion-budget": expansion_budget,
        "encrypted-sync": encrypted_sync, "retained-B8-recovery": retained_recovery,
        "literal-metadata": literal_metadata, "singleton-parity": singleton_parity,
        "image-capabilities": image_capabilities, "tiny-full-index": tiny_full_index,
        "signed-sync": signed_sync,
    }
    if args.only:
        hs.require(set(args.only) <= operations.keys(), "unknown case in --only")
    suite.run.data["edge_script_sha256"] = hs.sha256(Path(__file__))

    for name, operation in operations.items():
        if args.only and name not in args.only:
            continue
        suite.case(name, operation)
    failed = any(case["status"] == "fail" for case in suite.run.data["cases"].values())
    unavailable = any(case["status"] == "unavailable" for case in suite.run.data["cases"].values())
    suite.run.data["status"] = "fail" if failed else "unavailable" if unavailable else "pass"
    suite.run.save()
    print(f"ASI results_json={suite.run.result.relative_to(hs.ROOT)}", flush=True)
    return 1 if failed else 2 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
