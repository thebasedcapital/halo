#!/usr/bin/env python3
"""In-place ("hatch") unpack: correctness, space plan, refusals, and crash + resume.

Usage: test_hatch.py HALO_ARCHIVE_CLI
"""
import filecmp
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CLI = sys.argv[1]


def run(*args, check=True):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise AssertionError(f"{args} failed: {result.stderr.strip()}")
    return result


def same_tree(a, b):
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(Path(a) / d, Path(b) / d) for d in cmp.common_dirs)


def make_source(root: Path):
    rng = random.Random(7)
    (root / "nested" / "deeper").mkdir(parents=True)
    (root / "empty-dir").mkdir()
    (root / "empty.txt").write_bytes(b"")
    (root / "every-byte.bin").write_bytes(bytes(range(256)) * 64)
    # Incompressible blobs make the archive large, which is where in-place matters.
    for i in range(12):
        (root / f"blob{i}.bin").write_bytes(rng.randbytes(700_000 + i * 1000))
    text = "".join(f"line {i}: the quick brown fox {i * 7 % 13}\n" for i in range(40_000)).encode()
    (root / "nested" / "log.txt").write_bytes(text)
    (root / "nested" / "deeper" / "copy-of-log.txt").write_bytes(text)  # exercises dedup aliases
    (root / "nested" / "deeper" / "unicode-ünï.txt").write_bytes("héllo wörld\n".encode() * 500)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        src.mkdir()
        make_source(src)
        master = tmp / "master.halo"
        run("pack", src, master, "--profile", "hot", "--no-index", "--no-context", "--parity", "off")

        plan = json.loads(run("check", master, "-o", tmp / "out", "--keep-free", "0").stdout)
        assert plan["same_filesystem"] is True, plan
        assert plan["in_place_needs_bytes"] < plan["standard_unpack_needs_bytes"], plan
        assert plan["in_place_needs_bytes"] + plan["archive_bytes"] >= plan["output_bytes"], plan
        print("ok check plan:", {k: plan[k] for k in ("archive_bytes", "output_bytes", "in_place_needs_bytes", "standard_unpack_needs_bytes")})

        # Refuses a non-empty output directory without touching the archive.
        busy = tmp / "busy"
        busy.mkdir()
        (busy / "x").write_text("x")
        archive = tmp / "a.halo"
        shutil.copy(master, archive)
        refused = run("unpack", archive, busy, "--in-place", "-y", "--keep-free", "0", check=False)
        assert refused.returncode != 0 and archive.stat().st_size == master.stat().st_size, refused.stderr
        print("ok refuses non-empty output, archive untouched")

        # Clean run.
        out = tmp / "out"
        report = json.loads(run("unpack", archive, out, "--in-place", "-y", "--keep-free", "0").stdout)
        assert report["archive_removed"] and report["logical_root_ok"] is True, report
        assert not archive.exists() and not Path(str(archive) + "-hatch").exists()
        assert same_tree(src, out)
        print("ok in-place unpack byte-identical, archive and journal removed")

        # Crash at several points, optionally twice, then resume.
        for delay, second in ((0.05, None), (0.15, None), (0.3, 0.05), (0.6, 0.1)):
            archive = tmp / "c.halo"
            out = tmp / "crash-out"
            shutil.rmtree(out, ignore_errors=True)
            shutil.copy(master, archive)
            cmd = [CLI, "unpack", str(archive), str(out), "--in-place", "-y", "--keep-free", "0"]
            for pause in (delay, second):
                if pause is None or not archive.exists():
                    continue
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(pause)
                if proc.poll() is None:
                    proc.send_signal(signal.SIGKILL)
                proc.wait()
            if archive.exists() and Path(str(archive) + "-hatch").exists():
                blocked = run("unpack", archive, tmp / "elsewhere", check=False)
                assert blocked.returncode != 0 and "unfinished" in blocked.stderr, blocked.stderr
            journal = Path(str(archive) + "-hatch")
            if archive.exists() or journal.exists():
                final = subprocess.run(cmd, capture_output=True, text=True)
                assert final.returncode == 0, final.stderr
            else:
                print(f"  (run finished before the kill at {delay}s)")
            assert not archive.exists() and not journal.exists()
            assert same_tree(src, out), f"mismatch after crash at {delay}s"
            print(f"ok crash at {delay}s{'' if second is None else f' + {second}s'} -> resumed byte-identical")
    print("all hatch checks passed")


if __name__ == "__main__":
    main()
