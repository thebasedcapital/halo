#!/usr/bin/env python3
"""HCM3 prior selection, codec IDs, and container archive dispatch (stdlib only)."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

CLI, META, PRIOR = sys.argv[1:]
FLAGS = ("--no-index", "--no-context", "--parity", "off", "--solid", "--codec", "auto")


def run(*args):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, timeout=600)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result


def chunks(archive):
    result = subprocess.run([META, "metadata", str(archive)], capture_output=True, check=True)
    return list(json.loads(result.stdout)["chunks"].values())


def exact(archive, original, output):
    run("unpack", archive, output)
    subprocess.run(["diff", "-r", str(original), str(output)], check=True)
    assert json.loads(run("verify", archive).stdout)["ok"]


with tempfile.TemporaryDirectory(prefix="halo-cm3-prior-") as temporary:
    root = Path(temporary)
    # Use an exact prefix of the pinned, public-domain prior as a deterministic
    # selection fixture, not as a benchmark or evidence of generalization.
    prior = Path(PRIOR).read_bytes()
    assert len(prior) == 1048576
    assert hashlib.sha256(prior).hexdigest() == "5edf9239332cce41dc72502e0a3e332b5cd3f95ef2becc1c291a77b48d0d6050"
    # Above the 128 KiB folder-solid deferral cutoff, below the CDC cutoff:
    # this fixture must exercise the standalone predictor selection path.
    fixture = prior[:196608]
    source = root / "source"
    source.mkdir()
    (source / "prior.txt").write_bytes(fixture)
    plain, maximum = root / "plain.halo", root / "max.halo"
    run("pack", source, plain, *FLAGS)
    assert b"HBP3" not in plain.read_bytes()
    run("pack", source, maximum, *FLAGS, "--profile", "max")
    assert maximum.stat().st_size < plain.stat().st_size
    assert chunks(maximum)[0]["codec"] == 23
    assert chunks(maximum)[0]["codec_name"] == "cm3-prior"
    exact(maximum, source, root / "max-out")
    forced = root / "forced.halo"
    run("pack", source, forced, *FLAGS, "--codec", "cm3-prior", "--no-solid")
    assert chunks(forced)[0]["codec"] == 23
    exact(forced, source, root / "forced-out")
    before = plain.stat().st_size
    optimized = json.loads(run("optimize", plain).stdout)
    assert plain.stat().st_size < before, optimized
    assert chunks(plain)[0]["codec"] == 23
    exact(plain, source, root / "optimized-out")
    # The same prior is also searched for auto solid groups, not just lone files.
    tree = root / "tree"
    tree.mkdir()
    for i in range(4):
        (tree / f"part-{i}.txt").write_bytes(fixture[i * 49152:(i + 1) * 49152])
    solid = root / "solid.halo"
    run("pack", tree, solid, *FLAGS, "--profile", "max")
    selected = chunks(solid)
    assert len(selected) == 1 and selected[0]["codec"] == 23, selected
    assert selected[0]["solid"]["format"] == "solid-cm3-prior-v1"
    exact(solid, tree, root / "solid-out")
    # Exercise codec 24 through CLI/metadata as well as the native HCL1 tests.
    containers = root / "containers"
    containers.mkdir()
    (containers / "text.gz").write_bytes(gzip.compress(fixture, mtime=0))
    packed = root / "container.halo"
    run("pack", containers, packed, *FLAGS)
    selected = chunks(packed)
    assert selected[0]["codec"] == 24 and selected[0]["codec_name"] == "container-cm3", selected
    exact(packed, containers, root / "container-out")
    print("HCM3 prior and container archive integration PASS")
