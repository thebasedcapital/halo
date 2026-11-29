#!/usr/bin/env python3
"""Stdlib-only knowledge-pack integration tests; takes the native archive CLI path."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

CLI = sys.argv[1]


def run(*args, ok=True, env=None, input=None):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, timeout=300,
                            env=env, input=input)
    assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)
    return result


def canonical(root):
    return b"".join(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\n"
                    for p in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix().encode())
                    if p.is_file())


with tempfile.TemporaryDirectory(prefix="halo-prime-") as tmp:
    root = Path(tmp)
    older, newer = root / "v1", root / "v2"
    older.mkdir()
    newer.mkdir()
    rng = random.Random(20261019)
    sources = {}
    for file_no in range(8):
        name = f"module_{file_no}.cpp"
        lines = [f"int symbol_{rng.getrandbits(64):016x}(int value) {{ return value + {rng.randrange(1000000)}; }}\n"
                 for _ in range(220)]
        (older / name).write_text("".join(lines))
        lines[110] = f"// version two change in module {file_no}\n"
        sources[name] = "".join(lines).encode()
        (newer / name).write_bytes(sources[name])
    knowledge = canonical(older)
    sha = hashlib.sha256(knowledge).hexdigest()
    prime_file = root / "knowledge.pack"
    prime_file.write_bytes(knowledge)
    plain, primed = root / "plain.halo", root / "primed.halo"
    run("pack", newer, plain)
    assert b"HCM3" in plain.read_bytes() and b"HCM2" not in plain.read_bytes() and b"HCM1" not in plain.read_bytes()
    packed = run("pack", newer, primed, "--prime", older)
    # Auto uses codec 22's snapshot-based HPM3 stream, never older streams.
    archive_bytes = primed.read_bytes()
    assert b"HPM3" in archive_bytes and b"HPM2" not in archive_bytes and b"HCP2" not in archive_bytes and b"HCP1" not in archive_bytes
    assert primed.stat().st_size < plain.stat().st_size, (plain.stat().st_size, primed.stat().st_size)
    assert f"conditional_archive_bytes={primed.stat().st_size}".encode() in packed.stderr
    assert f"prime_bytes={len(knowledge)}".encode() in packed.stderr
    assert sha.encode() in packed.stderr
    out = root / "restored"
    run("unpack", primed, out, "--prime", older)
    assert {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()} == sources
    run("verify", primed, "--prime", older)
    # A file containing the canonical directory stream is the same prime; the label is not identity.
    run("verify", primed, f"--prime={prime_file}")
    assert run("cat", primed, "module_0.cpp", "--prime", older).stdout == sources["module_0.cpp"]
    # Forced codec-22 chunks exercise one lazily initialized model shared by
    # concurrent per-file encoders, separately from the auto solid candidate.
    forced = root / "forced.halo"
    run("pack", newer, forced, "--prime", older, "--codec", "cm3-primed", "--no-solid")
    assert forced.read_bytes().count(b"HPM3") == len(sources)
    forced_out = root / "forced-restored"
    run("unpack", forced, forced_out, "--prime", older)
    assert {p.relative_to(forced_out).as_posix(): p.read_bytes()
            for p in forced_out.rglob("*") if p.is_file()} == sources
    run("verify", forced, "--prime", older)
    # Keep codec 16's explicit writer so pre-HCM2 snapshot archives remain
    # covered without checking a large binary fixture into the repository.
    legacy = root / "legacy.halo"
    run("pack", newer, legacy, "--prime", older, "--codec", "cm-primed", "--no-solid")
    assert legacy.read_bytes().count(b"HCP2") == len(sources)
    legacy_out = root / "legacy-restored"
    run("unpack", legacy, legacy_out, "--prime", older)
    assert {p.relative_to(legacy_out).as_posix(): p.read_bytes()
            for p in legacy_out.rglob("*") if p.is_file()} == sources
    run("verify", legacy, "--prime", older)
    standalone = root / "standalone.halo"
    run("pack", newer, standalone, "--codec", "cm3", "--no-solid")
    assert standalone.read_bytes().count(b"HCM3") == len(sources)
    standalone_out = root / "standalone-restored"
    run("unpack", standalone, standalone_out)
    assert {p.relative_to(standalone_out).as_posix(): p.read_bytes()
            for p in standalone_out.rglob("*") if p.is_file()} == sources
    run("verify", standalone)
    # Both old HCM2 codec ids remain writable and decodable.
    for codec, magic, extra in (("cm2", b"HCM2", ()), ("cm2-primed", b"HPM2", ("--prime", older))):
        old = root / (codec + ".halo")
        run("pack", newer, old, "--codec", codec, "--no-solid", *extra)
        assert old.read_bytes().count(magic) == len(sources)
        restored = root / (codec + "-restored")
        run("unpack", old, restored, *extra)
        assert {p.relative_to(restored).as_posix(): p.read_bytes()
                for p in restored.rglob("*") if p.is_file()} == sources
        run("verify", old, *extra)
    wrong = root / "wrong.pack"
    wrong.write_bytes(b"wrong knowledge")
    for command in (("verify", primed), ("unpack", primed, root / "missing"),
                    ("cat", primed, "module_0.cpp"), ("mcp", primed)):
        for extra in ((), ("--prime", wrong)):
            failure = run(*command, *extra, ok=False)
            assert sha.encode() in failure.stderr, failure.stderr
            assert f"bytes={len(knowledge)}".encode() in failure.stderr, failure.stderr
    env = dict(os.environ, HALO_PRIME=str(older))
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "verify", "arguments": {}}}
    response = run("mcp", primed, env=env, input=(json.dumps(request) + "\n").encode())
    answer = json.loads(response.stdout.splitlines()[0])
    assert "result" in answer and not answer["result"].get("isError", False), answer
    run("verify", plain)
    run("verify", plain, "--prime", wrong)
    huge = root / "huge.pack"
    with huge.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    assert b"64 MiB" in run("pack", newer, root / "huge.halo", "--prime", huge, ok=False).stderr
    print(f"prime integration PASS plain_bytes={plain.stat().st_size} primed_bytes={primed.stat().st_size} "
          f"prime_bytes={len(knowledge)} sha256={sha}")
