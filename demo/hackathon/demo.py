#!/usr/bin/env python3
"""Offline, live HALO demonstrations; only the optional Claude act uses a network."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FAST = os.environ.get("HALO_DEMO_FAST") == "1"
COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
JOBS = []
ACT_TIMES = []


def say(text="", color="36"):
    print(f"\033[1;{color}m{text}\033[0m" if COLOR else text, flush=True)


def act(number, title):
    ACT_TIMES.append((str(number), title, time.monotonic()))
    say("\n" + "=" * 76)
    say(f"ACT {number} | {title}")
    say("=" * 76)


def pause():
    if not FAST and sys.stdin.isatty():
        input("\n[Enter for the next act; HALO_DEMO_FAST=1 skips pauses] ")


def run(args, *, cwd=None, show=True, ok=True, timeout=360, **kwargs):
    args = list(map(str, args))
    if show:
        say("$ " + shlex.join(args), "33")
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True,
                            timeout=timeout, **kwargs)
    if show:
        for text in (result.stdout, result.stderr):
            if text.strip():
                print(text.rstrip(), flush=True)
    if ok and result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}: {shlex.join(args)}\n{result.stdout}{result.stderr}")
    return result


def build():
    directory = Path(os.environ.get("HALO_DEMO_BUILD_DIR", ROOT / "build/cmake-native")).resolve()
    targets = ("halo_cli", "halo_archive_cli", "halo_container_cli")
    if not all(os.access(directory / name, os.X_OK) for name in targets):
        # HALO has no third-party dependencies: a C++20 compiler and CMake are enough, fully offline.
        say("Building the three native CLI targets (one-time setup, outside the talk).")
        run(["cmake", "-S", ROOT, "-B", directory, "-DCMAKE_BUILD_TYPE=Release"])
        run(["cmake", "--build", directory, "-j2", "--target", *targets], timeout=600)
    return directory / "halo_cli"


def background(command, archive):
    log = archive.with_suffix(".log").open("w+")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                               text=True, start_new_session=True)
    job = (process, log, archive)
    JOBS.append(job)
    return job


def pack_background(cli, source, archive, flags):
    return background([str(cli), "pack", str(source), str(archive), *map(str, flags)], archive)


def prime_worker(cli, source, archive, prime, restored):
    result = run([cli, "pack", source, archive, "--prime", prime, "--no-index"], show=False)
    print((result.stdout + result.stderr).strip(), flush=True)
    metadata = json.loads(run([cli, "metadata", archive], show=False).stdout)
    codecs = {chunk["codec_name"] for chunk in metadata["chunks"].values()}
    if codecs != {"cm3-primed"}:
        raise RuntimeError(f"Default full-history priming did not select cm3-primed: {sorted(codecs)}")
    print("ASSERTED: default --prime selected cm3-primed for every chunk.", flush=True)
    run([cli, "unpack", archive, restored, "--prime", prime], show=False)
    run(["diff", "-r", source, restored])
    print("BACKGROUND MATCH: all 8 newer versions unpacked and recursively compared.", flush=True)


def finish(job):
    process, log, archive = job
    process.wait(timeout=360)
    log.seek(0)
    output = log.read().strip()
    if output:
        print(output, flush=True)
    if process.returncode:
        raise RuntimeError(f"Background workflow for {archive.name} failed ({process.returncode})")
    return output


def stop_jobs():
    for process, log, _ in JOBS:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        log.close()


def baseline(source, work, label):
    tar = subprocess.run(["tar", "--sort=name", "--mtime=@0", "--owner=0", "--group=0",
                          "-C", str(source.parent), "-cf", "-", source.name],
                         capture_output=True, timeout=60, check=True).stdout
    # The binary pipeline is kept in memory: no shell interpolation or extracted tree.
    compressed = subprocess.run(["xz", "--threads=1", "-9e", "-c"], input=tar,
                                capture_output=True, timeout=120, check=True).stdout
    archive = work / f"{label}.zip"
    run(["zip", "-q", "-9", "-r", archive, source.name], cwd=source.parent, show=False)
    return len(compressed), archive.stat().st_size


def table(raw, xz, zip_bytes, halo, label):
    print(f"\n{label} | complete on-disk archive bytes, same source tree")
    print(f"{'Raw file contents':>20} | {'zip -9':>12} | {'tar.xz -9e':>12} | {'HALO':>12}")
    print(f"{raw:>20,} | {zip_bytes:>12,} | {xz:>12,} | {halo:>12,}")
    print(f"raw/HALO {raw / halo:.2f}x | xz/HALO {xz / halo:.2f}x | zip/HALO {zip_bytes / halo:.2f}x")
    print(f"HALO - xz: {halo - xz:+,} B | HALO - zip: {halo - zip_bytes:+,} B")


def optional_claude(cli, archive, work):
    if not shutil.which("claude"):
        say("\nOptional Claude act: skipped (claude is not installed).", "33")
        return
    if os.environ.get("HALO_DEMO_CLAUDE") != "1":
        say("\nOptional Claude act: available; set HALO_DEMO_CLAUDE=1 to opt into network use.", "33")
        return
    say("\nOPTIONAL | A real agent asks the archive (30-second limit)")
    config = work / "claude-mcp.json"
    config.write_text(json.dumps({"mcpServers": {"halo": {"command": str(cli), "args": ["mcp", str(archive)]}}}))
    try:
        result = run(["claude", "-p", "Use only the halo MCP archive tools. Read the main function in v14/32_native__halo_cli.cpp. What happens if argc < 2? Cite the halo:/// line URI. Do not use filesystem or shell tools.",
                      "--mcp-config", config, "--strict-mcp-config", "--allowedTools", "mcp__halo__*",
                      "--max-turns", "3"], cwd=work, ok=False, timeout=30)
        if result.returncode:
            say("Claude unavailable/unauthenticated; optional act skipped. Core demo continues.", "33")
    except subprocess.TimeoutExpired:
        say("Claude exceeded 30 seconds; optional act skipped. Core demo continues.", "33")


def prepare_recompression(cli, work):
    source = ROOT / "build/autoresearch-inputs/b4_docs_json_corpus/docs-json-corpus"
    if not source.is_dir():
        raise RuntimeError("Missing pinned B4 docs-json-corpus input for the recompression act")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.GNU_FORMAT) as archive:
        for path in [source, *sorted(source.rglob("*"))]:
            name = (Path(source.name) / path.relative_to(source)).as_posix()
            info = archive.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if info.isdir() else 0o644
            if info.isfile():
                with path.open("rb") as contents:
                    archive.addfile(info, contents)
            else:
                archive.addfile(info)
    tar_bytes = stream.getvalue()
    if shutil.which("gzip"):
        compressed = subprocess.run(["gzip", "-n", "-9", "-c"], input=tar_bytes,
                                    capture_output=True, timeout=60, check=True).stdout
        backend = "GNU-compatible gzip -n -9 (live executable); Python tarfile GNU_FORMAT"
    else:
        compressed = gzip.compress(tar_bytes, compresslevel=9, mtime=0)
        backend = "Python gzip.compress(compresslevel=9, mtime=0); Python tarfile GNU_FORMAT"
    directory = work / "existing-container"
    directory.mkdir()
    original = directory / "docs-json-corpus.tar.gz"
    original.write_bytes(compressed)
    packed = work / "recompressed.halo"
    job = pack_background(cli, directory, packed, ["--no-index", "--no-context", "--parity", "off"])
    xz = subprocess.run(["xz", "--threads=1", "-9e", "-c"], input=tar_bytes,
                        capture_output=True, timeout=120, check=True).stdout
    return job, original, packed, len(xz), backend


def perform(cli, work, source):
    started = time.monotonic()
    recompression = prepare_recompression(cli, work)
    archive, conditional = work / "history.halo", work / "conditional.halo"
    full_job = pack_background(cli, source, archive,
                               ["--index", "--no-context", "--parity", "off", "--solid", "--codec", "auto"])
    older, newer = work / "older", work / "newer"
    older.mkdir()
    newer.mkdir()
    for version in range(15):
        shutil.copytree(source / f"v{version:02d}",
                        (older if version < 7 else newer) / f"v{version:02d}")
    restored = work / "next-restored"
    prime_job = background([sys.executable, str(HERE / "demo.py"), "--prime-worker",
                            str(cli), str(newer), str(conditional), str(older), str(restored)],
                           conditional)
    # A deliberately small live archive proves MCP semantics without decoding 5.2 MB.
    agent_source = work / "agent-source"
    (agent_source / "v14").mkdir(parents=True)
    shutil.copy2(source / "v14/32_native__halo_cli.cpp", agent_source / "v14/32_native__halo_cli.cpp")
    agent_archive = work / "agent.halo"
    agent_job = pack_background(cli, agent_source, agent_archive, ["--no-index", "--parity", "off"])

    act(1, "A repo's 15-version history, with its search index")
    print("15 synthetic versions of a pinned real-source snapshot, not a general repo claim.")
    print("Earlier HCM3 benchmark: 41,851 B without index; indexed build: 52,069 B. Exact live count below.")
    print("Packing live: --index --no-context --parity off --solid --codec auto")
    print("Full-history primed pack + unpack + diff and B4 .tar.gz pack also start at launch.")
    xz, zipped = baseline(source, work, "history")
    finish(full_job)
    raw = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    table(raw, xz, zipped, archive.stat().st_size, "LIVE B3 (complete INDEXED archive)")
    print("The same full B3 archive answers indexed MCP search in the next act.")
    pause()

    act(2, "Ask the archive, don't extract it")
    finish(agent_job)
    agent_raw = sum(p.stat().st_size for p in agent_source.rglob("*") if p.is_file())
    print("MCP search target: the same full B3 indexed archive; mode and bytes_consulted must be reported.")
    print(f"Separate grep/read specimen: {agent_raw:,} raw B, one pinned v14 source file; {agent_archive.stat().st_size:,} archive B.")
    print("The small specimen proves span receipts without another full-history solid decode; it is not the search target.")
    room = work / "no-extraction"
    room.mkdir()
    say("$ uv run --offline --no-project --with mcp python mcp_client.py <halo> <full-indexed-archive> <span-specimen> <empty-dir>", "33")
    # Run SDK/client outside the room; only the archive server's cwd is the observed room.
    subprocess.run(["uv", "run", "--offline", "--no-project", "--with", "mcp", "python",
                    str(HERE / "mcp_client.py"), str(cli), str(archive), str(agent_archive), str(room)],
                   check=True, cwd=work, timeout=30)
    optional_claude(cli, agent_archive, work)
    pause()
    act("2.5", "Your .tar.gz, 41x smaller, given back bit-for-bit")
    print("41x is the earlier hook; the exact live ratio follows, not a guarantee.")
    container_job, original_tgz, recompressed, contents_xz, gzip_backend = recompression
    print("Deterministic input: " + gzip_backend)
    print("Tar metadata normalized: uid/gid/mtime=0, dirs=0755, files=0644; no source files changed.")
    finish(container_job)
    original_size, halo_size = original_tgz.stat().st_size, recompressed.stat().st_size
    print(f"{'Original .tar.gz':>20} | {'Contents tar.xz -9e':>20} | {'HALO container':>20}")
    print(f"{original_size:>20,} | {contents_xz:>20,} | {halo_size:>20,}")
    print(f".tar.gz/HALO {original_size / halo_size:.2f}x | contents xz/HALO {contents_xz / halo_size:.2f}x")
    print(f"HALO - .tar.gz: {halo_size - original_size:+,} B | HALO - contents xz: {halo_size - contents_xz:+,} B")
    print("HALO restores the original compressed wrapper; xz comparison compresses the same tar contents.")
    run([cli, "unpack", recompressed, work / "container-restored"], show=False)
    restored_tgz = work / "container-restored" / original_tgz.name
    run(["cmp", original_tgz, restored_tgz])
    for label, path in (("original", original_tgz), ("restored", restored_tgz)):
        print(f"sha256 {label}: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    say("MATCH: the .tar.gz itself came back bit-for-bit, not just its extracted contents.", "32")
    pause()

    act(3, "Ship the next 8 versions in ~3.6 KB")
    print("Full v07-v14 history, conditioned on v00-v06 already held by the receiver.")
    print("Earlier result: ~3,646 B conditional vs 43,023 B unprimed. Exact live bytes and cold total follow.")
    finish(prime_job)
    next_xz, next_zip = baseline(newer, work, "conditional")
    prime_bytes = sum(len(p.relative_to(older).as_posix().encode()) + 1 + p.stat().st_size + 1
                      for p in older.rglob("*") if p.is_file())
    next_raw = sum(p.stat().st_size for p in newer.rglob("*") if p.is_file())
    table(next_raw, next_xz, next_zip, conditional.stat().st_size, "LIVE next 8 versions (HALO conditional; xz/zip self-contained)")
    print(f"Prime canonical bytes: {prime_bytes:,} (v00-v06, paths + file bytes + framing)")
    print(f"Cold receiver total: {prime_bytes + conditional.stat().st_size:,} B = prime + conditional archive")
    print(f"Cold total vs self-contained xz {next_xz:,} B / zip {next_zip:,} B; priming is NOT free.")
    print("Pack, codec assertion, unpack with the prime, and diff -r ran in the background from launch.")
    say("MATCH: every path and file byte across all 8 newer versions restored.", "32")
    failure = run([cli, "unpack", conditional, work / "without-prime"], ok=False)
    if failure.returncode == 0 or "prime sha256=" not in failure.stderr:
        raise RuntimeError("Missing prime did not fail with the required SHA-256 identity")
    say("Expected failure: the exact knowledge pack is a decoding dependency.", "32")
    pause()

    act(4, "Tamper-evident and self-healing")
    specimen = work / "repair-source"
    specimen.mkdir()
    shutil.copy2(source / "v14/32_native__halo_cli.cpp", specimen / "halo_cli.cpp")
    protected, damaged, repaired = (work / name for name in ("protected.halo", "damaged.halo", "repaired.halo"))
    run([cli, "pack", specimen, protected, "--parity", "on", "--no-index"])
    parity_xz, parity_zip = baseline(specimen, work, "parity")
    table(sum(p.stat().st_size for p in specimen.iterdir()), parity_xz, parity_zip,
          protected.stat().st_size, "LIVE parity specimen (one archived source file)")
    metadata = json.loads(run([cli, "metadata", protected], show=False).stdout)
    chunk_hash, chunk = next(iter(metadata["chunks"].items()))
    offset = chunk["offset"] + chunk["stored_size"] // 2
    shutil.copyfile(protected, damaged)
    with damaged.open("r+b") as stream:
        stream.seek(offset)
        byte = stream.read(1)
        if not byte:
            raise RuntimeError("Chosen payload position was not readable")
        stream.seek(offset)
        stream.write(bytes([byte[0] ^ 1]))
    print(f"Python flipped XOR 1 at payload offset {offset}; chunk {chunk_hash}")
    bad = run([cli, "verify", damaged], ok=False)
    report = json.loads(bad.stdout)
    if report.get("ok") is not False:
        raise RuntimeError("Damaged payload unexpectedly verified")
    recovery = run([cli, "recover", damaged, repaired])
    recovery_report = json.loads(recovery.stdout)
    if not recovery_report["verify"]["ok"] or not recovery_report["recovered_chunks"]:
        raise RuntimeError("Parity recovery did not recover and verify a chunk")
    good = run([cli, "verify", repaired])
    if not json.loads(good.stdout)["ok"]:
        raise RuntimeError("Repaired archive failed verification")
    run([cli, "unpack", repaired, work / "repaired-tree"], show=False)
    run(["diff", "-r", specimen, work / "repaired-tree"])
    say("MATCH: repaired source tree is byte-for-byte identical. One payload fault, not arbitrary corruption.", "32")
    pause()

    act(5, "The scoreboard - bytes, evidence, and an agent interface")
    print("MEASURED ON THIS MACHINE EARLIER; not rerun by this demo; HCM3 default lane, B3/B4 no-index profile:")
    print("Corpus                    HALO                 xz -9e           xz/HALO")
    print("enwik8 raw stream (HCM3)  19,133,360 B          24,831,648 B       1.30x")
    print("                          1.530669 bits/char    1.986532 bits/char")
    print("enwik8 built-in prior     19,145,245 B  (HBP3; 1.531620 bits/char; +11,885 B vs plain)")
    print("100,000,000 input B; both exact roundtrips. Prior is not a universal ratio improvement.")
    print("Frozen c26a9e5 full-stream measurements under contention: HCM3 enc/dec 2164.58/1605.54 s, peak 669,580 KiB;")
    print("HBP3 enc/dec 2251.35/1646.45 s, peak 1,209,980 KiB (cold prior encode, warm same-process decode).")
    print("B3 complete archive           41,851 B              70,240 B       1.68x")
    print("B4 complete archive            7,299 B              13,572 B       1.86x")
    print("B3/B4 use canonical tar.xz -9e; enwik8 uses raw-file xz -9e. No universal win claimed.")
    if shutil.which("readelf"):
        dynamic = run(["readelf", "-d", cli.parent / "halo_archive_cli"], show=False).stdout
        needed = [line.strip() for line in dynamic.splitlines() if "(NEEDED)" in line]
        runtime_libraries = {"libc.so.6", "libstdc++.so.6", "libm.so.6", "libgcc_s.so.1"}
        unexpected = [line for line in needed if line.split("[", 1)[-1].split("]", 1)[0] not in runtime_libraries]
        if unexpected:
            raise RuntimeError("Third-party dynamic dependencies contradict the zero-dependency claim: " + str(unexpected))
        print("\nzero third-party dependencies: binaries link only libc/libstdc++")
        print("(plus standard libm/libgcc compiler runtime support where listed)")
        say("$ readelf -d halo_archive_cli | grep NEEDED", "33")
        print("\n".join(needed) if needed else "(no dynamic NEEDED entries)")
    else:
        print("\nDependency inspection skipped: readelf is not installed; no live linkage claim made.")
    print("\nARCHIVE -> MCP tools -> verified spans -> halo:///path#La-Lb citations")
    print("Tools: archive_info | list_files | read_file | search | grep | verify")
    print("Also shipped: cat/query, decode budgets, logical_root + optimize,")
    print("parity recovery, AES-256-GCM encryption, Ed25519 signatures.")
    print("Compression is the storage layer. The archive is also an agent-readable object.")
    finished = time.monotonic()
    elapsed = finished - started
    print("\nACT SUMMARY | history packed | MCP cited, 0 extracted | .tar.gz cmp MATCH")
    print("            | --prime diff MATCH + missing-prime refusal | tamper detected + repair MATCH")
    print("            | scoreboard + live readelf dependency proof")
    print("\nLive timing (wall time; includes contention and any interactive pauses):")
    print(f"  Preparation before Act 1: {ACT_TIMES[0][2] - started:.1f} s")
    for index, (number, title, began) in enumerate(ACT_TIMES):
        ended = ACT_TIMES[index + 1][2] if index + 1 < len(ACT_TIMES) else finished
        print(f"  Act {number:>3}: {ended - began:6.1f} s | {title}")
    print(f"Live acts elapsed: {elapsed:.1f} seconds (build excluded; pauses count if enabled).")


def main():
    say("+---------------- HALO: the archive is the interface ----------------+")
    say("| live pack -> MCP citations -> shared knowledge -> damage -> repair |")
    say("+------------------------------------------------------------------+")
    for command in ("cmake", "python3", "uv", "tar", "xz", "zip", "diff", "cmp"):
        if not shutil.which(command):
            raise RuntimeError(f"Missing offline prerequisite: {command}")
    cli = build()
    source = ROOT / "build/autoresearch-inputs/b3_halo_versions_small/halo-versions-small"
    if not source.is_dir():
        raise RuntimeError("Missing pinned B3 input. Prepare it offline with: python3 benchmarks/corpora/gen/generate_corpus.py b3_halo_versions_small build/autoresearch-inputs/b3_halo_versions_small")
    # No dependency resolver network calls during the talk, even if the SDK is missing.
    run(["uv", "run", "--offline", "--no-project", "--with", "mcp", "python", "-c", "import mcp"], show=False)
    with tempfile.TemporaryDirectory(prefix="halo-hackathon-") as temporary:
        try:
            perform(cli, Path(temporary), source)
        finally:
            stop_jobs()
    say("Temporary demo directories removed. HALO demo complete.", "32")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 7 and sys.argv[1] == "--prime-worker":
            prime_worker(*sys.argv[2:])
        else:
            main()
    except (Exception, KeyboardInterrupt) as error:
        say(f"Demo failed: {error}", "31")
        sys.exit(1)
