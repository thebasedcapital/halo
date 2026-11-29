#!/usr/bin/env python3
"""Static cross-builds, executed goldens, and bidirectional archive checks.

Only Python's standard library is used. Compilers/QEMU are external test tools.
Every emulated or potentially heavy test process holds one measurement lock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TESTS = ["halo_cm_test", "halo_cm2_test", "halo_cm3_test", "halo_vm_test",
         "halo_deflate_replay_test", "halo_zstd_test", "halo_lzma_test",
         "halo_crypto_test", "halo_json_test",
         "halo_hdet2_test", "halo_mover_test", "halo_lrc_fuse_test",
         "halo_sketch_test", "halo_hsem_test", "halo_pgm_test"]
TARGETS = TESTS + ["halo_archive_cli"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/halo-build-CrossArch"))
    parser.add_argument("--architectures", nargs="+", choices=["aarch64", "powerpc64", "i686"], default=["aarch64"])
    parser.add_argument("--unit-only", nargs="*", choices=["aarch64", "powerpc64", "i686"], default=[],
                        help="Explicitly omit archive CLI build/checks for selected architectures")
    parser.add_argument("--powerpc64-cxx", default=os.environ.get("HALO_POWERPC64_CXX", "powerpc64-linux-g++"))
    parser.add_argument("--lock", default="/tmp/hcm3-measure-1.lock")
    parser.add_argument("--skip-build", action="store_true", help="Use existing binaries")
    parser.add_argument("--full-native-ctest", action="store_true")
    parser.add_argument("--unit-architectures", nargs="*", choices=["x86_64", "aarch64", "powerpc64", "i686"],
                        help="Rerun units only on these architectures; reuse other existing golden dumps")
    parser.add_argument("--unit-tests", nargs="+", choices=TESTS, default=TESTS,
                        help="Select unit tests for a staged rerun; other golden dumps must already exist")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    results = []
    report = work / "results.json"

    def run(label, command, locked=False):
        command = list(map(str, command))
        if locked:
            command = ["flock", args.lock, *command]
        log = work / (re.sub(r"[^a-zA-Z0-9_.-]", "_", label) + ".log")
        print(f"RUN {label}: {' '.join(command)}", flush=True)
        start = time.monotonic()
        with log.open("w") as output:
            process = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        result = dict(test=label, command=command, returncode=process.returncode,
                      seconds=round(time.monotonic() - start, 3), log=str(log))
        results.append(result)
        report.write_text(json.dumps(results, indent=2) + "\n")
        print(f"{'PASS' if process.returncode == 0 else 'FAIL'} {label} ({result['seconds']} s)", flush=True)
        if process.returncode:
            print(log.read_text()[-8000:], flush=True)
            raise RuntimeError(f"{label} failed; see {log}")

    builds = {"x86_64": work / "x86_64"}
    runners = {"x86_64": []}
    compilers = {
        "aarch64": ("aarch64-linux-gnu-g++", "", "qemu-aarch64-static"),
        "powerpc64": (args.powerpc64_cxx, "", "qemu-ppc64-static"),
        "i686": ("g++", "-m32", "qemu-i386-static"),
    }
    for arch in args.architectures:
        compiler, flags, emulator = compilers[arch]
        if not shutil.which(compiler) or not shutil.which(emulator):
            raise RuntimeError(f"Missing compiler/emulator for {arch}: {compiler}, {emulator}")
        builds[arch] = work / arch
        runners[arch] = [emulator]
    targets = {arch: TESTS if arch in args.unit_only else TARGETS for arch in builds}
    for arch, build in builds.items():
        if not args.skip_build:
            configure = ["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                         "-DHALO_ENABLE_CROSS_TESTS=OFF"]
            if arch != "x86_64":
                compiler, flags, _ = compilers[arch]
                configure += [f"-DCMAKE_TOOLCHAIN_FILE={ROOT}/cmake/LinuxStaticCross.cmake",
                              f"-DHALO_CROSS_CXX={compiler}", f"-DHALO_CROSS_FLAGS={flags}",
                              f"-DHALO_CROSS_PROCESSOR={arch}"]
            run(f"{arch}.configure", configure)
            command = ["cmake", "--build", build, "-j2"]
            if arch != "x86_64" or not args.full_native_ctest:
                command += ["--target", *targets[arch]]
            run(f"{arch}.build", command)
    for arch, build in builds.items():
        if arch != "x86_64":
            # Independently pin the ELF class, endianness, machine, and static link.
            machine = {"aarch64": 183, "powerpc64": 21, "i686": 3}[arch]
            for target in targets[arch]:
                blob = (build / target).read_bytes()
                assert blob[:4] == b"\x7fELF"
                assert blob[4] == (1 if arch == "i686" else 2)
                assert blob[5] == (2 if arch == "powerpc64" else 1)
                endian = "big" if blob[5] == 2 else "little"
                assert int.from_bytes(blob[18:20], endian) == machine
            run(f"{arch}.elf", ["file", *[build / target for target in targets[arch]]])
            # readelf is host tooling and understands all ELF architectures.
            for target in targets[arch]:
                headers = subprocess.check_output(["readelf", "-l", str(build / target)], text=True)
                assert "INTERP" not in headers, f"{arch}/{target} is not static"
        golden = work / "goldens" / arch
        golden.mkdir(parents=True, exist_ok=True)
        for target in (args.unit_tests if args.unit_architectures is None or arch in args.unit_architectures else []):
            extra = []
            if target in ("halo_cm3_test", "halo_hdet2_test"):
                extra = [golden]
            elif target in ("halo_zstd_test", "halo_lzma_test", "halo_crypto_test"):
                fixture = target.removeprefix("halo_").removesuffix("_test")
                extra = [ROOT / "tests/fixtures" / fixture]
            elif target == "halo_json_test":
                extra = [ROOT / "tests/fixtures/json/golden.json"]
            run(f"{arch}.{target}", [*runners[arch], build / target, *extra], locked=True)
        streams = []
        if "halo_cm3_test" in args.unit_tests:
            streams += ["hcm3.bin", "hpm3.bin", "hbp3.bin", "hcm4.bin"]
        if "halo_hdet2_test" in args.unit_tests:
            streams += ["hln7_v4.bin", "hln7_v4_adapt.bin", "hln7_v4_quarot.bin", "hln7_v4_hwt1_q4.bin"]
        for stream in streams:
            data = (golden / stream).read_bytes()
            assert data == (work / "goldens/x86_64" / stream).read_bytes(), (arch, stream)
            print(f"GOLDEN {arch} {stream} {len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}", flush=True)

    source = work / "fixture"
    (source / "nested").mkdir(parents=True, exist_ok=True)
    (source / "records.jsonl").write_bytes(b"".join(
        (json.dumps({"id": i, "message": "portable HALO archive", "value": i % 17}, sort_keys=True) + "\n").encode()
        for i in range(80)))
    (source / "nested/all-bytes.bin").write_bytes(bytes(range(256)) * 4)
    (source / "empty").write_bytes(b"")
    (source / "nested/utf8.txt").write_bytes("HALO: café, 世界, λ\n".encode())
    # Fixed metadata and the same source path make archive-byte comparison meaningful.
    for path in [source, *source.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
        os.utime(path, (1700000000, 1700000000))
    expected = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    for codec, magic in (("cm3", b"HCM3"), ("cm3-prior", b"HBP3"), ("cm4", b"HCM4")):
        archives = {}
        for arch, build in builds.items():
            if arch in args.unit_only:
                continue
            archive = work / f"{arch}-{codec}.halo"
            run(f"{arch}.pack.{codec}", [*runners[arch], build / "halo_archive_cli", "pack", source,
                archive, "--codec", codec, "--no-solid", "--no-index", "--no-context", "--parity", "off"], locked=True)
            data = archive.read_bytes()
            assert magic in data, (arch, codec, "codec not used")
            archives[arch] = archive
            assert data == archives["x86_64"].read_bytes(), (arch, codec, "archive bytes differ")
            print(f"ARCHIVE {arch} {codec} {len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}", flush=True)
        for arch in args.architectures:
            if arch in args.unit_only:
                continue
            for writer, reader in (("x86_64", arch), (arch, "x86_64")):
                output = work / f"restore-{writer}-to-{reader}-{codec}"
                if output.exists():
                    shutil.rmtree(output)
                run(f"{writer}-to-{reader}.unpack.{codec}", [*runners[reader], builds[reader] / "halo_archive_cli",
                    "unpack", archives[writer], output], locked=True)
                actual = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
                assert actual == expected, (writer, reader, codec, "restored files differ")
                run(f"{reader}.verify.{writer}.{codec}", [*runners[reader], builds[reader] / "halo_archive_cli",
                    "verify", archives[writer]], locked=True)

    full_codec = "cm4-fullstack"
    full_archives = {}
    for arch, build in builds.items():
        if arch in args.unit_only:
            continue
        archive = work / f"{arch}-{full_codec}.halo"
        run(f"{arch}.pack.{full_codec}", [*runners[arch], build / "halo_archive_cli", "pack", source,
            archive, "--codec", "cm4", "--substr-index", "--parity", "on",
            "--index", "--index-budget-floor", "1000000", "--no-context"], locked=True)
        data = archive.read_bytes()
        for magic in (b"HCM4", b"HMVR1", b"HALOIDX4"):
            assert magic in data, (arch, full_codec, magic, "section missing")
        full_archives[arch] = archive
        assert data == full_archives["x86_64"].read_bytes(), (arch, full_codec, "archive bytes differ")
        print(f"ARCHIVE {arch} {full_codec} {len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}", flush=True)
    for arch in args.architectures:
        if arch in args.unit_only:
            continue
        for writer, reader in (("x86_64", arch), (arch, "x86_64")):
            output = work / f"restore-{writer}-to-{reader}-{full_codec}"
            if output.exists():
                shutil.rmtree(output)
            run(f"{writer}-to-{reader}.unpack.{full_codec}", [*runners[reader], builds[reader] / "halo_archive_cli",
                "unpack", full_archives[writer], output], locked=True)
            actual = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
            assert actual == expected, (writer, reader, full_codec, "restored files differ")
            run(f"{reader}.verify.{writer}.{full_codec}", [*runners[reader], builds[reader] / "halo_archive_cli",
                "verify", full_archives[writer]], locked=True)
            grep_proc = subprocess.run(
                [*runners[reader], str(builds[reader] / "halo_archive_cli"),
                 "grep", str(full_archives[writer]), "portable HALO archive", "--json"],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
            grep_json = json.loads(grep_proc.stdout)
            assert grep_json.get("zero_decode") is True and grep_json.get("total_matches", 0) >= 80 and len(grep_json.get("hits", [])) > 0, (writer, reader, grep_json)
    if args.full_native_ctest:
        native = builds["x86_64"]
        tests = json.loads(subprocess.check_output(["ctest", "--test-dir", str(native), "--show-only=json-v1"]))["tests"]
        # One process per lock, never an entire suite/batch under a single lock.
        for test in tests:
            name = test["name"]
            run(f"x86_64.ctest.{name}", ["ctest", "--test-dir", native, "--output-on-failure",
                "-R", "^" + re.escape(name) + "$"], locked=True)
    print(f"PASS: {len(results)} commands; matrix and logs in {work}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, RuntimeError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
