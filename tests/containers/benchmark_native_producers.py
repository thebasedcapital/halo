#!/usr/bin/env python3
"""GNU gzip / Info-ZIP fixture tooling; HALO itself never invokes these tools.

Arguments match benchmark_containers.py; optional final phase is before/after/both.
"""
import pathlib
import subprocess
import sys
from benchmark_containers import measure_cases, tar_bytes


def main():
    baseline, cli, probe, b3, b4, out = [pathlib.Path(p).resolve() for p in sys.argv[1:7]]
    phase = sys.argv[7] if len(sys.argv) > 7 else "both"
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for name, root in [("gnu-b4-tgz", b4), ("gnu-b3-tgz", b3)]:
        result = subprocess.run(["gzip", "-n", "-9", "-c"], input=tar_bytes(root), capture_output=True, check=True)
        cases[name] = {"docs.tar.gz": result.stdout}
    fixture = out / "infozip-fixture.zip"
    if not fixture.exists():
        paths = ["./" + p.relative_to(b4).as_posix() for p in sorted(b4.rglob("*")) if p.is_file()]
        subprocess.run(["zip", "-9", "-X", "-q", str(fixture), "-@"],
            input=("\n".join(paths) + "\n").encode(), cwd=b4, capture_output=True, check=True)
    cases["infozip-b4"] = {"docs.zip": fixture.read_bytes()}
    measure_cases(baseline, cli, probe, cases, out, phase, query_reads=False)


if __name__ == "__main__":
    main()
