#!/usr/bin/env bash
set -euo pipefail

# HDET1 Step 7 standalone decode-critical matrix scaffold.
#
# This intentionally builds only llama-free Level 1 targets:
#   halo_hdet1_int_smoke, halo_hdet1_gguf_smoke, halo_hdet1_bpe_smoke,
#   halo_hdet1_engine_smoke
#
# Run after Step 6 re-golden to emit per-cell standalone hashes; this script
# does not compare or bless G1/G2/G3 goldens while they are in flux.
#
# Cells auto-enabled when toolchains exist:
#   native-gcc            /usr/bin/g++ (x86_64)
#   native-clang          clang++ (x86_64)
#   i386-gcc-m32          g++ -m32, if 32-bit libc/libstdc++ link
#   aarch64-gcc-qemu      aarch64-linux-gnu-g++ + qemu-aarch64 user runner
#
# Usage:
#   tests/hdet1-golden/run_standalone_matrix.sh --smoke-only
#   tests/hdet1-golden/run_standalone_matrix.sh
#
# Output:
#   build/hdet1-standalone-matrix/standalone-matrix.json

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL="${HDET1_MODEL:-/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf}"
OUT_DIR="${HDET1_STANDALONE_OUT_DIR:-$ROOT/build/hdet1-standalone-matrix}"
JSON_OUT="${HDET1_STANDALONE_JSON_OUT:-$OUT_DIR/standalone-matrix.json}"
JOBS="${HDET1_JOBS:-8}"
MODE="full"
if [[ "${1:-}" == "--smoke-only" ]]; then
  MODE="smoke-only"
elif [[ "${1:-}" != "" ]]; then
  echo "usage: $0 [--smoke-only]" >&2
  exit 2
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$OUT_DIR"

python3 - "$ROOT" "$MODEL" "$OUT_DIR" "$JSON_OUT" "$JOBS" "$MODE" <<'PY'
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
model = sys.argv[2]
out_dir = Path(sys.argv[3])
json_out = Path(sys.argv[4])
jobs = sys.argv[5]
mode = sys.argv[6]


def run(cmd, *, cwd=root, env=None, check=False):
    started = time.time()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"cmd": list(map(str, cmd)), "returncode": p.returncode,
            "stdout": p.stdout, "seconds": time.time() - started}


def which(name):
    return shutil.which(name)


def version(exe):
    path = which(exe)
    if not path:
        return None
    r = run([path, "--version"])
    first = r["stdout"].splitlines()[0] if r["stdout"].splitlines() else ""
    return {"path": path, "version": first, "returncode": r["returncode"]}


def m32_works():
    cxx = which("g++")
    if not cxx:
        return False, "g++ missing"
    probe_dir = out_dir / "probe-m32"
    probe_dir.mkdir(parents=True, exist_ok=True)
    src = probe_dir / "probe.cpp"
    exe = probe_dir / "probe"
    src.write_text("int main(){return 0;}\n")
    r = run([cxx, "-m32", str(src), "-o", str(exe)])
    if r["returncode"] != 0:
        return False, r["stdout"][-1200:]
    rr = run([str(exe)])
    return rr["returncode"] == 0, rr["stdout"][-1200:]


def qemu_runner():
    qemu = which("qemu-aarch64") or which("qemu-aarch64-static")
    if not qemu:
        return None
    sysroot = Path("/usr/aarch64-linux-gnu")
    if sysroot.exists():
        return [qemu, "-L", str(sysroot)]
    return [qemu]


def detect_cells():
    cells = []
    unavailable = []
    if which("g++"):
        cells.append({"id": "native-gcc", "arch": platform.machine(),
                      "cxx": which("g++"), "cc": which("gcc") or "",
                      "version": version("g++"), "cmake": [], "run": []})
    else:
        unavailable.append({"id": "native-gcc", "reason": "g++ missing", "unblock": "sudo apt-get install g++"})

    if which("clang++"):
        cells.append({"id": "native-clang", "arch": platform.machine(),
                      "cxx": which("clang++"), "cc": which("clang") or "",
                      "version": version("clang++"), "cmake": [], "run": []})
    else:
        unavailable.append({"id": "native-clang", "reason": "clang++ missing", "unblock": "sudo apt-get install clang"})

    ok32, why32 = m32_works()
    if ok32:
        cells.append({"id": "i386-gcc-m32", "arch": "i386",
                      "cxx": which("g++"), "cc": which("gcc") or "",
                      "version": version("g++"),
                      "cmake": ["-DCMAKE_CXX_FLAGS=-m32", "-DCMAKE_EXE_LINKER_FLAGS=-m32"], "run": []})
    else:
        unavailable.append({"id": "i386-gcc-m32", "reason": why32.strip(), "unblock": "sudo apt-get install g++-multilib libc6-dev-i386"})

    qr = qemu_runner()
    if which("aarch64-linux-gnu-g++") and which("aarch64-linux-gnu-gcc") and qr:
        cells.append({"id": "aarch64-gcc-qemu", "arch": "aarch64",
                      "cxx": which("aarch64-linux-gnu-g++"), "cc": which("aarch64-linux-gnu-gcc"),
                      "version": version("aarch64-linux-gnu-g++"),
                      "cmake": ["-DCMAKE_SYSTEM_NAME=Linux", "-DCMAKE_SYSTEM_PROCESSOR=aarch64"], "run": qr})
    else:
        missing = [x for x in ["aarch64-linux-gnu-g++", "aarch64-linux-gnu-gcc", "qemu-aarch64"] if not which(x)]
        unavailable.append({"id": "aarch64-gcc-qemu", "reason": "missing " + ", ".join(missing),
                            "unblock": "sudo apt-get install g++-aarch64-linux-gnu gcc-aarch64-linux-gnu qemu-user"})
    return cells, unavailable


def configure(cell):
    build_dir = out_dir / "build" / cell["id"]
    env = os.environ.copy()
    env["CXX"] = cell["cxx"]
    if cell.get("cc"):
        env["CC"] = cell["cc"]
    args = ["cmake", "-S", str(root), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release"] + cell["cmake"]
    r = run(args, env=env)
    return build_dir, r


def build(build_dir, targets):
    return run(["cmake", "--build", str(build_dir), "--parallel", jobs, "--target", *targets])


def exe(build_dir, name):
    p = build_dir / name
    if p.exists():
        return p
    for q in build_dir.rglob(name):
        if q.is_file():
            return q
    return p


def run_cell_binary(cell, path, *args):
    return run([*cell["run"], str(path), *map(str, args)])


def parse_engine_hashes(stdout):
    try:
        data = json.loads(stdout)
        return {"logits0_sha256": data.get("logits0_sha256"),
                "logits1_sha256": data.get("logits1_sha256"),
                "top1_after_bos": data.get("top1_after_bos"),
                "position": data.get("pos"),
                "debug": data.get("debug")}
    except Exception as exc:
        return {"parse_error": str(exc), "stdout_tail": stdout[-1000:]}


cells, unavailable = detect_cells()
report = {"schema": 1, "date": time.strftime("%Y-%m-%d"), "mode": mode,
          "note": "Run after Step 6 re-golden; this emits standalone hashes only and performs no final G1/G2/G3 comparison.",
          "host": {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()},
          "model": model, "cells": [], "unavailable": unavailable,
          "fallbacks": {"docker": version("docker"), "podman": version("podman")}}
json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

for cell in cells:
    row = {"id": cell["id"], "arch": cell["arch"], "cxx": cell["cxx"], "cc": cell.get("cc", ""),
           "compiler": cell["version"], "runner": cell["run"], "status": "fail"}
    try:
        build_dir, cfg = configure(cell)
        row["configure"] = {"cmd": cfg["cmd"], "returncode": cfg["returncode"], "seconds": cfg["seconds"], "stdout_tail": cfg["stdout"][-2000:]}
        if cfg["returncode"] != 0:
            raise RuntimeError("configure failed")

        smoke_build = build(build_dir, ["halo_hdet1_int_smoke"])
        row["int_smoke_build"] = {"cmd": smoke_build["cmd"], "returncode": smoke_build["returncode"], "seconds": smoke_build["seconds"], "stdout_tail": smoke_build["stdout"][-2000:]}
        if smoke_build["returncode"] != 0:
            raise RuntimeError("int smoke build failed")
        smoke_run = run_cell_binary(cell, exe(build_dir, "halo_hdet1_int_smoke"))
        row["int_smoke_run"] = {"cmd": smoke_run["cmd"], "returncode": smoke_run["returncode"], "seconds": smoke_run["seconds"], "stdout_tail": smoke_run["stdout"][-2000:]}
        if smoke_run["returncode"] != 0:
            raise RuntimeError("int smoke run failed")

        if mode != "smoke-only":
            targets = ["halo_hdet1_gguf_smoke", "halo_hdet1_bpe_smoke", "halo_hdet1_engine_smoke"]
            full_build = build(build_dir, targets)
            row["standalone_build"] = {"cmd": full_build["cmd"], "returncode": full_build["returncode"], "seconds": full_build["seconds"], "stdout_tail": full_build["stdout"][-2000:]}
            if full_build["returncode"] != 0:
                raise RuntimeError("standalone build failed")
            runs = {}
            for name, args in [("halo_hdet1_gguf_smoke", [model]),
                               ("halo_hdet1_bpe_smoke", [model, root / "tests" / "hdet1-golden" / "g2-block.txt"]),
                               ("halo_hdet1_engine_smoke", [model])]:
                rr = run_cell_binary(cell, exe(build_dir, name), *args)
                runs[name] = {"cmd": rr["cmd"], "returncode": rr["returncode"], "seconds": rr["seconds"], "stdout_tail": rr["stdout"][-2000:]}
                if name == "halo_hdet1_engine_smoke" and rr["returncode"] == 0:
                    row["engine_hashes"] = parse_engine_hashes(rr["stdout"])
                if rr["returncode"] != 0:
                    raise RuntimeError(f"{name} failed")
            row["standalone_runs"] = runs
        row["status"] = "pass"
    except Exception as exc:
        row["error"] = str(exc)
    report["cells"].append(row)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

print(json.dumps({"wrote": str(json_out), "mode": mode, "cells": len(report["cells"]),
                  "passed": sum(1 for c in report["cells"] if c["status"] == "pass"),
                  "unavailable": [u["id"] for u in unavailable]}, indent=2))
PY
