#!/usr/bin/env bash
set -euo pipefail

# HDET1 conformance matrix runner.
# Builds the golden HDET1 targets under every available compiler/flag cell,
# runs G1/G2/G3, performs one UBSan run, prepares pinned ratio slices, and
# writes a machine-readable report.  The verdict files are generated from this
# report, not from hand-entered numbers.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL="${HDET1_MODEL:-/home/admin/models/smollm2-135m/SmolLM2-135M-Instruct-Q8_0.gguf}"
OUT_DIR="${HDET1_OUT_DIR:-$ROOT/build/hdet1-matrix}"
JSON_OUT="${HDET1_JSON_OUT:-$OUT_DIR/matrix.json}"
JOBS="${HDET1_JOBS:-1}"
BLOCK="${HDET1_BLOCK:-1024}"
CTX="${HDET1_CTX:-1025}"
BACKEND="${HDET1_BACKEND:-standalone-hdet1-level1}"
DET_SPEC_VERSION="${HDET1_DET_SPEC_VERSION:-2}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$OUT_DIR"

python3 - "$ROOT" "$MODEL" "$OUT_DIR" "$JSON_OUT" "$JOBS" "$BLOCK" "$CTX" "$BACKEND" "$DET_SPEC_VERSION" <<'PY'
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import lzma
from pathlib import Path

root = Path(sys.argv[1])
model = sys.argv[2]
out_dir = Path(sys.argv[3])
json_out = Path(sys.argv[4])
jobs = sys.argv[5]
block = int(sys.argv[6])
ctx = int(sys.argv[7])
backend = sys.argv[8]
det_spec_version = int(sys.argv[9])

sha_re = re.compile(r"\b([0-9a-fA-F]{64})\b")

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def run(cmd, *, cwd=root, env=None, timeout=None, check=True):
    started = time.time()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout)
    elapsed = time.time() - started
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}) after {elapsed:.3f}s: {' '.join(map(str, cmd))}\n{p.stdout}")
    return {"cmd": list(map(str, cmd)), "returncode": p.returncode, "stdout": p.stdout, "seconds": elapsed}

def which(name):
    p = shutil.which(name)
    return p if p else None


def prepare_inputs():
    enwik_src = root / "benchmarks" / "enwik8_100k"
    if not enwik_src.exists():
        raise RuntimeError(f"missing {enwik_src}")
    enwik_bytes = enwik_src.read_bytes()[:20480]
    enwik_path = out_dir / "enwik8_20k_0_20480.bin"
    enwik_path.write_bytes(enwik_bytes)

    pinned = json.loads((root / "benchmarks" / "corpora" / "PINNED.json").read_text())
    b2 = pinned["corpora"]["b2_three_file_slice"]
    b2_path = root / b2["reference_source"]
    if not b2_path.exists():
        raise RuntimeError(f"missing pinned B2 path {b2_path}")

    return {
        "model": model,
        "enwik8_20k": {
            "path": str(enwik_path.relative_to(root)),
            "source": "benchmarks/enwik8_100k",
            "offset": 0,
            "length": len(enwik_bytes),
            "sha256": sha256_bytes(enwik_bytes),
        },
        "b2_three_file_slice": {
            "path": str(b2_path.relative_to(root)),
            "raw_bytes": b2.get("raw_bytes"),
            "canonical_tar_sha256": b2.get("canonical_tar_sha256"),
            "tree_name": b2.get("tree_name"),
        },
    }

def detect_toolchains():
    compilers = []
    for label, exe in [("gcc", "g++"), ("clang", "clang++")]:
        path = which(exe)
        if path:
            ver = run([path, "--version"], check=False)["stdout"].splitlines()[0]
            compilers.append({"label": label, "cxx": path, "cc": which("gcc" if label == "gcc" else "clang") or "", "version": ver, "available": True})
        else:
            compilers.append({"label": label, "cxx": exe, "cc": "", "version": None, "available": False})
    aarch64 = {
        "cxx": which("aarch64-linux-gnu-g++"),
        "cc": which("aarch64-linux-gnu-gcc"),
        "qemu": which("qemu-aarch64") or which("qemu-aarch64-static"),
    }
    aarch64["available"] = bool(aarch64["cxx"] and aarch64["cc"] and aarch64["qemu"])
    return {"x86_64": compilers, "aarch64": aarch64}

def cmake_build(cell, sanitize=False):
    build_dir = out_dir / "build" / cell["id"]
    build_dir.mkdir(parents=True, exist_ok=True)
    flags = cell["flags"]
    if sanitize:
        flags = "-O1 -g -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=undefined"
    env = os.environ.copy()
    env["CXX"] = cell["cxx"]
    if cell.get("cc"):
        env["CC"] = cell["cc"]
    cmake_args = ["cmake", "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DHALO_OPT_FLAGS={flags}"]
    if sanitize:
        cmake_args.append(f"-DCMAKE_EXE_LINKER_FLAGS={flags}")
    configure = run(cmake_args, env=env)

    help_run = run(["cmake", "--build", str(build_dir), "--target", "help"], check=False)
    help_text = help_run["stdout"]
    preferred_targets = ["halo_det_golden", "bench-hdet1", "halo_det_roundtrip", "hdet1_golden", "hdet1-golden", "hdet1_golden_suite", "hdet1_golden_runner"]
    targets = [t for t in preferred_targets if re.search(rf"(^|\s){re.escape(t)}($|\s|:)", help_text)]
    if not targets:
        targets = ["all"]
    build = run(["cmake", "--build", str(build_dir), "--parallel", jobs, "--target", *targets])
    return build_dir, {"configure": configure, "build": build, "targets": targets}

def find_executable(build_dir, names):
    for name in names:
        p = build_dir / name
        if p.exists() and os.access(p, os.X_OK):
            return p
    for p in build_dir.rglob("*"):
        if p.name in names and p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def run_golden(build_dir, cell):
    g1_exe = find_executable(build_dir, ["halo_det_golden"])
    g23_exe = find_executable(build_dir, ["halo_det_roundtrip"])
    if g1_exe is None or g23_exe is None:
        raise RuntimeError(f"missing HDET1 executables under {build_dir}: halo_det_golden={g1_exe} halo_det_roundtrip={g23_exe}")

    expected = root / "tests" / "hdet1-golden" / "g1-expected.sha256"
    g1_lines_run = run([str(g1_exe), "--model", model], check=False)
    g1_check_run = run([str(g1_exe), "--check", "--model", model, "--expected", str(expected)], check=False)
    if g1_lines_run["returncode"] != 0 or g1_check_run["returncode"] != 0:
        raise RuntimeError(f"G1 failed: emit={g1_lines_run['returncode']} check={g1_check_run['returncode']} stdout={g1_lines_run['stdout'][-2000:]} check_stdout={g1_check_run['stdout'][-2000:]}")
    g1_prompt_hashes = []
    g1_material = ""
    for line in g1_lines_run["stdout"].splitlines():
        parts = line.split()
        if len(parts) >= 2 and sha_re.fullmatch(parts[1]):
            g1_prompt_hashes.append(parts[1].lower())
            g1_material += f"{parts[0]} {parts[1].lower()}\n"
    if len(g1_prompt_hashes) != 16:
        raise RuntimeError(f"G1 emitted {len(g1_prompt_hashes)} prompt hashes, expected 16: {g1_lines_run['stdout'][-2000:]}")
    expected_hashes = [line.split()[1].lower() for line in expected.read_text().splitlines() if line.split()]
    g1_expected_match = (g1_prompt_hashes == expected_hashes)
    if not g1_expected_match:
        raise RuntimeError("G1 prompt hashes did not match g1-expected.sha256 despite --check passing")
    g1_model = None
    g1_model_match = re.search(r"\bmodel=([0-9a-fA-F]{64})\b", g1_check_run["stdout"])
    if g1_model_match:
        g1_model = g1_model_match.group(1).lower()

    g2_path = root / "tests" / "hdet1-golden" / "g2-block.txt"
    g23_cmd = [str(g23_exe), "--golden=check", model, str(g2_path), str(block)]
    g23_run = run(g23_cmd, check=False)
    if g23_run["returncode"] != 0:
        raise RuntimeError(f"G2/G3 failed: {g23_run['stdout'][-4000:]}")
    g23_json = json.loads(g23_run["stdout"])
    g23_model = str(g23_json.get("model_sha256", "")).lower() or None
    if g1_model and g23_model and g1_model != g23_model:
        raise RuntimeError(f"G1/G2 model sha mismatch: {g1_model} != {g23_model}")
    hashes = {
        "G1": sha256_bytes(g1_material.encode("ascii")),
        "G2": g23_json["blob_sha256"].lower(),
        "G3": sha256_bytes(g2_path.read_bytes()),
    }
    data = {
        "g1_prompt_hashes": g1_prompt_hashes,
        "g1_expected_match": g1_expected_match,
        "g2_expected_match": bool(g23_json.get("golden_ok")),
        "g3_roundtrip_ok": bool(g23_json.get("roundtrip_ok")),
        "det_spec_version": g23_json.get("det_spec_version"),
        "model_sha256": g23_model or g1_model,
        "codec": g23_json.get("codec"),
        "g2": g23_json,
    }
    return {"executable": str(g1_exe.relative_to(root)) + " + " + str(g23_exe.relative_to(root)), "cmd": [str(g1_exe), "--model", model, ";", *g23_cmd], "returncode": 0, "seconds": g1_lines_run["seconds"] + g1_check_run["seconds"] + g23_run["seconds"], "hashes": hashes, "json": data, "stdout_tail": (g1_check_run["stdout"] + g23_run["stdout"])[-4000:]}


def run_hdet_bench(build_dir, corpus_name, corpus_path):
    exe = find_executable(build_dir, ["halo_det_roundtrip"])
    if exe is None:
        return {"available": False, "error": "halo_det_roundtrip executable not found"}
    bench_input = corpus_path
    if corpus_path.is_dir():
        bench_input = out_dir / f"{corpus_name}.concat.bin"
        bench_input.write_bytes(corpus_bytes_for_xz(corpus_path))
    cmd = [str(exe), model, str(bench_input), str(block)]
    r = run(cmd, check=False)
    data = None
    bytes_value = None
    if r["returncode"] == 0:
        try:
            data = json.loads(r["stdout"])
            bytes_value = data.get("blob_bytes")
        except Exception:
            data = None
    if r["returncode"] == 0 and bytes_value is not None:
        return {"available": True, "cmd": cmd, "seconds": r["seconds"], "bytes": bytes_value, "json": data, "stdout_tail": r["stdout"][-4000:]}
    return {"available": False, "error": f"halo_det_roundtrip failed or did not produce blob_bytes: returncode={r['returncode']} stdout={r['stdout'][-4000:]}"}


def corpus_bytes_for_xz(path):
    p = Path(path)
    if p.is_dir():
        data = bytearray()
        for f in sorted(x for x in p.rglob("*") if x.is_file()):
            data.extend(f.read_bytes())
        return bytes(data)
    return p.read_bytes()

def xz_size(path):
    data = corpus_bytes_for_xz(path)
    return {"bytes": len(lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)), "raw_bytes": len(data)}

def float_audit():
    paths = [root / "native" / "halo_det_infer.cpp", root / "native" / "halo_det_infer.hpp"]
    hits = []
    token_re = re.compile(r"\b(float|double)\b")
    for path in paths:
        if not path.exists():
            hits.append({"path": str(path.relative_to(root)), "line": None, "text": "missing"})
            continue
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if token_re.search(line):
                stripped = line.strip()
                allowed = stripped.startswith("//") or "generator" in stripped.lower()
                hits.append({"path": str(path.relative_to(root)), "line": i, "text": stripped, "allowed": allowed})
    return {"paths": [str(p.relative_to(root)) for p in paths], "hits": hits, "pass": all(h.get("allowed") for h in hits)}

inputs = prepare_inputs()
toolchains = detect_toolchains()
flags = [("O0", "-O0"), ("O2", "-O2"), ("O3_fast_math", "-O3 -ffast-math")]
report = {
    "schema": 1,
    "date": time.strftime("%Y-%m-%d"),
    "hdet1": {"backend": backend, "det_spec_version": det_spec_version},
    "host": {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()},
    "inputs": inputs,
    "toolchains": toolchains,
    "matrix": [],
    "ubsan": None,
    "float_audit": None,
    "ratio_benchmark": [],
}

available_cells = []
for tc in toolchains["x86_64"]:
    if not tc["available"]:
        continue
    for flag_label, flag_text in flags:
        available_cells.append({"id": f"{tc['label']}-{flag_label}", "compiler": tc["label"], "cxx": tc["cxx"], "cc": tc.get("cc", ""), "compiler_version": tc["version"], "flags_label": flag_label, "flags": flag_text, "arch": "x86_64"})

first_build_dir = None
for cell in available_cells:
    row = {k: cell[k] for k in ["id", "compiler", "compiler_version", "flags_label", "flags", "arch"]}
    try:
        build_dir, logs = cmake_build(cell)
        if first_build_dir is None:
            first_build_dir = build_dir
        golden = run_golden(build_dir, cell)
        meta = golden["json"] or {}
        row.update({"status": "pass", "backend": backend, "det_spec_version": meta.get("det_spec_version"), "model_sha256": meta.get("model_sha256"), "codec": meta.get("codec"), "hashes": golden["hashes"], "g1_prompt_hashes": meta.get("g1_prompt_hashes"), "g1_expected_match": meta.get("g1_expected_match"), "g2_expected_match": meta.get("g2_expected_match"), "g3_roundtrip_ok": meta.get("g3_roundtrip_ok"), "seconds": golden["seconds"], "executable": golden["executable"], "targets": logs["targets"]})
        report["hdet1"]["model_sha256"] = report["hdet1"].get("model_sha256") or meta.get("model_sha256")
    except Exception as exc:
        row.update({"status": "fail", "error": str(exc)})
    report["matrix"].append(row)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

if available_cells:
    sanitizer_cell = dict(available_cells[0])
    sanitizer_cell["id"] = sanitizer_cell["id"] + "-ubsan"
    sanitizer_cell["flags_label"] = "O1_ubsan"
    sanitizer_cell["flags"] = "-O1 -g -fno-omit-frame-pointer -fsanitize=undefined -fno-sanitize-recover=undefined"
    try:
        build_dir, logs = cmake_build(sanitizer_cell, sanitize=True)
        golden = run_golden(build_dir, sanitizer_cell)
        report["ubsan"] = {"status": "pass", "cell": sanitizer_cell["id"], "hashes": golden["hashes"], "seconds": golden["seconds"], "targets": logs["targets"]}
    except Exception as exc:
        report["ubsan"] = {"status": "fail", "cell": sanitizer_cell["id"], "error": str(exc)}
else:
    report["ubsan"] = {"status": "not_available", "error": "no x86_64 C++ compiler detected"}

report["float_audit"] = float_audit()

# Ratios use the first successful HDET build and the competitor XZ baseline.
bench_build = first_build_dir
for corpus_name, rel_path in [("b2_three_file_slice", inputs["b2_three_file_slice"]["path"]), ("enwik8_20k", inputs["enwik8_20k"]["path"] )]:
    corpus_path = root / rel_path
    hdet = run_hdet_bench(bench_build, corpus_name, corpus_path) if bench_build else {"available": False, "error": "no successful HDET build"}
    xz = xz_size(corpus_path)
    report["ratio_benchmark"].append({"corpus": corpus_name, "input": rel_path, "raw_bytes": xz["raw_bytes"], "hln6": hdet, "xz_9e": xz})
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

# Cross-cell hash verdicts.
for g in ["G1", "G2", "G3"]:
    vals = [row.get("hashes", {}).get(g) for row in report["matrix"] if row.get("status") == "pass"]
    report[f"{g.lower()}_all_available_cells_match"] = bool(vals) and len(set(vals)) == 1 and len(vals) == len(available_cells)
report["fast_math_invariance"] = all(
    row.get("status") == "pass" and row.get("hashes") == next((r.get("hashes") for r in report["matrix"] if r.get("compiler") == row.get("compiler") and r.get("flags_label") == "O2" and r.get("status") == "pass"), row.get("hashes"))
    for row in report["matrix"] if row.get("flags_label") == "O3_fast_math"
)
json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps({"wrote": str(json_out), "matrix_cells": len(report["matrix"]), "ratio_rows": len(report["ratio_benchmark"]), "ubsan": report["ubsan"]["status"]}, indent=2))
PY
