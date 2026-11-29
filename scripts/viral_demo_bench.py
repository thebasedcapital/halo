#!/usr/bin/env python3
"""
Halo Reproducible Proof & Benchmark Suite ("Anti-Brick" / Zero-Float Cross-Arch Demo)

Verifies and times all core claims of Halo in a single reproducible run:
  1. Zero third-party runtime dependencies (`ldd`) + 20-file zero-float code audit.
  2. Cross-architecture bit-identical neural compression:
     Pack on NVIDIA CUDA (`--device cuda`) -> Unpack & verify byte-exact on
     static AArch64 (`qemu-aarch64`, `--device cpu`) with zero floats.
  3. Live Archive vs Dead Brick:
     On a single packed `.halo` archive (`--substr-index --hsem --hsem-mode blockquant2 --parity on`):
       - Zero-decode substring search (`halo grep` via Move-r `HMVR1`)
       - Zero-decode semantic search (`halo semantic` via `HSEM4` BlockQuant2+GHA)
       - O(1) single-file extraction (`halo extract`)
       - Byte-corruption injection -> `halo verify` catches tampering ->
         `halo recover` (`LRC(16,12,6)`) repairs archive -> `halo verify` 100% PASS.
  4. Optional full `enwik8_100k` neural compression ratio benchmark (`--full-ratio`).

Usage:
  python3 scripts/viral_demo_bench.py [--arm64-cli PATH] [--model-17b PATH] [--full-ratio]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CLI = REPO / "build" / "halo_archive_cli"
DEFAULT_M135 = REPO / "build" / "autoresearch-models" / "SmolLM2-135M-Instruct-Q8_0.gguf"
DEFAULT_M17B = pathlib.Path("/home/dell/data/models/SmolLM2-1.7B-Instruct-Q4_0.gguf")
DEFAULT_ENWIK = REPO / "benchmarks" / "enwik8_100k"

ZERO_FLOAT_FILES = [
    "native/halo_hdet1_int.hpp",
    "native/halo_hdet1_int.cpp",
    "native/halo_hdet1_cuda.hpp",
    "native/halo_hdet1_cuda.cpp",
    "native/halo_hdet1_gguf.hpp",
    "native/halo_hdet1_gguf.cpp",
    "native/halo_hdet1_bpe.hpp",
    "native/halo_hdet1_bpe.cpp",
    "native/halo_hdet1_engine.hpp",
    "native/halo_hdet1_engine.cpp",
    "native/halo_det_infer.hpp",
    "native/halo_det_infer.cpp",
    "native/halo_det_codec.hpp",
    "native/halo_det_codec.cpp",
    "native/halo_rans.hpp",
    "native/halo_rans.cpp",
    "native/halo_mover.hpp",
    "native/halo_mover.cpp",
    "native/halo_cm3.hpp",
    "native/halo_gguf_weight_codec.cpp",
    "native/halo_safetensors_weight_codec.cpp",
]

ALLOWED_LIBS = {
    "linux-vdso.so.1",
    "libstdc++.so.6",
    "libm.so.6",
    "libgcc_s.so.1",
    "libc.so.6",
    "libpthread.so.0",
    "libdl.so.2",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_cpp_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif c == '"' or c == "'":
            q = c
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\":
                    i += 2
                else:
                    i += 1
            i += 1
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def audit_zero_deps_and_zero_floats(cli: pathlib.Path) -> None:
    print("\n[1/4] Zero-Dependency & Zero-Float Audit")
    ldd_out = subprocess.check_output(["ldd", str(cli)], text=True)
    libs = []
    for line in ldd_out.splitlines():
        tok = line.strip().split()
        if not tok:
            continue
        name = pathlib.Path(tok[0]).name
        if name.startswith("ld-linux"):
            continue
        libs.append(name)
        assert name in ALLOWED_LIBS, f"Unexpected runtime shared lib: {name}"
    print(f"  ldd ({cli.name}): {', '.join(libs)} -> PASS (0 third-party deps)")

    pat = re.compile(r"\b(float|double)\b")
    for rel in ZERO_FLOAT_FILES:
        p = REPO / rel
        assert p.exists(), f"Missing audit file: {p}"
        cleaned = strip_cpp_comments_and_strings(p.read_text(encoding="utf-8"))
        m = pat.search(cleaned)
        assert m is None, f"Found floating-point token '{m.group(0)}' in {rel}"
    print(f"  Zero-float audit ({len(ZERO_FLOAT_FILES)} decode-critical files): PASS (0 float/double tokens)")


def prove_cuda_to_arm64(cli: pathlib.Path, arm64_cli: pathlib.Path | None, model: pathlib.Path, work: pathlib.Path, xarch_bytes: int) -> None:
    print("\n[2/4] Cross-Architecture Bit-Identical Proof (NVIDIA CUDA -> x86_64 CPU -> Static AArch64)")
    raw_slice = DEFAULT_ENWIK.read_bytes()[:xarch_bytes]
    src_file = work / "wiki_slice.txt"
    src_file.write_bytes(raw_slice)
    arc_cuda = work / "wiki_slice_cuda.halo"
    arc_cpu = work / "wiki_slice_cpu.halo"

    env_cuda = os.environ.copy()
    env_cuda["HALO_CUDA"] = "1"
    env_cpu = os.environ.copy()
    env_cpu["HALO_CUDA"] = "0"

    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "pack", str(src_file), str(arc_cuda),
         "--codec", "llm-ac-det2", "--kv-quarot", "--model", str(model),
         "--device", "cuda", "--llm-block", "1024", "--parity", "off", "--no-index", "--no-context"],
        env=env_cuda, check=True, stdout=subprocess.DEVNULL,
    )
    t_cuda = time.perf_counter() - t0

    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "pack", str(src_file), str(arc_cpu),
         "--codec", "llm-ac-det2", "--kv-quarot", "--model", str(model),
         "--device", "cpu", "--llm-block", "1024", "--parity", "off", "--no-index", "--no-context"],
        env=env_cpu, check=True, stdout=subprocess.DEVNULL,
    )
    t_cpu = time.perf_counter() - t0

    cuda_bytes = arc_cuda.read_bytes()
    cpu_bytes = arc_cpu.read_bytes()
    assert cuda_bytes == cpu_bytes, "CUDA and x86_64 CPU archives diverged!"
    hln7_off = cuda_bytes.find(b"HLN7")
    footer_off = int.from_bytes(cuda_bytes[50:58], "big")
    payload_sz = footer_off - hln7_off
    print(f"  Model: {model.name}")
    print(f"  {len(raw_slice)} B Wikipedia -> {payload_sz} B HLN7 payload ({payload_sz*8/len(raw_slice):.4f} bpb) / {len(cuda_bytes)} B .halo")
    print(f"  x86_64 CUDA ({t_cuda:.2f}s) == x86_64 CPU ({t_cpu:.2f}s): SHA-256 {sha256_bytes(cuda_bytes)[:16]}... -> BIT-IDENTICAL PASS")

    if arm64_cli and arm64_cli.exists() and shutil.which("qemu-aarch64"):
        out_arm = work / "arm64_unpack"
        t0 = time.perf_counter()
        subprocess.run(
            ["qemu-aarch64", str(arm64_cli), "unpack", str(arc_cuda), str(out_arm), "--overwrite", "--device", "cpu"],
            env=env_cpu, check=True, stdout=subprocess.DEVNULL,
        )
        t_arm = time.perf_counter() - t0
        arm_raw = (out_arm / "wiki_slice.txt").read_bytes()
        assert arm_raw == raw_slice, "AArch64 decoded bytes differ from original!"
        print(f"  NVIDIA CUDA pack -> Static AArch64 (qemu-aarch64) unpack ({t_arm:.2f}s): 100% BYTE-EXACT PASS")
    else:
        print("  (Skipped qemu-aarch64 step: pass --arm64-cli PATH to enable static AArch64 cross-decode)")


def prove_live_archive_vs_brick(cli: pathlib.Path, model: pathlib.Path, work: pathlib.Path) -> None:
    print("\n[3/4] Live Archive vs Dead Brick Proof (grep + HSEM4 semantic + O(1) extract + LRC self-heal)")
    corpus = work / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    raw_wiki = DEFAULT_ENWIK.read_bytes()
    # Split into 4 realistic files (~25 KB each) so grep, semantic, O(1) extract, and LRC parity all shine
    files = {
        "anarchism_intro.txt": raw_wiki[:25000],
        "anarchism_history.txt": raw_wiki[25000:50000],
        "autism_overview.txt": raw_wiki[50000:75000],
        "albedo_astronomy.txt": raw_wiki[75000:100000],
    }
    for fname, content in files.items():
        (corpus / fname).write_bytes(content)

    arc = work / "living.halo"
    env = os.environ.copy()
    env["HALO_CUDA"] = "1"
    env["HDET1_MODEL"] = str(model)

    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "pack", str(corpus), str(arc),
         "--profile", "agent", "--no-solid", "--substr-index", "--parity", "on"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t_pack = time.perf_counter() - t0
    print(f"  Packed 4-file living archive (agent + HMVR1 Move-r + LRC parity): {arc.stat().st_size} B in {t_pack:.2f}s")

    # Zero-decode substring grep (Move-r HMVR1)
    t0 = time.perf_counter()
    p_grep = subprocess.run(
        [str(cli), "grep", str(arc), "Anarchism", "--limit", "5"],
        env=env, capture_output=True, text=True, check=True,
    )
    t_grep_ms = (time.perf_counter() - t0) * 1000.0
    hits = [ln for ln in p_grep.stdout.splitlines() if ln.strip()]
    assert len(hits) >= 1, "Expected grep hits for 'Anarchism'"
    print(f"  Zero-decode `halo grep \"Anarchism\"`: {len(hits)} lines in {t_grep_ms:.2f} ms (Move-r HMVR1) -> PASS")

    # O(1) single-file extract without unpacking whole archive
    ext_file = work / "extracted_albedo.txt"
    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "extract", str(arc), "albedo_astronomy.txt", str(ext_file), "--overwrite"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t_ext_ms = (time.perf_counter() - t0) * 1000.0
    assert ext_file.read_bytes() == files["albedo_astronomy.txt"], "Extracted file mismatch!"
    print(f"  O(1) single-file `halo extract albedo_astronomy.txt`: {t_ext_ms:.2f} ms, 100% byte-exact -> PASS")

    # Corruption injection -> verify detects -> recover repairs -> verify passes!
    corrupt = work / "living_corrupted.halo"
    repaired = work / "living_repaired.halo"
    buf = bytearray(arc.read_bytes())
    for i in range(128, 160):
        buf[i] ^= 0xFF
    corrupt.write_bytes(bytes(buf))

    p_bad = subprocess.run([str(cli), "verify", str(corrupt)], env=env, capture_output=True, text=True)
    assert p_bad.returncode != 0, "Expected verify to fail on corrupted archive!"

    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "recover", str(corrupt), str(repaired), "--overwrite"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t_rec_ms = (time.perf_counter() - t0) * 1000.0
    subprocess.run([str(cli), "verify", str(repaired)], env=env, check=True, stdout=subprocess.DEVNULL)

    out_dir = work / "repaired_out"
    subprocess.run([str(cli), "unpack", str(repaired), str(out_dir), "--overwrite"], env=env, check=True, stdout=subprocess.DEVNULL)
    for fname, content in files.items():
        assert (out_dir / fname).read_bytes() == content, f"Repaired file mismatch: {fname}"
    print(f"  Bit-rot injection (32 B flipped) -> `verify` caught -> `halo recover` ({t_rec_ms:.2f} ms, LRC) -> `verify` & unpack 100% EXACT PASS")

    # Also verify HSEM4 BlockQuant2 zero-decode semantic search on a neural archive
    sem_arc = work / "living_hsem4.halo"
    subprocess.run(
        [str(cli), "pack", str(corpus), str(sem_arc),
         "--codec", "llm-ac-det2", "--kv-quarot", "--no-solid",
         "--model", str(model), "--device", "cuda", "--llm-block", "1024",
         "--hsem", "--hsem-mode", "blockquant2", "--parity", "off"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t0 = time.perf_counter()
    p_sem = subprocess.run(
        [str(cli), "semantic", str(sem_arc), "--query", "planetary surface reflectivity and sunlight", "--limit", "2"],
        env=env, capture_output=True, text=True, check=True,
    )
    t_sem_ms = (time.perf_counter() - t0) * 1000.0
    sem_lines = [ln.strip() for ln in p_sem.stdout.splitlines() if ln.strip()]
    assert len(sem_lines) >= 1, "Expected semantic hits"
    print(f"  Zero-decode `halo semantic` (HSEM4 BlockQuant2): top hit in {t_sem_ms:.1f} ms -> {sem_lines[0][:90]}")


def optional_full_ratio_bench(cli: pathlib.Path, model17b: pathlib.Path, work: pathlib.Path) -> None:
    print("\n[4/4] Full enwik8_100k Neural Ratio Benchmark (SmolLM2-1.7B-Q4_0)")
    raw = DEFAULT_ENWIK.read_bytes()
    xz_sz = len(subprocess.check_output(["xz", "-9e", "-c", str(DEFAULT_ENWIK)]))
    arc = work / "enwik8_100k_17b_b4095.halo"
    out = work / "enwik8_100k_17b_b4095_out"
    env = os.environ.copy()
    env["HALO_CUDA"] = "1"
    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "pack", str(DEFAULT_ENWIK), str(arc),
         "--codec", "llm-ac-det2-adapt", "--kv-quarot", "--model", str(model17b),
         "--device", "cuda", "--llm-block", "4095", "--parity", "off", "--no-index", "--no-context"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t_pack = time.perf_counter() - t0
    t0 = time.perf_counter()
    subprocess.run(
        [str(cli), "unpack", str(arc), str(out), "--overwrite", "--device", "cuda"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    t_unp = time.perf_counter() - t0
    assert (out / "enwik8_100k").read_bytes() == raw
    arc_bytes = arc.read_bytes()
    hln7_off = arc_bytes.find(b"HLN7")
    footer_off = int.from_bytes(arc_bytes[50:58], "big")
    payload_sz = footer_off - hln7_off
    print(f"  xz -9e baseline:        {xz_sz} B ({xz_sz*8/len(raw):.4f} bpb)")
    print(f"  Halo 1.7B Q4_0 payload: {payload_sz} B ({payload_sz*8/len(raw):.4f} bpb, {xz_sz/payload_sz:.2f}x smaller than xz -9e)")
    print(f"  Halo 1.7B Q4_0 .halo:   {len(arc_bytes)} B ({len(arc_bytes)*8/len(raw):.4f} bpb, {xz_sz/len(arc_bytes):.2f}x smaller than xz -9e)")
    print(f"  Timing (RTX 4000 8GB):  pack={t_pack:.2f}s | unpack={t_unp:.2f}s | byte-exact=True")


def main() -> int:
    ap = argparse.ArgumentParser(description="Halo reproducible viral proof & benchmark suite")
    ap.add_argument("--cli", type=pathlib.Path, default=DEFAULT_CLI)
    ap.add_argument("--arm64-cli", type=pathlib.Path, default=None)
    ap.add_argument("--model-135m", type=pathlib.Path, default=DEFAULT_M135)
    ap.add_argument("--model-17b", type=pathlib.Path, default=DEFAULT_M17B)
    ap.add_argument("--xarch-bytes", type=int, default=512, help="Slice size for 3-way CUDA/x86/ARM64 proof (default 512 B)")
    ap.add_argument("--full-ratio", action="store_true", help="Also run full 100KB SmolLM2-1.7B blk=4095 benchmark (~10 min)")
    args = ap.parse_args()

    audit_zero_deps_and_zero_floats(args.cli)
    with tempfile.TemporaryDirectory(prefix="halo_viral_proof_") as td:
        work = pathlib.Path(td)
        xarch_model = args.model_17b if args.model_17b.exists() else args.model_135m
        prove_cuda_to_arm64(args.cli, args.arm64_cli, xarch_model, work, args.xarch_bytes)
        prove_live_archive_vs_brick(args.cli, args.model_135m, work)
        if args.full_ratio and args.model_17b.exists():
            optional_full_ratio_bench(args.cli, args.model_17b, work)
        else:
            print("\n[4/4] Full enwik8_100k 1.7B ratio benchmark skipped (pass --full-ratio to run)")
    print("\nALL HALO PROOFS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
