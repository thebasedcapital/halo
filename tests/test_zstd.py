#!/usr/bin/env python3
"""Native codec compatibility/benchmark tooling; libzstd is only a test oracle.
Usage: test_zstd.py DRIVER [--generate | --benchmark]
"""
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/zstd"
DRIVER = str(Path(sys.argv[1]).resolve())

def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, capture_output=True, **kwargs)

def baseline():
    lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_findFrameCompressedSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    return lib

def prefix_frame(lib, raw, prefix):
    lib.ZSTD_createCCtx.restype = ctypes.c_void_p
    lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
    lib.ZSTD_CCtx_refPrefix.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
    lib.ZSTD_CCtx_refPrefix.restype = ctypes.c_size_t
    lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
    lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t
    lib.ZSTD_CCtx_setPledgedSrcSize.argtypes = [ctypes.c_void_p,ctypes.c_ulonglong]
    lib.ZSTD_CCtx_setPledgedSrcSize.restype = ctypes.c_size_t
    lib.ZSTD_compress2.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
    lib.ZSTD_compress2.restype = ctypes.c_size_t
    ctx = lib.ZSTD_createCCtx()
    assert ctx
    try:
        assert not lib.ZSTD_isError(lib.ZSTD_CCtx_setParameter(ctx,100,19))
        assert not lib.ZSTD_isError(lib.ZSTD_CCtx_setParameter(ctx,101,20))
        assert not lib.ZSTD_isError(lib.ZSTD_CCtx_setPledgedSrcSize(ctx,len(raw)))
        assert not lib.ZSTD_isError(lib.ZSTD_CCtx_refPrefix(ctx,prefix,len(prefix)))
        dest = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(raw)))
        size = lib.ZSTD_compress2(ctx,dest,len(dest),raw,len(raw))
        assert not lib.ZSTD_isError(size)
        return dest.raw[:size]
    finally:
        lib.ZSTD_freeCCtx(ctx)

def generate():
    FIX.mkdir(parents=True, exist_ok=True)
    rng = random.Random(8878)
    raw = (b"RFC 8878 finite state entropy and Huffman literals.\n" * 2500 +
           bytes(rng.randrange(256) for _ in range(5000)) +
           bytes(rng.randrange(32, 127) for _ in range(40000)))
    raw += raw[:100000] + b"\x00" * 150000
    (FIX / "compat.raw").write_bytes(raw)
    manifest = {"producer":run("zstd", "--version").stdout.decode().strip(), "cases":[]}
    for level in (1, 3, 19, 22):
        for checksum in (False, True):
            name = f"level-{level}-{'check' if checksum else 'nocheck'}.zst"
            args = ["zstd", "-q", "-f", f"-{level}", "--check" if checksum else "--no-check"]
            if level == 22:
                args += ["--ultra", "--long=27"]
            run(*args, FIX / "compat.raw", "-o", FIX / name)
            manifest["cases"].append({"frame":name,"raw":"compat.raw"})
    # Preserve real legacy frames from existing archives before cutover. Scan
    # magic and let the old codec determine each exact frame boundary.
    lib = baseline()
    archives = sorted((ROOT / "tests").rglob("*.halo")) + sorted((ROOT / "build/autoresearch-runs").rglob("*.halo"))
    seen = set()
    for archive in archives:
        content = archive.read_bytes()
        pos = 0
        while True:
            pos = content.find(b"\x28\xb5\x2f\xfd",pos)
            if pos < 0: break
            tail = content[pos:]
            size = lib.ZSTD_findFrameCompressedSize(tail,len(tail))
            decoded = lib.ZSTD_getFrameContentSize(tail,len(tail))
            pos += 4
            if lib.ZSTD_isError(size) or size > 65536 or decoded > 2*1024*1024: continue
            frame = tail[:size]
            key = hashlib.sha256(frame).hexdigest()
            if key in seen: continue
            output = ctypes.create_string_buffer(decoded)
            result = lib.ZSTD_decompress(output,decoded,frame,len(frame))
            if lib.ZSTD_isError(result): continue
            seen.add(key)
            name = f"archive-{len(seen)}"
            (FIX / f"{name}.zst").write_bytes(frame)
            (FIX / f"{name}.raw").write_bytes(output.raw[:result])
            manifest["cases"].append({"frame":f"{name}.zst","raw":f"{name}.raw","source":str(archive.relative_to(ROOT)),"offset":pos-4})
            if len(seen) >= 12: break
        if len(seen) >= 12: break
    # Explicit raw dictionary and raw-prefix fixtures exercise delta offset
    # history, not trained dictionaries (which HALO does not create).
    dictionary = b"HSY1DICT" + raw[:100000]
    (FIX / "dictionary.raw").write_bytes(dictionary)
    run("zstd","-q","-f","-19","-D",FIX/"dictionary.raw",FIX/"compat.raw","-o",FIX/"dictionary.zst")
    manifest["cases"].append({"frame":"dictionary.zst","raw":"compat.raw","dictionary":"dictionary.raw"})
    with tempfile.TemporaryDirectory(prefix="halo-zstd-train-") as work:
        work = Path(work)
        samples = []
        for i in range(64):
            sample = work / f"sample-{i}.bin"
            sample.write_bytes(raw[i * 137:i * 137 + 10000] + rng.randbytes(200))
            samples.append(sample)
        run("zstd","-q","-f","--train","--maxdict=4096",*samples,"-o",FIX/"trained.dict")
    run("zstd","-q","-f","-19","-D",FIX/"trained.dict",FIX/"compat.raw","-o",FIX/"trained.zst")
    manifest["cases"].append({"frame":"trained.zst","raw":"compat.raw","dictionary":"trained.dict"})
    run("zstd","-q","-f","-19","--no-content-size",FIX/"compat.raw","-o",FIX/"unknown-size.zst")
    manifest["cases"].append({"frame":"unknown-size.zst","raw":"compat.raw"})
    prefix = bytes.fromhex("37a430ec") + raw
    prefix_input = prefix[:50000] + prefix[130000:180000]
    (FIX/"prefix.dict").write_bytes(prefix)
    (FIX/"prefix.raw").write_bytes(prefix_input)
    (FIX/"prefix.zst").write_bytes(prefix_frame(lib,prefix_input,prefix))
    manifest["cases"].append({"frame":"prefix.zst","raw":"prefix.raw","dictionary":"prefix.dict","prefix":True})
    (FIX / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"generated {len(manifest['cases'])} golden frames from {manifest['producer']}")

def check():
    manifest = json.loads((FIX / "manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="halo-zstd-test-") as tmp:
        tmp = Path(tmp)
        for case in manifest["cases"]:
            dictionary = ["0",FIX / case["dictionary"]] if "dictionary" in case else []
            try:
                run(DRIVER,"dp" if case.get("prefix") else "d",FIX / case["frame"],tmp/"decoded",*dictionary)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"{case['frame']}: {error.stderr.decode()}") from error
            assert (tmp/"decoded").read_bytes() == (FIX/case["raw"]).read_bytes(),case
        for source in (FIX/"compat.raw",FIX/"dictionary.raw"):
            for level in (1,3,19):
                for dictionary in ([],[FIX/"dictionary.raw"],[FIX/"trained.dict"]):
                    run(DRIVER,"c",source,tmp/"encoded",level,*dictionary)
                    run("zstd","-q","-f","-d",tmp/"encoded","-o",tmp/"decoded",*( ["-D",*dictionary] if dictionary else []))
                    assert (tmp/"decoded").read_bytes() == source.read_bytes()
                    run(DRIVER,"d",tmp/"encoded",tmp/"decoded",level,*dictionary)
                    assert (tmp/"decoded").read_bytes() == source.read_bytes()
        run(DRIVER,"cp",FIX/"prefix.raw",tmp/"encoded",19,FIX/"prefix.dict")
        run(DRIVER,"dp",tmp/"encoded",tmp/"decoded",19,FIX/"prefix.dict")
        run("zstd","-q","-f","-d",f"--patch-from={FIX/'prefix.dict'}",tmp/"encoded","-o",tmp/"decoded")
        assert (tmp/"decoded").read_bytes() == (FIX/"prefix.raw").read_bytes()
        # Differential distributions also exercise long-code Huffman trees.
        oracle = baseline()
        rng = random.Random(8878)
        for trial in range(40):
            alphabet = (2,16,100,128,129,200,256)[trial % 7]
            size = (0,1,31,256,1023,4097,131071,150003)[trial % 8]
            data = bytes(min(alphabet - 1,int(rng.expovariate(8/alphabet))) for _ in range(size))
            if trial % 3 == 0: data += data[:size//2]
            (tmp/"random.raw").write_bytes(data)
            for level in (3,19):
                dest = ctypes.create_string_buffer(oracle.ZSTD_compressBound(len(data)))
                encoded = oracle.ZSTD_compress(dest,len(dest),data,len(data),level)
                assert not oracle.ZSTD_isError(encoded)
                (tmp/"random.zst").write_bytes(dest.raw[:encoded])
                run(DRIVER,"d",tmp/"random.zst",tmp/"decoded")
                assert (tmp/"decoded").read_bytes() == data,(trial,level)
                run(DRIVER,"c",tmp/"random.raw",tmp/"random.zst",level)
                run("zstd","-q","-f","-d",tmp/"random.zst","-o",tmp/"decoded")
                assert (tmp/"decoded").read_bytes() == data,(trial,level)
        # Unknown content size and concatenated/skippable frames.
        streaming = run("zstd","-q","-c",input=(FIX/"compat.raw").read_bytes()).stdout
        skip = bytes.fromhex("502a4d18") + (4).to_bytes(4,"little") + b"skip"
        (tmp/"multi.zst").write_bytes(skip+streaming+skip+streaming)
        run(DRIVER,"d",tmp/"multi.zst",tmp/"decoded")
        assert (tmp/"decoded").read_bytes() == (FIX/"compat.raw").read_bytes()*2
        archived_frames = 0
        for archive in sorted((ROOT/"tests").rglob("*.halo")):
            content = archive.read_bytes()
            pos = 0
            while True:
                pos = content.find(b"\x28\xb5\x2f\xfd",pos)
                if pos < 0: break
                tail = content[pos:]
                pos += 4
                encoded = oracle.ZSTD_findFrameCompressedSize(tail,len(tail))
                size = oracle.ZSTD_getFrameContentSize(tail,len(tail))
                if oracle.ZSTD_isError(encoded) or size > 64*1024*1024: continue
                dest = ctypes.create_string_buffer(size)
                result = oracle.ZSTD_decompress(dest,size,tail,encoded)
                if oracle.ZSTD_isError(result): continue # dictionary/prefix fixtures tested above
                (tmp/"archive.zst").write_bytes(tail[:encoded])
                run(DRIVER,"d",tmp/"archive.zst",tmp/"decoded")
                assert (tmp/"decoded").read_bytes() == dest.raw[:result],archive
                archived_frames += 1
        print(f"decoded {archived_frames} independently decodable frames inside all tests/*.halo archives")
    print(f"decoded {len(manifest['cases'])} golden frames; native->zstd round trips, dictionaries, streaming, concatenation passed")

def benchmark():
    lib = baseline()
    with tempfile.TemporaryDirectory(prefix="halo-zstd-bench-") as tmp:
        tmp = Path(tmp)
        sources = []
        for name in ("b3_halo_versions_small","b4_docs_json_corpus"):
            path = tmp / f"{name}.tar"
            run("tar","--sort=name","--mtime=@0","--owner=0","--group=0","--numeric-owner","-cf",path,"-C",ROOT/"build/autoresearch-inputs",name)
            sources.append(path)
        # Use a real binary, not generated high-entropy or repeated pages.
        model = ROOT/"build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        with model.open("rb") as source:
            binary = source.read(20_000_000)
        assert len(binary) == 20_000_000
        path = tmp/"binary-20MB-gguf.bin"; path.write_bytes(binary); sources.append(path)
        rows = []
        for source in sources:
            data = source.read_bytes()
            for level in (3,19):
                for codec in ("libzstd","halo"):
                    if codec == "libzstd":
                        dest = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(data)))
                        begin = time.perf_counter()
                        size = lib.ZSTD_compress(dest,len(dest),data,len(data),level)
                        elapsed = time.perf_counter()-begin
                        assert not lib.ZSTD_isError(size)
                    else:
                        result = run(DRIVER,"cn",source,tmp/"compressed",level).stdout.decode()
                        fields = dict(item.split("=") for item in result.split())
                        size,elapsed = int(fields["output"]),float(fields["seconds"])
                        run(DRIVER,"d",tmp/"compressed",tmp/"decoded")
                        assert (tmp/"decoded").read_bytes() == data
                        run("zstd","-q","-f","-d",tmp/"compressed","-o",tmp/"decoded")
                        assert (tmp/"decoded").read_bytes() == data
                    row = dict(input=source.name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),codec=codec,level=level,checksum=False,encoded_bytes=size,ratio=len(data)/size,MBps=len(data)/elapsed/1e6)
                    rows.append(row); print(json.dumps(row),flush=True)
        (ROOT/"tests/fixtures/zstd/benchmark.json").write_text(json.dumps(rows,indent=2)+"\n")

if "--generate" in sys.argv: generate()
elif "--benchmark" in sys.argv: benchmark()
else: check()
