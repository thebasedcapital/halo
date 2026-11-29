#!/usr/bin/env python3
"""HSEM1 tests: passage-plan parity with the Python reference, payload identity, decode independence,
exact MCP citations. Model-backed parts skip (exit 0 with a note) when the pinned GGUF is absent.

usage: test_hsem.py halo_archive_cli halo_hsem_test halo_container_cli
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "hsem"))
import passages  # noqa: E402
import mcp_demo  # noqa: E402

CLI, UNIT, CCLI = [os.path.abspath(a) for a in sys.argv[1:4]]
failures = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        failures.append(what)


def run(*args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kw).stdout


def sha(path_or_bytes, start=0, end=None):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else open(path_or_bytes, "rb").read()
    return hashlib.sha256(data[start:end]).hexdigest()


tmp = tempfile.mkdtemp(prefix="hsem-test-")
try:
    # 1. Passage plan parity (C++ == Python reference) on awkward inputs.
    cases = {
        "empty": b"",
        "no-newline": b"word " * 1500,
        "long-lines": (b"x" * 5000 + b"\n") + (b"yy " * 2500 + b"\n") + b"tail\n",
        "unicode": ("é" * 3000 + "\n" + "日本語のテキスト " * 700 + "\n").encode(),
        "tiny-tail": b"a" * 790 + b"\n" + b"b\n",
        "paragraphs": b"".join(b"paragraph %d " % i + b"lorem ipsum " * (i % 40) + b"\n" for i in range(300)),
    }
    corpus = "/home/dell/halo-bench/enwik8_100k"
    if os.path.exists(corpus):
        cases["enwik8_100k"] = open(corpus, "rb").read()
    for name, data in cases.items():
        path = os.path.join(tmp, "plan-" + name)
        open(path, "wb").write(data)
        got = [tuple(map(int, l.split())) for l in run(UNIT, "plan", path).splitlines()]
        check(got == passages.plan(data), f"plan parity: {name} ({len(got)} passages)")

    # 2. Model-backed identity / decode-independence / citations.
    model = os.environ.get("HDET1_MODEL") or os.path.join(ROOT, "build", "autoresearch-models", "SmolLM2-135M-Instruct-Q8_0.gguf")
    if not os.path.exists(model):
        print(f"skip: pinned HDET1 model not found ({model}); model-backed checks not run")
    else:
        env = dict(os.environ, HDET1_THREADS=os.environ.get("HDET1_THREADS", "2"))
        src = os.path.join(tmp, "src")
        os.makedirs(src)
        text = open(corpus, "rb").read() if os.path.exists(corpus) else b"".join(b"Line %d about archives, hashes and anarchism.\n" % i for i in range(120))
        open(os.path.join(src, "a.txt"), "wb").write(text[6000:8600])
        open(os.path.join(src, "b.txt"), "wb").write(text[55000:57400])
        base = [CLI, "pack", src]
        flags = ["--no-index", "--no-context", "--parity", "off", "--codec", "llm-ac-det", "--model", model]
        plain, with_hsem, with_hsem2 = (os.path.join(tmp, n) for n in ("plain.halo", "hsem.halo", "hsem2.halo"))
        subprocess.run(base + [plain] + flags, check=True, capture_output=True, env=env)
        subprocess.run(base + [with_hsem] + flags + ["--hsem"], check=True, capture_output=True, env=env)
        subprocess.run(base + [with_hsem2] + flags + ["--hsem"], check=True, capture_output=True, env=env)
        check(sha(with_hsem) == sha(with_hsem2), "--hsem archives are deterministic (same sha256 twice)")

        ma, mb = json.loads(run(CCLI, "metadata", plain)), json.loads(run(CCLI, "metadata", with_hsem))
        check(ma["chunks"] == mb["chunks"], "chunk table (offsets, sizes, payload_sha256) identical with and without HSEM")
        check("hsem" in mb["layout"]["sections"] and "hsem" not in ma["layout"]["sections"], "only the HSEM archive has an hsem section")
        end_plain = ma["layout"]["block_map_offset"]
        hs = mb["layout"]["sections"]["hsem"]
        a_bytes, b_bytes = open(plain, "rb").read(), open(with_hsem, "rb").read()
        store_start = ma["layout"]["chunk_store_offset"]
        check(a_bytes[store_start:end_plain] == b_bytes[store_start:end_plain], "HLN6 chunk store bytes identical (sha256 %s)" % sha(a_bytes, store_start, end_plain)[:16])
        check(hs["offset"] == end_plain, "HSEM section is appended right after the unchanged chunk store")
        strip = lambda m: {k: v for k, v in m.items() if k not in ("layout", "_metadata_offset")}
        check(strip(ma) == strip(mb), "metadata identical except layout (section table / metadata offset)")
        la, lb = dict(ma["layout"]), dict(mb["layout"])
        for k in ("block_map_offset", "trailing_index_offset"):
            la.pop(k, None), lb.pop(k, None)
        sa, sb = dict(la.pop("sections")), dict(lb.pop("sections"))
        sb.pop("hsem")
        check(la == lb and sa == sb, "layout identical except hsem section + metadata offsets")

        # Decode never reads HSEM: destroy the section bytes and unpack.
        broken = os.path.join(tmp, "broken.halo")
        blob = bytearray(b_bytes)
        for i in range(hs["offset"], hs["offset"] + hs["stored_size"]):
            blob[i] ^= 0xFF
        open(broken, "wb").write(bytes(blob))
        for label, arch in (("HSEM archive", with_hsem), ("archive with destroyed HSEM bytes", broken)):
            out = os.path.join(tmp, "out-" + os.path.basename(arch))
            subprocess.run([CLI, "unpack", arch, out], check=True, capture_output=True, env=env)
            ok = all(open(os.path.join(out, f), "rb").read() == open(os.path.join(src, f), "rb").read() for f in ("a.txt", "b.txt"))
            check(ok, f"unpack of {label} reproduces the input byte for byte")
        r = subprocess.run([CLI, "semantic", broken, "--query", "anarchism"], capture_output=True, text=True, env=env)
        check(r.returncode != 0 and "sha256 mismatch" in r.stderr, "destroyed HSEM section is rejected at query time (sha256 check)")

        # Query: ranges inside files, repeatable, citations resolve through the MCP server.
        q = "workers striking against the state"
        out1 = run(CLI, "semantic", with_hsem, "--query", q, "--limit", "4", env=env)
        out2 = run(CLI, "semantic", with_hsem, "--query", q, "--limit", "4", env=env)
        row = json.loads(out1)
        check(json.loads(out1)["hits"] == json.loads(out2)["hits"], "semantic ranking is repeatable")
        sizes = {"a.txt": 2600, "b.txt": 2400}
        check(len(row["hits"]) == 4 and all(0 <= h["start"] < h["end"] <= sizes[h["path"]] for h in row["hits"]), "hits are byte ranges inside their files")
        env2 = dict(env, HALO_ARCHIVE_CLI=CLI)
        mcp = mcp_demo.Mcp(CLI, with_hsem, env=env2)
        mcp.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        check("semantic_search" in [t["name"] for t in mcp.call("tools/list")["tools"]], "MCP offers semantic_search when HSEM1 exists")
        err, text_out = mcp.tool("semantic_search", {"query": q, "limit": 3})
        res = json.loads(text_out)
        _, info = mcp.tool("archive_info", {})
        check(json.loads(info)["bytes_decoded"] == 0 and json.loads(info)["capabilities"]["hsem_index"], "semantic_search answers from receipts without decoding any file")
        good = not err and len(res["results"]) == 3 and all(not r_["verified"] for r_ in res["results"])
        for r_ in res["results"]:
            rd = mcp.call("resources/read", {"uri": r_["citation_uri"]})["contents"][0]
            good &= hashlib.sha256(rd["text"].encode()).hexdigest() == r_["span_sha256"]
            f = open(os.path.join(src, r_["path"]), "rb").read().decode()
            lines = f.splitlines(keepends=True)
            good &= "".join(lines[r_["start_line"] - 1:r_["end_line"]]) == rd["text"]
            good &= r_["citation_uri"] == f"halo:///{r_['path']}#L{r_['start_line']}-L{r_['end_line']}"
        check(good, "semantic_search citations resolve via resources/read to exactly the cited lines (span_sha256 matches)")
        err, vtext = mcp.tool("semantic_search", {"query": q, "limit": 3, "verify": True})
        vres = json.loads(vtext)
        check(not err and all(r_["verified"] and r_["preview"] for r_ in vres["results"]) and [r_["span_sha256"] for r_ in vres["results"]] == [r_["span_sha256"] for r_ in res["results"]],
              "verify=true decodes, re-checks every receipt against the bytes and returns the same citations")
        err, _ = mcp.tool("semantic_search", {"query": ""})
        check(err, "semantic_search rejects an empty query")
        mcp.close()
        mcp = mcp_demo.Mcp(CLI, plain, env=env2)
        mcp.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        check("semantic_search" not in [t["name"] for t in mcp.call("tools/list")["tools"]], "MCP hides semantic_search without HSEM")
        mcp.close()

        # 3. HSEM3 (v3 FlyHash) & HSEM2 (v2 B=1 & B=2) vs legacy HSEM1 (v1) interoperability and section size reduction.
        v1_arc = os.path.join(tmp, "hsem_v1.halo")
        v2_b1_arc = os.path.join(tmp, "hsem_v2_b1.halo")
        v3_arc = os.path.join(tmp, "hsem_v3.halo")
        subprocess.run(base + [v1_arc] + flags + ["--hsem"], check=True, capture_output=True, env=dict(env, HALO_HSEM_VERSION="1"))
        subprocess.run(base + [v2_b1_arc] + flags + ["--hsem-mode", "rabitq1"], check=True, capture_output=True, env=env)
        subprocess.run(base + [v3_arc] + flags + ["--hsem-mode", "flyhash"], check=True, capture_output=True, env=env)
        mv1 = json.loads(run(CCLI, "metadata", v1_arc))
        mv2_b1 = json.loads(run(CCLI, "metadata", v2_b1_arc))
        mv3 = json.loads(run(CCLI, "metadata", v3_arc))
        hs_v1 = mv1["layout"]["sections"]["hsem"]["stored_size"]
        hs_v2_def = hs["stored_size"]
        hs_v2_b1 = mv2_b1["layout"]["sections"]["hsem"]["stored_size"]
        hs_v3 = mv3["layout"]["sections"]["hsem"]["stored_size"]
        check(hs_v3 < hs_v2_b1 < hs_v2_def < hs_v1, f"HSEM shrinks section size (v1={hs_v1} B -> v2 B=2={hs_v2_def} B -> v2 B=1={hs_v2_b1} B -> v3 FlyHash={hs_v3} B)")
        out_v1 = json.loads(run(CLI, "semantic", v1_arc, "--query", q, "--limit", "4", env=env))
        out_v2_b1 = json.loads(run(CLI, "semantic", v2_b1_arc, "--query", q, "--limit", "4", env=env))
        out_v3 = json.loads(run(CLI, "semantic", v3_arc, "--query", q, "--limit", "4", env=env))
        out_v3_2 = json.loads(run(CLI, "semantic", v3_arc, "--query", q, "--limit", "4", env=env))
        check(len(out_v1["hits"]) == 4 and len(out_v2_b1["hits"]) == 4 and len(out_v3["hits"]) == 4 and out_v3["hits"] == out_v3_2["hits"],
              "HSEM1 (v1), HSEM2 (--hsem-mode rabitq1), and HSEM3 (--hsem-mode flyhash) all decode and search cleanly & deterministically")
        halo_cli = os.path.join(os.path.dirname(CLI), "halo_cli")
        if os.path.exists(halo_cli):
            out_wrapper = json.loads(run(halo_cli, "semantic", v3_arc, "--query", q, "--limit", "4", env=env))
            check(out_wrapper["hits"] == out_v3["hits"], "top-level halo_cli forwards semantic identically to halo_archive_cli")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("FAILED: %d" % len(failures) if failures else "all HSEM tests passed")
sys.exit(1 if failures else 0)
