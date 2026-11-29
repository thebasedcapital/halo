#!/usr/bin/env python3
"""End-to-end test for `halo_archive_cli` pack/cat/mcp.

Usage: python3 test_mcp.py /path/to/halo_archive_cli

Standard library only. Builds a source tree in a temporary directory, packs it
with and without the in-archive index, and exercises the MCP stdio server.
Every server read is guarded by a timeout so the test cannot hang. Exits
non-zero with a message on the first failed check.
"""

import base64
import hashlib
import json
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path

REPLY_TIMEOUT_S = 30.0
EXIT_TIMEOUT_S = 10.0
PACK_TIMEOUT_S = 300.0
CAT_TIMEOUT_S = 60.0

ALPHA = (
    "# Alpha notes\n"
    "\n"
    "The zephyrine channel carries alpha data.\n"
    "Second line of alpha.\n"
    "Third line of alpha.\n"
)
MAIN_PY = (
    "import sys\n"
    "\n"
    "\n"
    "def launch_rocket():\n"
    "    print('ok')\n"
    "\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    pass\n"
)
README = "Spaces in names are fine.\r\nSecond line."
LONG_TXT = "".join(f"line {i}\n" for i in range(1, 5001))
BLOB = bytearray(bytes(range(256)) * 16)
BLOB[:8] = b"\0" * 8

SOURCES = {
    "notes/alpha.md": ALPHA.encode("utf-8"),
    "src/main.py": MAIN_PY.encode("utf-8"),
    "data/blob.bin": bytes(BLOB),
    "long.txt": LONG_TXT.encode("utf-8"),
    "docs/read me.txt": README.encode("utf-8"),
}

EXPECTED_TOOLS = {"archive_info", "list_files", "read_file", "search", "grep", "verify"}


def check(name):
    print(f"ok {name}", flush=True)


def write_tree(root):
    for rel, data in SOURCES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def run_pack(cli, src, out, extra):
    cmd = [cli, "pack", str(src), str(out)] + extra
    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=PACK_TIMEOUT_S,
    )
    assert proc.returncode == 0, (
        f"pack {' '.join(extra)} failed with rc={proc.returncode}: "
        f"{proc.stderr.decode('utf-8', 'replace')}"
    )


def test_cat(cli, archive):
    proc = subprocess.run(
        [cli, "cat", str(archive), "notes/alpha.md"],
        capture_output=True,
        timeout=CAT_TIMEOUT_S,
    )
    assert proc.returncode == 0, (
        f"cat failed with rc={proc.returncode}: {proc.stderr.decode('utf-8', 'replace')}"
    )
    assert proc.stdout == SOURCES["notes/alpha.md"], "cat output differs from source bytes"
    check("cat notes/alpha.md matches source bytes")


class McpServer:
    """One `halo_archive_cli mcp` process speaking newline-delimited JSON-RPC."""

    def __init__(self, cli, archive, budget=None):
        env = dict(os.environ)
        env.pop("HALO_PASSWORD", None)
        env.pop("HALO_MCP_MAX_DECODE_BYTES", None)
        if budget is not None:
            env["HALO_MCP_MAX_DECODE_BYTES"] = str(budget)
        self.proc = subprocess.Popen(
            [cli, "mcp", str(archive)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.next_id = 1

    def send_raw(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def send(self, obj):
        self.send_raw(json.dumps(obj))

    def read_line(self):
        ready, _, _ = select.select([self.proc.stdout], [], [], REPLY_TIMEOUT_S)
        if not ready:
            raise AssertionError(f"no reply from server within {REPLY_TIMEOUT_S:.0f}s")
        line = self.proc.stdout.readline()
        if line == "":
            raise AssertionError(f"server closed stdout; stderr: {self.stderr_after_exit()}")
        return json.loads(line)

    def stderr_after_exit(self):
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return "<process still running>"
        return self.proc.stderr.read()

    def request(self, method, params=None):
        rid = self.next_id
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        resp = self.read_line()
        assert resp.get("id") == rid, (
            f"{method}: expected response id {rid}, got {resp!r}"
        )
        return resp

    def call(self, name, arguments):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, f"tools/call {name} returned error: {resp['error']!r}"
        return resp["result"]

    def finish(self):
        """Close stdin and require a clean exit within EXIT_TIMEOUT_S."""
        try:
            out, err = self.proc.communicate(timeout=EXIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.communicate()
            raise AssertionError(f"server did not exit within {EXIT_TIMEOUT_S:.0f}s of stdin close")
        assert out == "", f"unexpected trailing stdout from server: {out!r}"
        assert self.proc.returncode == 0, (
            f"server exited with rc={self.proc.returncode}: {err}"
        )

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def initialize(server):
    resp = server.request(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    )
    assert "error" not in resp, f"initialize failed: {resp.get('error')!r}"
    result = resp["result"]
    assert result.get("protocolVersion") == "2025-06-18", (
        f"unexpected protocolVersion: {result.get('protocolVersion')!r}"
    )
    assert result.get("serverInfo", {}).get("name") == "halo", (
        f"unexpected serverInfo: {result.get('serverInfo')!r}"
    )
    assert "tools" in result.get("capabilities", {}), "capabilities lacks tools"
    instructions = result.get("instructions")
    assert isinstance(instructions, str) and instructions, "instructions missing or empty"
    return result


def test_plain_server(cli, archive):
    server = McpServer(cli, archive)
    try:
        initialize(server)
        check("initialize negotiates 2025-06-18 with halo serverInfo")

        server.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        resp = server.request("ping")
        assert resp.get("result") == {}, f"ping result unexpected: {resp!r}"
        check("notifications/initialized produces no response")

        result = server.request("tools/list")["result"]
        names = {t["name"] for t in result["tools"]}
        assert names == EXPECTED_TOOLS, f"tools/list names {sorted(names)} != {sorted(EXPECTED_TOOLS)}"
        check("tools/list names")

        result = server.call("archive_info", {})
        assert not result.get("isError"), "archive_info returned isError"
        info = json.loads(result["content"][0]["text"])
        assert info["files"] == 5, f"archive_info files={info['files']!r}, expected 5"
        assert info["max_decode_bytes"] is None, info
        assert info["bytes_decoded"] == 0, info
        check("archive_info file count")

        result = server.call("list_files", {"glob": "**/*.md"})
        payload = json.loads(result["content"][0]["text"])
        paths = [f["path"] for f in payload["files"]]
        assert paths == ["notes/alpha.md"], f"glob **/*.md matched {paths!r}"
        unit = payload["files"][0]["decode_unit"]
        assert set(unit) == {"codec", "unit_raw_bytes", "shared_with_files"}, unit
        assert isinstance(unit["codec"], str) and unit["codec"], unit
        assert unit["unit_raw_bytes"] == len(SOURCES["notes/alpha.md"]), unit
        assert unit["shared_with_files"] == 0, unit
        check("list_files glob **/*.md")

        result = server.call("list_files", {"limit": 2})
        payload = json.loads(result["content"][0]["text"])
        assert len(payload["files"]) == 2, f"limit 2 returned {len(payload['files'])} files"
        assert payload.get("next_offset") == 2, f"next_offset={payload.get('next_offset')!r}"
        check("list_files limit and next_offset")

        result = server.call("read_file", {"path": "notes/alpha.md"})
        assert not result.get("isError"), "read_file notes/alpha.md returned isError"
        text = result["content"][0]["text"]
        assert "(verified)" in text.split("\n", 1)[0], "read_file header lacks (verified)"
        body = text.split("\n\n", 1)[1]
        assert body == ALPHA, "read_file text body differs from source"
        receipt = result["structuredContent"]
        assert receipt["decode_unit"] == unit, receipt
        assert receipt["span_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest(), receipt
        assert receipt["citation_uri"] == "halo:///notes/alpha.md#L1-L5", receipt
        resp = server.request("resources/read", {"uri": receipt["citation_uri"]})
        assert resp["result"]["contents"][0]["text"] == body, resp
        check("read_file decode receipt, span SHA-256 and roundtrip citation")
        check("read_file text body byte-exact and verified")

        result = server.call("read_file", {"path": "long.txt", "start_line": 4999})
        text = result["content"][0]["text"]
        header = text.split("\n", 1)[0]
        assert "truncated" not in header, f"tail read unexpectedly truncated: {header!r}"
        lines = text.split("\n\n", 1)[1].splitlines()
        assert lines == ["line 4999", "line 5000"], f"tail lines {lines!r}"
        check("read_file start_line tail")

        result = server.call("read_file", {"path": "long.txt", "max_lines": 10})
        header = result["content"][0]["text"].split("\n", 1)[0]
        assert "continue with start_line=11" in header, f"missing continuation hint: {header!r}"
        check("read_file truncation continuation hint")

        result = server.call("read_file", {"path": "data/blob.bin"})
        payload = json.loads(result["content"][0]["text"])
        assert payload.get("binary") is True, f"blob text read not flagged binary: {payload!r}"
        check("read_file binary detection in text mode")

        result = server.call(
            "read_file",
            {"path": "data/blob.bin", "encoding": "base64", "byte_offset": 0, "byte_length": 4096},
        )
        assert not result.get("isError"), "base64 read_file returned isError"
        decoded = base64.b64decode(result["content"][1]["text"])
        assert decoded == bytes(BLOB), "base64 read_file bytes differ from source"
        check("read_file base64 byte-exact")

        result = server.call("read_file", {"path": "nope.txt"})
        assert result.get("isError") is True, "missing path did not set isError"
        check("read_file unknown path isError")

        result = server.call("grep", {"pattern": r"launch_\w+"})
        payload = json.loads(result["content"][0]["text"])
        matches = payload["matches"]
        expected_line = MAIN_PY.splitlines().index("def launch_rocket():") + 1
        assert len(matches) == 1, f"launch_\\w+ matched {len(matches)} times: {matches!r}"
        assert matches[0]["path"] == "src/main.py", f"grep path {matches[0]['path']!r}"
        assert matches[0]["line"] == expected_line, (
            f"grep line {matches[0]['line']!r}, expected {expected_line}"
        )
        check("grep regex single match with line number")
        citation = matches[0]["citation_uri"]
        assert citation == f"halo:///src/main.py#L{expected_line}-L{expected_line}", matches
        resp = server.request("resources/read", {"uri": citation})
        assert resp["result"]["contents"][0]["text"] == "def launch_rocket():\n", resp
        check("grep citation reads exactly its matching line")

        result = server.call("grep", {"pattern": "("})
        assert result.get("isError") is True, "invalid regex did not set isError"
        check("grep invalid regex isError")

        result = server.call("grep", {"pattern": "ZEPHYRINE", "literal": True, "ignore_case": True})
        payload = json.loads(result["content"][0]["text"])
        expected_line = ALPHA.splitlines().index(
            next(l for l in ALPHA.splitlines() if "zephyrine" in l)
        ) + 1
        hits = [(m["path"], m["line"]) for m in payload["matches"]]
        assert ("notes/alpha.md", expected_line) in hits, f"literal grep hits {hits!r}"
        check("grep literal ignore_case match on alpha.md")

        result = server.call("search", {"query": "zephyrine"})
        payload = json.loads(result["content"][0]["text"])
        assert payload.get("mode") == "scan", f"plain archive search mode {payload.get('mode')!r}"
        assert payload["results"][0]["path"] == "notes/alpha.md", (
            f"search top result {payload['results'][0]['path']!r}"
        )
        check("search scan fallback on plain archive")

        resp = server.request("resources/list")
        uris = [r["uri"] for r in resp["result"]["resources"]]
        uri = "halo:///docs/read%20me.txt"
        assert uri in uris, f"resource {uri} not listed"
        resp = server.request("resources/read", {"uri": uri})
        assert "error" not in resp, f"resources/read failed: {resp.get('error')!r}"
        assert resp["result"]["contents"][0]["text"] == README, "resource text differs from source"
        check("resources/list and resources/read byte-exact")
        result = server.call("read_file", {"path": "docs/read me.txt"})
        body = result["content"][0]["text"].split("\n\n", 1)[1]
        assert body == README, repr(body)
        assert result["structuredContent"]["span_sha256"] == hashlib.sha256(README.encode()).hexdigest()
        resp = server.request("resources/read", {"uri": uri + "#L2-L2"})
        assert resp["result"]["contents"][0]["text"] == "Second line.", resp
        resp = server.request("resources/read", {"uri": uri + "#L1-L1"})
        assert resp["result"]["contents"][0]["text"] == "Spaces in names are fine.\r\n", resp
        for fragment in ("#L2-L1", "#L1-L99", "#L0-L1", "#junk"):
            resp = server.request("resources/read", {"uri": uri + fragment})
            assert resp.get("error", {}).get("code") == -32602, resp
        check("fragment resources preserve CRLF and missing final newline; reject invalid spans")

        resp = server.request("foo/bar")
        assert resp.get("error", {}).get("code") == -32601, f"unknown method response {resp!r}"
        check("unknown method -32601")

        server.send_raw("not json")
        resp = server.read_line()
        assert resp.get("error", {}).get("code") == -32700, f"malformed line response {resp!r}"
        check("malformed JSON -32700")

        result = server.call("verify", {})
        payload = json.loads(result["content"][0]["text"])
        assert payload.get("ok") is True, f"verify not ok: {payload!r}"
        check("verify ok")

        server.finish()
        check("server exits 0 after stdin close")
    finally:
        server.kill()


def test_indexed_server(cli, archive):
    server = McpServer(cli, archive, budget=0)
    try:
        initialize(server)
        result = server.call("search", {"query": "zephyrine"})
        payload = json.loads(result["content"][0]["text"])
        assert payload.get("mode") == "index", f"search mode {payload.get('mode')!r}"
        assert payload["results"][0]["path"] == "notes/alpha.md", (
            f"indexed search top result {payload['results'][0]['path']!r}"
        )
        tools = {t["name"] for t in server.request("tools/list")["result"]["tools"]}
        assert "hybrid_search" in tools, f"indexed archive missing hybrid_search: {sorted(tools)}"
        hres = server.call("hybrid_search", {"query": "zephyrine"})
        assert not hres.get("isError"), hres
        hpayload = json.loads(hres["content"][0]["text"])
        assert hpayload.get("mode") == "lexical_only", hpayload
        assert hpayload.get("bytes_decoded") == 0, hpayload
        assert hpayload["results"][0]["path"] == "notes/alpha.md", hpayload
        assert hpayload["results"][0]["rrf_score"] == 1000000 // (60 + 1), hpayload
        assert hpayload["results"][0]["sources"] == ["lexical"], hpayload
        info = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info["bytes_decoded"] == 0 and info["max_decode_bytes"] == 0, info
        assert info["capabilities"]["hybrid_search"] is True, info
        result = server.call("search", {"query": "absentneedlexyz"})
        assert result.get("isError") is True, result
        check("indexed hits & hybrid_search use zero decode budget; index-miss scan fallback respects budget")
        server.finish()
        check("indexed server exits 0 after stdin close")
    finally:
        server.kill()


def test_budget(cli, archive):
    server = McpServer(cli, archive, budget=0)
    try:
        initialize(server)
        for name, args in (
            ("read_file", {"path": "notes/alpha.md"}),
            ("grep", {"pattern": "zephyrine"}),
            ("search", {"query": "zephyrine"}),
            ("verify", {}),
        ):
            result = server.call(name, args)
            assert result.get("isError") is True, (name, result)
            message = result["content"][0]["text"]
            assert "decode unit size " in message and "budget 0 bytes" in message, message
        info = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info["max_decode_bytes"] == 0 and info["bytes_decoded"] == 0, info
        resp = server.request("resources/read", {"uri": "halo:///notes/alpha.md#L1-L1"})
        assert "budget 0 bytes" in resp["error"]["message"], resp
        server.finish()
        check("zero budget refuses read_file, grep, scan search, verify and resource reads before decoding")
    finally:
        server.kill()

    budget = len(SOURCES["notes/alpha.md"])
    server = McpServer(cli, archive, budget=budget)
    try:
        initialize(server)
        for _ in range(2):
            result = server.call("read_file", {"path": "notes/alpha.md", "max_lines": 1})
            assert not result.get("isError"), result
        result = server.call("grep", {"pattern": "zephyrine", "glob": "**/*.md"})
        assert not result.get("isError"), result
        info = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info["bytes_decoded"] == budget and info["max_decode_bytes"] == budget, info
        result = server.call("read_file", {"path": "long.txt"})
        assert result.get("isError") is True, result
        assert "budget 0 bytes" in result["content"][0]["text"], result
        server.finish()
        check(f"exact {budget}-byte session budget counts a unit once; cached reads and grep are free")
    finally:
        server.kill()

    budget = sum(len(data) for data in SOURCES.values())
    server = McpServer(cli, archive, budget=budget)
    try:
        initialize(server)
        result = server.call("read_file", {"path": "notes/alpha.md"})
        assert not result.get("isError"), result
        result = server.call("verify", {})
        assert not result.get("isError"), result
        info = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info["bytes_decoded"] == budget, info
        result = server.call("verify", {})
        assert result.get("isError") is True, result
        assert "budget 0 bytes" in result["content"][0]["text"], result
        server.finish()
        check(f"verify preflights and charges only uncached units within a {budget}-byte budget")
    finally:
        server.kill()


def test_solid_receipts(cli, archive):
    server = McpServer(cli, archive)
    try:
        initialize(server)
        rows = json.loads(server.call("list_files", {})["content"][0]["text"])["files"]
        shared = [row for row in rows if row["decode_unit"]["shared_with_files"] > 0]
        assert shared, rows
        unit = shared[0]["decode_unit"]
        assert unit["unit_raw_bytes"] > shared[0]["size"], shared[0]
        peers = [row for row in shared if row["decode_unit"] == unit]
        assert len(peers) == unit["shared_with_files"] + 1, peers
        assert unit["unit_raw_bytes"] == sum(row["size"] for row in peers), peers
        server.finish()
    finally:
        server.kill()
    server = McpServer(cli, archive, budget=unit["unit_raw_bytes"])
    try:
        initialize(server)
        for row in peers:
            result = server.call("read_file", {"path": row["path"]})
            assert not result.get("isError"), result
        info = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info["bytes_decoded"] == unit["unit_raw_bytes"], info
        server.finish()
        check(f"solid receipt: {unit}; all group members share one budget charge")
    finally:
        server.kill()


def test_citation_edges(cli, root):
    src, archive = root / "edge_sources", root / "edges.halo"
    src.mkdir()
    fixtures = {
        "empty.txt": b"",
        "hash #.txt": "first \u2603\r\nlast \u03bb".encode("utf-8"),
        "longline.txt": b"a" * 1500 + b"\nlast",
        "nonutf8.txt": b"looks like text but \xff is not UTF-8\n",
    }
    for path, raw in fixtures.items():
        (src / path).write_bytes(raw)
    run_pack(cli, src, archive, ["--codec", "raw", "--no-solid", "--no-index"])
    server = McpServer(cli, archive)
    try:
        initialize(server)
        for path in ("empty.txt", "hash #.txt", "longline.txt"):
            result = server.call("read_file", {"path": path})
            assert not result.get("isError"), result
            body = result["content"][0]["text"].split("\n\n", 1)[1]
            receipt = result["structuredContent"]
            assert body.encode("utf-8") == fixtures[path], result
            assert receipt["span_sha256"] == hashlib.sha256(fixtures[path]).hexdigest(), receipt
            resp = server.request("resources/read", {"uri": receipt["citation_uri"]})
            assert resp["result"]["contents"][0]["text"] == body, resp
        result = server.call("read_file", {"path": "hash #.txt", "start_line": 2, "max_lines": 1})
        assert result["structuredContent"]["citation_uri"] == "halo:///hash%20%23.txt#L2-L2", result
        body = result["content"][0]["text"].split("\n\n", 1)[1]
        assert result["structuredContent"]["span_sha256"] == hashlib.sha256(body.encode()).hexdigest()
        result = server.call("read_file", {"path": "longline.txt", "max_bytes": 1024})
        assert result.get("isError") and "line exceeds max_bytes" in result["content"][0]["text"], result
        result = server.call("read_file", {"path": "nonutf8.txt"})
        assert json.loads(result["content"][0]["text"])["binary"] is True, result
        resp = server.request("resources/read", {"uri": "halo:///nonutf8.txt"})
        assert base64.b64decode(resp["result"]["contents"][0]["blob"]) == fixtures["nonutf8.txt"], resp
        server.finish()
        check("citations cover empty, Unicode/escaped paths, no-final-newline and whole-line byte caps; non-UTF-8 stays binary")
    finally:
        server.kill()


def test_substr_indexed_server(cli, root):
    src = root / "substr_src"
    src.mkdir()
    code_files = {
        "native/quant.hpp": (
            "#pragma once\n"
            "namespace halo::quant {\n"
            "inline int32_t scale_q16_15(int32_t x) { return x ^ 0x11d; }\n"
            "inline void Codec::encode(uint8_t* buf) { (void)buf; }\n"
            "inline int32_t bias_q16_15(int32_t y) { return y + 0x11d; }\n"
            "}\n"
        ).encode("utf-8"),
        "native/parser.cpp": (
            "#include \"quant.hpp\"\n"
            "// Regex literal: [a-zA-Z0-9_]+::encode\\(\n"
            "void run() {\n"
            "    Codec::encode(nullptr);\n"
            "    auto v = halo::quant::scale_q16_15(42);\n"
            "}\n"
        ).encode("utf-8"),
    }
    for rel, raw in code_files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    archive = root / "substr.halo"
    run_pack(cli, src, archive, ["--substr-index", "--no-index"])

    def expected_hits(pattern_str):
        pat_bytes = pattern_str.encode("utf-8")
        out = []
        for path, data in sorted(code_files.items()):
            start = 0
            while True:
                idx = data.find(pat_bytes, start)
                if idx == -1:
                    break
                out.append((path, idx))
                start = idx + 1
        return out

    # 1. Verify CLI `halo_archive_cli grep` zero-decode HMVR1 search
    for pat in ("_q16_15", "::encode(", "0x11d", "[a-zA-Z0-9_]+::encode\\(", "absent_infix_xyz"):
        expected = expected_hits(pat)
        proc = subprocess.run(
            [cli, "grep", str(archive), pat, "--limit", "20", "--json"],
            capture_output=True,
            text=True,
            timeout=CAT_TIMEOUT_S,
        )
        assert proc.returncode == 0, f"cli grep {pat} failed: {proc.stderr}"
        gout = json.loads(proc.stdout)
        assert gout["zero_decode"] is True and gout["bytes_decoded"] == 0, gout
        assert gout["total_matches"] == len(expected), (pat, gout)
        got_pairs = [(h["path"], h["offset"]) for h in gout["hits"]]
        assert got_pairs == expected, f"cli grep {pat}: got {got_pairs}, expected {expected}"
    check("CLI grep answers code infixes directly from HMVR1 with zero decode")

    # 2. Verify MCP `substring_search` under HALO_MCP_MAX_DECODE_BYTES=0
    server = McpServer(cli, archive, budget=0)
    try:
        initialize(server)
        tools = {t["name"] for t in server.request("tools/list")["result"]["tools"]}
        assert "substring_search" in tools, f"substr-indexed archive missing substring_search: {sorted(tools)}"
        info0 = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info0["capabilities"]["substring_index"] is True, info0
        assert info0["bytes_decoded"] == 0 and info0["max_decode_bytes"] == 0, info0

        for pat, limit in (
            ("_q16_15", 20),
            ("_q16_15", 2),
            ("::encode(", 20),
            ("0x11d", 20),
            ("[a-zA-Z0-9_]+::encode\\(", 20),
            ("absent_infix_xyz", 20),
        ):
            expected = expected_hits(pat)
            expected_count = len(expected)
            res = server.call("substring_search", {"pattern": pat, "limit": limit})
            assert not res.get("isError"), (pat, res)
            payload = json.loads(res["content"][0]["text"])
            assert payload["zero_decode"] is True, payload
            assert payload["bytes_decoded"] == 0, payload
            assert payload["total_matches"] == expected_count, (pat, payload)
            assert len(payload["hits"]) == min(expected_count, limit), (pat, payload)
            assert payload["truncated"] is (expected_count > limit), (pat, payload)
            assert [(h["path"], h["offset"]) for h in payload["hits"]] == expected[:limit], (pat, payload)
            for h in payload["hits"]:
                raw = code_files[h["path"]]
                off = h["offset"]
                assert raw[off:off + len(pat.encode("utf-8"))] == pat.encode("utf-8"), (pat, h)

        info1 = json.loads(server.call("archive_info", {})["content"][0]["text"])
        assert info1["bytes_decoded"] == 0 and info1["max_decode_bytes"] == 0, info1
        server.finish()
        check("MCP substring_search finds code infixes with 0 decoded bytes under HALO_MCP_MAX_DECODE_BYTES=0")
    finally:
        server.kill()


def main():
    if len(sys.argv) != 2:
        print("usage: test_mcp.py /path/to/halo_archive_cli", file=sys.stderr)
        return 2
    cli = sys.argv[1]
    if not os.path.isfile(cli) or not os.access(cli, os.X_OK):
        print(f"halo_archive_cli not found or not executable: {cli}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="halo-mcp-test-") as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "src_tree"
        plain = tmp_path / "plain.halo"
        indexed = tmp_path / "indexed.halo"
        solid = tmp_path / "solid.halo"
        write_tree(src)

        run_pack(cli, src, plain, ["--no-index", "--no-solid"])
        run_pack(cli, src, indexed, ["--index", "--index-budget-floor", "65536"])
        run_pack(cli, src, solid, ["--no-index", "--solid"])
        check("pack plain and indexed archives")

        test_cat(cli, plain)
        test_plain_server(cli, plain)
        test_indexed_server(cli, indexed)
        test_budget(cli, plain)
        test_solid_receipts(cli, solid)
        test_citation_edges(cli, tmp_path)
        test_substr_indexed_server(cli, tmp_path)

    print("all halo mcp checks passed", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
    except subprocess.TimeoutExpired as exc:
        print(f"FAIL: subprocess timed out: {exc}", file=sys.stderr)
        sys.exit(1)
