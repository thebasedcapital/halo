#!/usr/bin/env python3
"""Drives `halo_archive_cli mcp` over stdio: semantic_search -> halo:/// citations with span_sha256 receipts.

usage: mcp_demo.py ARCHIVE.halo "query" [--cli PATH] [--limit N] [--quiet] [--check-citations] [--verify]
Default: prints the ranked citations (no file is decoded). --check-citations also reads every citation through
resources/read and requires sha256(bytes) == span_sha256 (decodes the cited files: minutes for 100 KB of HLN6).
--verify makes the server itself decode and re-check its receipts. Exit 0 only if everything requested passes.
"""
import argparse, hashlib, json, os, subprocess, sys


class Mcp:
    def __init__(self, cli, archive, env=None):
        self.p = subprocess.Popen([cli, "mcp", archive], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0

    def call(self, method, params=None):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}) + "\n")
        self.p.stdin.flush()
        resp = json.loads(self.p.stdout.readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def tool(self, name, args):
        r = self.call("tools/call", {"name": name, "arguments": args})
        return r["isError"], r["content"][0]["text"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("query")
    ap.add_argument("--cli", default=os.environ.get("HALO_ARCHIVE_CLI", "halo_archive_cli"))
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--check-citations", action="store_true")
    ap.add_argument("--verify", action="store_true", help="ask the server to decode and re-check every receipt (slow for big HLN6 files)")
    a = ap.parse_args()
    m = Mcp(a.cli, a.archive)
    try:
        m.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "hsem-demo", "version": "1"}})
        names = [t["name"] for t in m.call("tools/list")["tools"]]
        if "semantic_search" not in names:
            print("semantic_search not offered (archive has no HSEM1 section)")
            return 3
        err, text = m.tool("semantic_search", {"query": a.query, "limit": a.limit, "verify": a.verify})
        if err:
            print("semantic_search failed:", text)
            return 1
        res = json.loads(text)
        ok = True
        for r in res["results"]:
            good = None
            if a.check_citations:
                read = m.call("resources/read", {"uri": r["citation_uri"]})["contents"][0]
                got = hashlib.sha256(read["text"].encode("utf-8")).hexdigest()
                good = got == r["span_sha256"] and read.get("span_sha256") == r["span_sha256"]
                ok &= good
            if not a.quiet:
                print(f"#{r['rank']} cos {r['cosine']}  {r['citation_uri']}  span_sha256 {r['span_sha256'][:16]}…  server-verified: {r['verified']}  resources/read match: {good}")
                if r.get("preview"):
                    print("    " + r["preview"][:160].replace("\n", " "))
        return 0 if ok and res["results"] else 1
    finally:
        m.close()


if __name__ == "__main__":
    sys.exit(main())
