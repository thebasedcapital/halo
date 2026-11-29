#!/usr/bin/env python3
"""Official MCP SDK: full-history indexed search, then explicit small-span proof."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    cli, indexed_archive, span_archive, room = sys.argv[1:]
    before = sorted(p.relative_to(room).as_posix() for p in Path(room).rglob("*"))
    print(f"Extraction directory BEFORE: {before}", flush=True)
    # Index queries prove full-B3 retrieval; a separately labelled specimen avoids
    # a second full 5.2 MB solid-group decode merely to demonstrate citation syntax.
    for archive, indexed in ((indexed_archive, True), (span_archive, False)):
        print("\nMCP target: " + ("FULL B3 indexed history" if indexed else
                                    "SEPARATE 6,871-byte source specimen for grep/read"), flush=True)
        params = StdioServerParameters(command=cli, args=["mcp", archive], cwd=room)
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                initialized = (await session.initialize()).model_dump(by_alias=True)
                print(f"Official MCP SDK -> {initialized['serverInfo']['name']} ({initialized['protocolVersion']})", flush=True)

                async def call(name, args):
                    print(f"\n> {name} {json.dumps(args)}", flush=True)
                    result = (await session.call_tool(name, args)).model_dump(by_alias=True)
                    if result.get("isError"):
                        raise RuntimeError(str(result["content"]))
                    return result

                info = await call("archive_info", {})
                print(info["content"][0]["text"], flush=True)
                if indexed:
                    search = await call("search", {"query": "compression", "limit": 2})
                    payload = json.loads(search["content"][0]["text"])
                    if payload.get("mode") != "index" or not payload.get("results"):
                        raise RuntimeError("Full B3 search must return real indexed hits, not scan fallback")
                    consulted = payload.get("bytes_consulted", {})
                    if not isinstance(consulted, dict) or not isinstance(consulted.get("total"), int) or consulted["total"] <= 0:
                        raise RuntimeError("Indexed search did not report bytes_consulted.total")
                    print(json.dumps(payload, indent=2), flush=True)
                    continue
                grep = await call("grep", {"pattern": "int main", "literal": True,
                                          "glob": "v14/*halo_cli.cpp", "max_matches": 1})
                payload = json.loads(grep["content"][0]["text"])
                print(json.dumps(payload, indent=2), flush=True)
                hit = payload["matches"][0]
                result = await call("read_file", {"path": hit["path"], "start_line": hit["line"], "max_lines": 5})
                print(result["content"][0]["text"], flush=True)
                receipt = result["structuredContent"]
                body = result["content"][0]["text"].split("\n\n", 1)[1]
                if hashlib.sha256(body.encode()).hexdigest() != receipt["span_sha256"]:
                    raise RuntimeError("Read span does not match the server's SHA-256 receipt")
                print("citation_uri: " + receipt["citation_uri"], flush=True)
                print("span_sha256:  " + receipt["span_sha256"], flush=True)
                resource = (await session.read_resource(receipt["citation_uri"])).model_dump(by_alias=True)
                if resource["contents"][0]["text"] != body:
                    raise RuntimeError("Citation did not resolve to the exact same source span")
                print("Citation resource round-trip + independent span SHA-256: MATCH", flush=True)
    after = sorted(p.relative_to(room).as_posix() for p in Path(room).rglob("*"))
    print(f"\nExtraction directory AFTER:  {after}", flush=True)
    if before != after or after:
        raise RuntimeError("The no-extraction directory changed")
    print("Disk entries added: 0. Decoding happened in memory; this is not zero-decode grep/read.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
