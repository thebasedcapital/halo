#!/usr/bin/env python3
"""Regression tests for HALO P0/P3 & frontier upgrades:
1. Single-file and 1..3-file small text trees are not trapped in zstd by defer_xz_for_solid.
2. HIDX4 indexes text files compressed with cm3 (exact recall on standalone cm3 chunks).
3. --profile agent enables --index by default with bounded 256 KiB decode units and fast reads.
4. slim-v3 metadata never strips LLM/HSEM fields on multi-file solid HLN7+HSEM1 archives,
   and O(1) solid HLN7 `cat` decodes single files byte-exactly with per-file SHA-256 verification.
5. MCP `hybrid_search` (deterministic integer RRF fusion of HIDX4 + HSEM1) answers with
   bytes_decoded == 0, and `semantic_search(verify=true)` + `read_file` on a multi-file solid
   HLN7+HSEM1 archive uses the O(1) byte-range decode path and verifies every SHA-256 receipt.
6. --profile archival preserves multi-modal routing (HLN7 for text, safetensors-weight / PNG /
   container-cm3 for non-text) without routing binary files into the LLM lane.
"""
import gzip
import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import zlib

CLI = sys.argv[1]
CCLI = sys.argv[2]


def run(cmd, env=None):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)


def find_hdet1_model():
    candidates = [
        os.environ.get("HDET1_MODEL", ""),
        os.path.join(os.path.dirname(os.path.abspath(CLI)), "autoresearch-models", "SmolLM2-135M-Instruct-Q8_0.gguf"),
        "/home/dell/Projects/halo/build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class McpClient:
    def __init__(self, archive, env=None):
        self.proc = subprocess.Popen(
            [CLI, "mcp", archive],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.next_id = 1

    def request(self, method, params=None):
        rid = self.next_id
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], 120.0)
        assert ready, f"MCP timeout waiting for {method}"
        line = self.proc.stdout.readline()
        assert line, f"MCP closed stdout; stderr={self.proc.stderr.read()}"
        resp = json.loads(line)
        assert resp.get("id") == rid, resp
        return resp

    def init(self):
        resp = self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tenx", "version": "1"}},
        )
        assert "error" not in resp, resp

    def call(self, name, arguments):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, resp
        return resp["result"]

    def close(self):
        self.proc.stdin.close()
        self.proc.stdin = None
        _, err = self.proc.communicate(timeout=15)
        assert self.proc.returncode == 0, f"MCP exited {self.proc.returncode}: {err}"


def make_minimal_png():
    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # 32x32 RGB gradient PNG
    w, h = 32, 32
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter None
        for x in range(w):
            raw.extend(((x * 7) & 0xFF, (y * 9) & 0xFF, ((x + y) * 5) & 0xFF))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def make_minimal_safetensors():
    # Minimal valid safetensors with 128 f16 weights
    n = 128
    header = json.dumps({"w": {"dtype": "F16", "shape": [n], "data_offsets": [0, n * 2]}}).encode("utf-8")
    payload = struct.pack("<" + "H" * n, *([0x3C00] * n))
    return struct.pack("<Q", len(header)) + header + payload


def main():
    with tempfile.TemporaryDirectory(prefix="halo_tenx_") as tmp:
        # 1. Single 32 KiB text file (<= 128 KiB solid threshold) must try cm3, not stay trapped in zstd.
        one_dir = os.path.join(tmp, "one")
        os.makedirs(one_dir)
        text = "".join(
            f"record {i:04d}: alpha_symbol_{i % 19} beta_token_{(i * 7) % 23} payload line {i}\n"
            for i in range(450)
        )
        raw_bytes = text.encode("utf-8")
        with open(os.path.join(one_dir, "sample.txt"), "wb") as f:
            f.write(raw_bytes)

        arc_default = os.path.join(tmp, "one_default.halo")
        run([CLI, "pack", one_dir, arc_default, "--no-index", "--no-context", "--parity", "off"])
        meta = json.loads(run([CCLI, "metadata", arc_default]).stdout)
        chunks = list(meta["chunks"].values())
        assert len(chunks) == 1, f"expected 1 chunk, got {len(chunks)}"
        assert chunks[0]["codec_name"] == "cm3", f"single small text file trapped in {chunks[0]['codec_name']}"
        assert chunks[0]["modality"] != "weight", f"cm3 chunk mislabeled as weight: {chunks[0]['modality']}"
        out_dir = os.path.join(tmp, "one_out")
        run([CLI, "unpack", arc_default, out_dir])
        assert open(os.path.join(out_dir, "sample.txt"), "rb").read() == raw_bytes

        # 2. HIDX4 must index standalone cm3-compressed text files (--no-solid --index).
        idx_dir = os.path.join(tmp, "idx")
        os.makedirs(idx_dir)
        for i in range(5):
            body = (
                f"Document {i} discusses unique_identifier_xyz_{i} and shared architecture notes.\n" * 40
            )
            with open(os.path.join(idx_dir, f"doc{i}.txt"), "w") as f:
                f.write(body)
        arc_idx = os.path.join(tmp, "idx_cm3.halo")
        run([CLI, "pack", idx_dir, arc_idx, "--no-solid", "--index", "--no-context", "--parity", "off",
             "--index-budget-floor", "1000000"])
        for i in range(5):
            res = json.loads(run([CCLI, "search", arc_idx, f"unique_identifier_xyz_{i}", "--limit", "5"]).stdout)
            rows = res if isinstance(res, list) else res.get("results", [])
            paths = [r["path"] for r in rows]
            assert f"doc{i}.txt" in paths, f"HIDX4 missed cm3-coded doc{i}.txt (got {paths})"

        # 3. --profile agent enables --index by default, caps decode units <= 256 KiB, and roundtrips exact.
        agent_dir = os.path.join(tmp, "agent_src")
        os.makedirs(agent_dir)
        for i in range(10):
            # 10 x 40 KiB = 400 KiB total (> 256 KiB cap -> must split into multiple <= 256 KiB units)
            payload = (f"agent_file_{i:02d} rare_marker_q9_{i:02d} " + ("lorem ipsum dolor sit amet " * 4) + "\n") * 280
            with open(os.path.join(agent_dir, f"f{i:02d}.txt"), "w") as f:
                f.write(payload)
        arc_agent = os.path.join(tmp, "agent.halo")
        run([CLI, "pack", agent_dir, arc_agent, "--profile", "agent", "--no-context", "--parity", "off"])
        ameta = json.loads(run([CCLI, "metadata", arc_agent]).stdout)
        assert ameta["trailing_index"]["enabled"] is True, "--profile agent must enable index by default"
        for ch in ameta["chunks"].values():
            assert ch["original_size"] <= 256 * 1024, f"--profile agent exceeded 256 KiB unit cap: {ch['original_size']}"
            assert ch["codec_name"] != "cm3", "--profile agent should skip slow cm3"
        for i in range(10):
            res = json.loads(run([CCLI, "search", arc_agent, f"rare_marker_q9_{i:02d}", "--limit", "5"]).stdout)
            rows = res if isinstance(res, list) else res.get("results", [])
            assert any(r["path"] == f"f{i:02d}.txt" for r in rows), f"--profile agent missed f{i:02d}.txt"
        cat_out = run([CLI, "cat", arc_agent, "f07.txt"]).stdout
        assert "rare_marker_q9_07" in cat_out
        verify_out = json.loads(run([CLI, "verify", arc_agent]).stdout)
        assert verify_out["errors"] == [] and verify_out["logical_root_ok"] is True

        # 3b. HCM4 (COCOB + Fixed-Share) explicit codec, --profile max competition, and slim-v3 solid preservation
        hetero_dir = os.path.join(tmp, "hetero_src")
        os.makedirs(hetero_dir)
        hetero_path = os.path.join(hetero_dir, "hetero.txt")
        prose_seg = (
            "The vessel maintained a steady course across the temperate channel while instruments logged telemetry.\n"
            "Observers recorded barometer readings, tidal shifts, and harbour beacons at regular hourly intervals.\n"
        ) * 16
        code_seg = (
            "for (int i = 0; i < 64; ++i) { theta[i] += g[i]; g_sum[i] += abs(g[i]); "
            "w[i] = w0[i] + (theta[i] * (W0 + reward[i])) / (alpha_L + g_sum[i]); }\n"
            "{\"regime\":\"json\",\"ok\":true,\"counts\":[1,2,3,5,8,13,21,34,55,89]}\n"
        ) * 24
        hetero_bytes = (prose_seg + code_seg + prose_seg + code_seg).encode("utf-8")
        with open(hetero_path, "wb") as f:
            f.write(hetero_bytes)
        arc_cm3 = os.path.join(tmp, "hetero_cm3.halo")
        arc_cm4 = os.path.join(tmp, "hetero_cm4.halo")
        arc_max = os.path.join(tmp, "hetero_max.halo")
        run([CLI, "pack", hetero_path, arc_cm3, "--codec", "cm3", "--no-solid", "--no-index", "--no-context", "--parity", "off"])
        run([CLI, "pack", hetero_path, arc_cm4, "--codec", "cm4", "--no-solid", "--no-index", "--no-context", "--parity", "off"])
        run([CLI, "pack", hetero_path, arc_max, "--profile", "max", "--no-solid", "--no-index", "--no-context", "--parity", "off"])
        cm3_size = os.path.getsize(arc_cm3)
        cm4_size = os.path.getsize(arc_cm4)
        assert cm4_size < cm3_size, f"expected --codec cm4 ({cm4_size}) < --codec cm3 ({cm3_size}) on mixed regime stream"
        max_meta = json.loads(run([CCLI, "metadata", arc_max]).stdout)
        max_codec = next(iter(max_meta["chunks"].values()))["codec_name"]
        assert max_codec in ("cm4", "cm3-prior"), f"expected --profile max to pick cm4 or cm3-prior, got {max_codec}"
        for tag, arc in (("cm4", arc_cm4), ("max", arc_max)):
            u_dir = os.path.join(tmp, f"hetero_out_{tag}")
            run([CLI, "unpack", arc, u_dir])
            assert open(os.path.join(u_dir, "hetero.txt"), "rb").read() == hetero_bytes, f"unpack mismatch for {tag}"
            v_rep = json.loads(run([CLI, "verify", arc]).stdout)
            assert v_rep["ok"] is True and v_rep["errors"] == [], v_rep

        cm4_solid_dir = os.path.join(tmp, "cm4_solid_src")
        os.makedirs(cm4_solid_dir)
        cm4_files = {}
        for i in range(5):
            data = (f"doc_{i}: shared header alpha beta gamma delta\n" * 60 + f"unique_tail_{i}\n").encode("utf-8")
            cm4_files[f"f{i}.txt"] = data
            with open(os.path.join(cm4_solid_dir, f"f{i}.txt"), "wb") as f:
                f.write(data)
        arc_cm4_solid = os.path.join(tmp, "cm4_solid.halo")
        run([CLI, "pack", cm4_solid_dir, arc_cm4_solid, "--codec", "cm4", "--solid", "--no-index", "--no-context", "--parity", "off"])
        smeta = json.loads(run([CCLI, "metadata", arc_cm4_solid]).stdout)
        schunks = list(smeta["chunks"].values())
        assert len(schunks) == 1 and schunks[0]["codec_name"] == "cm4", f"slim-v3 lost cm4 solid codec: {schunks}"
        cm4_solid_out = os.path.join(tmp, "cm4_solid_out")
        run([CLI, "unpack", arc_cm4_solid, cm4_solid_out])
        for name, data in cm4_files.items():
            assert open(os.path.join(cm4_solid_out, name), "rb").read() == data
        v_s = json.loads(run([CLI, "verify", arc_cm4_solid]).stdout)
        assert v_s["ok"] is True and v_s["errors"] == [], v_s

        model = find_hdet1_model()
        if not model:
            print("ok test_tenx_upgrades (classical checks passed; HDET1 model absent so HLN7/HSEM/MCP hybrid checks skipped)")
            return

        # 4. slim-v3 + LLM/HSEM preservation & O(1) solid HLN7 `cat`
        solid_src = os.path.join(tmp, "hln7_solid_src")
        os.makedirs(solid_src)
        docs = {
            "d0_maritime.txt": (
                "Maritime navigation has relied for centuries on celestial observation, dead reckoning, and accurate timekeeping.\n"
                "Before satellite positioning became universal, officers measured the altitude of the sun at local apparent noon\n"
                "with a brass sextant and compared the result against tables published in the Nautical Almanac. Coastal pilots\n"
                "also depended on soundings taken with a lead line, buoyage systems marking narrow channels, and lighthouses\n"
                "whose distinctive flash intervals identified rocky headlands through dense fog and winter squalls.\n"
                "Modern vessels combine electronic chart displays with radar overlays, yet prudent mariners continue to keep\n"
                "written deck logs documenting wind shifts, barometric pressure trends, tidal currents, and compass variation.\n"
                "Record reference zxq_maritime_anchor_101 covers harbor approach protocols and anchorage holding grounds.\n"
                "When entering an unfamiliar estuary during an ebbing spring tide, the helmsman must anticipate cross-set drift\n"
                "and verify clearing bearings against prominent shore landmarks before committing to the inner fairway.\n"
            ),
            "d1_botany.txt": (
                "Alpine botany examines how vascular plants, cushion shrubs, and crustose lichens survive above the timberline.\n"
                "High-elevation slopes experience intense ultraviolet radiation, desiccating winds, shallow rocky soils, and a\n"
                "growing season that can last fewer than eight weeks between late snowmelt and the first autumn freeze.\n"
                "To conserve heat and moisture, many species form compact rosettes close to the warmed ground surface, covered\n"
                "in fine silver hairs that trap a still boundary layer of air and reflect harsh midday sunlight.\n"
                "Perennial roots store carbohydrates over long winters so that flower buds formed the previous summer can open\n"
                "within days of thaw to attract scarce bumblebees and hoverflies across windswept granite ridges.\n"
                "Field catalogue zxq_botany_lichen_202 documents glacial moraine colonization and permafrost meadow succession.\n"
                "Long-term surveys across mountain ranges show upward migration of subalpine herbs as average July temperatures\n"
                "gradually climb and persistent snowfields retreat into shaded north-facing cirques.\n"
            ),
            "d2_metallurgy.txt": (
                "Historical metallurgy evolved from native copper hammering to bloomery iron smelting and crucible steelmaking.\n"
                "In a charcoal-fired shaft furnace, iron ore reduced into a spongy mass mixed with silicate slag, which the\n"
                "smith consolidated through repeated heating and vigorous forging on a wrought anvil. Controlling the carbon\n"
                "content proved decisive: too little produced soft malleable bars, while excessive absorption yielded brittle\n"
                "cast iron suitable for bells and cookware rather than flexible edged tools or load-bearing springs.\n"
                "Heat treatment unlocked remarkable mechanical properties by transforming austenitic steel through rapid oil\n"
                "or water quenching followed by careful tempering at straw or blue oxide colors to relieve internal stress.\n"
                "Workshop ledger zxq_smithy_anvil_303 archives bellows airflow geometry, flux mixtures, and pattern-welded billets.\n"
                "Metallographic examination under a microscope still reveals the folded weld lines, pearlitic bands, and fine\n"
                "martensitic grain boundaries created by skilled artisans working solely by color and spark observation.\n"
            ),
            "d3_orbital.txt": (
                "Orbital mechanics governs the motion of satellites, interplanetary probes, and moons under mutual gravitation.\n"
                "Unlike aircraft that continuously burn fuel to sustain lift against atmospheric drag, a spacecraft coasts along\n"
                "a conic section determined by its position and velocity vector, expending propellant mainly during brief burns.\n"
                "A classic Hohmann transfer connects two coplanar circular orbits using two tangential impulses: the first raises\n"
                "apoapsis to meet the target altitude, and the second circularizes the path upon arrival at the far side.\n"
                "Mission planners exploit the Oberth effect by firing engines deep inside a planet's gravity well where kinetic\n"
                "energy gain per unit of delta-v is greatest, and they chain gravity assists to reach the outer solar system.\n"
                "Flight bulletin zxq_orbital_periapsis_404 specifies station-keeping tolerances near sun-earth Lagrange points.\n"
                "Even small perturbations from solar radiation pressure, lunar tides, and equatorial oblateness gradually precess\n"
                "the orbital plane and require periodic trim maneuvers to maintain communication geometry and ground coverage.\n"
            ),
            "d4_cooking.txt": (
                "Artisanal fermentation transforms simple agricultural staples into complex, shelf-stable foods through microbial\n"
                "ecology. In traditional sourdough baking, wild yeasts and lactic acid bacteria coexist inside a hydrated flour\n"
                "culture, generating carbon dioxide for open crumb structure alongside organic acids that deepen flavor and\n"
                "naturally inhibit spoilage molds. Temperature, hydration ratio, and stone-milled grain minerals strongly tilt\n"
                "the balance between mild yogurt-like lactic notes and sharper acetic tang during cold overnight proofing.\n"
                "Similar principles guide barrel-aged miso, kimchi, and farmhouse cheeses, where salt concentration selects for\n"
                "beneficial halotolerant microbes while enzymes slowly cleave proteins and starches into savory amino acids.\n"
                "Kitchen notebook zxq_ferment_sourdough_505 tracks starter refreshment schedules, dough pH curves, and steam baking.\n"
                "Careful sanitation, clean spring water, and patient observation allow small producers to maintain consistent\n"
                "aroma and texture across seasonal shifts in kitchen humidity and freshly harvested wheat varieties.\n"
            ),
        }
        for name, body in docs.items():
            with open(os.path.join(solid_src, name), "w", encoding="utf-8") as f:
                f.write(body)

        arc_slim_hln7 = os.path.join(tmp, "solid_hln7_hsem.halo")
        run([
            CLI, "pack", solid_src, arc_slim_hln7,
            "--no-index", "--solid", "--codec", "llm-ac-det2", "--llm-block", "128",
            "--hsem", "--model", model, "--no-context", "--parity", "off",
        ])
        smeta = json.loads(run([CCLI, "metadata", arc_slim_hln7]).stdout)
        assert smeta["layout"]["metadata_codec"] != "slim-v3", "slim-v3 must NOT strip LLM/HSEM metadata"
        assert smeta["model"]["llm"]["enabled"] is True, smeta["model"]["llm"]
        assert smeta["model"]["llm"]["det_spec_version"] == 3, smeta["model"]["llm"]
        assert "hsem" in smeta["layout"]["sections"], smeta["layout"]["sections"]
        assert smeta["manifest"]["solid_files_v2"]["file_hashes"] is True, "HLN7 solid must auto-write per-file hashes"
        schunks = list(smeta["chunks"].values())
        assert len(schunks) == 1 and schunks[0]["codec"] == 13, schunks
        assert schunks[0]["solid"]["format"] == "solid-llm-det-v1", schunks

        # O(1) solid HLN7 `cat` must return exact file bytes without failing hash checks
        cat_d3 = run([CLI, "cat", arc_slim_hln7, "d3_orbital.txt"]).stdout
        assert cat_d3 == docs["d3_orbital.txt"], "O(1) solid HLN7 cat mismatch"
        v_slim = json.loads(run([CLI, "verify", arc_slim_hln7]).stdout)
        assert v_slim["ok"] is True and v_slim["errors"] == [], v_slim

        # 5. --profile agent --hsem => HIDX4 + HSEM1 + solid HLN7; verify MCP hybrid_search (bytes_decoded==0)
        #    AND O(1) solid HLN7 semantic_search(verify=true) + read_file!
        arc_hybrid = os.path.join(tmp, "agent_hybrid_hln7.halo")
        run([
            CLI, "pack", solid_src, arc_hybrid,
            "--profile", "agent", "--hsem", "--llm-block", "128",
            "--model", model, "--no-context", "--parity", "off",
        ])
        hmeta = json.loads(run([CCLI, "metadata", arc_hybrid]).stdout)
        assert hmeta["trailing_index"]["enabled"] is True, "agent+--hsem must carry HIDX4"
        assert "hsem" in hmeta["layout"]["sections"], "agent+--hsem must carry HSEM1"
        assert hmeta["model"]["llm"]["det_spec_version"] == 3, "agent+--hsem must use HLN7"
        hchunks = list(hmeta["chunks"].values())
        assert len(hchunks) == 1 and hchunks[0]["codec"] == 13 and hchunks[0]["solid"]["format"] == "solid-llm-det-v1", hchunks
        total_solid_bytes = sum(len(b.encode("utf-8")) for b in docs.values())

        # 5a. Zero-decode MCP session: hybrid_search answers with bytes_decoded == 0!
        env_zero = dict(os.environ, HALO_MCP_MAX_DECODE_BYTES="0")
        mcp = McpClient(arc_hybrid, env=env_zero)
        try:
            mcp.init()
            tool_names = {t["name"] for t in mcp.request("tools/list")["result"]["tools"]}
            assert "semantic_search" in tool_names and "hybrid_search" in tool_names, tool_names

            info0 = json.loads(mcp.call("archive_info", {})["content"][0]["text"])
            assert info0["capabilities"]["lexical_index"] is True
            assert info0["capabilities"]["hsem_index"] is True
            assert info0["capabilities"]["hybrid_search"] is True
            assert info0["bytes_decoded"] == 0

            # Exact-identifier query: lexical + semantic RRF fusion
            res_exact = mcp.call("hybrid_search", {"query": "zxq_orbital_periapsis_404", "limit": 5})
            assert not res_exact.get("isError"), res_exact
            hexact = json.loads(res_exact["content"][0]["text"])
            assert hexact["mode"] == "hybrid", hexact
            assert hexact["bytes_decoded"] == 0, hexact
            assert hexact["rrf_k"] == 60 and hexact["rrf_scale"] == 1000000, hexact
            top = hexact["results"][0]
            assert top["path"] == "d3_orbital.txt", hexact
            assert "lexical" in top["sources"], top
            expected_rrf = 1000000 // (60 + top["lexical"]["rank"])
            if top["semantic"] is not None:
                expected_rrf += 1000000 // (60 + top["semantic"]["rank"])
            assert top["rrf_score"] == expected_rrf, (top, expected_rrf)

            # Pure semantic paraphrase query (zero exact lexical term overlap)
            res_para = mcp.call("hybrid_search", {"query": "baking bread with wild starter culture", "limit": 3})
            assert not res_para.get("isError"), res_para
            hpara = json.loads(res_para["content"][0]["text"])
            assert hpara["mode"] == "hybrid" and hpara["bytes_decoded"] == 0, hpara
            assert len(hpara["results"]) >= 1 and "semantic" in hpara["results"][0]["sources"], hpara
            assert hpara["results"][0]["citation_uri"].startswith("halo:///"), hpara["results"][0]
            assert len(hpara["results"][0]["span_sha256"]) == 64, hpara["results"][0]

            info1 = json.loads(mcp.call("archive_info", {})["content"][0]["text"])
            assert info1["bytes_decoded"] == 0, info1
            mcp.close()
        finally:
            if mcp.proc.poll() is None:
                mcp.proc.kill()
                mcp.proc.wait()

        # 5b. O(1) HLN7 single-file budget session: read_file + semantic_search(verify=true)
        #     decode ONLY the cited file (strictly < total_solid_bytes) and verify every SHA-256 receipt!
        single_size = len(docs["d3_orbital.txt"].encode("utf-8"))
        assert single_size < total_solid_bytes // 2
        env_o1 = dict(os.environ, HALO_MCP_MAX_DECODE_BYTES=str(single_size))
        mcp2 = McpClient(arc_hybrid, env=env_o1)
        try:
            mcp2.init()
            files_list = json.loads(mcp2.call("list_files", {})["content"][0]["text"])["files"]
            by_path = {f["path"]: f for f in files_list}
            assert by_path["d3_orbital.txt"]["decode_unit"]["unit_raw_bytes"] == single_size, by_path["d3_orbital.txt"]
            assert by_path["d3_orbital.txt"]["decode_unit"]["shared_with_files"] == 0, by_path["d3_orbital.txt"]

            rf = mcp2.call("read_file", {"path": "d3_orbital.txt"})
            assert not rf.get("isError"), rf
            body = rf["content"][0]["text"].split("\n\n", 1)[1]
            assert body == docs["d3_orbital.txt"]
            assert rf["structuredContent"]["span_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
            info_after_1 = json.loads(mcp2.call("archive_info", {})["content"][0]["text"])
            assert info_after_1["bytes_decoded"] == single_size, info_after_1

            # Cached re-read must charge 0 bytes
            rf2 = mcp2.call("read_file", {"path": "d3_orbital.txt"})
            assert not rf2.get("isError"), rf2
            info_after_2 = json.loads(mcp2.call("archive_info", {})["content"][0]["text"])
            assert info_after_2["bytes_decoded"] == single_size, info_after_2
            mcp2.close()
        finally:
            if mcp2.proc.poll() is None:
                mcp2.proc.kill()
                mcp2.proc.wait()

        # 5c. semantic_search(verify=true) + hybrid_search(verify=true) on multi-file solid HLN7+HSEM1
        max_single = max(len(b.encode("utf-8")) for b in docs.values())
        assert max_single < total_solid_bytes // 2
        env_verify = dict(os.environ, HALO_MCP_MAX_DECODE_BYTES=str(max_single))
        mcp3 = McpClient(arc_hybrid, env=env_verify)
        try:
            mcp3.init()
            sres = mcp3.call("semantic_search", {"query": "spacecraft transfer orbits and gravity wells", "limit": 1, "verify": True})
            assert not sres.get("isError"), sres
            spayload = json.loads(sres["content"][0]["text"])
            assert len(spayload["results"]) == 1, spayload
            hit = spayload["results"][0]
            assert hit["verified"] is True and hit["preview"], hit
            cited_lines = docs[hit["path"]].splitlines(keepends=True)[hit["start_line"] - 1:hit["end_line"]]
            assert hashlib.sha256("".join(cited_lines).encode("utf-8")).hexdigest() == hit["span_sha256"], hit
            info_v = json.loads(mcp3.call("archive_info", {})["content"][0]["text"])
            assert 0 < info_v["bytes_decoded"] <= max_single < total_solid_bytes, (
                f"expected O(1) HLN7 single-file decode <= {max_single} B (< {total_solid_bytes} B), got {info_v['bytes_decoded']}"
            )

            # hybrid_search(verify=true) on the already-cached file verifies cleanly at 0 extra decode bytes
            hv = mcp3.call("hybrid_search", {"query": "spacecraft transfer orbits and gravity wells", "limit": 1, "verify": True})
            assert not hv.get("isError"), hv
            hv_payload = json.loads(hv["content"][0]["text"])
            assert hv_payload["results"][0]["verified"] is True, hv_payload
            mcp3.close()
        finally:
            if mcp3.proc.poll() is None:
                mcp3.proc.kill()
                mcp3.proc.wait()

        # 6. --profile archival multi-modal routing: text -> HLN7, safetensors -> safetensors-weight,
        #    PNG/gzip never forced into LLM lane, byte-exact roundtrip!
        mm_dir = os.path.join(tmp, "multimodal")
        os.makedirs(mm_dir)
        mm_files = {
            "notes.txt": (docs["d0_maritime.txt"] + "\n" + docs["d3_orbital.txt"]).encode("utf-8"),
            "img.png": make_minimal_png(),
            "weights.safetensors": make_minimal_safetensors(),
            "payload.gz": gzip.compress(("compressed log line for container expansion\n" * 200).encode("utf-8")),
        }
        for name, data in mm_files.items():
            with open(os.path.join(mm_dir, name), "wb") as f:
                f.write(data)
        arc_mm = os.path.join(tmp, "multimodal_archival.halo")
        run([
            CLI, "pack", mm_dir, arc_mm,
            "--profile", "archival", "--model", model, "--llm-block", "128",
            "--no-index", "--no-context", "--parity", "off",
        ])
        mmeta = json.loads(run([CCLI, "metadata", arc_mm]).stdout)
        assert mmeta["model"]["llm"]["det_spec_version"] == 3, mmeta["model"]["llm"]
        file_codecs = {}
        for fentry in mmeta["manifest"]["files"]:
            ch_hash = fentry["chunks"][0]["hash"]
            file_codecs[fentry["path"]] = mmeta["chunks"][ch_hash]["codec_name"]
        assert file_codecs["notes.txt"] == "llm-ac-det", file_codecs
        assert file_codecs["weights.safetensors"] == "safetensors-weight", file_codecs
        assert file_codecs["img.png"] != "llm-ac-det", file_codecs
        assert file_codecs["payload.gz"] != "llm-ac-det", file_codecs
        mm_out = os.path.join(tmp, "mm_out")
        run([CLI, "unpack", arc_mm, mm_out])
        for name, data in mm_files.items():
            assert open(os.path.join(mm_out, name), "rb").read() == data, f"multimodal mismatch for {name}"
        v_mm = json.loads(run([CLI, "verify", arc_mm]).stdout)
        assert v_mm["ok"] is True and v_mm["errors"] == [], v_mm

        print("ok test_tenx_upgrades: single-file routing, cm3 HIDX4 recall, --profile agent, slim-v3+LLM/HSEM, MCP hybrid_search RRF, O(1) HLN7 verify, and multi-modal --profile archival passed")


if __name__ == "__main__":
    main()
