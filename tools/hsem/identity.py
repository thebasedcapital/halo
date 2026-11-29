#!/usr/bin/env python3
"""Proves an archive written with --hsem differs from the plain one only by the appended HSEM1 section.

usage: identity.py PLAIN.halo HSEM.halo halo_container_cli
Checks: chunk table equal; chunk-store bytes [chunk_store_offset, plain.block_map_offset) byte-identical;
hsem section starts exactly where the plain chunk store ends; all other metadata equal. Prints sha256s.
"""
import hashlib, json, subprocess, sys

plain, hsem, ccli = sys.argv[1:4]
meta = lambda p: json.loads(subprocess.run([ccli, "metadata", p], check=True, capture_output=True, text=True).stdout)
ma, mb = meta(plain), meta(hsem)
a, b = open(plain, "rb").read(), open(hsem, "rb").read()
start, end = ma["layout"]["chunk_store_offset"], ma["layout"]["block_map_offset"]
sec = mb["layout"]["sections"].get("hsem")
checks = {
    "chunk table identical (offset/stored_size/codec/payload_sha256)": ma["chunks"] == mb["chunks"],
    "chunk store bytes identical": a[start:end] == b[start:end],
    "hsem section starts where the plain chunk store ends": bool(sec) and sec["offset"] == end,
    "no other metadata differs": {k: v for k, v in ma.items() if k not in ("layout", "_metadata_offset")} == {k: v for k, v in mb.items() if k not in ("layout", "_metadata_offset")},
}
la, lb = dict(ma["layout"]), dict(mb["layout"])
for k in ("block_map_offset", "trailing_index_offset"):
    la.pop(k, None), lb.pop(k, None)
sa, sb = dict(la.pop("sections")), dict(lb.pop("sections"))
sb.pop("hsem", None)
checks["layout identical except hsem section and metadata offsets"] = la == lb and sa == sb
print("chunk store [%d,%d) sha256 plain %s" % (start, end, hashlib.sha256(a[start:end]).hexdigest()))
print("chunk store [%d,%d) sha256 hsem  %s" % (start, end, hashlib.sha256(b[start:end]).hexdigest()))
print("archive bytes: plain %d, with HSEM %d, HSEM section %d (%.2fx the plain archive)" % (len(a), len(b), sec["stored_size"] if sec else 0, (sec["stored_size"] if sec else 0) / len(a)))
for k, v in checks.items():
    print(("ok   " if v else "FAIL ") + k)
sys.exit(0 if all(checks.values()) else 1)
