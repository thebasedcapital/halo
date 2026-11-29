#!/usr/bin/env python3
"""Reference implementation of the HSEM1 passage plan (must equal native/halo_hsem.cpp plan_passages).

Plan: split the document into lines (each keeps its trailing '\n'). Greedily
accumulate lines into a passage; close the passage before a line that would
push it past MAX bytes, and after a line that brings it to >= TARGET bytes.
A single line longer than HARD bytes is cut at the last ASCII space within
HARD bytes (or at a UTF-8 boundary if none). A final passage shorter than
TAIL bytes merges into its predecessor.
"""
import sys, json, hashlib

TARGET, MAX, HARD, TAIL = 800, 1600, 4000, 200


def utf8_boundary(b, pos):
    while pos > 0 and pos < len(b) and (b[pos] & 0xC0) == 0x80:
        pos -= 1
    return pos


def plan(b: bytes):
    lines = []
    s = 0
    while s < len(b):
        e = b.find(b"\n", s)
        e = len(b) if e < 0 else e + 1
        lines.append((s, e))
        s = e
    # split over-long lines
    pieces = []
    for s, e in lines:
        while e - s > HARD:
            cut = s + HARD
            k = b.rfind(b" ", s + 1, cut)
            cut = k + 1 if k > s else utf8_boundary(b, cut)
            if cut <= s:
                cut = s + HARD
            pieces.append((s, cut))
            s = cut
        pieces.append((s, e))
    out = []
    ps = None
    acc = 0
    for s, e in pieces:
        n = e - s
        if ps is not None and acc + n > MAX:
            out.append((ps, ps + acc))
            ps, acc = None, 0
        if ps is None:
            ps = s
        acc += n
        if acc >= TARGET:
            out.append((ps, ps + acc))
            ps, acc = None, 0
    if ps is not None and acc > 0:
        if acc < TAIL and out:
            out[-1] = (out[-1][0], ps + acc)
        else:
            out.append((ps, ps + acc))
    return out


def line_range(b: bytes, s, e):
    first = b.count(b"\n", 0, s) + 1
    last_byte = e - 1
    last = b.count(b"\n", 0, last_byte) + 1
    return first, last


if __name__ == "__main__":
    data = open(sys.argv[1], "rb").read()
    ps = plan(data)
    if len(sys.argv) > 2 and sys.argv[2] == "json":
        print(json.dumps([{"id": i, "start": s, "end": e, "sha256": hashlib.sha256(data[s:e]).hexdigest(), "lines": line_range(data, s, e)} for i, (s, e) in enumerate(ps)]))
    else:
        for i, (s, e) in enumerate(ps):
            a, z = line_range(data, s, e)
            print(f"=== P{i:03d} bytes {s}-{e} lines {a}-{z}")
            print(data[s:e].decode("utf8", "replace"))
