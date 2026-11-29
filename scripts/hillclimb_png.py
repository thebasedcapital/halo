#!/usr/bin/env python3
"""Native HPS1 behavior proofs; synthetic edge fixtures, never benchmark inputs.

Build separately, then run with --probe build/autoresearch-native/halo_png_structure_probe
(or the ASan/UBSan probe). Every native invocation and fixture is retained by Suite.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import lzma
from pathlib import Path
import random
import shutil
import struct
import sys
import zlib

import hillclimb_suite as hs

BUDGET = 256 * 1024 * 1024
SIGNATURE = b"\x89PNG\r\n\x1a\n"
LBASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
         31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258)
LEXTRA = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3,
          3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
DBASE = (1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
         193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
         6145, 8193, 12289, 16385, 24577)
DEXTRA = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7,
          7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13)
ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
FIXED = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8


def check(condition, message):
    hs.require(condition, message)


def uleb(value):
    check(0 <= value <= BUDGET, "fixture integer outside HPS1 bound")
    result = bytearray()
    while True:
        low, value = value & 127, value >> 7
        result.append(low | (128 if value else 0))
        if not value:
            return bytes(result)


def blob(value):
    return uleb(len(value)) + value


class Reader:
    """Bounded canonical wire reader; offsets are measured, never guessed."""
    def __init__(self, data):
        self.data, self.pos = bytes(data), 0

    def take(self, count):
        check(0 <= count <= len(self.data) - self.pos, "truncated fixture wire")
        start = self.pos
        self.pos += count
        return self.data[start:self.pos]

    def number(self):
        start, value = self.pos, 0
        for shift in range(0, 29, 7):
            b = self.take(1)[0]
            value |= (b & 127) << shift
            check(value <= BUDGET, "wire integer exceeds budget")
            if not b & 128:
                check(self.data[start:self.pos] == uleb(value), "noncanonical wire integer")
                return value
        raise ValueError("unterminated wire integer")

    def blob(self):
        return self.take(self.number())

    def end(self):
        check(self.pos == len(self.data), "unexpected fixture trailing bytes")


class Bits:
    def __init__(self, data=b"", base=0):
        self.data, self.pos, self.base = bytearray(data), 0, base

    def get(self, width):
        check(0 <= width <= 16 and self.pos + width <= len(self.data) * 8,
              "truncated fixture bits")
        result = 0
        for i in range(width):
            result |= ((self.data[self.pos // 8] >> (self.pos % 8)) & 1) << i
            self.pos += 1
        return result

    def put(self, value, width):
        check(0 <= value < (1 << width), "fixture bit value does not fit")
        for i in range(width):
            if self.pos % 8 == 0:
                self.data.append(0)
            self.data[self.pos // 8] |= ((value >> i) & 1) << (self.pos % 8)
            self.pos += 1

    def padding(self):
        return (-(self.base + self.pos)) % 8


class Huffman:
    def __init__(self, lengths):
        self.lengths = list(lengths)
        counts = [self.lengths.count(i) for i in range(16)]
        counts[0] = 0
        next_code, code = [0] * 16, 0
        for width in range(1, 16):
            code = (code + counts[width - 1]) << 1
            next_code[width] = code
        self.codes, self.lookup = {}, {}
        for symbol, width in enumerate(self.lengths):
            if width:
                value = next_code[width]
                next_code[width] += 1
                check(value < (1 << width), "oversubscribed fixture Huffman tree")
                reversed_value = int(f"{value:0{width}b}"[::-1], 2)
                self.codes[symbol] = reversed_value
                self.lookup[(width, reversed_value)] = symbol

    def emit(self, bits, symbol):
        check(symbol in self.codes, "fixture symbol missing from Huffman tree")
        bits.put(self.codes[symbol], self.lengths[symbol])

    def read(self, bits):
        value = 0
        for width in range(1, 16):
            value |= bits.get(1) << (width - 1)
            if (width, value) in self.lookup:
                return self.lookup[(width, value)]
        raise ValueError("invalid fixture Huffman code")


def read_header(packed, count, base):
    bits = Bits(packed, base)
    final, kind = bits.get(1), bits.get(2)
    result = {"final": final, "kind": kind, "repeat_symbols": []}
    check(kind != 3, "invalid native block kind")
    if kind == 0:
        result["alignment_width"] = bits.padding()
        result["alignment"] = bits.get(result["alignment_width"])
        result["stored"] = bits.get(16)
        check(bits.get(16) == (result["stored"] ^ 65535), "invalid stored complement")
    elif kind == 1:
        result["lit_lengths"], result["dist_lengths"] = FIXED, [5] * 32
    else:
        nl, nd, nc = bits.get(5) + 257, bits.get(5) + 1, bits.get(4) + 4
        check(nl <= 286, "native dynamic literal count invalid")
        cl = [0] * 19
        for symbol in ORDER[:nc]:
            cl[symbol] = bits.get(3)
        tree, lengths = Huffman(cl), []
        while len(lengths) < nl + nd:
            symbol = tree.read(bits)
            if symbol < 16:
                lengths.append(symbol)
                continue
            result["repeat_symbols"].append(symbol)
            check(symbol != 16 or lengths, "repeat16 without predecessor")
            width, minimum = {16: (2, 3), 17: (3, 3), 18: (7, 11)}[symbol]
            run = bits.get(width) + minimum
            value = lengths[-1] if symbol == 16 else 0
            check(run <= nl + nd - len(lengths), "repeat overruns dynamic tree")
            lengths.extend([value] * run)
        result["lit_lengths"], result["dist_lengths"] = lengths[:nl], lengths[nl:]
    check(bits.pos == count, "native header bit count mismatch")
    if count % 8:
        check(packed[-1] >> (count % 8) == 0, "native header unused bits nonzero")
    return result




def parse_program_with_literals(data, literals):
    check(literals is not None, "literal-aware parser required for multiblock program")
    reader, source = Reader(data), Reader(literals)
    result = {"zheader": reader.take(2), "blocks": []}
    bitpos = 0
    while True:
        check(len(result["blocks"]) < 1048576, "block count exceeds bound")
        count = reader.number()
        check(3 <= count <= 8192, "header count exceeds bound")
        packed = reader.take((count + 7) // 8)
        info = read_header(packed, count, bitpos)
        block = {"bits": count, "header": packed, "info": info}
        bitpos += count
        if info["kind"] == 0:
            source.take(info["stored"])
            bitpos += info["stored"] * 8
        else:
            block.update(heads=reader.blob(), extras=reader.blob(), distances=reader.blob())
            heads, extras, distances = (Reader(block[key]) for key in ("heads", "extras", "distances"))
            tags = []
            while True:
                head = heads.take(1)[0]
                run = head >> 5
                if run == 7:
                    run += heads.number()
                for literal in source.take(run):
                    check(info["lit_lengths"][literal] != 0, "unencodable native literal")
                    bitpos += info["lit_lengths"][literal]
                tag = head & 31
                check(tag <= 29, "invalid native tag")
                tags.append(tag)
                if not tag:
                    bitpos += info["lit_lengths"][256]
                    break
                symbol = tag + 256
                extra_width = LEXTRA[tag - 1]
                if extra_width:
                    check(extras.take(1)[0] < (1 << extra_width), "invalid native length extra")
                distance = distances.number()
                ds = next((i for i in range(29, -1, -1) if distance >= DBASE[i]), None)
                check(ds is not None and distance <= 32768, "invalid native distance")
                bitpos += info["lit_lengths"][symbol] + extra_width + info["dist_lengths"][ds] + DEXTRA[ds]
            heads.end()
            extras.end()
            distances.end()
            block["tags"] = tags
        result["blocks"].append(block)
        if info["final"]:
            break
    result["padding_width"] = (-bitpos) % 8
    result["padding"], result["adler"] = reader.take(1), reader.take(4)
    check(result["padding"][0] < (1 << result["padding_width"]), "native padding exceeds width")
    reader.end()
    source.end()
    return result


def pack_program(program):
    result = program["zheader"]
    for block in program["blocks"]:
        result += uleb(block["bits"]) + block["header"]
        if block["info"]["kind"] != 0:
            result += b"".join(blob(block[key]) for key in ("heads", "extras", "distances"))
    return result + program["padding"] + program["adler"]


def parse_frame(data):
    reader = Reader(data)
    frame = {"original_size": reader.number(), "segments": []}
    count = reader.number()
    check(0 < count <= 65536, "native segment count invalid")
    for _ in range(count):
        tag = reader.take(1)[0]
        if tag == 0:
            segment = {"tag": 0, "literal": reader.blob()}
        else:
            check(tag == 1, "native segment tag invalid")
            segment = {"tag": 1, "png_size": reader.number(), "shell": reader.blob(),
                       "inflated": reader.number(), "literals": reader.blob(), "program": reader.blob()}
            segment["parsed_program"] = parse_program_with_literals(segment["program"], segment["literals"])
        frame["segments"].append(segment)
    reader.end()
    return frame


def pack_frame(frame):
    result = uleb(frame["original_size"]) + uleb(len(frame["segments"]))
    for segment in frame["segments"]:
        result += bytes([segment["tag"]])
        if segment["tag"] == 0:
            result += blob(segment["literal"])
        else:
            result += (uleb(segment["png_size"]) + blob(segment["shell"]) + uleb(segment["inflated"])
                       + blob(segment["literals"]) + blob(segment["program"]))
    return result


def envelope(frame, check_type=lzma.CHECK_CRC64):
    return b"HPS1" + uleb(len(frame)) + lzma.compress(frame, format=lzma.FORMAT_XZ, check=check_type)


def unpack_envelope(data):
    check(data[:4] == b"HPS1", "native magic mismatch")
    reader = Reader(data[4:])
    size = reader.number()
    compressed = reader.take(len(reader.data) - reader.pos)
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=BUDGET)
    frame = decoder.decompress(compressed, max_length=BUDGET + 1)
    check(decoder.eof and not decoder.unused_data and len(frame) == size, "native envelope not exact")
    check(decoder.check == lzma.CHECK_CRC64, "native XZ check is not CRC64")
    return frame, compressed


def chunk(name, payload):
    return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))


def png(zstream, width, height=1, depth=8, color=0, interlace=0, palette=None, splits=None):
    ihdr = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace)
    # A legal repetitive ancillary chunk makes tiny edge cases profitable. It
    # is deliberately not a compression benchmark or replacement image corpus.
    result = SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"tEXt", b"fixture\0" + b"native-edge-proof;" * 1024)
    if palette is not None:
        result += chunk(b"PLTE", palette)
    sizes = splits if splits is not None else [len(zstream)]
    check(sum(sizes) == len(zstream), "IDAT fixture split sizes do not sum")
    pos = 0
    for size in sizes:
        result += chunk(b"IDAT", zstream[pos:pos + size])
        pos += size
    return result + chunk(b"IEND", b"")


def chunks(data, shell=False):
    check(data[:8] == SIGNATURE, "bad fixture PNG signature")
    reader = Reader(data[8:])
    result = []
    while reader.pos < len(reader.data):
        size = struct.unpack(">I", reader.take(4))[0]
        name = reader.take(4)
        payload = reader.take(0 if shell and name == b"IDAT" else size)
        crc = reader.take(4)
        result.append((name, payload, size, crc))
    reader.end()
    return result


def assemble_chunks(entries):
    return SIGNATURE + b"".join(struct.pack(">I", size) + name + payload + crc
                                for name, payload, size, crc in entries)


def alter_chunk(data, name, function, shell=False):
    entries = chunks(data, shell)
    found = False
    for index, (kind, payload, size, crc) in enumerate(entries):
        if kind == name:
            changed = function(payload)
            entries[index] = (kind, changed, len(changed), struct.pack(">I", zlib.crc32(kind + changed)))
            found = True
            break
    check(found, "fixture chunk mutation target absent")
    return assemble_chunks(entries)


def deflate(blocks, raw, nonzero_padding=True):
    bits, produced, features = Bits(), bytearray(), []
    fixed, distance_tree = Huffman(FIXED), Huffman([5] * 32)
    for index, (kind, payload) in enumerate(blocks):
        bits.put(int(index == len(blocks) - 1), 1)
        bits.put({"stored": 0, "fixed": 1, "dynamic": 2}[kind], 2)
        feature = {"kind": kind}
        if kind == "stored":
            width = bits.padding()
            bits.put((1 << width) - 1, width)
            feature.update(alignment_width=width, alignment=(1 << width) - 1)
            check(len(payload) <= 65535, "stored block too large")
            bits.put(len(payload), 16)
            bits.put(len(payload) ^ 65535, 16)
            for value in payload:
                bits.put(value, 8)
            produced.extend(payload)
        else:
            tree = fixed
            if kind == "dynamic":
                # Complete literal tree: 0..3 have length3, EOB has length1;
                # one distance symbol of length1. The explicit tree description
                # uses all three legal repeat symbols, including repeat16.
                bits.put(0, 5)
                bits.put(0, 5)
                bits.put(14, 4)  # 18 code-length alphabet entries
                cl = [0] * 19
                for symbol, width in ((1, 2), (3, 2), (16, 2), (17, 3), (18, 3)):
                    cl[symbol] = width
                for symbol in ORDER[:18]:
                    bits.put(cl[symbol], 3)
                ctree = Huffman(cl)
                for symbol, extra, width in ((3, 0, 0), (16, 0, 2), (17, 0, 3),
                                             (18, 127, 7), (18, 100, 7), (1, 0, 0), (1, 0, 0)):
                    ctree.emit(bits, symbol)
                    bits.put(extra, width)
                tree = Huffman([3] * 4 + [0] * 252 + [1])
                feature["repeat_symbols"] = [16, 17, 18]
            tags = []
            for token in payload:
                if isinstance(token, int):
                    tree.emit(bits, token)
                    produced.append(token)
                else:
                    symbol, extra, distance = token
                    check(kind == "fixed", "dynamic fixture only contains literals")
                    tree.emit(bits, symbol)
                    li = symbol - 257
                    bits.put(extra, LEXTRA[li])
                    ds = next(i for i in range(29, -1, -1) if distance >= DBASE[i])
                    distance_tree.emit(bits, ds)
                    bits.put(distance - DBASE[ds], DEXTRA[ds])
                    check(distance <= len(produced), "fixture match before history")
                    for _ in range(LBASE[li] + extra):
                        produced.append(produced[-distance])
                    tags.append(symbol - 256)
            tree.emit(bits, 256)
            feature["match_tags"] = tags
        features.append(feature)
    check(bytes(produced) == raw, "hand-built DEFLATE output disagrees with fixture")
    width = bits.padding()
    pad = (1 << width) - 1 if nonzero_padding else 0
    bits.put(pad, width)
    stream = b"\x78\x01" + bytes(bits.data) + struct.pack(">I", zlib.adler32(raw))
    decoder = zlib.decompressobj()
    check(decoder.decompress(stream) + decoder.flush() == raw and decoder.eof
          and not decoder.unused_data and not decoder.unconsumed_tail,
          "independent stdlib zlib rejected generated stream")
    return stream, {"blocks": features, "padding_width": width, "padding": pad,
                    "raw_bytes": len(raw), "zlib_bytes": len(stream)}


def paeth(a, b, c):
    p = a + b - c
    distances = (abs(p - a), abs(p - b), abs(p - c))
    return (a, b, c)[distances.index(min(distances))]


def filtered_rows():
    previous, result = bytes(16), bytearray()
    for selector in range(5):
        row = bytes((x * 17 + selector * 23) & 255 for x in range(16))
        result.append(selector)
        for x, value in enumerate(row):
            a, b, c = row[x - 1] if x else 0, previous[x], previous[x - 1] if x else 0
            predictor = (0, a, b, (a + b) // 2, paeth(a, b, c))[selector]
            result.append((value - predictor) & 255)
        previous = row
    return bytes(result)


def fixtures():
    result = {}

    def add(name, raw, blocks, width, **kwargs):
        stream, evidence = deflate(blocks, raw)
        split = kwargs.pop("split", False)
        sizes = [0, 1, 0, 1, len(stream) - 3, 0, 1, 0] if split else None
        result[name] = {"bytes": png(stream, width, splits=sizes, **kwargs), "raw": raw,
                        "zlib": stream, "features": evidence}

    raw = filtered_rows()
    add("stored-nonzero-alignment-all-filters", raw, [("stored", raw)], 16, height=5)
    add("fixed-literals-all-filters", raw, [("fixed", list(raw))], 16, height=5)
    raw = bytes(517)
    add("fixed-both-length258", raw, [("fixed", [0, (284, 31, 1), (285, 0, 1)])], 516)
    raw = b"\0" + bytes(range(1, 33))
    add("mixed-fixed-stored-fixed", raw,
        [("fixed", list(raw[:3])), ("stored", raw[3:19]), ("fixed", list(raw[19:]))], 32)
    raw = b"\0\1\2\3"
    add("dynamic-repeat16-17-18", raw, [("dynamic", list(raw))], 3)
    add("empty-multiple-IDAT-splits", raw, [("fixed", list(raw))], 3, split=True)
    raw = b"\0\x42"
    add("adam7-six-empty-passes", raw, [("fixed", list(raw))], 1, interlace=1)
    # 3x2: passes 1,4,6,7 are nonempty; 2,3,5 have no pixels.
    raw = b"\0\x11\1\x22\2\x33\3\x44\x55\x66"
    add("adam7-small-mixed-empty-passes", raw, [("stored", raw)], 3, height=2, interlace=1)
    raw = b"\0\x1b\xe4\0\xe4\x1b"
    palette = bytes((0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255))
    add("indexed-palette-depth2", raw, [("fixed", list(raw))], 8, height=2, depth=2,
        color=3, palette=palette)
    return result


def corrupt_xz_crc64(compressed):
    """Locate a real block check through the XZ footer/index, not a guessed offset."""
    check(compressed[:6] == b"\xfd7zXZ\x00" and compressed[-2:] == b"YZ", "invalid XZ fixture")
    index_size = (int.from_bytes(compressed[-8:-4], "little") + 1) * 4
    start = len(compressed) - 12 - index_size
    check(12 <= start < len(compressed) - 12, "invalid XZ index extent")
    index = Reader(compressed[start:len(compressed) - 12 - 4])
    check(index.take(1) == b"\0", "invalid XZ index indicator")
    count = index.number()
    check(0 < count <= 65536, "invalid XZ block count")
    blockpos, checks = 12, []
    for _ in range(count):
        unpadded, _ = index.number(), index.number()
        padded = (unpadded + 3) & ~3
        check(unpadded >= 8 and blockpos + padded <= start, "invalid XZ block extent")
        checks.append(blockpos + padded - 8)
        blockpos += padded
    check(blockpos == start, "XZ blocks do not reach index")
    changed = bytearray(compressed)
    changed[checks[0]] ^= 1
    return bytes(changed)


class PngSuite:
    def __init__(self, probe, timeout):
        self.suite = hs.Suite("png-behavior")
        self.run, self.timeout = self.suite.run, timeout
        frozen = self.run.path / "bin"
        self.probe = frozen / "halo_png_structure_probe"
        shutil.copy2(probe, self.probe)
        sources = (Path(__file__), hs.ROOT / "scripts/autoresearch_bench.py",
                   hs.ROOT / "native/halo_png_structure.cpp", hs.ROOT / "native/halo_png_structure.hpp",
                   hs.ROOT / "native/halo_png_structure_probe.cpp")
        provenance = {}
        for source in sources:
            target = frozen / source.name
            shutil.copy2(source, target)
            provenance[str(source)] = {"frozen": str(target), "sha256": hs.sha256(target)}
        self.run.data.update(protocol="halo-png-native-behavior-v1", python_version=sys.version,
                             zlib_version=zlib.ZLIB_VERSION, zlib_runtime_version=zlib.ZLIB_RUNTIME_VERSION,
                             png_script_sha256=hs.sha256(Path(__file__)),
                             png_provenance=provenance,
                             png_probe={"source": str(probe), "frozen": str(self.probe),
                                        "sha256": hs.sha256(self.probe)},
                             scope="deterministic native behavior fixtures, not benchmark replacements")
        self.run.save()
        self.good = {}

    def invoke(self, mode, source, output, ranges=(), allowed=(0,)):
        argv = [self.probe, mode, source, output]
        for offset, size in ranges:
            argv.extend((offset, size))
        before = len(self.run.data["commands"])
        try:
            self.run.command(argv, timeout=self.timeout, expected=allowed[0])
        except RuntimeError:
            rows = self.run.data["commands"]
            check(len(rows) == before + 1, "probe invocation was not recorded")
            row = rows[-1]
            if row.get("returncode") not in allowed or "error" in row:
                raise
        row = self.run.data["commands"][-1]
        row["allowed_returncodes"] = list(allowed)
        self.run.save()
        check(row.get("returncode") in allowed, "probe failed, signalled, or crashed")
        error = row.get("stderr", "")
        check(not any(marker in error for marker in ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                  "runtime error:", "LeakSanitizer")), "sanitizer diagnostic in probe stderr")
        return row

    def roundtrip(self, name, source_bytes, ranges, features=None, expected_tags=None):
        source = self.run.path / (name + ".source")
        encoded, restored = self.run.path / (name + ".hps"), self.run.path / (name + ".restored")
        source.write_bytes(source_bytes)
        enc = self.invoke("encode", source, encoded, ranges)
        check(encoded.stat().st_size < len(source_bytes), "native returned nonprofitable transform")
        wire, _ = unpack_envelope(encoded.read_bytes())
        frame = parse_frame(wire)
        check(pack_frame(frame) == wire, "frame parser/serializer is not exact")
        for segment in frame["segments"]:
            if segment["tag"] == 1:
                check(pack_program(segment["parsed_program"]) == segment["program"],
                      "program parser/serializer is not exact")
        dec = self.invoke("decode", encoded, restored)
        check(restored.read_bytes() == source_bytes, "native encode/decode changed source bytes")
        if expected_tags is not None:
            check([segment["tag"] for segment in frame["segments"]] == expected_tags,
                  "native range/literal segmentation differs from expected behavior")
        self.good[name] = (wire, frame, source_bytes)
        native = [segment["parsed_program"] for segment in frame["segments"] if segment["tag"] == 1]
        if features is not None:
            check(len(native) == 1, "edge fixture was not transformed")
            actual = native[0]
            check(actual["padding"][0] == features["padding"]
                  and actual["padding_width"] == features["padding_width"], "final padding not retained")
            check(len(actual["blocks"]) == len(features["blocks"]), "block structure not retained")
            for expected, block in zip(features["blocks"], actual["blocks"]):
                info = block["info"]
                check(info["kind"] == {"stored": 0, "fixed": 1, "dynamic": 2}[expected["kind"]],
                      "block type not retained")
                if info["kind"] == 0:
                    check(info["alignment"] == expected["alignment"]
                          and info["alignment_width"] == expected["alignment_width"], "stored alignment not retained")
                else:
                    check([tag for tag in block["tags"] if tag] == expected["match_tags"],
                          "original match symbols not retained")
                    if info["kind"] == 2:
                        check(set(info["repeat_symbols"]) == {16, 17, 18}, "dynamic repeat coverage missing")
        return {"source_bytes": len(source_bytes), "encoded_bytes": encoded.stat().st_size,
                "source_sha256": hs.sha256(source), "restored_sha256": hs.sha256(restored),
                "byte_identical": True, "segment_tags": [segment["tag"] for segment in frame["segments"]],
                "features": features, "encode_seconds": enc["seconds"], "decode_seconds": dec["seconds"]}

    def reject_source(self, name, data, ranges):
        source, output = self.run.path / (name + ".source"), self.run.path / (name + ".declined")
        source.write_bytes(data)
        row = self.invoke("encode", source, output, ranges, allowed=(2,))
        check(not output.exists(), "declined encode wrote output")
        return {"expected_exit": 2, "returncode": row["returncode"], "source_bytes": len(data)}

    def reject_wire(self, name, data):
        source, output = self.run.path / (name + ".hps"), self.run.path / (name + ".rejected")
        source.write_bytes(data)
        row = self.invoke("decode", source, output, allowed=(1,))
        check(not output.exists(), "rejected decode wrote output")
        return {"expected_exit": 1, "returncode": row["returncode"], "wire_bytes": len(data)}

    def case(self, name, function):
        self.suite.case(name, function)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path,
                        default=hs.BUILD / "halo_png_structure_probe")
    parser.add_argument("--timeout", type=int, default=120, help="per-native-invocation seconds")
    parser.add_argument("--mutations", type=int, default=0,
                        help="optional fixed-seed inner-frame mutations; allowed exits are exactly 0 or 1")
    args = parser.parse_args()
    check(args.timeout > 0 and 0 <= args.mutations <= 4096, "invalid timeout/mutation count")
    probe = args.probe.resolve()
    check(probe.is_file(), f"missing probe: {probe}; build it separately first")
    runner = PngSuite(probe, args.timeout)
    generated = fixtures()
    runner.run.data["fixture_manifest"] = {name: {"sha256": hashlib.sha256(value["bytes"]).hexdigest(),
        "features": value["features"]} for name, value in generated.items()}
    runner.run.save()
    for name, fixture in generated.items():
        runner.case("roundtrip-" + name, lambda n=name, f=fixture:
                    runner.roundtrip(n, f["bytes"], [(0, len(f["bytes"]))], f["features"]))

    plain = generated["fixed-literals-all-filters"]["bytes"]
    indexed = generated["indexed-palette-depth2"]["bytes"]
    invalid = {
        "bad-CRC": plain[:-1] + bytes([plain[-1] ^ 1]),
        "palette-missing": assemble_chunks([entry for entry in chunks(indexed) if entry[0] != b"PLTE"]),
        "palette-empty": alter_chunk(indexed, b"PLTE", lambda _: b""),
        "palette-nontriplet": alter_chunk(indexed, b"PLTE", lambda p: p[:-1]),
        "palette-too-many-for-depth": alter_chunk(indexed, b"PLTE", lambda p: p + b"\0\0\0"),
        "palette-over256": alter_chunk(indexed, b"PLTE", lambda _: bytes(257 * 3)),
        "unknown-critical": plain[:-12] + chunk(b"ABCD", b"") + plain[-12:],
        "bad-filter": png(deflate([("fixed", [5, 0])], b"\5\0")[0], 1),
        "geometry-mismatch": alter_chunk(plain, b"IHDR", lambda p: struct.pack(">I", 17) + p[4:]),
        "truncated-chunk": plain[:-3],
        "trailing-source": plain + b"x",
    }
    entries = chunks(indexed)
    palette_entry = next(entry for entry in entries if entry[0] == b"PLTE")
    invalid["palette-duplicate"] = assemble_chunks(entries[:-1] + [palette_entry] + entries[-1:])
    no_palette = [entry for entry in entries if entry[0] != b"PLTE"]
    invalid["palette-after-IDAT"] = assemble_chunks(no_palette[:-1] + [palette_entry] + no_palette[-1:])
    invalid["palette-on-grayscale"] = plain[:-12] + chunk(b"PLTE", bytes(3)) + plain[-12:]
    split = chunks(generated["empty-multiple-IDAT-splits"]["bytes"])
    first_idat = next(i for i, entry in enumerate(split) if entry[0] == b"IDAT")
    ancillary = (b"tEXt", b"note\0split", 10, struct.pack(">I", zlib.crc32(b"tEXtnote\0split")))
    # Insert between IDATs while preserving every original CRC.
    split.insert(first_idat + 1, ancillary)
    invalid["noncontiguous-IDAT"] = assemble_chunks(split)
    for name, data in invalid.items():
        runner.case("decline-" + name, lambda n=name, d=data:
                    runner.reject_source("decline-" + n, d, [(0, len(d))]))
    for name, ranges in {"no-ranges": [], "overlap": [(0, len(plain)), (1, 2)],
                         "offset-out-of-bounds": [(len(plain) + 1, 1)],
                         "extent-out-of-bounds": [(1, len(plain))], "zero-range": [(0, 0)],
                         "huge-range": [(0, (1 << 64) - 1)]}.items():
        runner.case("decline-" + name, lambda n=name, r=ranges:
                    runner.reject_source("decline-" + n, plain, r))

    prefix, suffix = b"literal-prefix\0\xff", b"\0literal-suffix\xff"
    around = prefix + plain + suffix
    runner.case("literal-around-validPNG", lambda: runner.roundtrip("literal-around-validPNG", around,
                [(len(prefix), len(plain))], expected_tags=[0, 1, 0]))
    bad = invalid["palette-empty"]
    mixed = bad + prefix + plain + suffix
    runner.case("unsupported-range-falls-back-literal", lambda: runner.roundtrip("unsupported-fallback", mixed,
                [(0, len(bad)), (len(bad) + len(prefix), len(plain))], expected_tags=[0, 1, 0]))
    double = plain + prefix + indexed
    runner.case("unsorted-multiple-PNG-ranges", lambda: runner.roundtrip("unsorted-multiple", double,
                [(len(plain) + len(prefix), len(indexed)), (0, len(plain))], expected_tags=[1, 0, 1]))

    # Every malformed case below is independently recompressed, giving XZ a
    # valid CRC64 and forcing native parsing past the envelope integrity gate.
    seed = "fixed-both-length258"
    if seed in runner.good:
        wire, frame, original = runner.good[seed]
        repacked = runner.run.path / "stdlib-recompressed.hps"
        repacked.write_bytes(envelope(wire))

        def recompressed_roundtrip():
            output = runner.run.path / "stdlib-recompressed.restored"
            row = runner.invoke("decode", repacked, output)
            check(output.read_bytes() == original, "stdlib-recompressed native decode mismatch")
            return {"byte_identical": True, "returncode": row["returncode"]}

        runner.case("stdlib-recompressed-valid-frame", recompressed_roundtrip)

        def frame_case(name, change, source_frame=frame):
            def operation():
                mutated = copy.deepcopy(source_frame)
                change(mutated, mutated["segments"][0])
                return runner.reject_wire(name, envelope(pack_frame(mutated)))
            runner.case("malformed-" + name, operation)

        def program_case(name, change):
            def mutate(frame_value, segment):
                program = segment["parsed_program"]
                change(program, program["blocks"][0])
                segment["program"] = pack_program(program)
            frame_case(name, mutate)

        for name, value in (("original-size-zero", 0), ("original-size-underflow", 1),
                            ("original-size-too-large", frame["original_size"] + 1)):
            frame_case(name, lambda f, s, v=value: f.update(original_size=v))
        frame_case("segment-tag", lambda f, s: s.update(tag=2))
        frame_case("png-size-zero", lambda f, s: s.update(png_size=0))
        frame_case("png-size-exceeds-original", lambda f, s: s.update(png_size=f["original_size"] + 1))
        frame_case("inflated-mismatch", lambda f, s: s.update(inflated=s["inflated"] + 1))
        frame_case("inflated-budget", lambda f, s: s.update(inflated=BUDGET))
        frame_case("literal-truncated", lambda f, s: s.update(literals=s["literals"][:-1]))
        frame_case("literal-unused", lambda f, s: s.update(literals=s["literals"] + b"x"))
        frame_case("literal-wrong-adler", lambda f, s: s.update(literals=b"\1"))
        frame_case("program-truncated", lambda f, s: s.update(program=s["program"][:-1]))
        frame_case("program-trailing", lambda f, s: s.update(program=s["program"] + b"x"))
        frame_case("shell-truncated", lambda f, s: s.update(shell=s["shell"][:-1]))
        frame_case("shell-signature", lambda f, s: s.update(shell=b"x" + s["shell"][1:]))
        frame_case("shell-badCRC", lambda f, s: s.update(shell=s["shell"][:-1] + bytes([s["shell"][-1] ^ 1])))
        frame_case("shell-geometry", lambda f, s: s.update(shell=alter_chunk(s["shell"], b"IHDR",
                   lambda p: struct.pack(">I", 0) + p[4:], shell=True)))
        frame_case("shell-invalid-interlace", lambda f, s: s.update(shell=alter_chunk(s["shell"], b"IHDR",
                   lambda p: p[:-1] + b"\2", shell=True)))
        program_case("zlib-header", lambda p, b: p.update(zheader=b"\0\0"))
        program_case("header-bits-zero", lambda p, b: b.update(bits=0))
        program_case("header-bits-over-bound", lambda p, b: b.update(bits=8193))
        program_case("header-reserved-kind", lambda p, b: b.update(header=b"\7"))
        program_case("header-unused-highbits", lambda p, b: b.update(header=bytes([b["header"][0] | 128])))
        first_block = frame["segments"][0]["parsed_program"]["blocks"][0]
        column_prefix = (frame["segments"][0]["parsed_program"]["zheader"]
                         + uleb(first_block["bits"]) + first_block["header"])
        for name, truncated in (
                ("header-packed-truncated", column_prefix[:-1]),
                ("heads-size-truncated-ULEB", column_prefix + b"\x80"),
                ("heads-extent-truncated", column_prefix + uleb(100) + b"\0"),
                ("extras-size-truncated-ULEB", column_prefix + blob(first_block["heads"]) + b"\x80"),
                ("distances-size-truncated-ULEB", column_prefix + blob(first_block["heads"])
                 + blob(first_block["extras"]) + b"\x80")):
            frame_case(name, lambda f, s, v=truncated: s.update(program=v))
        program_case("heads-empty-EOB-missing", lambda p, b: b.update(heads=b""))
        program_case("heads-truncated-EOB", lambda p, b: b.update(heads=b["heads"][:-1]))
        program_case("heads-tag30", lambda p, b: b.update(heads=bytes([(b["heads"][0] & 224) | 30]) + b["heads"][1:]))
        program_case("heads-tag31", lambda p, b: b.update(heads=b"\x1f"))
        program_case("heads-run-exceeds-inflate", lambda p, b: b.update(heads=b"\xe0" + uleb(BUDGET)))
        program_case("heads-run-noncanonical", lambda p, b: b.update(heads=b"\xe0\x80\0"))
        program_case("heads-trailing-after-EOB", lambda p, b: b.update(heads=b["heads"] + b"\0"))
        program_case("extras-truncated", lambda p, b: b.update(extras=b""))
        program_case("extras-out-of-width", lambda p, b: b.update(extras=b"\x20"))
        program_case("extras-trailing", lambda p, b: b.update(extras=b["extras"] + b"\0"))
        for name, distances in (("distances-truncated", b""), ("distance-zero", b"\0\1"),
                                ("distance-over32768", uleb(32769) + b"\1"),
                                ("distance-before-history", b"\2\1"),
                                ("distance-noncanonical", b"\x81\0\1"),
                                ("distance-trailing", b"\1\1\1")):
            program_case(name, lambda p, b, d=distances: b.update(distances=d))
        program_case("final-padding-out-of-width", lambda p, b: p.update(padding=b"\xff"))
        program_case("adler-mismatch", lambda p, b: p.update(adler=bytes(4)))

        def invalid_filter(f, s):
            raw = bytes([5]) * 517
            s["literals"] = b"\5"
            p = s["parsed_program"]
            p["adler"] = struct.pack(">I", zlib.adler32(raw))
            s["program"] = pack_program(p)
        frame_case("filter-selector-with-correct-adler", invalid_filter)
        stored_name = "stored-nonzero-alignment-all-filters"
        if stored_name in runner.good:
            def stored_complement(f, s):
                program = s["parsed_program"]
                block = program["blocks"][0]
                packed = bytearray(block["header"])
                packed[-1] ^= 1
                block["header"] = bytes(packed)
                s["program"] = pack_program(program)
            frame_case("stored-LEN-NLEN-mismatch", stored_complement, runner.good[stored_name][1])
            frame_case("stored-data-truncated", lambda f, s: s.update(literals=s["literals"][:-1]),
                       runner.good[stored_name][1])

        if "indexed-palette-depth2" in runner.good:
            indexed_frame = runner.good["indexed-palette-depth2"][1]
            for name, mutate_palette in (("palette-empty", lambda p: b""),
                                         ("palette-nontriplet", lambda p: p[:-1]),
                                         ("palette-too-many", lambda p: p + bytes(3))):
                def mutation(f, s, fn=mutate_palette):
                    old = len(s["shell"])
                    s["shell"] = alter_chunk(s["shell"], b"PLTE", fn, shell=True)
                    delta = len(s["shell"]) - old
                    s["png_size"] += delta
                    f["original_size"] += delta
                frame_case("inner-" + name, mutation, indexed_frame)

        if "dynamic-repeat16-17-18" in runner.good:
            dynamic_frame = runner.good["dynamic-repeat16-17-18"][1]
            def bad_dynamic(f, s):
                p = s["parsed_program"]
                b = p["blocks"][0]
                # Measured dynamic header starts with BFINAL/BTYPE followed by
                # HLIT. Set HLIT=31 (288 symbols), which RFC1951 forbids.
                packed = bytearray(b["header"])
                packed[0] |= 0xf8
                b["header"] = bytes(packed)
                s["program"] = pack_program(p)
            frame_case("dynamic-HLIT-over286", bad_dynamic, dynamic_frame)
            def absent_literal(f, s):
                s["literals"] = bytes([4]) + s["literals"][1:]
            frame_case("dynamic-literal-not-in-tree", absent_literal, dynamic_frame)

        malformed_frames = {
            "frame-trailing": wire + b"\0",
            "frame-truncated": wire[:-1],
            "frame-empty": b"",
            "frame-count-zero": uleb(frame["original_size"]) + b"\0",
            "frame-count-overlimit": uleb(frame["original_size"]) + uleb(65537),
            "frame-count-impossible": uleb(frame["original_size"]) + uleb(65536) + b"\0\1",
            "frame-noncanonical-number": b"\x80\0" + wire,
            "frame-overlong-number": b"\x80" * 6 + wire,
            "frame-number-overbudget": b"\xff\xff\xff\xff\x7f" + wire,
            "frame-truncated-number": b"\x80",
            "literal-only-no-transform": uleb(1) + b"\1\0\1x",
            "literal-empty": uleb(1) + b"\1\0\0",
            "literal-extent-truncated": uleb(1) + b"\1\0\2x",
        }
        for name, value in malformed_frames.items():
            runner.case("malformed-" + name, lambda n=name, v=value:
                        runner.reject_wire(n, envelope(v)))

        valid = envelope(wire)
        _, compressed = unpack_envelope(valid)
        prefix = b"HPS1" + uleb(len(wire))
        bad_envelopes = {
            "magic": b"BAD1" + valid[4:], "empty": b"", "magic-only": b"HPS1",
            "size-zero": b"HPS1\0" + compressed,
            "size-overbudget": b"HPS1\x81\x80\x80\x80\1" + compressed,
            "size-noncanonical": b"HPS1\x81\0" + compressed,
            "size-overlong": b"HPS1" + b"\x80" * 6 + compressed,
            "size-truncated-ULEB": b"HPS1\x80",
            "size-minus-one": b"HPS1" + uleb(len(wire) - 1) + compressed,
            "size-plus-one": b"HPS1" + uleb(len(wire) + 1) + compressed,
            "XZ-empty": prefix, "XZ-header-truncated": prefix + compressed[:11],
            "XZ-footer-truncated": valid[:-1], "XZ-trailing": valid + b"x",
            "XZ-stream-padding": valid + bytes(4),
            "XZ-concatenated": valid + compressed,
            "XZ-CRC64-corrupt": prefix + corrupt_xz_crc64(compressed),
            "XZ-check-CRC32": envelope(wire, lzma.CHECK_CRC32),
            "XZ-check-none": envelope(wire, lzma.CHECK_NONE),
            "XZ-check-SHA256": envelope(wire, lzma.CHECK_SHA256),
        }
        for name, value in bad_envelopes.items():
            runner.case("envelope-" + name, lambda n=name, v=value:
                        runner.reject_wire("envelope-" + n, v))

        if args.mutations:
            def mutations():
                rng, rows = random.Random(0x48505331), []
                for index in range(args.mutations):
                    data = bytearray(wire)
                    offset = rng.randrange(len(data))
                    bit = rng.randrange(8)
                    data[offset] ^= 1 << bit
                    source = runner.run.path / f"mutation-{index:04d}.hps"
                    output = runner.run.path / f"mutation-{index:04d}.output"
                    source.write_bytes(envelope(bytes(data)))
                    row = runner.invoke("decode", source, output, allowed=(0, 1))
                    if row["returncode"] == 0:
                        check(output.is_file(), "successful mutated decode did not write output")
                    rows.append({"index": index, "offset": offset, "bit": bit,
                                 "returncode": row["returncode"], "seconds": row["seconds"],
                                 "output_bytes": output.stat().st_size if output.exists() else None,
                                 "output_sha256": hs.sha256(output) if output.exists() else None})
                return {"seed": "0x48505331", "attempts": len(rows),
                        "accepted": sum(row["returncode"] == 0 for row in rows),
                        "rejected": sum(row["returncode"] == 1 for row in rows),
                        "scope": "robustness only; acceptance or rejection is allowed, signals are failures",
                        "details": rows}
            runner.case("fixed-seed-inner-mutations", mutations)
    else:
        runner.case("malformed-seed-prerequisite", lambda: check(False, "required native seed encode/decode failed"))

    failed = any(case["status"] == "fail" for case in runner.run.data["cases"].values())
    runner.run.data.update(status="fail" if failed else "pass",
                           case_count=len(runner.run.data["cases"]),
                           failed_cases=[name for name, case in runner.run.data["cases"].items() if case["status"] == "fail"],
                           known_gaps=["Not an exhaustive RFC1951/PNG conformance suite or coverage-guided fuzzer",
                                       "Resource ceilings tested by declarations, not 256MiB allocation stress",
                                       "Does not measure image benchmark size/performance or replace historical inputs"])
    runner.run.save()
    print(f"ASI results_json={runner.run.result.relative_to(hs.ROOT)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
