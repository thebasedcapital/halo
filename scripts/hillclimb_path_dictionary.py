#!/usr/bin/env python3
"""Offline archive-local MAN2 dictionary experiment; never rewrites an archive.

Run: python3 scripts/hillclimb_path_dictionary.py [--archive FILE.halo ...]
Artifacts: build/hillclimb-path-dictionary/<unique UTC run>/results.json.

Six fixed candidates: row quorum 2/3/4, each with full paths or MAN2's byte
prefix plus a component-coded residual. Components are split on literal '/';
no Unicode normalization, path cleanup, corpus-name routing, or omitted hashes.
Each candidate pays for its magic, flags, dictionary, reference/literal tokens,
row sizes, original stream permutation, and original optional hash plane.

Experimental HALOPDQ1 wire format (unsigned LEB128 integers, byte strings):
  magic[8], row_count, flags, sized(chunk), sized(format), dictionary_count,
  sized(dictionary_entry)*, rows*, optional original SHA256[32]*.
Flags 0/1 retain MAN2's hashes/permutation bits; bit 2 enables byte prefix reuse.
Each row: optional prefix, component_count, component tokens*, size,
optional stream_index. An odd token is (dictionary_index << 1) | 1; an even
 token is literal_byte_length << 1 followed by those exact residual bytes.
Join components with '/' then prepend the previous path's byte prefix.
Dictionary ordering is byte-lexicographic; all original row ordering is retained.
The decoder is deliberately independent of the dictionary-selection heuristic.

Size comparisons cover COMPLETE stored section payloads, not path-only savings.
write_binary_section has no extra on-disk section header, but footer references,
codec dispatch, and integration are NOT modeled here: no archive-win claim.
A negative experiment is a successful measurement (exit 0); errors exit 1.
No builds, downloads, corpus/pin changes, or production-format changes.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "build/autoresearch-runs/20261019T013737.999856Z-bysg0g4v"
MAN2 = b"HALOMAN2"
DICTIONARY_MAGIC = b"HALOPDQ1"
U64_MAX = (1 << 64) - 1
CANDIDATES = tuple((quorum, prefix) for quorum in (2, 3, 4) for prefix in (False, True))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha.hexdigest()}


def varint(value):
    if not 0 <= value <= U64_MAX:
        raise ValueError("integer outside uint64")
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def sized(data):
    return varint(len(data)) + data


class Reader:
    def __init__(self, data, magic):
        if not data.startswith(magic):
            raise ValueError("invalid section magic")
        self.data = data
        self.pos = len(magic)

    def take(self, count):
        if count < 0 or count > len(self.data) - self.pos:
            raise ValueError("truncated section")
        result = self.data[self.pos:self.pos + count]
        self.pos += count
        return result

    def integer(self):
        value = 0
        start = self.pos
        for shift in range(0, 70, 7):
            byte = self.take(1)[0]
            if shift == 63 and byte > 1:
                raise ValueError("varint overflow")
            value |= (byte & 127) << shift
            if byte < 128:
                if self.data[start:self.pos] != varint(value):
                    raise ValueError("noncanonical varint")
                return value
        raise ValueError("unterminated varint")

    def string(self):
        return self.take(self.integer())

    def count(self):
        value = self.integer()
        if value > len(self.data):
            raise ValueError("impossible element count")
        return value

    def finish(self):
        if self.pos != len(self.data):
            raise ValueError("trailing section bytes")


@dataclass(frozen=True)
class Row:
    path: bytes
    size: int
    stream_index: int
    sha256: bytes = b""


@dataclass(frozen=True)
class Manifest:
    flags: int
    chunk: bytes
    format: bytes
    rows: tuple


def common_prefix(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def finish_manifest(reader, flags, chunk, fmt, rows):
    if flags & 1:
        rows = [Row(row.path, row.size, row.stream_index, reader.take(32)) for row in rows]
    reader.finish()
    if sorted(row.stream_index for row in rows) != list(range(len(rows))):
        raise ValueError("stream indices are not a complete permutation")
    return Manifest(flags, chunk, fmt, tuple(rows))


def decode_man2(raw):
    reader = Reader(raw, MAN2)
    count, flags = reader.count(), reader.integer()
    if flags & ~3:
        raise ValueError("unsupported MAN2 flags")
    chunk, fmt = reader.string(), reader.string()
    rows = []
    previous = b""
    for index in range(count):
        prefix = reader.integer()
        if prefix > len(previous):
            raise ValueError("invalid MAN2 prefix")
        path = previous[:prefix] + reader.string()
        size = reader.integer()
        stream_index = reader.integer() if flags & 2 else index
        rows.append(Row(path, size, stream_index))
        previous = path
    return finish_manifest(reader, flags, chunk, fmt, rows)


def encode_man2(manifest):
    out = bytearray(MAN2 + varint(len(manifest.rows)) + varint(manifest.flags)
                    + sized(manifest.chunk) + sized(manifest.format))
    previous = b""
    for row in manifest.rows:
        prefix = common_prefix(previous, row.path)
        out += varint(prefix) + sized(row.path[prefix:]) + varint(row.size)
        if manifest.flags & 2:
            out += varint(row.stream_index)
        previous = row.path
    if manifest.flags & 1:
        for row in manifest.rows:
            if len(row.sha256) != 32:
                raise ValueError("invalid source hash length")
            out += row.sha256
    return bytes(out)


def path_parts(manifest, prefix_mode):
    previous = b""
    for row in manifest.rows:
        prefix = common_prefix(previous, row.path) if prefix_mode else 0
        yield prefix, row.path[prefix:].split(b"/")
        previous = row.path


def encode_dictionary(manifest, quorum, prefix_mode):
    paths = list(path_parts(manifest, prefix_mode))
    occurrences, row_frequency = Counter(), Counter()
    for _, components in paths:
        occurrences.update(components)
        row_frequency.update(set(components))
    eligible = sorted(component for component, count in row_frequency.items()
                      if component and count >= quorum)
    # Conservative reference width: pruning can only reduce it. Admit an entry
    # only when literal-token savings pay its entire sized dictionary entry,
    # with at least one byte to spare. Final compressed size is the real judge.
    reference_bytes = len(varint(((max(len(eligible), 1) - 1) << 1) | 1))
    dictionary = [component for component in eligible
                  if occurrences[component] * (len(varint(len(component) << 1))
                      + len(component) - reference_bytes) > len(sized(component))]
    indices = {component: index for index, component in enumerate(dictionary)}
    header = (DICTIONARY_MAGIC + varint(len(manifest.rows))
              + varint(manifest.flags | (4 if prefix_mode else 0))
              + sized(manifest.chunk) + sized(manifest.format))
    table = varint(len(dictionary)) + b"".join(sized(component) for component in dictionary)
    out = bytearray(header + table)
    costs = {"header_bytes": len(header), "dictionary_bytes": len(table),
             "path_framing_bytes": 0, "reference_bytes": 0, "literal_bytes": 0,
             "size_bytes": 0, "permutation_bytes": 0, "hash_bytes": 0}
    references = 0
    for row, (prefix, components) in zip(manifest.rows, paths):
        framing = (varint(prefix) if prefix_mode else b"") + varint(len(components))
        out += framing
        costs["path_framing_bytes"] += len(framing)
        for component in components:
            if component in indices:
                token = varint((indices[component] << 1) | 1)
                costs["reference_bytes"] += len(token)
                references += 1
            else:
                token = varint(len(component) << 1) + component
                costs["literal_bytes"] += len(token)
            out += token
        encoded_size = varint(row.size)
        out += encoded_size
        costs["size_bytes"] += len(encoded_size)
        if manifest.flags & 2:
            permutation = varint(row.stream_index)
            out += permutation
            costs["permutation_bytes"] += len(permutation)
    if manifest.flags & 1:
        for row in manifest.rows:
            if len(row.sha256) != 32:
                raise ValueError("invalid source hash length")
            out += row.sha256
            costs["hash_bytes"] += len(row.sha256)
    if sum(costs.values()) != len(out):
        raise ValueError("incomplete candidate cost accounting")
    return bytes(out), {"dictionary_entries": len(dictionary), "references": references,
                        "raw_cost_breakdown": costs}


def decode_dictionary(raw):
    reader = Reader(raw, DICTIONARY_MAGIC)
    count, flags = reader.count(), reader.integer()
    if flags & ~7:
        raise ValueError("unsupported dictionary flags")
    chunk, fmt = reader.string(), reader.string()
    dictionary = [reader.string() for _ in range(reader.count())]
    if dictionary != sorted(set(dictionary)) or any(b"/" in item for item in dictionary):
        raise ValueError("noncanonical dictionary")
    rows = []
    previous = b""
    for index in range(count):
        prefix = reader.integer() if flags & 4 else 0
        if prefix > len(previous):
            raise ValueError("invalid dictionary path prefix")
        components = []
        for _ in range(reader.count()):
            token = reader.integer()
            if token & 1:
                reference = token >> 1
                if reference >= len(dictionary):
                    raise ValueError("invalid dictionary reference")
                component = dictionary[reference]
            else:
                component = reader.take(token >> 1)
            if b"/" in component:
                raise ValueError("separator inside path component")
            components.append(component)
        if not components:
            raise ValueError("path requires at least one component")
        path = previous[:prefix] + b"/".join(components)
        size = reader.integer()
        stream_index = reader.integer() if flags & 2 else index
        rows.append(Row(path, size, stream_index))
        previous = path
    return finish_manifest(reader, flags & 3, chunk, fmt, rows)


def selfchecks():
    # In-memory snapshots only: no source corpus copied or packed as a test.
    snapshots = {
        "unique": [b"alpha", b"bravo", b"charlie"],
        "unicode": [text.encode("utf-8") for text in
                    ("λ/雪/a", "λ/雪/b", "λ/é", "λ/e\u0301")],
        "empty-components": [b"", b"/", b"//", b"/a//b/", b"a//b", b"a///b"],
        "long-prefix": [b"p" * 17000 + suffix for suffix in (b"/one", b"/two", b"/three")],
        "repeated-components": [b"shared/path/" + str(index).encode() for index in range(8)],
        "zero-rows": [],
    }
    checked = []
    for name, paths in snapshots.items():
        for flags in range(4):
            rows = tuple(Row(path, (1 << 40) + index if index else 0,
                             len(paths) - 1 - index if flags & 2 else index,
                             hashlib.sha256(path).digest() if flags & 1 else b"")
                         for index, path in enumerate(sorted(paths)))
            manifest = Manifest(flags, b"c" * 64, b"opaque-solid-format", rows)
            source = encode_man2(manifest)
            if decode_man2(source) != manifest:
                raise ValueError(f"MAN2 snapshot failed: {name}/{flags}")
            for quorum, prefix in CANDIDATES:
                candidate, _ = encode_dictionary(manifest, quorum, prefix)
                restored = decode_dictionary(candidate)
                if restored != manifest or encode_man2(restored) != source:
                    raise ValueError(f"dictionary snapshot failed: {name}/{flags}/{quorum}/{prefix}")
            checked.append({"snapshot": name, "flags": flags, "rows": len(rows),
                            "candidates_exact": len(CANDIDATES)})
    return checked


class Evidence:
    def __init__(self, args):
        base = ROOT / "build/hillclimb-path-dictionary"
        base.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(
            prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-"), dir=base))
        (self.path / "commands").mkdir()
        self.timeout = args.timeout
        self.xz = shutil.which("xz")
        self.data = {
            "schema": 1, "protocol": "offline-archive-local-MAN2-component-dictionary",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": vars(args), "host": {"platform": platform.platform(),
                "python": sys.version, "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION,
                "zlib_compile": zlib.ZLIB_VERSION},
            "sources": [identity(Path(__file__).resolve()),
                        identity(ROOT / "native/halo_archive_cli.cpp")],
            "tools": {}, "commands": [], "archives": [],
            "candidate_budget_per_archive": len(CANDIDATES),
            "candidate_policy": "quorum 2/3/4 distinct rows x full/prefix-residual; "
                "byte-sorted components; conservative full-entry amortization > 0",
            "measurement_scope": "complete stored section payloads only; all dictionary, "
                "reference, residual, framing, size, permutation, hash bytes charged; "
                "footer/dispatch not modeled, no whole-archive win asserted",
            "compression_policy": "native order: zlib level 9, xz --threads=1 "
                "--lzma2=preset=2,pb=0,lc=3 for 64KiB <= raw < 4MiB, "
                "otherwise preset=9e,pb=0,lc=3; raw; strictly smaller replaces best",
        }
        self.save()

    def save(self):
        (self.path / "results.json").write_text(json.dumps(self.data, indent=2) + "\n")

    def command(self, name, argv, incoming=None):
        stem = self.path / "commands" / f"{len(self.data['commands']):03d}-{name}"
        out, err = stem.with_suffix(".stdout"), stem.with_suffix(".stderr")
        record = {"argv": [str(item) for item in argv], "timeout_seconds": self.timeout,
                  "stdout": str(out), "stderr": str(err),
                  "stdin_sha256": digest(incoming) if incoming is not None else None,
                  "stdin_bytes": len(incoming) if incoming is not None else 0}
        self.data["commands"].append(record)
        self.save()
        start = time.perf_counter()
        with out.open("wb") as stdout, err.open("wb") as stderr:
            process = subprocess.Popen(record["argv"], cwd=ROOT,
                stdin=subprocess.PIPE if incoming is not None else subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True,
                env=dict(os.environ, LC_ALL="C", TZ="UTC", XZ_DEFAULTS="", XZ_OPT=""))
            try:
                process.communicate(input=incoming, timeout=self.timeout)
                record["returncode"] = process.returncode
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                record.update(timed_out=True, returncode=process.returncode)
            finally:
                record["seconds"] = time.perf_counter() - start
                self.save()
        if record.get("timed_out") or record["returncode"] != 0:
            raise RuntimeError(f"command failed: {argv}; see {err}")
        return out.read_bytes()

    def compressions(self, name, raw, directory):
        zlib_payload = zlib.compress(raw, 9)
        if zlib.decompress(zlib_payload) != raw:
            raise ValueError("zlib compression inverse mismatch")
        choices = [("zlib", zlib_payload, {"level": 9})]
        if self.xz:
            preset = "2" if 64 * 1024 <= len(raw) < 4 * 1024 * 1024 else "9e"
            options = ["--threads=1", f"--lzma2=preset={preset},pb=0,lc=3", "-c"]
            xz_payload = self.command(name + "-xz", [self.xz, *options], raw)
            if self.command(name + "-unxz", [self.xz, "-d", "-c"], xz_payload) != raw:
                raise ValueError("xz compression inverse mismatch")
            choices.append(("xz", xz_payload, {"argv_options": options}))
        choices.append(("raw", raw, {}))
        best_codec, best, _ = choices[0]
        records = []
        for codec, payload, options in choices:
            path = directory / f"{name}.{codec}"
            path.write_bytes(payload)
            records.append({"codec": codec, "stored_bytes": len(payload),
                            "sha256": digest(payload), "path": str(path), "options": options,
                            "inverse_exact": True})
            if len(payload) < len(best):
                best_codec, best = codec, payload
        return {"best_codec": best_codec, "best_stored_bytes": len(best),
                "best_sha256": digest(best), "options": records,
                "classical_matrix_complete": bool(self.xz)}


def section_reference(metadata):
    # Both references are written by pack_archive; reject disagreement rather
    # than silently selecting a stale descriptor or a different section kind.
    found = []
    for parent in (metadata.get("manifest", {}),
                   metadata.get("layout", {}).get("sections", {})):
        if isinstance(parent, dict) and "solid_files_v2" in parent:
            found.append(parent["solid_files_v2"])
    if not found or not isinstance(found[0], dict):
        raise ValueError("archive has no MAN2 solid_files_v2 section")
    if any(item != found[0] for item in found[1:]):
        raise ValueError("conflicting solid_files_v2 references")
    return found[0]


def measure_archive(evidence, archive, index, cli):
    directory = evidence.path / f"archive-{index:02d}"
    directory.mkdir()
    case = {"input": identity(archive), "status": "running", "candidates": []}
    evidence.data["archives"].append(case)
    evidence.save()
    try:
        metadata_raw = evidence.command(f"metadata-{index:02d}", [cli, "metadata", archive])
        (directory / "metadata.json").write_bytes(metadata_raw)
        metadata = json.loads(metadata_raw)
        section = section_reference(metadata)
        case["section"] = section
        offset, stored_size = section["offset"], section["stored_size"]
        if (type(offset) is not int or type(stored_size) is not int or offset < 0
                or stored_size < 0 or offset + stored_size > case["input"]["bytes"]):
            raise ValueError("invalid section offset/stored_size")
        with archive.open("rb") as stream:
            stream.seek(offset)
            payload = stream.read(stored_size)
        if len(payload) != stored_size or digest(payload) != section["payload_sha256"]:
            raise ValueError("original section payload SHA256 mismatch")
        (directory / "original.stored").write_bytes(payload)
        codec = section["codec"]
        if codec == "halo-solid-files-v2-zlib":
            decoder = zlib.decompressobj()
            raw = decoder.decompress(payload) + decoder.flush()
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError("invalid zlib section framing")
        elif codec == "halo-solid-files-v2-xz":
            if not evidence.xz:
                raise RuntimeError("xz required to decode original section")
            raw = evidence.command(f"original-{index:02d}-unxz", [evidence.xz, "-d", "-c"], payload)
        elif codec == "halo-solid-files-v2-raw":
            raw = payload
        else:
            raise ValueError(f"unsupported MAN2 codec: {codec}")
        if "raw_size" in section and section["raw_size"] != len(raw):
            raise ValueError("original raw_size mismatch")
        original = decode_man2(raw)
        if encode_man2(original) != raw:
            raise ValueError("source MAN2 did not reconstruct byte-exactly")
        if "file_hashes" in section and section["file_hashes"] != bool(original.flags & 1):
            raise ValueError("file_hashes descriptor disagrees with original flags")
        (directory / "original.man2").write_bytes(raw)
        snapshot = {"flags": original.flags, "chunk_hex": original.chunk.hex(),
                    "format_hex": original.format.hex(), "rows": [
                        {"path_hex": row.path.hex(), "size": row.size,
                         "stream_index": row.stream_index, "sha256": row.sha256.hex()}
                        for row in original.rows]}
        snapshot_bytes = (json.dumps(snapshot, indent=2) + "\n").encode()
        (directory / "original-rows.json").write_bytes(snapshot_bytes)
        case.update(row_count=len(original.rows), original_raw_bytes=len(raw),
                    original_stored_bytes=stored_size, original_raw_sha256=digest(raw),
                    rows_snapshot_sha256=digest(snapshot_bytes), source_reconstruction_exact=True)
        baseline = evidence.compressions("baseline", raw, directory)
        case["baseline_recompressed"] = baseline
        case["baseline_selected_payload_reproduced"] = (
            baseline["best_codec"] == codec.removeprefix("halo-solid-files-v2-")
            and baseline["best_sha256"] == digest(payload))
        for quorum, prefix_mode in CANDIDATES:
            name = f"q{quorum}-{'prefix' if prefix_mode else 'full'}"
            candidate, accounting = encode_dictionary(original, quorum, prefix_mode)
            restored = decode_dictionary(candidate)
            if restored != original or encode_man2(restored) != raw:
                raise ValueError(f"candidate rows/flags/order/hash inverse failed: {name}")
            # Determinism is checked on the full candidate, not just its table.
            if encode_dictionary(original, quorum, prefix_mode)[0] != candidate:
                raise ValueError(f"nondeterministic candidate: {name}")
            compression = evidence.compressions(name, candidate, directory)
            row = {"name": name, "quorum": quorum, "prefix_mode": prefix_mode,
                   **accounting, "raw_bytes": len(candidate), "raw_sha256": digest(candidate),
                   "reconstructed_rows_exact": True, "original_man2_bytes_exact": True,
                   "deterministic": True, "compression": compression,
                   "stored_delta_vs_existing_bytes": compression["best_stored_bytes"] - stored_size,
                   "stored_delta_vs_recompressed_man2_bytes": compression["best_stored_bytes"]
                       - baseline["best_stored_bytes"],
                   "delta_sign": "negative = smaller complete section; not an archive win"}
            case["candidates"].append(row)
            evidence.save()
        best = min(case["candidates"], key=lambda row: (row["compression"]["best_stored_bytes"], row["name"]))
        case["best_candidate"] = best["name"]
        case["best_stored_delta_vs_existing_bytes"] = best["stored_delta_vs_existing_bytes"]
        case["evidence_for_production_probe"] = (bool(evidence.xz)
            and case["baseline_selected_payload_reproduced"]
            and best["stored_delta_vs_existing_bytes"] < 0
            and best["stored_delta_vs_recompressed_man2_bytes"] < 0)
        case["status"] = "measured"
    except Exception as error:
        case.update(status="error", error=f"{type(error).__name__}: {error}")
    evidence.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", action="append", help="whole .halo archive; repeatable; defaults to pinned B3/B4")
    parser.add_argument("--container-cli", default=str(ROOT / "build/autoresearch-native/halo_container_cli"))
    parser.add_argument("--timeout", type=int, default=120, help="finite per-command timeout in seconds (1..1800)")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 1800:
        parser.error("--timeout must be 1..1800 seconds")
    evidence = Evidence(args)
    print(f"artifacts: {evidence.path}", flush=True)
    try:
        cli = Path(args.container_cli).expanduser().resolve()
        evidence.data["tools"]["container_cli"] = identity(cli)
        evidence.data["tools"]["xz"] = identity(Path(evidence.xz).resolve()) if evidence.xz else {"status": "unavailable"}
        if evidence.xz:
            evidence.command("xz-version", [evidence.xz, "--version"])
        evidence.data["selfchecks"] = selfchecks()
        archives = ([Path(path).expanduser().resolve() for path in args.archive] if args.archive
                    else [DEFAULT_RUN / "b3.halo", DEFAULT_RUN / "b4.halo"])
        for index, archive in enumerate(archives):
            measure_archive(evidence, archive, index, cli)
        cases = evidence.data["archives"]
        failed = any(case["status"] != "measured" for case in cases)
        eligible = [case for case in cases if case.get("evidence_for_production_probe")]
        evidence.data["status"] = "error" if failed else "measured"
        evidence.data["next_production_step"] = (
            "A complete-section reduction was measured with reproduced baseline and exact rows. "
            "Prototype native encode/decode with the existing MAN2 as a measured fallback, "
            "then compare freshly packed WHOLE archives and exact unpacked trees, including "
            "footer/codec-dispatch costs, before considering a format change."
            if eligible and not failed else
            "No production change justified by this run: retain current MAN2. "
            "Negative section deltas alone are not whole-archive wins; missing xz, "
            "baseline mismatch, or errors make evidence insufficient.")
        evidence.data["finished_utc"] = datetime.now(timezone.utc).isoformat()
        evidence.save()
        print(json.dumps({"status": evidence.data["status"], "results": str(evidence.path / "results.json"),
                          "archives": [{"path": case["input"]["path"], "status": case["status"],
                            "best_section_delta_bytes": case.get("best_stored_delta_vs_existing_bytes"),
                            "error": case.get("error")} for case in cases]}, indent=2))
        return 1 if failed else 0
    except Exception as error:
        evidence.data.update(status="error", error=f"{type(error).__name__}: {error}")
        evidence.save()
        print(f"{type(error).__name__}: {error}; see {evidence.path / 'results.json'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
