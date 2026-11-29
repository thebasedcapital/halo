#!/usr/bin/env python3
"""Materialize pinned offline benchmark corpora.

B2/B3/B4 are frozen snapshots; B5 is derived only from those sha-checked assets.
Every B5 file has a fixed SHA-256. DEFLATE output is pinned too: a different
Python/zlib implementation fails closed rather than silently changing inputs.
Generation uses Python's standard library only. Both gzip fixtures use zlib,
with explicit header bytes instead of a host-dependent gzip command.
"""
from __future__ import annotations

import argparse
import hashlib
import gzip
import io
import json
import lzma
import shutil
import sys
import tarfile
import zipfile
import zlib
from xml.sax.saxutils import escape
from pathlib import Path

SEED = "halo-corpora-20260708-frozen-snapshot"
CORPORA = {
    "b3_halo_versions_small": {
        "asset": "assets/b3_halo_versions_small.tar.xz",
        "tree": "halo-versions-small",
        "asset_sha256": "50ae65bb09b09251bf1701a63f51f84d35d0690b552129be14f5782a6331645e",
    },
    "b4_docs_json_corpus": {
        "asset": "assets/b4_docs_json_corpus.tar.xz",
        "tree": "docs-json-corpus",
        "asset_sha256": "f24f34909eab680459b79736f49f0e59f30d9404c3f9eb1ac7e46fb449b28b48",
    },
    "b2_three_file_slice": {
        "asset": "assets/b2_three_file_slice.tar.xz",
        "tree": "b2-qwen-preflight-corpus",
        "asset_sha256": "fdbc7d3c60d0c69fe41ac1b91276bee24152123d85bebe24743bbb8eb08f69e7",
    },
}
B5_NAME = "b5_compressed_containers"
B5_TREE = "compressed-containers"
# Canonical gzip uses Python's raw zlib encoder, not a host-dependent gzip CLI.
B5_SHA256 = {
    "docs-level6.zip": "e47448c2da66c9eb43776755a866ab7021adf73b2e6ac27c1fd8786edc18c103",
    "docs-level9.zip": "33bf5dab558f4ac156b549e36f12413a69b155dc7a8932d628acf0008b9ffc68",
    "docs-python.tar.gz": "9144ef159a4ed1e3c2b0a055a97167ae4ec2c5c175a34f2515e3437394d6d58c",
    "docs-unix.tgz": "2149b2390ab03be2dc0c25ce11c97228e9430f4e2205eba60dc81d6ecbb69714",
    "docs.tar": "25639ccd4e637c11686d7f274eff0165a9c4f54214ed3a09b40e648136025362",
    "document.docx": "9ae3a7e18db508b8b5d06e9946650153eb227fdbe6641c871acc3372534d4ba0",
    "document.zlib": "791b7f78c4091e69de5ff654feaa12c1c867900c1d6690c9a7f640721468fa08",
    "plain/docs.txt": "a2e4e87c391b65f64278169ccf0dca6b6cb1ef3525f8354fff81f770478fbe97",
    "plain/readme.txt": "e3d27cfb1469a8f6a6897eea4ee9a66cb19e18d7ad0573fbb9f4c466f853fe22",
    "plain/source.txt": "19c3afd3da546b00ee54dda0bec6705012435ff9f7c6c18aac38a42cde863b7f",
    "source-fixtures.jar": "8ff2c581a7ebaf95b5784374e9e59be58d4436c3b00dcf46f88b57ffa0d67b56",
}


def asset_files(corpus: str) -> dict[str, bytes]:
    spec = CORPORA[corpus]
    asset = Path(__file__).resolve().parent / spec["asset"]
    if sha256_file(asset) != spec["asset_sha256"]:
        raise RuntimeError(f"asset sha256 mismatch for {asset}")
    files = {}
    with tarfile.open(asset, "r:xz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                relative = Path(member.name).relative_to(spec["tree"]).as_posix()
                with archive.extractfile(member) as stream:
                    files[relative] = stream.read()
    return dict(sorted(files.items()))


def fixed_tar(files: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = info.uid = info.gid = 0
            archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def fixed_zip(files: dict[str, bytes], level: int) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=level) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED,
                             compresslevel=level)
    return stream.getvalue()


def compressed_containers() -> tuple[dict[str, bytes], dict]:
    b3 = asset_files("b3_halo_versions_small")
    b4 = asset_files("b4_docs_json_corpus")
    tar = fixed_tar(b4)
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0,
                       compresslevel=9) as archive:
        archive.write(tar)
    python_gzip = stream.getvalue()
    # Second fixture has explicit Unix framing, rather than depending on the
    # platform-dependent OS byte in gzip.compress or an external gzip command.
    unix_gzip = python_gzip[:9] + b"\x03" + python_gzip[10:]
    provenance = {
        "python": sys.version, "zlib_compile_version": zlib.ZLIB_VERSION,
        "zlib_runtime_version": zlib.ZLIB_RUNTIME_VERSION,
        "gzip_policy": "Python GzipFile level 9, mtime 0; second fixture explicitly sets OS=3. No external gzip CLI.",
        "source_policy": "Only sha-checked B3/B4 frozen repo source/text assets, never the changing checkout.",
    }
    text_names = [name for name in b4 if name.endswith((".md", ".txt"))]
    text = b4[text_names[0]].decode("utf-8")
    document = ('<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t xml:space="preserve">'
                + escape(text) + '</w:t></w:r></w:p></w:body></w:document>')
    docx = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>').encode(),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>').encode(),
        "word/document.xml": document.encode("utf-8"),
    }
    jar = {"META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\r\nCreated-By: HALO pinned B5\r\n\r\n"}
    # Deliberately class-like fixtures, not executable Java: frozen repo source
    # bytes behind a class magic/version prefix exercise binary ZIP members.
    for index, (name, data) in enumerate(list(b3.items())[:8]):
        jar[f"halo/Fixture{index:02d}.class"] = b"\xca\xfe\xba\xbe\x00\x00\x00\x34" + data
    files = {
        "docs.tar": tar,
        "docs-python.tar.gz": python_gzip,
        "docs-unix.tgz": unix_gzip,
        "docs-level6.zip": fixed_zip(b4, 6),
        "docs-level9.zip": fixed_zip(b4, 9),
        "document.docx": fixed_zip(docx, 6),
        "source-fixtures.jar": fixed_zip(jar, 9),
        "document.zlib": zlib.compress(document.encode("utf-8"), level=9),
        "plain/readme.txt": b"HALO B5: pinned compressed containers, exact bytes required.\n",
        "plain/docs.txt": b4[text_names[0]],
        "plain/source.txt": next(iter(b3.values())),
    }
    return files, provenance


def generate_b5(tree: Path, provenance_path: Path | None) -> None:
    files, provenance = compressed_containers()
    actual = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    if actual != B5_SHA256:
        raise RuntimeError(f"B5 generated file SHA256 mismatch (Python/zlib must reproduce pinned bytes): {actual}")
    for name, data in files.items():
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o644)
    for directory in [tree, *(path for path in tree.rglob("*") if path.is_dir())]:
        directory.chmod(0o755)
    if provenance_path is not None:
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(tf: tarfile.TarFile, out_dir: Path) -> None:
    root = out_dir.resolve()
    for member in tf.getmembers():
        target = (out_dir / member.name).resolve()
        if root != target and root not in target.parents:
            raise RuntimeError(f"refusing unsafe tar member: {member.name}")
        if not (member.isdir() or member.isfile()):
            raise RuntimeError(f"refusing non-file tar member: {member.name}")
    tf.extractall(out_dir)


def canonical_tar(tree: Path) -> bytes:
    """GNU-format, name-sorted tar with the existing protocol's metadata."""
    stream = io.BytesIO()
    def metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = "root"
        return info
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.GNU_FORMAT) as archive:
        archive.add(tree, arcname=tree.name, filter=metadata)
    return stream.getvalue()


def canonical_sha(tree: Path) -> str:
    return hashlib.sha256(canonical_tar(tree)).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", choices=sorted([*CORPORA, B5_NAME]))
    parser.add_argument("out_dir", type=Path, help="directory that will receive the corpus tree")
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--provenance", type=Path, help="write B5 generator/tool provenance outside the corpus")
    args = parser.parse_args()

    if args.seed != SEED:
        raise SystemExit(f"unsupported seed {args.seed!r}; expected {SEED!r}")

    spec = CORPORA.get(args.corpus)
    tree = args.out_dir / (spec["tree"] if spec else B5_TREE)
    if tree.exists():
        if not args.overwrite:
            raise SystemExit(f"output tree exists: {tree}; pass --overwrite")
        shutil.rmtree(tree)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if spec is None:
        generate_b5(tree, args.provenance)
    else:
        asset = Path(__file__).resolve().parent / spec["asset"]
        if sha256_file(asset) != spec["asset_sha256"]:
            raise SystemExit(f"asset sha256 mismatch for {asset}")
        with lzma.open(asset, "rb") as raw:
            with tarfile.open(fileobj=raw, mode="r:") as tf:
                safe_extract(tf, args.out_dir)

    print(canonical_sha(tree))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
