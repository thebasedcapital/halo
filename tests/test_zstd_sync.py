#!/usr/bin/env python3
"""Exercise old HSY1 envelopes/opaque patches and the documented legacy break.
Generate once with old ARCHIVE SYNC --generate, test with new ARCHIVE SYNC.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/zstd/sync"
ARCHIVE, SYNC = (str(Path(p).resolve()) for p in sys.argv[1:3])

def run(*args, ok=True):
    p = subprocess.run([str(a) for a in args],capture_output=True)
    if ok and p.returncode: raise RuntimeError(p.stderr.decode()+p.stdout.decode())
    return p

if "--generate" in sys.argv:
    FIX.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="halo-zstd-legacy-") as temp:
        temp=Path(temp)
        old=temp/"old"; old.mkdir(); (old/"data.bin").write_bytes(b"old native sync fixture\n"*100)
        new=temp/"new"; new.mkdir(); (new/"data.bin").write_bytes(b"new finite state entropy repeated bytes\n"*1000)
        for tree,name,codec in ((old,"old","deflate"),(new,"opaque","deflate"),(new,"zstd","zstd")):
            run(ARCHIVE,"pack",tree,FIX/f"{name}.halo","--codec",codec,"--no-solid","--no-index","--no-context","--parity","off")
        run(SYNC,"estimate",FIX/"old.halo",FIX/"summary.hsy1")
        patch_metadata={}
        for name in ("opaque","zstd"):
            p=run(SYNC,"diff",FIX/f"{name}.halo",FIX/"summary.hsy1",FIX/f"{name}.hsy1")
            metadata=json.loads(p.stdout)
            patch_metadata[name]=metadata
            expected=name=="zstd"
            assert any(e.get("wire_codec")=="recompress-zstd19" for e in metadata["extents"])==expected
            run(SYNC,"apply",FIX/"old.halo",FIX/f"{name}.hsy1",temp/"restored.halo")
            assert (temp/"restored.halo").read_bytes()==(FIX/f"{name}.halo").read_bytes()
        # Preserve a fully applicable opaque v2 patch without relying on any
        # canonical metadata encoder: the old producer includes this literal.
        original=(FIX/"opaque.halo").read_bytes()
        metadata_size=int.from_bytes(original[-16:-8],"big")
        document=patch_metadata["opaque"]["new_metadata"]
        document["layout"]["metadata_codec"]="json"
        text=(json.dumps(document,sort_keys=True,indent=2)+"\n").encode()
        target=original[:-16-metadata_size]+text+len(text).to_bytes(8,"big")+original[-8:]
        (FIX/"opaque-literal.halo").write_bytes(target)
        p=run(SYNC,"diff",FIX/"opaque-literal.halo",FIX/"summary.hsy1",FIX/"opaque-literal.hsy1")
        assert json.loads(p.stdout)["canonical_metadata"] is False
        run(SYNC,"apply",FIX/"old.halo",FIX/"opaque-literal.hsy1",temp/"restored.halo")
        assert (temp/"restored.halo").read_bytes()==target
        expected={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in FIX.iterdir() if p.is_file() and p.suffix in (".halo",".hsy1")}
        (FIX/"sha256.json").write_text(json.dumps(expected,indent=2)+"\n")
    print("generated old-build summary, opaque patch, and libzstd-pinned recompression patch")
else:
    with tempfile.TemporaryDirectory(prefix="halo-zstd-sync-") as temp:
        temp=Path(temp)
        # New diff must accept an old summary; v3 generation remains reversible.
        run(SYNC,"diff",FIX/"opaque.halo",FIX/"summary.hsy1",temp/"new.hsy1")
        assert (temp/"new.hsy1").read_bytes()[:8]==b"HSY1PAT3"
        run(SYNC,"apply",FIX/"old.halo",temp/"new.hsy1",temp/"new.halo")
        assert (temp/"new.halo").read_bytes()==(FIX/"opaque.halo").read_bytes()
        run(SYNC,"apply",FIX/"old.halo",FIX/"opaque-literal.hsy1",temp/"opaque-literal.halo")
        assert (temp/"opaque-literal.halo").read_bytes()==(FIX/"opaque-literal.halo").read_bytes()
        # New v3 canonical zstd transcoding is pinned to the native encoder.
        source=temp/"source"; source.mkdir()
        (source/"data.bin").write_bytes(b"new finite state entropy repeated bytes\n"*1000)
        run(ARCHIVE,"pack",source,temp/"native.halo","--codec","zstd","--no-solid","--no-index","--no-context","--parity","off")
        p=run(SYNC,"diff",temp/"native.halo",FIX/"summary.hsy1",temp/"native.hsy1")
        native_patch=json.loads(p.stdout)
        assert any(e.get("wire_codec")=="recompress-halo-zstd19" for e in native_patch["extents"])
        run(SYNC,"apply",FIX/"old.halo",temp/"native.hsy1",temp/"native-restored.halo")
        assert (temp/"native-restored.halo").read_bytes()==(temp/"native.halo").read_bytes()
        # Recreate canonical legacy metadata through the native dictionary encoder.
        run(SYNC,"apply",FIX/"old.halo",FIX/"opaque.hsy1",temp/"opaque.halo")
        assert hashlib.sha256((temp/"opaque.halo").read_bytes()).digest()==hashlib.sha256((FIX/"opaque.halo").read_bytes()).digest()
        # Old .halo zstd chunks still verify and unpack independently of sync.
        run(ARCHIVE,"verify",FIX/"zstd.halo")
        run(ARCHIVE,"unpack",FIX/"zstd.halo",temp/"unpacked")
        assert (temp/"unpacked/data.bin").read_bytes()==b"new finite state entropy repeated bytes\n"*1000
        error=run(SYNC,"apply",FIX/"old.halo",FIX/"zstd.hsy1",temp/"legacy.halo",ok=False)
        assert error.returncode!=0
        for message in (b"extent at offset",b"libzstd-pinned encoder",b"HALO no longer links",b"regenerate",b"halo sync summary",b"halo sync patch"):
            assert message in error.stderr,error.stderr
    print("legacy envelopes/literal and canonical opaque patches accepted; old zstd archive verified/unpacked; v3 transcoding exact; legacy zstd error actionable")
