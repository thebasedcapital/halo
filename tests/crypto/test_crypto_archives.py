#!/usr/bin/env python3
"""Old fixtures must decrypt/verify; optionally check new output with an old CLI.

Fixtures were generated before the native crypto cutover with the preserved
OpenSSL-linked CLI at build/hillclimb-reference/aa60a11/build/halo_archive_cli.
The fixture password is public test data: halo-compat-password. The committed
private key is likewise ONLY a test key and must never be used for real data.
"""
import pathlib
import subprocess
import sys
import tempfile

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "crypto"
PASSWORD = "halo-compat-password"


def run(cli, *args):
    result = subprocess.run([str(cli), *map(str, args)], text=True, capture_output=True)
    if result.returncode:
        raise AssertionError(f"{args}: {result.stdout}\n{result.stderr}")
    return result.stdout


def unpack(cli, archive, output, encrypted):
    opts = ["--password", PASSWORD] if encrypted else []
    run(cli, "verify", archive, *opts)
    run(cli, "unpack", archive, output, *opts)
    files = [p for p in output.rglob("*") if p.is_file()]
    assert len(files) == 1, files
    assert files[0].read_bytes() == (FIXTURES / "input.txt").read_bytes()


def main():
    cli = pathlib.Path(sys.argv[1]).resolve()
    old_cli = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory(prefix="halo-crypto-compat-") as directory:
        tmp = pathlib.Path(directory)
        unpack(cli, FIXTURES / "encrypted.halo", tmp / "old-encrypted", True)
        unpack(cli, FIXTURES / "signed.halo", tmp / "old-signed", False)
        encrypted = tmp / "new-encrypted.halo"
        unsigned = tmp / "unsigned.halo"
        signed = tmp / "new-signed.halo"
        signed_encrypted = tmp / "new-signed-encrypted.halo"
        run(cli, "pack", FIXTURES / "input.txt", encrypted, "--codec", "raw", "--password", PASSWORD)
        run(cli, "pack", FIXTURES / "input.txt", unsigned, "--codec", "raw")
        run(cli, "sign", unsigned, signed, "--private-key", FIXTURES / "private.pem")
        run(cli, "sign", encrypted, signed_encrypted, "--private-key", FIXTURES / "private.pem")
        unpack(cli, encrypted, tmp / "new-encrypted", True)
        unpack(cli, signed, tmp / "new-signed", False)
        unpack(cli, signed_encrypted, tmp / "new-signed-encrypted", True)
        if old_cli:
            # This historical CLI predates the compressed metadata trailer.
            # HALO's sign command emits a raw JSON trailer, while preserving
            # the new build's actual encrypted payload and derived-key fields.
            unpack(old_cli, signed_encrypted, tmp / "old-reader-new-encrypted", True)
            unpack(old_cli, signed, tmp / "old-reader-new-signed", False)
            print("old CLI accepted native encrypted and signed archives")
        print("native CLI accepted old encrypted and signed fixtures")


if __name__ == "__main__":
    main()
