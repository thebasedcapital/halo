#!/usr/bin/env python3
"""Test-only cryptography differential runner; HALO has no Python dependency.

Build crypto_probe.cpp as a shared library, then pass its path. Each family
runs --cases independent deterministic random cases (default: 100,000 each).
"""
import argparse
import ctypes
import random
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--cases", type=int, default=100000)
    parser.add_argument("--family", choices=("aes", "ed", "both"), default="both")
    args = parser.parse_args()
    lib = ctypes.CDLL(args.library)
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.probe_gcm.argtypes = [ptr, ptr, ptr, size, ptr, size, ptr]
    lib.probe_gcm_reject.argtypes = [ptr, ptr, ptr, size, ptr, size]
    lib.probe_ed.argtypes = [ptr, ptr, size, ptr, ptr]
    lib.probe_ed_verify.argtypes = [ptr, ptr, size, ptr]
    for name in ("probe_gcm", "probe_gcm_reject", "probe_ed", "probe_ed_verify"):
        getattr(lib, name).restype = ctypes.c_int
    rng = random.Random(0x48414C4F43525950)
    edge_lengths = (0, 1, 15, 16, 17, 31, 32, 55, 56, 63, 64, 65, 127, 128, 129, 255, 256, 1023, 4096)
    for family in ("aes", "ed"):
        if args.family not in (family, "both"):
            continue
        start = time.monotonic()
        for case in range(args.cases):
            n = edge_lengths[case % len(edge_lengths)] if case % 64 == 0 else rng.randrange(257)
            message = rng.randbytes(n)
            key = rng.randbytes(32)
            if family == "aes":
                nonce, aad = rng.randbytes(12), rng.randbytes(rng.randrange(81))
                output = ctypes.create_string_buffer(n + 16)
                assert lib.probe_gcm(key, nonce, aad, len(aad), message, n, output) == 0, (family, case, "roundtrip")
                reference = AESGCM(key)
                assert output.raw == reference.encrypt(nonce, message, aad), (family, case, "encrypt")
                assert reference.decrypt(nonce, output.raw, aad) == message, (family, case, "decrypt")
                altered = bytearray(output.raw)
                altered[rng.randrange(len(altered))] ^= 1 << rng.randrange(8)
                assert lib.probe_gcm_reject(key, nonce, aad, len(aad), bytes(altered), len(altered)) == 0, (family, case, "forgery")
            else:
                pub, signature = ctypes.create_string_buffer(32), ctypes.create_string_buffer(64)
                assert lib.probe_ed(key, message, n, pub, signature) == 0, (family, case, "roundtrip")
                reference = Ed25519PrivateKey.from_private_bytes(key)
                reference_pub = reference.public_key()
                expected_pub = reference_pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
                assert pub.raw == expected_pub, (family, case, "public key")
                assert signature.raw == reference.sign(message), (family, case, "sign")
                reference_pub.verify(signature.raw, message)
                altered = bytearray(signature.raw)
                altered[rng.randrange(64)] ^= 1 << rng.randrange(8)
                assert lib.probe_ed_verify(pub.raw, message, n, bytes(altered)) == 0, (family, case, "forgery")
                try:
                    reference_pub.verify(bytes(altered), message)
                except InvalidSignature:
                    pass
                else:
                    raise AssertionError((family, case, "reference accepted forgery"))
        print(f"{family}: {args.cases} differential cases passed; seconds={time.monotonic()-start:.3f}", flush=True)


if __name__ == "__main__":
    main()
