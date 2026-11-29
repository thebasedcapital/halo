#!/usr/bin/env python3
"""Run OpenSSL, HALO and hashlib back-to-back on one inherited CPU affinity.

Wrap this entire script in the shared measurement flock, not individual tools.
OpenSSL is test tooling only. Rates printed by HALO are decimal MB/s.
"""
import argparse
import hashlib
import os
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe")
    parser.add_argument("--core", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.core})
    print(f"benchmark CPU={args.core}; same process affinity inherited by all tools", flush=True)
    subprocess.run(["openssl", "version"], check=True)
    # Match HALO/hashlib wall-clock timing rather than OpenSSL's CPU-time default.
    subprocess.run(["openssl", "speed", "-elapsed", "-bytes", "16384", "-seconds", "3", "sha256"], check=True)
    subprocess.run([args.probe, "--bench"], check=True)
    start = time.perf_counter()
    for _ in range(5):
        key = hashlib.pbkdf2_hmac("sha256", b"password", b"salt", 200000, 32)
    print(f"hashlib PBKDF2_200000_ms {(time.perf_counter()-start)*1000/5:.3f} key {key.hex()}", flush=True)


if __name__ == "__main__":
    main()
