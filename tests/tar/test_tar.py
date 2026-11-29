#!/usr/bin/env python3
"""Single-file context retention and CDC slice deduplication (stdlib tooling)."""
import io
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import tempfile

CLI = sys.argv[1]
LIMIT = 8 * 1024 * 1024
FLAGS = ('--no-index', '--no-context', '--parity', 'off', '--solid', '--codec', 'auto')


def run(*args):
    result = subprocess.run([CLI, *map(str, args)], capture_output=True, timeout=1200)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result


def cm_sizes(archive):
    data = archive.read_bytes()
    sizes = []
    start = 64
    while (start := data.find(b'HCM3', start)) >= 0:
        pos, value, shift = start + 4, 0, 0
        while pos < len(data) and shift < 64:
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << shift
            if byte < 128:
                sizes.append(value)
                break
            shift += 7
        start += 4
    return sizes


def roundtrip(root, name, data, *extra):
    source = root / name
    source.write_bytes(data)
    archive = root / (name + '.halo')
    run('pack', source, archive, *FLAGS, *extra)
    out = root / (name + '-out')
    run('unpack', archive, out)
    subprocess.run(['diff', '-r', str(source), str(out / name)], check=True)
    run('verify', archive)
    assert run('cat', archive, name).stdout == data
    return archive


with tempfile.TemporaryDirectory(prefix='halo-tar-test-') as temporary:
    root = Path(temporary)
    rng = random.Random(20261020)
    lines = [f'int symbol_{rng.getrandbits(48):012x}(int x) {{ return x + {i}; }}\n'.encode()
             for i in range(20000)]
    base = b''.join(lines)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for index in range(8):
            content = base[:120000] + f'// member {index}\n'.encode()
            info = tarfile.TarInfo(f'module-{index}.cpp')
            info.size, info.mode = len(content), 0o644
            tar.addfile(info, io.BytesIO(content))
    data = buffer.getvalue()
    archive = roundtrip(root, 'sources.tar', data)
    # The file's tar headers and members must share one predictor history.
    assert cm_sizes(archive) == [len(data)], cm_sizes(archive)

    # A non-repeating >8 MiB stream must retain long contexts, bounded per group.
    unique = b''.join(f'{index:02d} '.encode() + line for index in range(8) for line in lines)
    assert len(unique) > LIMIT
    archive = roundtrip(root, 'revisions.bin', unique)
    sizes = cm_sizes(archive)
    assert len(sizes) >= 2 and 7 * 1024 * 1024 < max(sizes) <= LIMIT, sizes

    # Repeated ranges interrupted by edits retain CDC identities; the repeated
    # bytes must not be encoded four times inside independently reset groups.
    block = (base * ((5_000_000 + len(base) - 1) // len(base)))[:5_000_000]
    repeated = bytearray(block * 4)
    for offset in (5_012_345, 10_054_321, 15_001_023):
        repeated[offset] ^= 1
    archive = roundtrip(root, 'repeated20.bin', repeated)
    sizes = cm_sizes(archive)
    assert sizes and max(sizes) <= LIMIT, sizes
    assert sum(sizes) < len(repeated) // 2, sizes

    # Opaque binary and boundary-sized inputs stay byte-exact, including data
    # with no useful text contexts. The random stream remains small for CI.
    for index, length in enumerate((0, 1023, 256 * 1024 - 1, 256 * 1024 + 1)):
        roundtrip(root, f'opaque-{index}.bin', rng.randbytes(length))
    print('tar context and CDC slice integration PASS')
