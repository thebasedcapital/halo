#!/usr/bin/env python3
"""Compact seekable indexes, legacy compatibility, ranged I/O and bad extents.

legacy-hidx2.halo was packed with committed c26a9e5 using native deflate and
--index --no-context --parity off --index-budget-floor 4096. Its two text files
are covered by the expected query scores below; a deterministic binary file
keeps the post-pass index above its minimum useful payload budget.
No external codec/library is needed by HALO.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

archive_cli, container_cli = map(str, sys.argv[1:3])
fixture = Path(__file__).with_name('legacy-hidx2.halo')


def call(cli, *args, ok=True):
    proc = subprocess.run([cli, *map(str, args)], capture_output=True, timeout=120)
    if ok:
        assert proc.returncode == 0, proc.stderr.decode(errors='replace')
    else:
        assert proc.returncode != 0, 'malformed archive was accepted'
    return proc


def query(path, term, *args):
    return json.loads(call(container_cli, 'query', path, term, *args).stdout)


def metadata(path):
    return json.loads(call(container_cli, 'metadata', path).stdout)


def replace_section(path, meta, name, payload, target):
    """Write a metadata-consistent archive; only the target section is replaced."""
    data = path.read_bytes()
    old = meta['layout']['sections'][name]
    prefix = data[:meta['_metadata_offset']]
    offset = len(prefix)
    section = dict(old, offset=offset, stored_size=len(payload), payload_sha256=hashlib.sha256(payload).hexdigest())
    meta = json.loads(json.dumps(meta))
    meta.pop('_metadata_offset', None)
    meta['layout']['sections'][name] = section
    if name == 'manifest':
        meta['manifest']['files_section'] = section
    elif name == 'postings':
        meta['trailing_index']['postings_section'] = section
    elif name == 'hrr':
        meta['trailing_index']['hrr_section'] = section
    raw = json.dumps(meta, separators=(',', ':')).encode()
    target.write_bytes(prefix + payload + raw + struct.pack('>Q', len(raw)) + b'HALOFOOT')


old = query(fixture, 'zephyrine', '--no-hrr')
assert [(x['path'], x['score']) for x in old['results']] == [('alpha.txt', 2), ('beta.txt', 1)]
assert json.loads(call(archive_cli, 'verify', fixture).stdout)['ok'] is True
assert query(fixture, 'zephyrine')['hrr_results']

with tempfile.TemporaryDirectory(prefix='halo-index-test-') as tmp:
    tmp = Path(tmp)
    # The committed fixture has one HIDX2 block. Reframe that same frozen
    # posting payload as legacy HIDX1, retaining the exact old query result.
    legacy_meta = metadata(fixture)
    legacy_data = fixture.read_bytes()
    legacy_section = legacy_meta['layout']['sections']['postings']
    legacy_raw = legacy_data[legacy_section['offset']:legacy_section['offset']+legacy_section['stored_size']]
    docs, terms, blocks, index_size = struct.unpack('>IIII', legacy_raw[8:24])
    assert blocks == 1

    def varint(value):
        out = bytearray()
        while value >= 128:
            out.append((value & 127) | 128)
            value >>= 7
        out.append(value)
        return out

    term_size = legacy_raw[24]  # Fixture's first term has a one-byte length.
    first_term = legacy_raw[25:25+term_size]
    block = zlib.decompress(legacy_raw[24+index_size:])
    index = varint(len(first_term)) + first_term + b'\0' + varint(len(block))
    hidx1 = b'HALOIDX1' + struct.pack('>IIII', docs, terms, 1, len(index)) + index + block
    legacy1 = tmp / 'legacy1.halo'
    replace_section(fixture, legacy_meta, 'postings', hidx1, legacy1)
    assert query(legacy1, 'zephyrine', '--no-hrr')['results'] == old['results']
    legacy_hrr = legacy_meta['layout']['sections']['hrr']
    hrr1 = b'HALOHRR1' + legacy_data[legacy_hrr['offset']+8:legacy_hrr['offset']+legacy_hrr['stored_size']]
    legacy_semantic = tmp / 'legacy-hrr1.halo'
    replace_section(fixture, legacy_meta, 'hrr', hrr1, legacy_semantic)
    assert query(legacy_semantic, 'zephyrine')['hrr_results'] == query(fixture, 'zephyrine')['hrr_results']
    legacy3 = Path(__file__).with_name('legacy-hidx3.halo')
    assert query(legacy3, 'zephyrine', '--no-hrr')['results'] == old['results']
    assert json.loads(call(archive_cli, 'verify', legacy3).stdout)['ok'] is True
    src = tmp / 'src'
    src.mkdir()
    # Multiple dictionary blocks; opting into file hashes also produces multiple
    # manifest blocks. Selective lookups never consult compressed payload bytes.
    def filename(i):
        return f'file-{i:04d}-{hashlib.sha256(str(i).encode()).hexdigest()}.txt'
    for i in range(320):
        text = f'uniqueword{i:04d} alpha_identifier seekable zephyrine\n' * (1 + i % 3)
        text += ' '.join(f'segment{i:04d}word{j:02d}' for j in range(16)) + '\n'
        (src / filename(i)).write_text(text)
    archive = tmp / 'new.halo'
    call(archive_cli, 'pack', src, archive, '--index', '--no-context', '--parity', 'off', '--codec', 'deflate', '--index-budget-floor', '1048576')
    meta = metadata(archive)
    sections = meta['layout']['sections']
    data = archive.read_bytes()
    m = sections['manifest']
    p = sections['postings']
    assert m['codec'] == 'halo-manifest4'
    assert data[m['offset']:m['offset']+8] == b'HALOMAN4'
    assert data[p['offset']:p['offset']+8] == b'HALOIDX4'
    for i in (0, 63, 64, 127, 128, 159, 319):
        result = query(archive, f'uniqueword{i:04d}', '--no-hrr')
        assert [x['path'] for x in result['results']] == [filename(i)]
        assert result['results'][0]['sha256'] is None
        assert result['bytes_consulted']['manifest'] <= m['stored_size'] + 16
        assert result['bytes_consulted']['postings_index'] < p['stored_size']
        receipt = result['bytes_consulted']
        assert receipt['total'] == sum(receipt[x] for x in ('manifest', 'postings_index', 'hrr_index', 'trailing_metadata_and_footer'))
    assert query(archive, 'notpresent', '--no-hrr')['results'] == []
    listing = json.loads(call(container_cli, 'list', archive).stdout)
    assert listing['totals']['files'] == 320
    verified = json.loads(call(archive_cli, 'verify', archive).stdout)
    assert verified['ok'] is True and verified['logical_root_ok'] is True and verified['files'] == 320
    assert len(query(archive, 'zephyrine')['hrr_results']) == 10
    out = tmp / 'unpacked'
    call(archive_cli, 'unpack', archive, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {p.name: p.read_bytes() for p in src.iterdir()}
    # Reindexing goes through the same MAN4 writer and leaves lexical scores.
    reindexed = tmp / 'reindexed.halo'
    call(archive_cli, 'index', fixture, reindexed)
    assert [(x['path'], x['score']) for x in query(reindexed, 'zephyrine', '--no-hrr')['results']] == [('alpha.txt', 2), ('beta.txt', 1)]
    # A MAN4 row range may never overflow the declared document count.
    broken = bytearray(data[m['offset']:m['offset']+m['stored_size']])
    broken[16:20] = struct.pack('>I', 0xffffffff)
    bad = tmp / 'bad-manifest.halo'
    replace_section(archive, meta, 'manifest', broken, bad)
    call(container_cli, 'query', bad, 'uniqueword0000', '--no-hrr', ok=False)
    # Prefix reuse, out-of-range doc ids, zero counts, and repeated doc ids.
    for raw in (b'\x01\x01a\x01\x00\x01',
                b'\x00\x01a\x01' + varint(320) + b'\x01',
                b'\x00\x01a\x01\x00\x00',
                b'\x00\x01a\x02\x00\x01\x00\x01'):
        compressed = zlib.compress(raw)
        block_index = b'\x01a\x00' + varint(len(compressed))
        broken = b'HALOIDX3' + struct.pack('>IIII', 320, 1, 1, len(block_index)) + block_index + compressed
        replace_section(archive, meta, 'postings', broken, bad)
        call(container_cli, 'query', bad, 'alpha', '--no-hrr', ok=False)
    # File/chunk counts are bounded by actual section bytes before allocation.
    hrr = sections['hrr']
    broken = bytearray(data[hrr['offset']:hrr['offset']+hrr['stored_size']])
    broken[12:16] = struct.pack('>I', 0xffffffff)
    replace_section(archive, meta, 'hrr', broken, bad)
    call(container_cli, 'query', bad, 'zephyrine', ok=False)
    # File hashes are genuinely optional; opting in restores actual digests.
    hashed = tmp / 'hashed.halo'
    call(archive_cli, 'pack', src, hashed, '--index', '--no-context', '--parity', 'off',
         '--codec', 'deflate', '--index-budget-floor', '1048576', '--file-hashes')
    hit = query(hashed, 'uniqueword0000', '--no-hrr')['results'][0]
    hashed_meta = metadata(hashed)
    ranged = query(hashed, 'uniqueword0000', '--no-hrr')
    assert ranged['bytes_consulted']['manifest'] < hashed_meta['layout']['sections']['manifest']['stored_size']
    assert hit['sha256'] == hashlib.sha256((src / hit['path']).read_bytes()).hexdigest()
    assert json.loads(call(archive_cli, 'verify', hashed).stdout)['logical_root_ok'] is True
    # Full verification still rejects a corrupted logical root without stored
    # file hashes, and independently rejects altered compressed payload bytes.
    changed = json.loads(json.dumps(meta))
    changed['integrity']['logical_root'] = '0' * 64
    replace_section(archive, changed, 'manifest', data[m['offset']:m['offset']+m['stored_size']], bad)
    report = json.loads(subprocess.run([archive_cli, 'verify', str(bad)], capture_output=True, timeout=120).stdout)
    assert report['ok'] is False and 'logical_root mismatch' in report['errors']
    damaged = bytearray(data)
    first_chunk = next(iter(meta['chunks'].values()))
    damaged[first_chunk['offset']] ^= 1
    bad.write_bytes(damaged)
    report = json.loads(subprocess.run([archive_cli, 'verify', str(bad)], capture_output=True, timeout=120).stdout)
    assert report['ok'] is False
    # A tight default budget keeps recurring words and identifiers ahead of
    # single-occurrence, word-shaped noise rather than preferring short spelling.
    pruned_src = tmp / 'pruned-src'
    pruned_src.mkdir()
    useful = ('transmission', 'identifier_name', 'retrieval', 'zephyrine')
    for i in range(20):
        noise = [''.join(chr(97 + b % 26) for b in hashlib.sha256(f'{i}:{j}'.encode()).digest()[:10]) for j in range(100)]
        (pruned_src / f'doc-{i:02d}.txt').write_text((' '.join(useful) + '\n') * 32 + ' '.join(noise))
    pruned = tmp / 'pruned.halo'
    call(archive_cli, 'pack', pruned_src, pruned, '--index', '--no-solid',
         '--codec', 'deflate', '--no-context', '--parity', 'off')
    budget = metadata(pruned)['index_budget']
    assert budget['max_percent'] == 10 and budget['within_budget'] and budget['removed_terms'] > 0
    for term in useful:
        hits = query(pruned, term, '--no-hrr')['results']
        assert hits and all(hit['score'] == 32 and term in hit['matched_terms'] for hit in hits)
    capped_src = tmp / 'capped-src'
    capped_src.mkdir()
    for i in range(497):
        (capped_src / f'{i}.txt').write_text(f'uniquechunk{i} zephyrine\n')
    capped = call(archive_cli, 'pack', capped_src, tmp / 'capped.halo', '--index',
                  '--no-solid', '--codec', 'deflate', '--no-context', '--parity', 'off', ok=False)
    assert b'64 KiB section cap' in capped.stderr
print('ok: MAN4/HIDX4, legacy MAN1/MAN3/HIDX1/2/3, optional digests, full verify, ranged I/O and bounds')
