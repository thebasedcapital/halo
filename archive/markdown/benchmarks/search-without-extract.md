# Search Without Extraction Demo

Existing CLI command: `build/cmake-native/halo_cli search ARCHIVE QUERY --limit N`.

Corpus: `benchmarks/corpora/search-demo` (395 raw bytes, 4 files).
Archive: `benchmarks/search-demo.halo` (11968 bytes).
Pack wall time: 0.7184s.

Implementation note: `search_archive()` reads archive metadata/trailing token index via `read_metadata()` and does not decode chunk payloads; extraction baseline unpacks all files first.

| query | halo search seconds | top result | matched terms | extract+scan baseline seconds |
|---|---:|---|---|---:|
| `checkpoint recovery` | 0.0715 | `docs/checkpoint.md` | ['checkpoint', 'recovery'] | 0.1998 |
| `AES GCM` | 0.0763 | `README.md` | ['aes', 'gcm'] | 0.1994 |
| `model hash mismatch` | 0.0715 | `src/model.cpp` | ['model', 'hash', 'mismatch'] | 0.1992 |

## Raw search outputs

### `checkpoint recovery`
```json
[
  {
    "matched_terms": [
      "checkpoint",
      "recovery"
    ],
    "path": "docs/checkpoint.md",
    "score": 3,
    "sha256": "a9bc9d0e4ce875808b827fa863a10c7ecc878ebdc9fdcfbe5278e2d7469b13d0",
    "size": 111
  },
  {
    "matched_terms": [
      "checkpoint",
      "recovery"
    ],
    "path": "README.md",
    "score": 2,
    "sha256": "44025fe810d56a1d593c4ba4cccf9ed03177694333603a0cc9a0e4ed428e0a85",
    "size": 103
  }
]
```
### `AES GCM`
```json
[
  {
    "matched_terms": [
      "aes",
      "gcm"
    ],
    "path": "README.md",
    "score": 2,
    "sha256": "44025fe810d56a1d593c4ba4cccf9ed03177694333603a0cc9a0e4ed428e0a85",
    "size": 103
  },
  {
    "matched_terms": [
      "aes",
      "gcm"
    ],
    "path": "docs/crypto.md",
    "score": 2,
    "sha256": "7493e5a5ff41fbeaa94f0b8aa1245967d0696b943fbda673ca2c63ee9b2c5df2",
    "size": 86
  }
]
```
### `model hash mismatch`
```json
[
  {
    "matched_terms": [
      "model",
      "hash",
      "mismatch"
    ],
    "path": "src/model.cpp",
    "score": 4,
    "sha256": "9ad86eeb153f0dc7b697ad2eaf3c8deb2f1937453938aa40043f5ef025615a40",
    "size": 95
  },
  {
    "matched_terms": [
      "model",
      "hash",
      "mismatch"
    ],
    "path": "README.md",
    "score": 3,
    "sha256": "44025fe810d56a1d593c4ba4cccf9ed03177694333603a0cc9a0e4ed428e0a85",
    "size": 103
  }
]
```
