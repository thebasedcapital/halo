# Pinned benchmark corpora

These corpora are the only valid inputs for claims that cite the HDD1/HSY1 benchmark contract. No pin, no claim: if a result is not tied to a corpus entry and canonical tarball SHA-256 in `PINNED.json`, it is a smoke test only.

## Regenerate

Use the recorded command for the corpus in `PINNED.json`. The generator writes the tree and prints the canonical tarball SHA-256 using:

```bash
tar --sort=name --mtime=@0 --owner=0 --group=0 -C <parent> -cf - <tree> | sha256sum
```

Examples:

```bash
python3 benchmarks/corpora/gen/generate_corpus.py b3_halo_versions_small build/corpora-pin/b3_halo_versions_small-run1 --overwrite
python3 benchmarks/corpora/gen/generate_corpus.py b4_docs_json_corpus build/corpora-pin/b4_docs_json_corpus-run1 --overwrite
python3 benchmarks/corpora/gen/generate_corpus.py b2_three_file_slice build/corpora-pin/b2_three_file_slice-run1 --overwrite
```

Run a generator twice before publishing numbers and require the two printed SHA-256 values to match the `generator_verification` entry in `PINNED.json`. `enwik8_100k` is a fixed file already present under `benchmarks/`; its file SHA-256 and canonical tarball SHA-256 are recorded there.

## Baselines

`PINNED.json` records the exact commands and measured byte counts for `tar.xz -9`, `tar.xz -9e`, and `tar.zstd -19`. Re-measure baselines only from a regenerated tree whose canonical SHA-256 matches the pin.
