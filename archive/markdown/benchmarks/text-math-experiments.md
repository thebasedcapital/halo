# HALO Text Math Experiments

Date: 2026-07-06

```text
[██████████] best structural signal: canonical JSONL column transform
JSONL raw:          733,234 B
best installed classical (tar.bz2 -9): 29,250 B
jsonl-column+xz:    5,624 B
win over best classical: 5.20x smaller
verify:             byte-exact JSONL reconstruction OK
```

Installed baseline tools: `zip`, `gzip`, `bzip2`, `zstd`, `xz`, `7z`, `rar`, `unrar`.

## Existing Neural Text Evidence

| corpus | raw | Qwen llm-ac | ratio | source |
|---|---:|---:|---:|---|
| `v1.md` | 14,013 B | 1,025 B | 13.67x | `benchmarks/model-sweep.md` |
| `native/halo_archive_cli.cpp` | native C++ archive implementation | measured by `halo_cli bench-text-math` |

Verdict: text/code/Markdown remains HALO's strongest neural lane. The work below is for exact structural codecs that complement llm-ac, especially when data is tabular or repeated.

## Repo Text Subset

Corpus: `repo-text-subset` (6 files, 114,719 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| compact-frame+xz | 25,984 | 4.41x | OK | original bytes |
| 7z -mx=9 solid | 26,188 | 4.38x | OK | original bytes |
| tar.xz -9e | 26,280 | 4.37x | OK | original bytes |
| tar.bz2 -9 | 26,323 | 4.36x | OK | original bytes |
| tar.zstd -19 | 26,950 | 4.26x | OK | original bytes |
| tar.gz -9 | 28,913 | 3.97x | OK | original bytes |
| rar -m5 | 30,649 | 3.74x | OK | original bytes |
| zip -9 | 30,908 | 3.71x | OK | original bytes |
| line-dict+xz | 30,912 | 3.71x | OK | original bytes |
| line-dict+zlib | 36,480 | 3.14x | OK | original bytes |
| raw files | 114,719 | 1.00x | OK | original bytes |

Verdict: exact line dictionaries lose to compact solid framing on this mixed corpus. Do not productize line dictionaries as the default.

## Versioned Markdown

Corpus: `versioned-markdown` (50 files, 702,950 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| compact-frame+xz | 3,080 | 228.23x | OK | original bytes |
| line-dict+xz | 3,252 | 216.16x | OK | original bytes |
| tar.zstd -19 | 3,397 | 206.93x | OK | original bytes |
| tar.xz -9e | 3,424 | 205.30x | OK | original bytes |
| 7z -mx=9 solid | 3,450 | 203.75x | OK | original bytes |
| line-dict+zlib | 3,929 | 178.91x | OK | original bytes |
| tar.bz2 -9 | 5,934 | 118.46x | OK | original bytes |
| tar.gz -9 | 8,811 | 79.78x | OK | original bytes |
| rar -m5 | 133,821 | 5.25x | OK | original bytes |
| zip -9 | 136,899 | 5.13x | OK | original bytes |
| raw files | 702,950 | 1.00x | OK | original bytes |

Verdict: repeated Markdown versions compress extremely well even with simple exact framing. Best observed method is `compact-frame+xz` at 3,080 B vs best installed classical `tar.zstd -19` at 3,397 B.

## Canonical JSONL Column Transform

Corpus: `jsonl-canonical` (1 file, 733,234 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| jsonl-column+xz | 5,624 | 130.38x | OK | original bytes |
| tar.bz2 -9 | 29,250 | 25.07x | OK | original bytes |
| jsonl-column+zlib | 29,449 | 24.90x | OK | original bytes |
| compact-frame+xz | 38,324 | 19.13x | OK | original bytes |
| tar.xz -9e | 38,392 | 19.10x | OK | original bytes |
| tar.zstd -19 | 45,140 | 16.24x | OK | original bytes |
| 7z -mx=9 solid | 46,501 | 15.77x | OK | original bytes |
| rar -m5 | 51,177 | 14.33x | OK | original bytes |
| zip -9 | 58,151 | 12.61x | OK | original bytes |
| tar.gz -9 | 58,229 | 12.59x | OK | original bytes |
| raw JSONL | 733,234 | 1.00x | OK | original bytes |

Verdict: this is the strongest non-LLM structural route in this run. It is exact only for canonical JSONL where parse + canonical dump reproduces the original bytes.

## Canonical CSV Column Transform

Corpus: `csv-canonical` (1 file, 399,352 B raw).

| method | bytes | ratio | verify | scope |
|---|---:|---:|:---:|---|
| csv-column+xz | 12,060 | 33.11x | OK | original bytes |
| tar.bz2 -9 | 32,963 | 12.12x | OK | original bytes |
| csv-column+zlib | 42,148 | 9.47x | OK | original bytes |
| 7z -mx=9 solid | 42,687 | 9.36x | OK | original bytes |
| compact-frame+xz | 42,860 | 9.32x | OK | original bytes |
| tar.xz -9e | 43,496 | 9.18x | OK | original bytes |
| tar.zstd -19 | 51,674 | 7.73x | OK | original bytes |
| rar -m5 | 57,038 | 7.00x | OK | original bytes |
| zip -9 | 60,840 | 6.56x | OK | original bytes |
| tar.gz -9 | 60,953 | 6.55x | OK | original bytes |
| raw CSV | 399,352 | 1.00x | OK | original bytes |

Verdict: CSV columnar exact coding also beats the best installed classical baseline on generated records: 12,060 B vs `tar.bz2 -9` at 32,963 B.

## Go-Forward Choice

```text
[██████████] keep llm-ac/Qwen/native GGUF as the text/code/Markdown size-first path
[██████████] add canonical JSONL column codec prototype
[████████░░] add canonical CSV column codec prototype
[██████░░░░] keep compact solid framing for repeated text trees
[██░░░░░░░░] avoid line dictionary default; it lost on mixed repo text
```
