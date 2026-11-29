#!/usr/bin/env bash
# Reproduces the dual-use HDET1 demo end to end: one HLN6 pass -> lossless payload + HSEM1 index, then the
# honest 36-query evaluation against the existing HRR and HIDX4 indexes on the same 101 passages.
#
#   tools/hsem/run_demo.sh            (env: BUILD=/path/to/cmake/build  WORK=/path/to/scratch  MODEL=...gguf
#                                      CORPUS=...enwik8_100k  CPU_PLAIN=1 CPU_HSEM=2   pin the paired timing packs to cores
#                                      HDET1_THREADS=1   (1 = single-threaded, comparable CPU time)
#                                      HSEM_TAP=15       also run the exploratory tap-layer variant
#                                      CHECK_UNPACK=1    also decode the 100 KB HSEM archive (slow; tests/hsem covers a small corpus)
#                                      CHECK_CITATIONS=1 also resolve each citation via resources/read (decodes the file: slow)
#                                      REUSE=1           skip the two document-pass packs if plain.halo/hsem.halo exist in WORK)
# Needs: python3, the pinned GGUF, halo_archive_cli + halo_container_cli (cmake targets of the same names).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="${BUILD:-$ROOT/build}"
WORK="${WORK:-$ROOT/build/hsem-demo}"
MODEL="${MODEL:-${HDET1_MODEL:-$ROOT/build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf}}"
CLI="$BUILD/halo_archive_cli"; CCLI="$BUILD/halo_container_cli"
export HDET1_THREADS="${HDET1_THREADS:-1}"
pin() { if [ -n "${1:-}" ]; then echo "taskset -c $1"; fi; }
[ -x "$CLI" ] && [ -x "$CCLI" ] && [ -f "$MODEL" ] || { echo "need $CLI, $CCLI and $MODEL"; exit 2; }
mkdir -p "$WORK/src"; cd "$WORK"

echo "== 0. corpus and pre-registered queries"
CORPUS="${CORPUS:-}"
if [ -z "$CORPUS" ]; then
  for c in /home/dell/halo-bench/enwik8_100k "$ROOT/build/b10-neural/enwik8_100k" "$WORK/enwik8_100k"; do [ -f "$c" ] && CORPUS="$c" && break; done
fi
if [ -z "$CORPUS" ]; then
  echo "regenerating enwik8_100k from https://mattmahoney.net/dc/enwik8.zip"
  curl -fsSL -o enwik8.zip https://mattmahoney.net/dc/enwik8.zip && python3 - <<'PY'
import zipfile; open("enwik8_100k","wb").write(zipfile.ZipFile("enwik8.zip").read("enwik8")[:100000])
PY
  CORPUS="$WORK/enwik8_100k"
fi
python3 - "$CORPUS" "$ROOT" <<'PY'
import hashlib, json, sys
corpus, root = sys.argv[1:3]
spec = json.load(open(root + "/tools/hsem/queries.json"))
assert hashlib.sha256(open(corpus, "rb").read()).hexdigest() == spec["corpus_sha256"], "corpus sha256 differs from the pinned one"
reg = open(root + "/tests/hsem/queries.sha256").read().split()[0]
assert hashlib.sha256(open(root + "/tools/hsem/queries.json", "rb").read()).hexdigest() == reg, "queries.json changed since registration"
print("corpus sha256 ok; queries.json sha256", reg, "(36 queries, labels fixed before any run)")
PY
cp "$CORPUS" src/enwik8_100k

echo "== 1. baselines: HIDX4 and HRR over the same 101 passages stored as files"
python3 - "$ROOT" <<'PY'
import json, os, sys
spec = json.load(open(sys.argv[1] + "/tools/hsem/queries.json")); b = open("src/enwik8_100k", "rb").read()
os.makedirs("passages", exist_ok=True)
for i, (s, e) in enumerate(spec["passage_ranges"]): open(f"passages/p{i:03d}.txt", "wb").write(b[s:e])
open("queries.txt", "w").write("\n".join(q["text"] for q in spec["queries"]) + "\n")
PY
"$CLI" pack passages passages.halo --index --no-solid --no-context --parity off --index-budget-floor 100000000 | tail -1
mkdir -p hidx hrr
python3 - "$ROOT" "$CCLI" <<'PY'
import json, subprocess, sys
spec = json.load(open(sys.argv[1] + "/tools/hsem/queries.json"))
for q in spec["queries"]:
    for kind, extra in (("hidx", []), ("hrr", ["--hrr"])):
        out = subprocess.run([sys.argv[2], "search", "passages.halo", q["text"], "--limit", "101"] + extra, check=True, capture_output=True, text=True).stdout
        open(f"{kind}/{q['id']}.json", "w").write(out)
PY

echo "== 2. one document pass, with and without HSEM1 (paired, run concurrently so both see the same load)"
FLAGS=(--no-index --no-context --parity off --codec llm-ac-det --model "$MODEL")
if [ "${REUSE:-0}" = 1 ] && [ -s plain.halo ] && [ -s hsem.halo ]; then echo "REUSE=1: keeping existing plain.halo / hsem.halo (timings come from the earlier logs)"; else
( /usr/bin/time -f "plain: wall %e s  user %U s  sys %S s  max RSS %M KB" $(pin "${CPU_PLAIN:-}") "$CLI" pack src plain.halo "${FLAGS[@]}" > plain.log 2>&1 ) &
( /usr/bin/time -f "hsem:  wall %e s  user %U s  sys %S s  max RSS %M KB" $(pin "${CPU_HSEM:-}") "$CLI" pack src hsem.halo "${FLAGS[@]}" --hsem > hsem.log 2>&1 ) &
if [ -n "${HSEM_TAP:-}" ]; then
  ( /usr/bin/time -f "hsem tap $HSEM_TAP: wall %e s  user %U s  sys %S s  max RSS %M KB" $(pin "${CPU_TAP:-}") "$CLI" pack src "hsem_tap$HSEM_TAP.halo" "${FLAGS[@]}" --hsem --hsem-tap "$HSEM_TAP" > "hsem_tap$HSEM_TAP.log" 2>&1 ) &
fi
wait
fi
tail -n 1 plain.log; tail -n 1 hsem.log
python3 "$ROOT/tools/hsem/identity.py" plain.halo hsem.halo "$CCLI"
sha256sum plain.halo hsem.halo
if [ "${CHECK_UNPACK:-0}" = 1 ]; then  # HLN6 decode costs about as much as the encode (tens of minutes single-threaded)
  rm -rf out_hsem && "$CLI" unpack hsem.halo out_hsem >/dev/null && cmp out_hsem/enwik8_100k src/enwik8_100k && echo "unpack of the HSEM archive is byte-exact (decode never reads HSEM1)"
fi

echo "== 3. semantic queries (HDET1 query embedding + brute-force int8 cosine)"
/usr/bin/time -f "semantic: wall %e s  user %U s  max RSS %M KB (includes model load)" "$CLI" semantic hsem.halo --queries queries.txt --limit 101 > hsem_final.jsonl
HSEM_ARGS=(--hsem "HSEM1=hsem_final.jsonl")
if [ -n "${HSEM_TAP:-}" ] && [ -f "hsem_tap$HSEM_TAP.halo" ]; then
  "$CLI" semantic "hsem_tap$HSEM_TAP.halo" --queries queries.txt --limit 101 > "hsem_tap$HSEM_TAP.jsonl"
  HSEM_ARGS+=(--hsem "HSEM1-tap$HSEM_TAP(exploratory)=hsem_tap$HSEM_TAP.jsonl")
fi

echo "== 4. scoring"
python3 "$ROOT/tools/hsem/eval.py" --queries "$ROOT/tools/hsem/queries.json" "${HSEM_ARGS[@]}" --hidx hidx --hrr hrr --out results.json | tee results.txt

echo "== 5. MCP: semantic_search -> halo:/// citations with span_sha256 receipts (no file decoded)"
python3 "$ROOT/tools/hsem/mcp_demo.py" hsem.halo "workers laying down their tools to topple the existing order" --cli "$CLI" ${CHECK_CITATIONS:+--check-citations}
