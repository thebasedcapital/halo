#!/usr/bin/env bash
# Runs every halo_fuzz target for a bounded time. Usage:
#   fuzz/run.sh [BUILD_DIR] [SECONDS_PER_TARGET] [TARGET...]
# Build first: CXX=clang++ cmake -S . -B BUILD_DIR -DHALO_FUZZ=ON -DHALO_OPT_FLAGS=-O1 \
#              && cmake --build BUILD_DIR --target halo_fuzz halo_fuzz_seeds
set -euo pipefail
build=${1:-build/fuzz}
seconds=${2:-300}
shift $(( $# >= 2 ? 2 : $# )) || true
targets=("$@")
if [[ ${#targets[@]} -eq 0 ]]; then
  targets=(cm cm-primed cm2 cm3 cm3-prior zstd lzma inflate replay zlib container container-hct1 png vm json mcp)
fi
work=${HALO_FUZZ_WORK:-/tmp/halo-fuzz-work}
corpus=$work/corpus
findings=$work/findings
mkdir -p "$corpus" "$findings"
[[ -d $corpus/cm ]] || ASAN_OPTIONS=detect_leaks=0 "$build/halo_fuzz_seeds" "$corpus"

for target in "${targets[@]}"; do
  mkdir -p "$corpus/$target" "$findings/$target"
  timeout=20
  # The built-in prior trains once per process (~13 s natively, slower under ASan).
  [[ $target == cm3-prior ]] && timeout=600
  echo "== $target (${seconds}s)"
  HALO_FUZZ_TARGET=$target ASAN_OPTIONS=detect_leaks=0:allocator_may_return_null=0 \
    "$build/halo_fuzz" "$corpus/$target" \
      -max_total_time="$seconds" -timeout="$timeout" \
      -rss_limit_mb=3072 -malloc_limit_mb=1024 -max_len=65536 \
      -artifact_prefix="$findings/$target/" -print_final_stats=1 \
      2>&1 | tail -n 14 || echo "!! $target stopped with a finding (see $findings/$target/)"
done
