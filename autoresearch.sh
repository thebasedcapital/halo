#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"
unset XZ_OPT XZ_DEFAULTS ZSTD_CLEVEL ZSTD_NBTHREADS
export LC_ALL=C TZ=UTC OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HALO_AUTORESEARCH_BUILD="${HALO_AUTORESEARCH_BUILD:-$PWD/build/autoresearch-native}"
cmake -S . -B "$HALO_AUTORESEARCH_BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$HALO_AUTORESEARCH_BUILD" -j 3 --target \
    halo_archive_cli halo_container_cli halo_sync_cli \
    halo_container_malformed_smoke halo_container_mutation_fuzz \
    halo_hdet1_int_smoke
exec python3 scripts/autoresearch_bench.py
