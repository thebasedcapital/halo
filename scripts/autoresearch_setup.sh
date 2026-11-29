#!/usr/bin/env bash
# Install no system packages; HALO builds entirely from repository sources.
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --neural ) ]]; then
    echo "usage: bash scripts/autoresearch_setup.sh [--neural]" >&2
    exit 2
fi
cmake -S . -B build/autoresearch-native \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build/autoresearch-native -j 4 --target \
    halo_archive_cli halo_container_cli halo_sync_cli halo_cli halo_bench_search \
    halo_container_malformed_smoke halo_container_mutation_fuzz \
    halo_hdet1_int_smoke halo_png_structure_probe
if [[ "${1:-}" == --neural ]]; then
    model=build/autoresearch-models/SmolLM2-135M-Instruct-Q8_0.gguf
    model_sha=5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83
    if [[ ! -f "$model" ]]; then
        mkdir -p -- "$(dirname -- "$model")"
        curl --fail --location --output "$model.tmp" \
            https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
        printf '%s  %s\n' "$model_sha" "$model.tmp" | sha256sum --check --status
        mv -- "$model.tmp" "$model"
    fi
    printf '%s  %s\n' "$model_sha" "$model" | sha256sum --check
    cmake --build build/autoresearch-native -j 4 --target halo_det_roundtrip halo_det_golden hdet1_bench
fi
