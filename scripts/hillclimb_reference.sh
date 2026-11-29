#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")/.."
revision=aa60a119ab2bac6201f74c198d2ea7ea8684aae6
source_dir=build/hillclimb-reference/aa60a11/source
build_dir=build/hillclimb-reference/aa60a11/build
mkdir -p -- "$source_dir" build/hillclimb-baseline
# Materialize a detached source snapshot; never check out or reset the worktree.
git archive --format=tar "$revision" | tar -xf - -C "$source_dir"
cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release -DHALO_BUILD_LLAMA_TOOLS=OFF \
    "-DCMAKE_CXX_FLAGS=-I$PWD/build/autoresearch-deps/include"
cmake --build "$build_dir" -j 4 --target halo_archive_cli halo_container_cli halo_sync_cli
for binary in halo_archive_cli halo_container_cli halo_sync_cli; do
    if [[ -f "build/hillclimb-baseline/$binary" && ! -e "build/hillclimb-baseline/initial/$binary" ]]; then
        install -D -m 755 "build/hillclimb-baseline/$binary" "build/hillclimb-baseline/initial/$binary"
    fi
    install -m 755 "$build_dir/$binary" "build/hillclimb-baseline/$binary"
done
printf '%s\n' "$revision" | tee build/hillclimb-baseline/source-revision.txt
sha256sum build/hillclimb-baseline/halo_archive_cli \
    build/hillclimb-baseline/halo_container_cli build/hillclimb-baseline/halo_sync_cli
