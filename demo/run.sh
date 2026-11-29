#!/usr/bin/env bash
set -euo pipefail
# Future-agent note: run the native HALO demo backend from the repo root. The
# API contract is POST /api/compare multipart/form-data with one or more `files`
# fields; native/demo_compare.cpp is the compression brain.
cd "$(dirname "$0")/.."

# demo_compare shells out to halo_archive_cli for real, verified .halo sizes;
# without it the demo falls back to an unverified approximation.
if [[ ! -x build/cmake-native/demo_server || ! -x build/cmake-native/halo_archive_cli ]]; then
  cmake -S . -B build/cmake-native
  cmake --build build/cmake-native --target demo_server halo_archive_cli -j"$(nproc)"
fi

exec build/cmake-native/demo_server
