#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/build"

cxx="${CXX:-g++}"
common_flags=(-std=c++20 -O3 -Wall -Wextra -Wpedantic)

"$cxx" "${common_flags[@]}" \
  "$ROOT/native/halo_gguf_weight_codec.cpp" \
  -lzstd \
  -o "$ROOT/build/halo_gguf_weight_codec"

"$cxx" "${common_flags[@]}" \
  "$ROOT/native/halo_safetensors_weight_codec.cpp" \
  -lzstd \
  -o "$ROOT/build/halo_safetensors_weight_codec"

"$cxx" "${common_flags[@]}" \
  -DHALO_WEIGHT_CODEC_LIBRARY \
  "$ROOT/native/halo_weight.cpp" \
  "$ROOT/native/halo_gguf_weight_codec.cpp" \
  "$ROOT/native/halo_safetensors_weight_codec.cpp" \
  -lzstd -lcrypto \
  -o "$ROOT/build/halo_weight"

"$cxx" "${common_flags[@]}" \
  "$ROOT/native/halo_weight_smoke_runner.cpp" \
  -o "$ROOT/build/halo_weight_smoke_runner"

echo "built $ROOT/build/halo_gguf_weight_codec"
echo "built $ROOT/build/halo_safetensors_weight_codec"
echo "built $ROOT/build/halo_weight"
echo "built $ROOT/build/halo_weight_smoke_runner"
