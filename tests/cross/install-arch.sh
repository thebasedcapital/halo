#!/usr/bin/env bash
# Arch Linux host tooling only. No packages are linked into HALO.
set -euo pipefail
work=${1:-/tmp/halo-build-CrossArch}
sudo pacman -S --needed --noconfirm aarch64-linux-gnu-gcc qemu-user-static gcc-multilib
mkdir -p "$work/toolchains"
release=powerpc64-power8--musl--stable-2024.05-1
archive="$work/toolchains/$release.tar.xz"
url="https://toolchains.bootlin.com/downloads/releases/toolchains/powerpc64-power8/tarballs/$release.tar.xz"
curl -fL --retry 2 -o "$archive" "$url"
printf '%s  %s\n' d5f928ed99dd4f7dae5c4b3d47c0f463a990b7744866d89ba82e08a7ee9f9a8a "$archive" | sha256sum -c -
tar -xJf "$archive" -C "$work/toolchains"
printf '\nPowerPC64 compiler: %s/toolchains/%s/bin/powerpc64-linux-g++\n' "$work" "$release"
