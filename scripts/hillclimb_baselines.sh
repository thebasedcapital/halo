#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")/.."
bash scripts/hillclimb_reference.sh
# Official Linux x64 release, digest published by ip7z/7zip release 26.04.
# Keep the executable and its license in the project build tree, not system PATH.
version=26.04
folder="build/autoresearch-tools/7zip-$version"
archive="build/autoresearch-tools/7z2604-linux-x64.tar.xz"
mkdir -p -- "$folder" build/autoresearch-tools/bin
if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 3 \
        https://github.com/ip7z/7zip/releases/download/26.04/7z2604-linux-x64.tar.xz \
        --output "$archive"
fi
printf '%s  %s\n' fc0327ba27e89bd086cf426dff17d77de582953cdbbc10a6576540a06853ffcd "$archive" | sha256sum --check
tar -xJf "$archive" -C "$folder" --no-same-owner
ln -sfn "../7zip-$version/7zz" build/autoresearch-tools/bin/7zz
build/autoresearch-tools/bin/7zz i
