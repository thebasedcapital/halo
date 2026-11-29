#!/usr/bin/env bash
# HALO one-line installer.
#   curl -fsSL https://raw.githubusercontent.com/thebasedcapital/halo/main/install.sh | bash
#
# Builds the native engine from source and puts `halo` (and `halo-container`)
# on your PATH. HALO has no third-party library dependencies: it needs only a
# C++20 compiler, CMake and git. Linux & macOS; no model or GPU required.
#   HALO_REPO=<git-url>  HALO_SRC=<checkout-dir>  PREFIX=<install-prefix>
set -euo pipefail

HALO_REPO="${HALO_REPO:-https://github.com/thebasedcapital/halo.git}"
HALO_SRC="${HALO_SRC:-$HOME/.local/share/halo/src}"
PREFIX="${PREFIX:-$HOME/.local}"
BIN="$PREFIX/bin"

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

OS="$(uname -s)"
case "$OS" in
  Linux|Darwin) ;;
  *) die "unsupported OS '$OS' (Linux and macOS are supported)." ;;
esac

SUDO=""
[ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"

say "Checking the toolchain (C++20 compiler, CMake, git)"
if ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v c++ >/dev/null 2>&1; then
  if   [ "$OS" = "Darwin" ] && command -v brew >/dev/null 2>&1; then brew install cmake git
  elif command -v apt-get >/dev/null 2>&1; then $SUDO apt-get update -y && $SUDO apt-get install -y build-essential cmake git
  elif command -v dnf     >/dev/null 2>&1; then $SUDO dnf install -y gcc-c++ cmake git
  elif command -v pacman  >/dev/null 2>&1; then $SUDO pacman -Sy --needed --noconfirm base-devel cmake git
  else die "install a C++20 compiler (Xcode CLT on macOS), cmake and git, then rerun."
  fi
fi

say "Fetching source into $HALO_SRC"
if [ -d "$HALO_SRC/.git" ]; then
  git -C "$HALO_SRC" pull --ff-only
else
  mkdir -p "$(dirname "$HALO_SRC")"
  git clone --depth 1 "$HALO_REPO" "$HALO_SRC"
fi

say "Building the engine (this takes a minute)"
cmake -S "$HALO_SRC" -B "$HALO_SRC/build/cmake-native" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$HALO_SRC/build/cmake-native" -j --target halo_cli halo_archive_cli halo_container_cli halo_core_cli

say "Installing binaries into $BIN"
mkdir -p "$BIN"
ln -sf "$HALO_SRC/build/cmake-native/halo_cli"           "$BIN/halo"
ln -sf "$HALO_SRC/build/cmake-native/halo_container_cli" "$BIN/halo-container"

say "Done. \`halo\` and \`halo-container\` are installed in $BIN"
case ":$PATH:" in
  *":$BIN:"*) : ;;
  *) printf '\033[1;33mnote:\033[0m add %s to your PATH:\n  echo '\''export PATH="%s:$PATH"'\'' >> ~/.bashrc && source ~/.bashrc\n' "$BIN" "$BIN" ;;
esac
printf 'try it:\n  halo pack ./any-folder out.halo && halo verify out.halo && halo unpack out.halo ./restored\n  halo mcp out.halo   # serve the archive to agents over MCP (read-only)\n'
