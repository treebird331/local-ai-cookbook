#!/usr/bin/env bash
# Install the prebuilt Basalt v0.12.0 (Linux x64) and its Python packages. No compiler needed.
# Usage: ./install.sh [dest-dir]      (default: the folder basalt beside this script, where every recipe looks for it;
#                                      about 0.5 GB; the two downloaded archives stay in it)
# Needs: an NVIDIA Blackwell card (sm_120), driver 580 or newer, curl, Python 3.12, and cuBLAS 13 (see README.md for the apt line).
# WHY pinned: speeds and flags in the recipes belong to this release.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
DEST="${1:-$(cd "$(dirname "$0")" && pwd)/basalt}"
URL=https://github.com/jesdga95/basalt/releases/download/v0.12.0/basalt-v0.12.0-linux-x64.tar.gz
SUM=c8366c300cf896b3bf5221b9a15a52dae27735c1429af51ae7b4712e5f948244
UV_URL=https://github.com/astral-sh/uv/releases/download/0.12.19/uv-x86_64-unknown-linux-gnu.tar.gz
UV_SUM=23bf5552d220e0842b65c862097b2ebaeba0064b74eda5e565e77fd25969d8c8
[ ! -e "$DEST/bin/basalt" ] || { echo "$DEST already holds Basalt: choose another folder" >&2; exit 1; }
mkdir -p "$DEST/uv"
curl -fL --retry 5 -o "$DEST/basalt.tar.gz" "$URL"
echo "$SUM  $DEST/basalt.tar.gz" | sha256sum -c -
curl -fL --retry 5 -o "$DEST/uv.tar.gz" "$UV_URL"
echo "$UV_SUM  $DEST/uv.tar.gz" | sha256sum -c -
tar -xzf "$DEST/basalt.tar.gz" -C "$DEST" --strip-components=1
tar -xzf "$DEST/uv.tar.gz" -C "$DEST/uv" --strip-components=1
# the exact Python packages of the release, in $DEST/.venv
(cd "$DEST" && ./uv/uv sync --locked)
export LD_LIBRARY_PATH="${CUDA_LIB:-/usr/local/cuda-13.4/lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$DEST/bin/basalt" doctor || echo "basalt doctor reported a problem: fix it before you start a model" >&2
