#!/usr/bin/env bash
# Build mainline llama.cpp release b13642 for Turing (sm_75) only, no patches. Mistral 5 Nano needs b13523 or newer;
# b13565 added a faster path for its small matrices.
# Usage: ./build-image.sh [work-dir]     (default ./build; needs docker, curl, tar, sha256sum; about 20 GB free; BUILD_JOBS=4 by default)
#        TOOLS=1 ./build-image.sh        also builds the tools image (llama-perplexity, llama-bench)
# Result: local/llama-cpp:b13642-sm75 (and local/llama-cpp-tools:b13642-sm75)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$PWD/build}"
JOBS="${BUILD_JOBS:-4}"          # more jobs risk running a 32 GB host out of memory
VER=b13642
TAG=$VER-sm75
URL=https://github.com/ggml-org/llama.cpp/archive/refs/tags/$VER.tar.gz
SUM=01b84718fa9ff0984681594c797fc93ff0af589a1925e4f5e4e433c4ddbb7361

for tool in docker curl tar sha256sum awk; do
  command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "docker is not reachable: start the daemon or add yourself to the docker group" >&2; exit 1; }
[ -f "$HERE/cuda-sm75.Dockerfile" ] || { echo "cuda-sm75.Dockerfile not found next to this script" >&2; exit 1; }
mkdir -p "$WORK/src"
avail=$(df -Pk "$WORK" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((20 * 1024 * 1024)) ] || echo "warning: less than 20 GiB free; the build needs more (image sizes: see README)" >&2

tarball="$WORK/llama.cpp-$VER.tar.gz"
[ -f "$tarball" ] || curl -fL --retry 5 -o "$tarball" "$URL"
echo "$SUM  $tarball" | sha256sum -c - || { echo "sha256 mismatch: delete $tarball and retry" >&2; exit 1; }
tar -xzf "$tarball" -C "$WORK/src" --strip-components=1

common=(-f "$HERE/cuda-sm75.Dockerfile" --build-arg CUDA_DOCKER_ARCH=75 --build-arg BUILD_JOBS="$JOBS" --build-arg APP_VERSION="$VER")
docker build "${common[@]}" --target server -t "local/llama-cpp:$TAG" "$WORK/src"
[ "${TOOLS:-0}" = 1 ] && docker build "${common[@]}" --target tools -t "local/llama-cpp-tools:$TAG" "$WORK/src"
docker run --rm --network none --entrypoint /app/llama-server "local/llama-cpp:$TAG" --version
