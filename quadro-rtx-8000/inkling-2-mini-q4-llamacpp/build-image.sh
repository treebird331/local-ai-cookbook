#!/usr/bin/env bash
# Build the Unsloth llama.cpp fork (release b12676-mix-c32dcc8) for Turing (sm_75) only, as a CUDA server image.
# Usage: ./build-image.sh [work-dir]     (default ./build; needs about 20 GB free; BUILD_JOBS=4 by default)
# Result: docker image local/llama-cpp-unsloth:b12676-mix-c32dcc8-sm75
# Not yet run from a fresh clone of this repository: the same steps were run by hand on 2026-11-25 (see README).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$PWD/build}"
JOBS="${BUILD_JOBS:-4}"          # more jobs risk running the 32 GB host out of memory
TAG=b12676-mix-c32dcc8
URL="https://github.com/unslothai/llama.cpp/releases/download/$TAG/llama.cpp-source-$TAG.tar.gz"
SHA=fb7f8d52f33202895aefe61612eb500dff7dd11b0f608eda828f1e19f4abdfb9

for tool in docker curl tar patch sha256sum; do
  command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "docker is not reachable: start the daemon or add yourself to the docker group" >&2; exit 1; }
[ -f "$HERE/cuda-sm75.patch" ] || { echo "cuda-sm75.patch not found next to this script" >&2; exit 1; }
avail=$(df -Pk "$(dirname "$WORK")" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((20 * 1024 * 1024)) ] || echo "warning: less than 20 GiB free; the build cache and images can need more (build disk use: not measured)" >&2

mkdir -p "$WORK"
if [ ! -f "$WORK/source.tar.gz" ]; then curl -fL --retry 3 -o "$WORK/source.tar.gz.part" "$URL" && mv "$WORK/source.tar.gz.part" "$WORK/source.tar.gz"; fi
echo "$SHA  $WORK/source.tar.gz" | sha256sum -c - || { echo "tarball hash mismatch: delete $WORK/source.tar.gz and retry" >&2; exit 1; }

rm -rf "$WORK/src"; mkdir -p "$WORK/src"
tar xzf "$WORK/source.tar.gz" -C "$WORK/src" --strip-components=1
cp "$WORK/src/.devops/cuda.Dockerfile" "$WORK/cuda-sm75.Dockerfile"
patch "$WORK/cuda-sm75.Dockerfile" < "$HERE/cuda-sm75.patch"

# CUDA_DOCKER_ARCH=75: Turing only. The server target is the image the recipe runs.
docker build -f "$WORK/cuda-sm75.Dockerfile" --build-arg CUDA_DOCKER_ARCH=75 --build-arg BUILD_JOBS="$JOBS" \
  --build-arg APP_VERSION="$TAG" --target server -t "local/llama-cpp-unsloth:$TAG-sm75" "$WORK/src"
docker run --rm --entrypoint /app/llama-server "local/llama-cpp-unsloth:$TAG-sm75" --version
