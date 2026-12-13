#!/usr/bin/env bash
# Build llama.cpp master m42db93ea2bf0 + the four local patches in patches/ (01-04) for Turing
# (sm_75) only, as CUDA server and tools images. One --target tools compile; the server image is
# tagged from the tools stage's server stage (the server stage ends at its ENTRYPOINT step).
# Usage: ./build-image.sh [work-dir]     (default ./build; needs git, docker, patch, sha256sum; about 20 GB free; BUILD_JOBS=4 by default)
# Result: local/llama-cpp:m42db93ea2bf0-fusedcap-sm75 and local/llama-cpp-tools:m42db93ea2bf0-fusedcap-sm75
# Not yet run from a fresh clone of this repository: the same steps were run on the author's machine
# on 2026-12-11 (see README), with paths generalised here.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$PWD/build}"
JOBS="${BUILD_JOBS:-4}"          # more jobs risk running a 32 GB host out of memory
TAG=m42db93ea2bf0-fusedcap-sm75
COMMIT=m42db93ea2bf0
SRCURL=https://github.com/ggml-org/llama.cpp

for tool in docker git patch sha256sum awk grep; do
  command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "docker is not reachable: start the daemon or add yourself to the docker group" >&2; exit 1; }
[ -f "$HERE/cuda-sm75.Dockerfile" ] || { echo "cuda-sm75.Dockerfile not found next to this script" >&2; exit 1; }
avail=$(df -Pk "$(dirname "$WORK")" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((20 * 1024 * 1024)) ] || echo "warning: less than 20 GiB free; the build needs more (image sizes: see README)" >&2

mkdir -p "$WORK"
if [ ! -d "$WORK/src/.git" ]; then git clone "$SRCURL" "$WORK/src"; fi
git -C "$WORK/src" checkout -q "$COMMIT"
for p in "$HERE"/patches/0*.patch; do
  patch --dry-run -p1 -d "$WORK/src" < "$p" >/dev/null || { echo "patch does not apply cleanly: $p" >&2; exit 1; }
  patch -p1 -d "$WORK/src" < "$p"
done
cp "$HERE/cuda-sm75.Dockerfile" "$WORK/cuda-sm75.Dockerfile"

common=(-f "$WORK/cuda-sm75.Dockerfile" --build-arg CUDA_DOCKER_ARCH=75 --build-arg BUILD_JOBS="$JOBS" --build-arg APP_VERSION="$TAG")
echo "start $(date -Is)"
docker build "${common[@]}" --target tools -t "local/llama-cpp-tools:$TAG" "$WORK/src" 2>&1 | tee "$WORK/build-tools.out"
echo "tools done $(date -Is)"
sid=$(awk '/^Step [0-9]+\/[0-9]+ : ENTRYPOINT \[ "\/app\/llama-server" \]/ {f=1; next} f && /^ ---> [0-9a-f]+$/ {print $2; exit}' "$WORK/build-tools.out")
[ -n "$sid" ] || { echo "server stage image id not found in build output" >&2; exit 1; }
docker image inspect -f '{{json .Config.Entrypoint}}' "$sid" | grep -q '/app/llama-server' || { echo "stage $sid is not the server stage" >&2; exit 1; }
docker run --rm --network none --entrypoint /bin/sh "$sid" -c 'test -x /app/llama-server && grep -q GGML_CUDA_FATTN_MMA_FUSED_MAX_COLS /app/libggml-cuda.so' \
  || { echo "stage $sid lacks llama-server or the fused library" >&2; exit 1; }
docker tag "$sid" "local/llama-cpp:$TAG"
echo "server tagged from stage $sid $(date -Is)"
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' | grep -E "^local/llama-cpp(-tools)?:$TAG"
docker run --rm --entrypoint /app/llama-server "local/llama-cpp:$TAG" --version
