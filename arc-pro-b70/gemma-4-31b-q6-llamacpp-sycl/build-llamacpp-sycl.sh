#!/usr/bin/env bash
# Clean build of llama.cpp with the SYCL backend for an Intel Arc Pro B70 (oneAPI icx/icpx).
# Usage: ./build-llamacpp-sycl.sh [source-dir]     (default ./llama.cpp, cloned at the pinned commit)
# Result: <source-dir>/build/bin/llama-server
#
# Order matters: oneAPI's setvars.sh is sourced BEFORE `set -u`. It references unbound variables
# and exits the shell under `set -u`, which `|| true` cannot catch.

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
SOURCE_DIR="${1:-$PWD/llama.cpp}"
COMMIT=9b05354ec          # ggml 0.20.0; the build the recipe was written against
BUILD_DIR="$SOURCE_DIR/build"

# Concrete RPATHs for the 2026.x oneAPI layout, so llama-server runs without LD_LIBRARY_PATH.
RPATH_LIBS="$ONEAPI_ROOT/compiler/2026.1/lib:$ONEAPI_ROOT/compiler/2026.0/lib:$ONEAPI_ROOT/mkl/2026.1/lib:$ONEAPI_ROOT/dnnl/2026.0/lib:$ONEAPI_ROOT/tbb/2023.1/lib/intel64/gcc4.8"

source "$ONEAPI_ROOT/setvars.sh" --force > /dev/null 2>&1 || true
set -euo pipefail

if [ ! -d "$SOURCE_DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$SOURCE_DIR"
fi
git -C "$SOURCE_DIR" checkout --detach "$COMMIT"

# The server embeds a web UI: the build needs prebuilt assets in tools/ui/dist (without them it stops at about 6%).
if [ ! -f "$SOURCE_DIR/tools/ui/dist/index.html" ]; then
  echo "missing $SOURCE_DIR/tools/ui/dist/index.html: build the UI first (Node.js required):" >&2
  echo "  cd $SOURCE_DIR/tools/ui && npm ci && npm run build   (writes to ./dist unless LLAMA_UI_OUT_DIR is set)" >&2
  exit 1
fi

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# GGML_SYCL_F16=ON: measured 2026-07-12 on two other models (not Gemma): prompt processing +169% / +12%,
#   server prefill +60% / +15%, decode unchanged.
# GGML_SYCL_TARGET=INTEL: Intel GPU target. DNN, GRAPH and HOST_MEM_FALLBACK are on in the build that was measured.
cmake -B "$BUILD_DIR" -S "$SOURCE_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_TARGET=INTEL \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_HOST_MEM_FALLBACK=ON \
  -DCMAKE_SKIP_BUILD_RPATH=FALSE \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=TRUE \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=TRUE \
  -DCMAKE_INSTALL_RPATH="\$ORIGIN:$RPATH_LIBS" \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_PREFIX_PATH="$ONEAPI_ROOT"

cmake --build "$BUILD_DIR" --config Release -j"$(nproc)" 2>&1 | tee "$BUILD_DIR/build.log"

# A stale or ABI-mismatched libggml-sycl.so makes SYCL0 fail at load, so check the libraries now.
ldd "$BUILD_DIR/bin/libggml-sycl.so.0" | grep -E 'svml|sycl' | grep -v 'not found'
# llama-server must find its own libraries through $ORIGIN, with the environment cleared.
if env -u LD_LIBRARY_PATH ldd "$BUILD_DIR/bin/llama-server" | grep -q 'not found'; then
  echo "llama-server has unresolved libraries without LD_LIBRARY_PATH: check CMAKE_INSTALL_RPATH" >&2
  exit 1
fi
readelf -d "$BUILD_DIR/bin/llama-server" | grep -E 'RUNPATH|RPATH' | grep -q 'ORIGIN'
echo "Done: $BUILD_DIR/bin/llama-server"
