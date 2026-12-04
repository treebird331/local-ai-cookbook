#!/usr/bin/env bash
# Serve Gemma-4-31B UD-Q6_K_XL on one Arc Pro B70 with llama.cpp SYCL. Loopback only (no authentication).
# Usage: LLAMA_DIR=./llama.cpp MODEL=./models/gemma-4-31B-it-UD-Q6_K_XL.gguf ./run.sh
set -euo pipefail
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
LLAMA_DIR=$(realpath "${LLAMA_DIR:-./llama.cpp}")
MODEL=$(realpath "${MODEL:-./models/gemma-4-31B-it-UD-Q6_K_XL.gguf}")

# setvars.sh references unbound variables, so nounset is off while it is sourced.
set +u
source "$ONEAPI_ROOT/setvars.sh" --force > /dev/null 2>&1
set -u

# Flag reasons are in the recipe's "At a glance" table.
exec "$LLAMA_DIR/build/bin/llama-server" -m "$MODEL" \
  -ngl 99 -dev SYCL0 -sm none -mg 0 -fit off --parallel 1 \
  -c 40960 -fa on --cache-type-k q8_0 --cache-type-v q8_0 \
  -cram 8192 --ctx-checkpoints 3 -n 4096 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 \
  --host 127.0.0.1 --port 8080
