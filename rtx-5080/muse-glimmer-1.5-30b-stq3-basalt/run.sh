#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B STQ 3.0 bpw (DFlash 2 drafting, vision) with Basalt on one GeForce RTX 5080 16 GB.
# Loopback only: this command sets no API key.
# Usage: ./run.sh      (MODELS or MODEL, BASALT, CTX, SPEC, PORT and CUDA_LIB can be set in the environment)
set -euo pipefail
MODELS="${MODELS:-./models}"
BASALT="${BASALT:-../../runtimes/basalt/basalt}"
CTX="${CTX:-327680}"
SPEC="${SPEC:-16}"          # drafting depth; 0 turns drafting off
PORT="${PORT:-8080}"
MODEL="${MODEL:-$MODELS/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt}"
[ -f "$MODEL" ] || { echo "missing $MODEL: run ./fetch-model.sh" >&2; exit 1; }
[ -x "$BASALT/bin/basalt" ] || { echo "missing $BASALT/bin/basalt: run ../../runtimes/basalt/install.sh" >&2; exit 1; }
# the release links the CUDA runtime but not cuBLAS
export LD_LIBRARY_PATH="${CUDA_LIB:-/usr/local/cuda-13.4/lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Flag reasons are in the recipe's "At a glance" table.
exec "$BASALT/bin/basalt" serve --model "$MODEL" --kv int8 --max-context "$CTX" --max-running 1 \
  --spec "$SPEC" --vision dynamic --vram-reserve-mib 300 --host 127.0.0.1 --port "$PORT"
