#!/usr/bin/env bash
# Serve Mistral 5 Nano 95B MXFP4 (MTP drafting, vision) with Basalt on one RTX PRO 4500 Blackwell 32 GB plus system RAM.
# Loopback only: this command sets no API key.
# Usage: ./run.sh      (MODELS or MODEL, BASALT, CTX, SPEC, PORT and CUDA_LIB can be set in the environment)
set -euo pipefail
MODELS="${MODELS:-./models}"
BASALT="${BASALT:-../../runtimes/basalt/basalt}"
CTX="${CTX:-327680}"
SPEC="${SPEC:-4}"          # drafting depth; 0 turns drafting off
PORT="${PORT:-8080}"
MODEL="${MODEL:-$MODELS/Mistral-5-Nano-Preview-MXFP4.basalt}"
[ -f "$MODEL" ] || { echo "missing $MODEL: run ./fetch-model.sh" >&2; exit 1; }
[ -x "$BASALT/bin/basalt" ] || { echo "missing $BASALT/bin/basalt: run ../../runtimes/basalt/install.sh" >&2; exit 1; }
# the release links the CUDA runtime but not cuBLAS
export LD_LIBRARY_PATH="${CUDA_LIB:-/usr/local/cuda-13.4/lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Flag reasons are in the recipe's "At a glance" table.
exec "$BASALT/bin/basalt" serve --model "$MODEL" --kv int8 --max-context "$CTX" --max-running 1 \
  --spec "$SPEC" --vision dynamic --host 127.0.0.1 --port "$PORT"
