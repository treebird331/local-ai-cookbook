#!/usr/bin/env bash
# Serve Inkling-2-Mini UD-Q4_K_M + DSpark drafter on one RTX 8000 with llama.cpp (Unsloth fork image).
# Loopback only: the server has no authentication.
# Usage: MODELS=./models ./run.sh
set -euo pipefail
MODELS=$(realpath "${MODELS:-./models}")
IMAGE="${IMAGE:-local/llama-cpp-unsloth:b12676-mix-c32dcc8-sm75}"
for f in Inkling-2-Mini-UD-Q4_K_M.gguf mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0_Old.gguf; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f: run ./fetch-models.sh" >&2; exit 1; }
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: run ./build-image.sh" >&2; exit 1; }
docker rm -f inkling >/dev/null 2>&1 || true

# Flag reasons are in the recipe's "At a glance" table. --host 0.0.0.0 is inside the container; the port is published on loopback only.
# --alias: the model name your client sends; I set it to the label my agent routes by.
exec docker run --rm --init --name inkling --gpus all -p 127.0.0.1:8080:8080 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$MODELS":/models:ro "$IMAGE" \
  -m /models/Inkling-2-Mini-UD-Q4_K_M.gguf --alias inkling-2-mini \
  -c 262144 -ngl all -fit off -fa on --parallel 1 --kv-unified -b 4096 -ub 4096 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 --mmproj /models/mmproj-F16.gguf \
  --cache-ram 8192 --ctx-checkpoints 8 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 \
  --jinja --reasoning-effort medium --metrics --no-webui --host 0.0.0.0 --port 8080 \
  --spec-type draft-dspark --spec-draft-n-max 3 \
  --spec-draft-model /models/dspark-Inkling-2-Mini-Q8_0_Old.gguf --spec-draft-ngl all
