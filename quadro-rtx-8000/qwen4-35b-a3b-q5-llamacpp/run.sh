#!/usr/bin/env bash
# Serve Qwen4-35B-A3B UD-Q5_K_XL (ngram-mod + embedded MTP speculation, vision) on one RTX 8000 with the
# patched llama.cpp build from build-image.sh (master m42db93ea2bf0 + patches 01-04).
# Loopback only: the server has no authentication.
# Usage: MODELS=./models ./run.sh
set -euo pipefail
MODELS=$(realpath "${MODELS:-./models}")
IMAGE="${IMAGE:-local/llama-cpp:m42db93ea2bf0-fusedcap-sm75}"
# Split 2 (the n-gram table) is not passed with a flag: llama.cpp loads it from the same folder as split 1.
for f in UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf mmproj-F16.gguf; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f: run ./fetch-models.sh" >&2; exit 1; }
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: run ./build-image.sh" >&2; exit 1; }
docker rm -f qwen4 >/dev/null 2>&1 || true

# Flag reasons are in the recipe's "At a glance" table. --host 0.0.0.0 is inside the container; the port is published on loopback only.
# --alias is the name clients see in /v1/models: set it to whatever your client expects.
exec docker run --rm --init --name qwen4 --gpus all -p 127.0.0.1:8080:8080 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$MODELS":/models:ro "$IMAGE" \
  -m /models/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf --alias qwen4-35b-a3b \
  -c 655360 -ngl all -fit off -fa on --parallel 1 --kv-unified -b 4096 -ub 4096 -ctk q8_0 -ctv q8_0 \
  --mmproj /models/mmproj-F16.gguf --cache-ram 8192 --ctx-checkpoints 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 \
  --jinja --reasoning-effort high --metrics --no-webui --host 0.0.0.0 --port 8080 \
  --spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 96 --spec-draft-n-max 1 -bs
