#!/usr/bin/env bash
# Serve Qwen3.8-27B UD-Q6_K_XL + MTP/n-gram speculation on one RTX 8000 with llama.cpp (mainline CUDA image, pinned by digest).
# Loopback only: the server has no authentication.
# Usage: MODELS=./models ./run.sh
set -euo pipefail
MODELS=$(realpath "${MODELS:-./models}")
IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16}"
for f in Qwen3.8-27B-UD-Q6_K_XL.gguf MTP/mtp-Qwen3.8-27B-Q4_0.gguf mmproj-Qwen3.8-27B-F16.gguf; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f: run ./fetch-models.sh" >&2; exit 1; }
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
docker rm -f qwen38-q6 >/dev/null 2>&1 || true

# Flag reasons are in the recipe's "At a glance" table. --host 0.0.0.0 is inside the container; the port is published on loopback only.
# --alias: the model name your client sends; I set it to the label my agent routes by.
exec docker run --rm --init --name qwen38-q6 --gpus all -p 127.0.0.1:8080:8080 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$MODELS":/models:ro "$IMAGE" \
  -m /models/Qwen3.8-27B-UD-Q6_K_XL.gguf --alias qwen3.8-27b-q6 \
  -c 262144 -ngl all -fit off -fa on \
  --parallel 1 --kv-unified -b 2048 -ub 2048 \
  -ctk f16 -ctv f16 -ctkd f16 -ctvd f16 \
  --mmproj /models/mmproj-Qwen3.8-27B-F16.gguf \
  --cache-ram 16384 --ctx-checkpoints 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 \
  --jinja --reasoning-effort medium \
  --metrics --no-webui --host 0.0.0.0 --port 8080 \
  --spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
  --spec-draft-n-max 5 --spec-draft-p-min 0.5 \
  --spec-draft-model /models/MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-draft-ngl all
