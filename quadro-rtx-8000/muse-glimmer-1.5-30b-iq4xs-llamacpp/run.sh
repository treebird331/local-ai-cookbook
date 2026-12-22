#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B IQ4_XS (DFlash drafter + text reuse, vision) on one RTX 8000 with the image from build-image.sh.
# Loopback only: the server has no authentication.
# Usage: MODELS=./models ./run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS=$(realpath "${MODELS:-./models}")
IMAGE="${IMAGE:-local/llama-cpp:b13489-sm75}"
MAIN=Muse-Glimmer-1.5-30B-IQ4_XS.gguf
DRAFT=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
MMPROJ=mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
for f in "$MAIN" "$DRAFT" "$MMPROJ"; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f: run ./fetch-models.sh" >&2; exit 1; }
done
# -nt: written again after the model file was replaced; make-template.py stops if the new template is not the one it knows.
[ "$MODELS/glimmer15.jinja" -nt "$MODELS/$MAIN" ] || python3 -I "$HERE/make-template.py" "$MODELS/$MAIN" "$MODELS/glimmer15.jinja"
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: run ./build-image.sh" >&2; exit 1; }
docker rm -f glimmer15 >/dev/null 2>&1 || true

# Flag reasons are in the recipe's "At a glance" table. --host 0.0.0.0 is inside the container; the port is published on loopback only.
# --alias is the name clients see in /v1/models: set it to whatever your client expects.
exec docker run --rm --init --name glimmer15 --gpus all -p 127.0.0.1:8080:8080 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$MODELS":/models:ro "$IMAGE" \
  -m "/models/$MAIN" --alias muse-glimmer-1.5-30b \
  -c 1048576 -ngl all -fit off -fa on --parallel 1 --kv-unified -b 4096 -ub 4096 -ctk f16 -ctv f16 \
  --mmproj "/models/$MMPROJ" --cache-ram 8192 --ctx-checkpoints 8 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 \
  --jinja --chat-template-file /models/glimmer15.jinja --reasoning-effort high \
  --metrics --no-webui --host 0.0.0.0 --port 8080 \
  --spec-type ngram-simple,draft-dflash \
  --spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 48 --spec-ngram-simple-min-hits 1 \
  --spec-draft-n-max 15 --spec-draft-sampling probabilistic \
  -md "/models/$DRAFT" -ngld 999 -ctkd f16 -ctvd f16
