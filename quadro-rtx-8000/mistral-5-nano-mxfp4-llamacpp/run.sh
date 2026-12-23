#!/usr/bin/env bash
# Serve Mistral 5 Nano (MXFP4 experts, MTP head + text reuse, vision) on one RTX 8000 with the image from build-image.sh.
# Loopback only: the server has no authentication.
# Usage: MODELS=./models ./run.sh      (CTX, CACHE_RAM and IMAGE can be set in the environment)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS=$(realpath "${MODELS:-./models}")
IMAGE="${IMAGE:-local/llama-cpp:b13642-sm75}"
CTX="${CTX:-327680}"               # lower it if the host is short of RAM: a work buffer in RAM grows with it
CACHE_RAM="${CACHE_RAM:-2560}"     # MiB of host RAM for parked conversations
MAIN=UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
DRAFT=mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
MMPROJ=mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
for f in "$MAIN" "${MAIN/00001-of/00002-of}" "$DRAFT" "$MMPROJ"; do
  [ -f "$MODELS/$f" ] || { echo "missing $MODELS/$f: run ./fetch-models.sh" >&2; exit 1; }
done
# -nt: written again after the model file was replaced; make-template.py stops if the new template is not the one it knows.
[ "$MODELS/model.jinja" -nt "$MODELS/$MAIN" ] || python3 -I "$HERE/make-template.py" "$MODELS/$MAIN" "$MODELS/model.jinja"
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: run ./build-image.sh" >&2; exit 1; }
docker rm -f mistral5 >/dev/null 2>&1 || true

# Flag reasons are in the recipe's "At a glance" table. --host 0.0.0.0 is inside the container; the port is published on loopback only.
# --alias is the name clients see in /v1/models: set it to whatever your client expects.
exec docker run --rm --init --name mistral5 --gpus all -p 127.0.0.1:8080:8080 \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$MODELS":/models:ro "$IMAGE" \
  -m "/models/$MAIN" --alias mistral-5-nano \
  -c "$CTX" -ngl all -fit off -fa on --parallel 1 --kv-unified -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 \
  -ncmoe 14 --load-mode none --moe-cache-mib 835 --moe-cache-cpu-share 0.5 -t 6 \
  --mmproj "/models/$MMPROJ" --cache-ram "$CACHE_RAM" --ctx-checkpoints 8 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --presence-penalty 0 --repeat-penalty 1.0 \
  --jinja --chat-template-file /models/model.jinja --reasoning-effort high \
  --metrics --no-webui --host 0.0.0.0 --port 8080 \
  --spec-type ngram-simple,draft-mtp \
  --spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 30 --spec-ngram-simple-min-hits 1 \
  --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-n-ubatch 128 \
  --spec-draft-model "/models/$DRAFT" --spec-draft-ngl all -ctkd q8_0 -ctvd q8_0
