#!/usr/bin/env bash
# Download the Gemma-4-31B UD-Q6_K_XL GGUF at a pinned repository revision and verify sha256.
# Needs: huggingface-cli (pip install -U "huggingface_hub[cli]"), 26 GiB free.
set -euo pipefail
REPO=unsloth/gemma-4-31B-it-GGUF
REV=c1ac76e99d5513b141e8adde7288b85c3f9c32ec     # repository state read on 2026-12-03
FILE=gemma-4-31B-it-UD-Q6_K_XL.gguf
DEST="${1:-./models}"

huggingface-cli download "$REPO" "$FILE" --revision "$REV" --local-dir "$DEST"
echo "7f56eb37d53b0435ed154cbd647704b920488b38cd0684882766cf9a0cf0517f  $DEST/$FILE" | sha256sum -c -
