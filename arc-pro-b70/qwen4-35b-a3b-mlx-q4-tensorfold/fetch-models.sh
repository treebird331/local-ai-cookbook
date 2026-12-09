#!/usr/bin/env bash
# Download foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP at the pinned revision into $B70_DIR/models and verify
# every file with sha256sum -c against the SHA256SUMS file next to this script (the hashes are the ones in
# the recipe's Model table; the repository checksums its files the same way).
# Usage: ./fetch-models.sh [dest-dir]   (default: $B70_DIR/models/Qwen4-35B-A3B-MLX-Q4-G32-MTP)
# WHY pinned: the revision below is the checkpoint the 2026-12-08/09 measurements were made with; a moving
# head could silently change the weights under a published recipe.
set -euo pipefail
REPO=foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP
REV=21257a0054f7
B70_DIR="${B70_DIR:-$HOME/b70-tensorfold}"
DEST="${1:-$B70_DIR/models/Qwen4-35B-A3B-MLX-Q4-G32-MTP}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HF_BIN="${HF_BIN:-}"
if [ -z "$HF_BIN" ]; then
  if command -v hf >/dev/null 2>&1; then HF_BIN=hf;
  elif [ -x "$HOME/.local/bin/hf" ]; then HF_BIN="$HOME/.local/bin/hf";
  else echo "hf (huggingface-cli) is required: pip install huggingface_hub, or set HF_BIN" >&2; exit 1; fi
fi
mkdir -p "$DEST"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
# about 36 GB of model files; ask for 45 GiB so a nearly-full disk fails here, not mid-download
[ "$avail" -ge $((45 * 1024 * 1024)) ] || { echo "need about 45 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "$HF_BIN" download "$REPO" --revision "$REV" --local-dir "$DEST"
(cd "$DEST" && sha256sum -c "$SCRIPT_DIR/SHA256SUMS")
echo "ALL-OK $REPO@$REV -> $DEST"
