#!/usr/bin/env bash
# Download the Qwen-Image-2.1 ComfyUI files for the RTX 8000 at a pinned revision into ./models and verify sha256.
# bf16 diffusion models (not the INT8 files of the Arc Pro B70 recipe): see the README for why.
# Needs about 36 GiB free. The expected hashes come from the Hugging Face tree API for the pinned revision (LFS object ids).
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 1; }
REV=aacf31a6d48e707f352ecba714cee0680da3479b
REPO=https://huggingface.co/Comfy-Org/Qwen-Image-2.1
ROOT="$(cd "$(dirname "$0")" && pwd)/models"
FILES=(
  diffusion_models/qwen_image_2.1_bf16.safetensors
  diffusion_models/qwen_image_2.1_turbo_bf16.safetensors
  text_encoders/qwen3vl_8b_int8_convrot.safetensors
  vae/qwen_image_2.1_vae_bf16.safetensors
)
mkdir -p "$ROOT"
avail=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((36 * 1024 * 1024)) ] || { echo "need about 36 GiB free in $ROOT (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
TREE=$(curl -fsSL "https://huggingface.co/api/models/Comfy-Org/Qwen-Image-2.1/tree/$REV?recursive=1")
for f in "${FILES[@]}"; do
  want=$(printf '%s' "$TREE" | python3 -I -c 'import json,sys; p=sys.argv[1]; print(next(x["lfs"]["oid"] for x in json.load(sys.stdin) if x["path"]==p))' "$f")
  out="$ROOT/$f"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d" " -f1)" = "$want" ]; then echo "ok   $f"; continue; fi
  echo "get  $f"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$REPO/resolve/$REV/$f"
  got=$(sha256sum "$out.part" | cut -d" " -f1)
  [ "$got" = "$want" ] || { echo "sha256 mismatch: $f (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $f"
done
echo ALL-OK
