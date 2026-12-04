#!/usr/bin/env bash
# Download the Qwen-Image-2.1 ComfyUI repack at a pinned revision into ./models and verify sha256.
# WHY pinned: the repo is edited often; a moved file would break the workflows silently.
# The expected hashes come from the Hugging Face tree API for that revision (LFS object ids).
set -euo pipefail
REV=aacf31a6d48e707f352ecba714cee0680da3479b   # the short form aacf31a6d4 resolves to this commit
REPO=https://huggingface.co/Comfy-Org/Qwen-Image-2.1
ROOT="$(cd "$(dirname "$0")" && pwd)/models"
FILES=(
  diffusion_models/qwen_image_2.1_int8_convrot.safetensors
  diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors
  text_encoders/qwen3vl_8b_int8_convrot.safetensors
  vae/qwen_image_2.1_vae_bf16.safetensors
)
TREE=$(curl -fsSL "https://huggingface.co/api/models/Comfy-Org/Qwen-Image-2.1/tree/$REV?recursive=1")
for f in "${FILES[@]}"; do
  want=$(printf '%s' "$TREE" | python3 -I -c 'import json,sys; p=sys.argv[1]; print(next(x["lfs"]["oid"] for x in json.load(sys.stdin) if x["path"]==p))' "$f")
  out="$ROOT/$f"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d" " -f1)" = "$want" ]; then echo "ok   $f"; continue; fi
  echo "get  $f"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$REPO/resolve/$REV/$f"
  got=$(sha256sum "$out.part" | cut -d" " -f1)
  [ "$got" = "$want" ] || { echo "sha256 mismatch: $f" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $f"
done
echo ALL-OK
