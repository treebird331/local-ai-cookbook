#!/usr/bin/env bash
# Download MiniMax-H3-Image ComfyUI files at a pinned revision into ./models and verify sha256.
# Usage: fetch-models.sh [core|all]   core = what the default pipeline needs (about 46 GiB);
#                                     all  = core + the NVFP4 text encoder (about 61 GiB).
# WHY pinned: the repo is edited often; a moved file would break the pipeline silently.
# The expected hashes come from the Hugging Face tree API for that revision (LFS object ids).
set -euo pipefail
for tool in curl python3 flock sha256sum; do command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }; done
REPO_ID=Comfy-Org/MiniMax-H3-Image
REV=0bb149f51e3156ed4b90dd45d5620346bfe1df8f
ROOT="$(cd "$(dirname "$0")" && pwd)/models"
CORE=(
  vae/minimax_h3_image_vae_fp16.safetensors
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
)
# Alternate text encoder: smaller (14.6 GiB), encodes faster (12 s vs 17-20 s measured); not compared for picture quality on this card.
EXTRA=(
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
)
FILES=("${CORE[@]}"); [ "${1:-core}" = all ] && FILES+=("${EXTRA[@]}")
mkdir -p "$ROOT"
TREE=$(curl -fsSL "https://huggingface.co/api/models/$REPO_ID/tree/$REV?recursive=1")
# Parallel: one connection per file (a single stream from the hub ran at 13-36 MB/s here).
fetch_one() {
  local f=$1 want out got
  want=$(printf '%s' "$TREE" | python3 -I -c 'import json,sys; p=sys.argv[1]; print(next(x["lfs"]["oid"] for x in json.load(sys.stdin) if x["path"]==p))' "$f")
  out="$ROOT/$f"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(sha256sum "$out" | cut -d" " -f1)" = "$want" ]; then echo "ok   $f"; return 0; fi
  echo "get  $f"
  # A complete .part (run killed before the rename) answers 416 to a resume: verify it instead of failing.
  curl -fL -sS --retry 5 --retry-delay 5 -C - -o "$out.part" "https://huggingface.co/$REPO_ID/resolve/$REV/$f" \
    || [ -s "$out.part" ] || return 1
  got=$(sha256sum "$out.part" | cut -d" " -f1)
  # A bad .part is removed: a resume could never repair it.
  [ "$got" = "$want" ] || { echo "sha256 mismatch (partial file removed, run again): $f" >&2; rm -f "$out.part"; return 1; }
  mv "$out.part" "$out"; echo "ok   $f"
}
# One run at a time: two runs resuming the same .part file corrupt it.
exec 9>"$ROOT/.fetch.lock"; flock -n 9 || { echo "another fetch is running" >&2; exit 1; }
pids=()
for f in "${FILES[@]}"; do fetch_one "$f" & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] && echo ALL-OK || { echo FAILED >&2; exit 1; }
