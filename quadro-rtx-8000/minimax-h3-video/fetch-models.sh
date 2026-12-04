#!/usr/bin/env bash
# Download MiniMax-H3 (video) ComfyUI files at a pinned revision into ./models and verify sha256.
# Usage: fetch-models.sh [core|all]   core = text/first-frame/last-frame to video, NVFP4 text encoder (about 40 GiB);
#                                     all  = core + the INT8 text encoder (+25.3 GiB).
# RTX 8000 recipe: uses the Sol VAE (distilled whole-clip decoder) instead of the standard video VAE.
# WHY pinned: the repo is edited often; a moved file would break the pipeline silently.
# The expected hashes come from the Hugging Face tree API for that revision (LFS object ids).
# If you also use the MiniMax-H3-Image recipe, the text encoders are the same files (same sha256 in both
# repositories): hard-link them instead of downloading twice.
set -euo pipefail
for tool in curl python3 flock sha256sum; do command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 1; }; done
REPO_ID=Comfy-Org/MiniMax-H3
REV=54472221d27c695fca9621b0c3ed52f06c4af707
ROOT="$(cd "$(dirname "$0")" && pwd)/models"
CORE=(
  vae/minimax_h3_sol_vae_int8_convrot.safetensors
  vae/minimax_h3_audio_vae_fp32.safetensors
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
  loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
  loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
)
EXTRA=(
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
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
