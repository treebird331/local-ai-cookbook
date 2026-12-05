#!/usr/bin/env bash
# Download the three Qwen4-35B-A3B files (UD-Q5_K_XL in two splits + the vision projector) at a pinned repository revision
# into ./models and verify sha256.
# Usage: ./fetch-models.sh [dest-dir]      (default ./models; needs about 41 GiB free, the check asks for 45)
# WHY pinned: the repository gains files and moves them; the revision below is the repository head on 2026-12-04 and lists
# all three files with the hashes below. Split 2 (the n-gram "engram" table) must stay next to split 1: llama.cpp finds it by name.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
REPO=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
REV=85a51187d937d87d799be9a10fa30732ee31432c
DEST="${1:-./models}"
mkdir -p "$DEST"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((45 * 1024 * 1024)) ] || { echo "need about 45 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
while read -r sum name; do
  out="$DEST/$name"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status -; then echo "ok   $name"; continue; fi
  echo "get  $name"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$REPO/resolve/$REV/$name"
  echo "$sum  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $name (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $name"
done <<'SUMS'
763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf
3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6 mmproj-F16.gguf
SUMS
echo ALL-OK
