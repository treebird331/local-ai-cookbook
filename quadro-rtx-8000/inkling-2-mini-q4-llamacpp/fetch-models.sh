#!/usr/bin/env bash
# Download the three Inkling-2-Mini files at a pinned repository revision into ./models and verify sha256.
# Usage: ./fetch-models.sh [dest-dir]      (default ./models; needs 16.5 GiB free)
# WHY pinned: the repository gains files and moves them (the drafter was reorganised more than once); the
# revision below is the repository head on 2026-12-03 and lists all three files with the hashes below.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
REPO=https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
REV=8078d149286eec7193795413b9e0643da6d11fa1
DEST="${1:-./models}"
mkdir -p "$DEST"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((17 * 1024 * 1024)) ] || { echo "need about 17 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
while read -r sum name; do
  out="$DEST/$name"
  if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status -; then echo "ok   $name"; continue; fi
  echo "get  $name"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$REPO/resolve/$REV/$name"
  echo "$sum  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $name (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $name"
done <<'SUMS'
78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae Inkling-2-Mini-UD-Q4_K_M.gguf
3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f mmproj-F16.gguf
2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773 dspark-Inkling-2-Mini-Q8_0_Old.gguf
SUMS
echo ALL-OK
