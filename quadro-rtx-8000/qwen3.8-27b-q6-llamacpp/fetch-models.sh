#!/usr/bin/env bash
# Download the Qwen3.8-27B UD-Q6_K_XL GGUF, the MTP draft head and the vision projector at a pinned repository
# revision into ./models and verify sha256.   Usage: ./fetch-models.sh [dest-dir]   (needs 26 GiB free)
# The projector is saved as mmproj-Qwen3.8-27B-F16.gguf: the repository's own name, mmproj-F16.gguf, is not unique.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
REPO=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF
REV=4af51b3542f775b0a8e4b310bfb3f17e01c306c9     # the repository head on 2026-12-03; sizes and hashes match 2026-11-16
DEST="${1:-./models}"
mkdir -p "$DEST/MTP"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((26 * 1024 * 1024)) ] || { echo "need about 26 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
while read -r sum remote local_name; do
  out="$DEST/$local_name"
  if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status -; then echo "ok   $local_name"; continue; fi
  echo "get  $local_name"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$REPO/resolve/$REV/$remote"
  echo "$sum  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $local_name (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $local_name"
done <<'SUMS'
701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917 Qwen3.8-27B-UD-Q6_K_XL.gguf Qwen3.8-27B-UD-Q6_K_XL.gguf
50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e MTP/mtp-Qwen3.8-27B-Q4_0.gguf MTP/mtp-Qwen3.8-27B-Q4_0.gguf
cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e mmproj-F16.gguf mmproj-Qwen3.8-27B-F16.gguf
SUMS
echo ALL-OK
