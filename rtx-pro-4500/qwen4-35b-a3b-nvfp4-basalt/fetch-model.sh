#!/usr/bin/env bash
# Download the Qwen4-35B-A3B NVFP4 Basalt pack (34.4 GB: weights, drafter, n-gram table, vision) at a pinned repository revision into ./models and verify its sha256.
# Usage: ./fetch-model.sh [dest-dir]      (default ./models; resumable, the check asks for 34 GiB free)
# WHY pinned: model repositories replace files in place; the hash below belongs to this revision.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
DEST="${1:-./models}"
SUM=09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0
REPO=jesdga/Qwen4-35B-A3B-Basalt
REV=e986e975935d96b01f491dd9f9bf4ca9dce112d5
NAME=Qwen4-35B-A3B-NVFP4.basalt
mkdir -p "$DEST"
out="$DEST/$NAME"
if [ -f "$out" ] && echo "$SUM  $out" | sha256sum -c --status -; then echo "ok   $NAME"; exit 0; fi
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((34 * 1024 * 1024)) ] || { echo "need about 34 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$NAME"
echo "$SUM  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $NAME (the .part file is kept; delete it and retry)" >&2; exit 1; }
mv "$out.part" "$out"
echo "ok   $NAME"
