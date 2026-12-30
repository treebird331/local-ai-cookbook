#!/usr/bin/env bash
# Download the Muse Glimmer 1.5 30B NVFP4 Basalt pack (19.3 GB: weights, DFlash 2 drafter, vision) at a pinned repository revision into ./models and verify its sha256.
# Usage: ./fetch-model.sh [dest-dir]      (default ./models; resumable, the check asks for 20 GiB free)
# WHY pinned: model repositories replace files in place; the hash below belongs to this revision.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
DEST="${1:-./models}"
SUM=81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e
REPO=jesdga/Muse-Glimmer-1.5-Basalt
REV=cc9927ff66a17699b784c3840ca2537e61a841d3
NAME=Muse-Glimmer-1.5-30B-NVFP4.basalt
mkdir -p "$DEST"
out="$DEST/$NAME"
if [ -f "$out" ] && echo "$SUM  $out" | sha256sum -c --status -; then echo "ok   $NAME"; exit 0; fi
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((20 * 1024 * 1024)) ] || { echo "need about 20 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$NAME"
echo "$SUM  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $NAME (the .part file is kept; delete it and retry)" >&2; exit 1; }
mv "$out.part" "$out"
echo "ok   $NAME"
