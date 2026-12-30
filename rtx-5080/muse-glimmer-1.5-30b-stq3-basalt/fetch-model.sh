#!/usr/bin/env bash
# Download the Muse Glimmer 1.5 30B STQ 3.0 bpw Basalt pack for 16 GB cards (14.9 GB: weights, DFlash 2 drafter, vision) at a pinned repository revision into ./models and verify its sha256.
# Usage: ./fetch-model.sh [dest-dir]      (default ./models; resumable, the check asks for 15 GiB free)
# WHY pinned: model repositories replace files in place; the hash below belongs to this revision.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
DEST="${1:-./models}"
SUM=5331df43e820378e271b54d5f964c0a4f6859ce45cc21c9a21c9a3fdf40182ed
REPO=florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt
REV=096ff30a3aaa20442b585d613026d3c4b778af8f
NAME=Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt
mkdir -p "$DEST"
out="$DEST/$NAME"
if [ -f "$out" ] && echo "$SUM  $out" | sha256sum -c --status -; then echo "ok   $NAME"; exit 0; fi
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((15 * 1024 * 1024)) ] || { echo "need about 15 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$NAME"
echo "$SUM  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $NAME (the .part file is kept; delete it and retry)" >&2; exit 1; }
mv "$out.part" "$out"
echo "ok   $NAME"
