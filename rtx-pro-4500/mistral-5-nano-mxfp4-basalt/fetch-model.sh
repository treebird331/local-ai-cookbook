#!/usr/bin/env bash
# Download the Mistral 5 Nano MXFP4 Basalt pack (59.2 GB: weights, MTP drafter, vision) at a pinned repository revision into ./models and verify its sha256.
# Usage: ./fetch-model.sh [dest-dir]      (default ./models; resumable, the check asks for 57 GiB free)
# WHY pinned: model repositories replace files in place; the hash below belongs to this revision.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
DEST="${1:-./models}"
SUM=a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200
REPO=jesdga/Mistral-5-Nano-Basalt
REV=3a5683425369909fd2b9cb48fb8793567c6e156b
NAME=Mistral-5-Nano-Preview-MXFP4.basalt
mkdir -p "$DEST"
out="$DEST/$NAME"
if [ -f "$out" ] && echo "$SUM  $out" | sha256sum -c --status -; then echo "ok   $NAME"; exit 0; fi
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((57 * 1024 * 1024)) ] || { echo "need about 57 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "https://huggingface.co/$REPO/resolve/$REV/$NAME"
echo "$SUM  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $NAME (the .part file is kept; delete it and retry)" >&2; exit 1; }
mv "$out.part" "$out"
echo "ok   $NAME"
