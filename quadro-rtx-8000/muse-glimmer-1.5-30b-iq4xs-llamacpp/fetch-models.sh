#!/usr/bin/env bash
# Download the three Muse Glimmer 1.5 files (IQ4_XS main model, DFlash drafter, vision projector) at pinned repository
# revisions into ./models and verify sha256.
# Usage: ./fetch-models.sh [dest-dir]      (default ./models; 19.4 GB, the check asks for 20 GiB free)
# WHY pinned: these repositories replace files in place; the hashes below belong to these revisions.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
HF=https://huggingface.co
DEST="${1:-./models}"
mkdir -p "$DEST"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((20 * 1024 * 1024)) ] || { echo "need about 20 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
while read -r sum repo rev name; do
  out="$DEST/$name"
  if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status -; then echo "ok   $name"; continue; fi
  echo "get  $name"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$HF/$repo/resolve/$rev/$name"
  echo "$sum  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $name (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $name"
done <<'SUMS'
ca5f9c5e7d8cda39c3babadf63f50baa8abccaf1e2f2ebe27f951db62cd8bd18 bartowski/Muse-Glimmer-1.5-30B-GGUF 3c3ccdaf7ac7a143554f67852ad2979e7ceb3733 Muse-Glimmer-1.5-30B-IQ4_XS.gguf
f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2 meta-models/Muse-Glimmer-1.5-30B-GGUF 916bf4e6737f6e99751310a7d4c569f21da516aa dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48 ggml-org/Muse-Glimmer-1.5-30B-GGUF 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
SUMS
echo ALL-OK
