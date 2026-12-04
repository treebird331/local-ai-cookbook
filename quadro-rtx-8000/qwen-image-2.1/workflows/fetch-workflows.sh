#!/usr/bin/env bash
# Download the two API-format graphs from the third-party Intel-XPU Qwen-Image-2.1 repository (MIT; the RTX 8000 recipe runs the same two files)
# at a pinned commit and verify sha256. They are not copied into this repo: see README.md here.
set -euo pipefail
COMMIT=facb2b5066c37dad1d5ee39c42a001aba8684137
BASE="https://raw.githubusercontent.com/hygurlabs/qwen-image-2.1-intel-arc/$COMMIT/workflows/api"
DEST="$(cd "$(dirname "$0")" && pwd)"
while read -r sum name; do
  curl -fsSL --retry 3 -o "$DEST/$name" "$BASE/$name"
  echo "$sum  $DEST/$name" | sha256sum -c -
done <<'SUMS'
965b5733c9ae459426ab4cc4a5027a9cc14883a37fbb966926b688d18c4b752b text-to-image.json
12feab829b69f1d21f2bf525c4a3afc7a20a4d38a0cf9e3af783273ddd37a3ef edit.json
SUMS
