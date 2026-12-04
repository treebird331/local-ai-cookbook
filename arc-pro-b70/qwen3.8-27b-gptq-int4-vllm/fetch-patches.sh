#!/usr/bin/env bash
# Download the five vLLM patches from the third-party cookbook at a pinned commit and verify sha256.
# They are NOT copied into this repo: they belong to the upstream project (MIT, see README "Sources and credits").
set -euo pipefail
COMMIT=1378950ac875ab6962addd1ddaf44550d34c3103
BASE="https://raw.githubusercontent.com/SergiioB/intel-arc-pro-b70-inference-cookbook/$COMMIT/patches"
DEST="${1:-./patches}"
mkdir -p "$DEST"
while read -r sum name; do
  curl -fsSL --retry 3 -o "$DEST/$name" "$BASE/$name"
  echo "$sum  $DEST/$name" | sha256sum -c -
done <<'SUMS'
4d7a02c4ea10ca7c00dc89ad927fa3dafa747dbf0553d2adf24e30a3c53e9c14 patch_mtp_nightly.py
41d2f74e5fef1f074b76b5a90dd1016de437228431802cfb1fa7bd7ce4cc9b50 patch_mtp_boundary.py
8e4a3cbe5f424f308af74ff215d0fcb8d31f63ac3f07cf359ed2269956c3fc80 patch_gdn_mixed_split_v5.py
ffae41926d5f05f4f38bb985301b5e572092441d06d6063c8820a63a39b8cefc patch_draft_lmhead_int4.py
4df179c3e77fd7a248f9b9c0b60217c60caea14ebfd16b7860536fbff3b2a1e9 patch_draft_mtp_int4.py
SUMS
