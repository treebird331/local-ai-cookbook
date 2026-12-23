#!/usr/bin/env bash
# Download the four Mistral 5 Nano files (two-part main model, vision projector, MTP draft head) at pinned repository
# revisions into ./models and verify sha256.
# Usage: ./fetch-models.sh [dest-dir]      (default ./models; 57.1 GB, the check asks for 55 GiB free)
# WHY pinned: these repositories replace files in place; the hashes below belong to these revisions.
set -euo pipefail
command -v curl >/dev/null || { echo "curl is required (apt install curl)" >&2; exit 1; }
HF=https://huggingface.co
DEST="${1:-./models}"
mkdir -p "$DEST"
avail=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
[ "$avail" -ge $((55 * 1024 * 1024)) ] || { echo "need about 55 GiB free in $DEST (have $((avail / 1024 / 1024)) GiB)" >&2; exit 1; }
while read -r sum repo rev name; do
  out="$DEST/$name"
  if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status -; then echo "ok   $name"; continue; fi
  mkdir -p "$(dirname "$out")"
  echo "get  $name"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$HF/$repo/resolve/$rev/$name"
  echo "$sum  $out.part" | sha256sum -c - || { echo "sha256 mismatch: $name (the .part file is kept; delete it and retry)" >&2; exit 1; }
  mv "$out.part" "$out"; echo "ok   $name"
done <<'SUMS'
acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF 230bd63684ec5070de38c6feecec8ce2767de429 UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4 unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF 230bd63684ec5070de38c6feecec8ce2767de429 UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf
8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345 ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF 92499084bab48aeb2eea9386e0c0fd40dc37049f mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
SUMS
echo ALL-OK
