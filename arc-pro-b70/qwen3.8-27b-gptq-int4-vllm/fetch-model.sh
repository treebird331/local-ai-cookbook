#!/usr/bin/env bash
# Download the pinned GPTQ-INT4 + MTP checkpoint and verify sha256 of the weights and tokenizer.
# WHY pinned: the repo can change; the patches and the measurements assume this exact revision.
# Needs: huggingface-cli (pip install -U "huggingface_hub[cli]"), ~19 GiB free.
set -euo pipefail
REPO=SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16
REV=9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e
DEST="${1:-./model}"

huggingface-cli download "$REPO" --revision "$REV" --local-dir "$DEST"

cd "$DEST"
sha256sum -c <<'SUMS'
30c8e2b1c82cdcc840848b5c98bafe2f74269b1e6472a053ce7d7b2d002f39a7  model-00001-of-00005.safetensors
ff66eaf6ecc6e4b214f281ac532dcfcb07c60d5a8c78cf145bc93c38c00c024e  model-00002-of-00005.safetensors
15284cb88d52ea1648b4fcc68901286d7c4795388e05ae1e143c8026fcb0be44  model-00003-of-00005.safetensors
878ae6ebc9553de5340df0d6097aa319f58650382c89e474b39d0c0a98e76932  model-00004-of-00005.safetensors
2a6ebd04c77c2d5ce5952ca81a4197f1c34f712a00c293a25242ec27ac413729  model-00005-of-00005.safetensors
06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523  tokenizer.json
SUMS

# The MTP head must stay BF16: the config must exclude it from quantisation.
python3 -I - <<'PY'
import json
c = json.load(open("quantize_config.json"))
assert c["bits"] == 4 and c["sym"] is True and c["group_size"] == 128 and c["desc_act"] is False, c
assert c.get("dynamic") == {"-:.*mtp.*": {}}, c.get("dynamic")
print("quantize_config.json OK: 4-bit, sym, group 128, desc_act false, MTP excluded")
PY
