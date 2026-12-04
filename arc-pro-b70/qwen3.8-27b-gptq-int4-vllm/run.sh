#!/usr/bin/env bash
# Serve Qwen3.8-27B GPTQ-INT4 + MTP3 on one Arc Pro B70 with vLLM XPU. Loopback only (no authentication).
# Usage: MODEL_DIR=./model PATCH_DIR=./patches ./run.sh [max-model-len]
set -euo pipefail
IMAGE=vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f
MODEL_DIR=$(realpath "${MODEL_DIR:-./model}")
PATCH_DIR=$(realpath "${PATCH_DIR:-./patches}")
MAXLEN="${1:-131072}"   # the client's context setting must equal this value
RENDER_GID=$(getent group render | cut -d: -f3)
NAME="${CONTAINER_NAME:-vllm-qwen38}"

docker rm -f "$NAME" >/dev/null 2>&1 || true   # a stale container would keep the port and the name

# The patches run first, chained with && on purpose: a failed or half-applied patch must stop the server.
exec docker run --rm --name "$NAME" -p 127.0.0.1:8080:8080 \
  --device /dev/dri --group-add "$RENDER_GID" -v /dev/dri:/dev/dri:ro \
  -v "$MODEL_DIR":/model:ro \
  -v "$PATCH_DIR/patch_mtp_nightly.py":/patch_mtp.py:ro \
  -v "$PATCH_DIR/patch_mtp_boundary.py":/patch_boundary.py:ro \
  -v "$PATCH_DIR/patch_gdn_mixed_split_v5.py":/patch_gdn_mixed_split_v5.py:ro \
  -v "$PATCH_DIR/patch_draft_lmhead_int4.py":/patch_draft_lmhead_int4.py:ro \
  -v "$PATCH_DIR/patch_draft_mtp_int4.py":/patch_draft_mtp_int4.py:ro \
  -e VLLM_TARGET_DEVICE=xpu \
  -e ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE \
  -e ZE_AFFINITY_MASK=0 \
  -e B70_MTP_BF16_DRAFT=1 \
  -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -e B70_DRAFT_LMHEAD_INT4=1 \
  -e B70_DRAFT_MTP_INT4=1 \
  --entrypoint bash "$IMAGE" -lc \
  "python /patch_mtp.py && python /patch_boundary.py && python /patch_gdn_mixed_split_v5.py && \
   python /patch_draft_lmhead_int4.py && python /patch_draft_mtp_int4.py && \
   exec vllm serve /model --quantization gptq --dtype float16 \
     --host 0.0.0.0 --port 8080 \
     --max-model-len $MAXLEN --kv-cache-dtype fp8 --gpu-memory-utilization 0.88 \
     --max-num-seqs 64 --max-num-batched-tokens 8192 --prefix-match-unit 32 \
     --served-model-name qwen3.8-27b \
     --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
     --enable-request-id-headers \
     --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}'"
