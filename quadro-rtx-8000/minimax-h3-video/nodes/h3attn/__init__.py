# SPDX-License-Identifier: GPL-3.0-only
# Original code, but it only works inside ComfyUI's process: it imports ComfyUI's attention module and replaces
# comfy.ldm.minimax.model.optimized_attention. I license it GPL-3.0, like the other ComfyUI-derived nodes in this repository
# (LICENSE-GPL-3.0 in the repository root), because it is a plugin that calls and patches GPL-3.0 internals. It does not copy
# stock ComfyUI source lines; I compared it with comfy/ldm/modules/attention.py in the built image on 2026-12-03 for that.
"""H3 attention precision patch for the RTX 8000 (Turing: FP32 has no tensor cores, BF16 does not exist).

WHY: full FP16 makes H3 produce NaN frames (the residual stream overflows), so the model runs FP32.
Attention is about 80% of a video step at 864x480 and grows with the square of the token count;
FP32 attention is the bottleneck. This keeps every other op FP32 and runs only attention in a
low-precision kernel. Q and K are RMS-normed per head (bounded); V is scaled into FP16 range
(attention is linear in V, so out = attn(q, k, v/s) * s is exact up to rounding).

H3_ATTN env: unset/"" = off (stock), "fp16" = PyTorch SDPA in FP16, "ck" = Comfy Kitchen INT8 attention.
"""
import logging
import os

import torch

MODE = os.environ.get("H3_ATTN", "").strip()
NODE_CLASS_MAPPINGS = {}

if MODE:
    import comfy.ldm.minimax.model as M
    from comfy.ldm.modules import attention as A

    _stock = M.optimized_attention
    _V_MAX = 8192.0   # headroom below FP16 max 65504 for the weighted sum

    def _low(qh, kh, vh, heads, kw):
        if MODE == "ck":
            return A.attention_comfy_kitchen_int8(qh, kh, vh, heads, **kw)
        return A.attention_pytorch(qh, kh, vh, heads, **kw)

    def h3_attention(q, k, v, heads, **kw):
        qt, kt, vt = (x.take() if isinstance(x, A.AttentionTensorContainer) else x for x in (q, k, v))
        if qt.dtype != torch.float32:
            return _stock(qt, kt, vt, heads, **kw)
        kw.pop("preferred_attention", None)
        kw.pop("transformer_options", None)
        s = (vt.abs().amax() / _V_MAX).clamp(min=1.0)   # stays on the GPU: no sync per layer
        qh, kh, vh = qt.half(), kt.half(), (vt / s).half()
        del qt, kt, vt
        out = _low(qh, kh, vh, heads, kw)
        return out.float().mul_(s)

    M.optimized_attention = h3_attention
    logging.info("h3attn: H3 attention runs in %s, everything else unchanged", MODE)
