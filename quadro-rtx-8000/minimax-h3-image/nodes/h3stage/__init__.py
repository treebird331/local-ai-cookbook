# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the execute() body of MiniMaxH3ImageConditioning in ComfyUI's comfy_extras/nodes_minimax_h3.py (GPL-3.0),
# split so that the text half runs in a separate step. This file is therefore GPL-3.0 as well (LICENSE-GPL-3.0 in the
# repository root). Compared with that file in the image built from ComfyUI commit 6e8488ef on 2026-12-03.
"""Stage 2 of the two-step H3-Image run on the RTX 8000.

WHY: the Qwen3-VL-32B text encoder (25.3 GiB) and the DiT (19.5 GiB) are never loaded together. Stage 1 (stock nodes)
encodes the prompt and saves it with Save Conditioning; the encoder is then freed. Stage 2 loads that file and needs what
MiniMaxH3ImageConditioning also produces besides the text: the empty 24-channel latent and, for edits, the reference
latents. Save Conditioning cannot store reference latents (a list of dicts), so they are rebuilt here with the stock helpers.
"""
import torch
import comfy.model_management
import node_helpers
from comfy_extras import nodes_minimax_h3 as h3


class H3ImageStage2:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"default": 2048, "min": 0, "max": 8192, "step": h3.CANVAS_MULTIPLE}
        return {"required": {"conditioning": ("CONDITIONING",), "width": ("INT", size), "height": ("INT", size)},
                "optional": {"vae": ("VAE",), **{f"image_{i}": ("IMAGE",) for i in range(1, 9)}}}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/minimax"

    def run(self, conditioning, width, height, vae=None, **images):
        images = {k: v for k, v in images.items() if v is not None}
        vae_size = lambda w, h: h3._size_short_edge(w, h, h3.IMAGE_REF_SHORT_EDGE, h3.IMAGE_REF_VAE_MAX_SHORT_EDGE)
        vision = lambda w, h: h3._size_short_edge(w, h, h3.IMAGE_REF_SHORT_EDGE, h3.IMAGE_REF_SHORT_EDGE)
        pics, _, refs = h3._image_refs(images or None, vae, vision, vae_size)
        if refs:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_refs": refs})
        if not (width and height):
            size = vae_size(pics[0].shape[2], pics[0].shape[1]) if pics else (h3.IMAGE_SIZE, h3.IMAGE_SIZE)
            width, height = width or size[0], height or size[1]
        latent = torch.zeros([1, 24, 1, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        return (conditioning, {"samples": latent})


NODE_CLASS_MAPPINGS = {"H3ImageStage2": H3ImageStage2}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ImageStage2": "H3 Image stage 2 (saved conditioning -> latent + refs)"}
