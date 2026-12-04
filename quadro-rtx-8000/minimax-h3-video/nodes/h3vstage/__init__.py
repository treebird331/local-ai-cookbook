# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the execute() body of MiniMaxH3ImageToVideo in ComfyUI's comfy_extras/nodes_minimax_h3.py (GPL-3.0),
# split into a text half and a latent half. This file is therefore GPL-3.0 as well (LICENSE-GPL-3.0 in the repository
# root). Compared with that file in the image built from ComfyUI commit 6e8488ef on 2026-12-03: the keyframe resize rules
# (first frame stretched to the canvas, last frame cover-cropped) and the keyframe latent construction are the stock ones.
"""Two-step H3 video run on the RTX 8000.

WHY: the Qwen3-VL-32B text encoder (14.6 to 25.3 GiB) and the video model (19.5 GiB) are never loaded together. The stock
MiniMaxH3ImageToVideo node does both jobs at once: it encodes the prompt (needs the encoder) and builds the audio+video
latent and keyframe latents (needs the VAE).
Stage 1 here is its text half; the result is saved with Save Conditioning and the encoder freed.
Stage 2 is its other half: Save Conditioning cannot store keyframe latents (a list of dicts),
so they are rebuilt from the same pictures with the stock helpers.
"""
import node_helpers
from comfy_extras import nodes_minimax_h3 as h3

SIZE = {"default": 768, "min": 32, "max": 4096, "step": 32}


def _frames(first, last, width, height):
    # Same resize rules as the stock node: first frame stretched to the canvas, last frame cover-cropped.
    out = []
    if first is not None:
        out.append(("first", h3._resize(first[:1], width, height, "disabled")))
    if last is not None:
        out.append(("last", h3._resize(last[:1], width, height, "center")))
    return out


class H3VideoStage1:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",), "prompt": ("STRING", {"multiline": True}),
                             "width": ("INT", SIZE), "height": ("INT", SIZE)},
                "optional": {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "run"
    CATEGORY = "model/conditioning/minimax"

    def run(self, clip, prompt, width, height, first_frame=None, last_frame=None):
        images = [img for _, img in _frames(first_frame, last_frame, width, height)]
        return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images)),)


class H3VideoStage2:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "width": ("INT", SIZE), "height": ("INT", SIZE),
                             "length": ("INT", {"default": 124, "min": 5, "max": 3600})},
                "optional": {"vae": ("VAE",), "first_frame": ("IMAGE",), "last_frame": ("IMAGE",)}}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/minimax"

    def run(self, conditioning, width, height, length, vae=None, first_frame=None, last_frame=None):
        latent, frame_count = h3._empty_av_latent(width, height, length)
        keyframes = [{"resolved_frame_index": 0 if which == "first" else frame_count - 1, "latent": vae.encode(img)}
                     for which, img in _frames(first_frame, last_frame, width, height)]
        if keyframes:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_keyframes": keyframes})
        return (conditioning, latent)


NODE_CLASS_MAPPINGS = {"H3VideoStage1": H3VideoStage1, "H3VideoStage2": H3VideoStage2}
NODE_DISPLAY_NAME_MAPPINGS = {"H3VideoStage1": "H3 Video stage 1 (prompt + frames -> conditioning)",
                              "H3VideoStage2": "H3 Video stage 2 (saved conditioning -> AV latent + keyframes)"}
