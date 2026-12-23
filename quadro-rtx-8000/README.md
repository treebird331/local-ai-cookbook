# NVIDIA Quadro RTX 8000 48 GB

Recipes for one card: NVIDIA Quadro RTX 8000 (Turing, sm_75, 48 GB, 47.27 GiB visible). One model fills the card at a time. Host setup, the driver and Secure Boot, the container toolkit and the Turing limits (no BF16, FlashAttention status)
are in [../hardware/quadro-rtx-8000.md](../hardware/quadro-rtx-8000.md); how the numbers were measured is in [../METHODOLOGY.md](../METHODOLOGY.md).

| Model | Type | Runtime | Headline result | Recipe |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B IQ4_XS + DFlash + text reuse | LLM with vision, 1M context | llama.cpp release b13489 built for sm_75, no patches | 100 tok/s decode on the four chat tasks (3.1x with drafting), about 775 tok/s prefill at 32K (2026-12-22) | [muse-glimmer-1.5-30b-iq4xs-llamacpp](muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md), 2026-12-22 to 2026-12-23, installed as an alternative |
| Qwen4-35B-A3B UD-Q5_K_XL + n-gram + MTP | LLM with vision, 640K context | llama.cpp master built for sm_75, local patches | 167 tok/s decode (2.06x with n-gram + MTP speculation), 640K context (2026-12-13) | [qwen4-35b-a3b-q5-llamacpp](qwen4-35b-a3b-q5-llamacpp/README.md), current model |
| Mistral 5 Nano 95B MoE, MXFP4 experts + text reuse + MTP | LLM with vision, 327,680-token context | llama.cpp release b13642 built for sm_75, no patches | 76 tok/s decode on the four chat tasks, 788 tok/s prefill at 32K (2026-12-23) | [mistral-5-nano-mxfp4-llamacpp](mistral-5-nano-mxfp4-llamacpp/README.md), installed as an alternative |
| Inkling-2-Mini UD-Q4_K_M + DSpark | LLM with vision, 262K context | llama.cpp, Unsloth fork, built for sm_75 | 72.4 tok/s decode (geometric mean of four workloads), 1,308 tok/s prefill at 32K (2026-11-26) | [inkling-2-mini-q4-llamacpp](inkling-2-mini-q4-llamacpp/README.md), retired 2026-12-04 (reference) |
| Qwen3.8-27B UD-Q6_K_XL + MTP | LLM with vision, 262K context | llama.cpp, mainline CUDA image | 68.4 tok/s decode (geometric mean of four workloads), 590 tok/s prefill at 32K (2026-11-14) | [qwen3.8-27b-q6-llamacpp](qwen3.8-27b-q6-llamacpp/README.md), retired 2026-12-04 (reference) |
| Qwen-Image-2.1 | image generation and editing | ComfyUI, bf16 weights in FP16, INT8 attention | turbo 2048x1152 21 s, full 2528x1696 211 s (2026-11-15) | [qwen-image-2.1](qwen-image-2.1/README.md) |
| MiniMax-H3-Image | image generation and editing | ComfyUI, INT8 weights in FP32, two-step | 4 MP 17-20 + 26-27 s, 16 MP 17-23 + 89-91 s (2026-11-15) | [minimax-h3-image](minimax-h3-image/README.md) |
| MiniMax-H3 video | video with sound | ComfyUI, INT8 weights and INT8 attention, two-step | 864x480 5 s 11 + 59 s; 1344x768 5 s 10 + 177 s (2026-11-15) | [minimax-h3-video](minimax-h3-video/README.md) |

## Notes for all

- One model at a time: stop the running workload before starting another one. While it was in service, Inkling-2-Mini was the one I kept loaded; the others took the card for a job and gave it back.
- Servers bind to `127.0.0.1` and have no authentication.
- The images are built or pulled on the host with Docker; the CUDA runtime lives inside them. The three ComfyUI images share one pinned base, the llama.cpp CUDA server image
  `ghcr.io/ggml-org/llama.cpp@sha256:a8cf841e...` (the same one the Qwen3.8 recipe runs), so pulling it once covers four of the five recipes.
- Four of the models also have a recipe for the Arc Pro B70 ([../arc-pro-b70/README.md](../arc-pro-b70/README.md)); each recipe links its counterpart.
