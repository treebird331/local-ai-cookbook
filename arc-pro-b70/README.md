# Intel Arc Pro B70 32 GB

Recipes for one card: Intel Arc Pro B70 (Xe2, 32 GB, about 30.3 GiB usable). One model fills the card at a time. Host setup, usable VRAM and
the spill-to-RAM hazard are in [../hardware/arc-pro-b70.md](../hardware/arc-pro-b70.md); how the numbers were measured is in [../METHODOLOGY.md](../METHODOLOGY.md).

| Model | Type | Runtime | Headline result | Recipe |
|---|---|---|---|---|
| Qwen3.8-27B GPTQ-INT4 + MTP3 | LLM, 131K context | vLLM XPU (pinned image) | 59.5 tok/s decode at 8K depth, 1692 tok/s prefill at 8K (2026-11-13) | [qwen3.8-27b-gptq-int4-vllm](qwen3.8-27b-gptq-int4-vllm/README.md), retired 2026-12-04 (reference) |
| Gemma-4-31B UD-Q6_K_XL | LLM, 40K context | llama.cpp SYCL | 15.47 tok/s decode (2026-07-15), 29.26 GiB VRAM; prefill not measured | [gemma-4-31b-q6-llamacpp-sycl](gemma-4-31b-q6-llamacpp-sycl/README.md) |
| Qwen4-35B-A3B MLX 4-bit g32 + MTP | LLM, 262K context | TensorFold native XPU | 126 tok/s decode geo-mean (1,433 tok/s prefill, 29.09 GiB VRAM, 101 tok/s decode at 238K; 2026-12-09) | [qwen4-35b-a3b-mlx-q4-tensorfold](qwen4-35b-a3b-mlx-q4-tensorfold/README.md) |
| Qwen-Image-2.1 | image generation and editing | ComfyUI, INT8 | turbo 1024x1024 12-15 s, full 2528x1696 197 s | [qwen-image-2.1](qwen-image-2.1/README.md) |
| MiniMax-H3-Image | image generation and editing | ComfyUI, INT8, two-step | 4 MP 36 s, 16 MP 97 s (2026-11-11) | [minimax-h3-image](minimax-h3-image/README.md) |
| MiniMax-H3 video | video with sound | ComfyUI, INT8, two-step | 864x480 5 s 24 + 121 s; 1344x768 5 s 14 + 290 s (2026-11-11) | [minimax-h3-video](minimax-h3-video/README.md) |

## Notes for all six

- One model at a time: stop the running workload before starting another one. The vLLM recipe holds 31.74 GiB when loaded.
- Servers bind to `127.0.0.1` and have no authentication.
- The pinned vLLM XPU image (`vllm/vllm-openai-xpu@sha256:f01e24f6...`) is the base of the three ComfyUI images, so pulling it once covers all four container recipes.
