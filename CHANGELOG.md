# Changelog

## 2026-12-03

- Arc Pro B70 recipes (5): Qwen3.8-27B GPTQ-INT4 + MTP3 on vLLM XPU, Gemma-4-31B UD-Q6_K_XL on llama.cpp SYCL, Qwen-Image-2.1, MiniMax-H3-Image, MiniMax-H3 video.
- `hardware/arc-pro-b70.md`, `METHODOLOGY.md`, `tools/check_docs.py` and its CI workflow.
- Quadro RTX 8000 recipes (5): Inkling-2-Mini UD-Q4_K_M + DSpark on the Unsloth llama.cpp fork (sm_75 build), Qwen3.8-27B UD-Q6_K_XL + MTP on llama.cpp, Qwen-Image-2.1 (bf16 in FP16, INT8 attention), MiniMax-H3-Image, MiniMax-H3 video (INT8 attention node, Sol VAE).
- `hardware/quadro-rtx-8000.md` (driver 580 with Secure Boot, container toolkit, Turing limits), a "Same model, both cards" table in the root README, cross-links from the four B70 recipes that have an RTX 8000 counterpart.
- `tools/check_docs.py` now covers both card folders, requires the expected recipes, and checks the GPL-3.0 SPDX header of every custom node and more private-name patterns.
