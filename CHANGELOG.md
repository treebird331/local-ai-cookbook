# Changelog

## 2026-12-04

- Retired from the author's machine, kept as references: Inkling-2-Mini UD-Q4_K_M + DSpark (RTX 8000), Qwen3.8-27B UD-Q6_K_XL + MTP (RTX 8000), Qwen3.8-27B GPTQ-INT4 + MTP3 on vLLM XPU (Arc Pro B70). Each recipe page opens with a retirement note; the root README and both card pages mark the three rows. All pinned downloads were re-checked that day, and both RTX 8000 recipes were re-run end to end from these pages (73.4 and 62.5 tokens/s decode, every output check passing).
- The three recipes' Requirements link the hardware-page sections that hold the install commands.
- Example units `llama-inkling.service` and `llama-qwen38-q6.service`: `SuccessExitStatus=143` only (137 is what an out-of-memory kill looks like, so it now counts as a failure); a comment to list every other unit that uses the same GPU.
- Inkling-2-Mini page: decode at depth now states its conditions (context sweep: 49.4 / 35.4 / 22.3 tok/s at 32K / 128K / 255K; KV-depth sweep at `-c 524288`: 48.7 / 33.2 / 21.8 at 32K / 128K / 256K).
- `run.sh` of both RTX 8000 recipes: a comment on `--alias`. B70 page, Step 3: the served-name sentence.
- `METHODOLOGY.md`: definitions for the RTX 8000 LLM metrics (decode geometric mean, decode at depth).

## 2026-12-03

- Arc Pro B70 recipes (5): Qwen3.8-27B GPTQ-INT4 + MTP3 on vLLM XPU, Gemma-4-31B UD-Q6_K_XL on llama.cpp SYCL, Qwen-Image-2.1, MiniMax-H3-Image, MiniMax-H3 video.
- `hardware/arc-pro-b70.md`, `METHODOLOGY.md`, `tools/check_docs.py` and its CI workflow.
- Quadro RTX 8000 recipes (5): Inkling-2-Mini UD-Q4_K_M + DSpark on the Unsloth llama.cpp fork (sm_75 build), Qwen3.8-27B UD-Q6_K_XL + MTP on llama.cpp, Qwen-Image-2.1 (bf16 in FP16, INT8 attention), MiniMax-H3-Image, MiniMax-H3 video (INT8 attention node, Sol VAE).
- `hardware/quadro-rtx-8000.md` (driver 580 with Secure Boot, container toolkit, Turing limits), a "Same model, both cards" table in the root README, cross-links from the four B70 recipes that have an RTX 8000 counterpart.
- `tools/check_docs.py` now covers both card folders, requires the expected recipes, and checks the GPL-3.0 SPDX header of every custom node and more private-name patterns.
