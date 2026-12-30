# Changelog

## 2026-12-30

- New card: RTX PRO 4500 Blackwell 32 GB, with recipes for Qwen4-35B-A3B (NVFP4), Mistral 5 Nano (MXFP4) and Muse Glimmer 1.5 (NVFP4) on the prebuilt Basalt engine. 689, 372 and 524 tok/s on the four chat tasks.
- New card: GeForce RTX 5080 16 GB, with recipes for the same three models. Glimmer uses a community 3-bit file; Qwen4 and Mistral use the same files as on the PRO 4500, with part (Qwen4) or all (Mistral) of the experts in system RAM.
- Both were measured on rented machines in one night, not in my own PC. `METHODOLOGY.md` has a section on how, and its limits.
- New comparison `comparisons/gpu-comparison-2026-12.md`: those two cards, my Quadro RTX 8000 and two-card setups, with llama.cpp and the fastest engine side by side.
- New page `runtimes/basalt`: one installer and the client settings for all six recipes, and two measuring traps. The main one: with `--prompt-cache 0`, Basalt reads the whole prompt again when it closes the model's thinking, which can make long chats look up to seven times slower than they are.

## 2026-12-23

- New recipe `quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp`: Mistral 5 Nano (95B mixture of experts) with its original MXFP4 experts on unpatched llama.cpp b13642: 9 of 28 expert layers in system RAM with a GPU expert cache, text reuse + MTP drafting, vision, 327,680-token context. 75.6 tok/s on the four chat tasks, 49.5 on a 32K-token document, 788 tok/s prefill at 32K. Its `EVALUATION.md` covers quant, expert placement, drafting, context and what failed.
- Qwen4-35B-A3B is the default on the RTX 8000 again. All three models passed the same agent tasks that day and Qwen4 was fastest on each; `comparisons/local-llm-comparison.md` has the times, including Qwen4 on its current settings and all three at effort `high`.
- Two measurement traps documented: CUDA can use 48,401 of the 49,152 MiB that `nvidia-smi` shows on this card, and a repeated test sentence overstates the prefill speed of a mixture-of-experts model.

## 2026-12-22

- New recipe `quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp`: Muse Glimmer 1.5 30B IQ4_XS on unpatched llama.cpp b13489 with the DFlash drafter and text reuse, vision, 1,048,576-token context. 100.1 tok/s on the four chat tasks (32.7 without drafting); 75.0 (32.4) with two questions about 32K-token documents added. It is the current RTX 8000 model; the Qwen4 recipe stays and is still faster.
- Its `EVALUATION.md` has the quant screen, the drafting tests, depth to 1,046,000 tokens, and ExLlamaV3, ik_llama.cpp and vLLM on the same card.
- `make-template.py` in the recipe: with llama.cpp b13489 and the stock template, asking this model for no thinking gives the most thinking.

## 2026-12-13

- Quadro RTX 8000 Qwen4 recipe updated to the settled configuration (option C): llama.cpp master `m42db93ea2bf0` with four local patches (fused-Q copy route with a column cap, in the recipe folder), q8_0 KV, ngram-mod 24/48/96 + MTP draft 1 + `-bs`, 655,360-token context (compaction at 400,000 tokens). Decode geo 167.1 tok/s (5 reps), prefill 1,917 tok/s at 256K and 1,466 tok/s cold at 600K, VRAM peak 47,352 MiB with a 599,470-token prompt and a 2048x2048 image. The 2026-12-04 b12973/f16 configuration remains in the evaluation pages as the earlier baseline; the q8_0 study and the sizing-estimate correction are in the EVALUATION appendix.

## 2026-12-09

- New recipe `arc-pro-b70/qwen4-35b-a3b-mlx-q4-tensorfold`: Qwen4-35B-A3B MLX 4-bit g32 + MTP on TensorFold (main 8024fd45, `XPU_CTRL_FAST=1`), 262,144-token context. Decode 125.8 tok/s and prefill 1,433 tok/s (geometric means); at 238K: 196 s time to first token, 100.8 tok/s decode.
- Its `EVALUATION.md` compares it with qwengine-b70 (NVFP4; tested, not adopted) and the RTX 8000 Qwen4 recipe.
- `comparisons/local-llm-comparison.md`: two rows added to the daily-drivers table (TensorFold, qwengine-b70), with a footnote for the B70 bring-up harness.

## 2026-12-07

- Release v2026.12.1, archived on Zenodo: DOI 10.5281/zenodo.24963769 (always resolves to the latest version), badge in the README and `doi:` in `CITATION.cff`. `.zenodo.json` sets the archive metadata (author treebird331, CC BY 4.0); `CITATION.cff` version bumped.

## 2026-12-06

- New section, Hermes add-ons: `hermes/gpu-model-switch/`, the `/gpu` gateway command that swapped the local model from a chat and re-routed every session on it. Retired on the author's machine the same day (one model now runs all the time) and kept as a reference: the gateway mixin, the two-hook patch for Hermes Agent v0.23.6, the `llm` swap script and a small model registry, without the machine-specific card detection.

## 2026-12-05

- The comparison tables are published as CSV on Hugging Face: treebird331/local-llm-benchmarks (CC BY 4.0), linked from the README Highlights.
- README: Highlights with the headline results and a chart (`assets/social-preview.png`); a Credit and citation section; `CITATION.cff` (release v2026.12).
- Quadro RTX 8000 recipe: Qwen4-35B-A3B UD-Q5_K_XL on llama.cpp with n-gram + MTP speculation, now the current RTX 8000 model (142 tok/s decode, 304K context), with its full evaluation page (`EVALUATION.md`). Listed in the root README and the card page; `tools/check_docs.py` now expects it. The two retired RTX 8000 recipes point to it.
- `comparisons/local-llm-comparison.md`: every local model I ran, compared on the same metrics, linked from the root README.
- `METHODOLOGY.md`: definitions for Hermes log bench, agent-bench, KLD / top-1 and max context; decode at depth states the Qwen4 decode length.
- `hardware/quadro-rtx-8000.md`: a note that the Qwen4 recipe was measured with driver 580.196.07.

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
