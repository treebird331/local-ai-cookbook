# local-ai-cookbook

[![docs check](https://github.com/treebird331/local-ai-cookbook/actions/workflows/docs.yml/badge.svg)](https://github.com/treebird331/local-ai-cookbook/actions/workflows/docs.yml)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](LICENSE)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE-CODE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963769.svg)](https://doi.org/10.5281/zenodo.24963769)

Measured, reproducible recipes for running open models on my own hardware. Each recipe is a page you can follow from top to bottom with the same GPU:
pinned versions, checksums, the exact commands, what I measured, and what I tried and rejected.

## Highlights

![Qwen4-35B-A3B decode on a Quadro RTX 8000: 78 tok/s without speculation, 142 with n-gram + MTP](assets/social-preview.png)

- **Three models on one 32 GB, 200 W card, each at 370 to 690 tok/s.** RTX PRO 4500 Blackwell with Basalt: Qwen4-35B-A3B at 689 tok/s decode, Muse Glimmer 1.5 30B at 524, and the 95B Mistral 5 Nano at 372 with half of it in system RAM. Four short chat tasks with drafting, rented machines, 2026-12-30. [Recipes](rtx-pro-4500/README.md)
- **What a 16 GB card can do instead.** The same three models on a GeForce RTX 5080, Glimmer squeezed to 3 bits, Qwen4 with part and Mistral with all of its experts in system RAM. [Recipes](rtx-5080/README.md)
- **Which card for local models?** RTX PRO 4500, RTX 5080, Quadro RTX 8000 and two-card setups, the same tests on all of them: [comparison](comparisons/gpu-comparison-2026-12.md)
- **167 tok/s decode on a 2018 GPU.** Qwen4-35B-A3B on a Quadro RTX 8000, 2.06x the 81 tok/s without speculation (n-gram + MTP, geometric mean of four workloads), with a 640K-token context window checked for recall and image understanding at 599,470 tokens. [Recipe](quadro-rtx-8000/qwen4-35b-a3b-q5-llamacpp/README.md)
- **A dense 30B model with a 1M-token context on one card.** Muse Glimmer 1.5 30B at 4 bits with DFlash drafting: 100 tok/s on four chat tasks, 3.1x the 33 tok/s without drafting (75 with long-document questions added), and a planted code found again at about 1,046,000 tokens. [Recipe](quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md)
- **A 95B mixture-of-experts model on a 48 GB card.** Mistral 5 Nano with its original MXFP4 experts: 76 tok/s on four chat tasks and a 327,680-token context with vision, with a third of the expert layers in system RAM and the busiest experts cached on the GPU. [Recipe](quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp/README.md)
- **3.3x from speculation tuning.** Qwen3.8-27B on the same card went from 20.6 to 68.4 tok/s decode with the full 262,144-token context. [Recipe](quadro-rtx-8000/qwen3.8-27b-q6-llamacpp/README.md)
- **Qwen4 on the Arc Pro B70 too.** Qwen4-35B-A3B MLX 4-bit g32 + MTP on TensorFold (native XPU): 126 tok/s decode, 262,144-token context, 101 tok/s decode at 238K. [Recipe](arc-pro-b70/qwen4-35b-a3b-mlx-q4-tensorfold/README.md)
- **Intel Arc Pro B70 with vLLM on XPU.** Qwen3.8-27B GPTQ-INT4 at 61.7 tok/s decode (1K depth) with a 131,072-token context. [Recipe](arc-pro-b70/qwen3.8-27b-gptq-int4-vllm/README.md)
- **Every model compared on the same metrics**: [comparisons/local-llm-comparison.md](comparisons/local-llm-comparison.md), measured as described in [METHODOLOGY.md](METHODOLOGY.md). The same tables as CSV: [treebird331/local-llm-benchmarks](https://huggingface.co/datasets/treebird331/local-llm-benchmarks) on Hugging Face.

## Hardware

| Part | Value |
|---|---|
| CPU | Intel i7-12700F, no integrated GPU, headless |
| RAM | 32 GB |
| GPU | one PCIe slot, one card at a time, swapped by hand: Intel Arc Pro B70 32 GB or NVIDIA Quadro RTX 8000 48 GB. Each recipe says which card it was made on. |
| OS | Ubuntu 26.04, Linux 7.0.0-43 (`xe` driver with the B70, NVIDIA driver 580.178.04 with the RTX 8000), Docker 29 |

The RTX PRO 4500 and RTX 5080 recipes were measured on **rented machines** on 2026-12-30, not in this PC: [hardware/rtx-pro-4500.md](hardware/rtx-pro-4500.md), [hardware/rtx-5080.md](hardware/rtx-5080.md).

Details per card: [hardware/arc-pro-b70.md](hardware/arc-pro-b70.md) (usable VRAM 30.3 GiB, the spill-to-RAM hazard) and
[hardware/quadro-rtx-8000.md](hardware/quadro-rtx-8000.md) (driver 580 and Secure Boot, the container toolkit, Turing limits, 47.27 GiB visible).

## Index by card

### NVIDIA RTX PRO 4500 Blackwell 32 GB ([card page](rtx-pro-4500/README.md))

| Model | Runtime | Headline result | Recipe |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 + DFlash 2 | Basalt, prebuilt | 689 tok/s decode on the four chat tasks (3.1x with drafting), 20,525 tok/s prefill at 32K, 655,360 context, vision | [recipe](rtx-pro-4500/qwen4-35b-a3b-nvfp4-basalt/README.md), rented card, 2026-12-30 |
| Mistral 5 Nano 95B MoE, MXFP4 experts + MTP | Basalt, prebuilt | 372 tok/s decode (2.4x with drafting), 10,599 tok/s prefill at 32K, 327,680 context, vision, about half the model in system RAM | [recipe](rtx-pro-4500/mistral-5-nano-mxfp4-basalt/README.md), rented card, 2026-12-30 |
| Muse Glimmer 1.5 30B NVFP4 + DFlash 2 | Basalt, prebuilt | 524 tok/s decode (10x with drafting), 6,711 tok/s prefill at 32K, 1M context, vision | [recipe](rtx-pro-4500/muse-glimmer-1.5-30b-nvfp4-basalt/README.md), rented card, 2026-12-30 |

### NVIDIA GeForce RTX 5080 16 GB ([card page](rtx-5080/README.md))

| Model | Runtime | Headline result | Recipe |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 + DFlash 2 | Basalt, prebuilt, part of the experts in system RAM | 669 tok/s decode on the four chat tasks, 22,573 tok/s prefill at 32K, 327,680 context, vision | [recipe](rtx-5080/qwen4-35b-a3b-nvfp4-basalt/README.md), rented card, 2026-12-30 |
| Mistral 5 Nano 95B MoE, MXFP4 experts + MTP | Basalt, prebuilt, all experts in system RAM | 258 tok/s decode, 11,662 tok/s prefill at 32K, 327,680 context, vision; needs 64 GB of RAM almost to itself | [recipe](rtx-5080/mistral-5-nano-mxfp4-basalt/README.md), rented card, 2026-12-30 |
| Muse Glimmer 1.5 30B STQ 3.0 bpw + DFlash 2 | Basalt, prebuilt | 588 tok/s decode, 4,158 tok/s prefill at 32K, 327,680 context, vision | [recipe](rtx-5080/muse-glimmer-1.5-30b-stq3-basalt/README.md), rented card, 2026-12-30 |

### Intel Arc Pro B70 32 GB ([card page](arc-pro-b70/README.md))

| Model | Runtime | Headline result | Recipe |
|---|---|---|---|
| Qwen4-35B-A3B MLX 4-bit g32 + MTP (TensorFold native) | TensorFold, XPU | 262,144 context, decode 126 tok/s, prefill 1,433 tok/s, 101 tok/s decode at 238K, 29.09 GiB | [recipe](arc-pro-b70/qwen4-35b-a3b-mlx-q4-tensorfold/README.md), current model |
| Qwen3.8-27B GPTQ-INT4 + MTP3 | vLLM XPU | 59.5 tok/s decode at 8K depth, 131K context | [recipe](arc-pro-b70/qwen3.8-27b-gptq-int4-vllm/README.md), retired 2026-12-04 (reference) |
| Gemma-4-31B UD-Q6_K_XL | llama.cpp SYCL | 15.47 tok/s decode, 40K context | [recipe](arc-pro-b70/gemma-4-31b-q6-llamacpp-sycl/README.md) |
| Qwen-Image-2.1 | ComfyUI, INT8 | turbo 1024x1024 in 12-15 s | [recipe](arc-pro-b70/qwen-image-2.1/README.md) |
| MiniMax-H3-Image | ComfyUI, INT8 | 4 MP in 36 s, 16 MP in 97 s | [recipe](arc-pro-b70/minimax-h3-image/README.md) |
| MiniMax-H3 video | ComfyUI, INT8 | 5 s clip with sound at 864x480 in about 2.5 min | [recipe](arc-pro-b70/minimax-h3-video/README.md) |

### NVIDIA Quadro RTX 8000 48 GB ([card page](quadro-rtx-8000/README.md))

| Model | Runtime | Headline result | Recipe |
|---|---|---|---|
| Muse Glimmer 1.5 30B IQ4_XS + DFlash + text reuse | llama.cpp, CUDA (sm_75 build, no patches) | 100 tok/s decode on the four chat tasks (3.1x with drafting), 75 with long-document questions added, 1M context, vision | [recipe](quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md), 2026-12-22 to 2026-12-23, installed as an alternative |
| Qwen4-35B-A3B UD-Q5_K_XL + n-gram + MTP | llama.cpp, CUDA (sm_75 build, local fused-Q patches) | 167 tok/s decode (2.06x with n-gram + MTP speculation), 640K context | [recipe](quadro-rtx-8000/qwen4-35b-a3b-q5-llamacpp/README.md), current model |
| Mistral 5 Nano 95B MoE, MXFP4 experts + text reuse + MTP | llama.cpp, CUDA (sm_75 build, no patches) | 76 tok/s decode on the four chat tasks, 788 tok/s prefill at 32K, 327,680 context, vision | [recipe](quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp/README.md), tested 2026-12-23, installed as an alternative |
| Inkling-2-Mini UD-Q4_K_M + DSpark | llama.cpp (Unsloth fork), sm_75 | 72.4 tok/s decode (four-workload geometric mean), 262K context | [recipe](quadro-rtx-8000/inkling-2-mini-q4-llamacpp/README.md), retired 2026-12-04 (reference) |
| Qwen3.8-27B UD-Q6_K_XL + MTP | llama.cpp, CUDA | 68.4 tok/s decode (four-workload geometric mean), 262K context | [recipe](quadro-rtx-8000/qwen3.8-27b-q6-llamacpp/README.md), retired 2026-12-04 (reference) |
| Qwen-Image-2.1 | ComfyUI, bf16 in FP16, INT8 attention | turbo 2048x1152 in 21 s, full 2528x1696 in 211 s | [recipe](quadro-rtx-8000/qwen-image-2.1/README.md) |
| MiniMax-H3-Image | ComfyUI, INT8 in FP32, two-step | 4 MP in 26-27 s after 17-20 s encode, 16 MP in 89-91 s | [recipe](quadro-rtx-8000/minimax-h3-image/README.md) |
| MiniMax-H3 video | ComfyUI, INT8 attention, two-step | 5 s clip with sound at 864x480 in about 70 s, at 1344x768 in about 3 min | [recipe](quadro-rtx-8000/minimax-h3-video/README.md) |

### Same model, several cards

Qwen4, Muse Glimmer 1.5 and Mistral 5 Nano on every NVIDIA card here, with the same tests: [comparisons/gpu-comparison-2026-12.md](comparisons/gpu-comparison-2026-12.md).

Older recipes on both of my own cards. The numbers on the two pages are not directly comparable (different quantisation, runtime, flags and measurement dates); each page says what it measured.

| Model | Quadro RTX 8000 | Arc Pro B70 |
|---|---|---|
| Qwen3.8-27B | [UD-Q6_K_XL + MTP, llama.cpp](quadro-rtx-8000/qwen3.8-27b-q6-llamacpp/README.md), retired 2026-12-04 (reference) | [GPTQ-INT4 + MTP3, vLLM XPU](arc-pro-b70/qwen3.8-27b-gptq-int4-vllm/README.md), retired 2026-12-04 (reference) |
| Qwen-Image-2.1 | [bf16 in FP16, INT8 attention](quadro-rtx-8000/qwen-image-2.1/README.md) | [INT8](arc-pro-b70/qwen-image-2.1/README.md) |
| MiniMax-H3-Image | [INT8 in FP32](quadro-rtx-8000/minimax-h3-image/README.md) | [INT8](arc-pro-b70/minimax-h3-image/README.md) |
| MiniMax-H3 video | [INT8 + INT8 attention, Sol VAE](quadro-rtx-8000/minimax-h3-video/README.md) | [INT8](arc-pro-b70/minimax-h3-video/README.md) |

Only on the B70: Gemma-4-31B. Qwen4-35B-A3B runs on both cards (different builds). Only on the RTX 8000 of the two: Mistral 5 Nano, Muse Glimmer 1.5, Inkling-2-Mini (retired 2026-12-04, reference).

## Hermes add-ons

| Add-on | What it does | Page |
|---|---|---|
| `/gpu` | Swaps the local model from a [Hermes Agent](https://github.com/NousResearch/hermes-agent) chat and re-routes the sessions to it | [page](hermes/gpu-model-switch/README.md), retired 2026-12-06 (reference) |

## How to read a recipe

Every recipe has the same sections in the same order.

| Section | What it holds |
|---|---|
| Title, summary, headline results | what it is and the one table to look at first |
| At a glance | every setting with the reason for it |
| Requirements | card, host, driver, disk, RAM, build time |
| Model | source, pinned revision, file sizes and sha256 |
| Step 0 to Step 3 | download (checksummed), build, run, use it (with a working example) |
| Expected results | measured numbers with date and conditions; "not measured" where there is none |
| Tried and rejected | what did not work and why |
| Troubleshooting | the gotchas |
| Sources and credits | upstream projects and anyone whose work I link |

How numbers were measured: [METHODOLOGY.md](METHODOLOGY.md). Every local model I ran compared on the same metrics: [comparisons/local-llm-comparison.md](comparisons/local-llm-comparison.md).

## Licences

Copyright (c) 2026 treebird331. To reuse the text, credit "treebird331, local-ai-cookbook" and link the licence.

| What | Licence |
|---|---|
| Text in this repository | [CC BY 4.0](LICENSE) |
| Scripts, Dockerfiles, example unit files | [MIT](LICENSE-CODE) |
| ComfyUI custom nodes (`*/nodes/`), adapted from or patching ComfyUI | [GPL-3.0](LICENSE-GPL-3.0) |
| Patches against an upstream project (`llamacpp-promptcache.patch`, `cuda-sm75.patch`) | that project's licence (MIT for both) |
| Model weights | not included |

Third-party patches, workflows and documents are linked and credited in each recipe, not copied.

## Credit and citation

Made by [treebird331](https://github.com/treebird331). If you use these recipes or numbers in a post, paper or project, please credit "treebird331, local-ai-cookbook" with a link to this repository.
GitHub's **Cite this repository** button (from [CITATION.cff](CITATION.cff)) gives APA and BibTeX. Questions and your own results on the same hardware are welcome in Discussions. Archived on Zenodo: [doi.org/10.5281/zenodo.24963769](https://doi.org/10.5281/zenodo.24963769).

## How this was made

I run these models on my own server; recipes and supporting files were written with AI coding agents (Claude Code) from my measurements and notes, then reviewed.

## Disclaimer

Results come from my own machine, or from the rented machines a recipe names, at the dates given. Nothing here is warranted; you run it at your own risk, including the risk of a wedged GPU
or a machine that runs out of memory. Servers in these recipes have no authentication and must stay on loopback.

## Checks

```bash
python3 tools/check_docs.py
```

Checks that relative links resolve, that every recipe has the required sections,
and that no absolute home paths, private network addresses or email addresses are present.
