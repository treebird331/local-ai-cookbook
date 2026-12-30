# NVIDIA GeForce RTX 5080 16 GB

Recipes for one card: NVIDIA GeForce RTX 5080 (16 GB, 360 W). All three were measured on a rented machine on 2026-12-30: [../hardware/rtx-5080.md](../hardware/rtx-5080.md).
How the numbers were measured: [../METHODOLOGY.md](../METHODOLOGY.md). Against other cards: [../comparisons/gpu-comparison-2026-12.md](../comparisons/gpu-comparison-2026-12.md).

| Model | Type | Runtime | Headline result | Recipe |
|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 + DFlash 2 | LLM with vision | Basalt v0.12.0, part of the experts in system RAM | 669 tok/s decode on the four chat tasks, 22,573 tok/s prefill at 32K, 327,680 context | [qwen4-35b-a3b-nvfp4-basalt](qwen4-35b-a3b-nvfp4-basalt/README.md) |
| Mistral 5 Nano 95B MoE, MXFP4 experts + MTP | LLM with vision | Basalt v0.12.0, all experts in system RAM | 258 tok/s decode (186 when 3 GiB less RAM is free), 11,662 tok/s prefill at 32K, 327,680 context. Needs 64 GB of RAM almost to itself | [mistral-5-nano-mxfp4-basalt](mistral-5-nano-mxfp4-basalt/README.md) |
| Muse Glimmer 1.5 30B STQ 3.0 bpw + DFlash 2 | LLM with vision | Basalt v0.12.0 | 588 tok/s decode, 4,158 tok/s prefill at 32K, 327,680 context | [muse-glimmer-1.5-30b-stq3-basalt](muse-glimmer-1.5-30b-stq3-basalt/README.md) |

## Notes for all

- One install serves all three: [../runtimes/basalt/README.md](../runtimes/basalt/README.md).
- Every recipe fills most of the 16 GB. Run nothing else on the card; a desktop belongs on the processor's graphics.
- One model at a time. Servers bind to `127.0.0.1` and have no API key.
- Headline decode speeds come from short tasks, where drafting works best. Each recipe has a table of speeds at long prompts.
- The same models with twice the memory: [../rtx-pro-4500/README.md](../rtx-pro-4500/README.md).
