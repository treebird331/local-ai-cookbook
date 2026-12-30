# NVIDIA RTX PRO 4500 Blackwell 32 GB

Recipes for one card: NVIDIA RTX PRO 4500 Blackwell (32 GB, 200 W). All three were measured on rented machines on 2026-12-30: [../hardware/rtx-pro-4500.md](../hardware/rtx-pro-4500.md).
How the numbers were measured: [../METHODOLOGY.md](../METHODOLOGY.md). Against my other cards: [../comparisons/gpu-comparison-2026-12.md](../comparisons/gpu-comparison-2026-12.md).

| Model | Type | Runtime | Headline result | Recipe |
|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 + DFlash 2 | LLM with vision | Basalt v0.12.0 | 689 tok/s decode on the four chat tasks, 20,525 tok/s prefill at 32K, 655,360 context | [qwen4-35b-a3b-nvfp4-basalt](qwen4-35b-a3b-nvfp4-basalt/README.md) |
| Mistral 5 Nano 95B MoE, MXFP4 experts + MTP | LLM with vision | Basalt v0.12.0, about half the model in system RAM | 372 tok/s decode, 10,599 tok/s prefill at 32K, 327,680 context (up to 983,040 tested) | [mistral-5-nano-mxfp4-basalt](mistral-5-nano-mxfp4-basalt/README.md) |
| Muse Glimmer 1.5 30B NVFP4 + DFlash 2 | LLM with vision | Basalt v0.12.0 | 524 tok/s decode, 6,711 tok/s prefill at 32K, 1,048,576 context | [muse-glimmer-1.5-30b-nvfp4-basalt](muse-glimmer-1.5-30b-nvfp4-basalt/README.md) |

## Notes for all

- One install serves all three: [../runtimes/basalt/README.md](../runtimes/basalt/README.md).
- One model at a time. Servers bind to `127.0.0.1` and have no API key.
- Headline decode speeds come from short tasks, where drafting works best. Each recipe has a table of speeds at long prompts.
- The same models on a card with half the memory: [../rtx-5080/README.md](../rtx-5080/README.md).
