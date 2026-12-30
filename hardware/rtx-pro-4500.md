# NVIDIA RTX PRO 4500 Blackwell 32 GB

What the recipes in [rtx-pro-4500/](../rtx-pro-4500/README.md) were measured on.

**These were rented machines, not my own PC.** I rented two on Vast.ai on 2026-12-30 and ran the same test suite I use at home. Both had the workstation card at its full 200 W; the Server Edition of this card is a different product.

| Part | Machine 1 | Machine 2 |
|---|---|---|
| Used for | Qwen4-35B-A3B, Muse Glimmer 1.5 | Mistral 5 Nano |
| Card | RTX PRO 4500 Blackwell, 32,623 MiB, 200 W limit | the same |
| PCIe | 5.0 x16 | 5.0 x16 |
| Driver | 580.196.07 | 595.91.07 |
| CPU | Threadripper PRO 9975WX | Ryzen 9 7900X |
| RAM | 102 GiB, 142 GB/s measured | 62 GiB, 36 GB/s measured |
| OS | Ubuntu 24.04 container | Ubuntu 24.04 container |

| Fact | Detail |
|---|---|
| Architecture | Blackwell, compute capability 12.0: hardware support for the 4-bit and 8-bit float formats (NVFP4, MXFP4, FP8) these models ship in |
| Memory | 32 GB GDDR7, 896 GB/s (NVIDIA's figure) |
| Power | the Basalt tests ran at about the 200 W limit; the highest reading of any run was 205 W |
| RAM speed | only Mistral 5 Nano keeps part of its weights in system RAM. It was measured on the machine with the slow RAM, so a desktop with ordinary dual-channel DDR5 should not be slower |

Not measured: noise, temperature, idle power, image and video models, more than one card.
