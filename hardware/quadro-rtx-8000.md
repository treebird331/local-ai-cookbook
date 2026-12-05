# Host setup for the NVIDIA Quadro RTX 8000

What the recipes in [quadro-rtx-8000/](../quadro-rtx-8000/README.md) were made on, and what to set up on a host before following them.
Everything here was measured or read on one machine; nothing was re-checked on a second one. Where a line says "read 2026-12-03" it comes from commands I ran that day on the machine with the card installed.

## The machine

| Part | Value |
|---|---|
| CPU | Intel i7-12700F (12 cores, 20 threads); no integrated GPU, the host is headless |
| RAM | 32 GB |
| GPU | NVIDIA Quadro RTX 8000 (TU102GL, Turing, compute capability 7.5, part 1E30-875-A1), 49,152 MiB, VBIOS 90.02.4A.00.01 (read 2026-12-03). One card in one PCIe slot; the Arc Pro B70 of the [other card page](arc-pro-b70.md) goes in the same slot, swapped by hand with the machine powered off. The RTX 8000 needs an 8-pin and a 6-pin power connector. |
| Disk | NVMe, 915 GB |
| OS | Ubuntu 26.04.1 LTS |
| Kernel | Linux 7.0.0-43-generic (read 2026-12-03); the kernel build that was running during the 2026-11-14 to 2026-11-26 measurements was not recorded |
| Container runtime | Docker 29.1.3 with the containerd image store (`docker image ls` shows disk usage and content size separately) |
| Driver | NVIDIA 580.178.04 (Ubuntu packages, pre-signed kernel modules), CUDA 13.0 as `nvidia-smi` reports it |
| Container GPU access | nvidia-container-toolkit 1.20.2 (`--gpus all`) |

## What goes on the host and what goes in the container

| Recipe | Host needs | Container needs |
|---|---|---|
| Inkling-2-Mini, Qwen3.8-27B | driver, nvidia-container-toolkit, Docker | everything else: CUDA runtime, llama.cpp |
| Qwen-Image-2.1, MiniMax-H3 image and video | the same | torch (CUDA 13.0 wheels, need driver 580 or newer), ComfyUI |

No CUDA toolkit is installed on the host. The Inkling recipe builds llama.cpp inside Docker (`nvidia/cuda` devel image), so the build needs only Docker.

## Driver 580 and Secure Boot

The host has Secure Boot enabled (`mokutil --sb-state`: "SecureBoot enabled", read 2026-12-03) and is headless. A DKMS driver would need its module key enrolled at the console (the MOK prompt at boot), which a headless machine does not offer,
so the driver comes from Ubuntu's pre-signed kernel modules instead. On this host the loaded module is signed by "Canonical Ltd. Kernel Module Signing" (`modinfo nvidia`, read 2026-12-03). Why branch 580 and not another pre-signed branch is not recorded;
my notes say the CUDA 13.0 torch wheels I run need driver 580 or newer.

```bash
sudo apt-get update
sudo apt-get install -y "linux-modules-nvidia-580-$(uname -r)" linux-modules-nvidia-580-generic nvidia-driver-580 nvidia-utils-580
dpkg -l | grep '^ii  nvidia-dkms' && echo "a DKMS package is installed: with Secure Boot it will not load, remove it"
```

Installed on the measuring host (read 2026-12-03): `nvidia-driver-580` and `nvidia-utils-580` 580.178.04, `linux-modules-nvidia-580-7.0.0-43-generic` and `-7.0.0-44-generic`. The Qwen4 recipe was measured with driver 580.196.07 (2026-12-04). Reboot, then check:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv     # Quadro RTX 8000, 580.x, 49152 MiB, 260 W
```

One practical order: install the driver while the other card is still in the slot (it does not touch the Intel stack), shut down, swap, boot; the machine then comes up with the NVIDIA driver loaded and reachable over the network.

## nvidia-container-toolkit and Docker GPU access

```bash
KEY=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
LIST=/etc/apt/sources.list.d/nvidia-container-toolkit.list
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o "$KEY"
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed "s#deb https://#deb [signed-by=$KEY] https://#g" | sudo tee "$LIST" > /dev/null
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker      # writes /etc/docker/daemon.json
```

| Item | Detail |
|---|---|
| Result on this host | `/etc/docker/daemon.json` holds one runtime, `nvidia` (path `nvidia-container-runtime`), and `docker info` lists `nvidia` among the runtimes (read 2026-12-03) |
| Daemon restart | Docker reads the file at its next start; restart Docker (or reboot) before the first GPU container. Do it while no other container matters. |
| Use | `docker run --gpus all ...`: every recipe passes `--gpus all` and runs as an unprivileged user with a read-only root file system, no capabilities and `no-new-privileges` |
| Package sources | a plain `.list` file as above; do not run `apt modernize-sources` (it broke the Intel graphics PPA on the other card's host) |
| Check | a container with `--gpus all` was running on this host when I read it (an Inkling server); I did not start another one for this page |

## Turing limits that shape the recipes

| Fact | Detail | Source |
|---|---|---|
| No BF16 | compute capability 7.5 has no BF16 tensor cores. Every recipe uses FP16 where the model tolerates it and FP32 where it does not. bf16 tensors run as FP32: the UD-Q8_K_XL Inkling quantisation decoded at 44.0 tok/s against 53.6 for UD-Q4_K_M; ComfyUI with `--bf16-unet` ran 16.0 s/step against 2.4 for the INT8 H3-Image file. | my runs 2026-11-15 and 2026-11-26 |
| FP16 compute | works for Qwen-Image-2.1 (50-55 dB PSNR against FP32, no overflow up to 2560x2560); overflows for MiniMax-H3 (black pictures, NaN video frames), so H3 runs in FP32 | the recipe pages |
| FP32 | no tensor cores: it is the slow path. H3 video attention in FP32 was about 80% of a step; INT8 attention through Comfy Kitchen made it 13-15 times faster in a micro-benchmark at 32k tokens | [H3 video recipe](../quadro-rtx-8000/minimax-h3-video/README.md) |
| sm_75-only builds | the llama.cpp image is built with `CMAKE_CUDA_ARCHITECTURES=75` (`CUDA_DOCKER_ARCH=75`); the mainline image ships kernels that run on this card too (Qwen3.8 recipe) | recipe pages |
| FlashAttention | llama.cpp's own flash attention (`-fa on`) runs on this card and every LLM recipe uses it. The FlashAttention-2 project documents Ampere, Ada or Hopper only, and points to a separate [flash-attention-turing](https://github.com/ssiu/flash-attention-turing) repository for Turing ([README](https://github.com/Dao-AILab/flash-attention#installation-and-features), read 2026-12-03); I have not tried either on this card. ComfyUI runs here with its own attention paths (stock, or the Comfy Kitchen INT8 kernel). | llama.cpp recipes; the linked README |
| No FP8, no native NVFP4/MXFP8 | Turing has no FP8; quantisations stored as NVFP4 run on INT8 kernels (Inkling's NVFP4 experts) or emulated. Runtimes that need native NVFP4/MXFP8 (vLLM and others) were not tried on this card. | my notes; not tested |
| PCIe | link maximum Gen 3 x16 (`nvidia-smi`, read 2026-12-03) | |

## Usable VRAM

| Fact | Detail |
|---|---|
| Total / visible | 49,152 MiB total, 751 MiB reserved by the driver, so 47.27 GiB (48,401 MiB) visible (`nvidia-smi -q`, read 2026-12-03) |
| No B70-style spill | mainline llama.cpp asked for a 102 GB compute buffer at a 262,144-token context for Inkling-2-Mini and could not run (2026-11-25/26), so I treat VRAM as a hard budget. I did not test what happens with a smaller overshoot. |
| One model at a time | every recipe fills much of the card (peaks from about 33 GiB for Inkling with the recipe's command to about 44 GiB for Qwen3.8); stop the other GPU workload first. Back serving after an image or video job stopped took about 37 s for the Qwen3.8 server. |
| Host RAM | 32 GB. The ComfyUI recipes run with `--memory 26g --memory-swap 26g` so that a model that lands in host RAM kills its container, not the machine. The LLM recipes keep a host prompt cache (8 or 16 GiB) in RAM. |

## Power and temperature

| Measure | Value | Source |
|---|---|---|
| Board power limit | 260 W default and maximum, 100 W minimum (`nvidia-smi -q`, read 2026-12-03) | measured |
| Under load | Qwen3.8: 205 to 243 W mean per measurement window, peak 86 C. Inkling: 217 to 226 W mean per run, peak 81 to 83 C. Throttle state was not logged | Qwen3.8 tuning run 2026-11-14; Inkling agent benchmark 2026-11-26 |
| Idle power, power under the image and video recipes, energy per token | not measured | |
| Power cap changes | none made; I did not try lowering the limit | |

## Check the setup

```bash
uname -r
mokutil --sb-state                                  # SecureBoot enabled is fine with the pre-signed modules
nvidia-smi                                          # Quadro RTX 8000, driver 580.x, CUDA 13.0
docker info | grep -i runtimes                      # nvidia must be listed
docker run --rm --gpus all --entrypoint nvidia-smi ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16 -L      # not run for this page
```
