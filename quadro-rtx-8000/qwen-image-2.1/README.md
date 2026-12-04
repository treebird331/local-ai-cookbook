# Qwen-Image-2.1 on NVIDIA Quadro RTX 8000 (ComfyUI, bf16 weights in FP16, INT8 attention)

Qwen-Image-2.1 text-to-image and image editing in a ComfyUI container on CUDA. On Turing (no BF16) the fast path is the unquantised bf16 weights computed in FP16, plus Comfy Kitchen's INT8 attention:
that took a 2528x1696 full-model image from 350 s to 211 s, and the INT8-weight files of the Arc Pro B70 recipe ran 2.25 times slower per step on the same torch build (3.5 times against the cu126 build; see Tried and rejected).

Same model on the other card: [Qwen-Image-2.1 on the Arc Pro B70](../../arc-pro-b70/qwen-image-2.1/README.md) (INT8 weights, a different ComfyUI image and flags).

| Result (RTX 8000, warm service, 2026-11-15) | Seconds |
|---|---|
| Turbo, 1536x1024, 8 steps | 13.1 |
| Turbo, 2048x1152, 8 steps | 21.0 |
| Full, 1024x1024, 40 steps | 45.1 |
| Full, 2528x1696, 40 steps | 211.3 |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Weights | unquantised bf16: `qwen_image_2.1_bf16` and `qwen_image_2.1_turbo_bf16` (13.25 GiB each) | the INT8 ConvRot files are computed in FP32 on Turing (log: `manual cast: torch.float32`) and were 2.25 times slower per step on the same torch build |
| Compute | `--fp16-unet` | Turing has fast FP16 tensor cores and no BF16; Qwen-Image did not overflow in FP16 (50-55 dB PSNR against an FP32 render on 3 prompts, up to 2560x2560). The log must say `model weight dtype torch.float16, manual cast: None`. |
| Attention | `--use-ck-attention` (Comfy Kitchen INT8) | 2528x1696, 40 steps: 350 s to 211 s; turbo 2048x1152: 30 s to 21 s. The picture is the same by eye (45 dB PSNR against FP16 attention for the full model, 29-35 dB for turbo). Needs the cu130 torch build. |
| Text encoder | `qwen3vl_8b_int8_convrot` (8.71 GiB) | the same file as on the B70 |
| VAE | `qwen_image_2.1_vae_bf16` | unchanged |
| Sampler | KSampler `euler` / `simple`, cfg 1.0, denoise 1.0; full 40 steps, turbo 8 | the graphs of the Intel-XPU reference repository (third party, fetched) |
| Memory mode | ComfyUI default (dynamic) | everything fits 48 GB: peak 26.0 GiB at 2528x1696 |
| ComfyUI | commit `0f74f7fb9f83a78bf46188fd4fd53e6bc44c1ae8` (v0.37.0) | the commit validated on a B70 by that repository; the same commit runs here |
| torch | 2.13.0+cu130 (torchvision 0.28.0, torchaudio 2.11.0), comfy-kitchen 0.2.35 | cu130 enables the Comfy Kitchen CUDA kernels |
| Not used | `--fast fp16_accumulation` | 8% faster but the picture drifted (35 dB); see Tried and rejected |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75); no other GPU workload at the same time |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, driver 580.178.04 (CUDA 13.0 wheels need 580 or newer), nvidia-container-toolkit 1.20.2 ([hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md)). Measured on this host; the kernel build used on 2026-11-15 was not recorded. |
| Disk | 35.8 GiB for the four model files (38,486,869,280 bytes). The built image is 7.95 GB download (content) size and about 12.85 GB unpacked (20.8 GB disk usage minus content, `docker image ls` on 2026-12-03; the containerd store keeps both). The pinned base image is 2.62 GB / about 4.43 GB (7.05 GB disk usage). |
| RAM | 32 GB |
| Build time | not measured |

## Model

| Item | Value |
|---|---|
| Repository | [`Comfy-Org/Qwen-Image-2.1`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), revision `aacf31a6d48e707f352ecba714cee0680da3479b` |
| Base model | [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) |

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/qwen_image_2.1_bf16.safetensors` | 14230280616 | `89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc` |
| `diffusion_models/qwen_image_2.1_turbo_bf16.safetensors` | 14230280616 | `8b74237a7f505773e2c66726fa696444b4c704585c93a347cff9044937f7914a` |
| `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 9350798360 | `8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f` |
| `vae/qwen_image_2.1_vae_bf16.safetensors` | 675509688 | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` |

The text encoder and VAE are the same files, with the same hashes, as in the B70 recipe; if you use both, hard-link them. The two bf16 diffusion files exist only in this recipe.

## Step 0: download

```bash
./fetch-models.sh      # into ./models, resumable, verifies sha256 of every file
./workflows/fetch-workflows.sh
```

[`fetch-models.sh`](fetch-models.sh) reads the expected hashes from the Hugging Face tree API for the pinned revision. The workflows are third-party and are downloaded, not stored here:
see [workflows/README.md](workflows/README.md).

## Step 1: build

[`Dockerfile`](Dockerfile): base = the pinned llama.cpp CUDA server image (Ubuntu 24.04, Python 3.12.3), plus ComfyUI at the pinned commit in a venv with torch 2.13.0+cu130 held by a constraints file.

```bash
docker build -t qwen-image-cuda:cu130 .
```

- `TORCH_DISABLE_NATIVE_JIT=1` is required on this slim base: without it Qwen-Image's text encoder crashed with "Failed to find C compiler", because torch compiles some ops through Triton at run time and the base has no gcc.
- Do not add `chmod -R` on the venv: on overlayfs it copies the whole venv into a new layer.
- Not yet rebuilt from a fresh clone of this repository. The Dockerfile here is a cleaned copy of the one I built and ran on 2026-11-14 (same base digest, commit, torch pins and `ENV`; comments rewritten and `ARG` order and quoting tidied, and the stale
  comment about cu126 was removed). Check the base pulls first: `docker pull ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16` (I confirmed the digest resolves on 2026-12-03).

## Step 2: run

```bash
mkdir -p models output input state
docker run --rm --init --name qwen-image -p 127.0.0.1:8188:8188 --gpus all \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output":/data/output \
  -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  qwen-image-cuda:cu130 \
  --listen 0.0.0.0 --port 8188 --disable-auto-launch \
  --user-directory /data/user --temp-directory /tmp/comfy \
  --output-directory /data/output --input-directory /data/input \
  --fp16-unet --use-ck-attention
```

- Arguments after the image replace the Dockerfile `CMD`, so the full list is repeated; `--fp16-unet --use-ck-attention` are the two additions.
- Ready when `curl -s 127.0.0.1:8188/system_stats` answers (about 8 s). The container log must show the FP16 line quoted in At a glance.
- Loopback only: ComfyUI has no authentication. Reach it by SSH tunnel; never publish the port wider.
- The container runs as an unprivileged user with a read-only root file system, no capabilities and read-only models. `output`, `input` and `state` must be writable by that user.
- Stop any other GPU workload first (for example the LLM recipes): one model fills the card.
- If you pass `--extra-model-paths-config`, put it last on the line (it takes several values).

## Step 3: use it

```bash
./generate.py "a lighthouse at dusk, oil painting" --turbo --size 1024x1024
./generate.py "a lighthouse at dusk, oil painting" --size 2528x1696          # full model, 40 steps
./generate.py "change the sky to sunrise" --edit input/photo.png             # edit
```

[`generate.py`](generate.py) fills one of the two graphs (model file, prompt, size, seed, steps), queues it on the server, waits, and prints the output path. The web UI is on the same port (`http://127.0.0.1:8188`).

| Setting | Full | Turbo |
|---|---|---|
| Model file | `qwen_image_2.1_bf16` | `qwen_image_2.1_turbo_bf16` |
| Steps | 40 | 8 |
| Sampler / scheduler / cfg | euler / simple / 1.0 | euler / simple / 1.0 |

| Sizes measured | Square | Horizontal | Vertical | Cinematic |
|---|---|---|---|---|
| Turbo | 1024x1024 | 1536x1024 | 1024x1536 (not timed) | 2048x1152 |
| Full (native) | 2048x2048 | 2528x1696 | 1696x2528 (not timed) | 2560x1440 |

Edit renders about 1 MP whatever `--size` says (the edit graph has no size input). Check that a result is not black or flat: a flat picture would mean FP16 overflowed.

## Expected results

Host: i7-12700F, 32 GB, RTX 8000, driver 580.178.04, 2026-11-15 (UTC), image `qwen-image-cuda:cu130`, flags as in Step 2, one fixed prompt and seed. Wall clock from queueing the graph to the saved file, one run per row
(the ETA calibration run). Method: [METHODOLOGY.md](../../METHODOLOGY.md) lists the rules; this run was a single pass per size, not a median.

| Mode | Size | Steps | Seconds | Seconds per step | VRAM peak |
|---|---|---|---|---|---|
| turbo | 1024x1024 | 8 | 18.1 (first job after the container started, includes warm-up) | 0.71 | 21.4 GiB |
| turbo | 1536x1024 | 8 | 13.1 | 1.29 | 23.1 GiB |
| turbo | 2048x1152 | 8 | 21.0 | 2.0 | 23.9 GiB |
| full | 1024x1024 | 40 | 45.1 | 0.95 | 22.6 GiB |
| full | 2048x2048 | 40 | 207.3 | 4.95 | 25.9 GiB |
| full | 2528x1696 | 40 | 211.3 | 5.05 | 26.0 GiB |
| full | 2560x1440 | 40 | 175.2 | 4.18 | 25.4 GiB |
| edit, full model, about 1 MP | 1248x832 from a 3:2 picture | 40 | 71 | 1.42 | not read |

- The edit row is from 2026-11-14, before INT8 attention was turned on, so it is an upper bound; a warm turbo edit is not measured.
- A warm turbo 1024x1024 time with INT8 attention is not measured: the only such run was the first job in its container. A run on 2026-11-15 without INT8 attention measured 15.0 s warm.
- The first job after a switch between turbo and full may include loading that model's 13 GiB file; the raw data does not separate it.
- Time formula, fit to these runs (megapixels MP): `steps x (0.82 MP + 0.084 MP^2) + 12` seconds.
- Largest size tried: 2560x2560 with the full model, 6 steps (a test length, not a recommended one), without INT8 attention: 112 s, 28.7 GiB peak, picture not flat (pixel standard deviation 32-35).

Cross-card, for orientation only (different weights, flags and images; B70 numbers are medians or single runs as stated on that page): turbo 1024x1024 12.1-15 s warm on the B70 vs 15.0 s warm on this card without INT8 attention;
full 2528x1696 is 197 s on the B70 vs 211 s here. The RTX 8000 is not faster at every size.

Not measured: batch sizes above 1, power and temperature for this workload, GGUF or other quantisations on this card, CUDA INT8 weights with FP16 compute.

## Tried and rejected

| Tried | Result |
|---|---|
| INT8 ConvRot weights, default FP32 compute (the B70 recipe's files) | 3.11 s/step at 1024x1024 (cu126 torch, 10 steps) against 0.89 s/step for bf16 weights in FP16 (cu130); on the same cu130 torch the INT8 files ran at 2.0 s/step, so 2.25x slower there. 2026-11-15. |
| INT8 weights with `--fp16-unet` | 2.0 s/step, the same as without the flag: ComfyUI still cast to FP32 (log: `manual cast: torch.float32`), so FP16 compute needs the bf16 files |
| bf16 weights, FP32 compute | 4.89 s/step at 1024x1024 (68.1 s for 10 steps) |
| bf16 weights, `--bf16-unet` | 5.0 s/step; Turing has no BF16 |
| torch cu126 instead of cu130 | works, no Comfy Kitchen kernels: INT8 weights 42.1 s vs 27.1 s at 1024x1024, 10 steps |
| FP16 attention (no `--use-ck-attention`) | works: 2528x1696, 40 steps took 350 s vs 211 s; 2048x1152 turbo 30.1 s vs 22.0 s |
| `--fast fp16_accumulation` | 47-48 s vs 51-52 s for the full model at 1024x1024 (about 8% faster), but the picture drifted (35 dB PSNR against the standard path); not used |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Failed to find C compiler` from the text encoder | `TORCH_DISABLE_NATIVE_JIT=1` is missing from the image; keep the `ENV` line |
| Black or flat pictures | FP16 overflow. Not seen with Qwen-Image in my runs (the H3 models do overflow; see their recipes). Drop `--fp16-unet` to compute in FP32 (about 5.5 times slower per step in two measured pairs); I did not test that with INT8 attention. |
| Slow steps, log says `manual cast: torch.float32` | the INT8 or bf16 file is running in FP32: check `--fp16-unet` and that you use the bf16 diffusion files |
| `Torch not compiled with CUDA`, or no GPU in the container | the host driver or `nvidia-container-toolkit` is missing, or `--gpus all` was left out: see [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |
| The image build pulls a CPU torch | the constraints file is missing from the build; keep the torch pin |
| `docker build` becomes huge | a `chmod -R` on the venv in the Dockerfile: remove it |
| Edit graph cannot find the input picture | the picture must be in the folder mounted as `/data/input`; `generate.py --edit` copies it there |
| Graph file missing | run `workflows/fetch-workflows.sh` |

## Sources and credits

| What | Link |
|---|---|
| Intel-XPU recipe and workflows (MIT, copyright 2026 Hygur Lab) | [hygurlabs/qwen-image-2.1-intel-arc](https://github.com/hygurlabs/qwen-image-2.1-intel-arc), commit `facb2b5066c37dad1d5ee39c42a001aba8684137`; licence read from the GitHub API on 2026-12-03 |
| Their upstream | [alesha-pro/tools](https://github.com/alesha-pro/tools/tree/main/qwen-image-2.1) (MIT, as credited by that repository) |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) |
| Comfy Kitchen (INT8 attention kernels, Apache-2.0, GitHub API 2026-12-03) | [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) |
| Weights | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), base model [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) |
| Base image | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA server image (MIT) |

The client script and the Dockerfile are original (MIT, [LICENSE-CODE](../../LICENSE-CODE)).
Own measurements: the 2026-11-14 and 2026-11-15 runs, by the author.
