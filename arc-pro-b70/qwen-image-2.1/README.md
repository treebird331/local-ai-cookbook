# Qwen-Image-2.1 on Intel Arc Pro B70 (ComfyUI, INT8)

Qwen-Image-2.1 text-to-image and image editing, run as INT8 ConvRot weights in a ComfyUI container built on the same pinned torch-XPU image as the
vLLM recipe. The stock ComfyUI path with no precision flags was the fastest configuration tested.

Same model on the other card: [Qwen-Image-2.1 on the Quadro RTX 8000](../../quadro-rtx-8000/qwen-image-2.1/README.md) (bf16 weights in FP16 with INT8 attention).

| Result (warm service, November 2026) | Seconds |
|---|---|
| Turbo, 1024x1024, 8 steps | 12.1-15 |
| Turbo, 2048x1152, 8 steps | 22-24 |
| Full, 1024x1024, 40 steps | 51 (76 for the first job after start) |
| Full, 2528x1696, 40 steps | 197 |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Weights | INT8 ConvRot: `qwen_image_2.1_int8_convrot` and `qwen_image_2.1_turbo_int8_convrot` (6.76 GiB each) | fits the 32 GB card together with the encoder |
| Compute | ComfyUI default on XPU, no precision flag | the stock path works and was the fastest tested |
| Text encoder | `qwen3vl_8b_int8_convrot` | |
| VAE | `qwen_image_2.1_vae_bf16` | |
| Sampler | KSampler `euler` / `simple`, cfg 1.0; full model 40 steps, turbo 8 steps | the graphs of the Intel-XPU reference repository |
| ComfyUI | commit `0f74f7fb9f83a78bf46188fd4fd53e6bc44c1ae8` (v0.37.0) | the commit validated on a B70 by that repository |
| torch | 2.13.0+xpu (with torchvision 0.28.0+xpu, torchaudio 2.11.0+xpu) | comes with the base image |
| Transparency | no flag: write in the prompt that the image is RGBA with a transparent background and one isolated subject | |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB, about 30.3 GiB usable; no other GPU workload at the same time (the vLLM recipe alone fills 31.7 GiB) |
| Host | Ubuntu 26.04, Linux 7.0.0-42 or 7.0.0-43 (in-tree `xe` driver), Docker 29, 32 GB RAM ([hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| GPU runtime | inside the image |
| Disk | about 22.9 GiB for the four model files, pinned base image 4.65 GB download / about 13.8 GB unpacked; the built image is 5.93 GB / about 16.0 GB unpacked (measured 2026-12-03; `docker image ls` shows 21.9 GB disk usage because the containerd store keeps both copies) |
| Build time | not measured |

## Model

| Item | Value |
|---|---|
| Repository | [`Comfy-Org/Qwen-Image-2.1`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), revision `aacf31a6d48e707f352ecba714cee0680da3479b` |
| Base model | [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) |

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` | 7256783064 | `cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d` |
| `diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` | 7256787829 | `8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c` |
| `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 9350798360 | `8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f` |
| `vae/qwen_image_2.1_vae_bf16.safetensors` | 675509688 | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` |

## Step 0: download

```bash
./fetch-models.sh      # into ./models, resumable, verifies sha256 of every file
./workflows/fetch-workflows.sh
```

[`fetch-models.sh`](fetch-models.sh) reads the expected hashes from the Hugging Face tree API for the pinned revision. The workflows are
third-party and are downloaded, not stored here: see [workflows/README.md](workflows/README.md).

## Step 1: build

[`Dockerfile`](Dockerfile): base = the pinned vLLM XPU image (it already carries torch 2.13.0+xpu and the Intel compute runtime), plus ComfyUI at the pinned
commit. A constraints file keeps the XPU torch build; an unpinned resolve could pull a CPU or CUDA wheel.

```bash
docker build -t qwen-image-xpu:local --build-arg COMFY_COMMIT=0f74f7fb9f83a78bf46188fd4fd53e6bc44c1ae8 .
```

Do not add `chmod -R` on the virtual environment to the Dockerfile: on overlayfs it copies the whole 18 GB venv into a new layer.

## Step 2: run

```bash
mkdir -p models output input state
docker run --rm --init --name qwen-image -p 127.0.0.1:8188:8188 \
  --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -v /dev/dri:/dev/dri:ro \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output":/data/output \
  -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  qwen-image-xpu:local
```

- The arguments come from the Dockerfile `CMD`; there are no extra flags.
- Loopback only: ComfyUI has no authentication. Reach it by SSH tunnel; never publish the port wider.
- The container runs as an unprivileged user with a read-only root file system, no capabilities and read-only models. `output`, `input` and `state` must be writable by that user.
- Stop any other GPU workload first (for example the vLLM recipe): one model fills the card.

## Step 3: use it

```bash
./generate.py "a lighthouse at dusk, oil painting" --turbo --size 1024x1024
./generate.py "a lighthouse at dusk, oil painting" --size 2048x1152          # full model, 40 steps
./generate.py "change the sky to sunrise" --edit input/photo.png --turbo     # edit
```

[`generate.py`](generate.py) fills one of the two graphs (model file, prompt, size, seed, steps), queues it on the server, waits, and prints the output path.
The web UI is on the same port (`http://127.0.0.1:8188`).

| Setting | Full | Turbo |
|---|---|---|
| Model file | `qwen_image_2.1_int8_convrot` | `qwen_image_2.1_turbo_int8_convrot` |
| Steps | 40 | 8 |
| Sampler / scheduler / cfg | euler / simple / 1.0 | euler / simple / 1.0 |

Full versus turbo at 2528x1696 with the same seed: full is more natural with cleaner sign text; turbo over-sharpens.

## Expected results

Warm service (the server was already up and the models loaded). The first job after a start also loads the model from disk.

| Mode | Size | Steps | Seconds, project sheet (November 2026) | Seconds, gpubench median 2026-11-13 |
|---|---|---|---|---|
| turbo | 1024x1024 | 8 | 15.0 | 12.1 |
| turbo | 1024x1024 | 4 | not measured | 7.1 |
| turbo | 1328x1328 | 8 | not measured | 17.1 |
| turbo | 2048x1152 | 8 | 24.0 | 22.1 |
| turbo | 2048x2048 | 8 | 41 | 41.1 |
| turbo | 2528x1696 | 8 | 44 | not measured |
| full | 1024x1024 | 40 | 51.1 (75.6 for the first job after start) | 51.1 |
| full | 1328x1328 | 40 | not measured | 76.2 |
| full | 2048x1152 | 40 | 99 | 99.3 |
| full | 2048x2048 | 40 | 189-200 | 189.4 |
| full | 2528x1696 | 40 | 197 | not measured |
| edit, turbo | 1024x1024 | 8 | 17 | 17.1 |

- The 1024x1024 rows and turbo 2048x1152 of the project sheet are dated 2026-11-11; the other sheet rows were measured in the same week, and the day for each is not recorded.
- Method: [METHODOLOGY.md](../../METHODOLOGY.md).

Not measured: GGUF or other quantisations on this card, batch sizes above 1, power for this workload.

## Tried and rejected

| Tried | Result |
|---|---|
| Any other precision or quantisation on the B70 | not tried. INT8 plus stock ComfyUI is the only configuration benchmarked; the reference repository lists a GGUF path that I did not test. |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Torch not compiled with CUDA` at start | this is an XPU image: it only works on an Intel GPU, not on an NVIDIA card |
| Slow or failing start while another model is loaded | another GPU workload still holds the card; stop it first. The card spills into host RAM instead of failing (see [hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| Image build pulls a CPU or CUDA torch | the constraints file is missing from the build; keep the torch pin |
| `docker build` becomes huge | a `chmod -R` on the venv in the Dockerfile: remove it |
| Edit graph cannot find the input picture | the picture must be in the folder mounted as `/data/input`; `generate.py --edit` copies it there |
| First job after start is slower | it includes loading the model from disk (76 s vs 51 s for the full model at 1024x1024) |
| Graph file missing | run `workflows/fetch-workflows.sh` |

## Sources and credits

| What | Link |
|---|---|
| Intel-XPU recipe and workflows (MIT, copyright 2026 Hygur Lab) | [hygurlabs/qwen-image-2.1-intel-arc](https://github.com/hygurlabs/qwen-image-2.1-intel-arc), commit `facb2b5066c37dad1d5ee39c42a001aba8684137`; licence read from the GitHub API on 2026-12-03 |
| Their upstream | [alesha-pro/tools](https://github.com/alesha-pro/tools/tree/main/qwen-image-2.1) (MIT, as credited by that repository) |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) |
| Weights | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), base model [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) |
| Base image | [vLLM](https://github.com/vllm-project/vllm) XPU image `vllm/vllm-openai-xpu` (Apache-2.0) |

Own measurements: the 2026-11-11 runs and the gpubench baseline of 2026-11-13, both by the author.
