# MiniMax-H3-Image on NVIDIA Quadro RTX 8000 (ComfyUI, INT8 weights, FP32 compute, two-step)

A 33B-parameter image model (pruned INT8 ConvRot, 19.5 GiB) with a Qwen3-VL-32B text encoder (25.3 GiB), run in ComfyUI on one 48 GB card. Every prompt runs in two steps: encode, free the card, then sample.
On Turing the model must run in FP32: FP16 compute produced black pictures, and the INT8 file computed in FP32 (2.4 s/step) was 6.7 times faster than the bf16 file run with `--bf16-unet` (16.0 s/step).

Same model on the other card: [MiniMax-H3-Image on the Arc Pro B70](../../arc-pro-b70/minimax-h3-image/README.md) (same weights and ComfyUI commit, a different image and memory budget).

| Result (RTX 8000, service up, 2026-11-15) | Encode + image |
|---|---|
| 2048x2048 (4 MP) | 17-20 s (INT8 encoder) + 26-27 s |
| 4096x4096 (16 MP) | 17-23 s (INT8 encoder) + 89-91 s |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Image model | `minimax_h3_image_pruned_int8_convrot` (19.5 GiB) | the fastest correct file: 2.4 s/step at 4 MP. The bf16 file (37.5 GiB) gave black pictures in FP16 and 16 s/step with `--bf16-unet`; it is deleted. |
| Compute | no precision flag (ComfyUI's default FP32 path on Turing) | H3 overflows in FP16 (black pictures) and Turing has no BF16. The log says `model weight dtype torch.bfloat16, manual cast: torch.float32`. |
| Attention | stock | Comfy Kitchen INT8 attention gave the same speed and FP16 attention was slower: images have few tokens, so attention is not the bottleneck |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot` (25.3 GiB, 17-20 s per prompt) by default; `..._nvfp4_awq` (14.6 GiB, 12 s) optional | NVFP4 encodes faster; picture quality against INT8 was not compared on this card |
| VAE | `minimax_h3_image_vae_fp16` | stock |
| Two-step run | encode, then `POST /free` repeatedly until at least 26 GiB are free, then sample | the encoder and the image model are never loaded together. Together their weights alone are 44.8 GiB of the 47.27 GiB visible (my arithmetic), against a 28.9 GiB peak with the image model only; a one-step run was not tested on this card. |
| Memory mode | `--gpu-only` (in the Dockerfile `CMD`) | an unloaded model is dropped, never parked in host RAM. This is how I run it; not A/B-tested against ComfyUI's default on this card. |
| Container RAM cap | `--memory 26g --memory-swap 26g` | an unloaded encoder must never sit in the 32 GB host's RAM; backstop only |
| Sampler | KSampler `euler` / `simple`, cfg 1.0, 6 steps, negative = `ConditioningZeroOut` | the model is distilled for 6 steps (its output heads exist for 6 only); no CFG, no negative prompt |
| ComfyUI | commit `6e8488ef986067631e9c86e2a14360644b105663` (v0.45.2) | has the MiniMax H3 nodes (needs 0.45.0 or newer); the same commit as the B70 recipe |
| torch | 2.13.0+cu130 | |
| Sizes | multiples of 32, 512 to 6272 per side, at most 16.8 MP; default 2048x2048 | the model is tuned for 4 MP and up; 16 MP was measured, larger is untested |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75); nothing else on the card |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, driver 580.178.04 (CUDA 13.0 wheels need 580 or newer), nvidia-container-toolkit 1.20.2 ([hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md)). Measured on this host; the kernel build used on 2026-11-15 was not recorded. |
| Disk | about 45.9 GiB for the default files (about 60.5 GiB with the NVFP4 encoder). The built image is 8.16 GB download (content) size and about 13.14 GB unpacked (21.3 GB disk usage minus content, `docker image ls` on 2026-12-03; the containerd store keeps both). The pinned base image is 2.62 GB / about 4.43 GB. |
| Build time | not measured |
| Network | Hugging Face downloads; one stream ran at 13-36 MB/s on the B70 recipe's host, one stream per file in parallel about 125 MB/s (same host, not re-measured for this recipe) |

## Model

| Item | Value |
|---|---|
| Repository | [`Comfy-Org/MiniMax-H3-Image`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), revision `0bb149f51e3156ed4b90dd45d5620346bfe1df8f` (ComfyUI repack) |
| Base model | [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) |

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | 20979314802 | `83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27141342152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (optional) | 15687142551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1168505312 | `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af` |

These are the same files, with the same hashes, as in the B70 recipe; if you use both recipes, or the H3 video recipe (which shares the two text encoders), hard-link them instead of downloading twice.

## Step 0: download

```bash
./fetch-models.sh        # core: model, INT8 encoder, VAE (about 46 GiB)
./fetch-models.sh all    # also the NVFP4 encoder (about 61 GiB)
```

[`fetch-models.sh`](fetch-models.sh) downloads into `./models` in parallel, resumes partial files, and verifies the sha256 that Hugging Face lists for the pinned revision.

## Step 1: build

[`Dockerfile`](Dockerfile): the pinned llama.cpp CUDA server image as base (Ubuntu 24.04, Python 3.12.3), plus ComfyUI v0.45.2 in a venv with torch 2.13.0+cu130 held by a constraints file.

```bash
docker build -t h3-image-cuda:cu130 .
```

- Not yet rebuilt from a fresh clone of this repository. The Dockerfile is a cleaned copy of the one I built and ran on 2026-11-14 (same base digest, ComfyUI commit and torch pins; comments rewritten, `ARG` order and quoting tidied, and `--gpu-only` moved into the `CMD`, where my unit passed it on the command line). Check that the base pulls first:
  `docker pull ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16` (the digest resolved on 2026-12-03).
- `TORCH_DISABLE_NATIVE_JIT=1` stays in the image: this base has no C compiler, and Triton needs one for some ops (the symptom, "Failed to find C compiler", was seen with the Qwen-Image text encoder; I did not test H3 without it).
- The custom node ([`nodes/h3stage/__init__.py`](nodes/h3stage/__init__.py)) is mounted at run time, not baked in.

Why a custom node: stage 1 uses stock nodes (`CLIPLoader` -> `MiniMaxH3ImageConditioning` -> `SaveConditioning`). Stage 2 needs what the stock conditioning node also produces
besides the text: the empty 24-channel latent and, for edits, the reference latents. `SaveConditioning` cannot store reference latents (a list of dicts), so
`H3ImageStage2` rebuilds them from the same pictures with ComfyUI's own helpers. I compared the node with `comfy_extras/nodes_minimax_h3.py` in the built image on 2026-12-03: it repeats the body of
`MiniMaxH3ImageConditioning.execute` and calls its helpers, so it is GPL-3.0 (see Sources and credits).

## Step 2: run

```bash
mkdir -p models/embeddings output/cond input state
docker run --rm --init --name h3-image -p 127.0.0.1:8189:8188 --gpus all \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  --memory 26g --memory-swap 26g \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output/cond":/opt/comfyui/models/embeddings:ro \
  -v "$PWD/nodes/h3stage":/opt/comfyui/custom_nodes/h3stage:ro \
  -v "$PWD/output":/data/output -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  h3-image-cuda:cu130
```

- `--gpu-only` comes from the Dockerfile `CMD`. Do not add a precision flag (`--fp16-unet` gives black pictures).
- Stage 1 saves the conditioning into `output/cond`; the container sees that folder read-only as `models/embeddings`, which is where the Load Conditioning node looks. (`models/embeddings` is created first so the nested mount has a mount point; I did not test a fresh tree without it.)
- Loopback only: ComfyUI has no authentication. Never publish the port wider.
- Stop any other GPU workload first; one model fills the card.

## Step 3: use it

```bash
./h3_image.py "A long, concrete description: subject, setting, light, lens, mood" --size 2048x2048
./h3_image.py "Change the coat to red" --edit photo.png --size 2048x2048        # <Picture 1> in the prompt
./h3_image.py "..." --enc nvfp4 --size 4096x4096
```

[`h3_image.py`](h3_image.py) runs the two graphs (encode, free until 26 GiB are free, sample), prints the PNG path, and removes the temporary conditioning and copied inputs.

| Setting | Value |
|---|---|
| Steps | fixed at 6 (distilled); no CFG, no negative prompt |
| `--edit` | repeatable, at most 8 pictures; the first is `<Picture 1>` in the prompt, the next `<Picture 2>`. Not tested on this card (see Expected results). |
| Prompts | long, concrete descriptions work best; there is no prompt expander in this setup, so the caller writes the prompt (MiniMax publishes a prompt guide on the model card) |

## Expected results

Host: i7-12700F, 32 GB, RTX 8000, driver 580.178.04; 2026-11-15 (UTC). Service already up, INT8 image model, INT8 encoder, 6 steps, stock attention, no precision flag. Client-side timing from a bench runner of my own that is not
published ([METHODOLOGY.md](../../METHODOLOGY.md)); 3 repetitions at 4 MP (different prompts), 1 at 8 MP, 1 to 2 at 16 MP.

| Size | Encode s | Image s | s/step | VRAM peak | Date |
|---|---|---|---|---|---|
| 2048x2048 (4 MP) | 17-20 | 26-27 | 2.4 | 27.0 GiB | 2026-11-15 |
| 2880x2880 (8 MP) | 17 | 46 | 5.2 | 27.0 GiB | 2026-11-15 |
| 4096x4096 (16 MP) | 17-23 | 89-91 | 12.2-12.4 | 28.9 GiB | 2026-11-15 |

- "Image s" is the wall clock of the sampling graph; it exceeds 6 x s/step by about 12 s, which is model load, loading the saved conditioning and the VAE decode (not separated in the data).
- The VRAM peak is set by the text-encoder step at small sizes (the encoder file is 25.3 GiB) and by the image step at 16 MP.
- Check: a black picture is a ~13 KB PNG (pixel standard deviation under 3); it means FP16 compute crept in.
- Cross-card (the B70 page, 2026-11-11, different prompts): 2048x2048 encode + image 20 + 36 s there vs 17-20 + 26-27 s here; 4096x4096 13 (NVFP4) + 97 s there vs 17-23 + 89-91 s here.

Not measured: image edits on this card (the client supports them with the same graphs, but no RTX edit run is in my records, so edit timing and edit quality are unmeasured), more than one `--edit` picture, sizes above 16 MP,
service start and model load time, unloaded-card idle power, picture quality of the NVFP4 encoder against INT8.

## Tried and rejected

| Tried | Result |
|---|---|
| bf16 image model with `--fp16-unet` | black pictures (mean and standard deviation 0) at every size; 40-41 s at 4 MP and 99 s at 16 MP, 38-40 GiB peak. The file (37.5 GiB) was deleted. |
| bf16 image model with `--bf16-unet` | 16.0 s/step at 4 MP (120 s) against 2.4 for the INT8 file: 6.7 times slower (the log shows bf16 weights cast to FP32) |
| INT8 image model with `--fp16-unet` | 2.4 s/step, the same as without the flag (the log still shows `manual cast: torch.float32`) |
| FP16 attention patch (a custom node, bench only) | slower: 30 s at 4 MP and 145 s at 16 MP, against 27 s and 89 s |
| Comfy Kitchen INT8 attention patch (the same node, bench only) | the same speed as stock (27.2 s at 4 MP, 90.6 s at 16 MP). The video recipe uses this node; for images attention is not the bottleneck. |
| NVFP4 text encoder | encodes in 12 s against 17-20 s; I did not compare pictures |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Black pictures | FP16 compute: remove `--fp16-unet` or any other precision flag. The log must say `model weight dtype torch.bfloat16, manual cast: torch.float32`. |
| `card not freed after the text encoder` | the `/free` call was missed or something else holds VRAM; the client re-sends `/free` every 3 s. Stop other GPU workloads. |
| Container killed at 26 GiB | `--gpu-only` is missing, so a freed model is parked in host RAM |
| Load Conditioning cannot find the file | the folder `output/cond` must be mounted at `models/embeddings`, as in the run command |
| No GPU in the container, or `Torch not compiled with CUDA` | the host driver or `nvidia-container-toolkit` is missing, or `--gpus all` was left out: see [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |
| Build pulls a CPU torch | keep the constraints file in the Dockerfile |
| `docker build` becomes huge | do not `chmod -R` the venv |
| Size refused by the client | multiples of 32, 512 to 6272 per side, at most 16.8 MP |

## Sources and credits

| What | Link |
|---|---|
| Model | [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) |
| ComfyUI repack | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) at the commit above |
| Base image | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA server image (MIT) |

The client script is original (MIT, [LICENSE-CODE](../../LICENSE-CODE)). The custom node adapts the body of ComfyUI's stock MiniMax H3 image-conditioning node, so it is GPL-3.0 ([LICENSE-GPL-3.0](../../LICENSE-GPL-3.0)).
Own measurements: the 2026-11-14 and 2026-11-15 runs, by the author.
