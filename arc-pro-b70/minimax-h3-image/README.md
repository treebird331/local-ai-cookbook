# MiniMax-H3-Image on Intel Arc Pro B70 (ComfyUI, INT8, two-step)

A 33B-parameter image model (pruned INT8 ConvRot, 19.5 GiB) with a Qwen3-VL-32B text encoder (25.3 GiB), run in ComfyUI on one 32 GB card. The two parts do
not fit together, so every prompt runs in two steps: encode, free the card, then sample. A custom node bridges the two steps.

Same model on the other card: [MiniMax-H3-Image on the Quadro RTX 8000](../../quadro-rtx-8000/minimax-h3-image/README.md).

| Result (warm service, 2026-11-11) | Encode + image |
|---|---|
| 2048x2048 (4 MP) | 20 s (INT8 encoder) + 36 s |
| 4096x4096 (16 MP) | 13 s (NVFP4 encoder) + 97 s |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Image model | `minimax_h3_image_pruned_int8_convrot` (19.5 GiB) | the w4a8 file (11.7 GiB) was slower here (5.6 vs 3.5 s/step, 4-bit is emulated on XPU) and less faithful; bf16 (37.5 GiB) does not fit |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot` (25.3 GiB, 20 s per prompt) by default; `..._nvfp4_awq` (14.6 GiB, 14 s, emulated) optional | NVFP4 gives a different picture for the same seed; no clear quality loss in one sample |
| VAE | `minimax_h3_image_vae_fp16` | the only option |
| Two-step run | encode -> `POST /free` repeatedly until at least 26 GiB are free -> sample | encoder + model = 45 GiB, more than the 30.3 GiB usable; past the limit the `xe` driver spills to host RAM instead of failing |
| Memory mode | `--gpu-only` (in the Dockerfile `CMD`) | without it, freeing the encoder parked 25 GiB in host RAM and the container was OOM-killed |
| Container RAM cap | `--memory 26g --memory-swap 26g` | backstop only |
| Sampler | KSampler `euler` / `simple`, cfg 1.0, 6 steps, negative = `ConditioningZeroOut` | the model is distilled for 6 steps; no CFG, no negative prompt |
| ComfyUI | commit `6e8488ef986067631e9c86e2a14360644b105663` (v0.45.2) | has the MiniMax H3 nodes (needs 0.45.0 or newer) |
| Sizes | multiples of 32, 512 to 6272 per side, at most 16.8 MP; default 2048x2048 | the model is tuned for 4 MP and up; 16 MP was measured, larger is untested |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB, about 30.3 GiB usable; nothing else on the card |
| Host | Ubuntu 26.04, Linux 7.0.0-42 or 7.0.0-43 (in-tree `xe`), Docker 29, 32 GB RAM; available host RAM never fell below 9.9 GB during the measured runs; leave similar headroom ([hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| GPU runtime | inside the image |
| Disk | about 46 GiB for the default files (about 61 GiB with the NVFP4 encoder), pinned base image 4.65 GB download / about 13.8 GB unpacked; the built image (shared by the H3 image and video recipes) is 6.14 GB / about 16.4 GB unpacked (measured 2026-12-03; `docker image ls` shows 22.5 GB disk usage because the containerd store keeps both copies) |
| Build time | not measured |
| Network | Hugging Face downloads: one stream ran at 13-36 MB/s, one stream per file in parallel about 125 MB/s |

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

## Step 0: download

```bash
./fetch-models.sh        # core: model, INT8 encoder, VAE (about 46 GiB)
./fetch-models.sh all    # also the NVFP4 encoder (about 61 GiB)
```

[`fetch-models.sh`](fetch-models.sh) downloads into `./models` in parallel, resumes partial files, and verifies the sha256 that Hugging Face lists for the pinned revision.

## Step 1: build

[`Dockerfile`](Dockerfile): the pinned vLLM XPU image as base (torch 2.13.0+xpu and the Intel compute runtime), plus ComfyUI v0.45.2.

```bash
docker build -t h3-image-xpu:local --build-arg COMFY_COMMIT=6e8488ef986067631e9c86e2a14360644b105663 .
```

Keep the pinned base image: a rebuild needs it. The custom node ([`nodes/h3stage/__init__.py`](nodes/h3stage/__init__.py)) is mounted at run time, not baked in.

Why a custom node: stage 1 uses stock nodes (`CLIPLoader` -> `MiniMaxH3ImageConditioning` -> `SaveConditioning`). Stage 2 needs what the stock conditioning node also produces
besides the text: the empty 24-channel latent and, for edits, the reference latents. `SaveConditioning` cannot store reference latents (a list of dicts), so
`H3ImageStage2` rebuilds them from the same pictures with ComfyUI's own helpers.

## Step 2: run

```bash
mkdir -p models/embeddings output/cond input state
docker run --rm --init --name h3-image -p 127.0.0.1:8189:8188 \
  --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -v /dev/dri:/dev/dri:ro \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  --memory 26g --memory-swap 26g \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output/cond":/opt/comfyui/models/embeddings:ro \
  -v "$PWD/nodes/h3stage":/opt/comfyui/custom_nodes/h3stage:ro \
  -v "$PWD/output":/data/output -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  h3-image-xpu:local
```

- `--gpu-only` comes from the Dockerfile `CMD`.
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
| `--edit` | repeatable, at most 8 pictures; the first is `<Picture 1>` in the prompt, the next `<Picture 2>` |
| Prompts | long, concrete descriptions work best; there is no prompt expander in this setup, so the caller writes the prompt (MiniMax publishes a prompt guide on the model card) |

## Expected results

Service already up, INT8 image model, 6 steps. Method: [METHODOLOGY.md](../../METHODOLOGY.md).

| Size | Encode s | Image s | s/step | Date |
|---|---|---|---|---|
| 2048x2048 (4 MP) | 20 (INT8) / 14 (NVFP4) | 36 | 3.5 | 2026-11-11 |
| 2880x2880 (8 MP) | 11-14 (NVFP4) | 52 | 5.9 | 2026-11-11 |
| 4096x4096 (16 MP) | 13 (NVFP4) | 97 | 13 | 2026-11-11 |
| 2048x2048 edit, one picture | 25 (INT8) | 55 | 6.6 | 2026-11-11 |

gpubench medians (2026-11-13, encode included, a different prompt): 59.8 s at 4 MP, 74.6 s at 8 MP, 118.7 s at 16 MP, 63.5 s for a 2048x2048 edit.

| Other measure | Value |
|---|---|
| Service start | about 25 s; model load from disk about 35-45 s per job |
| Container RAM peak with `--gpu-only` | 6.7 GiB (22.8 GiB before the flag) |
| Host RAM available | never below 9.9 GB during the 2026-11-11 runs; H3 runs hold 14-17 GiB of host RAM through the driver in the 2026-11-13 baseline |
| GPU resets | 1 (at the OOM kill before `--gpu-only`), 0 since |

Not measured: more than one `--edit` picture, unloaded-card idle power, sizes above 16 MP.

## Tried and rejected

| Tried | Result |
|---|---|
| w4a8 image model (11.7 GiB) | 5.6 s/step vs 3.5; less faithful; deleted |
| One-step run (encoder and model loaded together) | does not fit; the driver spills into host RAM |
| No `--gpu-only` | the unloaded encoder was parked in host RAM; container OOM-killed at its 26 GiB cap (the cap worked, the box was unaffected; 1 GPU reset) |
| bf16 image model (37.5 GiB) | does not fit; not downloaded |
| GGUF | needs a third-party node and INT8 already fits; not tried |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `card not freed after the text encoder` | the `/free` call was missed or something else holds VRAM; the client re-sends `/free` every 3 s. Stop other GPU workloads. |
| Container killed at 26 GiB | `--gpu-only` is missing, so a freed model is parked in host RAM |
| Load Conditioning cannot find the file | the folder `output/cond` must be mounted at `models/embeddings`, as in the run command |
| Slow run, host RAM nearly gone | the card is over budget and spilling into host RAM; check that stage 1 really freed the card (about 26 GiB free) |
| Build pulls CPU/CUDA torch | keep the constraints file in the Dockerfile |
| `docker build` becomes huge | do not `chmod -R` the venv |
| Size refused by the client | multiples of 32, 512 to 6272 per side, at most 16.8 MP |

## Sources and credits

| What | Link |
|---|---|
| Model | [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) |
| ComfyUI repack | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) at the commit above |
| Base image | [vLLM](https://github.com/vllm-project/vllm) XPU image `vllm/vllm-openai-xpu` (Apache-2.0) |

The client script is original (MIT, [LICENSE-CODE](../../LICENSE-CODE)). The custom node adapts a few lines of ComfyUI's stock MiniMax H3 node, so it is GPL-3.0 ([LICENSE-GPL-3.0](../../LICENSE-GPL-3.0)).
Own measurements: 2026-11-11 runs and the gpubench baseline of 2026-11-13, both by the author.
