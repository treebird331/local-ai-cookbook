# MiniMax-H3 video on Intel Arc Pro B70 (ComfyUI, INT8, two-step)

MiniMax H3 text-to-video and first/last-frame-to-video with sound (MP4, 24 fps, 32 kHz stereo made together with the picture), as a pruned INT8 ConvRot model
(19.5 GiB) with a Qwen3-VL-32B text encoder, in ComfyUI on one 32 GB card. The encoder and the model do not fit together, so every prompt runs in two steps. Optional speed LoRAs cut
20 steps to 4 or 8.

Same model on the other card: [MiniMax-H3 video on the Quadro RTX 8000](../../quadro-rtx-8000/minimax-h3-video/README.md) (adds an INT8 attention node and the Sol VAE).

| Result (5 s clip, 24 fps, 4-step LoRA, service up, 2026-11-11) | Encode + video |
|---|---|
| 864x480 | 24 s + 121 s |
| 1344x768 | 14 s + 290 s |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Video model | `minimax_h3_fl2va_pruned_int8_convrot` (19.5 GiB) | text-to-video and first/last-frame-to-video |
| Compute / attention | ComfyUI default on XPU, stock attention | the INT8-attention speed-up used on NVIDIA cards is CUDA-only (comfy-kitchen has no XPU backend) |
| VAEs | `minimax_h3_video_vae_int8_convrot` and `minimax_h3_audio_vae_fp32` | the "Sol" VAE was not tried on the B70 |
| Speed LoRA | 4-step `fl2v_turbo_4step_v1.0_768p` (default), 8-step `fl2v_turbo_8step_v1.0`, or none (20 steps); `LoraLoaderModelOnly` strength 1.0 | 4 and 8 steps looked alike; 20 steps is softer and more natural |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq` (14.6 GiB) by default; INT8 (25.3 GiB) optional | smaller; it must be freed before the model loads |
| Two-step run | encode -> `POST /free` repeatedly until at least 26 GiB are free -> sample | encoder + model do not fit together; past 30.3 GiB the `xe` driver spills into host RAM instead of failing |
| Memory mode | `--gpu-only` (in the Dockerfile `CMD`) | unloaded models are dropped, not parked in host RAM |
| Token caps | LoRA runs at most 32,000 tokens; 20-step runs at most 62,000; each start/end picture costs about 9 latent frames | the LoRA makes ComfyUI patch the INT8 weights on the fly and the working set spills: 1344x768 x 5 s (31k tokens) runs 7.2 GiB past the card into host RAM; the container RAM cap below is a precaution based on that measured spill |
| Tokens | (w/32) x (h/32) x ((frames-1)/4 + 1); frames = n + (5 - n % 17) % 17 with n = round(secs x 24); 5 s = 124 frames | the grid the model works on |
| Container RAM cap | `--memory 26g --memory-swap 26g` | backstop only: the driver's spill is not charged to the container |
| Sampler | `SamplerCustomAdvanced`, `BasicGuider` (no CFG), `res_multistep`, `simple` | the official ComfyUI template `video_minimax_h3_t2v` |
| ComfyUI | commit `6e8488ef986067631e9c86e2a14360644b105663` (v0.45.2) | has the H3 video nodes |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB, about 30.3 GiB usable; nothing else on the card |
| Host | Ubuntu 26.04, Linux 7.0.0-42 or 7.0.0-43 (in-tree `xe`), Docker 29, 32 GB RAM. H3 runs hold 14-17 GiB of host RAM through the driver; keep RAM free ([hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| GPU runtime | inside the image |
| Disk | about 41 GiB for the default files (about 66 GiB with the INT8 encoder), pinned base image 4.65 GB download / about 13.8 GB unpacked; the built image (shared by the H3 image and video recipes) is 6.14 GB / about 16.4 GB unpacked (measured 2026-12-03; `docker image ls` shows 22.5 GB disk usage because the containerd store keeps both copies) |
| Build time | not measured |

## Model

| Item | Value |
|---|---|
| Repository | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3), revision `54472221d27c695fca9621b0c3ed52f06c4af707` (ComfyUI repack) |
| Base model | [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) |

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20970379616 | `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a` |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2811065184 | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605254808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| `loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 1956192992 | `c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc` |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1956193000 | `2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15687142551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (optional) | 27141342152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` |

The two text encoders have the same sha256 as in [the MiniMax-H3-Image recipe](../minimax-h3-image/README.md): if you use both recipes, hard-link them instead of downloading twice.

## Step 0: download

```bash
./fetch-models.sh        # core (about 41 GiB)
./fetch-models.sh all    # also the INT8 text encoder
```

[`fetch-models.sh`](fetch-models.sh) downloads into `./models` in parallel, resumes partial files, and verifies the sha256 that Hugging Face lists for the pinned revision.

## Step 1: build

[`Dockerfile`](Dockerfile): the pinned vLLM XPU image as base, plus ComfyUI v0.45.2. It is the same as the MiniMax-H3-Image image; if you built that, tag it again instead of rebuilding.

```bash
docker build -t h3-video-xpu:local --build-arg COMFY_COMMIT=6e8488ef986067631e9c86e2a14360644b105663 .
```

The custom nodes ([`nodes/h3vstage/__init__.py`](nodes/h3vstage/__init__.py)) are mounted at run time. This recipe does not use the NVIDIA-only attention node.
The stock `MiniMaxH3ImageToVideo` node does both jobs at once (it encodes the prompt and builds the audio-video latent and keyframe latents), which needs the encoder and the model on the
card together. `H3VideoStage1` is its text half; `H3VideoStage2` is the other half (`SaveConditioning` cannot store keyframe latents, so they are rebuilt from the same pictures with ComfyUI's helpers).

## Step 2: run

```bash
mkdir -p models/embeddings output/cond input state
docker run --rm --init --name h3-video -p 127.0.0.1:8190:8188 \
  --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -v /dev/dri:/dev/dri:ro \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  --memory 26g --memory-swap 26g \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output/cond":/opt/comfyui/models/embeddings:ro \
  -v "$PWD/nodes/h3vstage":/opt/comfyui/custom_nodes/h3vstage:ro \
  -v "$PWD/output":/data/output -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  h3-video-xpu:local
```

- Stage 1 saves the conditioning into `output/cond`; the container sees it read-only as `models/embeddings`, where the Load Conditioning node looks. (`models/embeddings` is created first so the nested mount has a mount point; I did not test a fresh tree without it.)
- Loopback only: ComfyUI has no authentication. Never publish the port wider.
- Stop any other GPU workload first; one model fills the card.
- Do not raise the token caps in `h3_video.py` without re-measuring free host RAM: an over-budget spill can use a lot of host RAM (the 2026-08-14 machine-wide OOM on this card came from deep LLM contexts spilling, see the hardware page).

## Step 3: use it

```bash
./h3_video.py "Prompt in the layout the model expects" --size 864x480 --secs 5 --steps 4
./h3_video.py "..." --size 1344x768 --secs 5 --steps 20                 # slow, softer, more natural
./h3_video.py "... The clip ends on {END} seconds ..." --image first.png --last last.png
```

[`h3_video.py`](h3_video.py) runs the two graphs and prints the MP4 path. It refuses sizes and lengths above the measured token caps.

| Setting | Value |
|---|---|
| `--size` | multiples of 32, at least 320 per side, at most 1344x768 pixels (the model's native canvas; local output tops out there) |
| `--secs` | 2 to 15 |
| `--steps` | 4 or 8 (speed LoRA) or 20 (plain model) |
| `--image` / `--last` | first / last frame; `{END}` in the prompt becomes the exact clip length |
| Prompt layout | each H3 model has an official prompt guide on its model card; it is not copied here |
| Not available as open weights | MiniMax's prompt rewriter (H3-Context-IR) and the 2K regenerate step |

## Expected results

Measured 2026-11-11, 5 s clip at 24 fps, service already up, stock attention, encoder NVFP4. Method: [METHODOLOGY.md](../../METHODOLOGY.md).

| Size | Steps | s/step | Encode + video s | Past the card (spilled into host RAM) |
|---|---|---|---|---|
| 864x480 | 4 | 15.3 | 24 + 121 | 1 GiB |
| 864x480 | 8 | 14.5 | 26 + 174 | 1 GiB |
| 864x480 | 20 | 12.1 | 32 + 287 | none |
| 1344x768 | 4 | 51 | 14 + 290 | 7.2 GiB |
| 1344x768 | 8 | 52 | 16 + 503 | 7.2 GiB |
| 1344x768 | 20 | 44 | 41 + 958 | none (7.6 GiB free) |
| 1344x768, 10 s | 2 of 20 (probe) | about 115 | decode + MP4 125 s; a full 20-step run was estimated at about 41 min, not run | none (20 GB RAM free) |
| 992x992 + start picture | 4 | 50 | 52 + 296 | 9.9 GiB (4.8 GiB host RAM free at decode) |
| 864x480, 2 s | 4 | 9.2 | 14 + 78 | not read |

- About 1.2 s per step per 1,000 tokens at 12-31k tokens; per-1,000-token cost grows faster than linear (0.96 s at 12.6k, 1.42 s at 31k, 1.9 s at 61.5k without LoRA).
- The speed LoRA costs about 25% per step and removes 12 to 16 steps.
- gpubench medians (2026-11-13, encode included): 864x480 5 s 4 / 8 / 20 steps 144 / 205 / 307 s; 864x480 10 s 4 steps 248 s; 1344x768 5 s 322 / 529 / 974 s; image-to-video 896x896 5 s 4 steps 303 s. H3 runs held 14-17 GiB of host RAM through the driver and pushed swap to 8 GiB in that baseline; host RAM available dropped to 7.4 GiB.
- Model load from NVMe: about 35-45 s per job.

Not measured: end picture, start + end pictures, 15 s clips end to end, the reference-to-video model, unloaded-card idle power.

## Tried and rejected

| Tried | Result |
|---|---|
| One-step stock `MiniMaxH3ImageToVideo` node | encoder and model do not fit together |
| `ref2va` (reference-to-video) model | not downloaded; the client has no option for it |
| Sol VAE | not tried on this card |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `REFUSED ... above the ...-token cap` | the clip is bigger than what was measured safe. Use a smaller `--size` or `--secs`, or `--steps 20` (no LoRA, about twice the length fits). With one picture, 1152x640 or 896x896 run 5 s; 864x480 runs 12 s (10 s with pictures). |
| Host RAM nearly gone, swap growing | the working set is spilling past the card; do not raise the token caps |
| `card not freed after the text encoder` | something else holds VRAM, or `/free` was missed (the client re-sends it every 3 s). Stop other GPU workloads. |
| Container killed at 26 GiB | `--gpu-only` missing: a freed model was parked in host RAM |
| 4 and 8 steps look the same | expected on the test prompt; the default is 4 |
| Load Conditioning cannot find the file | `output/cond` must be mounted at `models/embeddings` |

## Sources and credits

| What | Link |
|---|---|
| Model | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| ComfyUI repack and template graph (`video_minimax_h3_t2v`) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3); the template ships with ComfyUI |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) at the commit above |
| Base image | [vLLM](https://github.com/vllm-project/vllm) XPU image `vllm/vllm-openai-xpu` (Apache-2.0) |

The client script is original (MIT, [LICENSE-CODE](../../LICENSE-CODE)). The custom nodes adapt parts of ComfyUI's stock MiniMax H3 video node, so they are GPL-3.0 ([LICENSE-GPL-3.0](../../LICENSE-GPL-3.0)).
Own measurements: 2026-11-11 runs and the gpubench baseline of 2026-11-13, both by the author.
