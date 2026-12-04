# MiniMax-H3 video on NVIDIA Quadro RTX 8000 (ComfyUI, INT8 weights, INT8 attention, two-step)

MiniMax H3 text-to-video and first/last-frame-to-video with sound (MP4, 24 fps, 32 kHz stereo made together with the picture), as a pruned INT8 ConvRot model
(19.5 GiB) with a Qwen3-VL-32B text encoder, in ComfyUI on one 48 GB card. On Turing the model must run in FP32 (FP16 gives NaN frames), which makes attention the bottleneck;
a small custom node that runs only attention as Comfy Kitchen INT8 cut a step from 38.3 s to 7.7 s at 864x480. Optional speed LoRAs cut 20 steps to 4 or 8.

Same model on the other card: [MiniMax-H3 video on the Arc Pro B70](../../arc-pro-b70/minimax-h3-video/README.md) (the same model file, no attention patch, the standard video VAE).

| Result (5 s clip, 24 fps, 4-step LoRA, service up, 2026-11-15) | Encode + video |
|---|---|
| 864x480 | 11 s + 59 s |
| 1344x768 | 10 s + 177 s |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Video model | `minimax_h3_fl2va_pruned_int8_convrot` (19.5 GiB) | text-to-video and first/last-frame-to-video. bf16 weights with FP16 compute gave NaN frames; the w6a8 file was 3 times slower (see Tried and rejected). |
| Compute | no precision flag (FP32) | H3 overflows in FP16 and Turing has no BF16 |
| Attention | Comfy Kitchen INT8 through the `h3attn` node, environment `H3_ATTN=ck` | attention was about 80% of a step in FP32: 38.3 s to 7.7 s per step at 864x480, 5 s. FP16 attention alone: 13.0 s per step. The INT8 attention kernel was 13-15 times faster than FP32 attention in a micro-benchmark. Needs the cu130 torch build. |
| VAEs | `minimax_h3_sol_vae_int8_convrot` and `minimax_h3_audio_vae_fp32` | Sol is MiniMax's distilled whole-clip decoder: decode 25 s to 13 s at 864x480, 5 s, and it includes the encoder, so image-to-video works. The B70 recipe uses the standard video VAE instead. |
| Speed LoRA | 4-step `fl2v_turbo_4step_v1.0_768p` (default), 8-step `fl2v_turbo_8step_v1.0`, or none (20 steps); `LoraLoaderModelOnly` strength 1.0 | step-distilled, one step count per LoRA |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq` (14.6 GiB) by default; INT8 (25.3 GiB) optional | smaller; it must be freed before the model loads |
| Two-step run | encode, then `POST /free` repeatedly until at least 42 GiB are free, then sample | the encoder and the video model are never loaded together; a one-step run was not tested on this card |
| Memory mode | ComfyUI's default dynamic VRAM, **not** `--gpu-only` | `--gpu-only` with the LoRA ran out of memory (44 GiB at 864x480); with the LoRA baked in it fit but ran 11.3 vs 7.7 s per step |
| Token cap | at most 62,000 tokens for every run | the largest clip measured (1344x768, 10 s, 61.5k tokens) peaked at 42.7 GiB of 47.27 GiB visible; it is not a known wall |
| Tokens | (w/32) x (h/32) x ((frames-1)/4 + 1); frames = n + (5 - n % 17) % 17 with n = round(secs x 24); 5 s = 124 frames, 10 s = 243 | the grid the model works on; each start/end picture costs about 9 extra latent frames in the client's estimate |
| Container RAM cap | `--memory 26g --memory-swap 26g` | backstop for the 32 GB host |
| Sampler | `SamplerCustomAdvanced`, `BasicGuider` (no CFG), `res_multistep`, `simple` | the official ComfyUI template `video_minimax_h3_t2v` |
| ComfyUI | commit `6e8488ef986067631e9c86e2a14360644b105663` (v0.45.2) | has the H3 video nodes and `attention_comfy_kitchen_int8` |
| torch | 2.13.0+cu130, comfy-kitchen 0.2.35 | the kernels need cu130 |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75); nothing else on the card |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, driver 580.178.04 (CUDA 13.0 wheels need 580 or newer), nvidia-container-toolkit 1.20.2 ([hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md)). Host RAM stayed above 20 GiB free during the 2026-11-15 runs (per my notes). Measured on this host; the kernel build was not recorded. |
| Disk | about 40.2 GiB for the default files (about 65.5 GiB with the INT8 encoder). The built image is 8.16 GB download (content) size and about 13.14 GB unpacked (21.3 GB disk usage minus content, `docker image ls` on 2026-12-03; the containerd store keeps both). The pinned base image is 2.62 GB / about 4.43 GB. |
| Build time | not measured |

## Model

| Item | Value |
|---|---|
| Repository | [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3), revision `54472221d27c695fca9621b0c3ed52f06c4af707` (ComfyUI repack) |
| Base model | [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) |

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20970379616 | `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a` |
| `vae/minimax_h3_sol_vae_int8_convrot.safetensors` | 1988306504 | `a742069ba173bc3aba64cf8d8289d073e0818f2753f2fc2768f0342645089682` |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605254808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| `loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 1956192992 | `c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc` |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1956193000 | `2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15687142551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (optional) | 27141342152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` |

The two text encoders have the same sha256 as in [the MiniMax-H3-Image recipe](../minimax-h3-image/README.md): if you use both recipes, hard-link them instead of downloading twice. The Sol VAE exists only in this recipe's list.

## Step 0: download

```bash
./fetch-models.sh        # core (about 40 GiB)
./fetch-models.sh all    # also the INT8 text encoder
```

[`fetch-models.sh`](fetch-models.sh) downloads into `./models` in parallel, resumes partial files, and verifies the sha256 that Hugging Face lists for the pinned revision.

## Step 1: build

[`Dockerfile`](Dockerfile): the pinned llama.cpp CUDA server image as base (Ubuntu 24.04, Python 3.12.3), plus ComfyUI v0.45.2 in a venv with torch 2.13.0+cu130 held by a constraints file. It is the same build as the
[MiniMax-H3-Image](../minimax-h3-image/README.md) image apart from `--gpu-only`; if you built that, tag it again instead of rebuilding.

```bash
docker build -t h3-video-cuda:cu130 .
```

- Not yet rebuilt from a fresh clone of this repository. The Dockerfile is a cleaned copy of the one I built and ran on 2026-11-14 (same base digest, ComfyUI commit and torch pins; only the comments, and the `--gpu-only` choice for the CMD, differ from the image recipe's). Check that the base pulls first:
  `docker pull ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16` (the digest resolved on 2026-12-03).
- The custom nodes are mounted at run time, not baked in:
  - [`nodes/h3vstage/__init__.py`](nodes/h3vstage/__init__.py) splits the stock `MiniMaxH3ImageToVideo` node, which encodes the prompt and builds the audio-video latent and keyframe latents in one step and so needs the encoder and the model on the card together.
    `H3VideoStage1` is its text half; `H3VideoStage2` is the other half (`SaveConditioning` cannot store keyframe latents, so they are rebuilt from the same pictures with ComfyUI's helpers). I compared it with `comfy_extras/nodes_minimax_h3.py` in the built image on 2026-12-03: the resize rules and keyframe handling are the stock node's, so it is GPL-3.0.
  - [`nodes/h3attn/__init__.py`](nodes/h3attn/__init__.py) replaces the H3 model's attention function so that, when the tensors are FP32, attention runs through Comfy Kitchen's INT8 kernel (or FP16 SDPA with `H3_ATTN=fp16`); everything else stays FP32.
    It does nothing unless `H3_ATTN` is set. It does not copy stock source lines, but it only works inside ComfyUI's process and patches its internals, so I license it GPL-3.0 as well.

## Step 2: run

```bash
mkdir -p models/embeddings output/cond input state
docker run --rm --init --name h3-video -p 127.0.0.1:8190:8188 --gpus all \
  --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges \
  --memory 26g --memory-swap 26g -e H3_ATTN=ck \
  -v "$PWD/models":/opt/comfyui/models:ro -v "$PWD/output/cond":/opt/comfyui/models/embeddings:ro \
  -v "$PWD/nodes/h3vstage":/opt/comfyui/custom_nodes/h3vstage:ro -v "$PWD/nodes/h3attn":/opt/comfyui/custom_nodes/h3attn:ro \
  -v "$PWD/output":/data/output -v "$PWD/input":/data/input -v "$PWD/state":/data/user \
  h3-video-cuda:cu130
```

- Confirm the patch is live: the container log shows `h3attn: H3 attention runs in ck, everything else unchanged`. Without it, expect about 38 s per step at 864x480 instead of 7.7.
- No `--gpu-only`, no `--fp16-*` flag.
- Stage 1 saves the conditioning into `output/cond`; the container sees it read-only as `models/embeddings`, where the Load Conditioning node looks. (`models/embeddings` is created first so the nested mount has a mount point; I did not test a fresh tree without it.)
- Loopback only: ComfyUI has no authentication. Never publish the port wider.
- Stop any other GPU workload first; one model fills the card.
- Do not raise the token cap in `h3_video.py` without re-measuring VRAM and free host RAM.

## Step 3: use it

```bash
./h3_video.py "Prompt in the layout the model expects" --size 864x480 --secs 5 --steps 4
./h3_video.py "..." --size 1344x768 --secs 5 --steps 20                 # slow, softer, more natural
./h3_video.py "... The clip ends on {END} seconds ..." --image first.png --last last.png
```

[`h3_video.py`](h3_video.py) runs the two graphs and prints the MP4 path. It refuses sizes and lengths above the token cap.

| Setting | Value |
|---|---|
| `--size` | multiples of 32, at least 320 per side, at most 1344x768 pixels (the model's native canvas) |
| `--secs` | 2 to 15 |
| `--steps` | 4 or 8 (speed LoRA) or 20 (plain model) |
| `--image` / `--last` | first / last frame; `{END}` in the prompt becomes the exact clip length |
| Prompt layout | each H3 model has an official prompt guide on its model card; it is not copied here |
| Not available as open weights | MiniMax's prompt rewriter (H3-Context-IR) and the 2K regenerate step |

## Expected results

Host: i7-12700F, 32 GB, RTX 8000, driver 580.178.04; 2026-11-15 (UTC). Service already up, INT8 model, NVFP4 encoder, INT8 attention, Sol VAE, 24 fps. Client-side wall clock from a bench runner of my own that is not
published ([METHODOLOGY.md](../../METHODOLOGY.md)); one run per row, same prompt. "Video s" is the whole sampling graph (model and LoRA load, sampling, decode, MP4); "s/step" is the sampler's progress-bar value.
VRAM is the bench runner's peak reading (47.27 GiB visible), converted from MiB.

| Clip | Steps | Encode s | Video s | s/step | VRAM peak |
|---|---|---|---|---|---|
| 864x480, 5 s | 4 | 11 | 59 | 7.7 | 27,656 MiB (27.0 GiB) |
| 864x480, 5 s | 8 | 10 | 105 | 10.0 | 27,686 MiB (27.0 GiB) |
| 864x480, 5 s | 20 | 10 | 242 | 11.0 | 26,424 MiB (25.8 GiB) |
| 864x480, 10 s | 4 | 10 | 131 | 19.0 | 31,718 MiB (31.0 GiB) |
| 864x480, 15 s (3 shots) | 4 | 11 | 227 | 34.0 | 35,712 MiB (34.9 GiB) |
| 1344x768, 5 s | 4 | 10 | 177 | 26.3 | 33,846 MiB (33.1 GiB) |
| 1344x768, 5 s | 20 | 10 | 806 | 37.4 | 32,672 MiB (31.9 GiB) |
| 1344x768, 10 s | 4 | 10 | 479 | 75.0 | 43,686 MiB (42.7 GiB) |
| 1344x768 + start picture, 5 s | 4 | 13 | 190 | 28.7 | 35,038 MiB (34.2 GiB) |
| 1344x768 + start picture, 8 s | 4 | 12 | 352 | 54.3 | 40,640 MiB (39.7 GiB) |
| 1344x768 + start and end picture, 6 s | 4 | 17 | 281 | 43.0 | 38,648 MiB (37.7 GiB) |

- Without the patch (stock FP32 attention, dynamic VRAM, the standard video VAE, 4 steps unless noted): 864x480 5 s took 254 s (38.3 s/step); with 8 steps 485 s; 864x480 10 s 865 s; 1344x768 5 s 1,321 s; 1344x768 10 s did not finish decoding (a 825 s sampling step was timed, the decode never completed).
  The plain 20-step 864x480 clip under `--gpu-only` ran at 57 s/step (1,173 s).
- Cross-card (the B70 page, 2026-11-11, encode + video): 864x480 4 / 8 / 20 steps 24 + 121, 26 + 174, 32 + 287 s there vs 11 + 59, 10 + 105, 10 + 242 here; 1344x768 4 and 20 steps 14 + 290 and 41 + 958 there vs 10 + 177 and 10 + 806 here.
- Size and time estimate for text-only clips: video seconds is about `steps x (0.675 k + 0.0187 k^2) + 10 + 0.33 k`, with k = tokens / 1000. It matches the eight text-only rows above within 1.5% (it was fitted on the 12.6k, 24.7k, 31k and 61.5k-token rows; the 15 s row, 36.9k tokens, was not in the fit). With the client's picture cost
  it over-predicts the three picture rows by 23-57%, so use it as a ceiling there.
- Quality: I compared clips by eye. The INT8-attention clips show the same scene and quality as the stock FP32 clips; frame PSNR between runs is not meaningful (17-19 dB on equal clips, because motion phase drifts) and a stock rerun is bit-identical (99 dB).
  Check: a flat or black clip (middle-frame standard deviation under 3) means FP16 crept in or the patch is off.
- Model load from disk is inside "Video s"; not separated.

Not measured: an end picture alone, 15 s clips at 1344x768 or with pictures end to end, the reference-to-video model, power and temperature for this workload, service start time, a quality metric against another renderer.

## Tried and rejected

| Tried | Result |
|---|---|
| bf16 weights with `--fp16-unet` (also with `--force-upcast-attention`) | 12.0 s/step with the 4-step LoRA against 38.3 for the INT8 file in stock attention, but NaN frames (the clip failed to encode, avcodec error 22). The bf16 file was deleted. |
| FP16 attention only (`H3_ATTN=fp16`) | works: 13.0 s/step against 7.7 for INT8 attention, at an equal look |
| w6a8 video model | 24.3 vs 7.7 s/step; deleted |
| Speed LoRA baked into the INT8 weights (a merge script of my own, not published) | the same s/step, 3 s saved per job, the clip came out blurred; deleted |
| `--gpu-only` | out of memory with the LoRA at 864x480 (about 44 GiB); with the LoRA baked in it fit but ran 11.3 vs 7.7 s/step |
| fp16 VAEs (stock or Sol) with `--fp16-vae` | 1-2 s slower than the Sol INT8 VAE |
| split and quad attention | out of memory under `--gpu-only` with the LoRA; never timed |
| One-step stock `MiniMaxH3ImageToVideo` node | not tested on this card (it needs the encoder and the model together) |
| `ref2va` (reference-to-video) model | not downloaded; the client has no option for it |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Steps take about 38 s at 864x480 | the attention patch is off: `H3_ATTN=ck` missing from the run command, or `nodes/h3attn` not mounted. The log must show the `h3attn:` line. |
| Flat or black clip, or `avcodec` error 22 when saving | FP16 compute (NaN frames): remove any `--fp16-*` flag |
| Out of memory with the LoRA | `--gpu-only` was added: remove it |
| `REFUSED ... above the 62000-token cap` | the clip is bigger than the largest measured. Use a smaller `--size` or `--secs`: 864x480 runs 15 s, 1344x768 runs 10 s (with one start picture 8 s, with two pictures 6 s were measured) |
| `card not freed after the text encoder` | something else holds VRAM, or `/free` was missed (the client re-sends it every 3 s). Stop other GPU workloads. |
| Container killed at 26 GiB | host RAM cap reached; I did not measure what fills it on this card |
| 4 and 8 steps look the same | expected on my test prompt (B70 recipe); the default is 4 |
| Load Conditioning cannot find the file | `output/cond` must be mounted at `models/embeddings` |
| No GPU in the container | the host driver or `nvidia-container-toolkit` is missing, or `--gpus all` was left out: see [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |

## Sources and credits

| What | Link |
|---|---|
| Model | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| ComfyUI repack and template graph (`video_minimax_h3_t2v`) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3); the template ships with ComfyUI |
| ComfyUI (GPL-3.0, GitHub API 2026-12-03) | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) at the commit above |
| Comfy Kitchen (INT8 attention kernels, Apache-2.0, GitHub API 2026-12-03) | [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) |
| Base image | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA server image (MIT) |

The client script is original (MIT, [LICENSE-CODE](../../LICENSE-CODE)). Both custom nodes are GPL-3.0 ([LICENSE-GPL-3.0](../../LICENSE-GPL-3.0)): `h3vstage` adapts the stock MiniMax H3 video node, `h3attn` patches ComfyUI's internals.
Own measurements: the 2026-11-14 and 2026-11-15 runs, by the author.
