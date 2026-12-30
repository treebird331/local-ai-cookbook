# Basalt v0.12.0 on one NVIDIA Blackwell card

[Basalt](https://github.com/jesdga95/basalt) (MIT, by Jesús Gulfo) is a CUDA inference engine for Blackwell cards with an OpenAI-compatible server. The Basalt recipes in this repository share this page:
the install, the client settings and two measurement traps. It runs only on Blackwell (compute capability 12.x), so none of this applies to the Quadro RTX 8000.

It is a young project with one main author. I run it on loopback only.

## Requirements

| Part | Value |
|---|---|
| OS | Linux x64 with glibc 2.38 or newer. Used here: Ubuntu 24.04. The release does not start on Ubuntu 22.04 |
| Driver | 580 or newer. Used here: 580.196.07 and 595.91.07. Basalt's documentation warns that 615 drivers before 615.71.09 make every reply loop |
| cuBLAS 13 | not in the release; see below |
| Python | 3.12 to 3.14; the packages go into `.venv` inside the Basalt folder |
| FFmpeg libraries | only for video input |
| Disk | about 0.5 GB for Basalt, 2.2 GB for the CUDA package below (Basalt only needs its cuBLAS, 0.6 GB) |

## Install

cuBLAS, from NVIDIA's package repository (Ubuntu 24.04). My test machines also had the CUDA compiler and development packages; with only cuBLAS on the library path, all three RTX 5080 recipes still started.

```bash
KEY=/usr/share/keyrings/nvidia-cuda.gpg
REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
sudo curl -fsSL -o "$KEY" "$REPO/cuda-archive-keyring.gpg"
echo "deb [signed-by=$KEY] $REPO/ /" | sudo tee /etc/apt/sources.list.d/cuda.list
sudo apt-get update && sudo apt-get install -y --no-install-recommends cuda-libraries-13-4=13.4.3-1
```

Then Basalt itself:

```bash
./install.sh
```

It installs into `runtimes/basalt/basalt`, where every recipe looks for it. For another place, pass a folder here and set `BASALT` for `run.sh`.

[`install.sh`](install.sh) downloads the v0.12.0 release (commit `09a63c28`) and the `uv` package manager, checks both sha256 sums, installs the nine Python packages the release pins, and runs `basalt doctor`. Nothing is compiled. The last line should be `basalt doctor: no problems found`.

## Client settings

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| Model name | what `GET /v1/models` returns |
| Thinking off | `"chat_template_kwargs": {"enable_thinking": false}`. Qwen4 then does not think at all; Muse Glimmer 1.5 and Mistral 5 Nano still think briefly (about 20 to 65 tokens for one sentence) |
| Limit the thinking | `"reasoning_budget_tokens": N` |
| Output limit | leave room: Basalt reserves part of `max_tokens` for the answer and closes the thinking when its share is used up |
| Images | the usual `image_url` message part |

## Two traps when you measure it

1. **Don't measure with `--prompt-cache 0`.** With the cache off, Basalt reads the whole prompt again when it closes the thinking. On a client-side clock that pause looks like slow decoding.
   Mistral 5 Nano at 128K seemed to write at about 50 tok/s; the engine was really writing at about 200. With the default cache the client measured 222.
   To keep repeated prompts from being answered from the cache, put a random string at the start of each prompt instead.
2. **Compare what the reply contains, not only its speed.** Drafting is much faster on text that repeats the prompt. Code rewriting ran two to three times as fast as tool calls in the main run of every Basalt recipe here; without drafting both run at the same speed.
