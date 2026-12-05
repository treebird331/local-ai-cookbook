# Inkling-2-Mini UD-Q4_K_M + DSpark on NVIDIA Quadro RTX 8000 (llama.cpp, Unsloth fork)

> **Retired from my machine on 2026-12-04.** Kept as a reference. Before deleting it I re-ran this recipe end to end: `fetch-models.sh` verified every file, `build-image.sh` rebuilt the image from the pinned source tarball without cache (same `--version` as the image I ran), and `run.sh` served it at 73.4 tokens/s decode (geometric mean of four workloads, one repetition; the recipe's figure is 72.4) with every output check passing. Replaced on this machine by [Qwen4-35B-A3B](../qwen4-35b-a3b-q5-llamacpp/README.md).

Inkling-2-Mini (Thinking Machines Lab; 26.4B parameters, 3.4B active, a looped mixture-of-experts model that runs its middle layers three times per token) at the
Unsloth dynamic Q4_K_M quantisation, served by `llama-server` from the Unsloth llama.cpp fork built for Turing (sm_75) only, with the DSpark speculative drafter, a vision
projector and a 262,144-token context on one 48 GB card. It was the daily-driver LLM on the author's RTX 8000 from 2026-11-26 to 2026-12-04.

Inkling-2-Mini has no counterpart recipe on the Arc Pro B70. Qwen3.8-27B, the other LLM on this card: [qwen3.8-27b-q6-llamacpp](../qwen3.8-27b-q6-llamacpp/README.md).

| Result (RTX 8000, 2026-11-26, one slot, see Expected results) | Value |
|---|---|
| Decode, geometric mean of four agent-style workloads, DSpark n=3, measured at `-ub 2048` (the recipe runs `-ub 4096`; decode not measured there) | 72.4 tok/s (52.5 without the drafter, 1.38x) |
| Prefill at 4K / 32K / 128K / 255K prompt, `-ub 4096` | 1,391 / 1,308 / 952 / 703 tok/s |
| Decode at 32K / 128K / 255K depth (context sweep: `-c 262144`, `-ub 4096`, no drafter) | 49.4 / 35.4 / 22.3 tok/s |
| Decode at 32K / 128K / 256K depth (KV-depth sweep: `-c 524288`, f16 KV, no drafter) | 48.7 / 33.2 / 21.8 tok/s |
| Context | 262,144 tokens (the model supports up to 1M; not tested here) |
| VRAM | 33,748 MiB used with this recipe's container running (one `nvidia-smi` reading, 2026-12-03); see Expected results for the controlled runs |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Unsloth llama.cpp fork, release `b12676-mix-c32dcc8` (upstream tag b12676, fork commit `6a74164b3`), built for `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 12.8.1, GCC 14 | the fork has the looped-layer support and the DSpark drafter; mainline did not fit 262K when I tested (see Tried and rejected) |
| Weights | `Inkling-2-Mini-UD-Q4_K_M.gguf`, 16,610,544,608 bytes | decode ties NVFP4 and beats UD-Q8_K_XL (53.57 tok/s without the drafter vs 53.09 and 44.0), and it was fastest on my agent benchmark (different drafter settings, see Expected results); KL divergence 0.0036 against UD-Q8_K_XL |
| Drafter | `dspark-Inkling-2-Mini-Q8_0_Old.gguf` with `--spec-type draft-dspark --spec-draft-n-max 3`, drafter fully on the GPU (`--spec-draft-ngl all`) | n=3 beat n=2 (68.2) and n=5 (69.6) at temperature 1.0 |
| Vision | `--mmproj mmproj-F16.gguf` | F16, not BF16: Turing has no BF16 |
| Context | `-c 262144` | my choice; f16 KV at `-c 524288` also fit (see Expected results) |
| KV cache | `-ctk f16 -ctv f16 -ctkd f16 -ctvd f16` | q8_0 KV decoded 5-10% slower up to 256K depth and prefilled 6-29% slower, and the VRAM it saves was not needed |
| Batch | `-b 4096 -ub 4096` | 6-12% faster prefill than 2048 for about 2.3 GiB more VRAM |
| Offload / attention | `-ngl all -fit off -fa on` | whole model on the card; llama.cpp's own flash attention runs on Turing |
| Slots | `--parallel 1 --kv-unified` | one user; not A/B-tested for this model |
| Host prompt cache | `--cache-ram 8192 --ctx-checkpoints 8` | KV costs 32 KiB per token (half of the Qwen3.8 recipe), so 8 GiB holds about what 16 GiB held there. Keep checkpoints non-zero. |
| Sampling | `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0` | temperature 1.0 with no truncation, as in my notes for this model |
| Reasoning | `--jinja --reasoning-effort medium` | server default when a request sends none; the template's own default is `high` |
| Bind | container `--host 0.0.0.0`, published as `127.0.0.1:8080` | no authentication; the container is the only thing that sees the wide bind |
| Container | `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges`, models mounted read-only | the server has no authentication; the less it can do the better |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75), 47.27 GiB visible; nothing else on the card |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, NVIDIA driver 580.178.04, nvidia-container-toolkit 1.20.2 ([hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md)). Install steps: [driver 580 and Secure Boot](../../hardware/quadro-rtx-8000.md#driver-580-and-secure-boot), [container toolkit and Docker GPU access](../../hardware/quadro-rtx-8000.md#nvidia-container-toolkit-and-docker-gpu-access). The results below were measured on this host; the Linux kernel build used on 2026-11-26 was not recorded (7.0.0-43 today). |
| GPU runtime | inside the image (CUDA 12.8.1); the host needs only the driver and the container toolkit |
| Disk | 16.4 GiB for the three model files (17,652,171,328 bytes). The built image is 2.51 GB download (content) size and about 4.33 GB unpacked (6.84 GB disk usage minus content, `docker image ls` on 2026-12-03; the containerd store keeps both). The build cache and the base images it pulls (CUDA devel, Node 24) are not measured. |
| RAM | 32 GB; the 8 GiB host prompt cache (`--cache-ram`) lives in host RAM |
| Build time | about 29.5 min for the server image at `BUILD_JOBS=4` on this host (2026-11-25, from the build log); about 51 min including the extra tools target I also built |
| Network | Hugging Face and GitHub downloads, plus the base images (Docker Hub) and npm packages during the build |

## Model

| Item | Value |
|---|---|
| GGUF repository | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), revision `8078d149286eec7193795413b9e0643da6d11fa1` (the repository head on 2026-12-03) |
| Base model | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab, released 2026-11-20 per its model card) |

| File | Bytes | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_M.gguf` | 16610544608 | `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae` |
| `mmproj-F16.gguf` | 639348160 | `3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f` |
| `dspark-Inkling-2-Mini-Q8_0_Old.gguf` | 402278560 | `2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773` |

All three hashes and sizes match both the Hugging Face tree at the pinned revision (read 2026-12-03) and the files that were on my disk when I measured. Naming caution: the repository's own drafter README at that
revision describes the 0.40 GB drafter under a different file name than the one the tree lists, so confirm size and hash, not the name.

## Step 0: download

```bash
./fetch-models.sh ./models
```

[`fetch-models.sh`](fetch-models.sh) downloads the three files at the pinned revision (resumable) and verifies the sha256 of each.

## Step 1: build

The fork's release tarball is third-party and is downloaded, not stored here: [release b12676-mix-c32dcc8](https://github.com/unslothai/llama.cpp/releases/tag/b12676-mix-c32dcc8),
asset `llama.cpp-source-b12676-mix-c32dcc8.tar.gz`, sha256 `fb7f8d52f33202895aefe61612eb500dff7dd11b0f608eda828f1e19f4abdfb9` (the hash GitHub lists for the asset, read 2026-12-03; it is the hash of the file I built from).
The commit itself cannot be fetched (it is a CI-only ref), which is why the build starts from the release tarball.

The only change to the fork's `.devops/cuda.Dockerfile` is [`cuda-sm75.patch`](cuda-sm75.patch): a `BUILD_JOBS` build argument instead of `-j$(nproc)`, because nvcc uses 1-3 GB per job and an unbounded
build can run a 32 GB host that also serves a model out of memory. The patch is MIT (a diff against an MIT file of upstream llama.cpp).

```bash
./build-image.sh ./build          # downloads, verifies, patches, builds the server target (BUILD_JOBS=4 by default)
```

| Build setting | Value |
|---|---|
| Target | `server` (the Dockerfile's server-only image) |
| `CUDA_DOCKER_ARCH` | 75 (Turing only; the default builds every architecture) |
| Base images | `nvidia/cuda:12.8.1-devel-ubuntu24.04` to build, `nvidia/cuda:12.8.1-runtime-ubuntu24.04` to run, `node:24` for the web UI (all from the Dockerfile's defaults) |
| Check | the script ends with `llama-server --version`, which must print build 12676, commit 6a74164b3 |

- Not yet run from a fresh clone of this repository. The build I measured was run by hand on 2026-11-25 with the same inputs and arguments; its Dockerfile also carried a second `tools` stage (perplexity and `llama-bench`, used for the
  quantisation comparison below) that is not needed to serve. I checked on 2026-12-03 that `cuda-sm75.patch` applies cleanly to the Dockerfile in the tarball (`patch` exit 0) and that the result matches the Dockerfile I built from except for that extra stage.
- The script fails early with a hint when `docker`, `curl`, `tar`, `patch` or `sha256sum` is missing, when the Docker daemon is not reachable, and when the tarball hash does not match.

## Step 2: run

```bash
MODELS=./models ./run.sh
```

[`run.sh`](run.sh) holds the full `docker run`. [`llama-inkling.service`](llama-inkling.service) is an example systemd user unit around it (simplified: mine also checks which card is in the slot and alerts on failure).

- The `docker run` is the one I run, with three changes for this repository: a neutral `--alias`, the model files flat in one folder, and `--user "$(id -u):$(id -g)"` instead of a fixed uid. I did not re-run it after those changes.
- Check readiness with `curl -s http://127.0.0.1:8080/health`.
- Do not run another GPU workload at the same time; one model fills the card. Back serving after a media job stops it took about 37 s with the Qwen3.8 recipe; not measured for this one.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "reasoning_effort": "low",
  "max_tokens": 1024
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible; llama.cpp ignores the `model` field |
| Context | 262144 | equal to `-c`; clients that do not auto-detect must be told |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0.0 to 0.99; an unknown string returned HTTP 500 | it renders as 0 / 0.2 / 0.7 / 0.99 for none / low / medium / xhigh in the template (smoke test, 2026-11-26) |
| `none` is not off | `none` still thinks about 60 tokens | never cap `max_tokens` tiny. The model card says the same: minimum effort does not fully disable reasoning. |
| Thinking toggle | the template ignores Qwen's `enable_thinking` | use `reasoning_effort` |
| Tool calls | single, parallel and multi-turn calls worked, with `arguments` as a string in the history | checked 2026-11-26 through an agent CLI |
| Role names | do not put "gpt-5" or "codex" in the model name or alias your client shows | the client I use then sends `role: developer`, which this template rejected (HTTP 500) |
| Output limits | set a limit on output tokens and agent turns | the model card warns about long, repetitive reasoning loops |

### If you use Hermes Agent

Add the server as a custom OpenAI-compatible provider: base URL `http://127.0.0.1:8080/v1`, context length 262144, temperature 1.0, top_p 1.0, and set a top-level `reasoning_effort` explicitly
(`medium` for the main model, `low` for auxiliary calls): it outranks `chat_template_kwargs`, and an unset effort falls back to the server's `medium`. Declare the model vision-capable to send images as pixels.

## Expected results

All runs: this host (i7-12700F, 32 GB), RTX 8000, driver 580.178.04, image `local/llama-cpp-unsloth:b12676-mix-c32dcc8-sm75`, `-c 262144`, f16 KV, one slot, production sampling, 2026-11-26 (UTC). Method: client-side, from a tuning harness of my own
that is not published ([METHODOLOGY.md](../../METHODOLOGY.md) describes the other suites; this one is described here). Repetitions: 2 per workload for the drafter grid, 1 for the screens and the context sweep.

| Measure | Value | Conditions |
|---|---|---|
| Decode, 4-workload geometric mean, no drafter | 52.48 tok/s | batch 2048, UD-Q4_K_M; code rewrite 52.2, log extraction 48.1, nested JSON tool call 54.2, reasoning 55.9 |
| Decode, same, DSpark n=3 | 72.41 tok/s (1.38x) | code 81.4, log extraction 71.7, tool call 65.2, reasoning 72.2; draft acceptance 0.879; quality checks 2/2 on every workload |
| Card power and temperature, the six agent-benchmark runs | 217 to 226 W mean board power per run, peak 81 to 83 C | sampled during the runs; idle power not measured |
| Decode, DSpark n=2 / n=5 | 68.23 / 69.57 tok/s | same grid |
| Decode, n-gram speculation alone (two settings) | 59.27 and 66.90 tok/s | the second one failed one of two checks on log extraction; n-gram wins only on code rewrites (107 and 145 tok/s) |
| Decode, n-gram plus DSpark n=3 | 68.62 tok/s | below DSpark alone |
| Prefill at 4K / 32K / 128K / 240K / 255K, `-ub 4096` | 1,391 / 1,308 / 952 / 727 / 703 tok/s | one request per depth, cold |
| Prefill, same, `-ub 2048` | 1,240 / 1,196 / 888 / 687 / 666 tok/s | |
| Decode at 4K / 32K / 128K / 240K / 255K depth, no drafter, `-ub 4096` | 53.8 / 49.4 / 35.4 / 23.2 / 22.3 tok/s | context sweep, `-c 262144`, 256 decode tokens |
| Decode at 4K / 32K / 128K / 256K depth, no drafter, f16 KV, `-c 524288` | 54.7 / 48.7 / 33.2 / 21.8 tok/s | KV-depth sweep, 256 decode tokens; the prompt is partly served from the prompt cache, so its prefill figures are not comparable with the context sweep |
| Decode at 500K depth, no drafter, `-c 524288` | 11.9 tok/s | f16 KV; the same run with q8_0 KV: 12.5 |
| VRAM, no drafter, `-ub 2048`, `-c 262144` | 26,940 to 26,956 MiB (peak so far, read across the sweep) | context sweep to 255K prompt |
| VRAM, no drafter, `-ub 4096` | 29,252 MiB peak | |
| VRAM, DSpark n=3, `-ub 2048` | 29,860 MiB | |
| VRAM, f16 KV, `-c 524288` | 36,162 MiB | q8_0 KV: 28,268 MiB |
| VRAM, production command (`-ub 4096` + DSpark n=3) | 33,748 MiB | one `nvidia-smi` reading of the running container on 2026-12-03, not a controlled run |
| Quality against UD-Q8_K_XL | KL divergence 0.003633, same top token 97.26%, perplexity +0.31% | 40 chunks of 512 tokens (wikitext-2), 2026-11-26; NVFP4: 0.003537, 97.44%, +0.04% |

My own agent benchmark (a log-analysis task of about 120K tokens, run through an agent CLI and graded 0-100; not published), two repetitions each, 2026-11-26:

| Variant | Wall time (2 runs) | Score |
|---|---|---|
| UD-Q4_K_M + DSpark n=3 (this recipe) | 42.9 s and 56.0 s (median 49.5 s) | 100 and 100 |
| NVFP4 (ggml-org) + DSpark n=5 | 63.9 s and 84.0 s (median 74.0 s) | 100 and 100 |
| UD-Q8_K_XL, no drafter | 64.3 s and 73.6 s (median 69.0 s) | 100 and 100 |
| For reference: the [Qwen3.8-27B recipe](../qwen3.8-27b-q6-llamacpp/README.md), run on 2026-11-14 | 93.2 s median (two runs) | 100 and 100 |

The three variants used different drafter settings, and the batch size in force for these runs was not recorded, so this compares three setups, not three quantisations alone.

- Not measured: concurrency (the recipe is one slot), idle power, load time, a retrieval ("needle") test I would stand behind (the depth runs carry a needle flag whose test I did not re-check, so I make no recall claim), context above 524,288.
- Raw data is not published.

## Tried and rejected

| Tried | Result |
|---|---|
| Mainline llama.cpp (`ghcr.io/ggml-org/llama.cpp:server-cuda` as of 2026-11-25, build 12723, image digest `sha256:2855fd7d0f5781e289a8108c3abd0744d19621314641b97421c038be836ed373`) | at `-c 262144` it asked for a 102 GB compute buffer (dense relative-bias attention), so 262K was impossible. At `-c 32768`: 39.28 tok/s decode geometric mean (vs 53.57 on the fork), 194 tok/s prefill at 32K (vs 1,195), 31,382 MiB VRAM, one failed quality check out of four. That image was created 2026-11-25 06:07 UTC; the upstream changes aimed at this, [#33053](https://github.com/ggml-org/llama.cpp/pull/33053) and [#33063](https://github.com/ggml-org/llama.cpp/pull/33063), were merged on 2026-11-25 and 2026-11-26. I have not re-tested a newer mainline. |
| ggml-org NVFP4 quantisation ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)) | ties on speed (53.09 tok/s without a drafter, 70.8 with DSpark n=3), KL divergence marginally better (0.003537); slower on my agent benchmark (see above, different drafter setting) |
| UD-Q8_K_XL (the near-lossless reference) | 44.0 tok/s without a drafter, 932 tok/s prefill at 32K, 32,668 MiB; bf16 tensors run as FP32 on Turing. DSpark n=3 added 3.5% (46.24 tok/s) and the run failed one of two checks on log extraction. |
| q8_0 KV cache | see At a glance; VRAM is not the limit up to `-c 524288` |
| DSpark n=2 and n=5 | 68.2 and 69.6 tok/s vs 72.4 for n=3 |

Not tested here: vLLM, SGLang and TokenSpeed (my notes say their Inkling recipes need native NVFP4 or MXFP8 kernels, Hopper or Blackwell; I did not try them on Turing). Also not tested, because the whole model sits on the card: partial CPU offload (upstream reports with garbage output or NaN: [#32778](https://github.com/ggml-org/llama.cpp/issues/32778), [#32710](https://github.com/ggml-org/llama.cpp/issues/32710), both used `--n-cpu-moe`),
and `--reasoning-budget` ([#32836](https://github.com/ggml-org/llama.cpp/issues/32836): upstream reports the budget re-arms on each thinking block). I did not try either, so I make no claim about them.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A compute buffer of about 102 GB is requested at start with `-c 262144`, or the load aborts | that is what the mainline build I tried did (see Tried and rejected); use the fork image from Step 1. Newer mainline builds with the upstream changes [#33053](https://github.com/ggml-org/llama.cpp/pull/33053) and [#33063](https://github.com/ggml-org/llama.cpp/pull/33063) are untested here. |
| HTTP 500 on a request | an unknown `reasoning_effort` string, or "gpt-5"/"codex" in the model name your client sends (the template rejects `role: developer`) |
| Very short answers, or an answer cut off in the thinking | `max_tokens` too small: even `reasoning_effort: none` thinks about 60 tokens |
| Container exits at start with a CUDA or driver error | check the host driver and `nvidia-container-toolkit`, and that Docker knows the `nvidia` runtime (`--gpus all` needs it): see [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md); `--gpus all` needs it |
| The build is killed for lack of memory | nvcc uses 1-3 GB per job and my notes warn that more than 4 jobs risk running the 32 GB host out of memory (I did not record an actual out-of-memory build): lower `BUILD_JOBS` |
| The host runs out of RAM and the server is killed | the prompt cache lives in host RAM, so `--cache-ram` is the setting that scales its share (lowering it was not tested). Keep `--ctx-checkpoints` at 1 or more. |

## Sources and credits

| What | Link |
|---|---|
| Runtime | [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) release `b12676-mix-c32dcc8` (MIT), a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) |
| Quantised weights and the DSpark drafter | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (Unsloth) |
| Base model | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab) |
| Upstream issues and pull requests | [#33053](https://github.com/ggml-org/llama.cpp/pull/33053), [#33063](https://github.com/ggml-org/llama.cpp/pull/33063), [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) (DSpark support, mainline), [#32778](https://github.com/ggml-org/llama.cpp/issues/32778), [#32710](https://github.com/ggml-org/llama.cpp/issues/32710), [#32836](https://github.com/ggml-org/llama.cpp/issues/32836) |
| CUDA base images | [NVIDIA CUDA images](https://hub.docker.com/r/nvidia/cuda) |

Own measurements: the 2026-11-26 tuning runs and agent benchmark, the 2026-11-25 build, and the 2026-12-03 checks, all by the author.
