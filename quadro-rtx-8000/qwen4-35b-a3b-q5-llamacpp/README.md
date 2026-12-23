# Qwen4-35B-A3B UD-Q5_K_XL + n-gram/MTP speculation on NVIDIA Quadro RTX 8000 (llama.cpp)

Qwen4-35B-A3B (Qwen; a 35B mixture-of-experts model with about 3B active parameters, vision, 1,048,576-token native context) at the Unsloth dynamic Q5_K_XL quantisation,
served by `llama-server` from llama.cpp master with four local patches (a fused-Q copy route for quantized KV on Turing, with a column cap), built for Turing (sm_75) only, with n-gram plus the model's own MTP head as speculative decoding, a vision projector and a 655,360-token (640K)
context on one 48 GB card. Status: final for this machine (updated 2026-12-13). It is the default LLM on the author's RTX 8000 (2026-12-04 to 2026-12-22, on mainline b12973 with 311,296 context until 2026-12-13, and again since 2026-12-23). [Muse Glimmer 1.5 30B](../muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md) and [Mistral 5 Nano](../mistral-5-nano-mxfp4-llamacpp/README.md) took its place for two days; on 2026-12-23 all three passed the same agent tasks and Qwen4 was the fastest on each; the December A/B behind every setting is in [EVALUATION.md](EVALUATION.md).
The full A/B behind every setting is in [EVALUATION.md](EVALUATION.md); the model against every other local model I ran is in [../../comparisons/local-llm-comparison.md](../../comparisons/local-llm-comparison.md).

| Result (RTX 8000, settled configuration 2026-12-13 unless labelled; one slot, see Expected results) | Value |
|---|---|
| Decode, geometric mean of four agent-style workloads, ngram-mod 24/48/96 + MTP draft 1 + `-bs` | 167.07 tok/s (81.19 without speculation, 2.06x); code rewrite 548.7, log extraction 117.8, tool call 102.1, reasoning 118.0 (5 reps each) |
| Prefill at 32K prompt (cold) | 2,463 tok/s with speculation heads loaded (tune harness; f16 same-build 2,488; 2,226 on b12973) |
| Decode at depth (with spec, standing metric) | 89.3 / 79.9 / 71.0 tok/s at 32K / 128K / 256K (pooled, 8 reps per depth); 65.2 / 55.0 / 54.1 at 400K / 612K / 635K |
| Context | 655,360 tokens (640K; the model's native maximum is 1,048,576; 720,896 runs out of memory on its first deep request, 688,128 leaves 906 MiB free text-only, no image) |
| VRAM | 46,616 MiB idle; 47,352 MiB peak with a 599,470-token prompt and a 2048x2048 image (1,800 MiB free of 49,152); text-only deep peak 47,316 MiB |
| Agent log bench, effort low | score 100, median 29.3 s (28.4, 29.3, 38.5) — b12973 era, not re-run on the settled configuration |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | llama.cpp master `m42db93ea2bf0` + local patches 01–04 ([patches/](patches/)), built for `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 12.8.1 base image; images `local/llama-cpp:m42db93ea2bf0-fusedcap-sm75` and `local/llama-cpp-tools:m42db93ea2bf0-fusedcap-sm75` | the fused-Q route makes q8_0 KV decode at f16 speed on Turing (see EVALUATION appendix); was mainline release b12973 until 2026-12-13 |
| Weights | `UD-Q5_K_XL`, 2 splits (unsloth repository, revision `85a5118`): about 26,150 MiB (25.5 GiB) of weights on the GPU (split 1 is 26,549 MiB minus the token embedding of about 400 MiB, which stays in RAM) plus a 15.4 GB (15,360,344,256 bytes) Q5_1 n-gram table | quality knee: top-1 vs BF16 94.20% (Q4_K_M 93.20%, Q6_K_XL 94.52%) for 2,376 MiB (2.3 GiB) less VRAM than Q6 (45,578 vs 43,202 MiB); on my agent logs Q5 and Q6 are within noise |
| N-gram ("engram") table | split 2, system RAM, default `--lazy-mode auto` (memory-mapped; the server reads about 140 MB of it) | in VRAM it costs 14,648 MiB (14.3 GiB, the whole table; measured on UD-Q4_K_XL) for +1.2% decode and no window above 131K loads |
| Speculation | `--spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 96 --spec-draft-n-max 1` plus `-bs`; the MTP head is embedded in the GGUF, no `-md` | 167.07 tok/s geo-mean vs 81.19 without on the settled build (142.45 vs 78.10 on b12973); deeper MTP was slower on every workload in the grids I ran (UD-Q4_K_XL, MTP alone: depth 2 114.07 > 3 105.83 > 4 91.51 tok/s; UD-Q6_K_XL: n-gram + MTP 2 141.49 > n-gram + MTP 3 128.48; Q5 was run only as production vs none, 142.45 vs 78.10) |
| Vision | `--mmproj mmproj-F16.gguf` | F16, not BF16: Turing has no BF16 |
| Context | `-c 655360` | my choice (2026-12-13): measured idle 46,616 MiB and a 47,352 MiB peak with a 599,470-token prompt plus a 2048x2048 image (1,800 MiB free, gate 1,536); 720,896 runs out of memory, 688,128 leaves 906 MiB free text-only. Was `-c 311296` on b12973/f16 (2.8 GiB free at peak) |
| KV cache | `-ctk q8_0 -ctv q8_0` | on the patched build q8_0 decode is within 1.3% of f16 (spec −0.5/+0.3/−1.1% at 32K/128K/256K; no-spec −1.3/−1.0/−0.9% at 0/131K/262K; pooled geo ratio 0.9957, 95% CI [0.9396, 1.0517]) and prefill within 1.6% (−1.0/−1.6/−0.9% at 32K/128K/256K); on unpatched b12973 it was 11–27% slower (see EVALUATION) |
| Batch | `-b 4096 -ub 4096` | `-ub 2048` frees 2,012 MiB at 262K on f16; `-ub 8192` measured +3.4 to +4.7% cold prefill at 128K/256K on both KV types but does not fit at 655,360 context |
| Offload / attention | `-ngl all -fit off -fa on` | whole model on the card (except the n-gram table and the token embedding, which stay in RAM) |
| Slots | `--parallel 1 --kv-unified` | one user |
| Host prompt cache | `--cache-ram 8192 --ctx-checkpoints 8` | ESTIMATE, not probed: q8_0 KV payload is about 12–13 KiB per token (the llama-bench plateau measures 15.3 KiB per token total on q8_0, which includes non-KV growth), so a 400K-token session (where my agent compacts) is roughly 4.6–5.1 GiB, inside the 8 GiB cap if the estimate holds. Keep checkpoints non-zero: 0 disabled cache reuse on an earlier model of mine (not re-tested here) |
| Sampling | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0` | the model card's thinking preset; a request can override it |
| Reasoning | `--jinja --reasoning-effort high` | what a request gets when it sends no effort; my agent sends `low` per request (log bench: `low` median 46.1 s vs `high` 53.8 s on Q6, both score 100) |
| Bind | container `--host 0.0.0.0`, published as `127.0.0.1:8080` | no authentication; the container is the only thing that sees the wide bind |
| Container | `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges`, models mounted read-only | the server has no authentication; the less it can do the better |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75): 49,152 MiB (48.0 GiB) total, 47.27 GiB visible after the driver's reserve (`nvidia-smi -q`, see the hardware page); nothing else on the card |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, nvidia-container-toolkit 1.20.2. Driver and toolkit setup: [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md). |
| Driver | measured with 580.196.07. An unattended upgrade of the NVIDIA user-space packages moved it from 580.178.04 on 2026-12-04; after such an upgrade new GPU containers fail until a reboot (a running one keeps working). |
| GPU runtime | inside the image (CUDA 12.8.1); the host needs only the driver and the container toolkit |
| Disk | 44.1 GB (41.1 GiB) for the three model files (43,198,980,896 + 899,283,200 bytes). The built image shows 6.81 GB in `docker image ls` (containerd image store; content size not recorded). Build cache and base images: not measured. |
| RAM | 32 GB; the 15.4 GB n-gram table is memory-mapped and only lightly read (about 140 MB touched during work; process RSS about 0.6 GB anon + 0.6 GB file after load); the 8 GiB host prompt cache lives in RAM |
| Build time | about 27 min for the server image at `BUILD_JOBS=4` on this host (2026-12-03/04, from the build log) |
| Load time | 20 s from the page cache (cold screen run) |
| Network | Hugging Face and GitHub downloads, plus the base images (Docker Hub) during the build |

## Model

| Item | Value |
|---|---|
| GGUF repository | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), revision `85a51187d937d87d799be9a10fa30732ee31432c` (the repository head on 2026-12-04 for the quant files; later commits touched only the licence and README) |
| Base model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Architecture | 35B mixture of experts, about 3B active per token; 40 layers = 10 x (3 Gated DeltaNet + 1 sparse-attention layer), each followed by an MoE block: 30 DeltaNet layers (a fixed-size state) and 10 sparse-attention layers (16 query heads, 2 KV heads x 256 dims); 256 experts per MoE layer, 8 routed + 1 shared |
| N-gram "engram" table | an n-gram per-layer embedding table (about 20.5B parameters in the original) at layer 2. In the Unsloth GGUFs it is split 2 (15.4 GB at Q5_1), kept in system RAM and read on demand. |
| MTP | one multi-token-prediction layer, embedded in split 1: no separate draft file |
| Vision | `mmproj-F16.gguf` (F16 because Turing has no BF16) |
| Context | 1,048,576 native |

| File | Bytes | sha256 |
|---|---|---|
| `UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` (weights + MTP head) | 27838636640 | `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` |
| `UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` (n-gram table) | 15360344256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `mmproj-F16.gguf` | 899283200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

Hashes and sizes match the files on my disk and the `x-linked-etag` / `x-linked-size` headers the Hugging Face resolve URLs returned on 2026-12-04 (checked with `curl -sI`, nothing downloaded for the check).
Split 2 must sit next to split 1 under the same name pattern: llama.cpp loads the second split by name.

## Step 0: download

```bash
./fetch-models.sh ./models
```

[`fetch-models.sh`](fetch-models.sh) downloads the three files at the pinned revision (resumable, about 44 GB), keeps the `UD-Q5_K_XL/` folder, and verifies the sha256 of each.

## Step 1: build

Source: llama.cpp master [`m42db93ea2bf0`](https://github.com/ggml-org/llama.cpp/commit/m42db93ea2bf0), cloned (not a tarball: there is no release archive for a master commit) and patched with the four local patches in [`patches/`](patches/).

| Patch | sha256 | What it does |
|---|---|---|
| `patches/01-pr31802-df5adf0.patch` | `6a2706fd4712e6ed016ebc56e7f7bf6c562cc17dc77cffbf35f2fd05bef50a68` | Derived from upstream [PR #31802](https://github.com/ggml-org/llama.cpp/pull/31802): fused-load MMA flash-attention kernels for quantized K/V (`fattn-fused-load.cuh` and friends). MIT (a diff against MIT upstream files). |
| `patches/02-turing-sync-fused.patch` | `9a711ccc9683bd783b7b55a09376502ae2a0119d006bf0ed26bf7192a1e91d4a` | Local, Turing port: restricts the fused route to q8_0 (the only quantized KV type used here) and stages K/V in two half-chunk slots. MIT. |
| `patches/03-testops-kvrows-qwen4.patch` | `c79cd3de83a9e6ae3d4a6403ef2d039f58dc6133b53527cc19c71691ff77b4d0` | Local, test-only: adds this model's kv-rows shapes to `test-backend-ops.cpp` (why the build enables tests). No serving effect. MIT. |
| `patches/04-fused-max-cols.patch` | `cd1f6106075fb06fb4004bc7afa499b8d95c5b0d705b9f895f0b021973e767fc` | Local, column cap: `GGML_CUDA_FATTN_MMA_FUSED_MAX_COLS` (default 16 total query columns per op) keeps decode and MTP verify on the fused route and sends many-column ops (ngram verify, prefill) to the copy route, which converts K/V once per op. Without the cap q8_0 cold prefill ran about 9% below f16. MIT. |

The Dockerfile is [`cuda-sm75.Dockerfile`](cuda-sm75.Dockerfile) (the upstream master `.devops/cuda.Dockerfile` plus a `BUILD_JOBS` build argument instead of `-j$(nproc)` — nvcc uses 1-3 GB per job, so an unbounded build can run a 32 GB host out of memory — a `tools` target with `llama-perplexity`, `llama-bench` and `test-backend-ops`, tests enabled, and the web-UI source copy master now needs). MIT (a modified MIT file).

```bash
./build-image.sh ./build          # clones master at the pinned commit, applies patches 01-04, builds (BUILD_JOBS=4 by default)
```

| Build setting | Value |
|---|---|
| Target | one `--target tools` compile; the server image is tagged from the tools stage's server stage. Images: `local/llama-cpp:m42db93ea2bf0-fusedcap-sm75` (`sha256:496d0cedbaf2b5ba121f00d64858092662793670bd0cccf97435860c17deae6c`) and `local/llama-cpp-tools:m42db93ea2bf0-fusedcap-sm75` (`sha256:daf087c894beeec9924270bce4eb515d58c5782923f89bc2e1b5fbacfff53814`) |
| `CUDA_DOCKER_ARCH` | 75 (Turing only; the default builds every architecture) |
| `APP_VERSION` | `m42db93ea2bf0-fusedcap-sm75` |
| Check | the script verifies the server stage (entrypoint, `llama-server` present, fused-cap symbol in the CUDA library) and ends with `llama-server --version` |

- Not yet run from a fresh clone of this repository: I built the same inputs on 2026-12-11 with the same arguments (one compile, server tagged from its stage), with paths generalised here. The four patches were applied with `patch -p1` in order and are sha256-pinned above.
- The script fails early with a hint when `docker`, `git`, `patch` or `sha256sum` is missing, when the Docker daemon is not reachable, or when a patch does not apply cleanly.

## Step 2: run

```bash
MODELS=./models ./run.sh
```

[`run.sh`](run.sh) holds the full `docker run`. [`llama-qwen4.service`](llama-qwen4.service) is an example systemd user unit around it (simplified: mine also checks which card is in the slot and alerts on failure).

- The `docker run` is the one I run, with three changes for this repository: a neutral container name and `--alias`, the model files under one folder, and `--user "$(id -u):$(id -g)"` instead of a fixed uid. The flags are the settled ones documented above (`-c 655360`, q8_0 KV, draft1ng96 + `-bs`). I did not re-run it after those changes.
- Check readiness with `curl -s http://127.0.0.1:8080/health`.
- Do not run another GPU workload at the same time; one model fills the card.
- Back serving after another GPU job stops it: not measured for this recipe.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "reasoning_effort": "low",
  "max_tokens": 2048
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible |
| Context | 655360 | equal to `-c`; clients that do not auto-detect must be told (my agent compacts at 400,000 tokens of it) |
| Model name | `qwen4-35b-a3b` (the `--alias` in `run.sh`) | my agent routes by the served alias; set `--alias` to whatever your client expects |
| `reasoning_effort` (top level of the request) | `none`, `low`, `high`, `xhigh` | server default `high` when a request sends none |
| Not accepted | `minimal`, `medium`, `max` return HTTP 400; `chat_template_kwargs` with an effort of off or none, or `enable_thinking: false`, return HTTP 500 | they conflict with the server default effort: send the effort only at the top level |
| Thinking history | `preserve_thinking` is on by default (template kwarg) | previous reasoning is sent back |
| Output budget | leave room for thinking | a cut inside the thinking leaves `content` empty |

Sampling presets (the server starts with the thinking one; a request overrides per field):

| Preset | temperature | top_p | top_k | min_p | presence_penalty | repeat_penalty | `reasoning_effort` |
|---|---|---|---|---|---|---|---|
| Thinking (server default, the model card's) | 1.0 | 0.95 | 20 | 0 | 0 | 1.0 | `low` to `xhigh` |
| Non-thinking (the model card's) | 0.7 | 0.8 | 20 | 0 | 1.5 | 1.0 | `none` |

Images are sent as pixels in the usual OpenAI `image_url` message part (the projector is loaded). Video input is not supported by this runtime in my notes (frame sampling is vLLM-only).

## Expected results

2026-12-04 runs: this host (i7-12700F, 32 GB), RTX 8000, driver 580.196.07, image `local/llama-cpp:b12973-sm75`, `-c 262144` (the 304K check ran at `-c 311296`), f16 KV, one slot, production sampling (labelled b12973 era below). Settled-configuration runs (2026-12-12/13): image `local/llama-cpp:m42db93ea2bf0-fusedcap-sm75`, q8_0 KV, draft1ng96 + `-bs`, `-b/-ub 4096` (`-c 655360` for the 640K check, `-c 311296` for the ≤256K sweeps). Method: client-side, from a tuning harness of my own that is not published
([METHODOLOGY.md](../../METHODOLOGY.md#llm-serving-metrics-rtx-8000-harness)). Tables, grids and gate: [EVALUATION.md](EVALUATION.md).

| Measure | Value | Conditions |
|---|---|---|
| Decode, 4-workload geometric mean, n-gram + MTP 2 | 142.45 tok/s | code rewrite 353.3, log extraction 99.8, tool call 95.3, reasoning 122.5; draft acceptance 0.640; 1 repetition |
| Decode without speculation | 78.10 tok/s | code 79.1, log 74.7, tool 79.3, reasoning 79.5 |
| Prefill at 32K | 2,226 tok/s | cold, no speculation, `-ub 4096` |
| Decode at 32K / 128K / 255K depth | 67.6 / 59.3 / 48.9 tok/s | UD-Q6_K_XL, n-gram + MTP 3, 2,048 decode tokens; not measured on Q5 |
| Cold prefill of a 255K prompt | 744 tok/s (about 6 min) | UD-Q6_K_XL; not measured on Q5 |
| VRAM at 262K | 43,202 MiB (peak with the grid run); 42,848 MiB in the ablation | f16 KV, n-gram + MTP 2, vision |
| 640K check (2026-12-13, `-c 655360`) | answer `990447; blue circle` (recall and image correct); cold prefill 409.0 s (1,466 tok/s); 46,616 MiB idle, 47,352 MiB peak (1,800 free); decode 65.2 / 55.0 / 54.1 tok/s at 400K / 612K / 635K depth (needle found) | one request of 599,470 tokens (filler, needle, a 2048x2048 image); q8_0 KV |
| Prefill by ctx (settled, cold) | 2,463 @32K / 2,187 @128K / 1,917 @256K tok/s (2 rounds each) vs pin f16 2,488 / 2,211 / 1,935 (−1.0 / −1.1 / −0.9%) | tune harness ctx stage |
| Decode by depth (settled, with spec) | 89.3±1.9 / 79.9±1.8 / 71.0±2.8 tok/s at 32K/128K/256K (pooled, 8 reps per depth); tg64 no-spec 84.3 / 71.8 / 64.7 at 0/131K/262K (llama-bench, 20 samples per depth) | standing metric; see EVALUATION appendix |
| Smoke (settled configuration) | 15/15 | tools, multi-turn, vision ("Red"), 2K and 32K prompts, cache reuse (cache_n 24,534 on the repeat request), decode sample 92.5 tok/s |
| 304K check (2026-12-04, `-c 311296`) | answer `854632; BLUE CIRCLE` (recall and image correct); prefill 463.9 s cold (about 653 tok/s); 45,428 MiB idle, 46,292 MiB peak of 49,152 | one request of 302,882 tokens (filler, needle at 1/3 depth, a 2048x2048 image); decode at 304K about 46 tok/s (extrapolated from 48.9 at 255K); local result directory (not published) |
| Largest `-c` that loads | 344,064 (47,646 MiB); 360,448 starts but the first request fails | f16, n-gram + MTP 2, vision |
| Load time | 20 s (cold screen), 10 s (344,064 fit run) | |
| Functional smoke (tools, multi-turn, vision, 2K and 32K prompts, cache reuse) | 15/15 | |
| Agent checks (vision, skill read, strict JSON, terminal, recall at 128K and 220K) | 6/6 | |
| Agent log bench, effort low | score 100 on 3 runs, median 29.3 s | 28.4, 29.3, 38.5 s; 2.1K to 2.8K generated tokens |
| agent-hard / agent-main | 14/14 at 7.9 s per task / 33/33 at 4.9 s per task | thinking at the server default (high) |

- Not measured: concurrency (one slot), power draw, cache reuse at the 400K compaction point (estimate only, see At a glance), the agent benchmark and log bench re-runs on the settled configuration. (Decode and prefill at 128K/256K on Q5 and needle recall at 599,470 tokens are measured above.)
- Raw data is not published.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| UD-Q4_K_M | top-1 vs BF16 93.20%; about 384K context fits (estimate) | Q4 to Q5 is the largest quality step per GB |
| UD-Q4_K_XL | top-1 vs BF16 93.20%; on my agent logs 86.55% top-1 vs Q8 (Q4_K_M: 92.54%) | worse on agent text |
| UD-Q6_K_XL | top-1 vs BF16 94.52%; validated end to end; 45,578 MiB at 262K | +2,376 MiB (2.3 GiB) for +0.1 to 0.4 pt top-1 |
| UD-Q8_K_XL | ≈55,000 MiB at 262K with speculation (estimate) | does not fit |
| q8_0 KV | on b12973: decode -11% at 32K, -27% at 128K (Q6) so rejected then; on master + fused-cap patches: decode within 1.3% of f16 (spec −0.5/+0.3/−1.1% at 32K/128K/256K; no-spec −1.3/−1.0/−0.9%) and prefill within 1.6% (−1.0/−1.6/−0.9%), pooled geo ratio 0.9957 (95% CI [0.9396, 1.0517] — includes parity), so adopted for the 640K context | slower on b12973; within 1.3% decode / 1.6% prefill on the patched build (EVALUATION appendix) |
| N-gram table in VRAM (Q5_1) | +14,648 MiB (14.3 GiB), +1.2% decode (measured on UD-Q4_K_XL) | no window above 131K fits |
| N-gram table in VRAM (IQ4_NL) | 1.1 tok/s | CUDA `get_rows` needs rows divisible by 256; the table's rows are 128 |
| MTP depth 3 / 4 | UD-Q4_K_XL, MTP alone: depth 2 114.07 > depth 3 105.83 > depth 4 91.51 tok/s, depth 3 and 4 slower on all four workloads. UD-Q6_K_XL: n-gram + MTP 2 141.49 > n-gram + MTP 3 128.48, slower on all four workloads. The Q4_K_XL winner n-gram + MTP 3 (136.73) came from a grid without n-gram + MTP 2. | slower than depth 2 |
| Reasoning effort high as the agent setting | log bench median 53.8 s with a 12K-token run (Q6); I tried `high` as my agent's setting on 2026-12-04 and reverted to `low` the same evening; no benchmark was run at `high` on Q5 | low keeps score 100 at 46.1 s on Q6 and 29.3 s on Q5 |
| `-c 344064` / `-c 360448` | 344,064 loads with 1.5 GiB free; 360,448 fails its first request | too little headroom for images; 311,296 chosen then (655,360 on q8_0 since 2026-12-13, see Expected results) |
| `-c 524288` | UD-Q4_K_XL fit ladder (n-gram + MTP 3, engram in RAM): f16 KV failed at 524,288; q8_0 KV started at 524,288 (first request not tested). Not tried on Q5. | q8_0 KV is rejected for decode speed |
| Indexer / vector-row kernel toggles for q8_0 | standing decode geo 77–79 tok/s across all toggle combinations vs 78.9 plain f16 / 79.3 plain q8_0: no lever | the q8_0 cost on the pinned master build was not in these kernels; toggles parked, not in the shipped patches |
| Mixed KV (K f16 + V q8_0, K q8_0 + V f16) | tg64 no-spec: every q8-bearing mix at or below f16f16 at depth (worst −2.1% at 262K); nominal kvdepth gains (+1.7%) were rep-count noise contradicting tg64 | no lever, and it halves the VRAM saving q8_0 gives |
| PLE (per-layer embeddings) cache modes | numerics bit-identical with the cache on or off; decode −2.1% at 262K with cache on, neutral off; no prefill gain | no lever in either mode; the PLE build is not adopted |
| `-ub 8192` at 655,360 context | +3.4 to +4.7% cold prefill at 128K/256K on both KV types (≤256K), but the activation delta (+4,714 MiB measured at small context) on the 47,352 MiB peak at 655,360 does not fit | ub4096 kept for the 640K context |
| `-c 720896` / `-c 688128` (q8_0) | 720,896: out of memory (cudaMalloc) on the first 400K request; 688,128: text-only peak leaves 906 MiB free, below the 1,536 MiB image gate | 655,360 is the largest context passing every gate including the 2048x2048 image |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| HTTP 400 on a request | `reasoning_effort` of `minimal`, `medium` or `max`: use `none`, `low`, `high` or `xhigh` |
| HTTP 500 on a request | an effort of off or none, or `enable_thinking: false`, inside `chat_template_kwargs`: send `reasoning_effort` at the top level instead |
| Very short or empty answers | `max_tokens` too small: the model thinks first, and a cut inside the thinking leaves `content` empty |
| The server starts but the first request closes the connection or runs out of memory | `-c` is too large for the free VRAM (720,896 on the settled build; 360,448 on b12973/f16): lower it; a health check alone does not show this; readiness means HTTP 200 with `"ok"` in the body, not just any response |
| Container exits at start with a CUDA or driver error | check the host driver and `nvidia-container-toolkit`, and that Docker knows the `nvidia` runtime; if the driver packages were upgraded unattended, reboot (see Requirements) |
| 1 tok/s decode after you moved the n-gram table to VRAM | the table is IQ4_NL and runs on the CPU: use a Q5_1 or larger table, or leave it in RAM |
| `--no-mmproj` seems ignored | it is, when `--mmproj` is also passed: leave `--mmproj` out |
| No buffer sizes in the log | llama.cpp b12973 prints none: measure VRAM with `nvidia-smi` |
| The build is killed for lack of memory | nvcc uses 1-3 GB per job: lower `BUILD_JOBS` |
| The host runs out of RAM and the server is killed | the prompt cache lives in host RAM, so `--cache-ram` scales its share (lowering it was not tested). The unit's `SuccessExitStatus=143` leaves exit 137 (an out-of-memory kill) counted as a failure on purpose. |
| Orphaned benchmark processes | a client killed on a time cap can leave a child querying the server: kill the whole process group |

## Sources and credits

| What | Link |
|---|---|
| Runtime | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) master `m42db93ea2bf0` (MIT) + four local patches in [`patches/`](patches/) (MIT; patch 01 derived from [PR #31802](https://github.com/ggml-org/llama.cpp/pull/31802)) |
| Quantised weights, projector and engram tables | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Unsloth); quant quality figures vs BF16 from [unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4) |
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen), [blog post](https://huggingface.co/blog/qwen4) |
| Other quant repository (read, not used) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |
| Upstream pull requests | [#33626](https://github.com/ggml-org/llama.cpp/pull/33626) (Qwen4 support, b12969), [#27742](https://github.com/ggml-org/llama.cpp/pull/27742) (qwen4exp graph), [#28770](https://github.com/ggml-org/llama.cpp/pull/28770) (CUDA sparse flash attention), [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) (fused-load MMA kernels; patch 01) |
| Serving recipes read for the request settings | [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) |
| CUDA base images | [NVIDIA CUDA images](https://hub.docker.com/r/nvidia/cuda) |

Own measurements: the 2026-12-04 onboarding runs, the 2026-12-03/04 build, and the checks on 2026-12-04, all by the author.

Local result directories (not published), under the author's RTX 8000 results folder; the onboarding folder is `20261204T163312Z-onboard-qwen4/` ("onboard" below):

| Figure group | Result directory |
|---|---|
| Quant screen (S1): decode, prefill 32K, VRAM, load, RSS | onboard `s1-screen-UD-Q4_K_M`, `-UD-Q4_K_XL`, `-UD-Q5_K_XL`, `-UD-Q6_K_XL`; `REPORT.md`, `state.json` |
| Quality (KLD, top-1 vs Q8) | onboard `s2-kld` (`KLD.md`, `kld.json`) |
| Speculation grids | onboard `s3-spec-UD-Q4_K_XL` (MTP 2/3/4, n-gram + MTP 3), `s3c-spec-UD-Q6_K_XL`, `s3d-spec-UD-Q5_K_XL` (production vs none) |
| N-gram table placement and the 524,288 fit ladder (UD-Q4_K_XL) | onboard `s4b-ram-lazy-*`, `s4b-ram-q5_1-*`, `s4b-vram-*`, `server-s4b-fit-*.log`, `REPORT.md` |
| Decode and prefill by depth, f16 vs q8_0 KV (UD-Q6_K_XL) | onboard `s5-kvdepth-UD-Q6_K_XL-*`, `s5c-kvdepth-UD-Q6_K_XL-f16-256k` |
| Context fit | onboard `s5d-fit-UD-Q6_K_XL-f16-c*` (Q6), `s5f-fit-UD-Q5_K_XL-f16-c*` (Q5) |
| VRAM ablation (UD-Q5_K_XL, 262K) | onboard `s5e-vram-UD-Q5_K_XL-262k` (`VRAM.md`) |
| Smoke | onboard `s6c-smoke-UD-Q6_K_XL.txt`, `s6d-smoke-UD-Q5_K_XL.txt` |
| Hermes checks | onboard `s6c-hermes-checks-UD-Q6_K_XL`, `s6d-hermes-checks-UD-Q5_K_XL` |
| Agent benchmark | onboard `s7-intel/agent-bench` (UD-Q6_K_XL and Inkling, S7), `s7d-agent-UD-Q5_K_XL` (UD-Q5_K_XL unit, `validate-q5.sh` stage 5) |
| Hermes log bench, UD-Q4_K_XL bring-up, no speculation | `20261204T155117Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 3 (effort not recorded) | `20261204T173705Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 2, effort high | `20261204T183703Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 2, effort low | `20261204T184355Z-bench-rtx-qwen4-effort-low` |
| Hermes log bench, UD-Q5_K_XL (production), effort low | `20261204T200517Z-bench-rtx-qwen4-effort-low` |
| 304K check (`-c 311296`, 302,882-token prompt with an image) | `20261205T0540Z-ctx304k-check` |
| q8_0 study (2026-12-10..13): master ladder, fused-cap ladder, confirm, ubiso, mixed-KV and PLE runs | subfolders of the local q8-push results folder (not published) |
| 640K check (`-c 655360`, 599,470-token prompt with an image) | `c704b-655360` in the same folder |
