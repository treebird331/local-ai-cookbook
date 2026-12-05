# Qwen3.8-27B UD-Q6_K_XL + MTP on NVIDIA Quadro RTX 8000 (llama.cpp)

> **Retired from my machine on 2026-12-04.** Kept as a reference. Before deleting it I re-ran this recipe end to end: `fetch-models.sh` verified every file, the pinned image digest pulled, and `run.sh` served it at 62.5 tokens/s decode (geometric mean of four workloads, one repetition; the recipe's figure is 68.4) with every output check passing. Replaced on this machine by [Qwen4-35B-A3B](../qwen4-35b-a3b-q5-llamacpp/README.md).

Qwen3.8-27B at the Unsloth dynamic Q6_K_XL quantisation (23.56 GiB), served by mainline `llama-server` (CUDA) with speculative decoding (n-gram plus a multi-token-prediction head),
a vision projector, f16 KV cache and the model's full 262,144-token context on one 48 GB card. Decode went from 20.6 to 68.4 tok/s (geometric mean of four workloads) through speculation tuning.
It was the daily-driver LLM on the author's RTX 8000 from 2026-11-14 to 2026-11-26; [Inkling-2-Mini](../inkling-2-mini-q4-llamacpp/README.md) replaced it.

Same model on the other card: [Qwen3.8-27B GPTQ-INT4 + MTP3 on the Arc Pro B70](../../arc-pro-b70/qwen3.8-27b-gptq-int4-vllm/README.md) (a different quantisation, runtime and context; the numbers are not comparable).

| Result (RTX 8000, 2026-11-14, one slot) | Value |
|---|---|
| Decode, geometric mean of four agent-style workloads | 68.38 tok/s with speculation, 20.6 without (3.3x) |
| Prefill at 32K / 128K / 255K prompt | 590 / 359 / 238 tok/s |
| Decode at 32K / 128K / 255K depth, no speculation | 19.5 / 15.7 / 12.4 tok/s |
| Context | 262,144 tokens (the model's native window), no YaRN |
| VRAM | 45,410 MiB (44.3 GiB) peak over the context sweep, of 47.27 GiB visible |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | `ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16` (build 12359, commit b1b770d90, CUDA, Ubuntu 24.04) | pinned by digest; the `server-cuda` tag has moved since (a newer build now carries it), so re-tune after any change |
| Weights | `Qwen3.8-27B-UD-Q6_K_XL.gguf`, 25,299,061,664 bytes (23.56 GiB; 22.58 GiB on the GPU, the token embeddings stay in host RAM) | Q6 over Q5 was my choice; UD-Q5_K_XL measured 73.4 tok/s in the same tuning (see Tried and rejected) |
| Context | `-c 262144` (the GGUF's `qwen35.context_length`), no YaRN | the native window fits with f16 KV |
| KV cache | `-ctk f16 -ctv f16 -ctkd f16 -ctvd f16` | q8_0 KV saves 6.1 GiB, which was not needed, and decoded 8-34% slower at 32K to 255K depth |
| Offload / attention | `-ngl all -fit off -fa on` | whole model on the card; llama.cpp's own flash attention runs on Turing |
| Slots | `--parallel 1 --kv-unified` | one slot won the concurrency stage (8 mixed tasks in 213.8 s); four slots with speculation ran out of VRAM or lost quality |
| Batch | `-b 2048 -ub 2048` | tuned |
| Speculation | `--spec-type ngram-mod,draft-mtp --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 --spec-draft-n-max 5 --spec-draft-p-min 0.5` | winner of a 17-candidate grid: 68.38 tok/s vs 52.23 for MTP5 alone and 20.6 for none |
| MTP head | `--spec-draft-model MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-draft-ngl all` | the Unsloth GGUF carries no MTP tensors; the head is a separate file |
| Vision | `--mmproj mmproj-Qwen3.8-27B-F16.gguf` | F16, not BF16: Turing has no BF16 |
| Host prompt cache | `--cache-ram 16384 --ctx-checkpoints 8` | a 190K-token session survived an interleaved short request (see Expected results). Keep checkpoints non-zero. |
| Sampling | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0` | Qwen3.8's thinking-mode preset |
| Reasoning | `--jinja --reasoning-effort medium` | the template defaults to `xhigh` when a request sends nothing (3-5x slower with no better answers in my probes); legal levels are low, medium, xhigh |
| Bind | container `--host 0.0.0.0`, published as `127.0.0.1:8080` | no authentication |
| Container | `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges`, models mounted read-only | the server has no authentication |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75), 47.27 GiB visible; nothing else on the card |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29.1.3, NVIDIA driver 580.178.04, nvidia-container-toolkit 1.20.2 ([hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md)). Install steps: [driver 580 and Secure Boot](../../hardware/quadro-rtx-8000.md#driver-580-and-secure-boot), [container toolkit and Docker GPU access](../../hardware/quadro-rtx-8000.md#nvidia-container-toolkit-and-docker-gpu-access). Measured on this host; the kernel build used on 2026-11-14 was not recorded (7.0.0-43 today). |
| GPU runtime | inside the image; the host needs only the driver and the container toolkit |
| Disk | 25.7 GiB for the three files (25,299,061,664 + 1,369,590,656 + 927,607,488 bytes). The image is 2.62 GB download (content) size and about 4.43 GB unpacked (7.05 GB disk usage minus content, `docker image ls` on 2026-12-03; the containerd store keeps both). |
| RAM | 32 GB; the 16 GiB host prompt cache needs about 10 GiB of RAM per 190K-token session (container RSS grew by 10.1 GiB for one such entry) |
| Build time | none: the image is pulled |

## Model

| Item | Value |
|---|---|
| GGUF repository | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` (the repository head on 2026-12-03; files verified against it on 2026-11-16 and again on 2026-12-03) |
| Base model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |

| File | Bytes | sha256 |
|---|---|---|
| `Qwen3.8-27B-UD-Q6_K_XL.gguf` | 25299061664 | `701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917` |
| `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1369590656 | `50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e` |
| `mmproj-F16.gguf` (saved as `mmproj-Qwen3.8-27B-F16.gguf`) | 927607488 | `cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e` |

## Step 0: download

```bash
./fetch-models.sh ./models
```

[`fetch-models.sh`](fetch-models.sh) downloads the three files at the pinned revision (resumable) and verifies the sha256 of each.

## Step 1: build

Nothing to build. Pull the pinned image (about 2.6 GB download):

```bash
docker pull ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16
docker run --rm --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16 --version
# version: 1.0.0-dev (build 12359, commit b1b770d90)
```

I confirmed on 2026-12-03 that this digest still resolves in the registry and prints that version.

## Step 2: run

```bash
MODELS=./models ./run.sh
```

[`run.sh`](run.sh) holds the full `docker run`. [`llama-qwen38-q6.service`](llama-qwen38-q6.service) is an example systemd user unit around it (simplified: mine also checks which card is in the slot and alerts on failure).

- The `docker run` is the one I ran, with three changes for this repository: a neutral `--alias`, the model files in one folder, and `--user "$(id -u):$(id -g)"` instead of a fixed uid. I did not re-run it after those changes.
- Check readiness with `curl -s http://127.0.0.1:8080/health`.
- Do not run another GPU workload at the same time. Back serving after a media job stopped this server took about 37 s.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "List three uses of a hash map."}],
  "reasoning_effort": "low",
  "max_tokens": 1024
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible; llama.cpp ignores the `model` field |
| Context | 262144 | equal to `-c`; clients that do not auto-detect must be told |
| Sampling | temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0, repetition_penalty 1.0 | the same as the server defaults |
| `reasoning_effort` | `low`, `medium` or `xhigh`; send it explicitly, at the top level of the request | a top-level value beats `chat_template_kwargs`. `none` turns thinking off, `high` is treated as `xhigh`, an unknown value returned HTTP 500 (checked 2026-11-14 with the template endpoint). |
| Vision | send images as pixels (the projector is loaded) | a red circle, a blue square and a 12 MP image were read correctly (2026-11-14) |

### If you use Hermes Agent

Add the server as a custom OpenAI-compatible provider: base URL `http://127.0.0.1:8080/v1`, context length 262144, the sampling values above, `reasoning_effort: medium` set explicitly, and the model declared
vision-capable. If your client compacts long sessions, I compact at 0.75 of the window (196,608 tokens), which sits just above the 190K-token cache test below.

## Expected results

Host: i7-12700F, 32 GB, RTX 8000, driver 580.178.04; runs on 2026-11-14. During the tuning run the card drew 205 to 243 W on average per measurement window (its board limit is 260 W) and peaked at 86 C. Client-side timing, from a tuning harness of my own that is not published
([METHODOLOGY.md](../../METHODOLOGY.md) describes the other suites); the winning settings are the ones in `run.sh`.

| Measure | Value | Conditions |
|---|---|---|
| Decode, geometric mean of four workloads | 68.38 tok/s | n-gram + MTP5 (this recipe), one slot, production sampling; code rewrite 193.5, log extraction 49.8, nested JSON tool call 43.8, reasoning 51.9; draft acceptance 0.651; quality checks 2/2 on every workload |
| Decode with no speculation | 20.6 tok/s | same workloads |
| Decode, MTP5 alone | 52.23 tok/s | depth 1 to 5 grid: 34.7 (depth 1) to 52.2 |
| Prefill at 4K / 32K / 128K / 240K / 255K prompt | 113 / 590 / 359 / 249 / 238 tok/s | cold; per my notes the 4K figure includes first-request CUDA warm-up, so trust 32K and above. A full 255K prompt takes about 18 minutes to read. |
| Decode at 4K to 255K depth, no speculation | 19.5 at 32K, 15.7 at 128K, 12.7 at 240K, 12.4 at 255K tok/s | same sweep |
| 8 mixed tasks, one slot | 213.8 s, 59.96 tok/s aggregate, 8/8 correct | with speculation; two slots 221.9 s; four slots 250.2 s, 6/8 correct |
| VRAM, `-c 262144` | 44.38 GiB for model + KV + draft (loader breakdown, 2026-11-14); 45,410 MiB (44.3 GiB) peak on `nvidia-smi` over the context sweep; a 12 MP image added about 0.5 GB | the 12 MP figure comes from my notes, which label it in GiB although the neighbouring raw values are MiB, so treat it as approximate |
| My agent benchmark (a log-analysis task of 119,774 tokens, through an agent CLI, graded 0-100; not published) | 100/100 on both runs, median 93.2 s | one slot, delegation off. With sub-agents on: 203.1 s (same score), slower because they share the one GPU. |
| Warm session after an interleaved short request | a 190,103-token session came back with 4 tokens recomputed in 35.7 s vs 701.6 s cold | 2026-11-14, `--cache-ram 16384 --ctx-checkpoints 8`, probe script not published. With the earlier 12 GiB / 32 checkpoints, only sessions of about 100K tokens survived (a 112K session re-prefilled cold in 293 s). |

Speculation caveats from the same run: the geometric mean leans on the code-rewrite workload (n-gram adds 120 to 190 tok/s on repetitive code); on log extraction and tool calls MTP5 alone is equal or better (54.9 vs 49.8 and 44.6 vs 43.8).

Not measured: power for this model alone, load time, a retrieval-quality test.

## Tried and rejected

| Tried | Result |
|---|---|
| q8_0 KV cache (main and draft) | saves 6.08 GiB (peak 38.29 vs 44.38 GiB) but decode 8-34% slower from 32K to 255K depth; q8_0 main with an f16 draft saves 6.67 GiB |
| UD-Q5_K_XL | 73.4 tok/s geometric mean with two slots (24.0 without speculation), 100 on the agent benchmark solo and 96.5 (median) with sub-agents on; retired on 2026-11-14 for Q6, my choice, GGUF deleted |
| Four slots with speculation | 48,136 MiB (47.0 GiB) peak, 6 of 8 tasks correct, 7 tok/s per stream; with UD-Q5_K_XL the server aborted (`common.cpp: failed to remove sequence 2`). Never combine speculation with four slots on this build. |
| MTP alone, depth 1 to 5 | best 52.2 tok/s (depth 5, p_min 0.5) |
| n-gram speculation alone | 34.6 to 38.4 tok/s for the two `ngram-mod` settings |
| `ngram-map-k4v` plus MTP5 | 62.9 tok/s |
| YaRN beyond 262K | not used, my choice; not tested |
| `--ctx-checkpoints 0` | not re-tested on this card. In earlier llama.cpp tests on a different host and model it made warm turns 135 times slower (2026-08-11), so the recipe never sets it. |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Server aborts under load with several slots and speculation | the four-slot combination above; keep `--parallel 1` |
| HTTP 500 on a request | an unknown `reasoning_effort` string; use `low`, `medium` or `xhigh` |
| Answers 3-5x slower than expected with thinking | the template default is `xhigh`; send `medium` explicitly (or keep `--reasoning-effort medium` on the server) |
| 4K prefill looks low | first-request warm-up, see Expected results |
| Container exits at start with a CUDA or driver error | check the host driver and `nvidia-container-toolkit`, and that Docker knows the `nvidia` runtime (`--gpus all` needs it): see [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |
| The host runs out of RAM and the server is killed | the 16 GiB prompt cache lives in host RAM. I decided not to shield this server from the kernel's out-of-memory killer (I tried `--oom-score-adj -500` on 2026-11-25 and reverted it the same day): its only state is the prompt cache, it restarts in about a minute and comes back nearly empty, and killing something else instead loses that job's work. Lower `--cache-ram` if this happens often (not tested). |

## Sources and credits

| What | Link |
|---|---|
| Runtime | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), image `ghcr.io/ggml-org/llama.cpp` by digest |
| Quantised weights, MTP head, projector | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (Unsloth) |
| Base model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Qwen) |

Own measurements: the 2026-11-14 tuning, VRAM, KV and agent-benchmark runs, by the author.
