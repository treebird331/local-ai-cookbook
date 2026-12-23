# Muse Glimmer 1.5 30B IQ4_XS + DFlash drafting on NVIDIA Quadro RTX 8000 (llama.cpp)

Muse Glimmer 1.5 30B (Meta; a dense 30B model with vision and a 1,048,576-token native context) as a 4-bit IQ4_XS GGUF,
served by `llama-server` from the unpatched llama.cpp release b13489, built for Turing (sm_75) only, with Meta's DFlash drafter plus text reuse as speculative decoding,
a vision projector and the full 1,048,576-token context on one 48 GB card. Status: my RTX 8000's default from 2026-12-22 to 2026-12-23, now installed as an alternative. The default is [Qwen4-35B-A3B](../qwen4-35b-a3b-q5-llamacpp/README.md), which is faster: 167 against 100 tok/s on the same four chat tasks, and about 2,460 against 775 tok/s prefill at 32K.
How every setting was chosen: [EVALUATION.md](EVALUATION.md). Against the other local models I ran: [../../comparisons/local-llm-comparison.md](../../comparisons/local-llm-comparison.md).

| Result (RTX 8000, 2026-12-22, one slot) | Value |
|---|---|
| Decode on mixed work (4 chat tasks and 2 questions about 32K-token documents, geometric mean, temperature 1.0) | 75.0 tok/s; 32.4 without drafting (2.32x) |
| Decode on the 4 chat tasks alone | 100.1 tok/s; 32.7 without drafting (3.06x) |
| Decode on tool calls (80 calls) | 46.9 tok/s; 31.4 without drafting (1.49x) |
| Decode at 128K / 256K depth, no drafting | 28.7 / 25.3 tok/s; with drafting 59.5 / 46.3 on the same two texts |
| Prefill, cold | about 775 tok/s at 32K, 606 at 128K, 463 at 256K |
| Context | 1,048,576 tokens, the native maximum; a planted code was found again at about 1,046,000 tokens |
| VRAM | 41,934 MiB after loading, 42,696 MiB at the peak (420K-token prompt plus a 2048 px image), of 49,152 MiB |

This is a dense model: every token passes through all 30B parameters. On the same card the mixture-of-experts recipe
[Qwen4-35B-A3B](../qwen4-35b-a3b-q5-llamacpp/README.md) (about 3B active parameters) decodes at 167 tok/s and reads prompts about three times as fast.

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | llama.cpp release `b13489`, no patches, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 12.8.1 base image; image `local/llama-cpp:b13489-sm75` | the first release with Muse Glimmer 1.5 |
| Weights | `IQ4_XS` (bartowski), 15.44 GB | the fastest 4-bit build that passed my quality gate: perplexity within 3% of Q8_0 on code and on prose |
| Speculation | `--spec-type ngram-simple,draft-dflash` with `--spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 48 --spec-ngram-simple-min-hits 1 --spec-draft-n-max 15 --spec-draft-sampling probabilistic` | text reuse copies runs that already appear in the context (1.7x on code rewrites, no proven effect elsewhere), DFlash drafts the rest: 75.0 tok/s against 68.2 for DFlash alone and 32.4 without |
| Drafter | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.88 GB), `-ngld 999 -ctkd f16 -ctvd f16` | the Q8_0 drafter (2.96 GB) was not measurably faster |
| Vision | `--mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.06 GB) | the repository offers BF16 and Q8_0; Turing has no BF16 |
| Context | `-c 1048576` | fits with f16 KV; 409,600 runs at the same speed and only frees 13 GB |
| KV cache | `-ctk f16 -ctv f16` | q8_0 frees 6 GB, but at 256K decode without drafting falls from 25.3 to 11.8 tok/s |
| Batch | `-b 4096 -ub 4096` | `-ub 8192` read prompts 5% slower at 128K and 256K; smaller values gave nothing |
| Host prompt cache | `--cache-ram 8192 --ctx-checkpoints 8` | a 421K-token session interrupted by another request read 23 tokens again instead of all of them; at least 10.3 GiB of 32 GB host RAM stayed free |
| Slots | `--parallel 1 --kv-unified` | one user |
| Sampling | `--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0` | the model card's values |
| Reasoning | `--jinja --chat-template-file glimmer15.jinja --reasoning-effort high` | the model always thinks; the template file fixes the "no thinking" request, see Step 3 |
| Bind | container `--host 0.0.0.0`, published as `127.0.0.1:8080` | no authentication |
| Container | `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges`, models mounted read-only | the server has no authentication; the less it can do the better |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75), nothing else on it |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29, nvidia-container-toolkit. Driver and toolkit setup: [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |
| Driver | measured with 580.196.07. After an unattended driver upgrade new GPU containers fail until a reboot. |
| GPU runtime | inside the image (CUDA 12.8.1) |
| Disk | 19.4 GB for the three model files; the built image shows 6.82 GB in `docker image ls` |
| RAM | 32 GB; the 8 GiB prompt cache lives in RAM |
| Build time | 23 min for the server image at `BUILD_JOBS=4` on this host (19 min more for the tools image) |
| Load time | 13 to 18 s with the files in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) |
| Architecture | dense; 52 layers, 32 query and 2 KV heads; three layers with a 2,048-token sliding window, then one full-attention layer, repeated; vocabulary 202,048 |
| Vision | a 1.9B vision tower, as a separate projector file |
| Context | 1,048,576 native |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `Muse-Glimmer-1.5-30B-IQ4_XS.gguf` | [`bartowski/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF) `3c3ccdaf7ac7` | 15435120256 | `ca5f9c5e7d8cda39c3babadf63f50baa8abccaf1e2f2ebe27f951db62cd8bd18` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) `916bf4e6737f` | 1883980192 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | [`ggml-org/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) `4d7120d7c927` | 2055298080 | `c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48` |

## Step 0: download

```bash
./fetch-models.sh ./models
```

[`fetch-models.sh`](fetch-models.sh) downloads the three files at the pinned revisions (resumable) and verifies the sha256 of each.

## Step 1: build

```bash
./build-image.sh ./build
```

- [`build-image.sh`](build-image.sh) downloads the b13489 source archive, checks its sha256 (`dcd69df2…`) and builds [`cuda-sm75.Dockerfile`](cuda-sm75.Dockerfile): the release's own `.devops/cuda.Dockerfile` plus a `BUILD_JOBS` argument and an optional `tools` target.
- `TOOLS=1 ./build-image.sh ./build` also builds the image with `llama-perplexity` and `llama-bench`; you need it only to repeat the quality measurements.
- Run from a fresh clone on 2026-12-22 without a build cache: 22 min 41 s, 6.82 GB. It reports `version: 1.2.0-dev (build 0, commit unknown)`: the source archive carries no git data.

## Step 2: run

```bash
MODELS=./models ./run.sh
```

- [`run.sh`](run.sh) holds the full `docker run`. It replaces a container named `glimmer15` if one exists. On its first start, and after the model file changes, it writes `models/glimmer15.jinja` with [`make-template.py`](make-template.py) (the model's own chat template with one default changed, see Step 3).
- It is the command I run, with a neutral container name, a neutral `--alias`, one model folder and `--user "$(id -u):$(id -g)"`. Run from a fresh clone with the image above on 2026-12-22 (on another port): healthy after 18 s; chat, drafting, an image and every effort level worked.
- [`llama-glimmer.service`](llama-glimmer.service) is an example systemd user unit around it; `ExecStart` needs this whole folder (`run.sh` calls `make-template.py`), not `run.sh` alone.
- Ready when `curl -s http://127.0.0.1:8080/health` answers with `"ok"`.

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
| Context | 1048576 | equal to `-c` |
| Model name | `muse-glimmer-1.5-30b` | the `--alias` in `run.sh` |
| `reasoning_effort` (top level) | `low`, `medium`, `high`, `xhigh` | writes "Reasoning strength: 8 / 32 / 256 / 512" into the system prompt: a strength, not a token budget. Server default: `high` |
| Not accepted | `minimal` and `max` return HTTP 400 | |
| Output budget | at least 8,000 tokens for tool calls | at 3,000 tokens 20 of 160 calls were cut off inside the thinking; at 8,000 none |

**There is no "off".** The model always thinks. With the stock template, a request with `reasoning_effort: "none"` gets the *most* thinking: llama.cpp b13489 turns `none` into "thinking disabled" and passes no
effort, and the template's own default is `xhigh`. [`make-template.py`](make-template.py) changes that one default to `low`, so a client that asks for no thinking gets the least this model can do. All other requests render exactly as before.

Images go in the usual OpenAI `image_url` message part. Reasoning comes back in `reasoning_content`, the answer in `content`.

## Expected results

One host (i7-12700F, 32 GB), RTX 8000, driver 580.196.07, b13489, `-c 1048576` unless noted, f16 KV, one slot. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Mixed work, no drafting | 32.40 tok/s | geometric mean of 4 chat tasks (4 seeds) and 2 questions about 32K-token documents, temperature 1.0, 2026-12-22 |
| Mixed work, DFlash with greedy drafts | 63.05 tok/s | same |
| Mixed work, DFlash with probabilistic drafts | 68.24 tok/s | same |
| Mixed work, DFlash probabilistic + text reuse (this recipe) | 75.02 tok/s | same |
| Tool calls | 46.9 tok/s, 3,187 s for 80 calls; without drafting 31.4 tok/s, 5,052 s | temperature 1.0, 8,000-token budget |
| Time per draft round | DFlash alone: 70 ms on short prompts, 72 ms at 32K, 99 to 101 ms at 256K; this recipe: 77 and 72 ms (a copied run is longer than a draft) | the number to compare settings by: tok/s with drafting depends on how predictable the text is |
| Cold prefill by depth | 819 / 774 / 711 / 606 / 463 / 179 tok/s at 8K / 32K / 64K / 128K / 256K / 1,046K | without drafting, 2026-12-19; the drafter costs 3 to 13% at 32K and 2% at 128K |
| Time to first token of a cold prompt | 42 s at 32K, 216 s at 128K, 9.4 min at 256K, 98 min at 1,046K | same |
| Decode by depth, no drafting | 33.1 / 31.8 / 28.7 / 25.3 / 15.0 tok/s at 0 / 32K / 128K / 256K / 1,046K | same, 1,024 tokens, greedy |
| Production check | a 419,973-token prompt read in 1,215 s, planted code found; 3 of 3 test images right, one of them behind that prompt; 30 to 38 tok/s at that depth | the command in `run.sh` with the stock chat template, 2026-12-22 |
| Agent checks | log-analysis task 100 of 100 in 3 runs, median 32.5 s at effort `low`; 14 of 14 hard and 33 of 33 general agent tasks, mean 24.9 and 40.9 s per task at `high` | Qwen4-35B-A3B on the same card: 100, 29.3 s; 14 of 14 and 33 of 33, 7.9 and 4.9 s |

- Drafting does not make prefill faster: a short answer to a very long prompt gains 3 to 6%.
- The model may answer with a question instead of a tool call when a request is a live change or contradicts what it has just read (16 of 160 test calls at `high`). Plan for that in unattended jobs.
- Not measured: more than one slot, power draw, video input.
- Raw data is not published.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| Meta's INT4-Q4_K GGUF (15.69 GB) | 31.7 tok/s at 32K without drafting (IQ4_XS: 31.8), prefill 10% slower; prose perplexity 1.032x Q8_0 | just over the 1.03 quality limit, and not faster |
| Q4_0 (16.27 GB) | 30.1 tok/s at 32K; prose perplexity 1.0302x Q8_0 | over the limit by a hair, and slower |
| GPTQ-Int4 on vLLM 0.35.0 with a draft pull request | 21.6 tok/s at 32K, prefill 243 tok/s, prose perplexity 1.134x Q8_0 | slower and worse on this card |
| ExLlamaV3 1.7.5 with its own DFlash drafter | correct answers; 17.3 tok/s on mixed work (64.9 for llama.cpp with greedy DFlash on the same seeds) | its attention kernels cannot use tensor cores on sm_75: a draft round grows from 105 ms to 580 ms at 32K |
| ik_llama.cpp `91cf0da` | fast, but the GPU output was random words with three different quants; the CPU output was fine | wrong output on this card |
| q8_0 KV | 6 GB less VRAM; a draft round at 256K 99 to 110 ms; decode without drafting 25.3 to 11.8 tok/s at 256K | slower at depth |
| `-ub 8192` | out of memory at 1M with f16 KV and the drafter; with q8_0 KV prefill 569 against 596 tok/s at 128K and 441 against 466 at 256K | slower |
| `-c 409600` | decode 0.999x, prefill 1.00 to 1.01x | same speed; useful only to free 13 GB |
| Q8_0 drafter | 1.009x, 95% interval 0.976 to 1.043 on 28 pairs | not a proven gain |
| Shorter drafts (3 to 10 tokens), greedy drafts | slower than 15 tokens with probabilistic sampling | |
| Text reuse alone | 4.4x on code rewrites, nothing on normal text | better together with DFlash |
| Patched matrix kernels for small batches on Turing | 69.5 to 74.3 tok/s | below the unpatched build with text reuse |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A "no thinking" request thinks for thousands of tokens | the stock template, see Step 3: serve with the file from `make-template.py` |
| HTTP 400 on a request | `reasoning_effort` of `minimal` or `max` |
| HTTP 500 on a request | an unknown effort, or `none`/`off` inside `chat_template_kwargs`: send `reasoning_effort` at the top level |
| Empty answers or cut-off tool calls | `max_tokens` too small: the model thinks first |
| Decode speed changes a lot between requests | normal with drafting: predictable text accepts more of each draft. Compare the time per draft round instead |
| The build is killed for lack of memory | nvcc uses 1 to 3 GB per job: lower `BUILD_JOBS` |
| A test engine makes the whole host run out of memory | start test containers with `--memory 22g --memory-swap 22g` on a 32 GB host |
| New GPU containers fail after a driver upgrade | reboot |

## Sources and credits

- Model and DFlash drafter: Meta, [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
- IQ4_XS quantisation: [bartowski](https://huggingface.co/bartowski/Muse-Glimmer-1.5-30B-GGUF). Projector: [ggml-org](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF).
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); Muse Glimmer 1.5 support came with [PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153).
- Also tested: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [vLLM](https://github.com/vllm-project/vllm).
