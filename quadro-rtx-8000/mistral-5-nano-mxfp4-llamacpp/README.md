# Mistral 5 Nano 95B MoE (native MXFP4 experts) on one NVIDIA Quadro RTX 8000 (llama.cpp)

Mistral 5 Nano (Mistral AI, preview; repository name NemoChonk-Nano-95B-A7B; a mixture-of-experts model with 95.2B parameters, 6.7B of them active per token, vision and a 1,048,576-token native context)
served by `llama-server` from the unpatched llama.cpp release b13642, built for Turing (sm_75) only. The file is 53.4 GB and the card has 48 GB: 9 of the 28 expert layers stay in system RAM, and the most used of those experts are cached on the GPU.
The experts keep the MXFP4 format of Mistral's own checkpoint. Speculative decoding combines text reuse with the model's own MTP head.

Status: tested and installed on my RTX 8000, not my default. It was the default for about two hours on 2026-12-23. [Qwen4-35B-A3B](../qwen4-35b-a3b-q5-llamacpp/README.md) passed the same agent tasks 2 to 4 times faster, and a daily video job of mine with a 50-minute limit ran out of time on this model.
How every setting was chosen: [EVALUATION.md](EVALUATION.md). Against the other local models I ran: [../../comparisons/local-llm-comparison.md](../../comparisons/local-llm-comparison.md).

| Result (RTX 8000, 2026-12-23, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 75.6 tok/s; 51.4 without drafting at a smaller context |
| Decode on a question about a 32K-token document | 49.5 tok/s |
| Prefill, cold, real text | 788 tok/s at 32K; 131,010 tokens in 212 s (618 tok/s), 278,369 tokens in 636 s (438 tok/s) |
| Context | 327,680 tokens; a planted code was found again at 278,369 tokens |
| Large image (2048 x 2048 px) | read correctly in 6.2 s |
| Tool calls | 40 of 40 correct |
| Memory | VRAM peak 48,088 of the 48,401 MiB that CUDA can use; at least 4.7 GiB of 32 GB host RAM stayed free |

Both memories are nearly full. This setup has no room for a longer context, a second slot or another program on the card.

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | llama.cpp release `b13642`, no patches, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA 12.8.1 base image; image `local/llama-cpp:b13642-sm75` | the newest release on the day. Support for this model starts with b13523; b13565 added a faster path for its small matrices |
| Weights | Unsloth `UD-Q4_K_XL`, 53.4 GB in two files | all 56 expert tensors are still MXFP4, everything else is Q8_0 or F32. A 44.2 GB IQ3_S build was 8% faster with the same drafting, inside the 15% I was willing to give up for the original expert precision |
| Expert placement | `-ncmoe 14 --load-mode none` | 9 expert layers (14.3 GiB) pinned in system RAM. The flag counts blocks, not expert layers: see Step 2 |
| Expert cache | `--moe-cache-mib 835 --moe-cache-cpu-share 0.5` | keeps the most used of those experts on the GPU; the CPU computes half of the misses. Without drafting, a 3,368 MiB cache made decode 20% faster than computing the layers on the CPU |
| Threads | `-t 6` | 6, 8 and 12 were equally fast; 6 leaves the CPU for other work |
| Speculation | `--spec-type ngram-simple,draft-mtp` with `--spec-ngram-simple-size-n 12 --spec-ngram-simple-size-m 30 --spec-ngram-simple-min-hits 1 --spec-draft-n-max 2 --spec-draft-sampling probabilistic` | text reuse copies runs that already appear in the context, the MTP head drafts the rest: 1.5x on the chat tasks, 1.1x on document questions |
| Drafter | `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` (1.93 GB), `--spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0` | the 3.53 GB head left too little VRAM for large images; the smaller one was not slower |
| Vision | `--mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.83 GB), on the GPU | on the CPU a 2048 px image takes 122 s instead of 4 to 6 s |
| Context | `-c 327680` | 409,600 also loads, but would leave about 2.3 GiB of host RAM once the prompt cache is full |
| KV cache | `-ctk q8_0 -ctv q8_0` | f16 did not fit next to everything else. Only 8 of the 40 blocks have a KV cache, with one KV head each, so it is small |
| Batch | `-b 2048 -ub 2048` | 4096 does not fit; 1024 reads real prompts 18 to 22% slower |
| Host prompt cache | `--cache-ram 2560 --ctx-checkpoints 8` | a 278,535-token session interrupted by another request read 18 tokens again instead of all of them |
| Slots | `--parallel 1 --kv-unified` | one user |
| Sampling | `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --presence-penalty 0 --repeat-penalty 1.0` | the model card's values |
| Reasoning | `--jinja --chat-template-file model.jinja --reasoning-effort high` | the model always thinks; the template file fixes the "no thinking" request, see Step 3 |
| Bind | container `--host 0.0.0.0`, published as `127.0.0.1:8080` | no authentication |
| Container | `--read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges`, models mounted read-only | the server has no authentication; the less it can do the better |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA Quadro RTX 8000 48 GB (Turing, sm_75), nothing else on it |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, Docker 29, nvidia-container-toolkit. Driver and toolkit setup: [hardware/quadro-rtx-8000.md](../../hardware/quadro-rtx-8000.md) |
| Driver | measured with 580.196.07. After an unattended driver upgrade new GPU containers fail until a reboot. |
| GPU runtime | inside the image (CUDA 12.8.1) |
| Disk | 57.1 GB for the four model files; the built image shows 6.82 GB in `docker image ls` |
| RAM | 32 GB, and most of it is used: about 17 GiB pinned by the server (experts, token tables, work buffers) plus up to 2.5 GiB of prompt cache. Keep other memory-hungry jobs away or lower the context |
| Build time | 23 min for the server image at `BUILD_JOBS=4` on this host (19 min more for the tools image) |
| Load time | 27 s with the files in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), published 2026-12-16 |
| Architecture | mixture of experts, 40 blocks: 28 with 512 experts each (10 used per token, plus one shared expert), 32 recurrent (gated delta) and 8 attention mixers; vocabulary 262,144 |
| Expert precision | MXFP4 in Mistral's checkpoint |
| Vision | a separate projector file |
| Context | 1,048,576 native; 327,680 served here |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` | [`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) `230bd63684ec` | 49524185280 | `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` |
| `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` | same | 3858659584 | `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4` |
| `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | [`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) `f3fb9c7ea5b4` | 1827190752 | `8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345` |
| `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` | [`V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) `92499084bab4` | 1928586464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` |

The MTP file is the model's own next-token head, quantised harder than the main model. It only proposes tokens; the main model checks each one.

## Step 0: download

```bash
./fetch-models.sh ./models
```

[`fetch-models.sh`](fetch-models.sh) downloads the four files at the pinned revisions (resumable) and verifies the sha256 of each. llama.cpp loads the two-part main model from its first part.

## Step 1: build

```bash
./build-image.sh ./build
```

- [`build-image.sh`](build-image.sh) downloads the b13642 source archive, checks its sha256 (`01b84718…`) and builds [`cuda-sm75.Dockerfile`](cuda-sm75.Dockerfile): the release's own `.devops/cuda.Dockerfile` plus a `BUILD_JOBS` argument and an optional `tools` target.
- `TOOLS=1 ./build-image.sh ./build` also builds the image with `llama-perplexity` and `llama-bench`; you don't need it to run the model.
- The source archive carries no git data, so `--version` reports commit `unknown`.

## Step 2: run

```bash
MODELS=./models ./run.sh
```

- [`run.sh`](run.sh) holds the full `docker run`. It replaces a container named `mistral5` if one exists. On its first start, and after the model file changes, it writes `models/model.jinja` with [`make-template.py`](make-template.py) (the model's own chat template with one default changed, see Step 3).
- It is the command I run, with a neutral container name, a neutral `--alias`, one model folder and `--user "$(id -u):$(id -g)"`. Run from a clean copy of this folder on 2026-12-23: healthy after 29 s; a chat, a 2048 px image, a tool call and the "no thinking" request worked.
- [`llama-mistral5.service`](llama-mistral5.service) is an example systemd user unit around it; `ExecStart` needs this whole folder (`run.sh` calls `make-template.py`), not `run.sh` alone.
- Ready when `curl -s http://127.0.0.1:8080/health` answers with `"ok"`.

**`-ncmoe` counts blocks, not expert layers.** `-ncmoe N` keeps the experts of blocks 0 to N-1 in system RAM. In this model 12 of the 40 blocks have no experts (0, 1, 2, 6, 11, 16, 21, 26, 31, 36, 38 and 39), so the flag is larger than the number of expert layers it moves:

| Expert layers in RAM | 3 | 4 | 5 | 6 | 7 | 8 | **9** | 10 |
|---|---|---|---|---|---|---|---|---|
| `-ncmoe` | 6 | 8 | 9 | 10 | 11 | 13 | **14** | 15 |
| GiB in RAM | 4.8 | 6.4 | 8.0 | 9.6 | 11.2 | 12.8 | **14.3** | 15.9 |

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "reasoning_effort": "low",
  "max_tokens": 4096
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible |
| Context | 327680 | equal to `-c`. My agent compacts at 278,528 tokens |
| Model name | `mistral-5-nano` | the `--alias` in `run.sh` |
| `reasoning_effort` (top level) | `low`, `high`, `max` | server default: `high` |
| Not accepted | `minimal`, `medium` and `xhigh` return HTTP 400 | |
| Output budget | 4,096 tokens or more for questions about long texts | at effort `low` the model used all of a 1,024-token budget for thinking on two questions about 32K-token documents. Short requests were fine: 15 of 15 real calls with budgets of 200 to 2,648 tokens came back complete |

**There is no "off".** The model always thinks. With the stock template, a request with `reasoning_effort: "none"` runs at `high`: llama.cpp b13642 turns `none` into "thinking disabled" and drops the effort, and the template ignores that switch and uses its default.
[`make-template.py`](make-template.py) changes that one case to `low`, so a client that asks for no thinking gets the least this model can do. All other requests render exactly as before.

Images go in the usual OpenAI `image_url` message part. Reasoning comes back in `reasoning_content`, the answer in `content`.

## Expected results

One host (i7-12700F, 32 GB), RTX 8000, driver 580.196.07, b13642, the command in `run.sh`, one slot, 2026-12-23. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 75.6 tok/s: code rewrite 106.0, log extraction 68.1, tool call 63.0, reasoning 71.8 | 2 seeds each, temperature 1.0; 8 of 8 quality checks passed |
| The same task on two seeds | code rewrite 126.0 and 93.2 tok/s | how much gets copied differs from run to run; judge changes on tool calls and reasoning, which copy little |
| Document question, 32,812 tokens | 49.5 tok/s | 1,024 output tokens |
| Prefill, cold, real text | 788 / 618 / 438 tok/s at 32,812 / 131,010 / 278,369 tokens | drafting costs 16% of prefill speed: 932 against 783 tok/s in the same test |
| Decode at 131K depth | 51.7 tok/s on code | measured with the larger MTP head and `-c 409600` |
| Production check | 11 of 11 passed | large image first; planted codes at 131,010 and 278,369 tokens; 3 of 3 images, one of them behind the longest prompt; interrupted session; 40 of 40 tool calls; memory limits with the prompt cache full |
| Agent checks | log-analysis task 100 of 100 in every run: median 107 s at effort `low` (72, 292, 107), 150 s at `high` (150, 80, 158). 14 of 14 hard and 33 of 33 general agent tasks, mean 15.6 and 12.9 s per task at `high` | same day, same tasks: Qwen4-35B-A3B 28 s and 38 s, 6.9 and 4.3 s per task, all passed |

- The agent tasks do not separate the models by quality: Qwen4, Muse Glimmer 1.5 and this model passed all of them. I have not run a harder test, so I can't say where the larger model pays off.
- The log-analysis time varies this much because the model writes 2,700 to 9,200 tokens and reads 15,000 to 85,000 new tokens for the same result. Its decode speed stayed at 59 to 65 tok/s.
- Not measured: my own KLD or perplexity for these files, more than one slot, power draw, video input.
- Raw data is not published.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| IQ3_S (Xylolabs, 44.2 GB) | 54.9 tok/s without drafting (51.6 for this build), 71.8 against 66.4 on the mixed set with drafting | faster by 6 to 8%, less than the 15% I had set as the price of the original experts. In [Xylolabs' own table](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) its KLD is 13 times that of their MXFP4 build, and the image projector had to move to the CPU at 262K context |
| 2-bit builds | not tested | published tests are poor: [85 of 400](https://github.com/LF3551/mistral-5-nano-benchmark) MMLU-Pro questions for an IQ2_M build against 327 for MXFP4 |
| Expert layers computed on the CPU, no cache | 42.2 tok/s with 6 layers | the cache reaches 50.7 with 8 layers |
| Text reuse alone | 142 tok/s on code rewrites, nothing on new text | better together with MTP |
| Copies of 48 tokens instead of 30 | 57.6 against 75.4 tok/s on the chat tasks | the expert cache borrows a work buffer that only serves batches of up to 31 tokens |
| Deeper or greedy MTP drafts | 3 tokens: 63.8 tok/s; 2 tokens greedy: 66.4; 2 tokens probabilistic: 67.7 | each extra draft token costs about 8 ms, and document questions accept few |
| Projector on the CPU | 53.3 against 51.6 tok/s without drafting | a 2048 px image takes 122 s |
| Three open llama.cpp pull requests ([#35124](https://github.com/ggml-org/llama.cpp/pull/35124), [#35502](https://github.com/ggml-org/llama.cpp/pull/35502), [#35512](https://github.com/ggml-org/llama.cpp/pull/35512)) | about 3% faster, all operator tests passed | the output distribution moved more than the limit I had set (KLD 0.0019 against 0.001). Worth a retest once they are merged |
| Sparse attention, [#35176](https://github.com/ggml-org/llama.cpp/pull/35176) | not tested | it enables a kernel that [gives wrong results](https://github.com/ggml-org/llama.cpp/issues/35232) on another NVIDIA generation. It should help long prompts once that is fixed |
| DFlash2 drafter (TensorFold) | does not run | b13642 cannot convert it for this model and does not expose the layers it reads |
| Other engines | not tested | Mistral's vLLM fork targets H100-class cards, Basalt needs Blackwell; ExLlamaV3 was 3.8 times slower than llama.cpp on this card with another model |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Out of memory at start with fewer layers in RAM than expected | `-ncmoe` counts blocks: use the table in Step 2 |
| A large image fails with HTTP 500 while `nvidia-smi` shows more than 1 GiB free | CUDA can use 48,401 MiB of the 49,152 MiB that `nvidia-smi` shows, and the vision encoder needs 813 MiB for a large image. Look for `failed to allocate` in the load log, and test with a 2048 px image, not a small one |
| The host runs out of memory | lower `CTX` or `CACHE_RAM`; every expert layer in RAM costs 1.6 GiB, and the server's work buffer in RAM grows with the context |
| A "no thinking" request thinks for a long time | the stock template, see Step 3: serve with the file from `make-template.py` |
| HTTP 400 on a request | `reasoning_effort` of `minimal`, `medium` or `xhigh` |
| Empty or cut-off answers | `max_tokens` too small: the model thinks first |
| Another GGUF of this model answers and never stops | some files carry no chat template (the Xylolabs IQ3_S file is one): pass `--chat-template-file` |
| Text reuse gives no speed-up and the log shows `#gen drafts = 0` | `--spec-ngram-simple-size-m` is smaller than `size-n`: b13642 then never drafts |
| Prefill looks much faster in your test than here | a repeated test sentence uses few experts, so the cache almost never misses: it read 35 to 50% too fast here. Use real text |
| The build is killed for lack of memory | nvcc uses 1 to 3 GB per job: lower `BUILD_JOBS` |
| New GPU containers fail after a driver upgrade | reboot |

## Sources and credits

- Model: Mistral AI, [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- Main GGUF: [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF). Projector: [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF). MTP head: [V3sr](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF).
- Runtime: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); support for this model came with [#35028](https://github.com/ggml-org/llama.cpp/pull/35028), its MTP head with [#35052](https://github.com/ggml-org/llama.cpp/pull/35052), the faster small-matrix path with [#35314](https://github.com/ggml-org/llama.cpp/pull/35314).
- Also tested: the IQ3_S build by [Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).
