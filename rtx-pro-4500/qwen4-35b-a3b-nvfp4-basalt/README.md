# Qwen4-35B-A3B NVFP4 on one RTX PRO 4500 Blackwell 32 GB (Basalt)

Qwen4-35B-A3B (a mixture-of-experts model with about 3B active parameters per token, vision, 1,048,576-token native context) served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0,
with the DFlash 2 drafter that ships inside the model file.

Status: measured on a rented machine on 2026-12-30, not yet on my own PC. Machine and driver: [hardware/rtx-pro-4500.md](../../hardware/rtx-pro-4500.md).
The same model on other cards: [Quadro RTX 8000](../../quadro-rtx-8000/qwen4-35b-a3b-q5-llamacpp/README.md), [Arc Pro B70](../../arc-pro-b70/qwen4-35b-a3b-mlx-q4-tensorfold/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX PRO 4500, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 689 tok/s; 223 without drafting |
| Decode after a long prompt | 386 tok/s at 32K, 366 at 128K, 339 at 300K |
| Prefill, cold, real text | 20,525 tok/s at 32K, 18,745 at 128K, 16,776 at 300K |
| Context | 655,360 served here; a 759,971-token prompt with an image was answered correctly at 786,432 |
| Follow-up message in a 114K-token chat | starts after 0.06 s |
| Tool calls | 76 of 80 correct; in the other 4 the model asked a question instead of calling |
| Memory | VRAM peak 26,958 of 32,623 MiB; about 35 GB of system RAM in use |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | 2.4 times the decode and 3.4 times the prefill of llama.cpp on the same card, see "Tried and rejected" |
| Weights | `Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB, one file | 4-bit experts converted from the BF16 checkpoint, 8-bit dense layers |
| Expert placement | automatic | every expert fits on the card; Basalt also keeps a 16.4 GiB copy in RAM |
| Speculation | `--spec 8` (the default: DFlash 2 drafter) | 689 tok/s against 223 without. 4 gave 616; 10 gave 706, too close to call |
| KV cache | `--kv int8` | half the size of the default fp16. By Basalt's own test it costs next to nothing in accuracy (KLD +0.0016 on chat) |
| Context | `--max-context 655360` | the same as on my RTX 8000. Up to 1,048,576 loads, see Step 2 |
| N-gram table | `--ple-io ram` | keeps the model's 10.7 GiB lookup table in RAM. The default reads it from the SSD; I did not compare the two |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Sampling | server defaults: temperature 1.0, top-p 0.95, top-k 20 | the model card's values |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA RTX PRO 4500 Blackwell 32 GB, nothing else on it |
| Host RAM | about 35 GB in use. With `--ple-io direct` the lookup table stays on the SSD, which should save 10.7 GiB (not tested) |
| Measured on | Threadripper PRO 9975WX, PCIe 5.0 x16, driver 580.196.07, Ubuntu 24.04 |
| Disk | 34.4 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | about 7 s with the file in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Accuracy against the BF16 original | KLD 0.0721, same top token 93.71% of the time (Basalt's [published test](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/precision/qwen4-35b-a3b.md), not mine) |
| Context | 1,048,576 native |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `Qwen4-35B-A3B-NVFP4.basalt` | [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) `e986e975935d` | 34384266513 | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |

## Step 0: download

```bash
./fetch-model.sh ./models
```

[`fetch-model.sh`](fetch-model.sh) downloads the file at the pinned revision (resumable) and verifies its sha256.

## Step 1: build

Nothing to compile. Install Basalt once; all Basalt recipes here share that copy:

```bash
../../runtimes/basalt/install.sh
```

It needs cuBLAS 13 on the system: the two commands are on the [Basalt page](../../runtimes/basalt/README.md#install).

## Step 2: run

```bash
./run.sh                    # 655,360 tokens
CTX=786432 ./run.sh         # the longest setting that answered everything correctly
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Run from an empty folder on 2026-12-30: ready after 14 s; a chat, a request with thinking off, a 2048 px image and a tool call all worked.

| `CTX` | Prompt tested, with an image | Result | Prefill | Decode | First token after | VRAM peak |
|---|---|---|---|---|---|---|
| 655,360 | 304,037 tokens | all correct | 16,159 tok/s | 303 tok/s | 19 s | 26,958 MiB |
| 786,432 | 759,971 tokens | all correct | 13,141 | 226 | 58 s | 29,648 MiB |
| 1,048,576 | 1,016,585 tokens | named the planted code and the image colour, but wrote its reasoning into the answer and ignored the requested format | 11,785 | 251 | 86 s | 31,540 MiB |

One run per row, so read the speeds as rough.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "reasoning_effort": "low",
  "max_tokens": 2048
}'
```

- `reasoning_effort`: `none`, `low`, `high`, `xhigh`. Basalt also accepts `medium` (runs as `high`) and `max` (runs as `xhigh`).
- Everything else (base URL, images, thinking limits): [client settings](../../runtimes/basalt/README.md#client-settings).

## Expected results

Conditions: one slot, 200 W, 2026-12-30. Chat tasks and tool calls ran with `reasoning_effort: "high"`, the prompt-length table and the long tests with thinking off. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 689 tok/s: code rewrite 839, log extraction 832, tool call 399, reasoning 809 | 4 seeds each; 15 of 16 outputs passed their check. In the other one the model asked for a missing date instead of making the tool call |
| Without drafting (`SPEC=0`) | 223 tok/s: 222, 217, 227, 226 | the same tasks |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 21,477 | 377 |
| 32K | 20,525 | 386 |
| 128K | 18,745 | 366 |
| 256K | 17,200 | 355 |
| 300K | 16,776 | 339 |

Up to 128K: four replies per row (two on code, two on prose). Above: two. This table was measured with `--prompt-cache 0`, which does not slow this model down while thinking is off.

| Follow-up messages | Prompt | First token after |
|---|---|---|
| First message | 29,287 tokens | 1.4 s |
| Second and third | about 29,700 | 0.04 s |
| First message | 114,938 tokens | 6.1 s |
| Second and third | about 115,300 | 0.06 s |

| Drafting depth (`SPEC`) | 0 | 4 | 6 | **8** | 10 |
|---|---|---|---|---|---|
| Decode, tok/s | 223 | 616 | 688 | **689** | 706 |

Every depth gave the same reply to the same seed in the one case I compared word for word.

Not tried on this card: a community 4.0-bit file, [`Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt), that is smaller and, by Basalt's test, closer to the original (KLD 0.0628 against 0.0721). On the RTX 5080, a 3-bit file in that format read prompts about 40% more slowly than this one.

Not measured: quality against the original model, agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| llama.cpp with Unsloth's `UD-Q4_K_XL`, n-gram + MTP drafting | 290 tok/s on the chat tasks; 5,967 tok/s prefill and 181 tok/s decode at 32K, 5,395 and 164 at 128K; 72 of 80 tool calls correct | slower in every measurement |
| llama.cpp with a 300K prompt and an image | out of memory at a 327,680 context with the image encoder on the card. It worked with the encoder on the CPU (4,279 / 140 tok/s, 31,056 MiB), or with 291,571 tokens at a 301,056 context | Basalt reads the same prompt with 5.5 GiB to spare |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| Replies end while the model is still thinking | raise `max_tokens`, or send `reasoning_effort: "low"` |

## Sources and credits

- Model: Qwen, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Drafter: RadixArk's DFlash 2.
- Runtime and model file: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- Basalt's repository also holds [community results](https://github.com/jesdga95/basalt/tree/v0.12.0/docs/community/runs/qwen4-35b-a3b) for this card from other people.
- For the comparison: [llama.cpp](https://github.com/ggml-org/llama.cpp), GGUF by [Unsloth](https://huggingface.co/unsloth).
