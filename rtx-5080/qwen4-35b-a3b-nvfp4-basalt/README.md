# Qwen4-35B-A3B NVFP4 on one GeForce RTX 5080 16 GB (Basalt)

Qwen4-35B-A3B (a mixture-of-experts model with about 3B active parameters per token, vision, 1,048,576-token native context) served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0.
The 4-bit model is a little too big for 16 GB, so part of its experts stay in system RAM. It is the same file as on the RTX PRO 4500 and runs at nearly the same speed.

Status: measured on a rented machine on 2026-12-30, not on my own PC. Machine and driver: [hardware/rtx-5080.md](../../hardware/rtx-5080.md).
The same model on other cards: [RTX PRO 4500](../../rtx-pro-4500/qwen4-35b-a3b-nvfp4-basalt/README.md), [Quadro RTX 8000](../../quadro-rtx-8000/qwen4-35b-a3b-q5-llamacpp/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX 5080, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 669 tok/s; 214 without drafting |
| Decode after a long prompt | 387 tok/s at 32K, 353 at 128K, 322 at 300K |
| Prefill, cold, real text | 22,573 tok/s at 32K, 21,092 at 128K, 18,938 at 300K |
| Context | 327,680 served here; a 759,971-token prompt with an image was answered correctly at 786,432 |
| Follow-up message in a 115K-token chat | starts after 0.08 s |
| Tool calls | 74 of 80 correct; in 5 the model asked a question instead of calling, one call had a wrong value |
| Memory | VRAM peak 15,208 of 16,303 MiB; about 40 GB of system RAM in use |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | splits the experts between card and RAM by itself |
| Weights | `Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB, one file | 4-bit experts converted from the BF16 checkpoint, 8-bit dense layers |
| Expert placement | automatic | 13.7 GiB on the card, 17.4 GiB of experts in RAM; the card keeps the busy ones |
| Speculation | `--spec 8` (the default: DFlash 2 drafter) | 669 tok/s against 214 without |
| KV cache | `--kv int8` | half the size of the default fp16 |
| Context | `--max-context 327680` | enough for 300K-token prompts; up to 786,432 worked, see Step 2 |
| N-gram table | `--ple-io ram` | keeps the model's 10.7 GiB lookup table in RAM. The default reads it from the SSD; I did not compare the two |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Sampling | server defaults: temperature 1.0, top-p 0.95, top-k 20 | the model card's values |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | GeForce RTX 5080 16 GB with nothing else on it. A desktop on the same card takes VRAM this recipe needs |
| Host RAM | about 40 GB in use. With `--ple-io direct` the lookup table stays on the SSD, which should save 10.7 GiB (not tested) |
| Measured on | Ryzen 9 7950X, PCIe 5.0 x16, driver 595.91.07, Ubuntu 24.04 |
| Disk | 34.4 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | about 9 s with the file in the page cache |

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
./run.sh                    # 327,680 tokens
CTX=786432 ./run.sh         # the longest setting that answered everything correctly
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Run from an empty folder on 2026-12-30: ready after 18 s; a chat, a request with thinking off and a 2048 px image worked. The tool call failed at the first try; repeated ten times, it worked nine times (see Troubleshooting).

| `CTX` | Prompt tested, with an image | Result | Prefill | Decode | First token after | VRAM peak |
|---|---|---|---|---|---|---|
| 327,680 | 304,038 tokens | all correct | 17,999 tok/s | 288 tok/s | 17 s | 15,186 MiB |
| 786,432 | 759,971 tokens | all correct | 14,491 | 155 | 52 s | 15,188 MiB |
| 917,504 | 887,471 tokens | named the planted code and the image colour, but wrote its reasoning into the answer | 8,222 | 117 | 1 min 48 s | 15,188 MiB |
| 983,040 and 1,048,576 | 951,704 and 1,016,581 tokens | refused: Basalt says its chat memory has no room for the prompt | | | | |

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

Conditions: `run.sh` with its defaults, one slot, 360 W limit, 2026-12-30. Chat tasks and tool calls ran with `reasoning_effort: "high"`, the prompt-length table and the long tests with thinking off. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 669 tok/s: code rewrite 898, log extraction 772, tool call 379, reasoning 761 | 4 seeds each; 16 of 16 outputs passed their check |
| Without drafting (`SPEC=0`) | 214 tok/s: 216, 207, 217, 216 | the same tasks, 2 seeds each |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 20,427 | 386 |
| 32K | 22,573 | 387 |
| 128K | 21,092 | 353 |
| 256K | 19,412 | 334 |
| 300K | 18,938 | 322 |

Up to 128K: four replies per row (two on code, two on prose). Above: two.

| Follow-up messages | Prompt | First token after |
|---|---|---|
| First message | 29,283 tokens | 1.3 s |
| Second and third | about 29,600 | 0.04 s |
| First message | 114,938 tokens | 5.5 s |
| Second and third | about 115,300 | 0.08 s |

| Drafting depth (`SPEC`) | 0 | 4 | 6 | **8** |
|---|---|---|---|---|
| Decode, tok/s | 214 | 592 | 671 | **669** |

Not measured: quality against the original model, agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| The 3-bit file for 16 GB cards, [`Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) | 720 tok/s on the chat tasks; 13,126 tok/s prefill and 375 tok/s decode at 32K, 12,952 and 346 at 128K, 12,366 and 277 at 300K; 70 of 80 tool calls; about 34 GB of system RAM in use | reads prompts about 40% slower and is less exact: by Basalt's own test it picks the original's top token 91.95% of the time, this file 93.71%. Worth it only if you are short of RAM |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Out of memory at start | something else uses the card, often the desktop. Close it or lower `CTX` |
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| A tool call arrives as text with a doubled `<tool_call><tool_call>` tag | seen in 1 of 10 repeats of a one-line question with the default effort, never in the 80 test calls with `reasoning_effort: "high"`. I don't know the cause; let your client retry |
| Replies end while the model is still thinking | raise `max_tokens`, or send `reasoning_effort: "low"` |

## Sources and credits

- Model: Qwen, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Drafter: RadixArk's DFlash 2.
- Runtime and model file: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt).
- 3-bit file for the comparison: [`florian862-art/Qwen4-35B-A3B-STQ-Basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt).
