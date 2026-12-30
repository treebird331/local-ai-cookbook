# Mistral 5 Nano 95B MoE (native MXFP4 experts) on one RTX PRO 4500 Blackwell 32 GB (Basalt)

Mistral 5 Nano (Mistral AI, preview; repository name NemoChonk-Nano-95B-A7B; a mixture-of-experts model with 95B parameters, about 7B of them active per token, vision and a 1,048,576-token native context)
served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0. The model file is 59.2 GB and the card has 32 GB: 29.4 GiB of experts stay in system RAM, and the card keeps copies of the ones in use.
The experts are Mistral's own 4-bit release, repacked without rounding them again.

Status: measured on a rented machine on 2026-12-30, not yet on my own PC. Machine and driver: [hardware/rtx-pro-4500.md](../../hardware/rtx-pro-4500.md).
The same model on other cards: [Quadro RTX 8000](../../quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX PRO 4500, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 372 tok/s; 153 without drafting |
| Decode after a long prompt | 213 tok/s at 32K, 222 at 128K, 194 at 300K |
| Prefill, cold, real text | 10,599 tok/s at 32K, 9,251 at 128K, 8,717 at 300K |
| Context | 327,680 served here; the longest prompt answered correctly was 951,362 tokens plus an image, with a 983,040 context |
| Follow-up message in a 114K-token chat | starts after 0.2 s |
| Tool calls | 79 of 80 correct (80 of 80 in a second run with a 1M context) |
| Memory | VRAM peak 31,616 of 32,623 MiB; about 40 GB of system RAM in use |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | 3.1 times the decode and 6 times the prefill of llama.cpp on the same card, see "Tried and rejected" |
| Weights | `Mistral-5-Nano-Preview-MXFP4.basalt`, 59.2 GB, one file | experts bit for bit as released; attention and output head in 8-bit float; image encoder in 16-bit |
| Expert placement | automatic | Basalt put 22.6 GiB on the card and 29.4 GiB in RAM. 83 to 97% of expert lookups were answered from the card, by the server's own log |
| Speculation | `--spec 4` (the default: MTP head, up to 3 drafts) | 372 tok/s against 153 without; 5 and 6 were not faster |
| KV cache | `--kv int8` | same size as the default `fp8` for this model. I did not compare the two |
| Context | `--max-context 327680` | up to 1,048,576 loads, see Step 2 |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | with `--prompt-cache 0` long chats can look up to seven times slower, see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Sampling | server defaults: temperature 1.0, top-p 1.0, min-p 0.005 | the model card's values |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA RTX PRO 4500 Blackwell 32 GB, nothing else on it |
| Host RAM | 64 GB. About 40 GB was in use; at least 23,205 MiB of 63,424 stayed free with 300K-token prompts, 19,421 MiB with 1M |
| Measured on | Ryzen 9 7900X, PCIe 5.0 x16, driver 595.91.07, Ubuntu 24.04, RAM bandwidth 36 GB/s |
| Disk | 59.2 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | 6 to 8 s with the file in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Architecture | mixture of experts: 28 expert layers with 512 experts each, 10 used per token |
| Context | 1,048,576 native |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `Mistral-5-Nano-Preview-MXFP4.basalt` | [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) `3a5683425369` | 59214119810 | `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200` |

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
CTX=983040 ./run.sh         # the longest setting that answered everything correctly
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Checked with this command on 2026-12-30: a chat, a 2048 px image and a tool call all worked. The full path from an empty folder was run on the [RTX 5080](../../rtx-5080/mistral-5-nano-mxfp4-basalt/README.md), with the same file and flags.

| `CTX` | Prompt tested, with an image | Result | Prefill | Decode | First token after | RAM left of 62 GiB |
|---|---|---|---|---|---|---|
| 327,680 | 302,858 tokens | all correct | 7,971 tok/s | 249 tok/s | 38 s | 22.7 GiB |
| 786,432 | 759,112 tokens | all correct; called the blue image "navy blue" | 6,446 | 207 | 118 s | 21.2 GiB |
| 983,040 | 951,362 tokens | all correct; "Dodger Blue" | 5,386 | 162 | 177 s | 19.8 GiB |
| 1,048,576 | 1,015,024 tokens | found the planted code, but called the blue image white | 7,643 | 261 | 133 s | 19.0 GiB |

One run per row, so read the speeds as rough. Speeds with images include reading the image.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "max_tokens": 2048
}'
```

- **The model always thinks.** A request with `enable_thinking: false` still used 55 thinking tokens for one sentence. Leave room in `max_tokens`.
- Basalt keeps part of `max_tokens` for the answer: with 1,024 it closed the thinking after 512 tokens, with 4,096 after 3,072.
- Everything else (base URL, images, thinking limits): [client settings](../../runtimes/basalt/README.md#client-settings).

## Expected results

Conditions: `run.sh` with its defaults, one slot, 200 W, 2026-12-30. Every request asked for `reasoning_effort: "low"`. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 372 tok/s: code rewrite 737, log extraction 386, tool call 248, reasoning 270 | 4 seeds each; 16 of 16 outputs passed their check |
| Without drafting (`SPEC=0`) | 153 tok/s: 152, 149, 154, 156 | the same tasks and seeds |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 10,511 | 224 |
| 32K | 10,599 | 213 |
| 128K | 9,251 | 222 |
| 256K | 8,759 | 196 |
| 300K | 8,717 | 194 |

Up to 128K: four replies per row (two on code, two on prose). Above: two.

| Follow-up messages | Prompt | First token after |
|---|---|---|
| First message | 28,747 tokens | 2.7 s |
| Second and third | about 29,000 | 0.2 s, 0.1 s |
| First message | 113,694 tokens | 11.7 s |
| Second and third | about 113,900 | 0.2 s, 0.2 s |

| Drafting depth (`SPEC`) | 0 | 2 | 3 | **4** | 5 | 6 |
|---|---|---|---|---|---|---|
| Decode, tok/s | 153 | 328 | 353 | **372** | 371 | 368 |

Not measured: quality against the original model (the Basalt project publishes [its own precision figures](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/precision/mistral5.md)), agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| llama.cpp with Unsloth's `UD-Q4_K_XL`, my [RTX 8000 settings](../../quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp/README.md) with `-ncmoe 26` | 120 tok/s on the chat tasks, 1,752 tok/s prefill and 87 tok/s decode at 32K, 1,446 and 74 at 128K; 80 of 80 tool calls | slower in every measurement. I stopped its tests above 128K for that reason |
| llama.cpp with fewer expert layers in RAM | `-ncmoe 24` did not load; 29, 31, 34 and 40 gave 105, 94, 90 and 78 tok/s against 112 for 26 | 26 is the fastest that fits a 327,680 context |
| `--prompt-cache 0` | 52 tok/s at 128K on the client's clock in one run and 94 in another, while the engine wrote at about 200 | Basalt reads the prompt again when it closes the thinking |
| Sizing the server for 1M context by default | the same decode on short chats (373 tok/s) | works, but leaves 4 to 5 GiB less system RAM |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| Replies end while the model is still thinking | raise `max_tokens` |
| Long chats decode far below the table | check that `--prompt-cache 0` is not set |

## Sources and credits

- Model: Mistral AI, [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- Runtime and model file: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt).
- For the comparison: [llama.cpp](https://github.com/ggml-org/llama.cpp), GGUF by [Unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
