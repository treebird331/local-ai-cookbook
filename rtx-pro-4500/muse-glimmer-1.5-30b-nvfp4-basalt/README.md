# Muse Glimmer 1.5 30B NVFP4 on one RTX PRO 4500 Blackwell 32 GB (Basalt)

Muse Glimmer 1.5 30B (Meta; a dense model with vision and a 1,048,576-token native context) served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0,
with Meta's own 4-bit release and its DFlash 2 drafter in one file.

Status: measured on a rented machine on 2026-12-30, not yet on my own PC. Machine and driver: [hardware/rtx-pro-4500.md](../../hardware/rtx-pro-4500.md).
The same model on other cards: [Quadro RTX 8000](../../quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX PRO 4500, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 524 tok/s; 53 without drafting |
| Decode after a long prompt | 126 tok/s at 32K, 95 at 128K, 66 at 300K |
| Prefill, cold, real text | 6,711 tok/s at 32K, 4,651 at 128K, 3,013 at 300K |
| Context | 1,048,576 served here; a 1,016,528-token prompt with an image was answered correctly |
| Follow-up message in a 114K-token chat | starts after 0.2 s |
| Tool calls | 80 of 80 correct |
| Memory | VRAM peak 20,386 of 32,623 MiB with a 304K prompt; hardly any system RAM |

Drafting does most of the work on short tasks and less on long documents, where fewer drafts are accepted: expect 65 to 130 tok/s in long chats, not the headline number.

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | faster than llama.cpp on the same card in every measurement, see "Tried and rejected" |
| Weights | `Muse-Glimmer-1.5-30B-NVFP4.basalt`, 19.3 GB, one file | Meta's NVFP4 release, repacked without changing a bit |
| Speculation | `--spec 16` (the default: DFlash 2, blocks of 16) | 524 tok/s against 53 without. Shorter blocks were slower: 12 gave 383, 8 gave 301 |
| KV cache | `--kv int8` | about half the size of the default fp16 |
| Context | `--max-context 1048576` | the model's full window; the cache grows only as a chat needs it |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | with `--prompt-cache 0` long chats look up to six times slower, see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | NVIDIA RTX PRO 4500 Blackwell 32 GB. The 304K test peaked at 20,386 MiB |
| Host RAM | about 6 GB in use |
| Measured on | Threadripper PRO 9975WX, PCIe 5.0 x16, driver 580.196.07, Ubuntu 24.04 |
| Disk | 19.3 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | under 5 s with the file in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Meta's NVFP4 release |
| Accuracy against the BF16 original | KLD 0.0493, same top token 93.09% of the time (Basalt's [published test](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/precision/museglimmer.md), not mine) |
| Context | 1,048,576 native |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `Muse-Glimmer-1.5-30B-NVFP4.basalt` | [`jesdga/Muse-Glimmer-1.5-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) `cc9927ff66a1` | 19307681408 | `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e` |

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
./run.sh
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Run from an empty folder on 2026-12-30: ready after 3 s; a chat, a 2048 px image and a tool call all worked. A request with thinking off still used 21 thinking tokens.

| Prompt tested, with an image | Result | Prefill | Decode | First token after | VRAM peak |
|---|---|---|---|---|---|
| 304,125 tokens | all correct | 2,957 tok/s | 71 tok/s | 1 min 43 s | 20,386 MiB |
| 1,016,528 tokens | all correct | 1,203 | 42 | 14 min 5 s | 25,176 MiB |

One run per row, so read the speeds as rough.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "max_tokens": 2048
}'
```

Everything else (base URL, images, thinking limits): [client settings](../../runtimes/basalt/README.md#client-settings).

## Expected results

Conditions: `run.sh` with its defaults, one slot, 200 W, 2026-12-30. Every request asked for `reasoning_effort: "low"`. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 524 tok/s: code rewrite 981, log extraction 564, tool call 357, reasoning 382 | 4 seeds each; 16 of 16 outputs passed their check |
| Without drafting (`SPEC=0`) | 53 tok/s: 52, 51, 54, 54 | the same tasks |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 7,255 | 153 |
| 32K | 6,711 | 126 |
| 128K | 4,651 | 95 |
| 256K | 3,281 | 70 |
| 300K | 3,013 | 66 |

Up to 128K: four replies per row (two on code, two on prose). Above: two.

| Follow-up messages | Prompt | First token after |
|---|---|---|
| First message | 28,521 tokens | 4.1 s |
| Second and third | about 28,800 | 0.1 s |
| First message | 112,207 tokens | 22.4 s |
| Second and third | about 112,400 | 0.2 s |

| Drafting block (`SPEC`) | 0 | 8 | 12 | **16** |
|---|---|---|---|---|
| Decode, tok/s | 53 | 301 | 383 | **524** |

Not tried on this card: a community [3.5-bit file](../../rtx-5080/muse-glimmer-1.5-30b-stq3-basalt/README.md#the-more-exact-file-for-chats-up-to-about-100000-tokens) that is smaller and, by Basalt's test, closer to the original (94.27% against 93.10%). On the RTX 5080 that format read prompts more slowly than this one does here.

Not measured: quality against the original model, agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| llama.cpp with the IQ4_XS file and drafter from my [RTX 8000 recipe](../../quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md), 448,000 context | 344 tok/s on the chat tasks; 2,037 tok/s prefill and 82 tok/s decode at 32K, 1,628 and 68 at 128K, 1,280 and 58 at 256K; 80 of 80 tool calls; VRAM peak 30,186 MiB | slower in every measurement, with less than half the context |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| Long chats decode far below the table | check that `--prompt-cache 0` is not set |

## Sources and credits

- Model and drafter: Meta, [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
- Runtime and model file: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [`jesdga/Muse-Glimmer-1.5-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt).
- For the comparison: [llama.cpp](https://github.com/ggml-org/llama.cpp) and the files credited in the RTX 8000 recipe.
