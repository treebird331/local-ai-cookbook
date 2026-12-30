# Mistral 5 Nano 95B MoE (native MXFP4 experts) on one GeForce RTX 5080 16 GB (Basalt)

Mistral 5 Nano (Mistral AI, preview; repository name NemoChonk-Nano-95B-A7B; a mixture-of-experts model with 95B parameters, about 7B of them active per token, vision and a 1,048,576-token native context)
served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0. The model file is 59.2 GB and the card has 16 GB, so all experts live in system RAM (47.7 GiB) and the card keeps copies of the ones in use.
The experts are Mistral's own 4-bit release, repacked without rounding them again: the same file as on the RTX PRO 4500.

Status: measured on a rented machine on 2026-12-30, not on my own PC. Machine and driver: [hardware/rtx-5080.md](../../hardware/rtx-5080.md).
The same model on other cards: [RTX PRO 4500](../../rtx-pro-4500/mistral-5-nano-mxfp4-basalt/README.md), [Quadro RTX 8000](../../quadro-rtx-8000/mistral-5-nano-mxfp4-llamacpp/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX 5080, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 258 tok/s with 53 GiB of RAM free at the start, **186 with 50 GiB** |
| Decode after a long prompt | 181 tok/s at 32K, 184 at 128K, 171 at 300K |
| Prefill, cold, real text | 11,662 tok/s at 32K, 11,896 at 128K, 11,096 at 300K |
| Context | 327,680 served here; a 759,111-token prompt with an image was answered correctly at 786,432 |
| Follow-up message in a 114K-token chat | starts after 0.4 to 0.5 s |
| Tool calls | 80 of 80 correct |
| Memory | VRAM peak 15,304 of 16,303 MiB; **a 64 GB machine is nearly full**: 4.5 GiB of system RAM stayed free |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | keeps the experts in RAM and caches the busy ones on the card, which is what makes 16 GB enough |
| Weights | `Mistral-5-Nano-Preview-MXFP4.basalt`, 59.2 GB, one file | experts bit for bit as released; attention and output head in 8-bit float; image encoder in 16-bit |
| Expert placement | automatic | 4.3 GiB of dense layers on the card, 47.7 GiB in RAM. 63 to 74% of expert lookups were answered from the card in long chats, by the server's own log |
| Speculation | `--spec 4` (the default: MTP head, up to 3 drafts) | 186 tok/s against 154 without, both with about 50 GiB free. Depths 2 to 6 were equally fast |
| KV cache | `--kv int8` | same size as the default `fp8` for this model. I did not compare the two |
| Context | `--max-context 327680` | enough for 300K-token prompts; up to 786,432 worked, see Step 2 |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | with `--prompt-cache 0` long chats look several times slower, see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Sampling | server defaults: temperature 1.0, top-p 1.0, min-p 0.005 | the model card's values |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | GeForce RTX 5080 16 GB with nothing else on it |
| Host RAM | 64 GB is the minimum, with little else running: 6.9 GiB stayed free with short prompts, 4.5 GiB with a 303K-token one. With 96 GB you could use the PC for something else at the same time |
| Measured on | Ryzen 9 7950X, PCIe 5.0 x16, driver 595.91.07, Ubuntu 24.04, RAM bandwidth 42 GB/s |
| Disk | 59.2 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | about 19 s with the file in the page cache |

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
CTX=786432 ./run.sh         # the longest setting that worked
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Run from an empty folder on 2026-12-30: ready after 22 s; a chat, a 2048 px image and a tool call all worked.

| `CTX` | Prompt tested, with an image | Result | Prefill | Decode | First token after | RAM left of 62 GiB |
|---|---|---|---|---|---|---|
| 327,680 | 302,859 tokens | all correct | 9,957 tok/s | 190 tok/s | 30 s | 4.5 GiB |
| 786,432 | 759,111 tokens | all correct; "Royal Blue" | 7,460 | 133 | 1 min 42 s | 6.3 GiB |
| 1,048,576 | 1,015,021 tokens | stopped: it read at 188 tok/s, which would have taken 90 minutes. Basalt had moved 1,392 experts (4.3 GiB) to the SSD and had no VRAM left for its prompt buffers. This start also found only 49 GiB of RAM free; I did not repeat it with 53 | | | | |

One run per row, so read the speeds as rough.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "max_tokens": 2048
}'
```

- **The model always thinks**, even with `enable_thinking: false`. Leave room in `max_tokens`.
- Basalt keeps part of `max_tokens` for the answer: with 4,096 it closes the thinking after 3,072 tokens.
- Everything else (base URL, images, thinking limits): [client settings](../../runtimes/basalt/README.md#client-settings).

## Expected results

Conditions: `run.sh` with its defaults, one slot, 360 W limit, 2026-12-30. Every request asked for `reasoning_effort: "low"`. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 258 tok/s: code rewrite 389, log extraction 300, tool call 187, reasoning 204 | 4 seeds each; 16 of 16 outputs passed their check |
| Without drafting (`SPEC=0`) | 154 tok/s: 153, 155, 153, 155 | the same tasks, 2 seeds each |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 8,214 | 187 |
| 32K | 11,662 | 181 |
| 128K | 11,896 | 184 |
| 256K | 11,320 | 168 |
| 300K | 11,096 | 171 |

Up to 128K: four replies per row (two on code, two on prose). Above: two.
Prefill is higher than in my RTX PRO 4500 recipe. That card was measured in a machine with slower RAM and runs at 200 W, so I can't say how much is the card.

| Follow-up messages (start with about 50 GiB free) | Prompt | First token after |
|---|---|---|
| First message | 28,747 tokens | 2.5 s |
| Second and third | about 28,900 | 0.4 s, 0.3 s |
| First message | 113,693 tokens | 9.3 s |
| Second and third | about 113,900 | 0.5 s, 0.4 s |

**Free RAM at the start decides the speed.** Basalt sizes itself once, when it starts, and prints what it found: `ram floor 5.3 GiB of 53.3 GiB free`.

| Free RAM Basalt found | What it did | Chat tasks |
|---|---|---|
| 53.3 GiB | all experts in RAM | 258 tok/s |
| about 50 GiB | 29 to 87 experts on the SSD, and more VRAM given to fixed experts instead of the cache | 185 to 192 tok/s |

The same machine gave both numbers with nothing else of mine running, and I don't know why: every start came about ten seconds after the previous server had stopped, and I can't see what the host of a rented machine does. Look for `experts on SSD` in the log. If it is there, free some RAM and start again.

| Drafting depth (`SPEC`), about 50 GiB free | 0 | 2 | 3 | **4** | 6 |
|---|---|---|---|---|---|
| Decode, tok/s | 154 | 185 | 187 | 186 | 192 |

Not measured: quality against the original model (the Basalt project publishes [its own precision figures](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/precision/mistral5.md)), agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| `CTX=1048576` | reads at 188 tok/s | not enough RAM and VRAM: experts on the SSD and no room for the prompt buffers |
| llama.cpp | not tested on this card | on the RTX PRO 4500 it was 3 times slower at decode with a third of the expert layers on the card. With none of them there it still used 16,168 MiB, too tight for this card, and dropped to 78 tok/s |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The log says `checkpoint pool off` | too little free RAM for Basalt's saved chat states. I saw it on the starts with 53 GiB free. Follow-up messages were only timed with 50 GiB free, when the pool was on, so I don't know how fast they are without it |
| Much slower than the table, and the log says `experts on SSD` | too little free RAM at the start. Close other programs and start again |
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| Replies end while the model is still thinking | raise `max_tokens` |

## Sources and credits

- Model: Mistral AI, [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- Runtime and model file: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT), [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt).
