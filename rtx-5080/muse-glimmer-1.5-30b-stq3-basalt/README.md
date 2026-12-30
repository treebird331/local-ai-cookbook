# Muse Glimmer 1.5 30B STQ 3.0 bpw on one GeForce RTX 5080 16 GB (Basalt)

Muse Glimmer 1.5 30B (Meta; a dense model with vision and a 1,048,576-token native context) served by the prebuilt [Basalt](https://github.com/jesdga95/basalt) v0.12.0.
The text layers are compressed to about 3 bits, so model, drafter and long chats fit on a 16 GB card.

Status: measured on a rented machine on 2026-12-30, not on my own PC. Machine and driver: [hardware/rtx-5080.md](../../hardware/rtx-5080.md).
The same model on other cards: [RTX PRO 4500](../../rtx-pro-4500/muse-glimmer-1.5-30b-nvfp4-basalt/README.md), [Quadro RTX 8000](../../quadro-rtx-8000/muse-glimmer-1.5-30b-iq4xs-llamacpp/README.md), [all cards side by side](../../comparisons/gpu-comparison-2026-12.md).

| Result (RTX 5080, 2026-12-30, one slot) | Value |
|---|---|
| Decode on 4 chat tasks (geometric mean, temperature 1.0) | 588 tok/s; 70 without drafting |
| Decode after a long prompt | 159 tok/s at 32K, 105 at 128K, 73 at 300K |
| Prefill, cold, real text | 4,158 tok/s at 32K, 3,080 at 128K, 2,103 at 300K |
| Context | 327,680 served here, the largest size I tried that loads; a 314,554-token prompt with an image was answered correctly |
| Tool calls | 80 of 80 correct |
| Memory | VRAM peak 15,486 of 16,303 MiB with a 304K prompt; hardly any system RAM |

Drafting does most of the work on short tasks and less on long documents, where fewer drafts are accepted: expect 70 to 160 tok/s in long chats, not the headline number.

**The trade against 4 bits:** by Basalt's own test this file picks the original model's top token 92.43% of the time, Meta's 4-bit release 93.10%. It decodes faster here than the 4-bit release on the RTX PRO 4500, but reads prompts about a third slower.

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | Basalt v0.12.0 (commit `09a63c28`), prebuilt; install and client settings: [runtimes/basalt](../../runtimes/basalt/README.md) | the engine this 3-bit format was made for |
| Weights | `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt`, 14.9 GB, one file | attention at about 3.5 bits per weight, the other text layers at about 3; drafter and image encoder unchanged |
| Speculation | `--spec 16` (the default: DFlash 2, blocks of 16) | 588 tok/s against 70 without |
| KV cache | `--kv int8` | about half the size of the default fp16 |
| Context | `--max-context 327680` | the largest size I tried that loads; 360,448 did not |
| VRAM reserve | `--vram-reserve-mib 300` | leaves less of the 16 GB unused. I did not test the default reserve |
| Slots | `--max-running 1` | one user |
| Vision | `--vision dynamic` | the image encoder borrows VRAM only while it reads an image |
| Prompt cache | default (on) | with `--prompt-cache 0` long chats look several times slower, see [the trap](../../runtimes/basalt/README.md#two-traps-when-you-measure-it) |
| Bind | `127.0.0.1` | no API key set |

## Requirements

| Part | Value |
|---|---|
| Card | GeForce RTX 5080 16 GB with nothing else on it. A desktop on the same card takes VRAM this recipe needs |
| Host RAM | less than 10 GB in use, the operating system included |
| Measured on | Ryzen 9 7950X, PCIe 5.0 x16, driver 595.91.07, Ubuntu 24.04 |
| Disk | 14.9 GB for the model, about 2.7 GB for Basalt and the CUDA libraries |
| Load time | about 5 s with the file in the page cache |

## Model

| Item | Value |
|---|---|
| Base model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) |
| Accuracy against the BF16 original | KLD 0.0638, same top token 92.43% of the time. Meta's 4-bit release: 0.0491 and 93.10% (Basalt's [published test](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/precision/museglimmer.md#stq-packs), not mine) |
| Context | 1,048,576 native |

| File | Repository and revision | Bytes | sha256 |
|---|---|---|---|
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) `096ff30a3aaa` | 14878690804 | `5331df43e820378e271b54d5f964c0a4f6859ce45cc21c9a21c9a3fdf40182ed` |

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
```

- [`run.sh`](run.sh) holds the full command. Ready when `curl -s http://127.0.0.1:8080/health` shows `"loaded": true`.
- Run from an empty folder on 2026-12-30: ready after 4 s; a chat, a 2048 px image and a tool call all worked. A request with thinking off still used 25 thinking tokens.

| `CTX` | Prompt tested, with an image | Result | Prefill | Decode | First token after | VRAM peak |
|---|---|---|---|---|---|---|
| 327,680 | 304,126 tokens | all correct | 2,071 tok/s | 70 tok/s | 2 min 27 s | 15,486 MiB |
| 327,680 | 314,554 tokens | all correct | 2,045 | 68 | 2 min 34 s | 15,470 MiB |
| 360,448 and more | none | did not load: not enough VRAM for the chat memory | | | | |

One run per row, so read the speeds as rough.

### The more exact file, for chats up to about 100,000 tokens

The same author's 3.5-bit file is closer to the original model than Meta's own 4-bit release (KLD 0.0353 against 0.0491, same top token 94.27% against 93.10%, by Basalt's test). It is 1.6 GB bigger, which costs context.

```bash
cd models
curl -fLO https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt/resolve/096ff30a3aaa20442b585d613026d3c4b778af8f/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt
echo "fe98f7c78d2a61eb1adf5f296472741af2b61e3b7bf3ca89992d68fcf751536a  Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt" | sha256sum -c -
cd ..
MODEL=models/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt CTX=114688 ./run.sh
```

| | 3.0 bits (default) | 3.5 bits |
|---|---|---|
| Chat tasks | 588 tok/s | 532 tok/s |
| Without drafting | 70 | 64 |
| Prefill / decode at 8K | 4,301 / 173 | 4,296 / 171 |
| Prefill / decode at 32K | 4,158 / 159 | 4,158 / 142 |
| Tool calls | 80 of 80 | 80 of 80 |
| Largest prompt answered correctly, with an image | 314,554 tokens | 108,989 tokens |

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "max_tokens": 2048
}'
```

Everything else (base URL, images, thinking limits): [client settings](../../runtimes/basalt/README.md#client-settings).

## Expected results

Conditions: `run.sh` with its defaults, one slot, 360 W limit, 2026-12-30. Every request asked for `reasoning_effort: "low"`. The long prompts start with a random string, so none is answered from the cache. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md).

| Measure | Value | Conditions |
|---|---|---|
| Chat tasks | 588 tok/s: code rewrite 1,001, log extraction 598, tool call 447, reasoning 447 | 4 seeds each; 16 of 16 outputs passed their check |
| Without drafting (`SPEC=0`) | 70 tok/s: 68, 67, 73, 72 | the same tasks, 2 seeds each |

| Prompt length | Prefill tok/s | Decode tok/s |
|---|---|---|
| 8K | 4,301 | 173 |
| 32K | 4,158 | 159 |
| 128K | 3,080 | 105 |
| 256K | 2,268 | 78 |
| 300K | 2,103 | 73 |

Up to 128K: four replies per row (two on code, two on prose). Above: two.

Not measured: quality against the original model, agent tasks, more than one slot, video input.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| The 3.5-bit file with 327,680 tokens of context | did not load with drafting: 3,542 MiB needed for the chat memory, 2,128 MiB free. With `SPEC=0` it loads, at 64 tok/s on the chat tasks | fine with less context, see Step 2 |
| A 2.5-bit file for more context | not tested | by Basalt's test it matches the original's top token only 89.61% of the time |
| Meta's 4-bit release | not tested on this card | its 14.6 GiB of text weights leave no room for the chat memory, and a dense model can't keep parts in system RAM |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Out of memory at start | something else uses the card, often the desktop. Close it or lower `CTX` |
| `basalt doctor` reports cuBLAS missing | install `cuda-libraries-13-4` and set `CUDA_LIB` if it lives somewhere else |
| `version 'GLIBC_2.38' not found` | the release needs Ubuntu 24.04 or newer |
| Every reply loops | an NVIDIA 615 driver before 615.71.09, by Basalt's documentation. I did not run one |
| Long chats decode far below the table | check that `--prompt-cache 0` is not set |

## Sources and credits

- Model and drafter: Meta, [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
- 3-bit file: [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt).
- Runtime: [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT).
