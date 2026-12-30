# Which card for Qwen4-35B, Mistral 5 Nano and Muse Glimmer 1.5? (2026-12-30)

I wanted to know what to run these three models on: keep my Quadro RTX 8000, add a second one, or buy a new card. So I ran the same tests on each option in one night.

![Tokens per second on three cards](../assets/gpu-comparison-2026-12.png)

## Short answer

- **Both new cards leave the RTX 8000 far behind on these models**: 3 to 4 times the decode on the chat tasks and 5 to 20 times the prefill at 128K. Part of that is the card, part is Basalt, which only runs on the new ones.
- **Qwen4 is as fast on the 16 GB card as on the 32 GB card**, from the same 4-bit file.
- **The RTX PRO 4500 is ahead on the other two**: Mistral 5 Nano decodes 1.1 to 1.4 times as fast and leaves about 23 GiB of a 64 GB machine free instead of 5, and Glimmer runs in Meta's own 4-bit release with a million tokens of context.
- **The old chip can do more than llama.cpp gets out of it.** T-Engine, written for this generation, ran Qwen4 at 354 tok/s on a single 24 GB Quadro RTX 6000. My RTX 8000, the same chip, does 159 in llama.cpp. I have not run T-Engine on the RTX 8000 yet.
- **A second old card adds little to Qwen4.** In llama.cpp two cards that share the work on every token (`-sm tensor`) were slower than one. In T-Engine the chat tasks stayed the same, long chats decoded 1.2 times as fast at 32K and 1.4 times at 300K, and prompts were read about 1.7 times as fast. For Mistral 5 Nano, two cards with T-Engine reached 230 tok/s, about 60% of one RTX PRO 4500.

## What was tested

| Name here | Cards | Where | Engine |
|---|---|---|---|
| RTX PRO 4500 | one RTX PRO 4500 Blackwell 32 GB | rented | Basalt v0.12.0 and llama.cpp |
| RTX 5080 | one GeForce RTX 5080 16 GB | rented | Basalt v0.12.0 |
| RTX 8000 | one Quadro RTX 8000 48 GB (2018) | my PC | llama.cpp |
| 2x RTX 8000 | two Quadro RTX 8000 48 GB with NVLink | rented | llama.cpp; Strata for Mistral 5 Nano |
| 2x RTX 6000 | two Quadro RTX 6000 24 GB, no NVLink | rented | T-Engine, on both cards and on one |

- The two RTX 6000 sat on different processors without NVLink, so the T-Engine rows are likely lower than a pair with NVLink would reach.
- The Quadro RTX 6000 has the same chip and memory speed as the RTX 8000 with half the memory. It stands in for a second RTX 8000 because T-Engine crashed on the RTX 8000 pair I rented.
- **RTX 8000 numbers differ from my recipes for it** (167, 76 and 100 tok/s for Qwen4, Mistral and Glimmer; here 159, 86 and 156). The four tasks are the same, but the llama.cpp build is another one, and Mistral and Glimmer ran with thinking effort `low` here instead of `high`.
- Engines: [Basalt v0.12.0](../runtimes/basalt/README.md), [T-Engine 5753e10](https://github.com/Adamyno/T-Engine/tree/5753e10e08a30b71777afa6a7eba4a17df6d0a28), [Strata 60ae5d1](https://github.com/Niko1221/Strata/tree/60ae5d102c20aa51bde0eeb77ab4cb21d935973b), and one llama.cpp build (b13810) with support for all three models. Method, prompts and limits: [METHODOLOGY.md](../METHODOLOGY.md#one-suite-on-rented-machines-2026-12-30).
- Chat tasks = geometric mean of four short tasks with drafting on. All speeds are tok/s for one user.
- Context tested = the longest prompt, with an image, that got both check questions right in a clean answer, without the model's reasoning in it. Dates mark numbers from my earlier recipes.
- T-Engine has no tokenizer endpoint, so my script sized its prompts by word count. Its code prompts came out about 1.6 times longer than the column says, which makes its long-prompt speeds look a little worse than they are.

## Qwen4-35B-A3B

| Setup | Model file | Chat tasks | Prefill 32K | Decode 32K | Prefill 128K | Decode 128K | Decode 300K | Context tested | Tool calls |
|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 4500, Basalt | NVFP4 | 689 | 20,525 | 386 | 18,745 | 366 | 339 | 759,971 | 76/80 |
| RTX 5080, Basalt | NVFP4, part in RAM | 669 | 22,573 | 387 | 21,092 | 353 | 322 | 759,971 | 74/80 |
| RTX 5080, Basalt | STQ 3-bit | 720 | 13,126 | 375 | 12,952 | 346 | 277 | 304,039 | 70/80 |
| RTX PRO 4500, llama.cpp | UD-Q4_K_XL | 290 | 5,967 | 181 | 5,395 | 164 | 140 | 302,058 (image encoder on the CPU) | 72/80 |
| RTX 8000, llama.cpp | UD-Q5_K_XL | 159 | 2,470 | 98 | 2,138 | 90 | 78 | 599,470 (2026-12-13) | 64/80 |
| 2x RTX 8000, llama.cpp | UD-Q5_K_XL | 101 | 2,194 | 75 | 1,986 | 68 | 53 at 400K | 431,813 | 76/80 |
| 1x RTX 6000, T-Engine | 4-bit experts, 8-bit dense layers | 354 | 2,518 | 174 | 2,379 | 165 | 125 | 589,191 | 71/80 |
| 2x RTX 6000, T-Engine | the same | 353 | 4,156 | 209 | 3,932 | 194 | 175 | 1,029,175 | 65/80 |

- **Longer prompts with Qwen4.** On my RTX 8000 it still named the code word and the colour at 632,458 and 694,809 tokens, but with its reasoning in the answer. At 757,989 it said there was no code word and no image.
- On the rented machines, nearly every missed tool call was a question: the model asked for a missing date or time instead of calling. It happens with every engine.
- **Two RTX 8000 were slower than one with llama.cpp**: 101 against 133 on the same rented machine, with `-sm tensor` and NCCL. I did not measure the simpler layer split.
- **T-Engine ran the chat tasks as fast on one RTX 6000 as on two**: 354 against 353. The second card helps with long prompts. These two cards have no NVLink; a linked pair may gain something.

## Mistral 5 Nano 95B

| Setup | Model file | In system RAM | Chat tasks | Prefill 32K | Decode 32K | Prefill 128K | Decode 128K | Decode 300K | Context tested | Tool calls |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 4500, Basalt | MXFP4 | 29.4 GiB | 372 | 10,599 | 213 | 9,251 | 222 | 194 | 951,362 | 79/80 |
| RTX 5080, Basalt | MXFP4 | 47.7 GiB | 258 (186 with 3 GiB less free RAM) | 11,662 | 181 | 11,896 | 184 | 171 | 759,111 | 80/80 |
| RTX PRO 4500, llama.cpp | UD-Q4_K_XL (same MXFP4 experts) | 19 of 28 expert layers | 120 | 1,752 | 87 | 1,446 | 74 | not measured | not measured | 80/80 |
| RTX 8000, llama.cpp | UD-Q4_K_XL (same MXFP4 experts) | 9 of 28 expert layers | 86 | 783 | 53 | 583 | 45 | 32 | 311,752 | 80/80 |
| 2x RTX 8000, Strata | UD-Q4_K_XL (same MXFP4 experts) | none | 85 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| 2x RTX 6000, T-Engine | Mistral's own MXFP4 release | 17.0 GiB | 230 | 4,243 | 169 | 4,249 | 157 | 129 | 1,038,086 | 80/80 |

- The file is 59 GB, so only the RTX 8000 pair holds it without system RAM. Strata did not turn that into speed. T-Engine on the pair would have been the interesting test, and is the one that crashed; its authors publish 259 tok/s without drafting for three RTX 2080 Ti that hold the whole model, against 104 to 143 for two that don't.
- Strata wrote nonsense in its default two-card mode; the numbers are from its other mode (`peer`). The rented pair failed soon after, so I can't say whether the engine or a card was at fault.

## Muse Glimmer 1.5 30B

| Setup | Model file | Chat tasks | Prefill 32K | Decode 32K | Prefill 128K | Decode 128K | Decode 300K | Context tested | Tool calls |
|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 4500, Basalt | NVFP4 (Meta's own 4-bit) | 524 | 6,711 | 126 | 4,651 | 95 | 66 | 1,016,528 | 80/80 |
| RTX 5080, Basalt | STQ 3-bit | 588 | 4,158 | 159 | 3,080 | 105 | 73 | 314,554 | 80/80 |
| RTX PRO 4500, llama.cpp | IQ4_XS | 344 | 2,037 | 82 | 1,628 | 68 | 58 at 256K | not measured | 80/80 |
| RTX 8000, llama.cpp | IQ4_XS | 156 | 744 | 38 | 599 | 30 | 24 | 1,046,000 (2026-12-19, text only) | 80/80 |
| 2x RTX 6000, T-Engine | INT4 (Meta's own) | 101 | 2,380 | 46 | 2,039 | 50 | 59 | 294,997 | 80/80 |

- Glimmer is a dense model: it can't keep parts in system RAM without a big loss of speed, so a 16 GB card needs a 3-bit file.
- T-Engine was slow here: its authors publish a median of 229 tok/s on their own prompts for two RTX 2080 Ti without NVLink. This machine may be part of the reason: its two cards hang on two different processors and exchange data at about 8 GB/s, and a dense model exchanges data at every layer.
- **The 3-bit file is less exact.** By Basalt's own test it picks the original model's top token 92.43% of the time, Meta's 4-bit file 93.10%.

## RTX PRO 4500 or RTX 5080?

| | RTX PRO 4500 | RTX 5080 |
|---|---|---|
| Qwen4 | same file, same speed | same file, same speed |
| Mistral 5 Nano | 1.1 to 1.4 times the decode; about 23 GiB of a 64 GB machine stays free | 4.5 GiB stays free |
| Glimmer | Meta's own 4-bit file | 3-bit file |
| Longest prompt answered correctly | Glimmer 1,016,528 tokens, Mistral 951,362, Qwen4 759,971 | Glimmer 314,554, Mistral 759,111, Qwen4 759,971 |
| Highest power reading | 205 W | 364 W |
| Without Basalt | all three models run in llama.cpp, slower | llama.cpp not measured; none of the three fits in 16 GB with my settings |
| Room for more | image encoder, bigger files, a desktop | nearly full with every recipe |

**My reading:** for Qwen4 alone, the RTX 5080 is enough. For Mistral 5 Nano on a 64 GB machine that also does other work, for Glimmer without a 3-bit file, or for very long documents, the RTX PRO 4500 is worth its extra memory.

**The RTX 5080 and Mistral 5 Nano are tight in 64 GB.** Basalt sizes itself by the RAM that is free when it starts. With 53 GiB free, Mistral decoded at 258 tok/s. With 50 GiB free, it moved some experts to the SSD and decoded at 186. The same machine did both, with nothing else of mine running. A desktop with a browser open will likely land on the slow side; 96 GB should avoid it.

## llama.cpp or a specialised engine?

- On the RTX PRO 4500, Basalt was 1.5 to 3.1 times as fast at decode and 3.3 to 6 times as fast at prefill as llama.cpp (chat tasks and 32K prompts).
- The price is dependence on a small project: Basalt has one main developer and was at version 0.12. llama.cpp runs on nearly any card and gets new models first.
- Basalt needs an NVIDIA card of the Blackwell generation (RTX 50 series, RTX PRO), so it does not run on the RTX 8000. T-Engine and Strata do.

## What went wrong

| Problem | What it was |
|---|---|
| Basalt looked up to seven times slower in long chats | my own setting: [`--prompt-cache 0`](../runtimes/basalt/README.md#two-traps-when-you-measure-it). All numbers here are from runs without that stall |
| T-Engine stopped with "unspecified launch failure" on the rented RTX 8000 pair | one card then needed a reset the host did not allow. I moved the test to two RTX 6000 |
| Rented and own RTX 8000 differ | the rented one was 17% slower on Qwen4 with the same build. Treat the two-card rows as a little low |

## Limits

- One night, one to four replies per number. Differences under about 5% mean nothing.
- The machines differ in processor and RAM speed. That matters most for Mistral 5 Nano, which reads experts from RAM.
- Accuracy was not measured here; the percentages are Basalt's own. My checks only catch broken output.
- Image and video models, noise, temperature and idle power: not measured.
- No prices: they changed weekly while I was looking.
