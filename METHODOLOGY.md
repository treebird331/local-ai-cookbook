# Methodology

How the numbers in the recipes were measured. Every recipe states which of these methods produced its table.

## Rules

| Rule | Detail |
|---|---|
| Client side | every figure is timed by a client from outside the server (streamed chunks, wall clock). Server-reported counters are not used for results. |
| Dated | every table names the date of the measurement. Where a day was not recorded, the table says so. |
| One machine | all results come from one host, described in [hardware/arc-pro-b70.md](hardware/arc-pro-b70.md) and [hardware/quadro-rtx-8000.md](hardware/quadro-rtx-8000.md) (the two cards take turns in its single PCIe slot), unless a recipe names another host. The RTX PRO 4500, RTX 5080 and two-card results come from [rented machines](#one-suite-on-rented-machines-2026-12-30). They do not predict other hardware. |
| Warm service | image and video timings start with the model service already running and the models loaded. The first job after a start also loads weights from disk and is reported separately when it was recorded. |
| One change per A/B | a comparison changes one thing (a flag, a quantisation, a patch) and keeps prompts, seed and the rest of the stack identical. When more than one thing changed, the result is not used as evidence for either. |
| Medians | repeated runs are summarised by the median; minimum and maximum are given where recorded. |
| Not measured | a number the sources do not contain is written "not measured". Nothing is estimated unless the table says "estimate" and names the basis. |
| Units | tok/s = tokens per second; s = seconds; GiB = 1024^3 bytes; GB = 10^9 bytes (used only where a source used it). TTFT = time to first token. |

## LLM measurements (gpubench, 2026-11-13)

A client-side suite, run by the author, that targets any OpenAI-compatible server. Used for the Qwen3.8-27B recipe.

| Measure | How |
|---|---|
| Token counts | before a run, two prompts of different length calibrate server tokens per fixture token, so "32K" is 32K tokens of the server's own tokenizer |
| Cold prefill | every request starts with a unique tag so no prefix is cached; prefill tok/s = prompt tokens / TTFT. 5 repetitions up to 16K-token prompts, 3 above |
| Decode | tok/s after the first token (TTFT excluded), streamed chunks; 3 repetitions, a different topic per repetition; thinking off. One streamed chunk can hold several tokens under speculative decoding. |
| Warm follow-up | the next turn of the same conversation, so the prefix is reusable; "mid-edit" inserts one line at 50% of the prompt, so only the first half is reusable |
| Agent session | 20 turns, a scripted history of about 22K tokens plus 2K tokens of tool output per turn, identical for every run |
| Concurrency | 1, 2, 4, 8 simultaneous streams at 4K and 32K prompts; total tok/s across streams |
| Load time | service stop, start, until the first token |
| Power and temperature | a sampler reads the GPU's power, temperature and memory counters during each workload; energy = integrated power over the request window |
| Correctness gate | 34 short questions with checkable answers; a sanity check, not a quality benchmark |

The suite is not published; the figures in the recipes are the reported medians.

## Earlier vLLM campaign (2026-08-19)

An A/B campaign using the harness from the upstream B70 cookbook ([SergiioB/intel-arc-pro-b70-inference-cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook)):
512-token prompt and 128-token output, 5 repetitions, greedy, cold cache, decode rate = tokens after the first token / time after the first token, measured at the client.
It compared MTP depths and draft precision on a different configuration (prefix cache off); the recipe reports it separately from the 2026-11-13 table.

## Image and video timings

| Measure | How |
|---|---|
| Image | wall clock from queueing the sampling graph to the saved file, with the text-encoder step reported separately for the H3 models; medians of warm repetitions in the gpubench baseline (2026-11-13), single timed runs in the project sheet (2026-11-11) |
| Video | the same, for a 5 s clip at 24 fps; "past the card" is how far the working set exceeded the card's VRAM and spilled into host RAM, as recorded in the project notes |
| Seconds per step | the per-step time of the sampling loop. How it was read is not recorded in my notes; the total seconds also include model load and decode, so steps x s/step is less than the total |

## Gemma-4-31B

The only decode figure (15.47 tok/s, thinking off) comes from an earlier benchmark harness of the author's (protocol `uniform-v1`, 2026-07-15) that is not the gpubench suite and is not published.
VRAM figures come from load tests on 2026-06-19 (peak resident VRAM after load at the stated context). Everything else for that recipe is "not measured".

## LLM serving metrics (RTX 8000 harness)

Used for the RTX 8000 LLM recipes and [the comparison](comparisons/local-llm-comparison.md). A client-side harness of the author's that is not published; every figure is timed from outside the server.
Numbers from different harnesses are not comparable with each other: the comparison page lists what each one cannot be compared with.

| Metric | Definition |
|---|---|
| Decode, geometric mean of four workloads | exp(mean(ln x)) of decode tok/s over code_rewrite, log_extract, tool_call and reasoning at production sampling (temperature 1.0), one stream, one repetition (the Inkling-2-Mini drafter grid used two; its page says so) |
| Prefill at depth | prompt tokens / prompt time for a prompt of N tokens, cold unless the table says the cache was reused |
| Decode at depth | decode tok/s after a prompt of N tokens; a page names which sweep (context sweep or KV-depth sweep), its `-c` and its decode length. The Qwen4 recipe decodes 2,048 tokens per depth with thinking off; older rows used fewer (256 or 64 tokens), which under-reads speculation and is noisier |
| Hermes log bench | one real agent task over logs: wall time to completion in seconds plus a 0-100 score; the reasoning effort is stated per row, and rows at different efforts are not comparable |
| agent-bench | `agent-main`, 33 tasks, and `agent-hard`, 14 tasks, run through an agent framework pinned to a snapshot; pass count and mean seconds per task, thinking at the server default |
| KLD / top-1 | `llama-perplexity --kl-divergence` against a reference quant, 40 chunks of 512 tokens of wikitext-2 and of agent logs (one log fixture repeated to fill the chunks); comparable only against the same reference and corpus |
| VRAM | peak MiB from `nvidia-smi` during the run; depends on context, KV type, speculation, `-ub` and vision |
| Max context | the largest `-c` whose server loads AND answers a first request (a server that starts but closes the connection on the first request does not count) |

## One suite on rented machines (2026-12-30)

To compare cards I don't own, I rented machines on Vast.ai for one night and ran one script everywhere, my own RTX 8000 included. Used for the [RTX PRO 4500](rtx-pro-4500/README.md) and [RTX 5080](rtx-5080/README.md) recipes and the [card comparison](comparisons/gpu-comparison-2026-12.md).

| Part | How |
|---|---|
| Gate | three known-answer questions; a setup that misses one is not measured |
| Chat tasks | the four tasks of the RTX 8000 harness (code rewrite, log extraction, tool call, reasoning), production sampling, 4 seeds each, geometric mean over the tasks |
| Speed by prompt length | ordinary chat requests over real code and prose at 8K, 32K, 128K, 256K and 300K tokens, up to 1,024 output tokens. Two code and two prose prompts up to 128K, one of each above |
| No cached prompts | the prompts of the speed and long tests start with a random string |
| Thinking | chat tasks and tool calls with the effort I use at home: `high` for Qwen4, `low` for Glimmer and Mistral. Qwen4's speed and long tests ran with thinking off |
| Long test | a prompt of about 300K tokens with a planted code word plus a 2048 px image. Pass = the right code word and the right colour in the opening lines of the reply |
| Largest context | the same test with a prompt that fills the window, from 1,048,576 tokens downwards |
| Tool calls | 80 requests with nested arguments. Correct = the call parses and the arguments match. A clarifying question instead of a call counts as not correct |
| Clock | Basalt, T-Engine and Strata: my client's clock, from the first token on. llama.cpp: the server's own timings for the same request |
| Memory and power | highest `nvidia-smi` reading during the request |

Limits: rented machines differ in processor and RAM, I had each for a few hours, and most rows are one to four replies. Read differences under about 5% as equal.
A rented RTX 8000 decoded Qwen4 17% slower than mine with the same build, so two machines with the same card can differ by more than that.

## Reproducing

Run your own client against the same server settings. Compare against these tables only on the same stack (pinned image, same flags).
