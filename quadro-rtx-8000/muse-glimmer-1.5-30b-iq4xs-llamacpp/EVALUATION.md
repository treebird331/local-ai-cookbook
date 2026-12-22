# Muse Glimmer 1.5 30B on the RTX 8000: evaluation (2026-12-19 to 2026-12-22)

How each setting in the [recipe](README.md) was chosen. One host, one card (Quadro RTX 8000, driver 580.196.07), one slot. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md);
other models on the same metrics: [comparison](../../comparisons/local-llm-comparison.md). Decision rules were written down before each run; where a rule changed after data, this page says so. Raw result folders are not published.

## Decisions

| Setting | Decision | Evidence |
|---|---|---|
| Quant | IQ4_XS | fastest 4-bit build whose perplexity stays within 3% of Q8_0 on code and on prose |
| Engine | llama.cpp b13489 | ExLlamaV3 is correct but 3.8x slower here; ik_llama.cpp prints random words on this card; vLLM is slower and its checkpoint worse |
| Speculation | DFlash, 15 tokens, probabilistic, behind text reuse | 32.40 to 75.02 tok/s on mixed work; no sign that it changes the answers (limits below) |
| Context | 1,048,576 | fits; a smaller window is not faster |
| KV cache | f16 | q8_0 is slower at 256K |
| Batch | 4096 / 4096 | 8192 is slower, smaller sizes give nothing |
| Reasoning default | `high` | the server's default for clients that send none: `xhigh` costs the same with no gain, lower efforts were not proven equal on hard work. My agent sends `low`, see the end |

## Quant screen (2026-12-19, no drafting)

Gate: perplexity at most 1.03x the Q8_0 reference on both texts (40 windows of 2,048 tokens each, same tokens for every GGUF), mean KLD at most 0.06. Decode: 1,024 greedy tokens after a 32K prompt, 3 repetitions.

| Build | Size GB | Decode at 0 / 32K tok/s | Prefill at 32K tok/s | Perplexity ratio code / prose | Mean KLD | Verdict |
|---|---|---|---|---|---|---|
| **IQ4_XS** (bartowski) | 15.44 | 33.18 / 31.76 | 775 | 1.0085 / 1.0128 | 0.0156 | pass, fastest |
| INT4-Q4_K (Meta, quantisation-aware) | 15.69 | 33.06 / 31.66 | 701 | 1.0169 / 1.0319 | 0.0358 | fails on prose by 0.002 |
| Q4_0 (bartowski) | 16.27 | 31.32 / 30.12 | 775 | 1.0172 / 1.0302 | 0.0229 | fails on prose by 0.0002, slower |
| Q8_0 (ggml-org) | 29.61 | not served | | 1 / 1 | 0 | reference |
| GPTQ-Int4 on vLLM 0.35.0 + a draft pull request | 22.20 | 29.41 / 21.61 | 243 | 1.1208 / 1.1340 | not run | slower and worse |

Two builds miss the limit by very little. The limit was set beforehand, and neither was faster than IQ4_XS, so the outcome does not depend on it.

## Drafting (2026-12-21 and 22)

Mixed work = geometric mean of six workloads at temperature 1.0: effort `high`: code rewrite, log extraction, tool call and reasoning (4 seeds each), and two questions about 32K-token documents, one code and one prose (6 seeds each; the first 1,024 tokens, which are thinking).

| Setup | Mixed work tok/s | Code rewrite | Log extraction | Tool call | Reasoning | Document, code | Document, prose | ms per draft round |
|---|---|---|---|---|---|---|---|---|
| no drafting | 32.40 | 32.7 | 31.8 | 33.1 | 33.2 | 31.8 | 31.8 | |
| DFlash 15, greedy drafts | 63.05 | 83.1 | 83.6 | 82.9 | 71.7 | 39.2 | 38.8 | 69.4 |
| DFlash 15, probabilistic | 68.24 | 89.5 | 96.4 | 83.7 | 88.0 | 39.4 | 40.4 | 69.8 |
| **DFlash 15, probabilistic + text reuse** | **75.02** | 153.1 | 88.5 | 81.3 | 91.0 | 43.8 | 40.6 | 76.7 |

- Draft length: 3, 5, 7 and 10 tokens gave 49.5, 44.5, 41.1 and 67.1 tok/s on an earlier version of the mix, 15 gave 77.1. The dip at 5 to 7 is a Turing kernel switch: batches of 5 to 8 tokens cost more than 16.
- Text reuse: the gain is proven only on code rewrites (1.74x, 95% interval 1.18 to 2.56 over 4 pairs). The other five workloads together: 1.03x, interval 0.95 to 1.11, so no proven gain and no proven loss. Read the step from 68 to 75 as "much faster when text is copied, otherwise the same".
- The document questions gain least (1.28x to 1.38x). Expect that on new text at depth, not 2.3x.
- Confidence cut-offs (0.25, 0.5) with patched small-batch kernels: 69.5 to 74.3 tok/s, below the unpatched build with text reuse.

### Does drafting change the answers?

| Test | Result |
|---|---|
| Tool calls, first run (160 per setup, four task families, 3,000-token budget) | **failed my rule**: 25 calls missing or wrong with drafting, 13 without (one-sided Fisher p = 0.028) |
| Exactness test (122,057 tokens, rules fixed before the data) | passed for the thinking text: the drafted tokens follow the model's own probabilities (mean log-probability drift +0.0009 per token, z = 0.51; distribution test p = 0.59) |
| Tool calls, second run with new seeds (80 per setup, the two families that differed) | 12 with drafting, 23 without |
| The two task families that ran both times, pooled (80 + 80 per setup) | 36 of 160 with drafting, 36 of 160 without |

The first failure stays on record; the second run and the exactness test point to chance. Limits: the exactness test leaves out the tool-call text itself, and 36 against 36 of 160 cannot rule out a difference of about 9 points either way. The difference also has little to do with broken calls:
in the second run, with an 8,000-token budget, every call counted as "missing" (4 with drafting, 12 without) was the model answering in text that it wanted confirmation first,
because the request was a live change or contradicted the data it had just read. None was a malformed call. In the first run, in the same two families, 20 missing calls hit the 3,000-token budget (14 with drafting, 6 without) and 14 ended normally without a call (9 and 5); I had not saved those texts.

## Depth (2026-12-19, no drafting, `-c 1048576`)

Two texts (code, prose), 1,024 greedy tokens; decode is the median of 3 repetitions, prefill one cold run.

| Depth, tokens | Decode tok/s, code / prose | Cold prefill tok/s | Time to first token |
|---|---|---|---|
| 8,192 | 32.6 / 32.6 | 818 | 10 s |
| 32,768 | 31.7 / 31.8 | 773 | 42 s |
| 65,536 | 30.6 / 30.7 | 712 | 92 s |
| 131,072 | 28.6 / 28.7 | 607 | 216 s |
| 262,144 | 25.3 / 25.3 | 463 | 566 s |
| about 1,046,450 | 15.0 / 15.0 | 179 | 5,860 s (98 min) |

A planted code was found at every depth except on the code text at 128K, where the raw completion prompt was continued instead of answered; the same probe worked at 256K and at 1,046K.

With this recipe's drafting (2026-12-22):

| Depth | Decode tok/s, code / prose | Prompt + 1,024 tokens | Without drafting |
|---|---|---|---|
| 131,072 | 63.9 / 55.0 | 237 s | 252 s |
| 262,144 | 57.2 / 35.4 | 586 s | 607 s |

## Context, KV and batch

| Test | Result | Decision |
|---|---|---|
| `-c 409600` against `-c 1048576`, order A B B A | decode 0.999x; VRAM 24.2 against 37.4 GB without the drafter | full context |
| q8_0 KV | a draft round at 256K 99.2 to 110.4 ms; without drafting 25.3 to 11.8 tok/s at 256K; 6 GB less VRAM | f16 |
| `-ub 8192` | does not load at 1M with f16 KV and the drafter; with q8_0 KV cold prefill 569 against 596 tok/s at 128K, 441 against 466 at 256K | 4096 |
| `-ub` 512 / 1024 / 2048 | decode at 32K 31.3 / 32.8 / 31.9 against 32.7 tok/s, one run each | 4096 |
| Q8_0 drafter | 1.009x, 95% interval 0.976 to 1.043, 28 pairs | the 1.88 GB drafter |

Identical prefill runs differ by up to 3% at 256K, so a 2% change in one run is noise.

## Other engines

| Engine | Result on this card |
|---|---|
| ExLlamaV3 1.7.5, 4.5 bits per weight, its own 6.0-bit DFlash drafter | correct answers; mixed work (2 seeds) 17.3 tok/s with drafting and 16.6 without, against 64.9 (greedy DFlash) and 32.4 for llama.cpp; about 230 tok/s prefill at 32K. Its Triton attention kernels have no tensor-core path for sm_75, so a draft round grows from 105 ms on short prompts to 580 ms at 32K |
| ik_llama.cpp `91cf0da` | random words from the GPU with IQ4_XS, INT4-Q4_K and Q4_0; correct from the CPU. Turning off flash attention, smaller batches and a 32K window did not help |
| vLLM 0.35.0 + draft pull request #75696 | see the quant screen |
| SGLang, ExLlamaV2 | no support for this card or for this model |

ik_llama.cpp looked fast until I read its answers. Ask a new engine three questions with known answers before trusting any speed number.

## Reasoning effort

Five easy questions, greedy, once each: all efforts 5 of 5 correct.

| Effort | Mean time | Tokens |
|---|---|---|
| low | 3.9 s | 626 |
| medium | 8.7 s | 1,417 |
| high | 12.6 s | 2,051 |
| xhigh | 12.5 s | 2,041 |

The same question on a real agent task: read a 24-hour log of four services through a terminal and write a graded report (3 runs each, 2026-12-22). I set the rule before the runs: use the lowest effort whose three runs all score 100.

| Effort | Score | Wall time of the 3 runs | Median | Generated tokens |
|---|---|---|---|---|
| **low** (my agent's setting) | 100, 100, 100 | 32.4, 32.5, 32.9 s | 32.5 s | 1,104 to 1,313 |
| medium | 100, 100, 100 | 43.3, 44.4, 50.8 s | 44.4 s | 1,908 to 2,159 |
| high | 100, 100, 100 | 51.5, 51.6, 72.3 s | 51.6 s | 2,399 to 2,885 |

Qwen4-35B-A3B at low effort scored 100 with a median of 29.3 s on the same task. The task cannot separate the efforts by quality, only by time.
