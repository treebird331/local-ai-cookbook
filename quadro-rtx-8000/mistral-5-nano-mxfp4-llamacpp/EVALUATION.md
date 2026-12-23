# Mistral 5 Nano on the RTX 8000: evaluation (2026-12-23)

How each setting in the [recipe](README.md) was chosen, in one night. One host, one card (Quadro RTX 8000, driver 580.196.07), one slot, llama.cpp b13642. Harness terms: [METHODOLOGY.md](../../METHODOLOGY.md);
other models on the same metrics: [comparison](../../comparisons/local-llm-comparison.md). Decision rules were written down before each run; where a rule changed after data, this page says so. Raw result folders are not published.

## Decisions

| Setting | Decision | Evidence |
|---|---|---|
| Quant | the build with Mistral's own MXFP4 experts | within 15% of the fastest build that loads, which was the rule |
| Expert placement | 9 of 28 expert layers in RAM, cached on the GPU | the cache beats computing them on the CPU by 20% |
| Speculation | text reuse (12/30) + MTP, 2 tokens, probabilistic | 49.2 to 67.2 tok/s on mixed work |
| MTP head | the small one (1.93 GB) | the large one left no room for large images |
| Context | 327,680 | 409,600 leaves too little host RAM |
| KV cache, batch | q8_0, 2048 | f16 and 4096 do not fit; 1024 reads prompts slower |
| Prompt cache | 2,560 MiB | a 270K-token session survives an interruption |
| Default model | no | Qwen4-35B-A3B does the same tasks 2 to 4 times faster |

Mixed work = geometric mean of six workloads at temperature 1.0: code rewrite, log extraction, tool call and reasoning, and two questions about 32K-token documents, one code and one prose (1,024 tokens each).
"Chat" is the first four, "documents" the last two. Unless noted: 2 seeds per chat task, 1 per document.

## Quant (no drafting, `-c 262144`)

Rule, fixed before the runs: the fastest build wins, but the MXFP4 build wins if it is within 15% of the fastest, because the experts were trained in that format.

| Build | Size GB | Chat tok/s | Prefill, 28,796 real tokens | Placement |
|---|---|---|---|---|
| **MXFP4** (Unsloth UD-Q4_K_XL) | 53.38 | 51.6 | 1,009 tok/s | 8 expert layers in RAM, cached; projector on the GPU |
| IQ3_S (Xylolabs) | 44.18 | 54.9 | 1,192 tok/s | all experts on the GPU; loads only with the projector on the CPU |

With the final kind of drafting the gap was 8%: 71.8 against 66.4 tok/s on mixed work, IQ3_S still with its projector on the CPU. The rule kept the MXFP4 build.
I did not measure KLD or perplexity of either file. Published figures: 0.0016 for the Unsloth file against [their own 8-bit file](https://unsloth.ai/docs/models/mistral-5-nemochonk), 0.0248 for IQ3_S against [the original](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF). The references differ, so read them as a rough order only.

## Expert placement (MXFP4, no drafting, `-c 262144`)

A layer in RAM can be computed by the CPU, or its experts can be uploaded on demand and kept in a GPU cache. The cache size is whatever VRAM is left.

| Expert layers in RAM | Cache MiB | Other change | Chat tok/s | Prefill, 28,796 real tokens | Host RAM left, MiB |
|---|---|---|---|---|---|
| 6 | none, CPU computes | | 42.2 | 883 | 24,629 |
| 5 | none, CPU computes | `-ub 1024` | 44.3 | 690 | 25,355 |
| 7 | 804 | | 49.2 | 961 | 11,673 |
| 8 | 3,368 | | 50.7 | 1,007 | 10,398 |
| **8** | **3,368** | **CPU computes half of the misses** | **51.6** | **1,006** | **9,847** |
| 8 | 3,368 | CPU computes 95% of the misses | 50.1 | 1,006 | 9,869 |
| 8 | 5,970 | half of the misses, projector on the CPU | 53.3 | 1,103 | 8,600 |
| 10 | 5,694 | | 51.6 | 993 | 6,802 |
| 10 | 7,492 | `-ub 1024` | 52.1 | 811 | 7,337 |

- More layers in the pool give more cache per layer, but the gain runs out: from 8 to 10 layers the hit rate rose from 68% to 75% and decode by 1.7%.
- 6, 8 and 12 CPU threads gave 53.32, 53.32 and 53.30 tok/s on the projector-on-CPU setup.
- The projector on the CPU was the fastest setup and unusable: 122.5 s for a 2048 x 2048 image and 58.9 s for 1280 x 800, against 4.3 s and 2.7 s on the GPU. I had set 15 s as the limit.
- The cache works inside the compute graph for batches of up to 8 tokens, and borrows part of the large work buffer for batches of up to 31. That second limit decides the length of text copies below.

## Drafting (MXFP4, `-c 262144`)

All with the 3.53 GB MTP head. Setups with MTP run with 9 expert layers in RAM and a 1,003 MiB cache, because the head takes the VRAM; that cost is included.

| Setup | Chat | Documents | Mixed work | Prefill, 32,812 real tokens |
|---|---|---|---|---|
| no drafting | 51.4 | 45.1 | 49.2 | 932 |
| MTP, 1 token | 63.5 | 51.0 | 59.0 | 782 |
| MTP, 2 tokens, greedy | 66.4 | 47.5 | 59.4 | 783 |
| MTP, 2 tokens, probabilistic | 67.7 | 50.6 | 61.5 | 783 |
| MTP, 3 tokens, greedy | 63.8 | 41.9 | 55.5 | 783 |
| MTP, up to 3 tokens, stops below 60% confidence | 64.8 | 44.0 | 56.9 | 784 |
| text reuse 7/7 | 62.6 | 44.8 | 56.0 | 933 |
| text reuse 12/30 | 71.4 | 44.7 | 61.1 | 932 |
| **text reuse 12/30 + MTP 2 probabilistic** | **75.4** | **51.6** | **66.4** | **783** |
| text reuse 12/48 + MTP 2 probabilistic | 57.6 | 49.4 | 54.7 | 783 |

- The winner again with 4 seeds per chat task and 3 per document: 77.4 / 50.7 / 67.2. Quality checks: 16 of 16.
- By task, winner against no drafting: code rewrite 113.0 against 51.7, log extraction 71.9 against 47.3, tool call 64.8 against 53.6, reasoning 68.2 against 53.4.
- Each extra MTP token costs about 8 ms per round. On chat the model accepts 78% of two greedy tokens, on documents 44%, so longer drafts lose on new text.
- Copies of 48 tokens fall outside the 31-token limit of the cache, and log extraction drops from 71.4 to 37.1 tok/s.
- Drafting costs 16% of prefill speed, because the MTP head reads the whole prompt too. On a cold 32K prompt that is about 7 s, which drafting earns back after roughly 1,000 to 2,700 output tokens.
- The head's work buffer is as large as the main one unless `--spec-draft-n-ubatch` is lowered: 3.1 GiB at 2048. At 128 it fits.
- Not run: TensorFold's DFlash2 drafter. The b13642 converter needs a registered Hugging Face architecture for the target, which this model does not have, and the model code does not expose the inner layers the drafter reads.

## The smaller MTP head

My first production check failed on a 2048 px image. The vision encoder needs an 812.55 MiB buffer for large images, and only about 580 MiB were free, although `nvidia-smi` suggested 1,330: CUDA can use 48,401 MiB of the 49,152 MiB shown. Every earlier check had used a small image.
Rule changed after this: the load log has no `failed to allocate`, a 2048 px image is read correctly, and at least 300 MiB of the 48,401 stay free afterwards.

| Head at `-c 327680` | Size GB | Cache MiB | Chat | Documents | Mixed work | Large image |
|---|---|---|---|---|---|---|
| MXFP4 experts, Q8_0 output | 3.53 | 340 | 77.6 | 50.3 | 67.2 | fails |
| **Q2_K experts, Q3_K output** | **1.93** | **835** | **81.7** | **50.5** | **69.6** | **5.3 s, correct** |

The smaller head accepts fewer tokens on documents (46% against 52%), and the larger expert cache makes up for it.

## Context, KV and batch

| Change | Result | Decision |
|---|---|---|
| `-c 409600` | documents 4% slower, prefill 5% slower; needs 10 expert layers in RAM. With the prompt cache two thirds full 3,269 MiB of host RAM were left, about 2.3 GiB when full | too tight next to other jobs |
| **`-c 327680`** | 9 expert layers in RAM; 4,817 MiB left with the prompt cache full | chosen |
| f16 KV | out of memory with 10 layers in RAM, below my host RAM limit with 11 | q8_0 |
| `-ub 4096` | does not fit | 2048 |
| `--spec-draft-n-ubatch` 256 / 512 | prefill +0.6% / does not fit | 128 |

Decode with q8_0 KV does not collapse with depth: 52.2 tok/s on code after 131K tokens (at `-c 409600`, with the large head).

## Long prompts and recall

| Prompt, real text | Cold prefill | Result |
|---|---|---|
| 131,010 tokens | 212 s | planted code found |
| 278,369 tokens | 636 s | planted code found |
| 270,683 tokens, then an unrelated request, then the session continues | 637 s once, then 7.4 s | code found before and after; 2,050 tokens read again |

**A trap I fell into:** my first prefill figures came from one sentence repeated thousands of times and read 1,190 to 1,350 tok/s. That text uses few experts, so the cache almost never misses. Real documents gave 782 to 933. All prefill figures on this page are from real text.

## Three open pull requests

I built b13642 with [#35124](https://github.com/ggml-org/llama.cpp/pull/35124) (rebased), [#35502](https://github.com/ggml-org/llama.cpp/pull/35502) and [#35512](https://github.com/ggml-org/llama.cpp/pull/35512), which target kernels this model uses.

| Check | Result |
|---|---|
| Operator tests on this card against the CPU | all passed |
| Time per draft round on tasks without text copies | 3.3% shorter |
| Prefill, 32,812 real tokens | 2.4% faster |
| KLD against the unpatched build (wikitext, 4 windows of 512 tokens) | 0.0019; unpatched against itself 0.0000; my limit was 0.001 |

Rejected on the KLD limit. The difference is small and may be harmless rounding, but 3% was not worth bending a rule for unmerged code.

## Production check and agent tasks

The final setup passed all 11 checks: large image, clean load log, VRAM margin, recall at 131,010 and 278,369 tokens, 3 images, an interrupted session (18 tokens read again of 278,535), host RAM with a full prompt cache, 40 of 40 tool calls, peak VRAM (313 MiB left) and lowest host RAM (4,737 MiB).

| Agent task, 2026-12-23 | Mistral 5 Nano | Qwen4-35B-A3B | Muse Glimmer 1.5 |
|---|---|---|---|
| Log analysis, effort `low`, 3 runs | 107 s median (72, 292, 107) | 28 s (28, 30, 28) | 33 s (32, 33, 35) |
| Log analysis, effort `high`, 3 runs | 150 s median (150, 80, 158) | 38 s (38, 35, 46) | 63 s (55, 63, 63) |
| 14 hard tasks, effort `high`, mean | 15.6 s | 6.9 s | 24.9 s (2026-12-22) |
| 33 general tasks, effort `high`, mean | 12.9 s | 4.3 s | 40.9 s (2026-12-22) |
| Passed | all | all | all |

- All three models pass everything, so these tasks say nothing about which model is smarter.
- On the log analysis Mistral 5 Nano writes 2 to 4 times as many tokens as the other two and its time varies most.
- A test I should have run before making it the default: my scheduled jobs from start to end. A daily video job with a 50-minute limit ran out of time; the model accounted for 43 of those minutes.

## Limits

- One host, one night, few seeds. Differences below about 3% on tasks with text copies are noise: the same setup gave 75.4 and 77.4 tok/s on chat with different seeds.
- Decode at depth was measured with the larger MTP head only.
- Not measured: KLD or perplexity of the final files, more than one slot, power draw, video input.
