# Qwen4-35B-A3B on the RTX 8000: evaluation (2026-12-04)

Status: final for this machine (2026-12-04; q8_0 study appendix added 2026-12-13, settled configuration in the README). Everything below was measured on one host on 2026-12-04 (UTC), on the Quadro RTX 8000, with mainline llama.cpp b12973 built for sm_75
([README](README.md) for the recipe, [METHODOLOGY.md](../../METHODOLOGY.md) for what each metric means, [comparison with the other local models](../../comparisons/local-llm-comparison.md)).
The raw result folders are local and not published. Where this file and an older note of mine disagreed, I used the verified values from the comparison file and say so.

Outcome (2026-12-04): **UD-Q5_K_XL** with n-gram + MTP depth 2 speculation, f16 KV, 262,144-token context (raised to 311,296 on the evening of 2026-12-04, see the context-fit section), the n-gram table in system RAM, reasoning effort `low` for agent work (I tried `high` for my agent on 2026-12-04 and reverted to `low` the same evening; no benchmark was run at `high` on Q5). Superseded 2026-12-13 by the q8_0 configuration in the appendix below.

Common conditions unless a table says otherwise: one slot, f16 KV, `-c 262144`, `-b 4096 -ub 4096`, vision projector loaded, production sampling (temperature 1.0), client-side timing, driver 580.196.07.

## Decisions

| Setting | Decision | Evidence | Decided by |
|---|---|---|---|
| Quant | UD-Q5_K_XL | the largest quality gain per GB is Q4 to Q5 (top-1 vs BF16 +1.0 pt); Q5 to Q6 adds +0.3 pt for 2,376 MiB (2.3 GiB) of VRAM; on my agent logs Q5 and Q6 are within noise | me |
| Speculation | `ngram-mod` 24/48/64 plus the embedded MTP head, `--spec-draft-n-max 2` | 141.5 tok/s geo-mean on Q6 (142.5 on Q5); n-gram + MTP 3: 128.5; MTP 2 alone: 109.3; none: 76.6. Grids: UD-Q4_K_XL MTP alone, depth 2 114.07 > 3 105.83 > 4 91.51 (`s3-spec-UD-Q4_K_XL`); UD-Q6_K_XL n-gram + MTP 2 141.49 > n-gram + MTP 3 128.48 (`s3c-spec-UD-Q6_K_XL`); Q5 only production vs none, 142.45 vs 78.10 (`s3d-spec-UD-Q5_K_XL`) | rule: rank by geo-mean decode, never by acceptance rate |
| KV cache | f16 | q8_0 decoded 11% slower at 32K and 27% slower at 128K | rule: KV type by speed only |
| N-gram ("engram") table | system RAM, lazy memory map (the default) | in VRAM it costs 14,648 MiB (14.3 GiB, the whole table; measured on UD-Q4_K_XL) for +1.2% decode and no window above 131K loads; in RAM the server reads about 140 MB of it | measured |
| Context | 311,296 (was 262,144) | Q5 leaves 5,950 MiB (5.8 GiB) free at 262K (43,202 of 49,152 MiB); at 311,296 the 304K check peaked at 46,292 MiB of 49,152 (2.8 GiB free) with a 302,882-token prompt and an image; 344,064 loads at 47,646 MiB (1.5 GiB free), 360,448 does not serve | my choice (2026-12-04 evening) |
| Reasoning effort | agent work `low`; auxiliary calls and the non-thinking preset `none`; server default `high` | log bench: Q6 low median 46.1 s vs high 53.8 s, and high once thought for 12K tokens (134 s); both score 100 | rule: the lowest effort that keeps score 100, judged on wall time |
| Batch | `-b 4096 -ub 4096` | `-ub 2048` frees 2,012 MiB at 262K; its prefill cost on this model was not measured | default |
| Speed floor | at least 60 tok/s decode at normal context; deep context may be slower | normal-context decode runs 90 to 140 tok/s | me |

## Quant screen (no speculation)

Screen conditions: no speculation, 262,144 context, f16 KV, vision on, mainline b12973, 1 repetition per workload. Prefill is one cold 32K prompt.
UD-Q8_K_XL was the quality reference only: it was not served (it needs ≈55,000 MiB at 262K with speculation, an estimate).

| Quant | Split 1 file (weights + MTP head), GB | N-gram table file (split 2, RAM), GB | Decode geo-mean tok/s | Code / log / tool / reasoning | Prefill 32K tok/s | VRAM peak MiB | Load s | RSS anon / file MiB |
|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | 23.7 | 11.5 IQ4_NL | 78.84 | 79.96 / 75.04 / 80.28 / 80.22 | 2,281.0 | 33,842 | 16.0 | 2,564 / 762 |
| UD-Q4_K_XL | 24.7 | 11.5 IQ4_NL | 79.64 | 80.53 / 75.86 / 81.08 / 81.22 | 2,253.5 | 34,906 | 16.1 | 2,436 / 702 |
| **UD-Q5_K_XL** | 27.8 | 15.4 Q5_1 | 77.52 | 78.22 / 73.68 / 79.23 / 79.08 | 2,226.0 | 37,644 | 20.0 | 2,618 / 565 |
| UD-Q6_K_XL | 30.5 | 21.8 Q8_0 | 77.05 | 77.34 / 73.88 / 78.08 / 79.00 | 2,243.3 | 39,822 | 22.1 | 2,648 / 634 |
| UD-Q8_K_XL (reference) | 40.5 | 21.8 Q8_0 | not screened | | | not served | | |

File sizes are decimal GB from the file byte counts in the Hugging Face tree (e.g. UD-Q5_K_XL split 1 = 27,838,636,640 bytes = 26,549 MiB); weights on the GPU are split 1 minus the token embedding of about 400 MiB that stays in RAM (UD-Q5_K_XL: about 26,150 MiB, 25.5 GiB). An earlier version of this table divided MiB by 1,000 and called it GB.

The quants decode within 3.4% of each other (geo range 77.05–79.64 tok/s): with a 3B-active model the weights read per token are small, so the quant choice is a quality and VRAM choice, not a speed one.

## Quality

Two kinds of numbers, never mixed: mine use UD-Q8_K_XL as the reference over 40 chunks of 512 tokens (`llama-perplexity --kl-divergence`); Unsloth's use BF16 over 11 eval sets (Wikipedia, chat, code, math, agentic tool use, Chinese, Japanese, French, web text, multilingual chat, 32K documents) and I copied them from their published page without re-fetching.

| Quant | Wikitext-2 vs Q8: top-1 / mean KLD / 99th pct KLD / PPL | Agent logs vs Q8: top-1 / mean KLD / 99th pct KLD | Unsloth vs BF16: top-1 / mean KLD |
|---|---|---|---|
| UD-Q4_K_M | 91.30% / 0.0517 / 0.630 / 6.503 | 92.54% / 0.00258 / 0.0476 | 93.20% / 0.0387 |
| UD-Q4_K_XL | 91.26% / 0.0492 / 0.531 / 6.493 | 86.55% / 0.00307 / 0.0412 | 93.20% / 0.0375 |
| UD-Q4_K_XL + Q5_1 table (`--ple`) | 91.43% / 0.0479 / 0.507 / 6.508 | 86.55% / 0.00323 / 0.0455 | not published |
| **UD-Q5_K_XL** | 92.22% / 0.0381 / 0.439 / 6.491 | 92.69% / 0.00234 / 0.0374 | 94.20% / 0.0278 |
| UD-Q6_K_XL | 92.61% / 0.0340 / 0.367 / 6.509 | 92.80% / 0.00219 / 0.0333 | 94.52% / 0.0247 |
| UD-Q8_K_XL | reference (PPL 6.501) | reference (PPL 2.052) | 95.49% / 0.0171 |

Caveat for the agent-log column: the corpus is one log fixture repeated to fill the 40 chunks, so compare inside the column only; its top-1 has a standard error of about 2.6 points on the disagreement count below.

Top-token disagreements per 1,000 tokens (100 x (1 - top-1)):

| Test | Q4_K_M | Q5_K_XL | Q6_K_XL |
|---|---|---|---|
| Unsloth mix vs BF16 | 68 | 58 | 55 |
| Wikitext vs Q8 | 87 | 78 | 74 |
| Agent logs vs Q8 | 75 | 73 | 72 |

What it means in real work:
- Most top-token disagreements are near-ties (wording, formatting, order of steps). Sampling at temperature 1.0 changes far more tokens than any of these quants does.
- The quants differ in the rare large misses: a wrong digit in a copied ID, a broken JSON field, a misremembered fact. Q5's 99th-percentile KLD is 22 to 30% below Q4_K_M's on the two corpora, and Q6's is another 11 to 16% lower.
- On agent work (log analysis, tool calls, file edits) the three are within noise. The differences show in general knowledge, math, other languages and long reasoning.
- Q4 to Q5 buys about three quarters of the whole Q4_K_M to Q6 improvement.
- Q4_K_XL vs Q4_K_M: equal on Unsloth's top-1 (93.20%), but on the agent logs Q4_K_XL disagreed with Q8 on 13.5% of tokens vs 7.5%: the largest single effect in the data (about 15 standard errors).
- The n-gram table's precision matters little. Unsloth's swap test on UD-Q4_K_XL (KLD vs BF16): 0.0319 with a BF16 table, 0.0325 Q8_0, 0.0321 Q5_1, 0.0334 IQ4_NL (the stock table).
- End-to-end tests cannot separate the quants: every quant scored 100 on the agent log bench and the functional checks, and the agent benchmark is saturated (47/47). Only a tau2-airline run still separates models, and I have not run it.

## Speculation grids

Decode tok/s, 4-workload geo-mean, 1 repetition per candidate, 262,144 context. n-gram = `ngram-mod` 24/48/64; MTP = the head embedded in the GGUF (`--spec-type draft-mtp`, no `-md`).
"none" differs between the screen and the grid runs by up to 0.6 tok/s (run to run). Q5 and Q6 were not run with MTP 3 or 4 alone.

| Quant | Candidate | Geo tok/s | vs none | Code | Log | Tool | Reasoning | Draft accept | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | none | 79.66 | 1.00x | 80.46 | 75.97 | 81.01 | 81.31 | | 34,906 |
| UD-Q4_K_XL | MTP 2 | 114.07 | 1.43x | 119.79 | 111.87 | 99.34 | 127.19 | 0.737 | 40,354 |
| UD-Q4_K_XL | MTP 3 | 105.83 | 1.33x | 111.59 | 103.38 | 87.74 | 123.95 | 0.554 | 40,352 |
| UD-Q4_K_XL | MTP 4 | 91.51 | 1.15x | 93.05 | 86.42 | 77.11 | 113.08 | 0.403 | 40,354 |
| UD-Q4_K_XL | n-gram + MTP 3 | 136.73 | 1.72x | 328.77 | 98.04 | 87.78 | 123.52 | 0.575 | 40,356 |
| UD-Q6_K_XL | none | 76.58 | 1.00x | 77.24 | 73.12 | 77.28 | 78.79 | | 39,820 |
| UD-Q6_K_XL | MTP 2 | 109.32 | 1.43x | 112.88 | 104.46 | 100.67 | 120.30 | 0.754 | 45,574 |
| UD-Q6_K_XL | n-gram + MTP 2 | 141.49 | 1.85x | 327.52 | 101.60 | 100.26 | 120.12 | 0.642 | 45,578 |
| UD-Q6_K_XL | n-gram + MTP 3 | 128.48 | 1.68x | 277.97 | 96.99 | 90.01 | 112.29 | 0.585 | 45,576 |
| UD-Q5_K_XL | none | 78.10 | 1.00x | 79.11 | 74.67 | 79.25 | 79.47 | | 37,644 |
| **UD-Q5_K_XL** | **n-gram + MTP 2 (production)** | **142.45** | 1.82x | 353.34 | 99.83 | 95.32 | 122.46 | 0.640 | 43,202 |

What the grid shows:
- The n-gram speculator triples code-rewrite speed (the output copies the input) and does nothing for the other three workloads; MTP helps all four.
- Shallow MTP wins on this 3B-active model. UD-Q4_K_XL, MTP alone (`s3-spec-UD-Q4_K_XL`): depth 2 114.07 > depth 3 105.83 > depth 4 91.51 tok/s, with depth 3 and 4 slower on all four workloads; its overall winner, n-gram + MTP 3 (136.73), came from a grid without n-gram + MTP 2. UD-Q6_K_XL (`s3c-spec-UD-Q6_K_XL`): n-gram + MTP 2 141.49 > n-gram + MTP 3 128.48, slower on all four workloads. Q5 (`s3d-spec-UD-Q5_K_XL`) was run only as production vs none: 142.45 vs 78.10 (1.82x), acceptance 0.64, VRAM 43,202 MiB.
- Draft acceptance falls with depth (0.74 at depth 2, 0.55 at 3, 0.40 at 4 on Q4_K_XL) but acceptance is not the ranking metric: decode tok/s is.
- At 65K context MTP 2 accepted 73% of drafts.

## KV cache: f16 vs q8_0 by depth

UD-Q6_K_XL (the depth sweeps were run on Q6; Q5 was not run), `-c 262144`, n-gram + MTP 3, decode 2,048 tokens, thinking off. The sweep stopped at 128K because decode fell below the 60 tok/s floor.

| Depth (prompt tokens) | f16 prefill / decode tok/s | f16 VRAM MiB | q8_0 prefill / decode tok/s | q8_0 VRAM MiB | Needle |
|---|---|---|---|---|---|
| 32K (32,019, cold) | 2,025.5 / 67.6 | 45,576 | 2,004.7 / 60.2 | 42,618 | found (both) |
| 128K (99,577 added on 27,923 cached) | 1,042.8 / 59.3 | 45,578 | 1,034.6 / 43.3 | 42,620 | found (both) |
| 255K (254,908, cold, separate run) | 744.3 / 48.9 | 45,576 | not measured | | found |

- q8_0 saves 2,958 MiB (2.9 GiB) of VRAM and costs 11% decode at 32K and 27% at 128K, so f16 stays.
- A cold 255K prompt takes about 342 s (computed: 255,000 / 744.3 tok/s).
- Needle test: passed at 32K, 70K, 128K, 220K and 256K, and at 302,882 tokens with an image (2026-12-04, see below).
- UD-Q4_K_XL fit ladder (S4b, n-gram + MTP 3, engram in RAM): f16 KV failed at 524,288; q8_0 KV started at 524,288 (first request not tested). Not tried on Q5. q8_0 KV is rejected for decode speed. (UD-Q6_K_XL with the production profile: 524,288 exited for both KV types, see Context fit.)

## N-gram table: RAM vs VRAM

UD-Q4_K_XL, 131,072 context, n-gram + MTP 3 (this screen was done on Q4_K_XL before the quant was chosen). The Q5_1 table files are Unsloth's standalone `engram/` tables loaded with `--ple`.

| Placement | Decode none / spec geo tok/s | Prefill 32K tok/s | VRAM peak MiB | Host RSS anon / file MiB | Table read during work | Load s | Max ctx f16 / q8_0 |
|---|---|---|---|---|---|---|---|
| RAM, lazy (default) | 79.9 / 137.0 | 2,047.1 | 33,210 | 411 / 434 | 142 MiB | 6.0 | 262,144 / 524,288 |
| RAM, Q5_1 table (`--ple`) | 79.7 / 140.6 | 2,050.1 | 33,210 | 411 / 434 | 106 MiB | 6.0 | 262,144 / 524,288 |
| VRAM, Q5_1 table (`-ot per_layer_token_embd=CUDA0 --lazy-mode off`) | 80.2 / 142.3 | 2,041.6 | 47,858 | 240 / 95 | all 15.4 GB (file size) at load | 32.2 | none loads |

- VRAM vs RAM with the same table: +14,648 MiB VRAM, decode +1.2%, prefill +0.8%, load +26 s, host RSS -510 MiB.
- A 32K-prompt probe ran with the table still 100% resident in the page cache, so a fully evicted worst case was not produced; under real memory pressure the OS can reclaim those pages.
- An IQ4_NL table in VRAM runs on the CPU (1.1 tok/s): CUDA `get_rows` needs rows divisible by 256 and this table's rows are 128 wide.
- A Q5_1 table works. The standalone Q5_1 file is not byte-identical to UD-Q5_K_XL's split 2 (same size, different sha256).

## VRAM by component (UD-Q5_K_XL, 262K)

One load per variant, VRAM = peak `nvidia-smi` reading, 2026-12-04. Production = f16 KV, n-gram + MTP 2, vision, `-ub 4096`.

| Load | VRAM peak MiB |
|---|---|
| production | 42,848 |
| no speculation | 37,310 |
| no speculation, q8_0 KV | 34,430 |
| no speculation, `-ub 2048` | 35,298 |
| no speculation, `-c 4096` | 28,270 |

Differences and the component split (the split below once rounded MiB to thousands, which my earlier note called "GB"; it is in MiB here):

| Component | MiB | Share | How it was measured |
|---|---|---|---|
| Speculation (MTP draft context + n-gram) | 5,538 | 13% | production minus no speculation |
| KV cache, f16, 262,144 tokens | 6,144 | 14% | no speculation f16 minus q8_0 (q8_0 is 46.9% of f16) |
| Compute buffers that scale with `-ub` | 4,024 | | derived by the ablation script; halving `-ub` to 2048 frees 2,012 MiB (37,310 vs 35,298) |
| Everything that scales with context | 9,040 | | 262K load minus 4K load (includes the KV cache) |
| Fixed at `-c 4096` | 28,270 | 66% | weights on the GPU, CUDA context, fixed buffers, vision projector |

| Split of the 42,848 MiB total | MiB | Share |
|---|---|---|
| Model weights on the GPU | ≈26,150 | 61% |
| KV cache (24 KiB x 262,144) | 6,144 | 14% |
| Speculation | ≈5,500 | 13% |
| Compute buffers that grow with context | ≈3,000 | 7% |
| Vision projector (mmproj F16) | ≈900 | 2% |
| CUDA context, fixed compute buffers, DeltaNet state | ≈1,200 | 3% |

Free at the ablation total: 6,304 MiB (6.2 GiB) of 49,152 MiB (48.0 GiB).

- The 42,848 MiB ablation total and the 43,202 MiB peak of the speculation grid are two readings of the same configuration (354 MiB apart); the README quotes 43,202 as real use.
- Not in VRAM: the 15.4 GB (file size) n-gram table (system RAM) and the token embedding of about 400 MiB.
- Weights (about 26,150 MiB, 25.5 GiB; component sizes are ≈ MiB rounded to 50 from a GGUF tensor breakdown): the 256 routed experts across the layers take ≈23,700 MiB; the rest is Gated DeltaNet ≈1,000, output head ≈500, hyper-connections, per-layer-embedding glue and norms ≈400, attention ≈300, shared expert, router, indexer and MTP head ≈250.
- KV is 24 KiB per token because only 10 of the 40 layers are attention layers (2 KV heads x 256 dims). The 30 DeltaNet layers keep a fixed state of about 63 MB at any context; with attention in all 40 layers, 262K would need about 24,600 MiB (24 GiB).
- Speculation costs almost as much as the KV cache and grows with context (about 3,700 MiB at 131K).
- `-ub 2048` frees 2,012 MiB at 262K (its prefill cost is not measured). q8_0 KV frees 2,880 MiB (2.8 GiB) but is slower.
- llama.cpp b12973 prints no buffer sizes (not even at `-lv 3`) and no memory table on exit, so this needed one load per variant.
- `--no-mmproj` is ignored when `--mmproj` is also passed.

## Context fit

f16 KV, n-gram + MTP 2, vision, `-ub 4096`; each size was tried with a 4K needle request. About 55 MiB of VRAM per 1K tokens.

| Quant | `-c` | Result | VRAM peak MiB | 4K prefill / decode tok/s | Load s |
|---|---|---|---|---|---|
| UD-Q6_K_XL | 262,144 | loads | 45,578 | not measured at 4K | not measured |
| UD-Q6_K_XL | 311,296 | loads | 48,238 | 1,902.7 / 89.1 | 18.2 |
| UD-Q6_K_XL | 327,680 | server up, first request closed the connection | 48,312 | | 12.0 |
| UD-Q6_K_XL | 393,216 | server exited (rc 1) | | | |
| UD-Q6_K_XL | 524,288 (f16 and q8_0, S5) | server exited (rc 1) | | | |
| UD-Q5_K_XL | 262,144 | loads | 43,202 | not measured at 4K | 20.0 |
| UD-Q5_K_XL | 344,064 | loads | 47,646 | 1,966.3 / 82.0 | 10.0 |
| UD-Q5_K_XL | 360,448 | server up, first request closed the connection | 48,382 | | 10.0 |

"Loads" means the server starts and answers a first request. 360,448 is not usable although the process starts (older notes of mine wrote "does not load").
Fit-run load times (10 to 18 s) are below the screen loads (16 to 22 s, cold): the screen is the cold figure.

Estimates for other quants (estimate: 55 MiB per 1K tokens from the measured Q5 and Q6 ladders, keeping at least 2.3 GiB free; not loaded; estimates are ≈ MiB rounded to 100):

| Quant | VRAM at 262K | Practical maximum | Largest that probably loads |
|---|---|---|---|
| UD-Q6_K_XL | 45,578 MiB (measured) | about 270K | 311,296 (measured) |
| **UD-Q5_K_XL** | 43,202 MiB (measured) | about 320K | 344,064 (measured) |
| UD-Q4_K_XL | ≈40,600 MiB | about 360K | about 400K (estimate) |
| UD-Q4_K_M | ≈39,500 MiB | about 384K | about 416K (estimate) |
| UD-Q8_K_XL | ≈55,000 MiB | does not fit at 262K with speculation | about 90K to 100K (estimate) |

Decode slows with depth (Q6, f16, speculation): 67.6 tok/s at 32K, 59.3 at 128K, 48.9 at 255K; about 44 at 320K and about 46 at 304K (extrapolated, not measured).

304K check (2026-12-04, `-c 311296`): one request of 302,882 tokens (log filler, a needle at 1/3 depth, a 2048x2048 image); the answer `854632; BLUE CIRCLE` was correct for both; cold prefill 463.9 s (about 653 tok/s); VRAM 45,428 MiB idle after load, 46,292 MiB peak of 49,152 (2.8 GiB free). Before this, needle recall was tested only up to 256K. The context was raised from 262,144 to 311,296 (304K) and the agent's compaction from 0.75 to 0.85 (compaction at 264,601 tokens; it was 196,608). 304K was chosen over the roughly 320K practical maximum for about 1 GiB more cushion for images. The result directory is local (not published).

## Agent log bench by reasoning effort

One real agent task over logs, graded 0 to 100; every run scored 100. Wall seconds per run, solo, 2026-12-04. Effort is stated per row; the MTP 3 rows did not record the effort in their result files (the effort of the Q6 high rows comes from the purpose text of the follow-up run).

| Model, speculation, effort | Runs (s) | Median | Generated tokens per run |
|---|---|---|---|
| Q6, n-gram + MTP 2, high | 41.8, 53.8, 134.1 | 53.8 | 2.9K to 12.0K |
| Q6, n-gram + MTP 3, high (effort not recorded in the run files) | 28.7, 56.9 | 42.8 | 2.1K to 3.9K |
| Q6, n-gram + MTP 2, high, all 5 runs pooled | 28.7, 41.8, 53.8, 56.9, 134.1 | 53.8 (computed) | |
| Q6, n-gram + MTP 2, low | 29.4, 46.1, 54.1 | 46.1 | 2.8K to 3.9K |
| **Q5, n-gram + MTP 2, low (production)** | 28.4, 29.3, 38.5 | **29.3** | 2.1K to 2.8K |
| Inkling-2-Mini UD-Q4_K_M + DSpark n=3, row default (medium), same day | 40.7, 42.3, 44.3, 49.9, 62.7 | 44.3 | 1.9K to 3.4K |

- Effort high can spiral: one run thought for 12K tokens (134.1 s). Effort low had no run above 54.1 s.
- Decode during the bench: 99.6 tok/s (Q6 high), 100.1 (Q6 low), 102.9 (Q5 low); prefill 1,902, 1,939 and 2,045 tok/s.
- Three to five runs per row is a small sample; treat differences under about 10 s as noise.
- The model card warns that a lower effort can raise total latency on multi-turn agent tasks (more retries). Here it did not.

## Gate against the previous model

The previous daily driver was Inkling-2-Mini UD-Q4_K_M with a DSpark drafter. Gate (written before the runs): smoke and agent checks pass, bench median wall at most Inkling's same-day median + 10% at score 100, agent benchmark at least Inkling's.
Q6_K_XL was the lead during the A/B; the Q5_K_XL column is the same gate rerun on the chosen quant.

| Check | Qwen4 Q6_K_XL | Qwen4 Q5_K_XL (chosen) | Inkling-2-Mini UD-Q4_K_M |
|---|---|---|---|
| Functional smoke (tools, multi-turn, vision, 2K and 32K prompts, cache reuse) | 15/15 | 15/15 | |
| Agent checks (vision, skill read, strict JSON, terminal, recall at 128K and 220K) | 6/6 | 6/6 | |
| Log bench, effort low: score / median wall | 100 / 46.1 s | 100 / 29.3 s | 100 / 44.3 s (effort medium) |
| agent-hard (14 tasks) | 14/14, 6.8 s per task | 14/14, 7.9 s per task | 14/14, 24.6 s per task |
| agent-main (33 tasks) | 33/33, 6.1 s per task | 33/33, 4.9 s per task | 33/33, 17.3 s per task |
| Decode, 4-workload geo-mean | 141.5 tok/s | 142.5 tok/s | 72.4 tok/s |
| Decode without speculation | 76.6 tok/s | 78.1 tok/s | 52.5 tok/s |
| VRAM at 262K | 45,578 MiB | 43,202 MiB | 33,574 MiB (peak in the bench) |
| Largest `-c` that loads | 311,296 | 344,064 | not measured here |

- The agent benchmark ran with thinking at the server default (high for Qwen4, medium for Inkling), not at effort low. The Q6 and Inkling columns come from the S7 run (`s7-intel/agent-bench`); the Q5 column comes from `s7d-agent-UD-Q5_K_XL`, run on the Q5 unit by `validate-q5.sh` stage 5.
- Qwen4 generates more tokens per turn than Inkling (it thinks more), so the log bench was close to a tie on wall time at Q6 although Qwen4 decodes about 40% faster and prefills about 80% faster during the bench (decode 89 to 126 vs 66 to 75 tok/s; prefill about 1,900 to 2,000 vs about 1,090 tok/s). At Q5 and effort low its median wall time was 34% shorter (29.3 vs 44.3 s).
- An end-to-end agent turn on the chosen setup (one terminal tool call, correct answer) took 6 s.
- The agent benchmark imports a pinned snapshot of the agent framework because the framework removed a module the benchmark used; runs between 2026-11-09 and 2026-12-04 on the unpinned framework are invalid and are not used.

## Gotchas found

| Gotcha | Detail |
|---|---|
| Reasoning effort legal values | only top-level `reasoning_effort` `none`, `low`, `high`, `xhigh` works; `minimal`, `medium`, `max` return HTTP 400; `chat_template_kwargs` effort off or none, or `enable_thinking: false`, return HTTP 500 (they conflict with the server default effort) |
| Effort high can spiral | one log-bench run thought for 12K tokens (134 s) |
| IQ4_NL n-gram table on CUDA | `get_rows` needs rows divisible by 256 and the table rows are 128 wide: it falls back to the CPU (1.1 tok/s). A Q5_1 table works. |
| No buffer sizes in the log | b12973 prints neither buffer sizes nor a memory table; measure VRAM from outside |
| `--no-mmproj` | ignored when `--mmproj` is also given |
| Standalone Q5_1 table | not byte-identical to UD-Q5_K_XL's split 2 |
| Unattended driver upgrade | on 2026-12-04 the NVIDIA user-space packages were upgraded in the background (580.178.04 to 580.196.07); new GPU containers fail until a reboot, a running one keeps working |
| Orphaned process after a capped benchmark | a benchmark killed by its time cap left a child process querying the next model; kill the whole process group |
| Answer checks | the harness's reasoning check rejected a correct `**14:20**` (markdown); fixed to "contains" |
| First request vs load | a server can start and still close the connection on the first request (327,680 on Q6, 360,448 on Q5): test with a request, not only a health check |

## Lessons

1. Write the decision rules (quant, speculation, KV, context, effort) and your limits before the A/B runs.
2. End-to-end benches saturate (every quant scored 100; agent benchmark 47/47). Pick the quant on quality per VRAM: KLD and top-1 on your own agent logs, plus the publisher's top-1 vs BF16.
3. Size the context from real loads with the production flags. The MTP draft context costs about as much as the KV cache (5,538 MiB vs 6,144 MiB at 262K).
4. Rank speculation by geo-mean decode tok/s, never by acceptance rate. The n-gram speculator triples code-rewrite speed; shallow MTP (2) beat deeper drafts on the 3B-active MoE.
5. q8_0 KV was slower than f16 on this card (11% at 32K, 27% at 128K): use f16 unless it does not fit.
6. Compare reasoning efforts on the log bench (wall time at score 100).
7. BF16 runs as F32 on Turing: prefer an F16 projector.
8. Thinking eats short outputs: depth and needle tests need at least 2,048 decode tokens, and answer checks must accept markdown.
9. Check for an unattended NVIDIA user-space upgrade before a long GPU run.
10. A large n-gram table belongs in system RAM (lazy memory map).
11. Record the sha256 of every file you keep.

## Not done

- Cache probe at the compaction point: `--cache-ram 8192` rests on arithmetic (my agent compacts at 85% of 311,296 = 264,601 tokens, about 6.1 GiB at 24 KiB per token; the earlier 196K-token session was about 4.5 GiB).
- tau2-airline, the one agent suite that still separates models.
- Prefill cost of `-ub 2048` (it would free 2,012 MiB for context).
- Needle recall beyond 256K at more than one depth (one request at 302,882 tokens passed).
- Agent benchmark at effort low (it ran at the server default); log bench at effort high on Q5.
- Decode and prefill at 128K and 255K on Q5 (only Q6 was run; my earlier note said Q5 was within 2%, which I did not measure).
- A concurrency run and power draw.
- Q4_K_M and Q4_K_XL with production speculation on the log bench.
- Unsloth's BF16 values were copied, not re-fetched.

## Sources

Local result directories (not published), under the author's RTX 8000 results folder; the onboarding folder is `20261204T163312Z-onboard-qwen4/` ("onboard" below):

| Figure group | Result directory |
|---|---|
| Quant screen (S1): decode, prefill 32K, VRAM, load, RSS | onboard `s1-screen-UD-Q4_K_M`, `-UD-Q4_K_XL`, `-UD-Q5_K_XL`, `-UD-Q6_K_XL`; `REPORT.md`, `state.json` |
| Quality (KLD, top-1 vs Q8) | onboard `s2-kld` (`KLD.md`, `kld.json`) |
| Speculation grids | onboard `s3-spec-UD-Q4_K_XL` (MTP 2/3/4, n-gram + MTP 3), `s3c-spec-UD-Q6_K_XL`, `s3d-spec-UD-Q5_K_XL` (production vs none) |
| N-gram table placement and the 524,288 fit ladder (UD-Q4_K_XL) | onboard `s4b-ram-lazy-*`, `s4b-ram-q5_1-*`, `s4b-vram-*`, `server-s4b-fit-*.log`, `REPORT.md` |
| Decode and prefill by depth, f16 vs q8_0 KV (UD-Q6_K_XL) | onboard `s5-kvdepth-UD-Q6_K_XL-*`, `s5c-kvdepth-UD-Q6_K_XL-f16-256k` |
| Context fit | onboard `s5d-fit-UD-Q6_K_XL-f16-c*` (Q6), `s5f-fit-UD-Q5_K_XL-f16-c*` (Q5) |
| VRAM ablation (UD-Q5_K_XL, 262K) | onboard `s5e-vram-UD-Q5_K_XL-262k` (`VRAM.md`) |
| Smoke | onboard `s6c-smoke-UD-Q6_K_XL.txt`, `s6d-smoke-UD-Q5_K_XL.txt` |
| Hermes checks | onboard `s6c-hermes-checks-UD-Q6_K_XL`, `s6d-hermes-checks-UD-Q5_K_XL` |
| Agent benchmark | onboard `s7-intel/agent-bench` (UD-Q6_K_XL and Inkling, S7), `s7d-agent-UD-Q5_K_XL` (UD-Q5_K_XL unit, `validate-q5.sh` stage 5) |
| Hermes log bench, UD-Q4_K_XL bring-up, no speculation | `20261204T155117Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 3 (effort not recorded) | `20261204T173705Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 2, effort high | `20261204T183703Z-bench-rtx-qwen4` |
| Hermes log bench, UD-Q6_K_XL, MTP 2, effort low | `20261204T184355Z-bench-rtx-qwen4-effort-low` |
| Hermes log bench, UD-Q5_K_XL (production), effort low | `20261204T200517Z-bench-rtx-qwen4-effort-low` |
| 304K check (`-c 311296`, 302,882-token prompt with an image) | `20261205T0540Z-ctx304k-check` |


## Appendix (2026-12-13): making q8_0 KV fast, and 640K context

The 2026-12-04 decision above rejected q8_0 KV on b12973 (−11% decode at 32K, −27% at 128K on Q6). The follow-up study (2026-12-10 to 12-13, one knob at a time, gated promotions only) found that gap was mostly the build, not the KV type. All runs below: RTX 8000, `-b/-ub 4096` unless stated, draft1ng96 + `-bs` unless stated, client-side timing; full tables in my local results (not published).

| Lever | Measured result | Verdict |
|---|---|---|
| llama.cpp master `m42db93ea2bf0` (vs b12973) | q8_0 decode gap vs f16 shrinks from −11/−27% to low single digits (KLD gate: q8_0 inside the calibrated floor at ub4096; the floor itself was the finding — self-KLD at ub4096 is not zero) | adopted as the new base |
| Speculation shape (ngram 24/48/96 + MTP draft 1, draft1ng96) | geo 167.8 tok/s f16 / 167.1 q8_0 on the patched build (5 reps; f16 no-spec 81.8, q8 no-spec 81.2) | adopted (was ngram 24/48/64 + MTP 2) |
| Fused-Q route + column cap (patches 01–04, README) | kernel gates pass (4,877 backend-op tests, KLD inside gate both corpora); q8_0 cold prefill with the cap −1.0/−1.6/−0.9% vs f16 at 32K/128K/256K (ubiso means); without the cap it ran about 9% below f16 | adopted; this is what closes the q8_0 gap |
| Indexer / vector-row kernel toggles | standing decode geo 77.3–78.3 vs 79.3 plain q8_0 tok/s | no lever; parked, not shipped |
| Mixed KV (one of K/V in f16) | tg64 no-spec: every q8-bearing mix at or below f16 at depth (worst −2.1% at 262K, 10 samples pooled per depth) | no lever; halves the VRAM saving |
| PLE cache on/off | numerics bit-identical both modes (wikitext PPL 4.641883, KLD 0.0); tg64 −2.1% at 262K with cache on, neutral off | no lever; build not adopted |
| `-ub 8192` | cold prefill +3.41% / +3.57% (f16) and +4.65% / +3.97% (q8_0) at 128K/256K, both rounds agreeing; decode within ±2% (max measured Δ 1.46%) | a real prefill lever at ≤256K — but it does not fit at 655,360 context (see below), so ub4096 stays |
| Graph capture env, CPU affinity | all cells within ±1% (drift 0.26%) | inert |
| CPU governor (EPP=performance) | — | not run (owner's decision 2026-12-13; graph and CPU-pinning cells were inert) |

Two measurement artefacts the study had to unwind:

- The f16 tune-harness ctx stage read +5% prefill on patched images. Cause: the harness runs its ctx stage at the *winner's* speculation settings, and when the win candidate fails a quality check the winner falls back to no speculation, whose cold prefill is about 5% faster (2034 vs 1934 tok/s at 256K). An ABBA re-run (pin vs patched, 2 rounds per size) put the images at −0.50/−0.37/−0.03% (patched vs pin) at 32K/128K/256K: artefact, not a patch effect. (The trigger was a temp-1.0 tool-call stop that hits both KV types, with and without speculation: 4/5 in three of four confirm configurations.)
- A context-ladder script treated any HTTP response from `/health` as ready, including the 503 served while loading, so its first image/smoke/memory gates were void. Readiness is HTTP 200 with "ok" in the body; the redo also sanity-checks resident VRAM before trusting a load.

Confirm (the parity claim, pooled): kvdepth standing decode, 8 reps per depth pooled across two jobs — f16 89.7±1.3 / 79.6±1.9 / 71.7±1.3 tok/s vs q8_0 89.3±1.9 / 79.9±1.8 / 71.0±2.8 at 32K/128K/256K; pooled geo ratio 0.9957, bootstrap 95% CI [0.9396, 1.0517]. Real-image vision peaks: f16 ub4096 40,856 MiB, q8_0 ub4096 37,238, f16 ub8192 45,570, q8_0 ub8192 41,960 (49,152 total).

### 640K context, and the sizing estimate that was wrong
My pre-test sizing projected 20.3 KiB/token on q8_0 (from the llama-bench plateau, 15.3 KiB/token, plus overheads). Measured server cost is about 29 KiB/token (29.1 on kvdepth-record peaks, 29.3 on per-depth table peaks — the two raw bases; the llama-bench plateau measures 15.3/27.1 KiB/token for q8_0/f16). The server slope is roughly double the bench slope because per-token state beyond the KV cache (indexer rows, MTP context, buffers) also grows. Size context from real server loads, not from bench plateaus.

Ladder on the settled build (q8_0, ub4096): 720,896 runs out of memory on its first deep request (cudaMalloc, peak so far 48,386 MiB); 688,128 peaks at 48,246 MiB text-only (906 free, never image-tested); **655,360 passes every gate**: idle 46,616 MiB, a 599,470-token request with a 2048x2048 image peaks at 47,352 MiB (1,800 free; the image itself costs 36 MiB over the text-only peak), needle and image both correct, cold fill 409.0 s (1,466 tok/s), decode 65.2 / 55.0 / 54.1 tok/s at 400K / 612K / 635K depth (floor: 30). Host RAM minimum during the rung: 21.0 GiB available. The context was promoted at 655,360 with compaction at 400,000 tokens (0.6103515625 of the window; 255,360 tokens of output room).
