# Local LLM comparison (both cards)

> Verified 2026-12-04. Result directories named below are local to the author and not published.

**Other cards:** the RTX PRO 4500, RTX 5080 and two-card results of 2026-12-30 come from rented machines and are on their own page: [gpu-comparison-2026-12.md](gpu-comparison-2026-12.md).

Purpose: compare every local LLM this box has run on the same metrics, so a new model can be judged against them. Read How to compare first: most columns only compare inside one harness.
The box: i7-12700F, 32 GB RAM, one PCIe slot holding an Arc B70 32 GB OR a Quadro RTX 8000 48 GB (swapped by hand).
Live default: Qwen4-35B-A3B UD-Q5_K_XL on the RTX 8000 (2026-12-04 to 12-22 and again since 2026-12-23). In between: Muse Glimmer 1.5 30B IQ4_XS (2026-12-22 to 12-23) and, for about two hours on 2026-12-23, Mistral 5 Nano. Both stay installed as alternatives.
Inkling-2-Mini and Qwen3.8-27B are retired from this box on 2026-12-04 (recipes kept in the public cookbook). I decided on 2026-12-04 to remove both from the system after verifying their recipes; their numbers stay here.

Conventions:
- VRAM is MiB as `nvidia-smi` reports it (`vram_peak_mib` / `vram_peak_so_far_mib` in raw.jsonl). The B70 reports bytes via the xe driver; those cells say "(computed: ...)".
- "not measured" = no data exists. Nothing is estimated unless the cell says "(computed: ...)".
- Source abbreviations: R, MBD, QAB, GPB, CB, Q4D and INK name local result directories (not published). R = the RTX 8000 results directory, MBD = the model-benchmarks data directory, QAB = the qwen-agent-bench results directory, GPB = the gpubench results directory, CB = the public cookbook checkout. Q4D = `R/20261204T163312Z-onboard-qwen4/`, INK = `R/20261126T0230Z-overnight-inkling/`. They are given so a number can be traced by its author; a reader cannot open them.
- Older notes mislabelled MiB/1000 as GB. Every VRAM figure here was re-read from raw files.

## How to compare

| Metric | Definition | Harness |
|---|---|---|
| Decode geo-mean | Geometric mean of decode tok/s over 4 workloads (code_rewrite, log_extract, tool_call, reasoning); temp 1.0 (production sampling); single stream, 1 slot. Qwen4 spec grid = 1 rep per candidate; Qwen3.8 = 2 reps | RTX `tune/tune.py` (S1 screen = no speculation, S3 = speculation grid) |
| Prefill tok/s at depth | Prompt tokens / prompt time for a prompt of N tokens (target 32,000 / 128,000 / 255,000). Cold unless the table says "delta" (cache reused, only the new chunk counts) | tune.py ctx stage; `kvdepth.py` (delta chunks) |
| Decode at depth | Decode tok/s after the depth prompt. Output length differs: Qwen4 `kvdepth` 2,048 tokens, Inkling `kvdepth` 256, tune.py ctx stage `max_tokens` 64 (Qwen3.8, Inkling s4 sweep, the 32K probe in the Qwen4 S1 screen; question answered with a number only). Thinking off. Short outputs make decode noisy and under-read speculation | `kvdepth.py`, tune.py ctx stage |
| Hermes log bench: wall s + score | One real Hermes task (log analysis), "time to completion" in s, graded 0-100. Wall time depends on reasoning effort (long thinking = long wall). solo and delegate rows are not comparable. 1200 s cap added 2026-11-14 | `bench/run.py` |
| agent-main / agent-hard | qwen-agent-bench: 33 and 14 tasks; pass count and mean wall s per task; thinking at the server default | `qwen-agent-bench/run_bench.py` (pinned Hermes snapshot from 2026-12-04) |
| KLD / top-1 / PPL | `llama-perplexity --kl-divergence`, 40 chunks x 512 tokens, against a named reference quant. Comparable only against the same reference and corpus | `tune/kld.py` |
| VRAM peak | Peak MiB from 1 Hz `nvidia-smi` during the run. Depends on ctx, KV type, speculation, `-ub`, vision | raw.jsonl `vram_peak_mib` |
| Max context that loads | Largest `-c` that starts and answers a 4K request with production flags | fit ladders (`s5d-fit-*`, `s5f-fit-*`), `kvdepth.py` `-c` runs |
| Load time | Seconds from server start to ready (`load_s`); B70: `start_to_ready` | raw.jsonl `load_s`; gpubench L9 |

What each harness family cannot be compared with:

| Family | Used for | Not comparable with |
|---|---|---|
| RTX tune.py (4 workloads, temp 1.0, geo-mean) | all RTX decode/prefill rows | gpubench, MBD uniform-v1, llama-bench |
| gpubench (B70 GPTQ only): prose/code/JSON at depth, thinking off, 3 reps, client-side | B70 Qwen3.8 rows | RTX tune.py: different workloads, reps, engine |
| MBD uniform-v1: fixed prompt, 256 tokens, median of 3; QAB single probes; vllm-ab probes | Gemma, Qwen3.6, Ornith, Qwopus, Qwythos rows | RTX tune.py |
| llama-bench `tg128` / `pp512` | diagnostic only | live serving (f16 KV, no MTP draft) |
| Hermes bench wall time | per-model "time to completion" | other efforts (Qwen4 low; Inkling medium; Qwen3.8 medium) and delegate-mode rows |
| agent-bench | pass count, s/task | any run inside the broken window 2026-11-09 to 2026-12-04 (Hermes deleted `mini_swe_runner`; fixed with a pinned snapshot). Qwen4 and Inkling 2026-12-04 rows use the snapshot |
| MBD scoring | Intel / speed ranks | anything before 2026-07-16 (invalid), speed basis changed 2026-07-18 (time-to-answer). The 2026-07-15 run is PROVISIONAL |
| Builds on the RTX | Qwen3.8 Q6/Q5: mainline `b1b770d90`; Inkling: Unsloth fork b12676; Qwen4: mainline b12973 | each other: engine differences move speed |
| Gemma numbers | MBD run | RTX rows: measured on an i5-12400 host |
| Cross-card rows | B70 vs RTX | each other: quant, engine and card all differ |
| KLD / PPL | within one model | other models, other references, other corpora |

## Headline: daily drivers

Cells are one value each. "(Q6)" = measured on the Qwen4 UD-Q6_K_XL run because the Q5 run does not have it. † = gpubench harness (B70), not comparable with the RTX tune.py cells. ‡ = B70 bring-up harness (decode geo of code/prose/json/depth32k at temp 1.0/top_p 0.95/top_k 20, effort low, median of 3), not comparable with the RTX tune.py or gpubench cells; see arc-pro-b70/qwen4-35b-a3b-mlx-q4-tensorfold/EVALUATION.md.

| Model | Card / engine + build | Decode no spec (geo tok/s) | Decode production spec (geo tok/s) | Prefill 32K tok/s | Decode at 128K tok/s | Decode at ~255K tok/s | Hermes bench median wall s (score, effort, runs) | agent-hard / agent-main | VRAM peak MiB at served ctx | Served ctx | Max ctx that loads | Load s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B UD-Q5_K_XL** (RTX, 2026-12-04 → 12-22 and 2026-12-23 →; option C 2026-12-13) | RTX 8000; llama.cpp master m42db93ea2bf0 + fusedcap patches 01-04 sm75; q8_0 KV, `-ub 4096` | 81.2 (was 77.5 on b12973) | 167.1 (ngram-mod 24/48/96 + MTP draft 1 + -bs; was 142.5) | 2,463 (tune ctx; was 2,226) | 79.9 (pooled C1 q8cap) | 71.0 (pooled C1 q8cap @256K); 54.1 @635K (c704) | 28.2 low / 38.0 high (100, 3 runs each, 2026-12-23) | 14/14 at 6.9 s/task; 33/33 at 4.3 s/task (2026-12-23) | 47,352 (46,616 idle; at 655,360 with 599,470-token prompt + image; was 46,292 at 311,296) | 655,360 (was 311,296; compaction at 400,000 tokens, 0.6103515625) | 655,360 served (720,896 OOMs; 688,128 text-only 906 MiB free) | 20.0 (at 311,296; not recorded at 655,360) |
| **Muse Glimmer 1.5 30B IQ4_XS + DFlash** (RTX, 2026-12-22 → 12-23) | RTX 8000; llama.cpp mainline b13489 sm75; f16 KV, `-ub 4096` | 32.7 | 100.1 (DFlash 15, probabilistic + ngram-simple 12/48) | 774 | 28.7 (no drafting) | 25.3 (no drafting, 256K) | 32.9 low / 62.5 high (100, 3 runs each, 2026-12-23) | 14/14 at 24.9 s/task; 33/33 at 40.9 s/task | 42,696 (41,934 idle; 419,973-token prompt + image) | 1,048,576 (compaction at 400,000 tokens) | 1,048,576 (model native max) | 13 |
| **Mistral 5 Nano 95B MoE, MXFP4 experts** (RTX, tested 2026-12-23) | RTX 8000; llama.cpp mainline b13642 sm75; q8_0 KV, `-ub 2048`, 9 of 28 expert layers in system RAM | 51.4 (at 262,144 context) | 75.6 (text reuse 12/30 + MTP 2, probabilistic) | 788 (real document) | 51.7 (code, larger MTP head, 409,600 context) | not measured on ordinary text | 107.1 low / 149.7 high (100, 3 runs each) | 14/14 at 15.6 s/task; 33/33 at 12.9 s/task | 48,088 (278,369-token prompt, images) | 327,680 (compaction at 278,528 tokens) | 409,600 (largest tried; host RAM too tight) | 27 |
| Inkling-2-Mini UD-Q4_K_M (RTX, 2026-11-26 → 12-04) | RTX 8000; Unsloth fork b12676 sm75; f16 KV, `-ub 4096` | 53.57 | 72.41 (DSpark n3) | 1,308.0 | 35.4 | 22.3 | 44.3 (100, medium, 5 runs) | 14/14 at 24.6 s/task; 33/33 at 17.3 s/task | 33,574 | 262,144 | 524,288 (36,162 MiB; largest tried) | 12.0 |
| Qwen3.8-27B UD-Q6_K_XL (RTX, 2026-11-14 → 11-26) | RTX 8000; llama.cpp mainline CUDA `b1b770d90`; f16 KV | 20.6 | 68.38 (n-gram 24/48/64 + MTP 5, p-min 0.5) | 589.8 | 15.7 | 12.4 | 93.2 (100, medium, 2 solo runs) | not measured | 45,440 | 262,144 | 262,144 (model native max; larger not tried) | 34.0 (32.0 no spec) |
| Qwen3.8-27B GPTQ-INT4 + MTP 3 (B70, until 2026-11-14) | Arc B70 32 GB; vLLM 0.27.2rc1.dev77 XPU; fp8 KV | not measured (MTP 3 always on) | 61.74† (prose, 1K depth, 1,024 tokens) | 1,374.6† (cold, 32K) | 40.39† (120K); 37.96† (130,003-token prompt) | not measured (max ctx 131,072) | 705.6 (score 0, repetition loop, 1 run; effort medium) | not measured | 32,610 (computed: telemetry max / 1,048,576) | 131,072 | 131,072 (130,003-token prompt answered; 133K rejected) | 185.2-187.1† |
| Qwen4-35B-A3B MLX-Q4-G32 + MTP (B70, 2026-12-09 →) | Arc B70 32 GB; TensorFold 8024fd45 native XPU, `XPU_CTRL_FAST=1` | 94.93‡ | 125.81‡ (MTP) | 1,441.3‡ (cold, 27,923-token prompt; geo of cold 16K/64K 1,432.82) | not measured | 100.8‡ (238,355-token prompt) | not measured | not measured | 29,788 (29.09 GiB) | 262,144 | not measured | 30 |
| qwengine-b70 @35d8aab (github.com/CAMonett/qwengine-b70), Qwen4 NVFP4 + MTP (B70, tested, not adopted) | Arc B70 32 GB; qwengine-b70 native XPU | 121.74‡ | 159.79‡ (MTP) | 1,125.8‡ (cold, 27,923-token prompt; geo of cold 16K/64K 1,125.27) | not measured | 85.0‡ (238K prompt; prefill at 238K 880.8 tok/s) | not measured | not measured | 26.13 GiB (computed: 26,757 MiB) | 262,144 | not measured | 76-83 |

Notes:
- Three models, same tasks, same day (2026-12-23): Qwen4, Muse Glimmer 1.5 and Mistral 5 Nano passed every Hermes and agent-bench task, so these tasks do not rank them by quality. Qwen4 was fastest on each. Mistral 5 Nano beat Glimmer on the short agent tasks and took 2.4 to 3.3 times as long on the log analysis, with a wide spread (72 to 292 s at effort low). Glimmer's agent-bench values are from 2026-12-22.
- Qwen4 Q5 decode at 128K and 255K: Q5 not measured; Q6 + n-gram/MTP 3, f16 KV, 2,048 decode tokens, thinking off (Source: Q4D/s5-kvdepth-UD-Q6_K_XL-f16-c262144, Q4D/s5c-kvdepth-UD-Q6_K_XL-f16-256k).
- Qwen3.8 Q6 depth decode: tune.py ctx stage, 64 output tokens, speculation on but acceptance 0 on the filler prompt, so it reads like no-speculation decode.
- Inkling decode at depth: no speculation, ub 4096 ctx sweep (Source: INK/s4-ctx-UD-Q4_K_M-ub4096). The `kvdepth` sweep at `-c 524288` gives 33.2 / 21.8 (see Decode and prefill by depth); the public cookbook figures 49.4 / 35.4 / 22.3 match the ub 4096 sweep.
- Inkling VRAM 33,574 MiB is the 2026-12-04 bench (Source: R/20261204T173847Z-bench-rtx-inkling). The 2026-11-26 DSpark n3 bench read 29,818-29,824 MiB and the S3 screen 29,860 MiB; the cause of the 3,750 MiB gap is not determined.
- Qwen3.8 Q6 VRAM 45,440 MiB is the 1-slot speculation winner (Source: R/20261114T073621Z-tune-q6/SUMMARY.md). `COMPARISON.md` shows 48,136 MiB: that is the 4-slot run.
- Qwen4 Q5 VRAM: 43,262 / 43,252 MiB in the effort-low bench (Source: R/20261204T200517Z-bench-rtx-qwen4-effort-low/raw.jsonl); 43,202 MiB in the speculation screen; 42,848 MiB in the ablation.
- Qwen4 Q5 max ctx 344,064: VRAM 47,646 MiB at the 4K check (Source: Q4D/s5f-fit-UD-Q5_K_XL-f16-c344064).
- B70 Hermes bench: validation run 2 (Source: R/20261114T060727Z-bench-arc-b70-vllm-gptq4). The superseded run an hour earlier scored 100 at 68.3 s (Source: R/_superseded/20261114T055059Z-bench-arc-b70-vllm-gptq4).
- B70 load: `start_to_ready` 187.1 s (rep 1) / 185.2 s (rep 2); first token at 188.7 / 186.8 s (Source: GPB/arc-b70-32g-vllm-gptq4/20261113T050918Z-c6a0b5/REPORT.md, L9).

## RTX 8000, llama.cpp, tune.py harness

### Qwen4 quants

S1 screen: no speculation, ctx 262,144, f16 KV, `-ub 4096`, mainline b12973, vision on. Decode = production sampling, 1 slot.

| Quant | Geo tok/s | code_rewrite | log_extract | tool_call | reasoning | Prefill 32K tok/s | VRAM peak MiB | Load s | RSS anon / file MiB |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | 78.84 | 79.96 | 75.04 | 80.28 | 80.22 | 2,281.0 | 33,842 | 16.0 | 2,564 / 762 |
| UD-Q4_K_XL | 79.64 | 80.53 | 75.86 | 81.08 | 81.22 | 2,253.5 | 34,906 | 16.1 | 2,436 / 702 |
| **UD-Q5_K_XL** | 77.52 | 78.22 | 73.68 | 79.23 | 79.08 | 2,226.0 | 37,644 | 20.0 | 2,618 / 565 |
| UD-Q6_K_XL | 77.05 | 77.34 | 73.88 | 78.08 | 79.0 | 2,243.3 | 39,822 | 22.1 | 2,648 / 634 |

Source: Q4D/s1-screen-UD-Q4_K_M, -UD-Q4_K_XL, -UD-Q5_K_XL, -UD-Q6_K_XL (`SUMMARY.md`); load and RSS from Q4D/REPORT.md and Q4D/state.json. UD-Q8_K_XL was the quality reference only (not served). Decode reported by the 32K probe (no speculation, `max_tokens` 64, number-only answer): Q4_K_M 120.5, Q4_K_XL 78.4, Q5 75.3, Q6 116.4 tok/s. Single short probe; treat as noisy, not a decode rate.

Bring-up (not a quant screen): UD-Q4_K_XL, no speculation: prefill 2,310.8 tok/s, decode 75.3 tok/s, VRAM 34,874 MiB in the Hermes bench (Source: R/20261204T155117Z-bench-rtx-qwen4/SUMMARY.md).

### Qwen4 speculation grid

All 1 slot, f16 KV, ctx 262,144. n-gram = `ngram-mod` 24/48/64; MTP = head embedded in the GGUF (`--spec-type draft-mtp`).

| Quant | Candidate | Geo tok/s | vs none | code_rewrite | log_extract | tool_call | reasoning | Accept | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL | n-gram + MTP 3 | 136.73 | 1.72x | 328.77 | 98.04 | 87.78 | 123.52 | 0.575 | 40,356 |
| UD-Q4_K_XL | MTP 2 | 114.07 | 1.43x | 119.79 | 111.87 | 99.34 | 127.19 | 0.737 | 40,354 |
| UD-Q4_K_XL | MTP 3 | 105.83 | 1.33x | 111.59 | 103.38 | 87.74 | 123.95 | 0.554 | 40,352 |
| UD-Q4_K_XL | MTP 4 | 91.51 | 1.15x | 93.05 | 86.42 | 77.11 | 113.08 | 0.403 | 40,354 |
| UD-Q4_K_XL | none | 79.66 | 1.00x | 80.46 | 75.97 | 81.01 | 81.31 | - | 34,906 |
| UD-Q5_K_XL | **n-gram + MTP 2 (production)** | 142.45 | 1.82x | 353.34 | 99.83 | 95.32 | 122.46 | 0.640 | 43,202 |
| UD-Q5_K_XL | none | 78.10 | 1.00x | 79.11 | 74.67 | 79.25 | 79.47 | - | 37,644 |
| UD-Q6_K_XL | n-gram + MTP 2 | 141.49 | 1.85x | 327.52 | 101.60 | 100.26 | 120.12 | 0.642 | 45,578 |
| UD-Q6_K_XL | n-gram + MTP 3 | 128.48 | 1.68x | 277.97 | 96.99 | 90.01 | 112.29 | 0.585 | 45,576 |
| UD-Q6_K_XL | MTP 2 | 109.32 | 1.43x | 112.88 | 104.46 | 100.67 | 120.30 | 0.754 | 45,574 |
| UD-Q6_K_XL | none | 76.58 | 1.00x | 77.24 | 73.12 | 77.28 | 78.79 | - | 39,820 |

Source: Q4D/s3-spec-UD-Q4_K_XL, Q4D/s3c-spec-UD-Q6_K_XL, Q4D/s3d-spec-UD-Q5_K_XL (`SUMMARY.md`). Q5 and Q6 were not run with MTP 3/4 alone. Depth: Q4_K_XL MTP alone, depth 2 114.07 > 3 105.83 > 4 91.51 tok/s (3 and 4 slower on all four workloads); the Q4_K_XL winner n-gram + MTP 3 (136.73) came from a grid without n-gram + MTP 2; Q6: n-gram + MTP 2 141.49 > n-gram + MTP 3 128.48 (slower on all four workloads); Q5 was run only as production vs none (142.45 vs 78.10, acceptance 0.64, 43,202 MiB). "none" differs between S1 and S3 runs by up to 0.6 tok/s (run-to-run).

n-gram table placement (UD-Q4_K_XL, ctx 131,072, n-gram + MTP 3; Source: Q4D/REPORT.md "Engram placement"):

| Placement | Decode none / spec geo tok/s | Prefill 32K tok/s | VRAM peak MiB | Load s | Max ctx f16 / q8_0 |
|---|---|---|---|---|---|
| RAM, lazy (default) | 79.9 / 137.0 | 2,047.1 | 33,210 | 6.0 | 262,144 / 524,288 (ram group; f16 failed at 524,288, q8_0 started at 524,288 with the first request not tested; q8_0 is rejected for decode speed) |
| RAM, Q5_1 table (`--ple`) | 79.7 / 140.6 | 2,050.1 | 33,210 | 6.0 | 262,144 / 524,288 (ram group) |
| VRAM, Q5_1 table (`-ot per_layer_token_embd=CUDA0 --lazy-mode off`) | 80.2 / 142.3 | 2,041.6 | 47,858 | 32.2 | none loads |

VRAM by component, Qwen4 UD-Q5_K_XL, ctx 262,144 (Source: Q4D/s5e-vram-UD-Q5_K_XL-262k/VRAM.md):

| Load | VRAM peak MiB |
|---|---|
| full (f16, n-gram + MTP 2, vision, `-ub 4096`) | 42,848 |
| no speculation | 37,310 |
| no speculation, q8_0 KV | 34,430 |
| no speculation, `-ub 2048` | 35,298 |
| no speculation, `-c 4096` | 28,270 |

| Component | MiB |
|---|---|
| speculation (MTP draft context + n-gram) | 5,538 |
| KV cache f16 (f16 minus q8_0) | 6,144 |
| compute buffers that scale with `-ub` | 4,024 |
| everything that scales with context (ctx vs 4096) | 9,040 |
| fixed at ctx 4096 (weights on GPU, CUDA context, fixed compute) | 28,270 |

Context fit (f16, n-gram + MTP 2, vision, `-ub 4096`; 4K needle request at each size; Source: Q4D/s5d-fit-*, Q4D/s5f-fit-*, Q4D/s5-kvdepth-UD-Q6_K_XL-*-c524288):

| Quant | `-c` | Result | VRAM peak MiB | 4K prefill / decode tok/s | Load s |
|---|---|---|---|---|---|
| UD-Q6_K_XL | 262,144 | loads | 45,578 | not measured at 4K | not measured |
| UD-Q6_K_XL | 311,296 | loads | 48,238 | 1,902.7 / 89.1 | 18.2 |
| UD-Q6_K_XL | 327,680 | server up, first request closed the connection | 48,312 | - | 12.0 |
| UD-Q6_K_XL | 393,216 | server exited rc=1 | - | - | - |
| UD-Q6_K_XL | 524,288 (f16 and q8_0) | server exited rc=1 | - | - | - |
| UD-Q5_K_XL | 262,144 | loads | 43,202 | not measured at 4K | 20.0 |
| UD-Q5_K_XL | 344,064 | loads | 47,646 | 1,966.3 / 82.0 | 10.0 |
| UD-Q5_K_XL | 360,448 | server up, first request closed the connection | 48,382 | - | 10.0 |

Fit-run load times (10-18 s) are below the S1 screen loads (16-22 s); the S1 screen is the cold figure.

### Inkling quants and spec grid

Unsloth fork `local/llama-cpp-unsloth:b12676-mix-c32dcc8-sm75`, f16 KV, ctx 262,144, DSpark drafter `dspark-Inkling-2-Mini-Q8_0_Old.gguf`.

| Quant | Runtime | Geo tok/s (none) | code | log | tool | reasoning | Prefill 32K tok/s | VRAM peak MiB | Load s |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | fork | 53.57 | 53.42 | 48.93 | 55.76 | 56.51 | 1,194.8 | 26,940 | 12.0 |
| NVFP4 (ggml-org) | fork | 53.09 | 53.19 | 48.51 | 54.93 | 56.03 | 1,198.5 | 27,912 | 16.0 |
| UD-Q8_K_XL | fork | 44.00 | 44.94 | 41.22 | 44.08 | 45.91 | 932.2 | 32,668 | 22.0 |
| UD-Q4_K_M | mainline (ghcr.io/ggml-org image), `-c 32768` | 39.28 | 38.97 | 35.14 | 41.33 | 42.06 | 194.3 | 31,382 | 46.1 |

Source: INK/s1-screen-B-UD-Q4_K_M, -NVFP4, -UD-Q8_K_XL, INK/s1-screen-A-UD-Q4_K_M-32k (`SUMMARY.md`, `raw.jsonl` for load_s). Mainline at `-c 262144` does not load (102 GB compute buffer, as recorded in RTX 8000 LLM benchmarks; the s1 screen only ran mainline at 32,768). The mainline 32K run failed 1 of 4 quality checks (log_extract). With `-ub 4096` Q4_K_M prefill 32K is 1,308.0 tok/s (INK/s4-ctx-UD-Q4_K_M-ub4096).

Speculation grid, UD-Q4_K_M (Source: INK/s3-spec-UD-Q4_K_M/SUMMARY.md); replays on NVFP4 and Q8 (INK/s3-replay-*):

| Quant | Candidate | Geo tok/s | vs none | code | log | tool | reasoning | Accept | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| UD-Q4_K_M | **DSpark n3 (production)** | 72.41 | 1.38x | 81.41 | 71.73 | 65.17 | 72.24 | 0.879 | 29,860 |
| UD-Q4_K_M | DSpark n5 | 69.57 | 1.33x | 84.70 | 75.70 | 56.10 | 65.12 | 0.790 | 29,864 |
| UD-Q4_K_M | ngram-mod 12/12/32 + DSpark n3 | 68.62 | 1.31x | 104.29 | 52.72 | 64.97 | 62.06 | 0.657 | 29,916 |
| UD-Q4_K_M | DSpark n2 | 68.23 | 1.30x | 73.20 | 64.29 | 65.47 | 70.36 | 0.916 | 29,856 |
| UD-Q4_K_M | ngram-mod 24/48/64 (1 quality miss) | 66.90 | 1.27x | 144.75 | 45.61 | 54.89 | 55.26 | 0.698 | 27,176 |
| UD-Q4_K_M | ngram-mod 12/12/32 | 59.27 | 1.13x | 107.27 | 42.11 | 53.23 | 51.34 | 0.606 | 27,322 |
| UD-Q4_K_M | none | 52.48 | 1.00x | 52.15 | 48.06 | 54.21 | 55.85 | - | 26,940 |
| NVFP4 | DSpark n3 (1 quality miss) | 70.80 | 1.34x | 79.34 | 70.61 | 63.07 | 71.13 | 0.869 | 30,832 |
| NVFP4 | DSpark n5 | 68.53 | 1.30x | 86.02 | 72.61 | 52.70 | 66.99 | 0.785 | 30,834 |
| NVFP4 | none | 52.89 | 1.00x | 52.69 | 48.46 | 54.93 | 55.78 | - | 27,912 |
| UD-Q8_K_XL | DSpark n3 (1 quality miss) | 46.24 | 1.04x | 51.83 | 49.90 | 42.04 | 42.05 | 0.883 | 35,542 |
| UD-Q8_K_XL | none | 44.65 | 1.00x | 44.43 | 41.85 | 45.41 | 47.06 | - | 32,670 |
| UD-Q8_K_XL | DSpark n5 (2 quality misses) | 41.88 | 0.94x | 53.10 | 50.15 | 32.63 | 35.42 | 0.818 | 35,552 |

Memory: Inkling f16 KV at `-c 524288` loads: UD-Q4_K_M 36,162 MiB, NVFP4 37,132 MiB, UD-Q8_K_XL 41,888 MiB; q8_0 KV 28,268 / 29,238 / 33,988 MiB (Source: INK/s5-kvdepth-*/KVDEPTH.md). Load at `-c 524288`: 12.0 / 14.1 / 20.0 s f16 (Source: INK/job.log).

### Qwen3.8 Q6 and Q5

Mainline llama.cpp CUDA `b1b770d90` (image.env digest), f16 KV, ctx 262,144, 1 slot unless noted, 2026-11-14. Q5 was tested and the model deleted the same day.

Tune winners:

| Quant | Winner | Slots | Geo none -> winner tok/s | code | log | tool | reasoning | Accept | VRAM peak MiB | Load s |
|---|---|---|---|---|---|---|---|---|---|---|
| UD-Q6_K_XL | n-gram 24/48/64 + MTP 5, p-min 0.5 | 1 | 20.60 -> 68.38 | 193.47 | 49.75 | 43.80 | 51.87 | 0.651 | 45,440 | 34.0 |
| UD-Q5_K_XL | n-gram 12/12/32 + MTP 5, p-min 0.75 | 2 | 24.03 -> 73.44 | 162.28 | 51.54 | 47.79 | 72.79 | 0.660 | 41,320 (1 slot); 42,218 (2 slots) | 32.0 |

Source: R/20261114T073621Z-tune-q6/SUMMARY.md, R/20261114T111500Z-tune-q5/SUMMARY.md, raw.jsonl (`load_s`). `COMPARISON.md` lists Q5 at 44,018 MiB and Q6 at 48,136 MiB: those are the 4-slot peaks. Q5 is 3.06x over none, Q6 3.32x. The geo-mean winner leans on code_rewrite: on log_extract and tool_call MTP 5 alone is equal or better (Source: R/2026-11-14-NOTES.md).

Spec ladder, UD-Q6_K_XL (1 slot):

| Candidate | Geo tok/s | vs none | code_rewrite | log_extract | tool_call | reasoning | Accept | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| mod-24-48-64+mtp5-pmin0.5 | 68.38 | 3.32x | 193.47 | 49.75 | 43.8 | 51.87 | 0.651 | 45440 |
| mod-12-12-32+mtp5-pmin0.5 | 65.2 | 3.17x | 159.56 | 46.16 | 41.7 | 58.83 | 0.642 | 45438 |
| k4v-12-16-1+mtp5-pmin0.5 | 62.9 | 3.05x | 113.87 | 59.41 | 44.53 | 51.95 | 0.908 | 45438 |
| mod+k4v+mtp5-pmin0.5 | 62.89 | 3.05x | 129.76 | 52.15 | 44.32 | 52.15 | 0.72 | 45438 |
| mtp5-pmin0.5 | 52.23 | 2.54x | 58.63 | 54.89 | 44.58 | 51.86 | 0.934 | 45430 |
| mtp5-pmin0.75 | 52.15 | 2.53x | 58.76 | 54.21 | 44.01 | 52.77 | 0.96 | 45436 |
| mtp5 | 50.98 | 2.47x | 57.92 | 54.37 | 41.33 | 51.88 | 0.91 | 45434 |
| mtp4 | 50.76 | 2.46x | 56.0 | 51.83 | 43.42 | 52.66 | 0.937 | 45286 |
| k4v-8-8-2+mtp5-pmin0.5 | 50.51 | 2.45x | 58.54 | 53.33 | 40.19 | 51.89 | 0.918 | 45438 |
| mtp3 | 47.92 | 2.33x | 51.81 | 47.84 | 43.54 | 48.88 | 0.954 | 45136 |
| mtp2 | 44.24 | 2.15x | 46.32 | 42.51 | 42.34 | 45.93 | 0.973 | 44986 |
| mod-12-12-32 | 38.4 | 1.86x | 116.73 | 31.87 | 21.97 | 26.59 | 0.59 | 41176 |
| mtp1 | 34.66 | 1.68x | 35.95 | 32.55 | 33.98 | 36.31 | 0.981 | 44836 |
| mod-24-48-64 | 34.59 | 1.68x | 118.45 | 27.04 | 21.13 | 21.15 | 0.629 | 41178 |
| k4v-12-16-1 | 29.12 | 1.41x | 72.88 | 21.87 | 21.26 | 21.21 | 0.872 | 41176 |
| k4v-8-8-2 | 21.72 | 1.05x | 21.08 | 23.29 | 21.21 | 21.37 | 0.741 | 41176 |
| none | 20.6 | 1.00x | 20.87 | 19.2 | 21.2 | 21.21 | None | 41166 |

Source: R/20261114T073621Z-tune-q6/SUMMARY.md.

Spec ladder, UD-Q5_K_XL (1 slot):

| Candidate | Geo tok/s | vs none | code_rewrite | log_extract | tool_call | reasoning | Accept | VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| mod-12-12-32+mtp5-pmin0.75 | 73.44 | 3.06x | 162.28 | 51.54 | 47.79 | 72.79 | 0.66 | 41320 |
| mod-24-48-64+mtp5-pmin0.75 | 73.25 | 3.05x | 191.36 | 57.59 | 47.08 | 55.48 | 0.698 | 41316 |
| mod+k4v+mtp5-pmin0.75 | 68.15 | 2.84x | 136.01 | 57.59 | 48.51 | 56.77 | 0.728 | 41320 |
| k4v-12-16-1+mtp5-pmin0.75 | 66.2 | 2.75x | 119.72 | 63.87 | 46.46 | 54.05 | 0.937 | 41314 |
| mtp5-pmin0.75 | 54.85 | 2.28x | 60.6 | 56.37 | 48.82 | 54.27 | 0.965 | 41316 |
| k4v-8-8-2+mtp5-pmin0.75 | 54.31 | 2.26x | 60.5 | 56.02 | 47.86 | 53.62 | 0.962 | 41316 |
| mtp5-pmin0.5 | 53.79 | 2.24x | 59.17 | 56.14 | 47.72 | 52.83 | 0.928 | 41316 |
| mtp5 | 52.58 | 2.19x | 59.77 | 56.14 | 42.68 | 53.38 | 0.904 | 41316 |
| mtp4 | 52.14 | 2.17x | 58.08 | 53.58 | 44.32 | 53.58 | 0.932 | 41168 |
| mod-12-12-32 | 51.19 | 2.13x | 134.0 | 44.51 | 26.98 | 42.66 | 0.632 | 37056 |
| mtp3 | 49.45 | 2.06x | 54.12 | 50.15 | 43.29 | 50.91 | 0.94 | 41012 |
| mtp2 | 46.99 | 1.96x | 49.66 | 45.55 | 43.93 | 49.05 | 0.962 | 40868 |
| mod-24-48-64 | 42.78 | 1.78x | 129.5 | 38.27 | 25.41 | 26.59 | 0.646 | 37058 |
| mtp1 | 39.34 | 1.64x | 40.62 | 36.52 | 39.18 | 41.19 | 0.985 | 40718 |
| k4v-12-16-1 | 35.86 | 1.49x | 80.88 | 33.27 | 24.82 | 24.77 | 0.915 | 37056 |
| k4v-8-8-2 | 25.11 | 1.04x | 24.49 | 26.37 | 24.73 | 24.9 | 0.778 | 37054 |
| none | 24.03 | 1.00x | 24.36 | 22.21 | 24.81 | 24.85 | None | 37052 |

Source: R/20261114T111500Z-tune-q5/SUMMARY.md. Spec + 4 slots broke: Q5 server abort (1/8 tasks), Q6 6/8 quality at 22.92 tok/s aggregate. Never use 4 slots with speculation on this build.

KV type on Q6, daily spec, 4 workloads x 2 reps (Source: R/20261114T162748Z-kv-q6/KV.md):

| KV | Geo tok/s | Peak VRAM (computed from KV.md: GiB x 1,024) | Decode change at 32K / 128K / 240K / 255K |
|---|---|---|---|
| f16 | 68.27 | 45,445 MiB (44.38 GiB) | baseline |
| q8_0 | 67.25 | 39,207 MiB (38.29 GiB) | -8% / -25% / -34% / -34% |
| q8_0 main, f16 draft | 69.25 | 38,615 MiB (37.71 GiB) | not run at depth |

### Decode and prefill by depth

Qwen4 UD-Q6_K_XL, n-gram + MTP 3, `-c 262144`, decode 2,048 tokens, thinking off (Source: Q4D/s5-kvdepth-UD-Q6_K_XL-f16-c262144, -q8_0-c262144, Q4D/s5c-kvdepth-UD-Q6_K_XL-f16-256k):

| Depth (prompt tok) | f16 prefill / decode tok/s | f16 VRAM peak MiB | q8_0 prefill / decode tok/s | q8_0 VRAM peak MiB | Needle |
|---|---|---|---|---|---|
| 32K (32,019 cold) | 2,025.5 / 67.6 | 45,576 | 2,004.7 / 60.2 | 42,618 | found (both) |
| 128K (99,577 delta, 27,923 cached) | 1,042.8 / 59.3 | 45,578 | 1,034.6 / 43.3 | 42,620 | found (both) |
| 255K (254,908 cold, separate run) | 744.3 / 48.9 | 45,576 | not measured | - | found |

The sweep stopped at 128K because decode fell under the 60 tok/s floor (`--min-decode`). `-c 524288` does not load with f16 or q8_0.

Inkling UD-Q4_K_M, no speculation, f16, ub 4096, `-c 262144`, ctx sweep (Source: INK/s4-ctx-UD-Q4_K_M-ub4096, -ub2048):

| Depth (prompt tok) | ub 4096 prefill / decode | ub 2048 prefill / decode | VRAM peak MiB (ub 4096 / ub 2048) |
|---|---|---|---|
| 4K (4,054) | 1,391.1 / 53.8 | 1,239.7 / 49.8 | 29,236 / 26,942 |
| 32K (32,026) | 1,308.0 / 49.4 | 1,195.6 / 50.0 | 29,238 / 26,942 |
| 128K (127,783) | 951.7 / 35.4 | 887.9 / 35.2 | 29,238 / 26,942 |
| 240K (239,431) | 726.7 / 23.2 | 687.2 / 22.9 | 29,246 / 26,950 |
| 255K (254,376) | 703.2 / 22.3 | 666.0 / 22.5 | 29,252 / 26,956 |

Inkling `kvdepth` at `-c 524288`, no speculation, decode 256 tokens, prefill = delta chunk of one growing conversation (Source: INK/s5-kvdepth-*/KVDEPTH.md). Decode tok/s, f16 / q8_0:

| Depth | UD-Q4_K_M | NVFP4 | UD-Q8_K_XL |
|---|---|---|---|
| 4K | 54.7 / 49.4 | 53.1 / 51.6 | 46.0 / 42.5 |
| 32K | 48.7 / 45.9 | 46.1 / 45.6 | 39.3 / 39.5 |
| 128K | 33.2 / 30.7 | 33.8 / 30.3 | 30.2 / 27.6 |
| 256K | 21.8 / 20.2 | 21.7 / 20.5 | 19.4 / 19.2 |
| 384K | 15.4 / 15.6 | 15.4 / 15.1 | 14.9 / 14.8 |
| 500K | 11.9 / 12.5 | 12.1 / 12.7 | 11.8 / 11.8 |

Prefill tok/s, f16 / q8_0 (delta chunk):

| Depth | UD-Q4_K_M | NVFP4 | UD-Q8_K_XL |
|---|---|---|---|
| 4K | 1,270.1 / 1,196.4 | 1,262.9 / 1,208.9 | 967.4 / 952.4 |
| 32K | 1,185.3 / 1,080.3 | 1,186.5 / 1,082.7 | 922.6 / 862.6 |
| 128K | 824.7 / 675.0 | 824.4 / 676.9 | 688.0 / 582.7 |
| 256K | 532.5 / 402.5 | 532.3 / 402.9 | 472.8 / 366.7 |
| 384K | 378.9 / 274.7 | 379.4 / 274.8 | 347.9 / 258.6 |
| 500K | 296.1 / 210.4 | 296.5 / 210.7 | 277.4 / 201.3 |

The sweep's needle column is not a recall result (256 output tokens are mostly thinking); recall was tested separately with 2,048 output tokens and passed at 128K and 220K (RTX 8000 LLM benchmarks; raw file for that test not located).

Qwen3.8, tune.py ctx stage, speculation winner on, 64 output tokens (Source: R/20261114T073621Z-tune-q6/SUMMARY.md, R/20261114T111500Z-tune-q5/SUMMARY.md):

| Depth (prompt tok) | Q6 prefill / decode | Q5 prefill / decode | VRAM peak MiB (Q6 / Q5) |
|---|---|---|---|
| 4K (4,014) | 113.0 / 0.2 | 90.3 / 0.2 | 45,410 / 41,290 |
| 32K (32,048) | 589.8 / 19.5 | 563.5 / 20.8 | 45,410 / 41,290 |
| 128K (127,707) | 359.3 / 15.7 | 349.2 / 17.1 | 45,410 / 41,290 |
| 240K (239,360) | 248.5 / 12.7 | 243.2 / 13.8 | 45,410 / 41,290 |
| 255K (254,353) | 238.2 / 12.4 | 233.9 / 13.6 | 45,410 / 41,292 |

4K rows include CUDA warm-up (decode 0.2 tok/s): trust 32K and above (Source: R/2026-11-14-NOTES.md). Q6 f16 vs q8_0 at depth: see the KV table above.

## Time to completion

### Hermes log bench

One real Hermes task; score 100 = full marks. Wall s per run, generated tokens in brackets. Decode and prefill medians from the summary. Effort: "high" for the Qwen4 Q6 rows is taken from the bench purpose text of R/20261204T184355Z-bench-rtx-qwen4-effort-low ("vs high: median 53.8 s"), not from a meta.json field; Inkling "medium" = the server default; Qwen3.8 "medium" = the recipe default (RTX 8000 - Qwen3.8-27B Q6 llama.cpp). meta.json records no effort for those rows.

| Model, quant | Speculation | Effort | Mode | Runs, wall s (generated tokens) | Median s | Score (median / min) | Decode / prefill tok/s (median) | Source |
|---|---|---|---|---|---|---|---|---|
| Mistral 5 Nano 95B MXFP4 | text reuse + MTP 2 | low | solo | 71.8 (2,687), 292.1 (9,233), 107.1 (4,734) | **107.1** | 100 / 100 | 60.3 / 704.1 | 2026-12-23 bench, effort low |
| Mistral 5 Nano 95B MXFP4 | text reuse + MTP 2 | high | solo | 149.7 (6,544), 79.5 (3,343), 158.3 (6,847) | **149.7** | 100 / 100 | 61.7 / 695.9 | 2026-12-23 bench, effort high |
| **Glimmer 1.5 IQ4_XS (production 2026-12-22)** | DFlash 15 + text reuse | low | solo | 32.5 (1,313), 32.9 (1,246), 32.4 (1,104) | **32.5** | 100 / 100 | 91.8 / n/a | 2026-12-22 bench, effort low |
| Glimmer 1.5 IQ4_XS | DFlash 15 + text reuse | low | solo | 31.8 (1,117), 32.9 (1,245), 35.0 (1,387) | **32.9** | 100 / 100 | 93.0 / 775.1 | 2026-12-23 bench, effort low |
| Glimmer 1.5 IQ4_XS | DFlash 15 + text reuse | high | solo | 54.7 (2,363), 63.2 (2,825), 62.5 (3,127) | **62.5** | 100 / 100 | 81.1 / 761.8 | 2026-12-23 bench, effort high |
| Glimmer 1.5 IQ4_XS | DFlash 15 + text reuse | medium | solo | 44.4 (1,908), 43.3 (1,961), 50.8 (2,159) | 44.4 | 100 / 100 | 85.1 / n/a | 2026-12-22 bench, effort medium |
| Glimmer 1.5 IQ4_XS | DFlash 15 + text reuse | high | solo | 72.3 (2,885), 51.6 (2,399), 51.5 (2,504) | 51.6 | 100 / 100 | 90.9 / n/a | 2026-12-22 bench, effort high |
| Qwen4 UD-Q4_K_XL (bring-up) | none | not recorded | solo | 65.0 (3,575) | 65.0 | 100 / 100 | 75.3 / 2,310.8 | R/20261204T155117Z-bench-rtx-qwen4 |
| Qwen4 UD-Q6_K_XL | n-gram + MTP 3 | not recorded | solo | 56.9 (3,941), 28.7 (2,074) | 42.8 | 100 / 100 | 91.2 / 2,016.3 | R/20261204T173705Z-bench-rtx-qwen4 |
| Qwen4 UD-Q6_K_XL | n-gram + MTP 2 | high | solo | 41.8 (2,858), 134.1 (11,997), 53.8 (4,676) | 53.8 | 100 / 100 | 99.6 / 1,902.4 | R/20261204T183703Z-bench-rtx-qwen4 |
| Qwen4 UD-Q6_K_XL, 5 runs pooled (the two rows above) | MTP 3 and MTP 2 | high | solo | 28.7, 41.8, 53.8, 56.9, 134.1 | 53.8 | 100 | not pooled | computed: median of the 5 runs |
| Qwen4 UD-Q6_K_XL | n-gram + MTP 2 | low | solo | 54.1 (3,863), 46.1 (3,524), 29.4 (2,788) | 46.1 | 100 / 100 | 100.1 / 1,939.3 | R/20261204T184355Z-bench-rtx-qwen4-effort-low |
| **Qwen4 UD-Q5_K_XL (production)** | n-gram + MTP 2 | low | solo | 38.5 (2,839), 29.3 (2,234), 28.4 (2,103) | **29.3** | 100 / 100 | 102.9 / 2,044.6 | R/20261204T200517Z-bench-rtx-qwen4-effort-low |
| **Qwen4 UD-Q5_K_XL (current settings)** | n-gram 24/48/96 + MTP 1 | low | solo | 27.6 (1,744), 30.0 (2,376), 28.2 (1,935) | **28.2** | 100 / 100 | 103.6 / 2,381.0 | 2026-12-23 bench, effort low |
| **Qwen4 UD-Q5_K_XL (current settings)** | n-gram 24/48/96 + MTP 1 | high | solo | 38.0 (2,359), 35.1 (2,681), 45.8 (3,086) | **38.0** | 100 / 100 | 102.2 / 2,311.0 | 2026-12-23 bench, effort high |
| Inkling UD-Q4_K_M | DSpark n3 | row default (medium) | solo | 44.3 (2,230), 40.7 (1,992); 42.3 (1,907), 62.7 (3,360), 49.9 (2,556) | 44.3 (5 runs pooled) | 100 / 100 | 72.1 / 1,086.5 (first 2 runs); 69.0 / 1,073.8 (next 3) | R/20261204T173847Z-bench-rtx-inkling, R/20261204T184637Z-bench-rtx-inkling |
| Inkling UD-Q4_K_M | DSpark n3 | medium (2026-11-26) | solo | 42.9 (1,889), 56.0 (2,737) | 49.5 | 100 / 100 | 65.0 / 990.9 | R/20261126T065405Z-bench-rtx-inkling |
| Inkling NVFP4 | DSpark n5 | medium (2026-11-26) | solo | 63.9 (3,206), 84.0 (4,344) | 74.0 | 100 / 100 | 65.0 / 922.1 | R/20261126T065114Z-bench-rtx-inkling |
| Inkling UD-Q8_K_XL | none | medium (2026-11-26) | solo | 64.3 (2,069), 73.6 (2,525) | 68.9 | 100 / 100 | 44.5 / 789.6 | R/20261126T064833Z-bench-rtx-inkling |
| Qwen3.8 Q6 | n-gram + MTP 5 | medium | **solo** | 108.8 (2,129), 77.6 (2,776) | 93.2 | 100 / 100 | 40.5 / 422.9 | R/20261114T144101Z-bench-rtx-q6 |
| Qwen3.8 Q6 | n-gram + MTP 5 | medium | **delegate** | 259.2 (9,871), 147.0 (5,835) | 203.1 | 100 / 100 | 49.9 / 605.8 | R/20261114T144101Z-bench-rtx-q6 |
| Qwen3.8 Q5 | n-gram + MTP 5 | medium | **solo** | 119.9 (2,194), 57.3 (1,844) | 88.6 | 100 / 100 | 40.1 / 392.2 | R/20261114T145159Z-bench-rtx-q5 |
| Qwen3.8 Q5 | n-gram + MTP 5 | medium | **delegate** | 263.3 (8,649, score 97), 140.0 (5,453, score 96) | 201.7 | 96.5 / 96.0 | 48.8 / 565.8 | R/20261114T145159Z-bench-rtx-q5 |
| Qwen3.8 GPTQ-INT4 (B70, vLLM) | MTP 3 | medium (bench README) | solo, validation run 2 | 705.6 (16,240) | 705.6 | 0 / 0 (repetition loop) | not recorded | R/20261114T060727Z-bench-arc-b70-vllm-gptq4 |
| Qwen3.8 GPTQ-INT4 (B70, vLLM), superseded run | MTP 3 | not recorded | solo | 68.3 (3,317) | 68.3 | 100 | not recorded | R/_superseded/20261114T055059Z-bench-arc-b70-vllm-gptq4 |

Notes:
- Rep 1 prefill is lower than rep 2 in the Qwen3.8 rows (Q6: 245.4 vs 600.4 tok/s; Q5: 213.1 vs 571.3); rep 1 is also the slower run in those rows.
- Qwen4 Q6 effort high produced one 134.1 s run (11,997 generated tokens); effort low had no run above 54.1 s.
- The delegate rows are 2-run medians; Q5 delegate lost score on a missed INC-3 count (97) and a missing `slo_owner` field (96).
- Qwen4 effort is set per Qwen4-35B-A3B evaluation 2026-12-04: Hermes main `low`.

### agent-bench s/task

Thinking at the server default (Qwen4 and Glimmer high, Inkling medium). Mean wall s per task over completed tasks. Source: Q4D/s7-intel/agent-bench/*.json, Q4D/s7d-agent-UD-Q5_K_XL/*.json (summary.mean_wall_s). The Mistral 5 Nano row and the second Qwen4 Q5 row are from 2026-12-23, the Glimmer row from 2026-12-22.

| Model | agent-hard (14) | agent-main (33) |
|---|---|---|
| Mistral 5 Nano 95B MXFP4 (2026-12-23) | 14/14 at 15.6 s/task | 33/33 at 12.9 s/task |
| Qwen4 UD-Q6_K_XL | 14/14 at 6.8 s/task | 33/33 at 6.1 s/task |
| **Glimmer 1.5 IQ4_XS (production 2026-12-22)** | 14/14 at 24.9 s/task | 33/33 at 40.9 s/task (median 18.9) |
| Qwen4 UD-Q5_K_XL (2026-12-04, older settings) | 14/14 at 7.9 s/task | 33/33 at 4.9 s/task |
| **Qwen4 UD-Q5_K_XL (current settings, 2026-12-23)** | 14/14 at 6.9 s/task | 33/33 at 4.3 s/task |
| Inkling UD-Q4_K_M | 14/14 at 24.6 s/task | 33/33 at 17.3 s/task |
| Qwen3.8 Q6 / Q5 / B70 GPTQ | not measured (11-14 runs fall in the broken-bench window) | not measured |

Other checks, Qwen4: smoke 15/15 on Q6 and Q5 (Q4D/s6c-smoke-UD-Q6_K_XL.txt, Q4D/s6d-smoke-UD-Q5_K_XL.txt); Hermes checks: transcripts (`json.txt`, `skill.txt`, `terminal.txt`, `vision.txt` in Q4D/s6c-hermes-checks-UD-Q6_K_XL and Q4D/s6d-hermes-checks-UD-Q5_K_XL). Graded results: 6/6 on both quants (vision, skill_view, strict JSON, terminal, recall at 128K and 220K), in `RESULTS.jsonl` in each of those dirs.

The older MBD agent-bench numbers (B70, llama.cpp SYCL, different thinking states) are in Arc B70; they are not comparable with this table.

### 8-task completion runs (Qwen3.8 Q6 / Q5, 2026-11-14)

8 mixed tasks, completion time in s (tune.py concurrency stage); quality = tasks answered correctly. Source: R/20261114T073621Z-tune-q6/SUMMARY.md, R/20261114T111500Z-tune-q5/SUMMARY.md.

| Quant | Speculation | Slots | Completion s | Aggregate tok/s | Per-stream tok/s | Quality | VRAM peak MiB |
|---|---|---|---|---|---|---|---|
| Q6 | winner (n-gram + MTP 5) | 1 | **213.8** | 59.96 | 99.3 | 8/8 | 45,440 |
| Q6 | winner | 2 | 221.9 | 58.63 | 47.95 | 8/8 | 46,342 |
| Q6 | winner | 4 | 250.2 | 22.92 | 7.33 | 6/8 | 48,136 |
| Q6 | none | 1 | 726.7 | 18.13 | 20.43 | 8/8 | 41,166 |
| Q6 | none | 2 | 448.2 | 29.13 | 16.56 | 8/8 | 41,330 |
| Q6 | none | 4 | 444.2 | 29.71 | 11.31 | 8/8 | 41,630 |
| Q5 | winner (n-gram + MTP 5) | 1 | 233.9 | 56.24 | 90.53 | 8/8 | 41,320 |
| Q5 | winner | 2 | **218.9** | 56.54 | 46.86 | 8/8 | 42,218 |
| Q5 | winner | 4 | 229.4 | 2.35 | 2.12 | 1/8 (server abort) | 44,018 |
| Q5 | none | 1 | 641.5 | 20.58 | 23.75 | 8/8 | 37,052 |
| Q5 | none | 2 | 390.0 | 31.73 | 20.46 | 8/8 | 37,206 |
| Q5 | none | 4 | 435.7 | 30.83 | 9.91 | 8/8 | 37,500 |

No Qwen4 or Inkling 8-task run is recorded (the concurrency tables in their SUMMARY.md files are empty): not measured.

### Cold prefill time of a 255K prompt

Computed: 255,000 / cold prefill tok/s at ~255K (a cold prompt: no cache).

| Model | Prefill tok/s at ~255K | Time to first token | Source of tok/s |
|---|---|---|---|
| Qwen4 UD-Q6_K_XL (Q5 not measured) | 744.3 | 342.6 s, 5.7 min (computed: 255,000 / 744.3) | Q4D/s5c-kvdepth-UD-Q6_K_XL-f16-256k |
| Inkling UD-Q4_K_M, ub 4096 | 703.2 | 362.6 s, 6.0 min (computed: 255,000 / 703.2) | INK/s4-ctx-UD-Q4_K_M-ub4096 |
| Qwen3.8 UD-Q6_K_XL | 238.2 | 1,070.5 s, 17.8 min (computed: 255,000 / 238.2) | R/20261114T073621Z-tune-q6 |
| Qwen3.8 UD-Q5_K_XL | 233.9 | 1,090.2 s, 18.2 min (computed: 255,000 / 233.9) | R/20261114T111500Z-tune-q5 |
| Qwen3.8 GPTQ-INT4 (B70) | 734.6 at 120K | 163.3 s at 120K (measured TTFT); 255K does not fit in 131,072 | GPB/arc-b70-32g-vllm-gptq4/20261113T050918Z-c6a0b5/REPORT.md L1 |

### Load times

| Model, config | Load s | Source |
|---|---|---|
| Qwen4 Q4_K_M / Q4_K_XL / Q5 / Q6, ctx 262,144 | 16.0 / 16.1 / 20.0 / 22.1 | Q4D/REPORT.md |
| Qwen4 Q4_K_XL, n-gram table in RAM (lazy), ctx 131,072 | 6.0 | Q4D/REPORT.md (S4b) |
| Qwen4 Q4_K_XL, n-gram table in VRAM | 32.2 | Q4D/REPORT.md (S4b) |
| Inkling Q4_K_M / NVFP4 / Q8, ctx 262,144 | 12.0 / 16.0 / 22.0 | INK/s1-screen-B-*/raw.jsonl |
| Inkling Q4_K_M / NVFP4 / Q8, ctx 524,288 f16 | 12.0 / 14.1 / 20.0 | INK/job.log |
| Qwen3.8 Q6, none / winner | 32.0 / 34.0 | R/20261114T073621Z-tune-q6/raw.jsonl |
| Qwen3.8 Q5, none / winner | 38.0 / 32.0 | R/20261114T111500Z-tune-q5/raw.jsonl |
| Qwen3.8 GPTQ-INT4 (B70), start to ready, rep 1 (cold-ish) / rep 2 (warm) | 187.1 / 185.2 | GPB/arc-b70-32g-vllm-gptq4/20261113T050918Z-c6a0b5/REPORT.md L9 |

## Quality (within a model only)

Reference quant is named in every table. KLD tables are comparable only inside the table.

### Qwen4-35B-A3B, reference UD-Q8_K_XL (ours)

wikitext, 40 x 512 tokens. Source: Q4D/s2-kld/KLD.md, Q4D/s2-kld/kld.json. Q8 PPL 6.5011; ref PPL (base) 6.494101.

| Run | Top-1 same % | Mean KLD | 99% KLD | PPL |
|---|---|---|---|---|
| UD-Q4_K_M | 91.304 | 0.051678 | 0.630343 | 6.502975 |
| UD-Q4_K_XL | 91.255 | 0.049232 | 0.530609 | 6.493365 |
| UD-Q4_K_XL + Q5_1 n-gram table (`--ple`) | 91.431 | 0.047894 | 0.506925 | 6.508019 |
| **UD-Q5_K_XL** | 92.216 | 0.038098 | 0.438638 | 6.491162 |
| UD-Q6_K_XL | 92.608 | 0.034035 | 0.366818 | 6.509352 |

Hermes agent logs (one fixture repeated to fill the chunks; compare inside this table only). Q8 PPL 2.0517; ref PPL (base) 2.051696.

| Run | Top-1 same % | Mean KLD | 99% KLD | PPL |
|---|---|---|---|---|
| UD-Q4_K_M | 92.539 | 0.002575 | 0.047632 | 2.05128 |
| UD-Q4_K_XL | 86.549 | 0.003065 | 0.04123 | 2.052119 |
| UD-Q4_K_XL + Q5_1 table | 86.549 | 0.003231 | 0.04552 | 2.052516 |
| UD-Q5_K_XL | 92.686 | 0.002342 | 0.03736 | 2.0511 |
| UD-Q6_K_XL | 92.804 | 0.002187 | 0.0333 | 2.05074 |

### Qwen4-35B-A3B, reference BF16 (Unsloth, published)

Published at unsloth.ai/docs/models/qwen4 (11 eval sets); values copied from RTX 8000 LLM benchmarks ("Qwen4 quality" section), not re-fetched.

| Quant | Top-1 vs BF16 % | Mean KLD |
|---|---|---|
| UD-Q4_K_M | 93.20 | 0.0387 |
| UD-Q4_K_XL | 93.20 | 0.0375 |
| UD-Q5_K_XL | 94.20 | 0.0278 |
| UD-Q6_K_XL | 94.52 | 0.0247 |
| UD-Q8_K_XL | 95.49 | 0.0171 |

### Inkling-2-Mini, reference UD-Q8_K_XL (the original checkpoint)

wikitext-2, 40 x 512 tokens. Reference PPL 6.7404 (INK/s2-kld/ppl-UD-Q8_K_XL.txt). Source: INK/s2-kld/kld-UD-Q4_K_M.txt, kld-NVFP4.txt.

| Quant | Mean KLD | 99% KLD | Top-1 same % | PPL(Q) / PPL(base) |
|---|---|---|---|---|
| UD-Q4_K_M | 0.003633 | 0.039137 | 97.255 | 1.003151 |
| NVFP4 | 0.003537 | 0.035311 | 97.441 | 1.000422 |

### Qwen3.8-27B and B70

Qwen3.8 Q6/Q5 KLD / PPL: not measured. B70 GPTQ-INT4: correctness gate only, 32/34 (see Arc B70); that is a breakage check, not a KLD.

## Arc B70

### gpubench: Qwen3.8-27B GPTQ-INT4 + MTP 3

Stack: vLLM 0.27.2rc1.dev77 (XPU), GPTQ-INT4 sym G128, fp8 KV, MTP 3, `max-model-len 131072`, `gpu-memory-utilization 0.88`, prefix cache on; Arc Pro B70 32 GB; i7-12700F. Harness: gpubench suite 1.0.0, thinking off, 3 reps (5 for short prompts), client-side. Source for all rows below: `GPB/arc-b70-32g-vllm-gptq4/20261113T050918Z-c6a0b5/REPORT.md` (L1-L11); raw rows in `raw/L*.jsonl`.

Cold prefill (L1):

| Prompt | Prompt tokens | TTFT s | Prefill tok/s |
|---|---|---|---|
| 1K | 1,005 | 0.576 | 1,744.8 |
| 2K | 1,965 | 1.142 | 1,720.7 |
| 4K | 3,949 | 2.296 | 1,719.9 |
| 8K | 7,981 | 4.716 | 1,692.3 |
| 16K | 15,982 | 10.161 | 1,572.9 |
| 32K | 31,982 | 23.266 | 1,374.6 |
| 64K | 63,982 | 58.577 | 1,092.3 |
| 96K | 95,982 | 106.25 | 903.4 |
| 120K | 119,983 | 163.34 | 734.6 |

Decode by depth, output length and content (L2):

| Cell | Decode tok/s | min-max | J per output token |
|---|---|---|---|
| depth 1K, out 1,024, prose | 61.74 | 61.08-65.98 | 3.618 |
| depth 8K, out 1,024, prose | 59.50 | 57.73-63.52 | 3.796 |
| depth 32K, out 1,024, prose | 53.34 | 51.39-55.68 | 4.307 |
| depth 64K, out 1,024, prose | 48.54 | 48.29-51.39 | 4.703 |
| depth 120K, out 1,024, prose | 40.39 | 39.62-45.16 | 5.634 |
| depth 8K, out 256, prose | 57.01 | 55.01-61.48 | 4.002 |
| depth 8K, out 4,096, prose | 66.66 | 62.55-67.91 | 3.447 |
| depth 8K, out 1,024, code | 80.82 | 78.07-81.91 | 2.800 |
| depth 8K, out 1,024, JSON | 77.13 | 73.31-84.64 | 2.963 |

Warm cache TTFT (L3) and context ceiling (L7):

| Depth | Cold TTFT s | Follow-up turn (100 tok) TTFT s | Follow-up (2K) TTFT s | Mid-prompt edit TTFT s |
|---|---|---|---|---|
| 8K | 4.734 | 2.128 | 2.408 | 4.789 |
| 32K | 23.287 | 3.198 | 3.512 | 18.595 |
| 64K | 58.586 | 4.665 | 5.032 | 42.291 |
| 120K | 163.368 | 7.221 | 7.670 | 164.082 |

L7: a 130,003-token prompt (declared ctx - 1.1K) answers: TTFT 184.44 s, decode 37.96 tok/s. A prompt at declared ctx + 2K (133K) is rejected with HTTP 400 in 0.167 s.

Concurrency (L6, 512 output tokens per stream, every stream a different cold prompt):

| Streams x prompt | Wall s | Total out tok/s | Per-stream decode tok/s | TTFT median / max s |
|---|---|---|---|---|
| 1 x 4K | 11.5 | 44.5 | 55.6 | 2.309 / 2.309 |
| 2 x 4K | 14.4 | 71.1 | 55.5 | 4.819 / 5.056 |
| 4 x 4K | 20.5 | 100.1 | 46.5 | 9.310 / 9.345 |
| 8 x 4K | 40.2 | 101.9 | 28.2 | 14.265 / 31.866 |
| 1 x 32K | 33.8 | 15.2 | 49.2 | 23.373 / 23.376 |
| 2 x 32K | 59.1 | 17.3 | 33.2 | 40.411 / 47.328 |
| 4 x 32K | 121.9 | 16.5 | 18.7 | 64.701 / 112.918 |
| 8 x 32K | 266.2 | 15.4 | 12.5 | 143.503 / 255.398 |

Sustained 30 min (L8, 1,024-token generations at 8K depth): decode 58.64 / 58.44 / 59.78 / 58.62 / 58.93 / 58.51 tok/s per 5-minute bucket; drift first to last -0.2%; 230 W.

Agent-shaped 20-turn session (L4, 24K to 64K tokens): thinking off 126.2 s total, later-turn TTFT median 5.026 s; thinking medium 224.4 s total.

Load, VRAM, power, correctness:

| Item | Value | Where |
|---|---|---|
| Load, stop -> start_to_ready | 187.1 s (rep 1), 185.2 s (rep 2); first token 188.7 / 186.8 s | L9 |
| VRAM peak, LLM workloads L0-L11 | 32,610 MiB (computed: max `vram_resident` in `telemetry.jsonl` up to the end of the last L-workload, 34,193,539,072 B / 1,048,576; the counter is the xe driver's, not `nvidia-smi`). REPORT.md prints 31.85 GiB (L1-L8, L11) and 31.74 GiB (L0, L9, L10) | GPB/.../telemetry.jsonl, REPORT.md |
| Power, loaded | 229.8-229.9 W average (L1, L2, L6, L8); 2.8-5.6 J per output token across the L2 cells | L1, L2, L6, L8 |
| Power, idle with model loaded | 47 W (180 s window) | L10 |
| Temperature peak | 77 C package, 84 C VRAM | L1, L2 |
| Correctness gate (breakage check, thinking off) | 32/34 (94.1%): arithmetic 9/10, text 5/6, code 6/6, json 6/6, needles 8K/64K/120K 2/2 each | L11 |

Correction to older notes: the 2026-11-14 summary quoted "load 187-189 s"; the REPORT says `start_to_ready` is 185.2-187.1 s and `start_to_first_token` 186.8-188.7 s.

### MBD rows (2026-07 run, llama.cpp SYCL on the B70, i5-12400 host)

Source: `MBD/run-20260715-1548-smoke-minicpm/rankings.json`, `MBD/REPORT.md`, `MBD/REPORT_SPEED.md`, `MBD/REPORT_INTEL.md`, `MBD/run-20260715-1548-smoke-minicpm/agent-bench/*.json` (summary.passed, n_errors, mean_wall_s). All 27 llama-bench files of this run report cpu `12th Gen Intel Core i5-12400`, GPU Arc Pro B70, llama.cpp build 9872 SYCL: these were measured on the previous host, not on the current i7-12700F box.

Scoring caveat: this run is PROVISIONAL (banner in REPORT.md): the "thinking on" variants of Qwen3.6-27B, Gemma-4-31B, Qwopus3.6-35B-A3B-Coder and Qwopus3.6-27B-Coder mix thinking states inside one score. Intel/speed ranks follow the post-2026-07-16 scoring (the pre-07-16 ranking was invalid) and the 2026-07-18 time-to-answer speed basis. Gemma-4-31B is the only variant ranked; every other model is `excluded` in models.list and unranked. tau2-airline = score as a fraction of 10 tasks; "completed" = tasks that finished; the report's thinking-on values are sometimes turn counts, so only the labelled task score is shown. Decode = uniform-v1 (fixed prompt, 256 tokens, median of 3), diagnostic only.

| Model (variant) | Decode tok/s (uniform-v1) | agent-main (passed/33, s/task) | agent-hard (passed/14, s/task) | tau2-airline score (completed/10) | Answer s/task | Intel |
|---|---|---|---|---|---|---|
| Gemma-4-31B UD-Q6_K_XL, thinking off | 15.47 | 32/33 at 29.6 | 14/14 at 38.7 | 0.7 (10/10) | 32.3 | 88.3 |
| Gemma-4-31B UD-Q6_K_XL, thinking on (mixed) | 15.44 | 30/33 at 83.2 | 13/14 at 87.4 | 0.5 (6/10, timeout) | 84.5 | 80.6 |
| Qwen3.6-27B-Q5-MTP, thinking off | 27.67 | 33/33 at 12.8 | 14/14 at 17.9 | 0.8 (10/10) | 14.3 | 92.2 |
| Qwen3.6-27B-Q5-MTP, thinking on (mixed) | 29.26 | 32/33 at 21.3 | 14/14 at 31.5 | 0.9 (10/10) | 24.3 | 96.1 |
| Ornith-1.0-35B-Q5, thinking off | 75.38 | 33/33 at 6.4 | 14/14 at 8.3 | 0.8 (10/10) | 7.0 | 92.2 |
| Ornith-1.0-35B-Q5, thinking on | 75.41 | 33/33 at 10.0 | 14/14 at 14.3 | 0.2 (2/10) | 11.3 | 68.9 |
| Qwopus3.6-35B-A3B-Coder, thinking off | 63.33 | 33/33 at 7.3 | 14/14 at 11.5 | 0.6 (10/10) | 8.6 | 84.4 |
| Qwopus3.6-35B-A3B-Coder, thinking on (mixed) | 66.49 | 33/33 at 11.6 | 14/14 at 18.2 | 0.6 (7/10) | 13.6 | 84.4 |
| Qwopus3.6-27B-Coder, thinking off | 28.27 | 33/33 at 14.6 | 14/14 at 17.7 | 0.7 (10/10) | 15.5 | 88.3 |
| Qwopus3.6-27B-Coder, thinking on (mixed) | 30.85 | 33/33 at 16.2 | 14/14 at 23.0 | 0.9 (10/10) | 18.2 | 96.1 |
| Qwopus3.6-27B-v2, thinking off | 30.02 | 33/33 at 13.5 | 14/14 at 17.1 | 0.7 (10/10) | 14.6 | 88.3 |
| Qwopus3.6-27B-v2, thinking on | 31.41 | 32/33 at 20.7 | 14/14 at 27.0 | 0.9 (10/10) | 22.6 | 95.6 |
| Qwythos-9B, thinking off | 68.30 | 33/33 at 7.5 | 14/14 at 6.5 | 0.7 (10/10) | 7.2 | 88.3 |
| Qwythos-9B, thinking on | 64.66 | 32/33 at 12.0 | 13/14 at 15.0 | 0.9 (10/10) | 12.9 | 92.9 |

Gemma-4-31B UD-Q6_K_XL (measured on an i5-12400 host):

| Metric | Value | Source |
|---|---|---|
| llama-bench pp512 / pp4096 / tg128 | 577.9 / 441.7 / 16.48 tok/s (build 9872 SYCL, f16 KV, `-ub 512`) | MBD/run-20260715-1548-smoke-minicpm/speed/gemma4-31b-q6-thinkoff-llama-bench.json |
| Uniform decode off / on | 15.47 / 15.44 tok/s | MBD/REPORT.md |
| Answer time off / on | 32.3 / 84.5 s/task (2.6x) | MBD/REPORT_SPEED.md |
| VRAM, shipping config on the other PC | 29.26 GiB reported at `-c 40960`, `-fa`, q8_0 KV (computed: 29,962 MiB, +/-5 from GiB rounding); a different harness and KV type from every other row | a private project note (Quant ceiling section) |

Other B70 rows (different harnesses, each its own protocol):

| Model | Decode tok/s | Prefill tok/s | Notes | Source |
|---|---|---|---|---|
| Ornith-1.0-35B Q4_K_M (non-MTP), 262K ctx, q8 KV, SYCL | 74.4 short (3 x 256 tokens); 15.4 at 72,927-token depth | 519.1 at 72,927 tokens | probes 2026-07-08 | QAB/ornith_perf.json |
| Ornith Q4_K_M + grafted MTP head, n-max 1 / 2 / 3 | 62.6 / 69.4 / 67.9 vs 75.6 non-MTP | not measured | rejected: about 8% slower at its best despite 92-97% acceptance | QAB/ornith_mtp_NEGATIVE.md |
| Muse-Glimmer-30B UD-Q4_K_XL, llama.cpp b10355 SYCL, f16 KV, `-c 131072` | 27.16 | 1,209.9 at 19.7K tokens | median of 3, `coding_speedtest.py` + `prefill_probe.py`; kquant-17gb 26.64 / 1,203.9; kquant-dynamic 23.28 / 1,192.1 | MBD/quick-speedtest/WINNERS-glimmer-quant-20260811.md |

## Not measured

- Qwen3.8 Q6 and Q5 (RTX): KLD / PPL, agent-main, agent-hard, decode with speculation off at depth.
- Qwen3.8 GPTQ-INT4 (B70): decode with MTP off, agent-main / agent-hard, KLD, a passing Hermes bench run, effort of the bench run, anything past 131,072 tokens.
- Qwen4 UD-Q5_K_XL (production): decode and prefill at 128K and 255K (only Q6 was run), needle recall beyond 256K (one 302,882-token request with an image passed on 2026-12-04), agent bench at effort low (it ran at the server default, high).
- Qwen4: cache probe at the compaction point (`cacheprobe.py`; `--cache-ram 8192` rests on arithmetic), prefill cost of `-ub 2048`, tau2-airline, an 8-task concurrency run, power draw.
- Inkling: tau2-airline, Hermes bench at effort low, power draw, mainline load time.
- All RTX models: tau2-airline.
- Same model on both cards: none (Qwen3.8 runs as GPTQ-INT4 on vLLM XPU on the B70 and as GGUF on the RTX).
- Qwen4 Q4_K_M / Q4_K_XL: Hermes bench with production speculation, depth sweeps.
- Gemma-4-31B on the current i7-12700F box; MBD rows on the current box.
- Unsloth BF16 KLD values: copied from a private note, not re-fetched from unsloth.ai.
- Raw file for the Inkling recall test at 128K and 220K (my notes say it passed).

## Lessons for the next model

1. Write the decision rules (quant, speculation, KV, context, effort) and the user's limits before the A/B runs. Current limits: decode >= 60 tok/s at normal context; KV type by speed only; quant floor Q4_K_M.
2. End-to-end benches saturate (every Qwen4 quant scored 100; agent bench 47/47). Pick the quant on quality per VRAM: our KLD / top-1 on Hermes agent logs plus the publisher's top-1 vs BF16.
3. Size the context from real loads with the production flags. The MTP draft context costs about as much as the KV cache (Qwen4: 5,538 MiB at 262K vs 6,144 MiB KV). llama.cpp b12973 prints no buffer sizes; use `tune/vram_ablate.py`.
4. Rank speculation by geo-mean decode tok/s, never by acceptance rate. n-gram triples code-rewrite speed. Shallow MTP (2) beat deeper drafts on the 3B-active MoE; Qwen3.8-27B dense wanted MTP 5.
5. q8_0 KV was slower than f16 on Turing for every model: Qwen3.8 Q6 -8..-34%, Inkling -5..-10%, Qwen4 -11% at 32K and -27% at 128K. Use f16 unless it does not fit.
6. Compare reasoning efforts on the Hermes bench (wall time at score 100). Effort high once thought 12K tokens on one turn.
7. A new architecture may need a fork: mainline llama.cpp needed a 102 GB compute buffer for Inkling at 262K. Test the full window first.
8. BF16 runs as F32 on Turing. Prefer an F16 mmproj; BF16-heavy quants decode slower.
9. Thinking eats short outputs: depth and needle tests need >= 2,048 decode tokens. Answer checks must accept markdown (`**14:20**`).
10. Harness hygiene: kill the whole process group on timeout (an orphan hit the next model); pin the agent-bench Hermes snapshot; re-run reps a Hermes cron request overlapped.
11. Under a time cap, use fast mode (`screen.skip`, `spec.only`, `kvdepth.min_decode`, `bench.lead_only`) and `rtx run` for follow-ups.
12. A promotion touches more than Hermes. Units and tools that stop or restore the LLM (the image/video services) must read the registry; `test_unit_invariants.py` now checks them.
13. Write recipes from the live config (the printed server command, the unit file, the sha256 record). Keep Step 0 self-contained.
14. Check for an unattended NVIDIA user-space upgrade before a long GPU run: new containers fail until a reboot.
15. A large n-gram/PLE table belongs in system RAM (lazy mmap). An IQ4_NL table cannot run on CUDA `get_rows` (rows of 128).
16. Record the sha256 of every file you keep. Qwen3.8's MTP head was missing from the local checksum record.

Links:
- Qwen4-35B-A3B evaluation 2026-12-04 (decisions, gotchas, follow-ups)
- Skill `model-onboard` (end-to-end onboarding)
- Runbook `infra/llm/README.md` § Onboard
- RTX 8000 LLM benchmarks, RTX 8000 - Qwen4-35B-A3B llama.cpp, RTX 8000 - Inkling-2-Mini llama.cpp, RTX 8000 - Qwen3.8-27B Q6 llama.cpp, Model Benchmark Index

## Sources

| Id | Directory (local, not published) | Content |
|---|---|---|
| Q4D | `R/20261204T163312Z-onboard-qwen4/` | Qwen4 onboarding: REPORT.md, state.json, s1-screen-*, s2-kld, s3-spec-*, s3c, s3d, s4b-*, s5-*, s5c-*, s5d-fit-*, s5e-vram-*, s5f-fit-*, s6c/s6d, s7-intel, s7d-agent |
| Qwen4 bench | `R/20261204T155117Z-bench-rtx-qwen4`, `...T173705Z-...`, `...T183703Z-...`, `...T184355Z-...-effort-low`, `...T200517Z-...-effort-low` | Hermes log bench raw.jsonl + SUMMARY.md |
| INK | `R/20261126T0230Z-overnight-inkling/` | Inkling S1-S5, KLD, job.log |
| Inkling bench | `R/20261126T064833Z-...`, `...065114Z-...`, `...065405Z-...`, `20261204T173847Z-bench-rtx-inkling`, `20261204T184637Z-bench-rtx-inkling` | Hermes log bench |
| Qwen3.8 RTX | `R/20261114T073621Z-tune-q6`, `...T111500Z-tune-q5`, `...T144101Z-bench-rtx-q6`, `...T145159Z-bench-rtx-q5`, `...T162748Z-kv-q6`, `COMPARISON.md`, `2026-11-14-NOTES.md`, `_superseded/` | tune, bench, KV, comparison |
| B70 bench | `R/20261114T060727Z-bench-arc-b70-vllm-gptq4` | Hermes bench on the B70 |
| GPB | `GPB/arc-b70-32g-vllm-gptq4/20261113T050918Z-c6a0b5/` | gpubench REPORT.md, raw/, telemetry.jsonl |
| MBD | `MBD/` | REPORT.md, REPORT_SPEED.md, REPORT_INTEL.md, run-20260715-1548-smoke-minicpm/{rankings.json,agent-bench,speed}, quick-speedtest/WINNERS-glimmer-quant-20260811.md |
| QAB | `QAB/` | ornith_perf.json, ornith_mtp_NEGATIVE.md |
| CB | `CB/quadro-rtx-8000/` | Qwen3.8 Q6 and Inkling recipes (effort defaults, depth figures) |
| Notes | RTX 8000 LLM benchmarks, Qwen4-35B-A3B evaluation 2026-12-04, Model Benchmark Index, and a private project note (private, not published) | Unsloth BF16 figures, decisions, Gemma VRAM |
