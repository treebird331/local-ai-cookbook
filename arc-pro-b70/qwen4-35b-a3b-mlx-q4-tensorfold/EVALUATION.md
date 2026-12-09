# Qwen4-35B-A3B on the Arc Pro B70: evaluation (2026-12-08/09)

Status: TensorFold + MTP + `XPU_CTRL_FAST=1` is the B70's default since 2026-12-09. Everything below was measured on one host (i7-12700F, 32 GB) on 2026-12-08/09, on the Intel Arc Pro B70, with TensorFold upstream main `8024fd45f8a7cc12c8b8690f97bc1d4162dcf966` ([README](README.md) for the recipe, [METHODOLOGY.md](../../METHODOLOGY.md) for what each metric means, [comparison with the other local models](../../comparisons/local-llm-comparison.md)).
The raw result folders are local and not published.

Outcome: **TensorFold, MLX 4-bit g32 + embedded MTP head, `XPU_CTRL_FAST=1`**, 262,144-token context, host prompt cache (`XPU_HOST_CACHE=1`, 6 GiB), PLE table warmed in host RAM (`XPU_FLASHNEXT_WARM=1`), private Intel runtime 26.40.

Common conditions unless a table says otherwise: one stream, `--context 262144`, client-side timing, production sampling (temp 1.0, top_p 0.95, top_k 20, min_p 0).

## Decisions

| Setting | Decision | Evidence | Decided by |
|---|---|---|---|
| Engine | TensorFold native XPU (upstream main pin) over qwengine-b70 | Hermes spends 69% of time in prefill: prefill geo 1,432.82 vs 1,125.27 tok/s, so the Hermes-weighted ratio vs the RTX 8000 is x0.84 vs x0.72 for qwengine's best arm, despite qwengine's higher short-context decode geo (159.79 vs 125.81) | me |
| Speculation | the checkpoint's embedded MTP head (drafts on, no `--drafter`) | decode geo 122.21 with MTP vs 94.93 plain before `XPU_CTRL_FAST`; DFlash2 is refused on XPU (see below) | measured |
| Control kernels | `XPU_CTRL_FAST=1` | decode at 238K 81.13 -> 100.8 tok/s, short decode geo 122.21 -> 125.81, prefill geo 1,425.07 -> 1,432.82, greedy output identical (sha `57c55741b6efeee2`), VRAM +0.02 GiB | me (2026-12-09) |
| Context | 262,144 | TensorFold's XPU cap; KV 25.4 KiB/token is preallocated at load (6.49 GiB at the cap) and VRAM is flat from load through a 238K prefill | upstream cap |
| Prompt cache | host RAM, 6 GiB (`XPU_HOST_CACHE=1`) | without it the cache reserves VRAM (default 2 GiB); a re-sent 28K prompt resumed in 1.9 s instead of 19.9 s | measured |
| PLE table | host RAM, warmed at load (`XPU_FLASHNEXT_WARM=1`) | 11.9 GiB; upstream warms only with at least 42 GiB free, and cold pages fault in from disk mid-decode (and would favour whichever A/B arm ran later) | measured |
| Intel runtime | private 26.40 next to the system 26.22 (system untouched) | matches the ocloc 26.40.40196 that compiled the kernels (PR receipts) | me |
| Effort | agent work `low`; server default `high` | the harness runs at effort low; a request that sends none gets `high` | me |

## Method

| Item | Value |
|---|---|
| Harness (all arms and the RTX baseline) | one client-side harness of my own (not published): starts each server variant the same way, sends the same requests, times them client-side |
| Decode | Hermes sampling (temp 1.0, top_p 0.95, top_k 20, min_p 0), effort `low`, 1,536 max tokens, median of 3 reps |
| Workloads | code, prose, json, depth32k; decode geo = geometric mean of the four |
| Prefill | cold 16K and 64K prompts, tok/s; prefill geo = geometric mean of the two |
| Depth | 238,354-token filler with a needle, thinking off: needle found or not, TTFT, prefill tok/s, peak VRAM, minimum MemAvailable |
| Deep decode | same document + "write a 400-word story"; decode tok/s at about 238K; no prefix-cache reuse happened (cached_tokens 0 for qwengine, 15 for the TensorFold arms) |
| Greedy exactness | 300-token greedy output of a code prompt; same sha = identical output |
| Hermes weighting | `s = 1 / (0.69 / p + 0.31 / d)`, p and d = prefill and decode geo ratios vs `RTX 8000 baseline` (95.68 / 1,973.67); 69% of Hermes time is prefill |
| VRAM | resident GiB after load (start rows), and peak through the depth prefill |

### Arms

| Arm | Meaning |
|---|---|
| `qw-*` | qwengine-b70 (github.com/CAMonett/qwengine-b70 @ `35d8aab`, SYCL engine), RadixArk/Qwen4-35B-A3B-NVFP4 @ `b5e5f103`, FP8 dense, k8v8 KV, ctx 262144, TP1, 19.07 GiB FP8 PLE table in host RAM |
| qw-auto | DFlash2 + lookup (drafter RadixArk/Qwen4-35B-A3B-Dflash2 @ `162f0a55c9d0`) |
| qw-dflash / qw-dflash-h2 | DFlash2, 1 hop / 2 hops |
| qw-lookup | lookup speculation |
| qw-mtp | checkpoint MTP head |
| qw-none | no speculation |
| qw-chunk8k | prefill chunk 8192, prefill measured only |
| qw-mtp-depth | qw-mtp re-started for the 262K depth run |
| `tf-*`, `prod-ctrlfast` | TensorFold main `8024fd45`, MLX 4-bit g32 + MTP (foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP @ `21257a0054f7`), ctx 262144 |
| tf-ctrlfast, tf-ctrlfast-dd, prod-ctrlfast | add env `XPU_CTRL_FAST=1`; `prod-ctrlfast` = the production server after enabling it |
| b70-mtp, b70-plain | 2026-12-08 bring-up, same build without CTRL_FAST (MTP / no drafts) |
| tf-mtp | sweep re-run of the 2026-12-08 config (depth + greedy only) |
| tf-ctrlfast-dd | tf-ctrlfast re-started for the 262K depth + deep decode run |
| RTX 8000 baseline | RTX 8000, llama.cpp b12973, UD-Q5_K_XL, n-gram + MTP, measured 2026-12-08 in the same harness |

## Short-context speed, every arm

Tok/s unless noted. Load s and VRAM come from the arm's start row (bring-up rows are 2026-12-08, not re-listed). VRAM = resident GiB after load.

| Arm | Engine | Quant | Spec | code | prose | json | depth32k | Decode geo | Prefill 16K | Prefill 64K | Prefill geo | Load s | VRAM GiB | Greedy sha (short) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b70-plain (2026-12-08) | TensorFold 8024fd45 | MLX 4-bit g32 | none (plain) | 96.8 | 97.0 | 96.8 | 89.4 | 94.93 | 1,473.6 | 1,388.0 | 1,430.16 | not measured | not measured | not measured |
| b70-mtp (2026-12-08) | TensorFold 8024fd45 | MLX 4-bit g32 | MTP head | 125.2 | 114.2 | 151.0 | 103.3 | 122.21 | 1,462.5 | 1,388.6 | 1,425.07 | not measured | not measured | 57c55741b6efeee2 |
| tf-ctrlfast | TensorFold 8024fd45 + XPU_CTRL_FAST=1 | MLX 4-bit g32 | MTP head | 127.7 | 116.5 | 153.7 | 109.4 | 125.77 | 1,470.8 | 1,394.0 | 1,431.89 | 30.1 | 29.08 | 57c55741b6efeee2 |
| prod-ctrlfast (production) | TensorFold 8024fd45 + XPU_CTRL_FAST=1 | MLX 4-bit g32 | MTP head | 127.7 | 116.6 | 153.8 | 109.4 | 125.81 | 1,472.3 | 1,394.4 | 1,432.82 | not measured | not measured | 57c55741b6efeee2 |
| qw-auto | qwengine-b70 35d8aab | NVFP4, FP8 dense | DFlash2 + lookup (auto) | 135.7 | 103.8 | 124.7 | 98.3 | 114.64 | 1,163.1 | 1,093.4 | 1,127.71 | 83.3 | 25.82 | 124a8cde8875440d |
| qw-dflash | qwengine-b70 35d8aab | NVFP4, FP8 dense | DFlash2, 1 hop | 136.0 | 99.3 | 210.5 | 97.3 | 128.97 | 1,159.7 | 1,091.9 | 1,125.29 | 246.2 | 25.82 | 124a8cde8875440d |
| qw-dflash-h2 | qwengine-b70 35d8aab | NVFP4, FP8 dense | DFlash2, 2 hops | 100.1 | 64.8 | 131.0 | 56.7 | 83.33 | 1,150.4 | 1,087.4 | 1,118.46 | 78.4 | 25.82 | 5655ac24de912931 |
| qw-lookup | qwengine-b70 35d8aab | NVFP4, FP8 dense | lookup | 128.3 | 124.3 | 139.6 | 117.6 | 127.18 | 1,167.2 | 1,096.3 | 1,131.19 | 77.4 | 25.25 | f259360d5777bf41 |
| qw-mtp | qwengine-b70 35d8aab | NVFP4, FP8 dense | checkpoint MTP head | 163.6 | 143.2 | 208.4 | 133.5 | 159.79 | 1,160.4 | 1,091.2 | 1,125.27 | 78.1 | 25.99 | db42742237ceac97 |
| qw-none | qwengine-b70 35d8aab | NVFP4, FP8 dense | none | 123.6 | 123.5 | 123.6 | 116.4 | 121.74 | 1,166.8 | 1,096.1 | 1,130.90 | 76.0 | 25.25 | c1ec2a5e8ec46968 |
| qw-chunk8k | qwengine-b70 35d8aab, prefill chunk 8192 | NVFP4, FP8 dense | default (auto); prefill-only run | not measured | not measured | not measured | not measured | not measured | 1,165.0 | 1,094.7 | 1,129.30 | 77.3 | 27.12 | 124a8cde8875440d |
| RTX 8000 baseline | llama.cpp b12973 (RTX 8000) | UD-Q5_K_XL | n-gram + MTP | 111.2 | 84.4 | 112.9 | 79.1 | 95.68 | 2,274.8 | 1,712.4 | 1,973.67 | not measured | not measured | not measured |

Load s: qw-dflash 246.2 s is the only outlier (cause not recorded); other qwengine arms 76.0-83.3 s, TensorFold 30.1 s. Cells "not measured": no start row for the b70-* rows (2026-12-08 values: load 30.1 s, 29.07 GiB) or for the production run (the unit was started by systemd, not the harness). The b70-mtp sha is the sweep's tf-mtp run of the same config. The sweep tf-ctrlfast run (decode geo 125.77, prefill geo 1,431.89) and prod-ctrlfast agree within 0.1%.

What the table shows:

- TensorFold MTP beats plain by 29% on decode geo-mean (122.21 vs 94.93) at the same prefill (1,425.07 vs 1,430.16).
- `XPU_CTRL_FAST=1` adds about 3% on short decode geo (122.21 -> 125.81) and the big win at depth (next section), with identical greedy output.
- qwengine's best decode (qw-mtp, 159.79 geo) comes with about 21% slower prefill than TensorFold (1,125.27 vs 1,432.82) on every arm (1,118.46-1,131.19), and a 19.07 GiB PLE table in host RAM against TensorFold's 11.9 GiB.
- DFlash2 with 2 hops loses outright (83.33 vs 128.97 for 1 hop); qwengine's default (auto: DFlash2 + lookup) is below both its lookup arm (127.18) and its MTP arm.
- Prefill chunk 8192 gains nothing (1,129.30 vs 1,127.71 for qw-auto).

## Depth (238,354-token prompt, ctx 262,144)

| Arm | Needle | TTFT s | Prefill tok/s | Peak VRAM GiB | Min MemAvailable GiB | Deep decode tok/s | Deep decode completion tokens |
|---|---|---|---|---|---|---|---|
| tf-mtp (sweep, no CTRL_FAST) | found | 199.157 | 1,196.7 | 29.07 | 19.57 | 81.13 | 577 |
| b70 depth 2026-12-08 (MTP, no CTRL_FAST) | found | 200.369 | 1,189.5 | 29.07 | 19.05 | not measured | not measured |
| tf-ctrlfast | found | 196.055 | 1,215.7 | 29.09 | 19.41 | not measured | not measured |
| tf-ctrlfast-dd | found | 195.941 | 1,216.4 | 29.09 | 19.65 | 100.8 | 555 |
| qw-auto | found | 269.832 | 883.3 | 25.89 | 24.78 | 74.68 | 498 |
| qw-mtp-depth | found | 270.601 | 880.8 | 26.13 | 25.51 | 85.0 | 514 |

Deep decode runs: TensorFold TTFT 199.8 s (tf-mtp) and 195.5 s (tf-ctrlfast-dd), qwengine 269.7 s (qw-auto) and 270.1 s (qw-mtp-depth); 238,355 prompt tokens each. Depth not measured for qw-dflash, qw-dflash-h2, qw-lookup, qw-none, qw-chunk8k.

- `XPU_CTRL_FAST=1` is worth +24% decode at 238K (81.13 -> 100.8 tok/s) and about +2% prefill there (1,196.7 -> 1,216.4 tok/s).
- VRAM is flat from load through the 238K prefill (29.07 -> 29.09 GiB): TensorFold preallocates the KV cache (25.4 KiB/token x 262,144 = 6.36 GiB, plus 0.13 GiB fixed DeltaNet state = 6.49 GiB), so the 29.09 GiB peak is the load figure, not a growth figure.
- MemAvailable stayed at or above 19.05 GiB in every TensorFold depth run (PLE warmed, prompt cache full).

## B70 vs RTX 8000

### Short context (decode geo + prefill geo, same harness)

Reference `RTX 8000 baseline`: decode geo 95.68, prefill geo 1,973.67.

| Arm | Decode ratio | Prefill ratio | Hermes-weighted (69% prefill / 31% decode time) |
|---|---|---|---|
| TensorFold + CTRL_FAST (prod-ctrlfast) | x1.315 | x0.726 | x0.843 |
| TensorFold MTP (2026-12-08) | x1.277 | x0.722 | x0.834 |
| TensorFold plain | x0.992 | x0.725 | x0.791 |
| qw-mtp | x1.670 | x0.570 | x0.716 |
| qw-lookup | x1.329 | x0.573 | x0.696 |
| qw-dflash | x1.348 | x0.570 | x0.694 |
| qw-auto | x1.198 | x0.571 | x0.682 |
| qw-none | x1.272 | x0.573 | x0.691 |
| qw-dflash-h2 | x0.871 | x0.567 | x0.636 |

### 262K context

RTX numbers are not re-measured in the sweep: from [Local LLM comparison](../../comparisons/local-llm-comparison.md) ("Decode and prefill by depth", "Cold prefill time of a 255K prompt"), Qwen4 UD-Q6_K_XL, n-gram + MTP 3. Qwen4 Q5 (the RTX production quant) is not measured at depth, so these ratios are approximate; the prompts also differ (RTX 255K, B70 238K).

| Arm | Prefill tok/s | Prefill vs RTX Q6 | Decode tok/s | Decode vs RTX Q6 | Weighted vs RTX Q6 |
|---|---|---|---|---|---|
| RTX 8000 Qwen4 UD-Q6_K_XL, n-gram + MTP 3 (255K) | 744.3 | x1.00 | 48.9 | x1.00 | x1.00 |
| B70 TensorFold + CTRL_FAST (tf-ctrlfast-dd, 238K) | 1,216.4 | x1.63 | 100.8 | x2.06 | x1.75 |
| B70 TensorFold MTP (tf-mtp, 238K) | 1,196.7 | x1.61 | 81.1 | x1.66 | x1.62 |
| B70 qwengine MTP (qw-mtp-depth, 238K) | 880.8 | x1.18 | 85.0 | x1.74 | x1.31 |

RTX Q6 at 128K: prefill 1,042.8 tok/s, decode 59.3 tok/s. B70 at 128K: not measured.

## Exactness (greedy, 300 tokens, same prompt)

| Arm | sha | Equals TensorFold? |
|---|---|---|
| tf-mtp, tf-ctrlfast, tf-ctrlfast-dd, prod-ctrlfast | 57c55741b6efeee2 | yes: identical with and without CTRL_FAST (and the 2026-12-08 smoke check: drafts == no drafts) |
| qw-auto, qw-dflash, qw-chunk8k | 124a8cde8875440d | no |
| qw-dflash-h2 | 5655ac24de912931 | no |
| qw-lookup | f259360d5777bf41 | no |
| qw-mtp | db42742237ceac97 | no |
| qw-mtp-depth (same spec as qw-mtp, new server start) | a2ed982768e7c41b | no; differs from qw-mtp too |
| qw-none | c1ec2a5e8ec46968 | no; differs from every spec mode |

TensorFold speculation is exact (same output as no drafts). qwengine output depends on speculation mode (not exact), and the same spec gave different shas across two server starts (qw-mtp vs qw-mtp-depth).

## Why TensorFold + XPU_CTRL_FAST won, and qwengine-b70 was not adopted

| Reason | TensorFold + CTRL_FAST | qwengine-b70 (best arm, MTP) |
|---|---|---|
| Hermes-weighted vs RTX 8000, short context | x0.843 | x0.716 |
| Prefill geo (16K/64K) | 1,432.82 tok/s | 1,125.27 tok/s (-21%) |
| At 238K: prefill / decode | 1,216.4 / 100.8 tok/s | 880.8 / 85.0 tok/s |
| Short decode geo | 125.81 tok/s | 159.79 tok/s (qwengine wins this one column) |
| Greedy exactness | identical across spec modes and with CTRL_FAST on/off | depends on spec mode; differed between two starts of the same spec |
| Model names | any name accepted | HTTP 404 for any name but its `--model-id` (`local`, `qwen4-b70`, the Nothink label all 404) |
| PLE table in host RAM | 11.9 GiB | 19.07 GiB |
| Load | 30.1 s | 76.0-83.3 s (246.2 s for qw-dflash) |
| VRAM at 262K | 29.09 GiB peak | 25.82-26.13 GiB (qwengine wins this one) |
| Vision | none on XPU | supported |

Hermes spends 69% of its time in prefill, so prefill is the column that decides agent wall time; that is why the fastest short-decode engine lost. No Hermes bench, agent-bench or KLD run was made on qwengine (the engine was not adopted), and quality was not compared: the two engines serve different quantisations (MLX 4-bit g32 vs NVFP4 + FP8 dense), and the sweep compared speed and exactness only.

## Why DFlash2 is not used

- On TensorFold upstream main, `--drafter` with the DFlash2 checkpoint (`RadixArk/Qwen4-35B-A3B-Dflash2` @ `162f0a55c9d0`) is refused: upstream refuses DFlash2 on a 4-bit target (commit `2763d041a`).
- On the pre-refusal build the open fails too: upstream has refused `--drafter` on XPU Flash Next since commit `e6ccc7285` (2026-12-06, "causal DFlash2 adapter outstanding" / "XPU Flash Next has no causal DFlash2 execution path"), and that refusal is in the pinned main (which contains the DFlash2 engine merge `4f660c380babd32316f859ad1a8f694f1b102ec7`).
- So the thread's 234 tok/s DFlash2 figure has no working XPU path upstream; reaching it needs an unmerged branch. The checkpoint's own MTP head is what runs here (+29% decode over plain before CTRL_FAST).
- qwengine does run DFlash2 on SYCL, and it did not win either: 1 hop 128.97 geo, 2 hops 83.33 geo (a loss), auto (DFlash2 + lookup) 114.64 geo — all below its own MTP arm (159.79), at the same slow prefill.

## Failed and excluded arms

| Arm | When | Result | Why / note |
|---|---|---|---|
| qw-auto, qw-dflash, qw-dflash-h2, qw-lookup, qw-mtp, qw-none, qw-chunk8k (first attempt) | 2026-12-09 08:28 | "unit exited during load", 3 s apart | journal: cannot bind 127.0.0.1:8080 (port not free); re-run 10:57-11:58, all passed |
| tf-mtp, tf-ctrlfast (second attempt) | 2026-12-09 12:01-12:02 | "unit exited during load" | journal: `tensorfold: cannot listen on 127.0.0.1:8080 (AddressInUse)`: TIME-WAIT sockets left by the stopped qwengine server (neither server sets SO_REUSEADDR). Fixed: the start path now waits for the TIME-WAIT to clear (62-63 s on the next starts); re-run as tf-ctrlfast-dd (12:16) passed |
| 2026-12-08 dflash2 (pre-refusal build) | 2026-12-08 23:31 | "unit exited during load" | upstream refuses `--drafter` on XPU Flash Next ("no causal DFlash2 execution path") |
| qw-chunk8k decode | 2026-12-09 | not measured | prefill-only arm; no gain (prefill geo 1,129.3 vs qw-auto 1,127.7) |
| Hermes bench / agent-bench on qwengine | | not measured | engine not adopted |

| Finding | Detail |
|---|---|
| Model names | HTTP 404 for any name except its `--model-id` on qwengine; TensorFold accepts any name |
| `tool_choice: required` | HTTP 400 on both engines (qwengine needs `libtfgrammar.so` next to the server; TensorFold XPU has no token grammar) |
| Host RAM | 19.07 GiB FP8 PLE table on qwengine (TensorFold: 11.9 GiB); MemAvailable stayed at or above 24.78 GiB at depth on qwengine |
| Vision | supported on qwengine (TensorFold XPU has none) |
| Prefill chunk 8192 | no gain |
| 2 hops DFlash2 | loses: decode geo 83.3 vs 129.0 for 1 hop |
| qw-auto (default spec) | decode geo 114.6, below qw-lookup 127.2 and qw-mtp 159.8 |

## Caveats

- Different quantisations: TensorFold MLX 4-bit g32 vs qwengine NVFP4 + FP8 dense; quality not compared here.
- qwengine arms ran one start each; spec arms differ in load state and run order (PLE page cache warm in all).
- Depth and deep-decode numbers are single runs.
- RTX 262K comparison uses Q6 depth numbers (Q5 unmeasured) and a 255K vs 238K prompt: approximate.
- Short-context RTX numbers are Q5 in the same harness: exact comparison.
- Weighted ratios assume 69% prefill / 31% decode time (Hermes mix); other mixes shift them.
- No Hermes bench, KLD or quality runs for these arms.

## Incidents during the work

| When | What | Consequence |
|---|---|---|
| 2026-12-09 08:48 | two qwengine servers started at once | 3 xe engine resets + global OOM |
| 2026-12-09 09:34 | reloading the 29 GiB model onto the reset GPU | box hard-hung (journal just stops, no panic) |
| since | `gpu-reset-check` = `ExecStartPre` of the B70 unit (also called by the start paths in my notes) | refuses to load while an xe Engine/GT reset or wedge is in this boot's kernel journal; a reset GPU needs a reboot |
| always | both servers fail to bind :8080 for about 60 s after the previous server stops (TIME-WAIT; neither sets SO_REUSEADDR) | the sweep waits it out (61.8-63.0 s on the affected starts) |

## Gate: bring-up smoke (2026-12-08)

| Check | Result |
|---|---|
| Model names, Hermes request body, multi-turn, reasoning, exactness (greedy drafts == no drafts), 32K needle | pass |
| Registry smoke against the production unit | 14/15 (the one miss reads a llama.cpp `timings` field this server does not return; the journal shows the reuse: a 28K prompt resumed at 26,576, TTFT 19.9 s -> 1.9 s) |
| Hermes end to end | terminal tool call + correct answer on the B70 row, 6 s |
| Reasoning efforts | `none`, `minimal` (= low), `low`, `medium` (= high), `high`, `xhigh`, `max` (= xhigh); effort also works inside `chat_template_kwargs` |
| `tool_choice: "required"` | HTTP 400 (no token grammar on the XPU engine); the agent path never sends it |

## Not done

- Decode or prefill at 128K on the B70 (the depth run is one 238,354-token prompt).
- Needle recall beyond 238,354 tokens, and at more depths.
- Hermes log bench and agent-bench on TensorFold (only the 6 s end-to-end tool call) and on qwengine (not adopted).
- KLD / top-1 quality for the MLX 4-bit g32 quant against a reference.
- Concurrency (one stream) and power draw.
- A fresh-clone re-run of the sanitised scripts in this folder (the numbers come from the same builds and flags on my machine).

## Sources

| What | Link |
|---|---|
| Runtime | [ashhart/TensorFold](https://github.com/ashhart/TensorFold), main `8024fd45f8a7cc12c8b8690f97bc1d4162dcf966` |
| Upstream B70 pull requests in that pin | [#6746](https://github.com/ashhart/TensorFold/pull/6746) (Qwen4 admit), [#6796](https://github.com/ashhart/TensorFold/pull/6796) (DFlash2 engine), [#6767](https://github.com/ashhart/TensorFold/pull/6767) (prompt cache) |
| Checkpoint | [foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP](https://huggingface.co/foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP) @ `21257a0054f7` |
| Compared, not adopted | [CAMonett/qwengine-b70](https://github.com/CAMonett/qwengine-b70) @ `35d8aab`, RadixArk/Qwen4-35B-A3B-NVFP4 @ `b5e5f103`, RadixArk/Qwen4-35B-A3B-Dflash2 @ `162f0a55c9d0` |
| Inspiration | the @tolewis thread on X that pointed to the TensorFold B70 pull requests and the checkpoint |
| RTX 8000 depth numbers | [Local LLM comparison](../../comparisons/local-llm-comparison.md) ("Decode and prefill by depth", "Cold prefill time of a 255K prompt": Qwen4 UD-Q6_K_XL, n-gram + MTP 3) |

Own measurements: the 2026-12-08 bring-up and the 2026-12-09 engine sweep, all by the author. Raw result directories are local and not published.
