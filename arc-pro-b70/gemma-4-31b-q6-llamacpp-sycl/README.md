# Gemma-4-31B UD-Q6_K_XL on Intel Arc Pro B70 (llama.cpp SYCL)

Gemma-4-31B-it at the Unsloth dynamic Q6_K_XL quantisation (about 25.6 GiB of weights), served by `llama-server` built with the
SYCL backend, on one 32 GB card with a 40,960-token context. The recipe is tuned for sequential, single-user work: one slot, q8_0 KV
cache, a small host prompt cache. It is not the fastest model on this card; its value is quality at a size that still fits.

| Result | Value | Date |
|---|---|---|
| Decode, thinking off | 15.47 tok/s | 2026-07-15 (Intel i5-12400 host, see Requirements) |
| VRAM loaded at 40,960 context | 29.26 GiB (2.63 GiB free) | 2026-06-19 (AMD Ryzen 9 5900XT host, display on the same card) |
| Context | 40,960 tokens | |

Prefill speed, decode at depth, warm-cache TTFT, load time, concurrency and power were not measured for this model (see
[Expected results](#expected-results)).

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | llama.cpp commit `9b05354ec` (ggml 0.20.0) built with SYCL, icx 2026.1.0 (the host now holds 2026.1.1, untested with this recipe) | the build the recipe was written against |
| Weights | `gemma-4-31B-it-UD-Q6_K_XL.gguf`, 27,521,338,304 bytes | Q8_0 (about 32.6 GB) does not fit; Q6_K_XL is the largest quant tried that fits |
| GPU selection | `-ngl 99 -dev SYCL0 -sm none -mg 0` | all layers on the one card |
| Fit probe | `-fit off` | load-bearing: the newer default `-fit on` probe core-dumps (SIGABRT) on SYCL/Arc at model load |
| Slots | `--parallel 1` | the workload is sequential; the auto default (4 slots) multiplied host-side buffers and exhausted host RAM on a long run (2026-06-03) |
| Context | `-c 40960` | measured peak use was 28.5K tokens, so 40,960 leaves about 43% margin; loads fine at 40,960 and at 32,768 with 0 GPU resets |
| Attention / KV | `-fa on --cache-type-k q8_0 --cache-type-v q8_0` | halves the KV cache; this is what lets Q6_K_XL fit |
| Host prompt cache | `-cram 8192` (MiB) | 20,480 was wasted on a workload that reuses about 1.3K cached tokens; saved about 12 GB of host RAM |
| Context checkpoints | `--ctx-checkpoints 3` | keep it non-zero when present: at 0, prompt-cache reuse got 135x worse in the author's earlier llama.cpp tests (not re-measured on Gemma); absent = upstream default of 32, also fine |
| Output cap | `-n 4096` | default maximum tokens per request |
| Chat template | `--jinja` | use the model's own template |
| Sampling | `--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0` | Gemma's recommended defaults; clients that send only `temperature` inherit the rest |
| Bind | `--host 127.0.0.1 --port 8080` | no authentication; the original setup bound all interfaces (`0.0.0.0`), this recipe does not |
| Restart | `Restart=no`, `TimeoutStopSec=180` | a crash loop can wedge the GPU; a wedged Arc needs a reboot |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB (Xe2), about 30.3 GiB usable; nothing else on the card |
| Host (build and current setup) | Ubuntu 26.04, Linux 7.0.0-43-generic (in-tree `xe` driver); the host on the [hardware page](../../hardware/arc-pro-b70.md) |
| Host of the 2026-06-19 VRAM test | AMD Ryzen 9 5900XT PC, about 60 GiB usable RAM, 8 GiB swap, the desktop display on the same Arc card |
| Host of the 2026-07-15 decode run | Intel i5-12400 PC, 32 GB DDR4, display on its UHD 730 iGPU |
| Compute runtime | `intel-opencl-icd` and `libze-intel-gpu1` 26.22.38646.6 (from the Intel graphics PPA) |
| oneAPI | DPC++/C++ compiler 2026.1.0 (`icx`, `icpx`; the measured build used it, 2026.1.1 is installed now and untested), oneMKL 2026.1, oneDNN 2026.0, TBB 2023.1; installed under `/opt/intel/oneapi` (see [hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| Tools | git, cmake, a C++ toolchain, `huggingface-cli` |
| Disk | about 26 GiB for the GGUF, a few GB for the build |
| RAM | 32 GB on the current host; keep a host-RAM guard on the unit (see Troubleshooting) |
| Build time | not measured |
| First load after a build | 20+ minutes once (kernel JIT, CPU-bound), then normal |

## Model

| Item | Value |
|---|---|
| GGUF repository | [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF), revision `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` (the repository head on 2026-12-03) |
| File | `gemma-4-31B-it-UD-Q6_K_XL.gguf`, 27,521,338,304 bytes (25.63 GiB) |
| sha256 | `7f56eb37d53b0435ed154cbd647704b920488b38cd0684882766cf9a0cf0517f` (the LFS object id Hugging Face lists for that revision) |
| Base model | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) |

Caveat: the GGUF I measured is no longer on disk, so I could not compare its checksum with the one above. The checksum is the
upstream file at the pinned revision; the model file name and size match my notes (25.63 GiB).

## Step 0: download

```bash
./fetch-model.sh ./models
```

[`fetch-model.sh`](fetch-model.sh) downloads the one file at the pinned revision and verifies the sha256 above.

## Step 1: build

[`build-llamacpp-sycl.sh`](build-llamacpp-sycl.sh) clones llama.cpp, checks out `9b05354ec` and builds `llama-server` with SYCL.

```bash
./build-llamacpp-sycl.sh ./llama.cpp
```

| CMake option | Value | Note |
|---|---|---|
| `GGML_SYCL` | ON | a bare incremental `cmake --build` after a `git pull` silently reverts this to OFF, which gives a stale `libggml-sycl.so` and a failing `SYCL0` |
| `GGML_SYCL_TARGET` | INTEL | Intel GPU target |
| `GGML_SYCL_F16` | ON | measured 2026-07-12 on two other models: prompt processing +169% / +12%, server prefill +60% / +15%, decode unchanged (not measured on Gemma) |
| `GGML_SYCL_DNN`, `GGML_SYCL_GRAPH`, `GGML_SYCL_HOST_MEM_FALLBACK` | ON | on in the build that was measured; not A/B-tested individually |
| Compilers | `icx` / `icpx` | |
| RPATH | `$ORIGIN` plus the oneAPI library directories | `llama-server` then starts without `LD_LIBRARY_PATH`; the script checks this |

- Prerequisite: at `9b05354ec` the server embeds a web UI, and the build needs prebuilt assets in `llama.cpp/tools/ui/dist`. Without them the build stops at about 6%, or tries a Hugging Face bundle that may not exist for this commit. The measured build used assets built from the same tree: `cd llama.cpp/tools/ui && npm ci && npm run build` (Node.js required; at this commit `svelte.config.js` writes to `./dist` unless `LLAMA_UI_OUT_DIR` is set). Not yet tested from a fresh clone.
- The script sources oneAPI's `setvars.sh` before `set -u` on purpose: `setvars.sh` references unbound variables and exits the shell under `set -u`.
- The build that was measured carried one local change that is not in upstream llama.cpp: a prompt-cache slot-selection fix, included here as
  [`llamacpp-promptcache.patch`](llamacpp-promptcache.patch) against the pinned commit `9b05354ec`. It does not change decode speed. It matters
  when one server mixes short and long requests: the old test skipped the cache for 77% of slot selections, and in an agent workload on this
  card a returning 54,635-token conversation restored in 1.12 s instead of 50.96 s (measured in August 2026 with Qwen3.8, not with Gemma).
  The patch is MIT, derived from ggml-org/llama.cpp (MIT) at 9b05354ec.
  Optional: `git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout --detach 9b05354ec && git -C llama.cpp apply ../llamacpp-promptcache.patch`,
  then run the build script (it keeps the applied change). Check whether upstream has fixed this since.

## Step 2: run

```bash
LLAMA_DIR=./llama.cpp MODEL=./models/gemma-4-31B-it-UD-Q6_K_XL.gguf ./run.sh
```

[`run.sh`](run.sh) holds the full command. [`llama-gemma31.service`](llama-gemma31.service) is an example systemd user unit around it.
Start it by hand and watch the first load.

- First load after any rebuild can sit at 99% CPU for 20+ minutes while SYCL compiles GPU kernels. Do not restart during it: that throws the compile away.
- Check readiness with `curl -s http://127.0.0.1:8080/health`; it returns `{"status":"ok"}` when the model is loaded.
- Do not run another GPU workload while this runs; one model fills the card.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "max_tokens": 200
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible; with no `--alias`, the server reports the GGUF file name as the model id |
| Context | 40960 | equal to `-c` |
| Sampling | leave unset to inherit temperature 1.0, top_p 0.95, top_k 64, min_p 0 | the server defaults |
| Thinking | the request field that switches Gemma's thinking was not recorded in my notes | both states were benchmarked (see below), the toggle itself is not documented here |

## Expected results

| Measure | Value | Date and conditions |
|---|---|---|
| Decode, thinking off | 15.47 tok/s | 2026-07-15 on an Intel i5-12400 PC (32 GB DDR4, display on its iGPU), `uniform-v1` protocol of my own benchmark harness, 40,960 context |
| Decode, thinking on | 15.44 tok/s | same run and host |
| VRAM, loaded at `-c 40960`, `-fa` + q8_0 KV | 29.26 GiB, 2.63 GiB free, 0 GPU resets | 2026-06-19 load test on an AMD Ryzen 9 5900XT PC (about 60 GiB usable RAM, 8 GiB swap), desktop display on the same Arc card |
| Peak prompt use in the intended workload | 28.5K tokens | measured on the author's long-text workload |

Agent-suite scores from the same 2026-07-15 run, thinking off: 32 of 33 tasks passed on the 33-task agent suite, 14 of 14 on 14 hard
reasoning tasks, 7 of 10 on the airline domain of tau2-bench. The suites are my own harness and are not reproducible from this
repository, so treat them as indicative.

Not measured: prefill speed, decode at depth, warm-cache TTFT, load time, concurrency, power, and decode after the 2026-08-14
llama.cpp update to `9b05354ec`. Method: [METHODOLOGY.md](../../METHODOLOGY.md); the 15.47 tok/s run predates the gpubench
suite, and the llama.cpp build in place on that day is not recorded (the build before 2026-08-14 was `dd1ea5243`).

## Tried and rejected

| Tried | Result |
|---|---|
| Q8_0 (about 32.6 GB) | does not fit. In the 2026-06-19 test the card showed 31.89 GiB in total (29.26 GiB used by Q6_K_XL plus 2.63 GiB free); about 30.3 GiB is usable in practice |
| UD-Q4_K_XL (18.8 GB) at `-c 49152`, f16 KV | about 29 GB VRAM; superseded by Q6_K on 2026-06-19 |
| Q6_K (about 23.5 GB) at `-c 40960`, `-fa` + q8_0 KV | 27.1 GiB, 4.8 GiB free; superseded by UD-Q6_K_XL the same day |
| An earlier "Q6 does not fit" verdict | wrong: it assumed f16 KV and a large context |
| UD-Q5_K_XL | a runbook was written (`-c 32768`, supervised first load) but Q6 jumped over it; not tested |
| `-fit on` (the newer default) | SIGABRT at model load on SYCL/Arc, crash loop; use `-fit off` |
| `-c 65536` on the first rebuilt build (2026-05-30) | the SYCL buffer-clear job exceeded the `xe` GuC job timeout; GT reset storm, `UR_RESULT_ERROR_DEVICE_LOST`, never finished loading; a reboot was needed |
| Default parallel slots (auto = 4) with a 20 GB prompt cache and 6 context checkpoints | host RAM reached the unit's cap and the HTTP listener stalled (2026-06-03); fixed by `--parallel 1`, `-cram 8192`, `--ctx-checkpoints 3` |
| `-kvu --parallel 2` | tested on the Qwen3.8 llama.cpp setup on 2026-08-10, no restore benefit and prefill 957 -> 265 tok/s (-72%); not tested on Gemma |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `status=6/ABRT` crash loop, port never binds, backtrace through `common_fit_params` | the `-fit on` probe; keep `-fit off` |
| Load sits at 99% CPU, resident memory pinned, no progress lines | one-time SYCL kernel JIT after a rebuild; if `STAT=R` and swap is empty it is computing, not hung. Let it finish. |
| `SYCL0` not found, or the load runs on CPU | oneAPI `setvars.sh` was not sourced, or the wrong oneAPI path; or a stale `libggml-sycl.so` from a build whose `GGML_SYCL` fell back to OFF: rebuild with the script |
| Many `reset done` lines in the kernel log, `UR_RESULT_ERROR_DEVICE_LOST` | the GPU is wedged; stop the unit and reboot. Retrying does not clear it. Lower `-c` before the next load. |
| Unit killed with `Result: oom-kill` or `status=9/KILL`, host RAM near its cap | host RAM, not VRAM: prompt cache plus context checkpoints grew. Keep `-cram`, `--ctx-checkpoints` and `--parallel 1`, and set `MemoryHigh` / `MemoryMax` / `MemorySwapMax=0` below your RAM (the example unit shows where) |
| Build stops at about 6% | the web-UI assets in `tools/ui/dist` are missing; see the prerequisite in Step 1 (the build script now checks for them) |
| Warm prompt reuse looks wrong | verify with two identical requests of about 3K tokens and read the second one's `prompt_ms` and `cached_tokens`, not a cold/warm ratio |

## Sources and credits

| What | Link |
|---|---|
| Runtime | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; GitHub API, 2026-12-03), commit `9b05354ec`; its [SYCL backend docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) |
| Quantised weights | [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) (Unsloth dynamic quantisation) |
| Base model | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) (Google) |
| Intel oneAPI and compute runtime | [Intel oneAPI toolkits](https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html) |

Own measurements: the 2026-06-19 load tests and the 2026-07-15 benchmark run, both by the author.
