# Qwen3.8-27B GPTQ-INT4 + MTP3 on Intel Arc Pro B70 (vLLM XPU)

> **Retired from my machine on 2026-12-04.** Kept as a reference. That day the model files at their pinned revision, the five patch files at their pinned commit and the image digest were all still served with matching sha256. The card was not installed, so the recipe was not re-run.

Qwen3.8-27B as a 4-bit GPTQ checkpoint with its multi-token-prediction (MTP) head kept in BF16, served by a pinned vLLM XPU
container with MTP3 speculative decoding, fp8 KV cache and a 131,072-token context on one 32 GB card. Five patches from a
third-party cookbook are applied at container start. This was the daily-driver LLM setup on the author's B70.

Same model on the other card: [Qwen3.8-27B UD-Q6_K_XL + MTP on the Quadro RTX 8000](../../quadro-rtx-8000/qwen3.8-27b-q6-llamacpp/README.md) (a different quantisation and runtime; the numbers are not comparable).

| Result (2026-11-13, thinking off) | Value |
|---|---|
| Decode, prose at 1K / 8K / 32K / 64K / 120K context depth | 61.7 / 59.5 / 53.3 / 48.5 / 40.4 tok/s |
| Cold prefill, 8K / 32K / 120K prompt | 1692 / 1375 / 735 tok/s |
| Context | 131,072 tokens |
| Load time | 187-189 s |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Engine | `vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f` (vLLM 0.27.2rc1.dev77+gac7509e2b, vllm-xpu-kernels 0.1.12.3) | pinned; v0.32 was tried and abandoned on 2026-11-02 |
| Weights | GPTQ INT4, symmetric, group size 128, `desc_act=false`, MTP head kept BF16 (quantised with gptqmodel 7.3.2) | INT4 GPTQ is the fast XPU path (`XPUwNa16LinearKernel`, per the upstream B70 cookbook); the MTP head stays inside the same checkpoint |
| dtype | `--quantization gptq --dtype float16` | |
| Context | `--max-model-len 131072` | more than 131K is blocked by an MTP crash risk on this runtime |
| KV cache | `--kv-cache-dtype fp8` | fits 131K on 32 GB |
| Memory | `--gpu-memory-utilization 0.88` | 0.92 made preemption worse (3-5 per repetition vs 0) |
| Scheduler | `--max-num-seqs 64 --max-num-batched-tokens 8192` | taken from the upstream recipe |
| Prefix cache | on (vLLM default) + `--prefix-match-unit 32` | 6.5x faster warm TTFT; a match unit of 32 lets a hit land inside a 1600-token hybrid block (warm follow-up 2.0 s -> 0.8 s) |
| Speculation | `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` | MTP3 gives the same tok/s as MTP4 with 2.5x lower variance |
| Tool calls / reasoning | `--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3` | agent tool use; reasoning streams as `delta.reasoning` |
| Patches (run before `vllm serve`, all five, in this order) | `patch_mtp_nightly`, `patch_mtp_boundary`, `patch_gdn_mixed_split_v5`, `patch_draft_lmhead_int4`, `patch_draft_mtp_int4` | BF16 draft gate, exact-131K boundary fix, mixed speculative/non-speculative requests, draft-side INT4 speed overlay |
| Environment | `VLLM_TARGET_DEVICE=xpu ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZE_AFFINITY_MASK=0 B70_MTP_BF16_DRAFT=1 VLLM_XPU_ENABLE_XPU_GRAPH=1 PYTORCH_ALLOC_CONF=expandable_segments:True B70_DRAFT_LMHEAD_INT4=1 B70_DRAFT_MTP_INT4=1` | the patch switches, XPU graphs, one visible device |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB (Xe2), about 30.3 GiB usable; nothing else on the card while this runs |
| Host | Ubuntu 26.04, Linux 7.0.0-43-generic (in-tree `xe` driver), Docker 29, 32 GB RAM (see [hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md); install steps: [Docker and `/dev/dri` passthrough](../../hardware/arc-pro-b70.md#docker-and-devdri-passthrough), [usable VRAM and the spill hazard](../../hardware/arc-pro-b70.md#usable-vram-and-the-spill-hazard)) |
| GPU runtime | inside the container; nothing to install on the host |
| Disk | about 19 GiB for the weights, pinned vLLM XPU image 4.65 GB download, about 13.8 GB unpacked (measured 2026-12-03; `docker image ls` shows 18.4 GB disk usage because the containerd store keeps both copies) |
| Build time | none: the image is pulled, patches are applied at start |
| Load time | about 3 min (187-189 s measured) |

## Model

| Item | Value |
|---|---|
| Checkpoint | [`SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16`](https://huggingface.co/SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16), revision `9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e`, 16 files, about 18.2 GiB |
| Base model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |

## Step 0: download

[`fetch-model.sh`](fetch-model.sh) downloads the pinned revision and checks sha256 of the weights and tokenizer, then checks that
`quantize_config.json` keeps the MTP head out of quantisation.

```bash
./fetch-model.sh ./model
```

| File | Bytes | sha256 |
|---|---|---|
| `model-00001-of-00005.safetensors` | 3516828472 | `30c8e2b1c82cdcc840848b5c98bafe2f74269b1e6472a053ce7d7b2d002f39a7` |
| `model-00002-of-00005.safetensors` | 4278206560 | `ff66eaf6ecc6e4b214f281ac532dcfcb07c60d5a8c78cf145bc93c38c00c024e` |
| `model-00003-of-00005.safetensors` | 4258595144 | `15284cb88d52ea1648b4fcc68901286d7c4795388e05ae1e143c8026fcb0be44` |
| `model-00004-of-00005.safetensors` | 4284981464 | `878ae6ebc9553de5340df0d6097aa319f58650382c89e474b39d0c0a98e76932` |
| `model-00005-of-00005.safetensors` | 3220838576 | `2a6ebd04c77c2d5ce5952ca81a4197f1c34f712a00c293a25242ec27ac413729` |
| `tokenizer.json` | 19989325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |

`quantize_config.json` must show bits 4, sym true, group_size 128, desc_act false and `dynamic: {"-:.*mtp.*": {}}`.

## Step 1: build

There is nothing to compile. Pull the pinned image and download the five patches.

```bash
docker pull vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f
./fetch-patches.sh ./patches
```

The patches are third-party files. They are not copied into this repository; [`fetch-patches.sh`](fetch-patches.sh) downloads them from
the upstream repository at commit `1378950ac875ab6962addd1ddaf44550d34c3103` and checks these hashes:

| Patch | sha256 |
|---|---|
| `patch_mtp_nightly.py` | `4d7a02c4ea10ca7c00dc89ad927fa3dafa747dbf0553d2adf24e30a3c53e9c14` |
| `patch_mtp_boundary.py` | `41d2f74e5fef1f074b76b5a90dd1016de437228431802cfb1fa7bd7ce4cc9b50` |
| `patch_gdn_mixed_split_v5.py` | `8e4a3cbe5f424f308af74ff215d0fcb8d31f63ac3f07cf359ed2269956c3fc80` |
| `patch_draft_lmhead_int4.py` | `ffae41926d5f05f4f38bb985301b5e572092441d06d6063c8820a63a39b8cefc` |
| `patch_draft_mtp_int4.py` | `4df179c3e77fd7a248f9b9c0b60217c60caea14ebfd16b7860536fbff3b2a1e9` |

Check the image: inside it `vllm` must be `0.27.2rc1.dev77+gac7509e2b`, `vllm-xpu-kernels` must be `0.1.12.3`, and
`torch.xpu.get_device_name(0)` must print `Intel Arc Pro B70`.

```bash
docker run --rm --device /dev/dri --entrypoint python \
  vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f -c '
from importlib.metadata import version
import torch
assert version("vllm") == "0.27.2rc1.dev77+gac7509e2b"
assert version("vllm-xpu-kernels") == "0.1.12.3"
print(torch.xpu.get_device_name(0))'
```

## Step 2: run

```bash
MODEL_DIR=./model PATCH_DIR=./patches ./run.sh 131072
```

[`run.sh`](run.sh) is the full `docker run`. [`vllm-qwen38.service`](vllm-qwen38.service) is an example systemd user unit around it.

- The patches are chained with `&&` on purpose: a failed patch must stop the server instead of serving a half-patched build.
- The container publishes the port on `127.0.0.1` only. The server has no authentication. Never publish it wider.
- `--max-model-len` here and the client's context setting must be the same number.
- The original setup also ran an OpenTelemetry middleware (`--middleware ... --otlp-traces-endpoint ...`) for tracing. It is optional and left out.
- The original setup served three model names from one server: one label per client profile (thinking and no-thinking) plus the generic `local`. This recipe serves one name, `qwen3.8-27b`; thinking is a per-request setting (below).

## Step 3: use it

The server speaks the OpenAI chat-completions API at `http://127.0.0.1:8080/v1`. The served name here is `qwen3.8-27b`; my own setup served it under three names: a label for each of my agent's two profiles (thinking, no-thinking) and `local`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "List three uses of a hash map."}],
  "max_tokens": 512,
  "temperature": 0.7, "top_p": 0.8, "top_k": 20,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

| Client setting | Value | Why |
|---|---|---|
| Context length | 131072 (equal to `--max-model-len`) | clients that do not auto-detect context must be told |
| Output cap | 24576 tokens | the cap used for long thinking-on answers |
| Sampling, thinking on | temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0, repetition_penalty 1.0 | Qwen's thinking-mode preset |
| Sampling, thinking off | temperature 0.7, top_p 0.8, top_k 20 (the example above) | Qwen's instruct preset; the original setup also used presence_penalty 1.5 here |
| Thinking on | `chat_template_kwargs: {"enable_thinking": true, "preserve_thinking": true, "reasoning_effort": "medium"}` | the template defaults to `xhigh`, which was 3-5x slower with the same answers on the author's probes |
| Legal effort levels | `xhigh`, `medium`, `low` | `none` and `high` return HTTP 400 |
| Thinking off | `chat_template_kwargs: {"enable_thinking": false}` | about 8.5x faster for mechanical requests |
| Streaming reasoning | read `delta.reasoning` | not `reasoning_content` |

### If you use Hermes Agent

Add the server as a custom OpenAI-compatible provider: base URL `http://127.0.0.1:8080/v1`, model `qwen3.8-27b`, context length
131072, output cap 24576, the sampling values and `chat_template_kwargs` from the table above. Hermes sends a top-level
`reasoning_effort` that outranks `chat_template_kwargs`, so set the effort explicitly (`medium`) rather than leaving it unset.

## Expected results

Measured 2026-11-13 on the author's machine with the gpubench suite (client side, thinking off, warm medians as described in
[METHODOLOGY.md](../../METHODOLOGY.md)). Stack as in this recipe: vLLM 0.27.2rc1.dev77, GPTQ-INT4 G128, fp8 KV, MTP3, 131072 context,
prefix cache on, kernel 7.0.0-43.

| Measure | Value |
|---|---|
| Cold prefill, 1K / 8K / 32K / 64K / 120K prompt | 1745 / 1692 / 1375 / 1092 / 735 tok/s (TTFT 0.58 / 4.7 / 23.3 / 58.6 / 163 s) |
| Decode, prose at 1K / 8K / 32K / 64K / 120K depth | 61.7 / 59.5 / 53.3 / 48.5 / 40.4 tok/s |
| Decode, code / JSON at 8K | 80.8 / 77.1 tok/s |
| Warm follow-up TTFT at 8K / 32K / 64K / 120K | 2.1 / 3.2 / 4.7 / 7.2 s |
| Same prompt with one line inserted at 50% (mid-edit TTFT), 8K / 32K / 64K / 120K | 4.8 / 18.6 / 42.3 / 164 s |
| 30 min sustained at 8K | 58.4-59.8 tok/s, drift -0.2% |
| Concurrency, 4K prompts, 1 / 2 / 4 / 8 streams | 44.5 / 71 / 100 / 102 tok/s total |
| Concurrency, 32K prompts | 15-17 tok/s total at any stream count (prefill-bound) |
| 20-turn agent session (24K to 64K tokens) | first turn 16.5 s; later turns 5.0 s TTFT; 126 s total thinking off, 224 s at medium effort |
| Load time (start to first token) | 187-189 s |
| Power | 47 W idle with the model loaded; 230 W under load; 3.8 J per output token (8K prose) |
| Temperature under load | package 77 C, VRAM 84 C |
| VRAM | 31.74 GiB loaded |
| Correctness gate (34 short questions) | 32/34 |
| Over-limit prompt | HTTP 400 in 0.17 s |

- Prefix hits trail the end of the prompt by 1,600-3,200 tokens (hits come in 1,600-token blocks), so every warm turn re-prefills that tail: about a 2 s floor.
- Earlier campaign, 2026-08-19 (MTP4 plus the INT4 draft overlay, prefix cache off, upstream harness, 5 repetitions): 131K-token cold prompt decode 66.9 tok/s (min 59.1, max 72.7) with MTP acceptance 0.855; 512-token prompt, thinking on, 87.8 tok/s median. The production setting was MTP3 with prefix cache on, so these are not directly comparable to the table above.
- The gpubench "tokens per second" is measured at the client from streamed chunks; one chunk can hold several tokens under speculative decoding.

Not measured: quality benchmarks beyond the 34-question gate, other quantisations on this stack, context above 131K.

## Tried and rejected

| Tried | Result |
|---|---|
| `--gpu-memory-utilization 0.92` | more preemption, not less |
| MTP4 | same tok/s as MTP3, 2.5x higher variance |
| DFlash 2 speculation | loads, 0% acceptance |
| `--no-enable-prefix-caching` (the upstream cookbook's default) | 6.5x slower warm TTFT |
| An alternative prefix-matching setting (the flag name was not recorded) | warm follow-up 0.6 s, but cold prefill 5-9% slower, mid-prompt reuse lost, and two 48K prompts no longer fit in the cache together |
| Context above 131K | MTP crash risk on this runtime (compute runtime 26.27) |
| vLLM v0.32 image | abandoned 2026-11-02 |
| fp16 KV cache | bounded probe at 81,920 tokens failed in XPU cache-update warmup (`Unsupported data type of kv cache: float16`), 2026-08-20 |
| int8 per-token-head KV cache | failed cache reshape before serving at 131,072 with MTP4 and at 65,536 without MTP, 2026-08-20; no context limit was inferred |
| llama.cpp SYCL with a GGUF of this model (the earlier setup) | superseded by this stack on 2026-08-20; the 2026-08-19 probe measured thinking-on decode at 87.8 tok/s vs about 32 tok/s on llama.cpp (about 2.7x) |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `causal_conv1d does not support spec-decode and non-spec (prefill + decode) tokens in the same invocation` in the engine log, usually on the first streaming request with tool choice | `patch_gdn_mixed_split_v5.py` was not applied. All five patches are required. |
| oneCCL `ze_fd_manager` abort at start | `/dev/dri` must be bound as the whole directory (`-v /dev/dri:/dev/dri:ro`), not as a single render node |
| HTTP 400 on `reasoning_effort` `none` or `high` | only `xhigh`, `medium` and `low` are legal; use `enable_thinking: false` to turn thinking off |
| HTTP 400 for a prompt near 131,072 tokens | the server's context check (measured: HTTP 400 in 0.17 s); count tokens with the server's tokenizer, not by character ratio, when probing the limit |
| Slow answers with thinking on | the template default effort is `xhigh`; set `medium` |
| Memory pressure or preemption | do not raise `--gpu-memory-utilization` above 0.88; the card spills into host RAM instead of failing (see [hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md)) |
| Port still busy after a crash | a stale container: `docker rm -f vllm-qwen38` (`run.sh` does this at start) |
| Another GPU workload needs the card | stop this unit first; after it ends the server needs about 3 minutes to answer again |

## Sources and credits

| What | Link |
|---|---|
| Patches and the B70 vLLM method (credit: SergiioB) | [intel-arc-pro-b70-inference-cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook) at commit `1378950ac875ab6962addd1ddaf44550d34c3103`; its [Qwen3.8-27B recipe](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/1378950ac875ab6962addd1ddaf44550d34c3103/docs/qwen38-27/QWEN38-VLLM-XPU.md) is the base of this one (power-cap and mode-by-mode measurements are there) |
| Quantised checkpoint | [SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16](https://huggingface.co/SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16) |
| Base model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Engine | [vLLM](https://github.com/vllm-project/vllm) (XPU image `vllm/vllm-openai-xpu`) |

Own measurements: gpubench baseline 2026-11-13 and the 2026-08-19 A/B campaign, both run by the author.
