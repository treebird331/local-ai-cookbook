# Qwen4-35B-A3B MLX 4-bit g32 + MTP on Intel Arc Pro B70 (TensorFold native)

Qwen4-35B-A3B (Qwen; a 35B mixture-of-experts model with about 3B active parameters, 1,048,576-token native context) at MLX affine 4-bit g32 (5.0 bpw) with the checkpoint's embedded MTP head,
served by TensorFold's native Level Zero (XPU) engine on one Arc Pro B70 32 GB, at the full 262,144-token context the XPU engine allows. No vision in this runtime. Status: the B70's default model since 2026-12-08; `XPU_CTRL_FAST=1` since 2026-12-09. Every number below was measured 2026-12-08/09.
The full A/B behind every setting is in [EVALUATION.md](EVALUATION.md); the model against every other local model I ran is in [../../comparisons/local-llm-comparison.md](../../comparisons/local-llm-comparison.md).

| Result (Arc Pro B70, 2026-12-09, one stream, see Expected results) | Value |
|---|---|
| Decode, geometric mean of four workloads, MTP + `XPU_CTRL_FAST=1` | 126 tok/s (125.81; plain 94.93 without drafts); code 127.7, prose 116.6, json 153.8, depth32k 109.4 |
| Prefill, geometric mean of cold 16K and 64K | 1,433 tok/s (16K 1,472, 64K 1,394) |
| At 238K context (238,354-token prompt) | 196 s to first token (1,216 tok/s prefill), 101 tok/s decode (100.8), needle found |
| Context | 262,144 tokens (TensorFold's XPU cap) |
| VRAM | 29.09 GiB peak at 238K, 29.08 GiB at load, of 30.3 GiB usable |

## At a glance

| Setting | Value | Why |
|---|---|---|
| Runtime | TensorFold upstream main `8024fd45f8a7cc12c8b8690f97bc1d4162dcf966`, native XPU engine, built with Zig 0.17.0 | merged upstream main only (it contains PR #6746 Qwen4 admit, #6796 DFlash2 engine, #6767 prompt cache); no fork, no unmerged BF16 PRs (#6772/#6773) |
| Kernels | ocloc `-device bmg` (`-Dxpu-device=bmg`), nGEN headers from oneDNN v3.14.2 | the combination in the upstream B70 PR receipts (PR #6796: "ocloc 26.40.40196 -device bmg") |
| Weights | `foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP` @ `21257a0054f7`, MLX affine 4-bit g32 (5.0 bpw); main shards 21.58 GiB on the card | the checkpoint from the thread that pointed to those PRs; it carries the MTP head |
| PLE n-gram table | 11.9 GiB, memory-mapped in host RAM, warmed at load (`XPU_FLASHNEXT_WARM=1`) | upstream warms it only with at least 42 GiB free; cold pages would otherwise fault in from disk mid-decode and skew any A/B by run order |
| Speculation | the checkpoint's embedded MTP head (drafts on, no `--drafter`) | decode geo-mean 122.21 (94.93 plain) before `XPU_CTRL_FAST`, 125.81 with it; DFlash2 is refused on XPU upstream (see Tried and rejected) |
| Control kernels | `XPU_CTRL_FAST=1` (profile `CTRL_FAST=1`) | radix top-512 QSA select past 512 blocks + router/MoE combine: decode at 238K 81.13 to 100.8 tok/s, short decode geo 122.21 to 125.81, prefill geo 1,425.07 to 1,432.82, greedy output identical (sha `57c55741b6efeee2`), VRAM +0.02 GiB |
| Context | `--context 262144 --parallel 1` | TensorFold's XPU cap; one stream gets the whole window, extra requests wait |
| KV cache | 25.4 KiB per token, preallocated at load: 25.4 KiB x 262,144 = 6.36 GiB plus 0.13 GiB fixed DeltaNet state = 6.49 GiB | only 10 of the 40 layers are attention layers (plus the MTP head's cache); VRAM is flat from load through a 238K prefill because the cache is reserved up front |
| Prompt cache | `XPU_HOST_CACHE=1`, `--prompt-cache-gib 6` host RAM | without it the cache reserves VRAM (default 2 GiB); a 236K snapshot is about 5.8 GiB, and a re-sent 28K prompt resumes in 1.9 s instead of 19.9 s |
| Intel runtime | private compute-runtime 26.40.40196.8 + IGC 2.42.6 unpacked under `$HOME/.local/opt` (`intel-runtime.env`); system runtime 26.22 untouched | matches the ocloc that compiled the kernels; unset it to fall back to the system runtime |
| Grammar library | xgrammar v0.2.8, `libtfgrammar.so` copied next to the XPU server | part of the upstream build (`tool_choice`, JSON schema); the XPU server still only accepts `tool_choice` `auto`/`none` (see Step 3) |
| Max tokens | `--max-tokens 24576` | the server default is 4096, too small for thinking plus a long answer |
| Sampling | server default `--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0` | the model card's thinking preset; a request overrides it |
| Reasoning | server default `high` when a request sends none | my agent sends `low` per request |
| Model name | `--name 'Qwen4 (B70 Qwen4-35B-A3B)'` plus `--alias local`, `--alias 'Nothink (local :8080, thinking off)'`, `--alias qwen4-b70` | what `/v1/models` lists; any name a client sends is accepted anyway, so rename the aliases to whatever yours expects |
| Bind | `--host 127.0.0.1 --port 8080` | loopback only, no authentication; use an SSH tunnel for remote access |

## Requirements

| Part | Value |
|---|---|
| Card | Intel Arc Pro B70 32 GB (Battlemage G31, Xe2): 30.3 GiB usable as `clinfo` reports it, not 32; nothing else on the card. Host setup and the spill-to-RAM hazard: [hardware/arc-pro-b70.md](../../hardware/arc-pro-b70.md). |
| Host | i7-12700F, 32 GB RAM, Ubuntu 26.04, kernel 7.0.0-43 with the in-tree `xe` driver bound to the card; headless |
| PCIe power | both power plugs fully seated; a loose plug hides the card entirely (no root port, no device at all) |
| Driver health | an `xe` GPU that logged an engine/GT reset or a wedge this boot must be rebooted before any model loads; loading onto it hard-hung the box on 2026-12-09. `gpu-reset-check` (the unit's `ExecStartPre`) refuses to start in that state |
| GPU runtime | private Intel 26.40.40196.8 + IGC 2.42.6 user-space unpacked under `$HOME/.local/opt/intel-cr-26.40.40196.8` (no sudo, no system install); the system 26.22 runtime stays untouched. Neither script downloads this stack: place the unpacked tree at that path |
| Disk | about 36 GB for the model files ([SHA256SUMS](SHA256SUMS)), plus the TensorFold, xgrammar and oneDNN sources and the build outputs under `$B70_DIR` (not measured separately) |
| RAM | 32 GB; the 11.9 GiB PLE table is read into the page cache at load and the prompt cache takes up to 6 GiB; MemAvailable stayed at or above 19 GiB through the 238K needle run |
| Build tools | git, curl, `jq`, `gh` (oneDNN release download), sha256sum; Zig 0.17.0 is fetched by `fetch-sources.sh` |
| Build time | about 255 s for the XPU server plus 16 s for the grammar library, host tests about 29 s (`./build.sh`, 2026-12-08) |
| Load time | 30.1 s from a warm page cache |
| Network | Hugging Face (model), GitHub (TensorFold, xgrammar, oneDNN), ziglang.org and mirrors (Zig) |

## Model

| Item | Value |
|---|---|
| Checkpoint repository | [`foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP), revision `21257a0054f7` |
| Base model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Architecture | 35B mixture of experts, about 3B active per token; 40 layers = 10 x (3 Gated DeltaNet + 1 sparse-attention layer), each followed by an MoE block: 30 DeltaNet layers (a fixed-size state) and 10 sparse-attention layers (16 query heads, 2 KV heads x 256 dims); 256 experts per MoE layer, 8 routed + 1 shared. Same base model as the RTX 8000 recipe. |
| Quantisation | MLX affine 4-bit, group size 32 (5.0 bpw); main shards 21.58 GiB on the card |
| PLE n-gram table | `model-ple-001` to `model-ple-004`, 11.9 GiB in host RAM (above) |
| MTP | the checkpoint's embedded multi-token-prediction head: no separate drafter file, no `--drafter` flag |
| Vision | none (TensorFold `--vision` is MLX/CUDA/HIP only; this checkpoint ships no projector) |
| Context | 1,048,576 native in the base model; 262,144 served here (the XPU cap) |

The repository also ships `patches/tensorfold-qwen4-35b-a3b-xpu.patch`; this recipe builds the pinned upstream main above and applies no local patch.

| File | sha256 |
|---|---|
| `.gitattributes` | `34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930` |
| `LICENSE` | `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` |
| `README.md` | `346940093360c460db91fef234e02c45cd2a6682e9c994517586a996a40f35ee` |
| `SHA256SUMS.txt` | `9c3005ee978ff2c8073f6a5066b7ad840b51fa2734dec4eff25d25641bf2ba2f` |
| `chat_template.jinja` | `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0` |
| `config.json` | `5e30015055e3e7c2ee168461886c5af59d2843093e1384490aae0d4c53b47eae` |
| `generation_config.json` | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |
| `merges.txt` | `c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd` |
| `model-main-001.safetensors` | `392e463ca97b16b80d3f864a7fe5bd37beeaa2ba8a4a5408b49a330daf0a47d4` |
| `model-main-002.safetensors` | `f91ae1be89c4b5babc28eb6e22f8f4c32c0f5a05ba2baa0a0d7cf136125a50bd` |
| `model-main-003.safetensors` | `67721fcf7c39f37333faaeec1d81dae6d1c0e6dc8d46d10da219049c3e9a15fb` |
| `model-main-004.safetensors` | `63422f4d295d23930bceb1b82c6f0704d11ea573edd1097dc50dc79de6434a60` |
| `model-main-005.safetensors` | `c9278dd15205b9afca0c6ec183deb4f963b74d1c51e4a74a902b6e6a3b14e0b6` |
| `model-main-006.safetensors` | `5befa77726c7a41c271ecfd4a4a1d12c7c76db603857d464a9dce34af5aff378` |
| `model-ple-001.safetensors` | `eb743807b1e77229aaeef90993af96dee0af07d27d2b9b7d1223a88ba103fc03` |
| `model-ple-002.safetensors` | `39d1fda44d35caa7637595ce4385e8ad4b77561056659915c7abf8ca219391df` |
| `model-ple-003.safetensors` | `1dfd91599b474d0ac700a238129f108c7f4ebf892a595822246376f5e8b56a38` |
| `model-ple-004.safetensors` | `0362a37900fc26a60efcf71cab7125d5f1aa163530f1faf9f2a9597782a8449a` |
| `model.safetensors.index.json` | `f4bdbb346798ac3354c83b199e1c8004326e51acdaee6fbcc6495b62932dca0e` |
| `patches/tensorfold-qwen4-35b-a3b-xpu.patch` | `a12699254749280de2a9e0c2adb2911dac0d1b0e89e4ba59c86579219dd9d305` |
| `tokenizer.json` | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |
| `tokenizer_config.json` | `316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9` |
| `vocab.json` | `af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42` |

Individual file sizes were not recorded in my checksum list; the main shard set is 21.58 GiB on the card and the PLE set is 11.9 GiB. The same hashes are in [SHA256SUMS](SHA256SUMS), which `fetch-models.sh` checks against.

## Step 0: download

Everything lives under one directory, `$B70_DIR` (default `$HOME/b70-tensorfold`): `src/` (TensorFold, xgrammar, nGEN headers), `models/`, `bin/` (the wrapper scripts), `profiles/`, `env/`, `logs/`, `vendor/` (downloads).

```bash
export B70_DIR="$HOME/b70-tensorfold"
mkdir -p "$B70_DIR/bin" "$B70_DIR/profiles" "$B70_DIR/env" "$B70_DIR/logs"
cp b70-serve gpu-reset-check ocloc "$B70_DIR/bin/"
cp qwen4-b70.env "$B70_DIR/profiles/"
cp intel-runtime.env "$B70_DIR/env/"
chmod +x "$B70_DIR/bin/b70-serve" "$B70_DIR/bin/gpu-reset-check" "$B70_DIR/bin/ocloc"
./fetch-models.sh    # hf download at the pinned revision into $B70_DIR/models/Qwen4-35B-A3B-MLX-Q4-G32-MTP, then sha256sum -c SHA256SUMS
./fetch-sources.sh   # Zig 0.17.0, TensorFold at the pin, xgrammar v0.2.8, oneDNN v3.14.2 nGEN headers
```

- [`fetch-models.sh`](fetch-models.sh) runs `hf download` at revision `21257a0054f7` (from `PATH`, or `$HOME/.local/bin/hf` if that is where yours is; override with `HF_BIN`), then verifies every file with `sha256sum -c` against the [SHA256SUMS](SHA256SUMS) file next to it. It asks for about 40 GiB free.
- [`fetch-sources.sh`](fetch-sources.sh) fetches the build inputs without sudo: Zig 0.17.0 into `$HOME/.local/opt` (the sha256 comes from ziglang.org's index even when a mirror serves the file), TensorFold checked out at the pin above, xgrammar at tag `v0.2.8`, and the nGEN headers out of the oneDNN `v3.14.2` release archive.
- The Intel 26.40 user-space stack is not downloaded by these scripts: the `ocloc` wrapper and `intel-runtime.env` expect the unpacked compute-runtime 26.40.40196.8 + IGC 2.42.6 tree at `$HOME/.local/opt/intel-cr-26.40.40196.8` (`INTEL_RUNTIME_DIR` overrides that path in both).

## Step 1: build

```bash
./build.sh              # XPU server + standalone Flash Next runner + grammar library, then the host test suites
./build.sh --no-tests   # skip the test suites
```

[`build.sh`](build.sh) is a sanitised copy of the build I run: paths go through `$B70_DIR` (default `$HOME/b70-tensorfold`), Zig through `$HOME/.local/opt/zig-0.17.0/zig` (`ZIG` overrides). It builds with `-Doptimize=ReleaseFast`, `-Dxpu-device=bmg`, `-Dngen-include=$B70_DIR/src/ngen` and `-Docloc=$B70_DIR/bin/ocloc`, logs the TensorFold commit, Zig version and ocloc version line, and copies `libtfgrammar.so` next to the XPU server binary, which looks for it there. The host suites are `test-flashnext-xpu-host`, `test-environment-host`, `test-gradient-serving` and `test-draft-xpu-host`. (`TF_DIR` builds another checkout instead of `$B70_DIR/src/TensorFold`; that is how the refused DFlash2 build in Tried and rejected was made.)

| Build item | Value |
|---|---|
| TensorFold | upstream main `8024fd45f8a7cc12c8b8690f97bc1d4162dcf966` |
| Zig | 0.17.0 |
| ocloc | 26.40.40196.8, `-device bmg` (the [`ocloc`](ocloc) wrapper in this folder, copied to `$B70_DIR/bin/ocloc`) |
| xgrammar | `v0.2.8` (grammar library only) |
| nGEN headers | oneDNN `v3.14.2` |
| Outputs | `zig-out/xpu/bin/tensorfold-native` (the server), `zig-out/xpu/bin/` Flash Next runner, `zig-out/xpu/lib/libtfgrammar.so` |
| Check | the script ends with the host test suites passing; it also writes sha256 of the server binary and grammar library to `$B70_DIR/logs/` |

- Not run from a fresh clone after sanitising: I built the same inputs on 2026-12-08 with the same flags; the copies here differ only in the `$B70_DIR`/`$HOME` paths and in comments.
- No card is needed for the build.

## Step 2: run

```bash
"$B70_DIR/bin/b70-serve" --print          # show the resolved command and environment, then exit
"$B70_DIR/bin/b70-serve" qwen4-b70 -c 262144
```

[`b70-serve`](b70-serve) reads the [`qwen4-b70.env`](qwen4-b70.env) profile, applies any `B70_<KEY>` environment overrides (bring-up A/B; precedence: profile, then `-c`, then `B70_*`), sources the private Intel runtime, and execs the server. `--print` resolves to:

```
XPU_HOST_CACHE=1 XPU_FLASHNEXT_WARM=1 XPU_CTRL_FAST=1 ZE_ENABLE_ALT_DRIVERS=$HOME/.local/opt/intel-cr-26.40.40196.8/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1
tensorfold-native serve $B70_DIR/models/Qwen4-35B-A3B-MLX-Q4-G32-MTP --host 127.0.0.1 --port 8080 --name 'Qwen4 (B70 Qwen4-35B-A3B)' --context 262144 --parallel 1 --prompt-cache-gib 6 --max-tokens 24576 --alias local --alias 'Nothink (local :8080, thinking off)' --alias qwen4-b70 --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

| Flag / env var | Value | Why |
|---|---|---|
| `serve <model>` | `$B70_DIR/models/Qwen4-35B-A3B-MLX-Q4-G32-MTP` | the MLX checkpoint directory from Step 0 |
| `--host 127.0.0.1 --port 8080` | loopback | no authentication; the RTX container publishes the same port on loopback only |
| `--name`, `--alias` (x3) | see above | the names `/v1/models` lists; requests may send any name |
| `--context 262144` | the XPU cap | KV is preallocated for it at load (6.49 GiB) |
| `--parallel 1` | one stream | the whole window goes to one request at a time |
| `--prompt-cache-gib 6` | host RAM, with `XPU_HOST_CACHE=1` | snapshots live in host RAM, none reserved in VRAM |
| `--max-tokens 24576` | default reply limit | only applies when a client sends none (the server default is 4096) |
| `--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0` | thinking preset | the model card's values; a request overrides them |
| `--drafter` | not passed | empty in the profile = the checkpoint's embedded MTP head does the drafting |
| `XPU_FLASHNEXT_WARM=1` | warm the PLE table | reads the mmapped 11.9 GiB table into page cache at load (reclaimable, not pinned) |
| `XPU_CTRL_FAST=1` | fast control kernels | see At a glance; unset falls back to upstream's at-least-42-GiB-free rule for those kernels |
| `XPU_HOST_CACHE=1` | prompt cache in host RAM | see `--prompt-cache-gib` |
| `ZE_ENABLE_ALT_DRIVERS`, `LD_LIBRARY_PATH` | private runtime 26.40 (`intel-runtime.env`) | selected by `RUNTIME=private` in the profile; `RUNTIME=system` drops them |
| `B70_*` overrides | `B70_TF_BUILD`, `B70_DRAFTER`, `B70_CTX`, `B70_PARALLEL`, `B70_HOST_CACHE`, `B70_PROMPT_CACHE_GIB`, `B70_PLE_WARM`, `B70_CTRL_FAST`, `B70_RUNTIME`, `B70_PORT`, `B70_EXTRA_ARGS` | per-run A/B knobs in `b70-serve`; the profile values stand when they are unset |

[`b70-qwen4.service`](b70-qwen4.service) is an example systemd user unit around the same command, with `%h` paths: it refuses to start on a reset GPU (`ExecStartPre` runs `gpu-reset-check`), restarts on failure, and carries a commented-out `OnFailure=` line for your alert command. It is a simplified example, not the unit I run: mine also checks which card is in the slot (`ExecCondition`) before starting, since the slot is swapped by hand, and conflicts with the other B70 model unit. Install it by hand and watch the first load:

```bash
cp b70-qwen4.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start b70-qwen4
```

- Check readiness with `curl -s http://127.0.0.1:8080/v1/models` (lists the name and aliases).
- Do not run another GPU workload at the same time, and never run two GPU servers at once (see Troubleshooting).
- After a server stops, the next start cannot bind `:8080` for about 60 s (see Troubleshooting); wait it out.

## Step 3: use it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write two sentences about a lighthouse."}],
  "reasoning_effort": "low",
  "max_tokens": 2048
}'
```

| Client setting | Value | Why |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | OpenAI-compatible |
| Context | 262144 | equal to `--context`; clients that do not auto-detect must be told |
| Model name | any name is accepted (a bogus name returned 200 in the bring-up) | `/v1/models` lists `--name` and the aliases (`local`, `qwen4-b70`, …); send whichever your client routes by |
| `reasoning_effort` (top level) | `none`, `minimal` (= `low`), `low`, `medium` (= `high`), `high`, `xhigh`, `max` (= `xhigh`) | server default `high` when a request sends none; also works inside `chat_template_kwargs` (llama.cpp returned HTTP 500 for that on the RTX recipe) |
| `tool_choice` | `auto` or `none` only | `required` or a named function returns HTTP 400: the XPU engine has no token grammar. My agent never forces it |
| Extra keys | `repeat_penalty`, `chat_template_kwargs.preserve_thinking` accepted | llama.cpp-style extras are ignored or honoured, not rejected |
| Vision | not supported | no image input in this runtime (see Model) |
| Timings | no llama.cpp `timings` object | cache reuse shows in the server journal (`cached=N`) instead |
| Output budget | leave room for thinking | a cut inside the thinking leaves `content` empty |

Sampling: the server starts with temp 1.0, top_p 0.95, top_k 20, min_p 0 (the model card's thinking preset); a request overrides per field. `repeat_penalty` there is a llama.cpp name with no TensorFold flag, and 1.0 is a no-op.

## Expected results

All runs: this host (i7-12700F, 32 GB), Arc Pro B70, TensorFold pin above, `--context 262144`, MTP head on, production sampling, 2026-12-08/09. Method: client-side, from a harness of my own (not published) — Hermes sampling (temp 1.0, top_p 0.95, top_k 20, min_p 0), effort `low`, 1,536 max tokens, median of 3 reps; depth runs are one 238,354-token prompt with a needle, thinking off. Tables, arms and gate: [EVALUATION.md](EVALUATION.md).

| Measure | Value | Conditions |
|---|---|---|
| Decode, 4-workload geometric mean, MTP + `XPU_CTRL_FAST=1` | 125.81 tok/s | code 127.7, prose 116.6, json 153.8, depth32k 109.4; production run, median of 3 |
| Decode, MTP only (before 2026-12-09) | 122.21 tok/s | code 125.2, prose 114.2, json 151.0, depth32k 103.3 |
| Decode, plain (no drafts) | 94.93 tok/s | code 96.8, prose 97.0, json 96.8, depth32k 89.4 |
| Prefill, geometric mean of cold 16K and 64K | 1,432.82 tok/s | 16K 1,472.3, 64K 1,394.4 (`XPU_CTRL_FAST=1`); 1,425.07 tok/s without it |
| TTFT at 238K | 195.9 s (1,216 tok/s prefill) | 238,354-token prompt; 199.2 s / 1,196.7 tok/s without `XPU_CTRL_FAST` |
| Decode at 238K | 100.8 tok/s | same document, "write a 400-word story" after it; 81.13 tok/s without `XPU_CTRL_FAST` |
| Needle at 238K | found | 238,354-token prompt |
| VRAM | 29.09 GiB peak at 238K; 29.08 GiB at load | of 30.3 GiB usable; the server banner reports 28.86 GiB per GPU |
| Load time | 30.1 s | warm page cache (the PLE table is warmed during load) |
| Prompt cache | TTFT 19.9 s to 1.9 s on a re-sent 28K prompt | `XPU_HOST_CACHE=1`, 6 GiB host cache |
| Greedy exactness | identical output with and without `XPU_CTRL_FAST`, and with drafts on or off | 300-token greedy code prompt, sha `57c55741b6efeee2` in every TensorFold arm |
| Host RAM at depth | MemAvailable at least 19.05 GiB | PLE table warmed, prompt cache full |
| vs RTX 8000 (Q5, llama.cpp), short context, same harness | decode x1.32, prefill x0.73, Hermes-weighted (69% prefill / 31% decode) x0.84 | RTX baseline decode geo 95.68, prefill geo 1,973.67 tok/s |
| vs RTX 8000 at 262K (approximate) | prefill x1.63, decode x2.06, weighted x1.75 | RTX depth numbers are from its UD-Q6_K_XL run (Q5 not measured at depth); prompts 238K vs 255K |

- Not measured: decode and prefill at 128K, needle recall beyond 238,354 tokens, concurrency (one stream), power draw, the Hermes log bench and agent benchmark on this engine, and any quality (KLD/top-1) comparison against other quants — the sweep compared the two B70 engines at different quantisations (MLX 4-bit g32 vs NVFP4) on speed only.
- Raw data is not published.

## Tried and rejected

| Option | Result | Why rejected |
|---|---|---|
| DFlash2 drafter on upstream main | refused at load: "no DFlash2 on a 4-bit target" (commit `2763d041a`) | upstream refuses it for this checkpoint class |
| DFlash2 on the pre-refusal build (`e88cd6e2e`) | refused at open: "XPU Flash Next has no causal DFlash2 execution path" — upstream has refused `--drafter` on XPU since commit `e6ccc7285` (2026-12-06) | the thread's 234 tok/s figure ran without a working XPU DFlash2 path; it needs an unmerged branch |
| qwengine-b70 (SYCL, NVFP4), best arm (MTP) | decode geo 159.79 tok/s (code 163.6, json 208.4) but prefill geo 1,125.27 (-21%), and at 238K prefill 880.8 tok/s with decode 85.0 tok/s (vs 1,216.4 / 100.8 here); greedy output not exact across spec modes; HTTP 404 for any model name but its `--model-id`; 19.07 GiB PLE table in host RAM | Hermes spends 69% of its time in prefill, so the Hermes-weighted ratio is x0.72 against the RTX 8000 vs x0.84 for TensorFold + `XPU_CTRL_FAST`; exactness and free model names also favour TensorFold. (qwengine does support vision; TensorFold XPU does not) |
| `XPU_CTRL_FAST=0` (the pre-2026-12-09 default) | decode at 238K 81.13 vs 100.8 tok/s; short decode geo 122.21 vs 125.81; prefill geo 1,425.07 vs 1,432.82 | replaced by `=1`; greedy output is identical either way |
| Context above 262,144 | the XPU engine's cap | VRAM would fit roughly 275K-300K (estimate), but the engine will not serve it |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The card is not visible at all (no device, no root port) | a loose PCIe power plug hides the card: seat both plugs fully; this cost a boot on 2026-12-08 |
| The unit fails at `ExecStartPre`, or the journal shows `xe ... Engine reset` / `GT reset` / `wedged` this boot | a reset GPU must be rebooted before any model loads: loading the 29 GiB model onto a reset card hard-hung the box on 2026-12-09 (the journal just stops, no panic). `gpu-reset-check` exits 1 in this state on purpose; reboot, do not retry-load |
| `cannot listen on 127.0.0.1:8080 (AddressInUse)`, or another server "cannot bind" right after the previous one stopped | TIME-WAIT sockets: neither server sets `SO_REUSEADDR`, so the port stays unbindable for about 60 s after a stop. Wait it out (about 62 s measured), then start |
| Engine resets plus a global out-of-memory kill under load | two GPU servers were running at once (2026-12-09). Never run two GPU servers at once: one model fills the card. Stop the other workload first, and reboot if the kernel journal shows resets |
| HTTP 400 on a request with `tool_choice: "required"` (or a named function) | the XPU engine has no token grammar: use `auto` or `none` |
| HTTP 404 for a model name | that is qwengine-b70's behaviour (only its `--model-id` works); TensorFold accepts any name |
| Decode comes in slow and uneven right after load, or is slower in whichever A/B arm runs first | the PLE table is cold: set `XPU_FLASHNEXT_WARM=1`; upstream only warms it with at least 42 GiB free, and cold pages fault in from disk during decode |
| VRAM is about 2 GiB higher than expected, or a long session runs out of VRAM | the prompt cache is reserving VRAM (its default): set `XPU_HOST_CACHE=1` so snapshots live in host RAM (`--prompt-cache-gib 6`) |
| Deep-context decode is about 81 tok/s, not about 101 tok/s | `XPU_CTRL_FAST` is unset or 0: set it to 1 in the profile (`CTRL_FAST=1`) |
| Very short or empty answers | `max_tokens` too small: the model thinks first, and a cut inside the thinking leaves `content` empty |
| Image input is rejected | no vision in this runtime: TensorFold `--vision` is MLX/CUDA/HIP only. Use the RTX 8000 recipe for images |
| The server fails to find the GPU, or kernels behave as if rebuilt for another driver | the private 26.40 runtime and the system 26.22 runtime are easy to mix up: this recipe's kernels were compiled with ocloc 26.40, so run with `RUNTIME=private` (`intel-runtime.env`); drop both of its lines to fall back to the system runtime |
| A request succeeds but there is no `timings` object to check cache reuse | TensorFold returns none: read the reuse from the server journal (`cached=N`) |

## Sources and credits

| What | Link |
|---|---|
| Runtime | [ashhart/TensorFold](https://github.com/ashhart/TensorFold), main `8024fd45f8a7cc12c8b8690f97bc1d4162dcf966` |
| Upstream B70 pull requests in that pin | [#6746](https://github.com/ashhart/TensorFold/pull/6746) (Qwen4 admit), [#6796](https://github.com/ashhart/TensorFold/pull/6796) (DFlash2 engine), [#6767](https://github.com/ashhart/TensorFold/pull/6767) (prompt cache) |
| Checkpoint (MLX 4-bit g32 + MTP head) | [foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP](https://huggingface.co/foobarbif/Qwen4-35B-A3B-MLX-Q4-G32-MTP) |
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen) |
| Grammar library | [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) `v0.2.8` |
| nGEN headers | [uxlfoundation/oneDNN](https://github.com/uxlfoundation/oneDNN) `v3.14.2` |
| Build toolchain | [Zig 0.17.0](https://ziglang.org/download/) |
| Compared, not adopted | [CAMonett/qwengine-b70](https://github.com/CAMonett/qwengine-b70) `35d8aab`, with the RadixArk NVFP4 checkpoint (see [EVALUATION.md](EVALUATION.md)) |
| Inspiration | the @tolewis thread on X that pointed to the TensorFold B70 pull requests above and the checkpoint |

Own measurements: the bring-up on 2026-12-08 and the engine sweep on 2026-12-09, all by the author. Raw result directories are local and not published; the figures and the arms behind them are in [EVALUATION.md](EVALUATION.md).
