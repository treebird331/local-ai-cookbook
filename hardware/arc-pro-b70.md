# Host setup for the Intel Arc Pro B70

What the recipes in [arc-pro-b70/](../arc-pro-b70/README.md) were made on, and what to set up on a host before following them.
Everything here was measured or read on one machine; nothing was re-checked on a second one.

## The machine

| Part | Value |
|---|---|
| CPU | Intel i7-12700F (12 cores, 20 threads); no integrated GPU, the host is headless |
| RAM | 32 GB (30.7 GiB visible) plus 8 GB swap |
| GPU | Intel Arc Pro B70 32 GB (Battlemage G31, Xe2), `xe` kernel driver, one card in one slot |
| Disk | NVMe, 915 GB |
| OS | Ubuntu 26.04.1 LTS |
| Kernel | Linux 7.0.0-43-generic (in-tree `xe` driver); the 2026-11-11 image and video runs were on 7.0.0-42 |
| Container runtime | Docker 29.1.3 |
| Compute runtime (host) | `intel-opencl-icd` and `libze-intel-gpu1` 26.22.38646.6 from the Intel graphics PPA |

## What goes on the host and what goes in the container

| Recipe | Host needs | Container / build needs |
|---|---|---|
| Qwen3.8-27B (vLLM), Qwen-Image-2.1, MiniMax-H3 image and video | kernel with the `xe` driver, Docker, access to `/dev/dri` | everything else (oneAPI, Level Zero, torch-XPU) is inside the pinned vLLM XPU image |
| Gemma-4-31B (llama.cpp SYCL) | the above, plus oneAPI and the compute runtime, because llama.cpp is built and run on the host | none |

## Docker and `/dev/dri` passthrough

```bash
docker run --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -v /dev/dri:/dev/dri:ro ...
```

| Item | Value | Why |
|---|---|---|
| Device | the whole `/dev/dri` directory, bound as `-v /dev/dri:/dev/dri:ro` | binding a single render node made oneCCL's `ze_fd_manager` abort at start |
| Group | the host's `render` group id, read with `getent group render` | the container user needs access to the render node without being root |
| Environment | `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`, `ZE_AFFINITY_MASK=0` | expose one device |
| Container user | the media recipes run as an unprivileged user with `--read-only --cap-drop ALL --security-opt no-new-privileges` | the servers have no authentication; the less they can do the better |
| Ports | publish on `127.0.0.1` only | vLLM, llama-server and ComfyUI have no authentication; use an SSH tunnel for remote access |

## oneAPI for SYCL builds (Gemma recipe only)

| Item | Value |
|---|---|
| Location | `/opt/intel/oneapi` (`setvars.sh` sets the environment) |
| Compiler used for the documented build | DPC++/C++ `icx` / `icpx` 2026.1.0, held at that version on purpose so a library update would not change two things at once; the host now holds 2026.1.1, untested with the Gemma recipe |
| Installed packages seen on 2026-12-03 | base toolkit 2025.3.2, DPC++/C++ compiler 2026.0.0 and 2026.1.1, oneDNN 2026.0.2 |
| Libraries the build links against | compiler 2026.1 / 2026.0, MKL 2026.1, oneDNN 2026.0, TBB 2023.1 (their directories go into the binary's RPATH) |
| `set -u` trap | `setvars.sh` references unbound variables and exits the shell under `set -u`; source it before enabling `set -u`, and `|| true` does not help |
| Kernel JIT cache | after a rebuild the first model load can take 20+ minutes at 99% CPU while SYCL compiles GPU kernels; let it finish. A persistent cache (`SYCL_CACHE_PERSISTENT=1`, `NEO_CACHE_PERSISTENT=1`, cache in `~/.cache/neo_compiler_cache`) is documented in my notes as the fix, but I did not verify it on the current unit. |
| Package sources | do not run `apt modernize-sources`: it cannot resolve `Signed-By` for the Intel graphics PPA that provides the compute runtime |

## Usable VRAM and the spill hazard

| Fact | Detail |
|---|---|
| Usable VRAM | 30.3 GiB as `clinfo` reports it, not 32. An older note used 31.89 GiB; where that figure came from was not recorded, so plan for 30.3 GiB. |
| No hard wall | the `xe` driver oversubscribes: when a workload needs more than the card has, it spills into host RAM instead of returning an error. An over-budget context or batch still "works", only slowly. |
| How to measure | read VRAM at about 90% of the planned context during a prefill, not right after load: compute buffers add more than 1 GiB. |
| What a spill costs | driving deep contexts through a spill took down the whole machine with a global out-of-memory kill on 2026-08-14. The media recipes cap work by token count for that reason and give the container a RAM cap. |
| One model at a time | every recipe fills the card; stop the other GPU workload first. After a 31.7 GiB LLM stops, the card is free for the image and video recipes; after they stop, the LLM needs about 3 minutes to answer again. |
| Host RAM | H3 video and image runs held 14-17 GiB of host RAM through the driver and pushed swap to 8 GiB; available RAM dropped to 7.4 GiB. |
| Wedge | a GT reset storm (`xe ... Timedout job ... guc_id`, then repeated `reset done`, and `UR_RESULT_ERROR_DEVICE_LOST` on the SYCL side) does not clear itself: stop the workload and reboot. Looping restarts only make it worse, so the example units use `Restart=no` or a bounded restart. |

```bash
journalctl -k --since "10 min ago" | grep -c "reset done"    # should stay 0 during a load
```

## Power and temperature

| Measure | Value | Source |
|---|---|---|
| Idle, 31.7 GiB model loaded | 47 W (46.8 W in a separate check) | gpubench baseline 2026-11-13 |
| Under load (vLLM recipe) | 230 W average, package 77 C, VRAM 84 C | same run |
| Energy | 3.8 J per output token (8K prose), 134 J per 1K prompt tokens (4K) | same run |
| Unloaded-card idle power | not measured | |
| Power cap | the upstream B70 cookbook documents a 230 W configured cap written through the `xe` hwmon `power1_cap` file; a write of 300 W is rejected by the driver, and the `xe` driver has no clock-range controls. I did not repeat this. | [SergiioB cookbook, section "Power cap"](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/1378950ac875ab6962addd1ddaf44550d34c3103/docs/qwen38-27/QWEN38-VLLM-XPU.md) |

## Check the setup

```bash
uname -r                                  # a kernel whose xe driver supports the B70
ls /dev/dri                               # card* and renderD* present
getent group render                       # the group id to pass to docker
docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" -v /dev/dri:/dev/dri:ro \
  --entrypoint python vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f \
  -c 'import torch; print(torch.xpu.get_device_name(0))'      # Intel Arc Pro B70
```
