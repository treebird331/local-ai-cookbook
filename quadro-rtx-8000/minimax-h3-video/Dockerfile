# MiniMax-H3 video on the Quadro RTX 8000 (48 GB): ComfyUI on CUDA in its own image.
# Same build as the MiniMax-H3-Image recipe (same ComfyUI commit and torch); if you built that image, tag it again instead of rebuilding.
# WHY this base: the llama.cpp CUDA server image used by the Qwen3.8 recipe (Ubuntu 24.04, Python 3.12.3, CUDA 12.8,
# validated on this card and driver 580). If you already pulled it for that recipe, its layers are on disk.
# It is a slim server image (no pip, no git): the next step installs the minimum to build a venv.
FROM ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16

# v0.45.2: has the H3 video nodes (MiniMaxH3ImageToVideo, ...) and attention_comfy_kitchen_int8; same commit as the Arc Pro B70 recipe.
ARG COMFY_COMMIT=6e8488ef986067631e9c86e2a14360644b105663
# cu130 enables Comfy Kitchen's CUDA kernels, which the INT8 attention node of this recipe needs (about 5x faster
# steps than the default attention). Needs a host driver that supports CUDA 13.0 (580 or newer).
ARG TORCH_CUDA=cu130

RUN apt-get update -qq \
 && apt-get install -qq -y --no-install-recommends python3-pip python3.12-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/comfyui && cd /opt/comfyui \
 && curl -fsSL "https://github.com/comfyanonymous/ComfyUI/archive/${COMFY_COMMIT}.tar.gz" \
    | tar xz --strip-components 1

# The constraints file keeps the CUDA torch build: an unpinned resolve could swap in a CPU wheel.
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/python -m pip install -q --upgrade pip \
 && printf 'torch==2.13.0+%s\ntorchvision==0.28.0+%s\ntorchaudio==2.11.0+%s\n' "${TORCH_CUDA}" "${TORCH_CUDA}" "${TORCH_CUDA}" > /tmp/constraints.txt \
 && /opt/venv/bin/pip install -q -c /tmp/constraints.txt --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" -r /opt/comfyui/requirements.txt \
 && /opt/venv/bin/python -c "import torch; assert torch.__version__.startswith('2.13.0'), torch.__version__; print(torch.version.cuda)"

# torch 2.13 JIT-compiles some ops through Triton at run time; Triton needs gcc and Python headers, which this slim base
# lacks ("Failed to find C compiler", seen with the Qwen-Image text encoder, 2026-11-14). The switch makes those ops take
# the eager PyTorch path. Kept in every ComfyUI image built on this base.
ENV TORCH_DISABLE_NATIVE_JIT=1

# Runs as an unprivileged uid; everything it writes goes to mounted volumes or tmpfs.
# No chmod -R here: a recursive chmod would copy the whole venv into a new layer.
ENV HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/comfyui
EXPOSE 8188
ENTRYPOINT ["/opt/venv/bin/python", "main.py"]
# No --gpu-only and no precision flag, on purpose: --gpu-only ran out of memory with the speed LoRA, and FP16 compute gives NaN
# frames with H3 (see README). INT8 attention is switched on by the H3_ATTN environment variable at run time.
CMD ["--listen", "0.0.0.0", "--port", "8188", "--disable-auto-launch", \
     "--user-directory", "/data/user", "--temp-directory", "/tmp/comfy", \
     "--output-directory", "/data/output", "--input-directory", "/data/input"]
