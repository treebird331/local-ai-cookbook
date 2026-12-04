# Qwen-Image-2.1 on the Quadro RTX 8000 (48 GB): ComfyUI on CUDA in its own image.
# WHY this base: the llama.cpp CUDA server image used by the Qwen3.8 recipe (Ubuntu 24.04, Python 3.12.3, CUDA 12.8,
# validated on this card and driver 580). If you already pulled it for that recipe, its layers are on disk.
# It is a slim server image (no pip, no git): the next step installs the minimum to build a venv.
FROM ghcr.io/ggml-org/llama.cpp@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16

# Pinned: the ComfyUI commit (v0.37.0) validated on a B70 by github.com/hygurlabs/qwen-image-2.1-intel-arc.
ARG COMFY_COMMIT=0f74f7fb9f83a78bf46188fd4fd53e6bc44c1ae8
# cu130 enables Comfy Kitchen's CUDA kernels, which --use-ck-attention needs. cu126 also ran, but slower (see README).
# Needs a host driver that supports CUDA 13.0 (580 or newer).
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

# torch 2.13 JIT-compiles some ops through Triton at run time (a batched-matmul outer product in ComfyUI's
# TextEncodeQwenImage21 rope precompute). Triton needs gcc and Python headers, which this slim base lacks:
# without this switch the text encoder crashed with "Failed to find C compiler" (2026-11-14). Setting it makes
# those ops take the eager PyTorch path; a small torch.bmm outer product crashed without it and was correct with it.
ENV TORCH_DISABLE_NATIVE_JIT=1

# Runs as an unprivileged uid; everything it writes goes to mounted volumes or tmpfs.
# No chmod -R here: a recursive chmod would copy the whole venv into a new layer.
ENV HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/comfyui
EXPOSE 8188
ENTRYPOINT ["/opt/venv/bin/python", "main.py"]
CMD ["--listen", "0.0.0.0", "--port", "8188", "--disable-auto-launch", \
     "--user-directory", "/data/user", "--temp-directory", "/tmp/comfy", \
     "--output-directory", "/data/output", "--input-directory", "/data/input"]
