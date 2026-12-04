# Qwen-Image-2.1 on the Arc Pro B70: ComfyUI in its own image.
# WHY this base: it already carries torch 2.13.0+xpu / torchvision 0.28.0+xpu / torchaudio 2.11.0+xpu
# and the Intel compute runtime proven on this card and kernel. If you already pulled it for the
# vLLM recipe, its layers are on disk (no second 18 GB download).
FROM vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f

# Pinned: the ComfyUI commit validated on a B70 by github.com/hygurlabs/qwen-image-2.1-intel-arc.
ARG COMFY_COMMIT=0f74f7fb9f83a78bf46188fd4fd53e6bc44c1ae8

RUN git init -q /opt/comfyui && cd /opt/comfyui \
 && git remote add origin https://github.com/comfyanonymous/ComfyUI.git \
 && git fetch -q --depth 1 origin "$COMFY_COMMIT" && git checkout -q --detach FETCH_HEAD \
 && rm -rf .git

# Constraints keep the XPU torch build: an unpinned resolve could swap in a CPU/CUDA wheel.
RUN printf 'torch==2.13.0+xpu\ntorchvision==0.28.0+xpu\ntorchaudio==2.11.0+xpu\n' > /tmp/constraints.txt \
 && uv pip install --python /opt/venv/bin/python -c /tmp/constraints.txt -r /opt/comfyui/requirements.txt \
 && /opt/venv/bin/python -c "import torch; assert torch.__version__=='2.13.0+xpu', torch.__version__"

# Runs as an unprivileged uid; everything it writes goes to mounted volumes or tmpfs.
# No chmod -R here: the base files are already world-readable, and on overlayfs a recursive
# chmod copies the whole 18 GB venv into a new layer.
ENV HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZE_AFFINITY_MASK=0
WORKDIR /opt/comfyui
EXPOSE 8188
ENTRYPOINT ["/opt/venv/bin/python", "main.py"]
CMD ["--listen", "0.0.0.0", "--port", "8188", "--disable-auto-launch", \
     "--user-directory", "/data/user", "--temp-directory", "/tmp/comfy", \
     "--output-directory", "/data/output", "--input-directory", "/data/input"]
