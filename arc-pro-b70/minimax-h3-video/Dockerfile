# MiniMax-H3 (video + audio) on the Arc Pro B70: ComfyUI in its own image, separate from the other recipes.
# WHY this base: same torch 2.13.0+xpu and Intel compute runtime proven on this card
# (the vLLM and image recipes use it); its layers are on disk if you already pulled it.
FROM vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f

# v0.45.2: has the H3 video nodes (MiniMaxH3ImageToVideo, CreateVideo, SaveVideo). Same commit as the H3-Image recipe, so the layers are shared.
ARG COMFY_COMMIT=6e8488ef986067631e9c86e2a14360644b105663

RUN git init -q /opt/comfyui && cd /opt/comfyui \
 && git remote add origin https://github.com/comfyanonymous/ComfyUI.git \
 && git fetch -q --depth 1 origin "$COMFY_COMMIT" && git checkout -q --detach FETCH_HEAD \
 && rm -rf .git

# Constraints keep the XPU torch build: an unpinned resolve could swap in a CPU/CUDA wheel.
RUN printf 'torch==2.13.0+xpu\ntorchvision==0.28.0+xpu\ntorchaudio==2.11.0+xpu\n' > /tmp/constraints.txt \
 && uv pip install --python /opt/venv/bin/python -c /tmp/constraints.txt -r /opt/comfyui/requirements.txt \
 && /opt/venv/bin/python -c "import torch; assert torch.__version__=='2.13.0+xpu', torch.__version__"

# No chmod -R: on overlayfs it copies the whole 18 GB venv into a new layer.
ENV HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZE_AFFINITY_MASK=0
WORKDIR /opt/comfyui
EXPOSE 8188
ENTRYPOINT ["/opt/venv/bin/python", "main.py"]
# --gpu-only: an unloaded model is dropped, never parked in host RAM. Without it, freeing the INT8
# text encoder moved 25 GiB into RAM and the container hit its memory cap (2026-11-11).
CMD ["--listen", "0.0.0.0", "--port", "8188", "--disable-auto-launch", "--gpu-only", \
     "--user-directory", "/data/user", "--temp-directory", "/tmp/comfy", \
     "--output-directory", "/data/output", "--input-directory", "/data/input"]
