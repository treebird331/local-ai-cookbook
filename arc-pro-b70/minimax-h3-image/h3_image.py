#!/usr/bin/env python3
"""Client for a running MiniMax-H3-Image ComfyUI (see README). Two steps per prompt, because the text encoder
(25.3 GiB) and the image model (19.5 GiB) do not fit the 30.3 GiB card together:
  1. load the encoder, encode the prompt, save it, free the card;
  2. load the image model, sample 6 steps, decode.

  ./h3_image.py "a long, concrete description" [--size 2048x2048] [--seed N] [--enc int8|nvfp4]
  ./h3_image.py "make the coat red" --edit photo.png        # --edit is repeatable: <Picture 1>, <Picture 2>, ...

Stdlib only. The server has no authentication: keep it on loopback.
"""
import argparse, json, random, re, shutil, sys, time, urllib.request, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3
DIT = "minimax_h3_image_pruned_int8_convrot.safetensors"
ENC = {"int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
       "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"}
VAE = "minimax_h3_image_vae_fp16.safetensors"
STEPS = 6                       # distilled: the per-step output heads exist for 6 steps only
FREE_NEEDED = 26 * GIB          # the card must be this empty before the image model loads (no spill to RAM)
MAX_SIDE, MAX_PIXELS = 6272, 4096 * 4096   # 16 MP was measured (97 s, no spill); larger is untested


def http(api, path, data=None, timeout=10):
    req = urllib.request.Request(api + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def run_graph(api, graph, timeout):
    """Queue one graph and wait. Returns the history entry."""
    t0 = time.time()
    pid = http(api, "/prompt", {"prompt": graph})["prompt_id"]
    while True:
        hist = http(api, f"/history/{pid}").get(pid)
        st = (hist or {}).get("status", {})
        if st.get("completed"):
            return hist
        if st.get("status_str") == "error":
            sys.exit("generation failed: " + json.dumps(st.get("messages", [])[-1:])[:600])
        if time.time() - t0 > timeout:
            sys.exit(f"no result after {timeout} s")
        time.sleep(1)


def free_card(api, timeout=120):
    """Drop every loaded model and wait until the card is really empty. The image model must never load next
    to the encoder: past 30.3 GiB the xe driver spills into host RAM instead of failing."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        # Re-sent every round: ComfyUI's worker can miss the wake-up if the call lands while it is still
        # finishing the previous prompt (seen once: the encoder stayed loaded until a second call).
        http(api, "/free", {"unload_models": True, "free_memory": True})
        time.sleep(3)
        free = http(api, "/system_stats")["devices"][0]["vram_free"]
        if free >= FREE_NEEDED:
            return
    sys.exit(f"card not freed after the text encoder ({free / GIB:.1f} GiB free): stopped before loading the image model")


def load_images(edits, input_dir, copied):
    """Copy reference pictures into the mounted input folder. Returns {slot: LoadImage node}."""
    nodes = {}
    Path(input_dir).mkdir(parents=True, exist_ok=True)
    for n, e in enumerate(edits or [], 1):
        src = Path(e).expanduser()
        name = f"h3-{uuid.uuid4().hex[:8]}-{n}{src.suffix.lower()}"   # two inputs may share a file name
        shutil.copy(src, Path(input_dir) / name)
        copied.append(Path(input_dir) / name)
        nodes[n] = {"class_type": "LoadImage", "inputs": {"image": name}}
    return nodes


def encode(a, w, h, copied):
    """Step 1: text encoder only. Returns the saved conditioning file name."""
    tag = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    g = {"1": {"class_type": "CLIPLoader", "inputs": {"clip_name": ENC[a.enc], "type": "minimax", "device": "default"}},
         "2": {"class_type": "MiniMaxH3ImageConditioning",
               "inputs": {"clip": ["1", 0], "prompt": a.prompt, "width": w, "height": h}},
         "3": {"class_type": "SaveConditioning", "inputs": {"conditioning": ["2", 0], "filename_prefix": f"cond/{tag}"}}}
    for n, node in load_images(a.edit, a.input_dir, copied).items():
        g[f"L{n}"] = node
        g["2"]["inputs"][f"images.image_{n}"] = [f"L{n}", 0]
    run_graph(a.api, g, a.timeout)
    free_card(a.api)
    return f"{tag}_00001_.safetensors"


def sample(a, cond, w, h, seed, copied):
    """Step 2: image model only. Returns the output paths."""
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT, "weight_dtype": "default"}},
         "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
         "3": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": cond}},
         "4": {"class_type": "H3ImageStage2", "inputs": {"conditioning": ["3", 0], "width": w, "height": h}},
         "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},   # no CFG, no negative prompt
         "6": {"class_type": "KSampler", "inputs": {
             "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["4", 1],
             "seed": seed, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
         "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
         "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0],
                                                     "filename_prefix": "h3-image/" + time.strftime("%Y%m%d-%H%M%S")}}}
    refs = load_images(a.edit, a.input_dir, copied)
    if refs:
        g["4"]["inputs"]["vae"] = ["2", 0]
        for n, node in refs.items():
            g[f"L{n}"] = node
            g["4"]["inputs"][f"image_{n}"] = [f"L{n}", 0]
    hist = run_graph(a.api, g, a.timeout)
    return [Path(a.output_dir) / img["subfolder"] / img["filename"]
            for out in hist["outputs"].values() for img in out.get("images", [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--size", default="2048x2048", help="WxH, multiples of 32, 512 to 6272 per side, at most 16.8 MP; tuned for 4 MP and up")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--enc", choices=sorted(ENC), default="int8", help="text encoder (nvfp4 is smaller and runs emulated)")
    ap.add_argument("--edit", action="append", help="reference picture (repeatable, at most 8)")
    ap.add_argument("--api", default="http://127.0.0.1:8189")
    ap.add_argument("--input-dir", default=str(HERE / "input"), help="folder mounted as /data/input")
    ap.add_argument("--output-dir", default=str(HERE / "output"), help="folder mounted as /data/output")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    m = re.fullmatch(r"(\d+)x(\d+)", a.size.lower())
    w, h = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    if not m or w % 32 or h % 32 or not (512 <= w <= MAX_SIDE and 512 <= h <= MAX_SIDE) or w * h > MAX_PIXELS:
        sys.exit(f"--size must be WxH in multiples of 32, 512 to {MAX_SIDE} per side, at most {MAX_PIXELS / 1e6:.1f} MP")
    if len(a.edit or []) > 8:
        sys.exit("at most 8 --edit pictures")
    for e in a.edit or []:
        if not Path(e).expanduser().is_file():
            sys.exit(f"--edit file not found: {e}")
    seed = a.seed if a.seed is not None else random.randrange(2**31)

    copied, cond = [], None
    t0 = time.time()
    try:
        cond = encode(a, w, h, copied)
        t1 = time.time()
        for p in sample(a, cond, w, h, seed, copied):
            print(p)
        print(f"{a.size}, seed {seed}, enc {a.enc}: encode {t1 - t0:.1f} s + image {time.time() - t1:.1f} s", file=sys.stderr)
    finally:
        for f in copied:
            f.unlink(missing_ok=True)
        if cond:
            (Path(a.output_dir) / "cond" / cond).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
