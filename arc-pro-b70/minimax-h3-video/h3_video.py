#!/usr/bin/env python3
"""Client for a running MiniMax-H3 video ComfyUI (see README): MP4 at 24 fps with sound from text, a first frame, or first+last frames.

Two steps per prompt, because the text encoder (14.6 GiB NVFP4) and the video model (19.5 GiB) do not fit the
30.3 GiB card together: (1) encode the prompt and save it, free the card; (2) load the video model, sample, decode.

  ./h3_video.py "prompt" [--size 864x480] [--secs 5] [--steps 4|8|20] [--seed N] [--image FIRST.png] [--last LAST.png]

--steps 4 / 8 use the matching speed LoRA; 20 = the plain model (softer, more natural, slowest).
{END} in the prompt becomes the exact clip length in seconds (frames snap to a 17k+5 grid: 5 s -> 124 frames -> 5.17 s).
Stdlib only. The server has no authentication: keep it on loopback.
"""
import argparse, json, random, re, shutil, sys, time, urllib.request, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3
DIT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
ENC = {"int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
       "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"}
VAE, AUDIO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_audio_vae_fp32.safetensors"
# steps -> speed LoRA. Each LoRA is step-distilled and has one step count; 20 = the plain model.
LORA = {4: "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        8: "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        20: None}
FPS = 24
FREE_NEEDED = 26 * GIB          # the card must be this empty before the video model loads (no spill to RAM)
MAX_PIXELS = 1344 * 768         # the model's native canvas: 768 px short edge, capped at 1344x768
# Memory grows with picture area x length. With the speed LoRA, ComfyUI patches the INT8 weights on the fly and the
# working set spills past the card into host RAM: 1344x768 x 5 s (31k tokens) ran 7.2 GiB past it. A GPU spill
# spill size is the risk (deep LLM contexts spilling OOM-killed the author's box once, 2026-08-14), so larger LoRA runs are refused as a precaution. Without the LoRA nothing spilled:
# 62k tokens (1344x768 x 10 s) is the largest size measured, not a known wall. Do not raise without re-measuring.
MAX_TOKENS, MAX_TOKENS_PLAIN = 32000, 62000
PIC_COST = 9                    # a start/end picture costs about this many extra latent frames


def frames(secs):
    """Seconds -> frame count on the model's 17k+5 grid at 24 fps (rounded up)."""
    n = max(5, round(secs * FPS))
    return n + (5 - n % 17) % 17


def tokens(size, secs, pics=0):
    w, h = (int(x) for x in size.lower().split("x"))
    return (w // 32) * (h // 32) * ((frames(secs) - 1) // 4 + 1 + PIC_COST * pics)


def http(api, path, data=None, timeout=10):
    req = urllib.request.Request(api + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def vram_free(api):
    return http(api, "/system_stats")["devices"][0]["vram_free"]


def run_graph(api, graph, timeout):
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
    """Drop every loaded model and wait until the card is really empty; past 30.3 GiB the xe driver spills into host RAM."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        # Re-sent every round: ComfyUI's worker can miss the wake-up if the call lands while it is still busy.
        http(api, "/free", {"unload_models": True, "free_memory": True})
        time.sleep(3)
        if vram_free(api) >= FREE_NEEDED:
            return
    sys.exit(f"card not freed after the text encoder ({vram_free(api) / GIB:.1f} GiB free): stopped before loading the video model")


def load_frames(a, copied):
    nodes = {}
    Path(a.input_dir).mkdir(parents=True, exist_ok=True)
    for key, f in (("first_frame", a.image), ("last_frame", a.last)):
        if f:
            src = Path(f).expanduser()
            name = f"h3v-{uuid.uuid4().hex[:8]}-{key}{src.suffix.lower()}"
            shutil.copy(src, Path(a.input_dir) / name)
            copied.append(Path(a.input_dir) / name)
            nodes[key] = {"class_type": "LoadImage", "inputs": {"image": name}}
    return nodes


def encode(a, w, h, copied):
    """Step 1: text encoder only. Returns the saved conditioning file name."""
    prompt = a.prompt.replace("{END}", f"{frames(a.secs) / FPS:.2f}")
    tag = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    g = {"1": {"class_type": "CLIPLoader", "inputs": {"clip_name": ENC[a.enc], "type": "minimax", "device": "default"}},
         "2": {"class_type": "H3VideoStage1", "inputs": {"clip": ["1", 0], "prompt": prompt, "width": w, "height": h}},
         "3": {"class_type": "SaveConditioning", "inputs": {"conditioning": ["2", 0], "filename_prefix": f"cond/{tag}"}}}
    for key, node in load_frames(a, copied).items():
        g[key] = node
        g["2"]["inputs"][key] = [key, 0]
    if vram_free(a.api) < FREE_NEEDED:   # an earlier run still holds models: the encoder must not load on top
        free_card(a.api)
    run_graph(a.api, g, a.timeout)
    free_card(a.api)
    return f"{tag}_00001_.safetensors"


def sample(a, cond, w, h, seed, copied):
    """Step 2: video model only. Returns the MP4 paths."""
    lora = LORA[a.steps]
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIT, "weight_dtype": "default"}},
         "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
         "2a": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
         "3": {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": cond}},
         "4": {"class_type": "H3VideoStage2", "inputs": {"conditioning": ["3", 0], "width": w, "height": h,
                                                         "length": frames(a.secs)}},
         # Graph of the official ComfyUI template video_minimax_h3_t2v: no CFG, res_multistep, simple schedule.
         "5": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["4", 0]}},
         "6": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": a.steps, "denoise": 1.0}},
         "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
         "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
         "9": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["8", 0], "guider": ["5", 0], "sampler": ["7", 0],
                                                                 "sigmas": ["6", 0], "latent_image": ["4", 1]}},
         "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["2", 0]}},
         "11": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["9", 0], "vae": ["2a", 0]}},
         "12": {"class_type": "CreateVideo", "inputs": {"images": ["10", 0], "audio": ["11", 0], "fps": FPS}},
         "13": {"class_type": "SaveVideo", "inputs": {"video": ["12", 0], "format": "mp4", "format.codec": "h264",
                                                      "filename_prefix": "h3-video/" + time.strftime("%Y%m%d-%H%M%S")}}}
    if lora:
        g["1a"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": 1.0}}
        g["5"]["inputs"]["model"] = g["6"]["inputs"]["model"] = ["1a", 0]
    keys = load_frames(a, copied)
    if keys:
        g["4"]["inputs"]["vae"] = ["2", 0]
        for key, node in keys.items():
            g[key] = node
            g["4"]["inputs"][key] = [key, 0]
    hist = run_graph(a.api, g, a.timeout)
    paths = [Path(a.output_dir) / f["subfolder"] / f["filename"]
             for out in hist["outputs"].values() for v in out.values() if isinstance(v, list)
             for f in v if isinstance(f, dict) and str(f.get("filename", "")).endswith(".mp4")]
    if not paths:
        sys.exit("the run finished but saved no MP4")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--size", default="864x480", help="WxH, multiples of 32, at least 320 per side, at most 1344x768 pixels")
    ap.add_argument("--secs", type=float, default=5, help="clip length, 2 to 15")
    ap.add_argument("--steps", type=int, choices=list(LORA), default=4)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--image", help="first frame (image to video)")
    ap.add_argument("--last", help="last frame")
    ap.add_argument("--enc", choices=sorted(ENC), default="nvfp4", help="text encoder quant")
    ap.add_argument("--api", default="http://127.0.0.1:8190")
    ap.add_argument("--input-dir", default=str(HERE / "input"), help="folder mounted as /data/input")
    ap.add_argument("--output-dir", default=str(HERE / "output"), help="folder mounted as /data/output")
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args()

    m = re.fullmatch(r"(\d+)x(\d+)", a.size.lower())
    w, h = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    if not m or w % 32 or h % 32 or min(w, h) < 320 or w * h > MAX_PIXELS:
        sys.exit("--size must be WxH in multiples of 32, at least 320 per side, at most 1344x768 pixels")
    if not 2 <= a.secs <= 15:
        sys.exit("--secs must be 2 to 15")
    pics = bool(a.image) + bool(a.last)
    cap = MAX_TOKENS if LORA[a.steps] else MAX_TOKENS_PLAIN
    if tokens(a.size, a.secs, pics) > cap:
        sys.exit(f"REFUSED: {a.size} for {a.secs:g} s ({tokens(a.size, a.secs, pics)} tokens) is above the {cap}-token cap "
                 "that was measured safe on this card. Use a smaller --size or --secs"
                 + (", or --steps 20 (slow, about twice the length fits)." if LORA[a.steps] else "."))
    for f in (a.image, a.last):
        if f and not Path(f).expanduser().is_file():
            sys.exit(f"picture not found: {f}")
    seed = a.seed if a.seed is not None else random.randrange(2**31)

    copied, cond = [], None
    t0 = time.time()
    try:
        cond = encode(a, w, h, copied)
        t1 = time.time()
        for p in sample(a, cond, w, h, seed, copied):
            print(p)
        print(f"{a.size}, {frames(a.secs)} frames, {a.steps} steps, seed {seed}, enc {a.enc}: "
              f"encode {t1 - t0:.1f} s + video {time.time() - t1:.1f} s", file=sys.stderr)
    finally:
        for f in copied:
            f.unlink(missing_ok=True)
        if cond:
            (Path(a.output_dir) / "cond" / cond).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
