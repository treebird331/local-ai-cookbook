#!/usr/bin/env python3
"""Client for a running Qwen-Image-2.1 ComfyUI on the RTX 8000 (see README): fill a workflow, queue it, print the image path.

  ./generate.py "a red kite over a beach" [--turbo] [--size 1024x1024] [--steps N] [--seed N]
  ./generate.py "make the sky purple" --edit photo.png --turbo

Needs the graphs from workflows/fetch-workflows.sh. Stdlib only. The server has no authentication: keep it on loopback.
"""
import argparse, json, random, shutil, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
# model file (bf16 weights, computed in FP16 by the server flags), default step count (full model: 40 steps, turbo: 8)
MODELS = {False: ("qwen_image_2.1_bf16.safetensors", 40),
          True: ("qwen_image_2.1_turbo_bf16.safetensors", 8)}


def http(api, path, data=None, timeout=10):
    req = urllib.request.Request(api + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--turbo", action="store_true", help="turbo model, 8 steps")
    ap.add_argument("--size", default="1024x1024", help="WxH (ignored with --edit: the edit graph renders about 1 MP)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--edit", help="input picture: switches to the edit graph")
    ap.add_argument("--api", default="http://127.0.0.1:8188")
    ap.add_argument("--input-dir", default=str(HERE / "input"), help="folder mounted as /data/input (used by --edit)")
    ap.add_argument("--output-dir", default=str(HERE / "output"), help="folder mounted as /data/output")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()

    graph_file = HERE / "workflows" / ("edit.json" if a.edit else "text-to-image.json")
    if not graph_file.exists():
        sys.exit(f"missing {graph_file}: run workflows/fetch-workflows.sh")
    graph = json.loads(graph_file.read_text())
    w, h = (int(x) for x in a.size.lower().split("x"))
    model, default_steps = MODELS[a.turbo]
    seed = a.seed if a.seed is not None else random.randrange(2**31)

    for node in graph.values():
        i, kind = node["inputs"], node["class_type"]
        if kind == "UNETLoader":
            i["unet_name"] = model
        elif kind == "TextEncodeQwenImage21":
            i["prompt"] = a.prompt
        elif kind == "EmptyLatentImage":
            i["width"], i["height"] = w, h
        elif kind == "KSampler":
            i["seed"], i["steps"] = seed, a.steps or default_steps
        elif kind == "SaveImage":
            i["filename_prefix"] = "qwen-image/" + time.strftime("%Y%m%d-%H%M%S")
        elif kind == "LoadImage":
            src = Path(a.edit).expanduser()
            Path(a.input_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy(src, Path(a.input_dir) / src.name)
            i["image"] = src.name

    t0 = time.time()
    pid = http(a.api, "/prompt", {"prompt": graph})["prompt_id"]
    while True:
        hist = http(a.api, f"/history/{pid}").get(pid)
        st = (hist or {}).get("status", {})
        if st.get("completed"):
            break
        if st.get("status_str") == "error":
            sys.exit("generation failed: " + json.dumps(st.get("messages", [])[-1:])[:600])
        if time.time() - t0 > a.timeout:
            sys.exit(f"no result after {a.timeout} s")
        time.sleep(1)
    for out in hist["outputs"].values():
        for img in out.get("images", []):
            print(Path(a.output_dir) / img["subfolder"] / img["filename"])
    print(f"{a.size}, seed {seed}, {'turbo' if a.turbo else 'full'}: {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
