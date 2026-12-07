#!/usr/bin/env python3
"""llm_models.py: the model registry behind `llm` and Hermes' /gpu (Python 3.9+, PyYAML).

  llm_models.py units                    every model's systemd --user unit
  llm_models.py ids                      model ids (= `llm` targets)
  llm_models.py get ID FIELD             one field of a model (label, unit, context, summary)
  llm_models.py default [--label]        the default model's id (or its Hermes label)
  llm_models.py roles [--json]           /gpu roles; --json is what the gateway mixin reads
  llm_models.py byunit UNIT              the model id a unit serves (exit 1 if none)
  llm_models.py check-config CONFIG      every role resolves to exactly one label in Hermes' config.yaml

Registry: $LLM_MODELS_YAML, else ~/.config/gpu-switch/models.yaml (see models.example.yaml).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

LOCAL = "local"   # `/gpu local` and `llm local` = the registry default


def load() -> dict:
    path = Path(os.environ.get("LLM_MODELS_YAML", Path.home() / ".config" / "gpu-switch" / "models.yaml"))
    reg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = reg.get("models") or {}
    if not models or reg.get("default") not in models:
        sys.exit(f"llm_models: {path}: needs models: and a default: that names one of them")
    return reg


def role(label: str) -> str:
    """A label's /gpu role: the text before " (", lower-cased."""
    return label.split(" (", 1)[0].strip().lower()


def resolve(role_name: str, labels: list[str]) -> list[str]:
    """Labels a role matches. The trailing " (" is load-bearing: without it `fast` would also match
    `Fast-meta (...)`."""
    prefix = f"{role_name} (".lower()
    return [lbl for lbl in labels if lbl.lower().startswith(prefix)]


def hermes_labels(config_path: str) -> list[str]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    labels = []
    for entry in cfg.get("custom_providers") or []:
        if isinstance(entry, dict) and isinstance(entry.get("models"), dict):
            labels += [str(k).strip() for k in entry["models"]]
    return labels


def check_config(reg: dict, config_path: str) -> list[str]:
    labels = hermes_labels(config_path)
    problems = []
    seen: dict[str, str] = {}
    for mid, m in reg["models"].items():
        r = role(m["label"])
        if r in seen:
            problems.append(f"models.{mid}: role {r!r} also used by {seen[r]}")
        seen[r] = mid
        if r == LOCAL:
            problems.append(f"models.{mid}: role 'local' is reserved for the default")
    want = reg["models"][reg["default"]]["label"]
    if want not in labels:
        problems.append(f"/gpu local: default label {want!r} is not in custom_providers — the role is dead")
    for r in seen:
        hits = resolve(r, labels)
        if not hits:
            problems.append(f"/gpu {r}: no label matches '{r} (' — the role is dead")
        elif len(hits) > 1:
            problems.append(f"/gpu {r}: ambiguous, matches {hits}")
    return problems


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    reg = load()
    models = reg["models"]
    cmd, rest = argv[0], argv[1:]
    if cmd == "units":
        print("\n".join(m["unit"] for m in models.values()))
    elif cmd == "ids":
        print("\n".join(models))
    elif cmd == "get" and len(rest) == 2:
        if rest[0] not in models or rest[1] not in models[rest[0]]:
            return 1
        print(models[rest[0]][rest[1]])
    elif cmd == "default":
        print(models[reg["default"]]["label"] if "--label" in rest else reg["default"])
    elif cmd == "roles":
        roles = {role(m["label"]): {"id": mid, "label": m["label"], "unit": m["unit"], "summary": m.get("summary", "")}
                 for mid, m in models.items()}
        if "--json" in rest:
            info = {"default": reg["default"], "default_label": models[reg["default"]]["label"],
                    "roles": {LOCAL: {}, **roles}}
            print(json.dumps(info, ensure_ascii=False))
        else:
            print("\n".join([LOCAL, *roles]))
    elif cmd == "byunit" and len(rest) == 1:
        hit = [mid for mid, m in models.items() if m["unit"] == rest[0]]
        if not hit:
            return 1
        print(hit[0])
    elif cmd == "check-config" and len(rest) == 1:
        problems = check_config(reg, rest[0])
        for p in problems:
            print(p)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    else:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
