#!/usr/bin/env python3
"""Doc checks for the cookbook (stdlib only). Exit 1 and list problems if any check fails.

Checks:
  1. Relative markdown links resolve to a file or directory in the repo.
  2. Every recipe README has the required sections, in order, and every expected recipe exists.
  3. No private details: absolute home paths, IPv4 other than loopback/any, emails, private terms.
  4. Every ComfyUI custom node file carries a GPL-3.0 SPDX header (nodes adapt or patch GPL-3.0 ComfyUI code).
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".py", ".sh", ".yml", ".yaml", ".service", ".json", ".txt", ".patch", ".cff", ""}
SKIP_DIRS = {".git", "models", "model", "output", "input", "state", "patches", "__pycache__"}
# LICENSE files are third-party legal text (CC BY 4.0): exempt from the privacy scan only.
PRIVACY_EXEMPT = {"LICENSE"}

REQUIRED_SECTIONS = [
    "## At a glance",
    "## Requirements",
    "## Model",
    "## Step 0: download",
    "## Step 1: build",
    "## Step 2: run",
    "## Step 3: use it",
    "## Expected results",
    "## Tried and rejected",
    "## Troubleshooting",
    "## Sources and credits",
]

CARD_DIRS = ["arc-pro-b70", "quadro-rtx-8000", "rtx-pro-4500", "rtx-5080"]
# Every card folder must hold these recipe folders (name, or None where that card has no such recipe).
EXPECTED_RECIPES = {
    "arc-pro-b70": ["qwen3.8-27b-gptq-int4-vllm", "gemma-4-31b-q6-llamacpp-sycl", "qwen4-35b-a3b-mlx-q4-tensorfold", "qwen-image-2.1", "minimax-h3-image", "minimax-h3-video"],
    "quadro-rtx-8000": ["inkling-2-mini-q4-llamacpp", "qwen3.8-27b-q6-llamacpp", "qwen4-35b-a3b-q5-llamacpp", "muse-glimmer-1.5-30b-iq4xs-llamacpp", "mistral-5-nano-mxfp4-llamacpp", "qwen-image-2.1", "minimax-h3-image", "minimax-h3-video"],
    "rtx-pro-4500": ["qwen4-35b-a3b-nvfp4-basalt", "mistral-5-nano-mxfp4-basalt", "muse-glimmer-1.5-30b-nvfp4-basalt"],
    "rtx-5080": ["qwen4-35b-a3b-nvfp4-basalt", "mistral-5-nano-mxfp4-basalt", "muse-glimmer-1.5-30b-stq3-basalt"],
}

# Version strings that look like IPv4 but are not.
IPV4_ALLOWED = {"127.0.0.1", "0.0.0.0", "0.1.12.3"}

# Private terms (names, network and project names) are deliberately NOT stored in this public file, not even
# encoded: any encoding here would publish them. The check reads a local list kept outside the repository, one
# regular expression per line ('#' starts a comment). CI has no such list, so there only the generic checks run.
PRIVATE_TERMS_FILE = Path(os.environ.get("COOKBOOK_PRIVATE_TERMS")
                          or Path.home() / ".config" / "local-ai-cookbook" / "private-terms.txt")
PRIVATE_TERMS = [r"\[\["]   # wiki links copied from private notes
HAVE_LOCAL_TERMS = PRIVATE_TERMS_FILE.is_file()
if HAVE_LOCAL_TERMS:
    PRIVATE_TERMS += [t.strip() for t in PRIVATE_TERMS_FILE.read_text(encoding="utf-8").splitlines()
                      if t.strip() and not t.lstrip().startswith("#")]

HOME_PATH = re.compile(r"(?:/home/|/Users/|/root/)[A-Za-z0-9._-]+")
IPV4 = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w.]*\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^(```|~~~)")


def files():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.suffix in TEXT_SUFFIXES:
            yield p


def prose_lines(text):
    """Yield (line number, line) outside fenced code blocks."""
    fenced = False
    for n, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        if not fenced:
            yield n, line


def check_links(path, text, errors):
    if path.suffix != ".md":
        return
    for n, line in prose_lines(text):
        line = re.sub(r"`[^`]*`", "", line)
        for target in LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            rel = target.split("#", 1)[0]
            if rel and not (path.parent / rel).exists():
                errors.append(f"{path.relative_to(ROOT)}:{n}: broken link {target}")


def recipes():
    return sorted(p for card in CARD_DIRS for p in ROOT.glob(f"{card}/*/README.md"))


def check_expected(errors):
    for card, names in EXPECTED_RECIPES.items():
        for name in names:
            if not (ROOT / card / name / "README.md").is_file():
                errors.append(f"{card}/{name}/README.md: expected recipe is missing")
        found = {p.parent.name for p in (ROOT / card).glob("*/README.md")}
        for extra in sorted(found - set(names)):
            errors.append(f"{card}/{extra}: recipe is not listed in EXPECTED_RECIPES in tools/check_docs.py")


def check_node_licences(errors):
    for p in sorted(ROOT.glob("*/*/nodes/*/__init__.py")):
        head = "\n".join(p.read_text(encoding="utf-8").splitlines()[:3])
        if "SPDX-License-Identifier: GPL-3.0-only" not in head:
            errors.append(f"{p.relative_to(ROOT)}: custom node without a GPL-3.0-only SPDX header in the first 3 lines")


def check_sections(path, text, errors):
    headings = [l.rstrip() for l in text.splitlines() if l.startswith("#")]
    if not headings or not headings[0].startswith("# "):
        errors.append(f"{path.relative_to(ROOT)}: first heading must be an H1 title")
    pos = 0
    for want in REQUIRED_SECTIONS:
        for i in range(pos, len(headings)):
            if headings[i].startswith(want):
                pos = i + 1
                break
        else:
            errors.append(f"{path.relative_to(ROOT)}: missing or out-of-order section '{want}'")


def check_privacy(path, text, errors):
    if path.name in PRIVACY_EXEMPT and path.parent == ROOT:
        return
    for n, line in enumerate(text.splitlines(), 1):
        where = f"{path.relative_to(ROOT)}:{n}"
        if HOME_PATH.search(line):
            errors.append(f"{where}: absolute home path")
        for m in IPV4.finditer(line):
            ip = ".".join(m.groups())
            if ip not in IPV4_ALLOWED and all(int(g) <= 255 for g in m.groups()):
                errors.append(f"{where}: IPv4 address {ip}")
        if EMAIL.search(line):
            errors.append(f"{where}: email address")
        low = line.lower()
        for term in PRIVATE_TERMS:
            if term == PRIVATE_TERMS[0] and path.name == "check_docs.py":   # its own link regex contains a double bracket
                continue
            if re.search(term, low):
                errors.append(f"{where}: private term matching /{term}/")


def main():
    errors = []
    for p in files():
        text = p.read_text(encoding="utf-8")
        check_links(p, text, errors)
        check_privacy(p, text, errors)
    found = recipes()
    check_expected(errors)
    check_node_licences(errors)
    if not found:
        errors.append("no recipe READMEs found under the card folders")
    for p in found:
        text = p.read_text(encoding="utf-8")
        check_sections(p, text, errors)
    if errors:
        print("\n".join(errors))
        print(f"\nFAILED: {len(errors)} problem(s)")
        return 1
    print(f"OK: {len(found)} recipes, all checks passed")
    if not HAVE_LOCAL_TERMS:
        print("note: no local private-term list; checked wiki links only (expected in CI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
