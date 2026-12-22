#!/usr/bin/env python3
"""Write the model's own chat template, with one default changed, for llama-server --chat-template-file.

    python3 make-template.py models/Muse-Glimmer-1.5-30B-IQ4_XS.gguf models/glimmer15.jinja

WHY: the model always thinks; its efforts are low, medium, high and xhigh. llama.cpp b13489 turns
reasoning_effort "none" (or "off") into enable_thinking=false and sends no effort, and the template's own
default is then xhigh: a client that asks for no thinking gets the most. The changed default makes it low.
Every request that names an effort, and every request without one, renders exactly as before.
Stdlib only: it reads the template from the GGUF header.
"""
import struct
import sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
OLD = "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\n"
NEW = """{#- Local change (one default): the server turns reasoning_effort "none"/"off" into enable_thinking=false without an
    effort, and the original default then selects xhigh, the most thinking. Thinking off now means low. -#}
{%- set thinking_off = enable_thinking is defined and not enable_thinking -%}
{%- set reasoning_effort = reasoning_effort | default('low' if thinking_off else 'xhigh', true) -%}
"""


def chat_template(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        _version, _tensors, keys = struct.unpack("<IQQ", f.read(20))

        def string():
            return f.read(struct.unpack("<Q", f.read(8))[0])

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item, count = struct.unpack("<IQ", f.read(12))
                if item == 8:
                    for _ in range(count):
                        string()
                else:
                    f.seek(SIZE[item] * count, 1)
                return None
            return f.read(SIZE[kind])

        for _ in range(keys):
            key = string().decode()
            data = value(struct.unpack("<I", f.read(4))[0])
            if key == "tokenizer.chat_template":
                return data.decode("utf-8")
    sys.exit("no tokenizer.chat_template in this file")


if len(sys.argv) != 3:
    sys.exit(__doc__)
text = chat_template(sys.argv[1])
if text.count(OLD) != 1:
    sys.exit("the template differs from the one this change was written for: check it by hand")
with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.write(text.replace(OLD, NEW))
print("wrote", sys.argv[2])
