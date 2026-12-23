#!/usr/bin/env python3
"""Write the model's own chat template, with one behaviour changed, for llama-server --chat-template-file.

    python3 make-template.py models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf models/model.jinja

WHY: the model's efforts are low, high and max. The stock template takes reasoning_effort and defaults to high.
llama.cpp turns a top-level reasoning_effort "none" or "off" into enable_thinking=false and sends no effort; the
stock template ignores enable_thinking, so a client that asks for no thinking gets high. The changed block makes
none/off and enable_thinking=false mean low (the least effort). Every request that names low, high or max, and every
request without an effort, renders exactly as before.
Stdlib only: it reads the template from the GGUF header, never the tensors.
"""
import struct
import sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
OLD = """            {%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
"""
NEW = """            {#- Local change (one behavior): none/off and thinking disabled (enable_thinking false) mean low; the stock
                template silently rendered them as high. An explicit low/high/max is untouched. -#}
            {%- set effort_none = reasoning_effort is defined and reasoning_effort in ['none', 'off'] -%}
            {%- set thinking_off = effort_none or (enable_thinking is defined and not enable_thinking) -%}
            {%- set effort = reasoning_effort | default('low' if thinking_off else 'high', true) -%}
            {%- if effort_none -%}{%- set effort = 'low' -%}{%- endif -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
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
    sys.exit(f"no tokenizer.chat_template in {path}")


if len(sys.argv) != 3:
    sys.exit(__doc__)
text = chat_template(sys.argv[1])
if text.count(OLD) != 1:
    sys.exit("the template differs from the one this change was written for: check it by hand")
with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.write(text.replace(OLD, NEW))
print("wrote", sys.argv[2])
