# Workflows

Two ComfyUI API-format graphs: `text-to-image.json` and `edit.json` (text-to-image and image edit; the edit graph adds a
`LoadImage` node and a `QwenImage21Cache` node).

They are not stored in this repository. They are the MIT-licensed graphs of
[hygurlabs/qwen-image-2.1-intel-arc](https://github.com/hygurlabs/qwen-image-2.1-intel-arc) (copyright 2026 Hygur Lab), which in turn
credits [alesha-pro/tools](https://github.com/alesha-pro/tools/tree/main/qwen-image-2.1) for the original graph structure. The graphs I run are
byte-identical to that repository's `workflows/api/` files at commit `facb2b5066c37dad1d5ee39c42a001aba8684137` (compared 2026-12-03).
The saved graphs name the INT8 model file; `../generate.py` writes the bf16 file name into the model loader at run time. The same two files run on the Arc Pro B70 recipe.

```bash
./fetch-workflows.sh     # downloads both files here and verifies sha256
```

| File | sha256 |
|---|---|
| `text-to-image.json` | `965b5733c9ae459426ab4cc4a5027a9cc14883a37fbb966926b688d18c4b752b` |
| `edit.json` | `12feab829b69f1d21f2bf525c4a3afc7a20a4d38a0cf9e3af783273ddd37a3ef` |

The downloaded files are git-ignored: this folder's `.json` files are not part of the repository. `../generate.py` fills in the prompt, size,
seed, steps and model file name at run time.
