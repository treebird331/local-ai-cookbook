# /gpu: swap the local model from a Hermes chat (retired, reference)

**Retired 2026-12-06.** I now run one model all the time, so I removed this command from my server. It ran there from July to December 2026. The files here are a cleaned-up copy you can install on your own [Hermes Agent](https://github.com/NousResearch/hermes-agent) gateway.

## At a glance

| | |
|---|---|
| What | A `/gpu` chat command (Telegram, Discord, any Hermes gateway platform) that swaps the model a local llama.cpp or vLLM server serves on `localhost:8080`, then points the chat session at the new model |
| Needs | A Hermes Agent git install (written against v0.23.6), one systemd `--user` unit per model, all serving on port 8080, one at a time |
| Files | `local_gpu_command.py` (gateway mixin), `commands.patch` (2 small hooks), `llm` (swap script), `llm_models.py` + `models.example.yaml` (model registry) |
| Status | Retired. `commands.patch` applies cleanly to a stock v0.23.6 checkout and the patched tree imports. `llm` and `llm_models.py` ran against the example registry; the generalized `llm` has not done a real swap |

## How it works

`/gpu coder` in a chat:

1. The gateway checks that `coder` is a role (`llm roles --json`) and that a model label in `config.yaml` matches it. It replies "Switching..." at once, and the rest runs in the background, so a multi-minute load never blocks other chats.
2. It runs `llm coder` with `LLM_VIA_GPU=1`. `llm` stops the other model units, starts `llama-coder`, and polls `/health` until the model answers (up to 6 minutes).
3. It resolves the role to a Hermes model label again, because config can change during a long load.
4. It switches the session through Hermes' own `/model` pipeline (`switch_model`). Then it reads the live context size from `/props` and applies it to the session only.
5. It re-routes every other session already on `localhost:8080`, so no chat keeps talking to a model that is gone. Each session gets a one-line note telling the model it was switched.
6. It saves the new route as the global default in `config.yaml`, so it survives a gateway restart.
7. It compares the served model id with the selection, then replies with the serving model, its context and how many sessions it re-routed.

`/gpu status` prints `llm status`. `/gpu local` loads the registry default.

### Roles and labels

A role is the text before ` (` in a model's Hermes label, lower-cased. The label `Coder (Example 30B Q6, llama.cpp)` has the role `coder`. The gateway matches with `label.lower().startswith(f"{role} (")`.

The trailing ` (` is load-bearing. Without it, the role `coder` would also match `Coder-meta (...)` and take over the wrong model. `llm_models.py check-config ~/.hermes/config.yaml` fails on a role that matches no label or more than one. Run it after every config change.

### The self-eviction guard

Hermes thinks with the model on port 8080. If the agent runs `llm coder` from its own terminal tool, it stops its own backend in the middle of a turn: the next call hits a dead port, and the agent cannot recover by itself. `llm` refuses any swap whose caller is inside the Hermes gateway process tree. The two exceptions:
- `LLM_VIA_GPU=1`: set by the `/gpu` handler, because the user asked for the swap.
- `LLM_FORCE=1`: manual use over SSH.

## Requirements

- Hermes Agent installed from git (`~/.hermes/hermes-agent`). Written against v0.23.6. On other versions check that the two hooks in `commands.patch` still apply.
- One systemd `--user` unit per model. Each runs a server with an OpenAI-compatible API on `localhost:8080`. Give the units mutual `Conflicts=` so starting one stops the others.
- One `custom_providers` entry in `~/.hermes/config.yaml` pointing at `http://localhost:8080/v1`, with one model label per registry model.
- Python 3.9+ with PyYAML for `llm_models.py`; `curl`, `ss` and `systemctl` for `llm`.

## Install

1. Registry: copy `models.example.yaml` to `~/.config/gpu-switch/models.yaml`. List your models, each with a `label` (exactly as in `config.yaml`), a `unit`, a `context` and a `summary`, and set `default:`.
2. Scripts: copy `llm` and `llm_models.py` to `~/.local/bin/` and make them executable. Then try `llm status` and `llm roles --json`.
3. Labels: name each model under `custom_providers[].models` in `config.yaml` as `<Role> (<description>)`, for example `Coder (Example 30B Q6, llama.cpp)`. Stop the gateway before you edit `config.yaml` and start it afterwards. The gateway rewrites the file while it runs.
4. Check: `llm_models.py check-config ~/.hermes/config.yaml` must print `OK`.
5. Gateway code: in `~/.hermes/hermes-agent`, copy `local_gpu_command.py` to `gateway/` and apply the hooks:

   ```bash
   cd ~/.hermes/hermes-agent
   cp /path/to/local_gpu_command.py gateway/
   patch -p1 --dry-run < /path/to/commands.patch && patch -p1 < /path/to/commands.patch
   ```

6. Restart the gateway from a shell outside Hermes. Restarting from inside a Hermes turn kills the turn that runs the command. `/gpu` then appears in the platform's command menu.

A `hermes update` can conflict with or drop local changes to tracked files. Re-apply step 5 after each update, or keep the two files as a patch set and test it against each new release before you upgrade.

## Use

```text
/gpu                 usage, with every role and what it is
/gpu status          which unit runs and what :8080 serves
/gpu local           load the registry default and switch to it
/gpu coder           load the model with role `coder` and switch to it
```

A swap takes as long as the model load: from seconds to a few minutes for large models.

## Troubleshooting

| Reply or symptom | Cause and fix |
|---|---|
| `No custom_providers model label starting with Coder (` | The label lacks the ` (` suffix or is spelled differently from the registry. Run `llm_models.py check-config`. |
| `GPU switch to coder failed (exit 3)` | `llm` refused. If the gateway did not set `LLM_VIA_GPU=1`, check that `_run_llm_cli` is the code path in use. |
| `GPU unit switched ... but model re-route was blocked` | The gateway runs older code than the checkout on disk (after a `git pull`). Restart the gateway. |
| `Served model ... does not match selected` | The unit started a different model than its label says. Check the unit's `ExecStart` and the server's `--alias`. |
| The agent itself ran `llm coder` and stalled | Expected refusal: the agent must ask the user to run `/gpu`. For a one-off job on another model, swap, run and restore from a detached process instead. |

## What I removed from my version

The original read GPU card detection from a second registry file (my server takes one of two cards), refused models that do not run on the installed card, and refused swaps while long benchmark jobs owned the GPU. Those parts are specific to my machine and are not in these files.

## Sources and credits

- [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT). The handler reuses Hermes' own model-switch pipeline (`hermes_cli.model_switch.switch_model`, session overrides, agent cache eviction).
- Code here: MIT, see [LICENSE-CODE](../../LICENSE-CODE). Text: CC BY 4.0, see [LICENSE](../../LICENSE).
