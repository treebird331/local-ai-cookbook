"""/gpu: swap the model that a llama.cpp (or vLLM) server on localhost:8080 serves, from a Hermes chat.

A Hermes Agent gateway mixin. `/gpu <role>` runs `llm <role>` (a systemd-unit swap script, see `llm`),
waits for the new model to load, then re-routes the current session, and every other session already on
:8080, to the matching `custom_providers` model label in Hermes' config.yaml. `/gpu status` prints
`llm status`.

Integration (see README.md): copy this file to `gateway/local_gpu_command.py` in a Hermes git checkout and
apply `commands.patch` (a CommandDef plus this mixin in GatewayRunner's bases). Written against Hermes Agent
v0.23.6; retired by its author in favour of a single always-on model, kept as a reference.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from agent.i18n import t
from gateway.platforms.base import MessageEvent
from hermes_cli.config import clear_model_endpoint_credentials

logger = logging.getLogger("gateway.run")

# Local GPU model switcher (systemd user units via ~/.local/bin/llm).
# One llama.cpp or vLLM engine owns localhost:8080; /gpu swaps the unit and
# re-routes the current Hermes session to the matching custom provider.
_LLM_BIN = Path(os.environ.get("GPU_SWITCH_LLM_BIN", Path.home() / ".local" / "bin" / "llm"))
_GPU_LOAD_TIMEOUT_S = 360.0
_LOCAL_LLAMA_MODELS_URL = "http://localhost:8080/v1/models"
_LOCAL_LLAMA_BASE_URL = "http://localhost:8080/v1"
_LOCAL_LLAMA_PROPS_URLS = (
    "http://localhost:8080/v1/props",
    "http://localhost:8080/props",
)
_LOCAL_LLAMA_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_LOCAL_LLAMA_PORT = 8080
# Roles come from the model registry through `llm roles --json` (one role per model: its Hermes label's text
# before " (", lower-cased), so adding or retiring a model never edits this file. A role resolves to the
# custom_providers model label for which label.lower().startswith(f"{role} (") holds; the trailing " (" is
# load-bearing, because without it a role could prefix-match an unrelated label that shares its start
# (`fast` would also match `Fast-meta (...)`). `local` is special: it means the registry's default model
# and resolves by exact label.
_GPU_ROLES_FALLBACK = ("local",)   # only if `llm roles --json` fails
_ROLES_CACHE: dict = {}


def _gpu_roles_info() -> dict:
    """`llm roles --json`, cached for 60 s: {card, default, default_label, roles: {role: {id,label,unit,cards,summary}}}."""
    now = time.monotonic()
    if _ROLES_CACHE.get("at") and now - _ROLES_CACHE["at"] < 60:
        return _ROLES_CACHE["info"]
    try:
        out = subprocess.run([str(_LLM_BIN), "roles", "--json"], capture_output=True, text=True, timeout=15).stdout
        info = json.loads(out)
        if not isinstance(info.get("roles"), dict) or not info["roles"]:
            raise ValueError("no roles")
    except Exception as exc:  # noqa: BLE001 - fall back, never break /gpu
        logging.getLogger(__name__).warning("/gpu: llm roles --json failed (%s); using fallback roles", exc)
        info = {"roles": {r: {} for r in _GPU_ROLES_FALLBACK}, "default_label": None, "card": "unknown"}
    _ROLES_CACHE.update(at=now, info=info)
    return info


def _gpu_roles() -> tuple:
    return tuple(_gpu_roles_info()["roles"])


def _gpu_usage() -> str:
    info = _gpu_roles_info()
    lines = [
        f"Usage: `/gpu {{{'|'.join(_gpu_roles())}|status}}`",
        "  `/gpu status` — which card and local model are loaded",
        f"  `/gpu local` — this card's default model ({info.get('default_label') or 'see /gpu status'})",
    ]
    for role, r in info["roles"].items():
        if role == "local" or not r:
            continue
        where = ", ".join(r.get("cards") or [])
        lines.append(f"  `/gpu {role}` — " + (f"{where}: " if where else "") + str(r.get("summary", "")))
    lines += [
        "Models, units and the default come from the registry (models.yaml, `llm roles --json`).",
        "Bare `/model` does not swap the GPU; use `/gpu` for local backends.",
    ]
    return "\n".join(lines)


def _is_local_llama_base_url(base_url: str) -> bool:
    """True when *base_url* points at the shared local LLM :8080 endpoint."""
    from urllib.parse import urlparse

    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"//{raw}")
    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in _LOCAL_LLAMA_HOSTS:
        return False
    port = parsed.port
    if port is None:
        # http defaults to 80 / https to 443 — neither is our local LLM port.
        return False
    return int(port) == _LOCAL_LLAMA_PORT


def _served_matches_selected(served: str, model: str = "", provider_name: str = "") -> bool:
    """True when the served label corresponds to the selected model/provider.

    Case-insensitive substring match: the full model/provider name, or any
    non-trivial token of either, must appear in the served id.
    """
    s = (served or "").strip().lower()
    if not s:
        return True  # no signal → treat as match (caller stays silent)
    model_l = (model or "").strip().lower()
    prov_l = (provider_name or "").strip().lower()
    if model_l and model_l in s:
        return True
    if s and model_l and s in model_l:
        return True
    if prov_l and prov_l in s:
        return True
    for token in re.split(r"[/_\-\s.:()]+", model_l):
        if len(token) >= 4 and token in s:
            return True
    for token in re.split(r"[/_\-\s.:()]+", prov_l):
        if len(token) >= 4 and token in s:
            return True
    return False


def _config_context_length_value(cfg: Optional[dict] = None) -> Optional[int]:
    """Read ``model.context_length`` from a gateway config dict (or load it)."""
    try:
        if cfg is None:
            from gateway.run import _load_gateway_config

            cfg = _load_gateway_config() or {}
        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        if not isinstance(model_cfg, dict):
            return None
        raw = model_cfg.get("context_length")
        if raw is None:
            return None
        val = int(raw)
        return val if val > 0 else None
    except Exception:
        return None


def _model_switch_skew_guard() -> Optional[str]:
    """Refuse a model switch when the gateway is running stale code.

    A long-lived gateway holds its modules in memory from boot. If the checkout
    changed underneath it (e.g. a manual ``git pull``), switching models can hit
    a first-time lazy import on a new code path and crash on a stale cached
    dependency — the cryptic ``cannot import name 'env_float' from 'utils'``.
    Detect the drift and tell the user to restart instead.

    Intentionally scoped to model switching — the known, highest-risk trigger.
    Any first-time lazy import on a stale process is technically exposed; we
    don't guard every import site, only this one.
    """
    from gateway.code_skew import detect_code_skew

    skew = detect_code_skew()
    if not skew:
        return None
    boot_rev, disk_rev = skew
    return t(
        "gateway.model.error_prefix",
        error=(
            f"This gateway is running code from {boot_rev} but the checkout on "
            f"disk is now {disk_rev}. Switching models would risk a stale-module "
            f"crash — restart the gateway to load the new code: hermes gateway restart"
        ),
    )


async def _repersist_switch_system_prompt(sess_db, agent, session_id) -> None:
    """Re-persist the system prompt after an in-place model switch.

    ``switch_model()`` deliberately nulls ``sessions.system_prompt`` (via
    ``hermes_state.update_session_billing_route`` — the cached snapshot embeds a
    stale ``Model:``/``Provider:`` header), and the gateway switch path only
    restores the ``model`` column with ``update_session_model``. Without also
    rebuilding + persisting the prompt, the next turn reads a NULL system prompt
    (``conversation_loop`` "is null; rebuilding from scratch") and reprocesses
    the entire context uncached — a 300s+ prefix-cache miss on a long session.
    Mirrors ``tui_gateway.server._persist_live_session_system_prompt``.
    """
    if sess_db is None or agent is None or not session_id:
        return
    if not hasattr(agent, "_build_system_prompt") or not hasattr(
        sess_db, "update_system_prompt"
    ):
        return
    try:
        prompt = agent._build_system_prompt(None)
        agent._cached_system_prompt = prompt
        await sess_db.update_system_prompt(session_id, prompt)
    except Exception as exc:
        logger.debug("Failed to re-persist system prompt after model switch: %s", exc)


class LocalGpuCommandMixin:
    """/gpu handler; mixed into GatewayRunner (first in its bases)."""

    _LOCAL_GPU_COMMANDS = ("gpu",)

    def _gateway_idle_command_handlers(self):
        # Extends the upstream idle table instead of editing its tuple, so an
        # upstream reshuffle of _IDLE_COMMANDS cannot drop these.
        table = super()._gateway_idle_command_handlers()
        table.update(self._command_handler_table(self._LOCAL_GPU_COMMANDS))
        return table


    async def _handle_gpu_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /gpu — one-shot local GPU slot switch + session re-route.

        Usage:
          /gpu status         — run ``llm status`` and reply with output
          /gpu <role>         — swap in that model (``local`` = the registry default),
                                then re-route this session to it (same path as
                                /model for custom providers)

        Authorization uses the same slash-access gate as every other gateway
        command (``_check_slash_access`` at dispatch). The switch itself is
        async so a multi-minute model load does not block the event loop.
        """
        raw = (event.get_command_args() or "").strip().lower()
        if not raw:
            return _gpu_usage()

        # First token only — never pass free-form user input to the binary.
        role = raw.split()[0].strip().lstrip("/")
        if role == "status":
            code, output = await self._run_llm_cli("status", timeout=30.0)
            body = (output or "").strip() or "(no output)"
            if code != 0:
                return f"❌ `llm status` failed (exit {code}):\n```\n{body}\n```"
            return f"```\n{body}\n```"

        if role not in _gpu_roles():
            return _gpu_usage()

        # Resolve the matching custom_provider up front so we fail fast
        # before kicking off a multi-minute model load.
        match_err = self._resolve_gpu_role(role)
        if isinstance(match_err, str):
            return match_err

        source = await asyncio.to_thread(
            self._normalize_source_for_session_key, event.source
        )
        session_key = self._session_key_for_source(source)
        event_message_id = self._reply_anchor_for_event(event)

        _task = asyncio.create_task(
            self._run_gpu_switch(
                role=role,
                source=source,
                session_key=session_key,
                event_message_id=event_message_id,
            )
        )
        bg = getattr(self, "_background_tasks", None)
        if bg is not None:
            bg.add(_task)
            _task.add_done_callback(bg.discard)

        return (
            f"⏳ Switching GPU to **{role}**… "
            f"(model load can take a couple of minutes)"
        )

    def _resolve_gpu_role(self, role: str):
        """Return ``(provider_entry, model_label, custom_provs, user_provs)`` or an error str.

        ``local`` resolves to the registry default's exact label; any other role to the
        ``custom_providers[].models`` label that starts with ``"<Role> ("`` in config.yaml.
        """
        from gateway.run import _load_gateway_config

        if role not in _gpu_roles():
            return _gpu_usage()

        role_label = "-".join(p.capitalize() for p in role.split("-"))

        user_provs = None
        custom_provs = None
        try:
            cfg = _load_gateway_config() or {}
            user_provs = cfg.get("providers")
            try:
                from hermes_cli.config import get_compatible_custom_providers

                custom_provs = get_compatible_custom_providers(cfg)
            except Exception:
                custom_provs = cfg.get("custom_providers")
        except Exception as exc:
            logger.warning("Failed to load config for /gpu: %s", exc)
            return (
                "❌ Could not load gateway config to resolve the "
                f"**{role}** GPU slot."
            )

        entries = custom_provs if isinstance(custom_provs, list) else []
        prefix = f"{role} (".lower()
        # `local` = the installed card's default (registry), matched by exact label.
        exact = _gpu_roles_info().get("default_label") if role == "local" else None
        matched = None
        model_label = None
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            models = entry.get("models")
            if isinstance(models, dict):
                for label in models.keys():
                    if (str(label).strip() == exact) if exact else str(label).strip().lower().startswith(prefix):
                        matched = entry
                        model_label = str(label).strip()
                        break
            if matched is not None:
                break
            name = str(entry.get("name") or "")
            if not exact and name.lower().startswith(prefix):
                ml = str(entry.get("model") or entry.get("default_model") or name).strip()
                if ml:
                    matched = entry
                    model_label = ml
                    break

        if matched is None or not model_label:
            return (
                f"❌ No `custom_providers` model label starting with "
                f"**{role_label} (** in config.yaml for `/gpu {role}`.\n"
                f"Label the model that should own this slot "
                f"`{role_label} (Model Name)` under a "
                f"`custom_providers:` entry's `models:` map, then retry."
            )
        return matched, model_label, custom_provs, user_provs

    async def _run_llm_cli(
        self, *args: str, timeout: float = 30.0
    ) -> tuple[int, str]:
        """Run ``~/.local/bin/llm`` with fixed argv (never shell=True).

        Sets ``LLM_VIA_GPU=1`` so ``llm``'s self-eviction guard allows the swap.
        This is the deliberate, user-initiated ``/gpu`` path; the agent's own
        ``terminal`` tool does NOT go through here, so it stays guarded.
        """
        if not _LLM_BIN.is_file():
            return 127, f"llm binary not found at {_LLM_BIN}"
        try:
            proc = await asyncio.create_subprocess_exec(
                str(_LLM_BIN),
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "LLM_VIA_GPU": "1"},
            )
        except FileNotFoundError:
            return 127, f"llm binary not found at {_LLM_BIN}"
        except OSError as exc:
            return 126, f"failed to exec {_LLM_BIN}: {exc}"

        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return 124, f"llm {' '.join(args)} timed out after {int(timeout)}s"

        text = (stdout or b"").decode("utf-8", errors="replace")
        return int(proc.returncode or 0), text

    @staticmethod
    def _tail_lines(text: str, n: int = 15) -> str:
        lines = (text or "").splitlines()
        return "\n".join(lines[-n:]) if lines else "(no output)"

    @staticmethod
    def _fetch_local_llama_serving_info() -> tuple[str, Optional[int]]:
        """Return ``(model_id, n_ctx)`` from the local llama.cpp /v1/models endpoint.

        On any failure returns ``("", None)``. Timeout ~3s. Never raises.
        """
        import json
        import urllib.error
        import urllib.request

        try:
            req = urllib.request.Request(_LOCAL_LLAMA_MODELS_URL, method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list) or not data:
                return "", None
            entry = data[0] if isinstance(data[0], dict) else {}
            model_id = str(entry.get("id") or "").strip()
            meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
            n_ctx = meta.get("n_ctx")
            if n_ctx is None:
                n_ctx = meta.get("context_length") or entry.get("context_length")
            try:
                n_ctx_i = int(n_ctx) if n_ctx is not None else None
            except (TypeError, ValueError):
                n_ctx_i = None
            if n_ctx_i is not None and n_ctx_i <= 0:
                n_ctx_i = None
            return model_id, n_ctx_i
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            pass
        except Exception:
            logger.debug("Failed to query local /v1/models", exc_info=True)
        return "", None

    @staticmethod
    def _fetch_local_llama_model_label() -> str:
        """Return ``name (ctx N)`` from the local llama.cpp /v1/models endpoint."""
        model_id, n_ctx = LocalGpuCommandMixin._fetch_local_llama_serving_info()
        if model_id and n_ctx is not None:
            return f"{model_id}  (ctx {n_ctx})"
        return model_id or ""

    @staticmethod
    def _probe_local_llama_live_context(
        model: str = "",
        base_url: str = _LOCAL_LLAMA_BASE_URL,
    ) -> Optional[int]:
        """Probe the live llama.cpp context window (~3s). Prefer /v1/props ``n_ctx``.

        Order: tight urllib /v1/props (3s) → /v1/models meta → optional
        ``fetch_endpoint_model_metadata`` (reuse, may be cached). Never raises;
        returns None on any failure.
        """
        import json
        import urllib.error
        import urllib.request

        # 1) Tight /v1/props probe — authoritative llama.cpp allocated n_ctx.
        for url in _LOCAL_LLAMA_PROPS_URLS:
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=3) as resp:
                    props = json.loads(resp.read().decode("utf-8", errors="replace"))
                if not isinstance(props, dict):
                    continue
                gen = props.get("default_generation_settings") or {}
                n_ctx = gen.get("n_ctx") if isinstance(gen, dict) else None
                if n_ctx is None:
                    n_ctx = props.get("n_ctx")
                if n_ctx is not None:
                    val = int(n_ctx)
                    if val > 0:
                        return val
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                continue
            except Exception:
                logger.debug("local /props probe failed for %s", url, exc_info=True)

        # 2) /v1/models meta (same source as the label helper).
        _, n_ctx = LocalGpuCommandMixin._fetch_local_llama_serving_info()
        if n_ctx is not None and n_ctx > 0:
            return n_ctx

        # 3) model_metadata helper (may hit a short-TTL in-process cache).
        try:
            from agent.model_metadata import fetch_endpoint_model_metadata

            meta = fetch_endpoint_model_metadata(
                base_url or _LOCAL_LLAMA_BASE_URL,
                force_refresh=False,
            )
            if isinstance(meta, dict) and meta:
                model_l = (model or "").strip().lower()
                if model_l:
                    for key, entry in meta.items():
                        if not isinstance(entry, dict):
                            continue
                        if model_l in str(key).lower() or str(key).lower() in model_l:
                            ctx = entry.get("context_length")
                            if isinstance(ctx, int) and ctx > 0:
                                return ctx
                for entry in meta.values():
                    if not isinstance(entry, dict):
                        continue
                    ctx = entry.get("context_length")
                    if isinstance(ctx, int) and ctx > 0:
                        return ctx
        except Exception:
            logger.debug("fetch_endpoint_model_metadata probe failed", exc_info=True)
        return None

    def _cached_agent_for_session_key(self, session_key: str):
        """Return the between-turns cached agent for *session_key*, if any.

        Intentionally ignores ``_running_agents`` — in-place ``switch_model``
        on a mid-turn agent is unsafe; the session override + cache eviction
        make the next turn pick up the new route instead.
        """
        _cache_lock = getattr(self, "_agent_cache_lock", None)
        _cache = getattr(self, "_agent_cache", None)
        if _cache is None:
            return None
        if _cache_lock is not None:
            with _cache_lock:
                entry = _cache.get(session_key)
        else:
            entry = _cache.get(session_key)
        if entry is None:
            return None
        return entry[0] if isinstance(entry, tuple) else entry

    def _agent_for_session_key(self, session_key: str):
        """Return a live (running) or cached agent for *session_key*, if any."""
        running = getattr(self, "_running_agents", None) or {}
        agent = running.get(session_key)
        if agent is not None:
            return agent
        return self._cached_agent_for_session_key(session_key)

    def _apply_live_context_to_agent(self, agent, live_ctx: int) -> None:
        """Push a live context length into an agent's runtime compressor fields."""
        if agent is None or not live_ctx or live_ctx <= 0:
            return
        try:
            agent._config_context_length = int(live_ctx)
            cc = getattr(agent, "context_compressor", None)
            if cc is not None and hasattr(cc, "update_model"):
                cc.update_model(
                    model=getattr(agent, "model", "") or "",
                    context_length=int(live_ctx),
                    base_url=getattr(agent, "base_url", "") or "",
                    api_key=getattr(agent, "api_key", "") or "",
                    provider=getattr(agent, "provider", "") or "",
                    api_mode=getattr(agent, "api_mode", "") or "",
                )
            pr = getattr(agent, "_primary_runtime", None)
            if isinstance(pr, dict):
                pr["compressor_context_length"] = int(live_ctx)
                if "compressor_threshold_tokens" in pr and hasattr(cc, "threshold_tokens"):
                    pr["compressor_threshold_tokens"] = cc.threshold_tokens
        except Exception:
            logger.debug("Failed to apply live context length to agent", exc_info=True)

    def _collect_local_llama_session_keys(self, exclude_key: str = "") -> list:
        """Session keys currently routed at the shared localhost:8080 endpoint.

        Sources: live ``_running_agents``, cached agents, in-memory
        ``_session_model_overrides``, and persisted session-store overrides.
        """
        found: set = set()

        def _maybe_add(key, base_url: str) -> None:
            if not key or key == exclude_key:
                return
            if _is_local_llama_base_url(base_url):
                found.add(key)

        for key, agent in (getattr(self, "_running_agents", None) or {}).items():
            _maybe_add(key, getattr(agent, "base_url", "") or "")

        _cache = getattr(self, "_agent_cache", None) or {}
        _cache_lock = getattr(self, "_agent_cache_lock", None)
        try:
            if _cache_lock is not None:
                with _cache_lock:
                    items = list(_cache.items())
            else:
                items = list(_cache.items())
        except Exception:
            items = []
        for key, entry in items:
            agent = entry[0] if isinstance(entry, tuple) else entry
            if agent is not None:
                _maybe_add(key, getattr(agent, "base_url", "") or "")

        for key, ov in (getattr(self, "_session_model_overrides", None) or {}).items():
            if isinstance(ov, dict):
                _maybe_add(key, ov.get("base_url") or "")

        store = getattr(self, "session_store", None)
        entries = getattr(store, "_entries", None) if store is not None else None
        if isinstance(entries, dict):
            for key, entry in entries.items():
                ov = getattr(entry, "model_override", None) or {}
                if isinstance(ov, dict):
                    _maybe_add(key, ov.get("base_url") or "")

        return list(found)

    async def _apply_model_switch_to_session(
        self,
        session_key: str,
        *,
        result,
        current_model: str = "",
        note: str = "",
        source=None,
        session_id: Optional[str] = None,
        live_context_length: Optional[int] = None,
        require_cached_agent_ok: bool = False,
    ) -> None:
        """Apply a resolved ``switch_model`` result to one session.

        Used by ``/gpu`` (initiating session + multi-session re-routes) so
        every session hits the same pipeline (in-place agent swap, DB model
        column, system-prompt re-persist, override store, optional live ctx,
        cache eviction). Does NOT write config.yaml and does NOT re-run
        ``switch_model`` credential resolution.

        When *require_cached_agent_ok* is True, an in-place agent
        ``switch_model`` failure raises (caller may abort). Otherwise agent
        swap failures are logged and the rest of the pipeline still commits
        (other-session re-routes must not abort the command).
        """
        # Only the between-turns cache — never switch a mid-turn running agent.
        agent = self._cached_agent_for_session_key(session_key)

        if agent is not None:
            try:
                agent.switch_model(
                    new_model=result.new_model,
                    new_provider=result.target_provider,
                    api_key=result.api_key,
                    base_url=result.base_url,
                    api_mode=result.api_mode,
                )
            except Exception as exc:
                logger.warning(
                    "In-place model switch failed for session %s: %s",
                    session_key,
                    exc,
                )
                if require_cached_agent_ok:
                    raise
                agent = None  # do not trust a rolled-back agent for repersist

        # Resolve session_id / source from the store when not provided.
        store = getattr(self, "session_store", None)
        if store is not None:
            try:
                if source is not None and hasattr(store, "get_or_create_session"):
                    _sess_entry = store.get_or_create_session(source)
                    if getattr(_sess_entry, "was_auto_reset", False):
                        _sess_entry.was_auto_reset = False
                    session_id = getattr(_sess_entry, "session_id", None) or session_id
                elif session_id is None:
                    entries = getattr(store, "_entries", None) or {}
                    _sess_entry = entries.get(session_key)
                    if _sess_entry is not None:
                        session_id = getattr(_sess_entry, "session_id", None)
                        if source is None:
                            source = getattr(_sess_entry, "origin", None)
            except Exception as exc:
                logger.debug(
                    "Failed to resolve session entry for model switch (%s): %s",
                    session_key,
                    exc,
                )

        _sess_db = getattr(self, "_session_db", None)
        if _sess_db is not None and session_id:
            try:
                await _sess_db.update_session_model(session_id, result.new_model)
                await _repersist_switch_system_prompt(_sess_db, agent, session_id)
            except Exception as exc:
                logger.debug(
                    "Failed to persist model switch to DB for %s: %s",
                    session_key,
                    exc,
                )

        if note:
            if not hasattr(self, "_pending_model_notes"):
                self._pending_model_notes = {}
            self._pending_model_notes[session_key] = note

        if not hasattr(self, "_session_model_overrides"):
            self._session_model_overrides = {}
        override = {
            "model": result.new_model,
            "provider": result.target_provider,
            "api_key": result.api_key,
            "base_url": result.base_url,
            "api_mode": result.api_mode,
        }
        if live_context_length is not None and int(live_context_length) > 0:
            override["context_length"] = int(live_context_length)
            # Apply to cached agent (if switch succeeded) and any mid-turn
            # running agent so compression thresholds update immediately.
            self._apply_live_context_to_agent(agent, int(live_context_length))
            running = (getattr(self, "_running_agents", None) or {}).get(session_key)
            if running is not None and running is not agent:
                self._apply_live_context_to_agent(running, int(live_context_length))
        self._session_model_overrides[session_key] = override

        store = getattr(self, "session_store", None)
        if store is not None and hasattr(store, "set_model_override"):
            try:
                store.set_model_override(session_key, override)
            except Exception:
                logger.debug(
                    "Failed to persist session model override for %s",
                    session_key,
                    exc_info=True,
                )

        if hasattr(self, "_evict_cached_agent"):
            self._evict_cached_agent(session_key)

    async def _run_gpu_switch(
        self,
        *,
        role: str,
        source,
        session_key: str,
        event_message_id: Optional[str],
    ) -> None:
        """Background worker: ``llm <role>`` then session model re-route."""
        # Respect _adapter_for_source's fail-closed None (it deliberately withholds an
        # adapter for a secondary-profile source so replies never go out the wrong bot);
        # only fall back to the platform lookup when the method is absent entirely.
        if hasattr(self, "_adapter_for_source"):
            adapter = self._adapter_for_source(source)
        else:
            adapters = getattr(self, "adapters", None) or {}
            platform = getattr(source, "platform", None)
            adapter = adapters.get(platform) if platform is not None else None
        metadata = None
        try:
            metadata = self._thread_metadata_for_source(source, event_message_id)
        except Exception:
            metadata = self._thread_metadata_for_source(source) if hasattr(self, "_thread_metadata_for_source") else None

        async def _reply(text: str) -> None:
            if not adapter:
                logger.warning("/gpu switch finished but no adapter to deliver reply")
                return
            try:
                await adapter.send(str(source.chat_id), text, metadata=metadata)
            except Exception:
                logger.warning("Failed to deliver /gpu result", exc_info=True)

        # 1) Swap the GPU unit (can take minutes on a cold JIT).
        code, output = await self._run_llm_cli(
            role, timeout=_GPU_LOAD_TIMEOUT_S
        )
        if code != 0:
            tail = self._tail_lines(output, 15)
            await _reply(
                f"❌ GPU switch to **{role}** failed (exit {code}). "
                f"Session model left unchanged.\n```\n{tail}\n```"
            )
            return

        # 2) Resolve custom provider again (config may have changed mid-load).
        resolved = self._resolve_gpu_role(role)
        if isinstance(resolved, str):
            await _reply(
                f"⚠️ GPU unit switched to **{role}**, but Hermes could not "
                f"re-route the session:\n{resolved}"
            )
            return
        matched, model_name, custom_provs, user_provs = resolved
        provider_name = str(matched.get("name") or "").strip()
        if not provider_name or not model_name:
            await _reply(
                f"⚠️ GPU unit switched to **{role}**, but the matching "
                f"custom provider is missing `name`/model label."
            )
            return

        # 3) Re-route session model via the same switch_model pipeline as /model.
        from gateway.run import _hermes_home, _load_gateway_config
        import yaml
        from hermes_cli.model_switch import switch_model as _switch_model
        from hermes_cli.providers import custom_provider_slug

        skew_error = _model_switch_skew_guard()
        if skew_error:
            await _reply(
                f"⚠️ GPU unit switched to **{role}**, but model re-route "
                f"was blocked:\n{skew_error}"
            )
            return

        current_model = ""
        current_provider = "custom"
        current_base_url = ""
        current_api_key = ""
        config_path = _hermes_home / "config.yaml"
        try:
            cfg = _load_gateway_config() or {}
            model_cfg = cfg.get("model", {})
            if isinstance(model_cfg, dict):
                current_model = model_cfg.get("default", "") or ""
                current_provider = model_cfg.get("provider", current_provider) or current_provider
                current_base_url = model_cfg.get("base_url", "") or ""
        except Exception:
            cfg = {}
        override = getattr(self, "_session_model_overrides", {}).get(session_key, {})
        if override:
            current_model = override.get("model", current_model)
            current_provider = override.get("provider", current_provider)
            current_base_url = override.get("base_url", current_base_url)
            current_api_key = override.get("api_key", current_api_key)

        provider_slug = custom_provider_slug(provider_name)
        result = await asyncio.to_thread(
            _switch_model,
            raw_input=model_name,
            current_provider=current_provider,
            current_model=current_model,
            current_base_url=current_base_url,
            current_api_key=current_api_key,
            is_global=True,
            explicit_provider=provider_slug,
            user_providers=user_provs,
            custom_providers=custom_provs,
        )
        if not result.success:
            await _reply(
                f"⚠️ GPU unit switched to **{role}**, but Hermes model "
                f"switch failed:\n{result.error_message or 'unknown error'}\n"
                f"Try `/model {model_name} --provider {provider_slug}` manually."
            )
            return

        # 3b) Live context re-probe (warn-only on failure). Prefer /v1/props n_ctx.
        live_ctx = await asyncio.to_thread(
            self._probe_local_llama_live_context,
            result.new_model,
            result.base_url or _LOCAL_LLAMA_BASE_URL,
        )
        config_ctx = _config_context_length_value(cfg if isinstance(cfg, dict) else None)
        # Reply always surfaces a successful live probe. Session runtime is
        # updated only when it differs from config (or config has no value) —
        # never write config.yaml.
        reply_live_ctx: Optional[int] = None
        session_live_ctx: Optional[int] = None
        if live_ctx is not None:
            try:
                _lc = int(live_ctx)
            except (TypeError, ValueError):
                _lc = 0
            if _lc > 0:
                reply_live_ctx = _lc
                if config_ctx is None or int(config_ctx) != _lc:
                    session_live_ctx = _lc

        # 4) Apply to the initiating session (same pipeline as /model).
        note = (
            f"[Note: model was just switched from {current_model} to {result.new_model} "
            f"via {result.provider_label or result.target_provider} (/gpu {role}). "
            f"Adjust your self-identification accordingly.]"
        )
        try:
            await self._apply_model_switch_to_session(
                session_key,
                result=result,
                current_model=current_model,
                note=note,
                source=source,
                live_context_length=session_live_ctx,
                require_cached_agent_ok=True,
            )
        except Exception as exc:
            await _reply(
                f"⚠️ GPU unit switched to **{role}**, but in-place agent "
                f"switch failed ({exc}); staying on {current_model or 'current model'}."
            )
            return

        # 5) Re-route every OTHER session already on localhost:8080.
        other_keys = self._collect_local_llama_session_keys(exclude_key=session_key)
        rerouted_ok = 0
        rerouted_failed: list = []
        for other_key in other_keys:
            try:
                other_current = ""
                other_ov = (getattr(self, "_session_model_overrides", None) or {}).get(
                    other_key
                ) or {}
                if isinstance(other_ov, dict):
                    other_current = other_ov.get("model") or ""
                other_note = (
                    f"[Note: model was just switched from {other_current or current_model} "
                    f"to {result.new_model} via "
                    f"{result.provider_label or result.target_provider} "
                    f"(/gpu {role}, multi-session re-route). "
                    f"Adjust your self-identification accordingly.]"
                )
                await self._apply_model_switch_to_session(
                    other_key,
                    result=result,
                    current_model=other_current or current_model,
                    note=other_note,
                    source=None,
                    live_context_length=session_live_ctx,
                    require_cached_agent_ok=False,
                )
                rerouted_ok += 1
            except Exception as exc:
                logger.warning(
                    "/gpu multi-session re-route failed for %s: %s", other_key, exc
                )
                rerouted_failed.append(other_key)

        # 6) Persist globally (once) so the route survives restarts.
        # Do NOT write model.context_length — live ctx stays session-scoped.
        try:
            if config_path.exists():
                with open(config_path, encoding="utf-8") as f:
                    persist_cfg = yaml.safe_load(f) or {}
            else:
                persist_cfg = {}
            raw_model = persist_cfg.get("model")
            if isinstance(raw_model, dict):
                model_cfg = raw_model
            elif isinstance(raw_model, str) and raw_model.strip():
                model_cfg = {"default": raw_model.strip()}
                persist_cfg["model"] = model_cfg
            else:
                model_cfg = {}
                persist_cfg["model"] = model_cfg
            model_cfg["default"] = result.new_model
            model_cfg["provider"] = result.target_provider
            if result.base_url:
                model_cfg["base_url"] = result.base_url
            if str(result.target_provider or "").strip().lower() != "custom":
                clear_model_endpoint_credentials(model_cfg, clear_base_url=True)
            from hermes_cli.config import save_config

            save_config(persist_cfg)
        except Exception as e:
            logger.warning("Failed to persist /gpu model switch: %s", e)

        # 7) Served-vs-selected verification (warn-only; never blocks).
        served = await asyncio.to_thread(self._fetch_local_llama_model_label)
        mismatch_line = None
        if served and not _served_matches_selected(
            served, model=result.new_model, provider_name=provider_name
        ):
            mismatch_line = (
                f"⚠️ Served model `{served}` does not match selected **{role}** "
                f"(session re-routed to `{result.new_model}` anyway)"
            )
        if not served:
            served = f"{result.new_model}"
            try:
                from hermes_cli.model_switch import resolve_display_context_length

                disp_ctx = resolve_display_context_length(
                    result.new_model,
                    result.target_provider,
                    base_url=result.base_url or current_base_url or "",
                    api_key=result.api_key or current_api_key or "",
                    model_info=result.model_info,
                    custom_providers=custom_provs,
                )
            except Exception:
                disp_ctx = None
            if disp_ctx:
                served = f"{result.new_model}  (ctx {disp_ctx})"

        plabel = result.provider_label or result.target_provider
        lines = [
            f"✅ GPU → **{role}**",
            f"Serving: `{served}`",
            f"Session model: `{result.new_model}` via **{plabel}**",
        ]
        if reply_live_ctx is not None:
            lines.append(f"ctx {reply_live_ctx} (live)")
        total_others = rerouted_ok + len(rerouted_failed)
        if total_others:
            if rerouted_failed:
                failed_preview = ", ".join(rerouted_failed[:3])
                if len(rerouted_failed) > 3:
                    failed_preview += f", +{len(rerouted_failed) - 3} more"
                lines.append(
                    f"re-routed {total_others} sessions "
                    f"({len(rerouted_failed)} failed: {failed_preview})"
                )
            else:
                lines.append(f"re-routed {rerouted_ok} sessions")
        if mismatch_line:
            lines.append(mismatch_line)
        await _reply("\n".join(lines))

