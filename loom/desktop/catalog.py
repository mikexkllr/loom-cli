"""Models and settings, as the window shows them. A credential's value never
leaves this module: the page learns only whether one is set."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from loom.core import settings as settings_mod
from loom.desktop.store import home



def _settings() -> settings_mod.Settings:
    """The user's settings with no project's on top. Not rooted at the home
    directory: its ``.loom/settings.json`` would be read as a project layer."""
    return settings_mod.load_settings(home())


_LIVE_SECONDS = 60 * 60
_live: dict[str, tuple[float, list[str]]] = {}


def _cloud_models(provider: Any, env: dict[str, str]) -> list[str]:
    """What ``provider`` offers: its live list, asked at most once an hour."""
    from loom.core import model_catalog

    cached = _live.get(provider.id)
    if cached and time.monotonic() - cached[0] < _LIVE_SECONDS:
        return cached[1]
    names, live = model_catalog.available_models(provider, env)
    if live:
        _live[provider.id] = (time.monotonic(), names)
    return names


def models() -> dict:
    """Every model that can be picked now, local first, and the local servers' state."""
    from loom.core import model_catalog, ollama, providers, splash
    from loom.core.model_router import resolve, takes_effort

    settings = _settings()
    config, env = settings.models, settings.env
    cloud = [p for p in providers.cloud_providers()
             if model_catalog._has_credentials(p, env) and providers.is_available(p.id)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        splash_job = pool.submit(splash.status, config)
        ollama_job = pool.submit(ollama.status, config)
        cloud_jobs = [(p, pool.submit(_cloud_models, p, env)) for p in cloud]
        sp, ol = splash_job.result(), ollama_job.result()
        listed = [(p, job.result()) for p, job in cloud_jobs]

    rows: dict[str, dict] = {}

    def add(model: str, group: str, *, ready: bool = True, context: int = 0) -> None:
        resolved = resolve(model)
        rows.setdefault(model, {
            "id": model, "name": resolved.name, "group": group, "local": resolved.is_local,
            "ready": ready, "context": context, "effort": takes_effort(model),
        })

    for name in sp.models:
        add(f"splash/{name}", "Splash", context=(sp.context or {}).get(name, 0))
    for name in ol.models:
        add(f"ollama/{name}", "Ollama")
    configured = list(dict.fromkeys(m for m in config.all_models().values() if m))
    for model in configured:
        resolved = resolve(model)
        if resolved.is_local:
            up = sp if resolved.provider == "splash" else ol
            add(model, "Splash" if resolved.provider == "splash" else "Ollama",
                ready=up.running and resolved.name in up.models)
    for provider, names in listed:
        for name in names:
            add(provider.model_string(name), provider.label)
    for model in configured:
        if not config.is_local(model):
            add(model, "Configured", ready=any(providers.get(pid) in cloud for pid in providers.routed_providers([model])))
    return {
        "models": list(rows.values()), "default": config.orchestrator, "effort": config.effort,
        "servers": {
            "splash": {"installed": sp.installed, "running": sp.running, "endpoint": config.splash_endpoint},
            "ollama": {"installed": ol.installed, "running": ol.running, "endpoint": config.ollama_endpoint},
        },
    }


_MODEL_KEYS = {
    "orchestrator": "models.orchestrator",
    "advisor": "models.advisor",
    "escalation": "models.escalation_model",
    "cloud_fallback": "models.cloud_fallback",
}
_PLAIN_KEYS = {
    "models.orchestration", "models.effort", "models.advisor_threshold",
    "models.splash_endpoint", "models.ollama_endpoint", "permissions.default_mode",
}


def _credential_keys() -> dict[str, str]:
    from loom.core import providers

    keys = {v.key: v.label for p in providers.PROVIDERS for v in p.env_vars}
    return {**keys, "LOOM_SEARCH_API_KEY": "Web search key (Tavily)"}


def _origin(url: str) -> str:
    """Where ``url`` points, without the credentials a query, a path or a user
    part may hold."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"


def settings_view() -> dict:
    from loom.core import providers, telemetry
    from loom.core.config import EFFORTS
    from loom.subagents import SPECS, model_for

    settings = _settings()
    config = settings.models
    roles = {
        "orchestrator": config.orchestrator, "advisor": config.advisor,
        "escalation": config.escalation_model, "cloud_fallback": config.cloud_fallback,
        **{role: model_for(config, role) for role in SPECS},
    }

    def is_set(key: str) -> bool:
        return bool(settings.env.get(key) or os.environ.get(key))

    return {
        "path": str(settings_mod.USER_SETTINGS_PATH),
        "roles": [{"role": r, "model": m, "local": config.is_local(m)} for r, m in roles.items()],
        "values": {
            "models.orchestration": config.orchestration, "models.effort": config.effort,
            "models.advisor_threshold": config.advisor_threshold,
            "models.splash_endpoint": config.splash_endpoint, "models.ollama_endpoint": config.ollama_endpoint,
            "permissions.default_mode": settings.permissions.default_mode,
        },
        "efforts": list(EFFORTS),
        "permissions": {k: getattr(settings.permissions, k) for k in ("allow", "ask", "deny")},
        "providers": [
            {"id": p.id, "label": p.label, "notes": p.notes, "docs": p.docs_url,
             "available": providers.is_available(p.id),
             "keys": [{"key": v.key, "label": v.label, "secret": v.secret, "required": v.required, "set": is_set(v.key)}
                      for v in p.env_vars]}
            for p in providers.PROVIDERS if p.env_vars
        ],
        "search": {"key": "LOOM_SEARCH_API_KEY", "set": is_set("LOOM_SEARCH_API_KEY")},
        "mcp": [{"name": n, "enabled": s.enabled, "target": _origin(s.url) if s.url else s.command}
                for n, s in settings.mcp_servers.items()],
        "privacy": telemetry.current_mode(),
    }


def change_setting(key: str, value: str) -> None:
    """Write one setting the window offers. Anything else is refused: rules,
    hooks and server commands decide what may run on this machine, and those
    are edited in the file, not through a page that also renders model output."""
    from loom.subagents import SPECS

    kind, _, name = key.partition(":")
    if kind == "role" and (name in _MODEL_KEYS or name in SPECS):
        key = _MODEL_KEYS.get(name, f"models.subagents.{name}")
    elif kind == "env" and name in _credential_keys():
        key = f"env.{name}"
    elif kind == "mcp" and name in _settings().mcp_servers and "." not in name:
        key = f"mcp_servers.{name}.enabled"
        value = "true" if value == "true" else "false"
    elif key not in _PLAIN_KEYS:
        raise ValueError(f"{key} can't be changed here; edit {settings_mod.USER_SETTINGS_PATH}")
    if key.startswith("models.") and key.count(".") >= 1 and not value and key != "models.effort":
        raise ValueError("a model or address is required")
    settings_mod.set_value(key, value, home())
    _live.clear()
    if key.startswith("env."):
        # The file now holds a credential.
        settings_mod.USER_SETTINGS_PATH.chmod(0o600)


_starting: dict[str, threading.Thread] = {}


def start_local(model: str) -> dict:
    """Start the local server ``model`` runs on. Returns at once: a first start
    can download for an hour, and the model list shows when it is up."""
    from loom.core import ollama_setup, splash
    from loom.core.model_router import resolve

    config = _settings().models
    resolved = resolve(model)
    if not resolved.is_local:
        raise ValueError(f"{model} does not run on this machine")
    if resolved.provider == "splash":
        run, args, log = splash.serve, (resolved.name, config.splash_endpoint), splash.log_path()
    else:
        run, args, log = ollama_setup.serve, (config.ollama_endpoint,), ollama_setup.log_path()
    running = _starting.get(resolved.provider)
    if running is None or not running.is_alive():
        _starting[resolved.provider] = threading.Thread(target=run, args=args, daemon=True)
        _starting[resolved.provider].start()
    return {"starting": resolved.provider, "log": log}
