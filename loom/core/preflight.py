"""Does this model actually answer?

Configuring a model and being *able to call it* are different things, and the
gap between them used to surface as a failed turn hours later. A key can be
valid while the model is off-limits: wrong region, not opted in, not on your
plan, retired, or simply misspelt. Only a real round-trip tells you.

So :func:`check_model` sends one tiny prompt and reports what came back, in
words that say what to do next. The wizard runs it before it saves, and
``loom doctor --probe`` runs it on demand.
"""

from __future__ import annotations

import concurrent.futures
import re
from dataclasses import dataclass

from loom.core import config as cfg
from loom.core import ollama as ollama_mod

# A probe is a real billed call, so keep it to the smallest thing that proves
# the round-trip works. Single digits of tokens.
PROBE = "Reply with the single word: ok"
# Generous on purpose. Reasoning models emit a full chain of thought before the
# first visible token — GLM-5 on OpenCode Go takes 10-21s to answer "say ok" —
# so a tight bound reports healthy models as dead. Probes for distinct models
# run concurrently, and a wrong "won't answer" costs the user far more than
# waiting does.
TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class Check:
    """One model's verdict."""

    model: str
    ok: bool
    state: str  # ok | auth | forbidden | missing | offline | timeout | error | not-pulled
    detail: str  # what happened, in the provider's words where they help
    hint: str = ""  # what to do about it

    @property
    def is_local(self) -> bool:
        from loom.core.model_router import resolve

        return resolve(self.model).is_local


def check_model(model_string: str, config: cfg.LoomConfig, *, timeout: float = TIMEOUT_SECONDS) -> Check:
    """Verify one configured model end to end.

    Local models are checked against their backend (is the Ollama daemon up and
    the tag pulled; is a Splash server up and serving this model) rather than by
    inference — starting a cold local model can take a
    minute and proves nothing the tag list doesn't already tell us. Cloud
    models get a real call, because that is the only thing that distinguishes
    "key accepted" from "key accepted but you may not use this model".
    """
    if config.is_local(model_string):
        return _check_local(model_string, config)
    return _check_cloud(model_string, config, timeout)


def _check_local(model_string: str, config: cfg.LoomConfig) -> Check:
    from loom.core.model_router import resolve

    rm = resolve(model_string)
    if rm.provider == "splash":
        return _check_splash(model_string, rm.name, config)
    tag = rm.name
    status = ollama_mod.status(config)
    if not status.running:
        return Check(
            model_string,
            False,
            "offline",
            f"Ollama is not reachable at {status.endpoint}",
            ollama_mod.daemon_hint(status.endpoint) if status.installed else ollama_mod.INSTALL_HINT,
        )
    if not ollama_mod.is_served(tag, status.models):
        return Check(
            model_string,
            False,
            "not-pulled",
            f"`{tag}` is not downloaded",
            f"loom models pull {tag}",
        )
    return Check(model_string, True, "ok", "installed and served")


def _check_splash(model_string: str, model_id: str, config: cfg.LoomConfig) -> Check:
    """A Splash server serves exactly one model (plus aliases), so "is it up"
    and "is it serving *this* model" are the whole question."""
    from loom.core import splash

    status = splash.status(config)
    if not status.running:
        return Check(
            model_string,
            False,
            "offline",
            f"no Splash server answers at {status.endpoint}",
            splash.serve_hint(model_id, status.endpoint) if status.installed else splash.INSTALL_HINT,
        )
    if not splash.is_served(model_id, status.models):
        serving = status.models[0] if status.models else "nothing"
        return Check(
            model_string,
            False,
            "missing",
            f"Splash is serving {serving}, not `{model_id}`",
            f"restart it with `{' '.join(splash.serve_command(model_id, status.endpoint))}`",
        )
    window = status.context.get(model_id)
    return Check(model_string, True, "ok", "served by Splash" + (f" · {window // 1024}K context" if window else ""))


def _check_cloud(model_string: str, config: cfg.LoomConfig, timeout: float) -> Check:
    from loom.core.model_router import build_model

    try:
        model = build_model(model_string, config)
    except RuntimeError as exc:  # the router's own "env var is not set" message
        return Check(model_string, False, "auth", str(exc), "re-run /setup, or export the key")
    except Exception as exc:
        return Check(model_string, False, "error", _brief(exc))

    # A wedged provider must not hang the wizard behind an un-cancellable call.
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(model.invoke, PROBE)
        reply = future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        return Check(
            model_string,
            False,
            "timeout",
            f"no answer within {timeout:.0f}s",
            "too slow to probe — it may still work on a real task",
        )
    except Exception as exc:
        return _classify(model_string, exc)
    finally:
        pool.shutdown(wait=False)

    text = str(getattr(reply, "content", "") or "").strip()
    if not text:
        # It answered, which is what we were testing; an empty body is odd but
        # not a configuration problem.
        return Check(model_string, True, "ok", "answered (empty body)")
    return Check(model_string, True, "ok", f"answered {text[:40]!r}")


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        response = getattr(exc, "response", None)
        code = getattr(response, "status_code", None)
    if code is None:  # langchain sometimes only leaves it in the text
        match = re.search(r"\b(4\d\d|5\d\d)\b", str(exc))
        code = int(match.group(1)) if match else None
    return code


def _provider_message(exc: Exception) -> str:
    """The provider's own explanation, which is usually the only part worth
    reading — "only available hosted in China and requires explicit opt in"
    tells you far more than "403 Forbidden"."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
        if body.get("message"):
            return str(body["message"])
    match = re.search(r"'message':\s*'([^']+)'", str(exc)) or re.search(r'"message":\s*"([^"]+)"', str(exc))
    return match.group(1) if match else ""


def _classify(model_string: str, exc: Exception) -> Check:
    code = _status_code(exc)
    message = _provider_message(exc) or _brief(exc)
    name = type(exc).__name__

    if code in (401, 403) or "authentication" in name.lower() or "permissiondenied" in name.lower():
        # 401 is nearly always the key. 403 nearly always is not — the key was
        # accepted and then this particular model was refused, which is a very
        # different thing to tell someone.
        if code == 401 or "authentication" in name.lower():
            return Check(model_string, False, "auth", message, "the key was rejected — re-run /setup")
        return Check(
            model_string,
            False,
            "forbidden",
            message,
            "your key works, but not for this model — pick another",
        )
    if code == 404 or "notfound" in name.lower():
        return Check(
            model_string, False, "missing", message or "no such model", "check the model id, or pick another"
        )
    if code == 402:
        # The key is fine and so is the model; the account behind it is not.
        # Picking another model on the same account will fail the same way.
        return Check(
            model_string,
            False,
            "error",
            message or "payment required",
            "the account is out of credit or over its plan's usage limit — check the provider's billing page",
        )
    if code == 429:
        # Rate-limited means it answered the auth question affirmatively.
        return Check(model_string, True, "ok", "rate-limited, but the key and model are valid")
    if code and code >= 500:
        return Check(model_string, False, "error", message, "the provider is having trouble; try again")
    if "connect" in name.lower() or "timeout" in name.lower():
        return Check(model_string, False, "offline", message, "check your network or the provider's base URL")
    return Check(model_string, False, "error", message)


def _brief(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:200] or type(exc).__name__


def check_plan(models: dict[str, str], config: cfg.LoomConfig, *, timeout: float = TIMEOUT_SECONDS):
    """Verify every distinct model in a role → model-string plan.

    Yields ``(roles, Check)`` in plan order, with the roles sharing a model
    collapsed, so a fleet of seven subagents on one tag is probed (and billed)
    once. Distinct models are probed concurrently: the bound on one probe is a
    minute, and a setup naming four slow reasoning models should cost the user
    one of those minutes, not four.
    """
    by_model: dict[str, list[str]] = {}
    for role, model_string in models.items():
        if model_string:
            by_model.setdefault(model_string, []).append(role)
    if not by_model:
        return

    def _probe(model_string: str) -> Check:
        try:
            return check_model(model_string, config, timeout=timeout)
        except Exception as exc:  # one broken probe must not lose the others
            return Check(model_string, False, "error", _brief(exc))

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(by_model))) as pool:
        futures = {model_string: pool.submit(_probe, model_string) for model_string in by_model}
        for model_string, roles in by_model.items():
            yield roles, futures[model_string].result()
