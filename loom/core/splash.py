"""Splash backend helpers — Inco AI's inference engine for Apple silicon.

Splash (https://github.com/incoai/splash) is the second local backend next to
Ollama. It is narrower — Apple M3 or newer on macOS 26.4+, and only the model
families it ships DFlash2 drafts and Metal kernels for — but on those it
decodes several times faster than Ollama on the same Mac, and it reuses cached
prompt prefixes across requests, which is exactly what an agent loop that
re-sends a growing conversation needs.

It speaks the OpenAI Chat Completions API (streaming and tool calls included)
on ``http://127.0.0.1:8000/v1``. Unlike Ollama there is no daemon holding a
library of models: one ``splash serve --model OWNER/REPO[:VARIANT]`` process
serves one model, downloading it (and its draft) on first start. So Loom's
questions here are only "is a server answering", "which model does it serve"
and "how much context does it admit" — all of which ``GET /v1/models`` answers
in one round-trip.

A config model string is ``splash/<the --model id>``, e.g.
``splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M``.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from loom.core.config import LoomConfig

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

DEFAULT_ENDPOINT = "http://127.0.0.1:8000"
DOCS_URL = "https://github.com/incoai/splash"
INSTALL_HINT = "Install Splash (Apple M3+, macOS 26.4+): brew install incoai/tap/splash"
# How long `serve` waits for a freshly started server. Loading a 20 GB model
# from the SSD takes seconds; downloading it the first time can take far
# longer, and that is reported as "still starting", not as a failure.
SERVE_TIMEOUT = 120.0


# Models Splash ships a DFlash2 draft for (its README's table), GGUF form —
# what the setup wizard offers when no server is running yet. Smallest first.
@dataclass(frozen=True)
class SplashModel:
    model_id: str
    label: str


RECOMMENDED: tuple[SplashModel, ...] = (
    SplashModel("unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M", "Inkling-2-Mini — small, for 16-24 GB Macs"),
    SplashModel("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "Qwen3.8 27B — dense coder"),
    SplashModel("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", "Qwen4 35B-A3B — MoE, fastest decode"),
    SplashModel("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M", "Qwen3.6 35B-A3B — MoE"),
)


@dataclass
class SplashStatus:
    installed: bool  # `splash` binary on PATH (informational — the API needs none)
    running: bool  # a Splash server answering /v1/models on the endpoint
    models: list[str]  # served model id first, then its aliases
    endpoint: str
    # model id/alias -> the context limit the server admits (max_model_len).
    # Already fitted to this Mac's memory by Splash itself.
    context: dict[str, int] = field(default_factory=dict)


def api_key() -> str:
    """The key a Splash server started with ``--api-key`` expects.

    ``SPLASH_API_KEY`` is the variable `splash serve` itself reads, so one
    export configures both ends. Without auth any key works, but the OpenAI
    client refuses an empty one.
    """
    return os.environ.get("SPLASH_API_KEY") or "not-needed"


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key()}"}


def status(config: LoomConfig) -> SplashStatus:
    """One ``GET /v1/models`` round-trip: up, what it serves, how much context.

    Never raises. Something else answering on the port (port 8000 is every
    dev server's default) is not a Splash server: a body that isn't an OpenAI
    model list reads as "not running" rather than as models Loom can't use.
    """
    endpoint = config.splash_endpoint.rstrip("/")
    installed = shutil.which("splash") is not None
    models: list[str] = []
    context: dict[str, int] = {}
    try:
        resp = httpx.get(f"{endpoint}/v1/models", headers=_headers(), timeout=3)
        resp.raise_for_status()
        entries = resp.json().get("data")
        if not isinstance(entries, list):
            raise ValueError("not a model list")
        for entry in entries:
            model_id = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(model_id, str) or not model_id:
                continue
            models.append(model_id)
            limit = entry.get("max_model_len") or entry.get("context_length")
            if isinstance(limit, int) and limit > 0:
                context[model_id] = limit
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, AttributeError):
        return SplashStatus(installed, False, [], endpoint)
    return SplashStatus(installed, True, models, endpoint, context)


def is_served(model_id: str, served: list[str] | set[str] | frozenset[str]) -> bool:
    """True if ``model_id`` is the served model or one of its aliases.

    Exact match: Splash answers any other name with 404 ``model_not_found``.
    """
    return model_id in set(served)


def serve_command(model_id: str, endpoint: str = DEFAULT_ENDPOINT) -> list[str]:
    """``splash serve`` argv for ``model_id`` on ``endpoint``'s port."""
    from urllib.parse import urlparse

    argv = ["splash", "serve", "--model", model_id]
    try:
        port = urlparse(endpoint).port
    except ValueError:
        port = None
    if port and port != 8000:
        argv += ["--port", str(port)]
    return argv


def serve_hint(model_id: str, endpoint: str = DEFAULT_ENDPOINT) -> str:
    return f"start it with `{' '.join(serve_command(model_id, endpoint))}`"


def is_downloaded(model_id: str) -> bool:
    """Whether the Hugging Face cache already holds ``model_id``'s repository.

    Best-effort and only used to label the wizard's list — a first
    ``splash serve`` of a model that isn't there downloads many gigabytes, and
    the person picking deserves to know which pick is instant.
    """
    repo = model_id.split(":", 1)[0]
    if "/" not in repo:
        return False
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(Path.home(), ".cache", "huggingface"), "hub"
    )
    owner, name = repo.split("/", 1)
    return (Path(hub) / f"models--{owner}--{name}").is_dir()


def log_path() -> str:
    from loom.core import config as cfg

    return str(cfg.USER_CONFIG_DIR / "splash-serve.log")


def serve(model_id: str, endpoint: str = DEFAULT_ENDPOINT, *, timeout: float = SERVE_TIMEOUT) -> bool:
    """Start ``splash serve`` detached and wait until it is ready.

    Detached for the same reason ``ollama serve`` is: the server has to outlive
    this process. Its output goes to a log file, not the terminal. Returns
    False if it isn't ready within ``timeout`` — on a first start that usually
    means it is still downloading, and the log says so.
    """
    from loom.core import config as cfg
    from loom.core.ollama_setup import is_local_endpoint

    if not is_local_endpoint(endpoint):
        return False
    if is_ready(endpoint):
        return True
    binary = shutil.which("splash")
    if binary is None:
        return False
    cfg.USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(log_path(), "a", encoding="utf-8")  # noqa: SIM115 — handed to the child
    try:
        proc = subprocess.Popen(  # noqa: S603 — fixed argv, resolved binary
            [binary, *serve_command(model_id, endpoint)[1:]],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,  # survives this process; not killed by our Ctrl-C
        )
    except OSError:
        log.close()
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_ready(endpoint):
            return True
        if proc.poll() is not None:
            return False  # a bad model or a taken port; the log says which
        time.sleep(1.0)
    return False


def is_ready(endpoint: str, timeout: float = 1.0) -> bool:
    """``GET /ready`` — 200 once the engine admits requests (public route)."""
    try:
        return httpx.get(f"{endpoint.rstrip('/')}/ready", timeout=timeout).status_code == 200
    except (httpx.HTTPError, httpx.InvalidURL):
        return False


@functools.cache
def _chat_class():
    """``ChatOpenAI`` that names its provider ``splash``.

    Usage accounting and the transcript's ⌂/☁ badges read LangChain's
    ``ls_provider`` to tell a free local call from a billed one. A plain
    ``ChatOpenAI`` reports ``openai`` — and Splash reports the *real* model id
    even when a request named an alias — so without this, Splash tokens could
    be billed as cloud tokens.
    """
    from langchain_openai import ChatOpenAI

    class ChatSplash(ChatOpenAI):
        @property
        def _llm_type(self) -> str:
            return "splash-chat"

        def _get_ls_params(self, stop=None, **kwargs):
            params = super()._get_ls_params(stop=stop, **kwargs)
            params["ls_provider"] = "splash"
            return params

        # Splash streams a thinking model's reasoning as ``reasoning_content``
        # and reads it back on assistant messages. ChatOpenAI drops the field in
        # both directions, so a local model that thought for a minute looked
        # hung, and between two tool calls it lost the plan it had just made.
        def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
            out = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
            choices = chunk.get("choices") or []
            reasoning = ((choices[0].get("delta") or {}).get("reasoning_content")) if choices else None
            if out is not None and reasoning:
                out.message.additional_kwargs["reasoning_content"] = reasoning
            return out

        def _create_chat_result(self, response, generation_info=None):
            result = super()._create_chat_result(response, generation_info)
            data = response if isinstance(response, dict) else response.model_dump()
            for gen, choice in zip(result.generations, data.get("choices") or [], strict=False):
                reasoning = (choice.get("message") or {}).get("reasoning_content")
                if reasoning:
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
            return result

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            sent = payload.get("messages")
            messages = self._convert_input(input_).to_messages()
            if sent and len(sent) == len(messages):
                for wire, message in zip(sent, messages, strict=True):
                    reasoning = message.additional_kwargs.get("reasoning_content")
                    if reasoning and wire.get("role") == "assistant":
                        wire["reasoning_content"] = reasoning
            return payload

    return ChatSplash


def usual_effort(model_id: str, endpoint: str) -> str:
    """``high`` for a model whose own default is to think harder than that.

    Splash gives a request without an effort the model's maximum (``xhigh`` on
    Muse Glimmer). On Terminal-Bench, Loom ran that way and Claude Code, which
    asks for ``high``, solved about as much with a quarter fewer output tokens. Empty for
    every other model, and when the server cannot say.
    """
    try:
        resp = httpx.get(f"{endpoint.rstrip('/')}/v1/models", headers=_headers(), timeout=3)
        resp.raise_for_status()
        for entry in resp.json()["data"]:
            if entry.get("id") == model_id:
                reasoning = entry.get("reasoning") or {}
                known = "high" in (reasoning.get("efforts") or [])
                return "high" if known and reasoning.get("default") in ("xhigh", "max") else ""
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, AttributeError, KeyError):
        pass
    return ""


def chat_model(model_id: str, endpoint: str, effort: str = "") -> "BaseChatModel":
    """A chat model on the Splash server at ``endpoint``.

    No temperature: Splash applies each model family's published sampling
    defaults, and forcing 0 on a thinking model invites repetition loops.
    ``stream_usage`` so streamed turns still report the token counts the cost
    receipt's local share is computed from.
    """
    effort = effort or usual_effort(model_id, endpoint)
    return _chat_class()(
        model=model_id,
        base_url=f"{endpoint.rstrip('/')}/v1",
        api_key=api_key(),
        stream_usage=True,
        **({"reasoning_effort": effort} if effort else {}),
    )
