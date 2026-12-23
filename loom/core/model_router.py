"""Unified model interface + escalation logic (build step 1).

Loom mixes local models (Ollama, Splash) and several cloud providers behind one
resolver. Given a config model string (``ollama/qwen3:4b``,
``splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M``, ``claude-sonnet-4-6``,
``gpt-4o``, ``gemini-2.5-pro`` ...) :func:`build_model` returns a ready-to-use
LangChain ``BaseChatModel``.

Local models go through ``langchain-ollama`` (Metal on macOS, CUDA on
Linux/Windows — no per-platform code needed) or, on Apple silicon, a Splash
server's OpenAI-compatible API (see :mod:`loom.core.splash`). Cloud models go through
``init_chat_model`` with an explicit provider so we never depend on fuzzy
name inference.
"""

from __future__ import annotations

import functools
import os
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from loom.core.config import LoomConfig

if TYPE_CHECKING:  # avoid importing heavy deps at module load
    from langchain_core.language_models import BaseChatModel


# ----------------------------------------------------------------------------
# Provider resolution
# ----------------------------------------------------------------------------

# Prefix/pattern -> internal provider id. Providers recognized natively by
# ``init_chat_model`` (anthropic/openai/google_genai/google_vertexai) use its
# id directly; the rest (opencode_zen/opencode_go/custom) are OpenAI-compatible
# endpoints Loom builds directly in ``_build_cached``.
_CLOUD_PROVIDERS = {
    "claude": "anthropic",
    "anthropic": "anthropic",
    "gpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
    "openai": "openai",
    "gemini": "google_genai",
    "google": "google_genai",
    "vertexai": "google_vertexai",
    "vertex": "google_vertexai",
    "zen": "opencode_zen",
    "opencode-zen": "opencode_zen",
    "go": "opencode_go",
    "opencode-go": "opencode_go",
    "custom": "custom",
}


# Backends that run on this machine: free, and nothing leaves it.
LOCAL_PROVIDERS = frozenset({"ollama", "splash"})
# ``ls_provider`` tags LangChain reports for calls to those backends — what
# usage accounting and the transcript's badges see at call time.
LOCAL_PROVIDER_TAGS = frozenset({"ollama", "chatollama", "splash"})


@dataclass(frozen=True)
class ResolvedModel:
    """A model string normalized into provider + bare model name."""

    raw: str
    provider: str  # "ollama" | "splash" | "anthropic" | "openai" | "google_genai" | ...
    name: str  # bare model id, e.g. "qwen3:4b" or "claude-sonnet-4-6"

    @property
    def is_local(self) -> bool:
        """Runs on this machine — any local backend."""
        return self.provider in LOCAL_PROVIDERS

    @property
    def is_ollama(self) -> bool:
        """Served by the Ollama daemon specifically: pulls, ``/api/tags``,
        ``num_ctx`` and the rest of the Ollama-only machinery apply."""
        return self.provider == "ollama"


def resolve(model: str) -> ResolvedModel:
    """Normalize a config model string into a :class:`ResolvedModel`.

    Accepts both ``provider/model`` (LiteLLM) and ``provider:model`` (LangChain)
    separators, and provider-less cloud names (mapped by prefix).
    """
    raw = model.strip()

    # Explicit provider via "/" or ":" separator.
    for sep in ("/", ":"):
        if sep in raw:
            head, tail = raw.split(sep, 1)
            head_l = head.lower()
            if head_l in LOCAL_PROVIDERS:
                return ResolvedModel(raw, head_l, tail)
            if head_l in _CLOUD_PROVIDERS:
                return ResolvedModel(raw, _CLOUD_PROVIDERS[head_l], tail)
            # ":" inside an ollama tag (e.g. "qwen3:4b") is a model tag, not a
            # provider separator — fall through to prefix inference below.
            if sep == ":":
                break

    # Provider-less cloud name: infer from leading token.
    prefix = raw.split("-", 1)[0].lower()
    provider = _CLOUD_PROVIDERS.get(prefix)
    if provider is None:
        # Unknown bare name — assume Anthropic-style cloud; init_chat_model will
        # raise a clear error if that's wrong.
        provider = "anthropic"
    return ResolvedModel(raw, provider, raw)


# ----------------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------------


def _use_bedrock() -> bool:
    """True if Claude models should route through AWS Bedrock (or a Bedrock-
    compatible corporate proxy) instead of the direct Anthropic API.

    ``LOOM_USE_BEDROCK=1`` or an explicit ``ANTHROPIC_BEDROCK_BASE_URL`` opts
    in. Set via ``settings.json``'s ``env`` block (see ``loom settings set
    env.LOOM_USE_BEDROCK 1``). Deliberately NOT Claude Code's
    ``CLAUDE_CODE_USE_BEDROCK`` — Loom settings must not reconfigure a Claude
    Code running in the same shell, and vice versa (legacy env blocks are
    translated in ``Settings.apply_env``).
    """
    flag = os.environ.get("LOOM_USE_BEDROCK", "").strip().lower()
    return flag in {"1", "true", "yes"} or bool(os.environ.get("ANTHROPIC_BEDROCK_BASE_URL"))


# OpenAI-compatible endpoints Loom builds directly (rather than via
# init_chat_model) so each one reads its *own* base_url/api_key env vars and
# several can coexist in one session without clobbering a shared OPENAI_*.
# base_url_env is checked first so a self-hosted Zen/Go mirror can override it.
_OPENAI_COMPATIBLE: dict[str, dict[str, str]] = {
    "opencode_zen": {
        "base_url": "https://opencode.ai/zen/v1",
        "base_url_env": "OPENCODE_ZEN_BASE_URL",
        "api_key_env": "OPENCODE_ZEN_API_KEY",
        "api_key_env_fallback": "OPENCODE_API_KEY",
    },
    "opencode_go": {
        "base_url": "https://opencode.ai/zen/go/v1",
        "base_url_env": "OPENCODE_GO_BASE_URL",
        "api_key_env": "OPENCODE_GO_API_KEY",
        "api_key_env_fallback": "OPENCODE_API_KEY",
    },
    "custom": {
        "base_url": "",
        "base_url_env": "LOOM_CUSTOM_BASE_URL",
        "api_key_env": "LOOM_CUSTOM_API_KEY",
        "api_key_env_fallback": "",
    },
}


# OpenCode's gateways route and prompt-cache by conversation. Since Oct 2026 Go
# rejects a request without a session id (400 MissingSessionID), and both ask
# clients to name themselves instead of sending the OpenAI SDK's generic
# User-Agent (https://opencode.ai/docs/go/#where-can-i-use-it). One id per Loom
# process: a one-shot run is one conversation, and a REPL session keeping it
# across turns is what keeps the gateway's prompt cache warm.
_OPENCODE_GATEWAYS = frozenset({"opencode_zen", "opencode_go"})
_OPENCODE_SESSION = f"loom-{uuid.uuid4().hex}"


def _gateway_headers(provider: str) -> dict[str, str] | None:
    if provider not in _OPENCODE_GATEWAYS:
        return None
    from loom import __version__

    return {"x-opencode-session": _OPENCODE_SESSION, "User-Agent": f"loom/{__version__}"}


# Providers whose request takes a reasoning effort Loom knows how to spell.
# Everywhere else `effort` is left out, so the provider's own default applies.
EFFORT_PROVIDERS = frozenset({"splash", "ollama", "openai"})


def takes_effort(model: str) -> bool:
    """Whether `effort` changes anything for ``model``."""
    return resolve(model).provider in EFFORT_PROVIDERS


def _build_openai_compatible(provider: str, name: str) -> "BaseChatModel":
    from langchain_openai import ChatOpenAI

    spec = _OPENAI_COMPATIBLE[provider]
    base_url = os.environ.get(spec["base_url_env"]) or spec["base_url"]
    api_key = os.environ.get(spec["api_key_env"]) or (
        os.environ.get(spec["api_key_env_fallback"]) if spec["api_key_env_fallback"] else None
    )
    if not base_url:
        raise RuntimeError(f"{spec['base_url_env']} is not set — required for the {provider!r} provider.")
    if not api_key and provider == "custom":
        # A self-hosted endpoint (LM Studio, vLLM, llama.cpp) usually has no
        # auth at all, which is why the provider registry marks this key
        # optional. The OpenAI client still insists on a non-empty string, so
        # hand it a placeholder rather than refusing an endpoint that works.
        api_key = "not-needed"
    if not api_key:
        raise RuntimeError(
            f"{spec['api_key_env']} is not set — required for the {provider!r} provider "
            "(set it via settings.json's env block, e.g. `loom settings set "
            f"env.{spec['api_key_env']} <key>`)."
        )
    return ChatOpenAI(model=name, base_url=base_url, api_key=api_key, default_headers=_gateway_headers(provider))


@functools.lru_cache(maxsize=64)
def _build_cached(provider: str, name: str, endpoint: str, num_ctx: int, effort: str = "") -> "BaseChatModel":
    """``endpoint`` is the local backend's (Ollama's or Splash's); cloud
    providers ignore it."""
    if provider == "splash":
        from loom.core import splash

        return splash.chat_model(name, endpoint, effort)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=name,
            base_url=endpoint,
            num_ctx=num_ctx,
            # Deterministic-ish defaults; subagents can override per-call.
            temperature=0.0,
            # Ollama only has "don't think" for every thinking model; levels
            # are model-specific and refused elsewhere, so only "none" maps.
            **({"reasoning": False} if effort == "none" else {}),
        )

    if provider in _OPENAI_COMPATIBLE:
        return _build_openai_compatible(provider, name)

    if provider == "anthropic" and _use_bedrock():
        try:
            from langchain_aws import ChatAnthropicBedrock
        except ImportError as exc:
            from loom.core import providers

            raise ImportError(
                "LOOM_USE_BEDROCK / ANTHROPIC_BEDROCK_BASE_URL is set, but "
                f"langchain-aws isn't installed. {providers.extra_install_hint('bedrock')}"
            ) from exc

        # ChatAnthropicBedrock wraps anthropic's AnthropicBedrock client, which
        # reads AWS_BEARER_TOKEN_BEDROCK / ANTHROPIC_BEDROCK_BASE_URL (or real
        # AWS credentials) straight from the environment — nothing else to pass.
        return ChatAnthropicBedrock(model=name)

    if provider == "google_vertexai":
        try:
            from langchain.chat_models import init_chat_model

            return init_chat_model(name, model_provider=provider)
        except ImportError as exc:
            raise ImportError(
                "Google Vertex AI needs langchain-google-vertexai. Run "
                "`uv sync --extra vertexai` (or `uv pip install langchain-google-vertexai`)."
            ) from exc

    from langchain.chat_models import init_chat_model

    extra = {"reasoning_effort": effort} if effort and provider == "openai" else {}
    return init_chat_model(name, model_provider=provider, **extra)


def clear_model_cache() -> None:
    """Forget every built model.

    A built model keeps the credentials and routing it was constructed with —
    the API key, the gateway base URL, whether ``claude-*`` goes to Bedrock.
    Called when the settings ``env`` block changes those underneath a running
    session (see :meth:`loom.core.settings.Settings.apply_env`).
    """
    _build_cached.cache_clear()


def build_model(model: str, config: LoomConfig) -> "BaseChatModel":
    """Return a LangChain chat model for the given config model string."""
    if not model or not model.strip():
        raise ValueError("no model configured for this role (empty model string)")
    rm = resolve(model)
    # num_ctx is an Ollama request option; Splash sizes its own context to the
    # Mac's memory and reports it (see loom.core.local_pool).
    num_ctx = config.context_window_for(rm.raw) if rm.is_ollama else 0
    endpoint = config.splash_endpoint if rm.provider == "splash" else config.ollama_endpoint
    effort = config.effort if rm.provider in EFFORT_PROVIDERS else ""
    return _build_cached(rm.provider, rm.name, endpoint, num_ctx, effort)


# ----------------------------------------------------------------------------
# Token estimation + escalation
# ----------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token).

    Used by the prompt-size guard to decide on escalation without paying for a
    real tokenizer round-trip on every model call.
    """
    return max(1, len(text) // 4)


def should_escalate(prompt_tokens: int, model: str, config: LoomConfig) -> bool:
    """True if a local model's prompt is too large and we should use the cloud."""
    if not config.is_local(model):
        return False
    window = config.context_window_for(model)
    return prompt_tokens >= window * config.escalation_threshold

