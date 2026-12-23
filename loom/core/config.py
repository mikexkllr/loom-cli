"""Configuration loading, validation, and persistence for Loom.

The user-facing config lives at ``~/.loom/config.yaml``. On first run we copy the
packaged ``config/default_config.yaml`` there. Everything in the app reads a
validated :class:`LoomConfig` object, never the raw YAML.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "default_config.yaml"

USER_CONFIG_DIR = Path(os.environ.get("LOOM_HOME", Path.home() / ".loom"))
USER_CONFIG_PATH = USER_CONFIG_DIR / "config.yaml"


# ----------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------

# Model-string prefixes of the backends that run on this machine. Free, and
# private: nothing they are given leaves the box.
LOCAL_PREFIXES = ("ollama/", "ollama:", "splash/", "splash:")


# Reasoning efforts, weakest first. "none" turns thinking off.
EFFORTS = ("none", "low", "medium", "high", "xhigh")


class LoomConfig(BaseModel):
    """Validated Loom configuration."""

    orchestrator: str = "claude-sonnet-5"
    subagents: dict[str, str] = Field(default_factory=dict)
    advisor: str = "claude-opus-4-8"
    ollama_endpoint: str = "http://localhost:11434"
    # Where a Splash server (Apple silicon, ``splash serve``) listens. Only
    # contacted when a role is configured with a ``splash/`` model.
    splash_endpoint: str = "http://127.0.0.1:8000"

    escalation_model: str = "claude-sonnet-5"
    # When no local backend can serve a role (Ollama or Splash down, model not
    # pulled or not served), it temporarily runs on this cheap cloud model
    # instead of failing mid-run.
    cloud_fallback: str = "claude-haiku-4-5"
    context_windows: dict[str, int] = Field(default_factory=dict)
    # Ceiling for context windows auto-detected from Ollama (models routinely
    # advertise 128K-384K; the KV cache for that has to fit in memory). None
    # means derive it from this machine's GPU/unified memory. An explicit
    # context_windows entry always wins over detection and is not capped.
    max_local_context: int | None = None

    compaction_threshold: float = 0.70
    escalation_threshold: float = 0.85
    artifact_offload_tokens: int = 2000

    advisor_threshold: str = "medium"
    max_nesting_depth: int = 2

    # How the orchestrator works.
    #   "delegate"  it routes every read, edit and command to subagents and
    #               holds only `task`, `write_todos`, a confirming `read_file`
    #               and `consult`: what keeps a cloud orchestrator's context
    #               clean and its bill small.
    #   "direct"    it holds the file and shell tools itself and delegates only
    #               recon that would flood its context, parallel slices and
    #               browser journeys. A local orchestrator is the same model as
    #               its subagents, so a hop buys no judgment — only latency and
    #               a lossy brief.
    #   "auto"      direct when the orchestrator runs on this machine, delegate
    #               when it runs in the cloud.
    orchestration: str = "auto"

    # How hard models that can be told think before they answer: "" leaves each
    # model's own default. See loom.core.model_router.EFFORT_PROVIDERS.
    effort: str = ""

    # ----- validation -----

    @field_validator("effort", mode="before")
    @classmethod
    def _valid_effort(cls, v: Any) -> str:
        v = "" if v is None else str(v).strip().lower()
        if v in ("default", "auto"):
            v = ""
        if v and v not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)} (or default), got {v!r}")
        return v

    @model_validator(mode="before")
    @classmethod
    def _rename_general_role(cls, data: Any) -> Any:
        """Back-compat: the fallback subagent was renamed ``general`` →
        ``general-purpose`` (it must carry deepagents' reserved name to
        override the auto-added default). Old configs keep working."""
        if isinstance(data, dict):
            subagents = data.get("subagents")
            if isinstance(subagents, dict) and "general" in subagents:
                subagents = dict(subagents)
                # An explicit general-purpose entry wins over the legacy key.
                subagents.setdefault("general-purpose", subagents.pop("general"))
                data = {**data, "subagents": subagents}
        return data

    @field_validator("advisor_threshold")
    @classmethod
    def _valid_threshold(cls, v: str) -> str:
        allowed = {"low", "medium", "high"}
        if v not in allowed:
            raise ValueError(f"advisor_threshold must be one of {allowed}, got {v!r}")
        return v

    @field_validator("orchestration")
    @classmethod
    def _valid_orchestration(cls, v: str) -> str:
        allowed = ("auto", "delegate", "direct")
        if v not in allowed:
            raise ValueError(f"orchestration must be one of {', '.join(allowed)}, got {v!r}")
        return v

    def orchestrates_directly(self, orchestrator_model: str) -> bool:
        """Whether an orchestrator on ``orchestrator_model`` holds the tools itself."""
        if self.orchestration == "auto":
            return self.is_local(orchestrator_model)
        return self.orchestration == "direct"

    @field_validator("compaction_threshold", "escalation_threshold")
    @classmethod
    def _valid_fraction(cls, v: float) -> float:
        if not 0.0 < v <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {v}")
        return v

    @field_validator("max_nesting_depth")
    @classmethod
    def _valid_depth(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_nesting_depth must be >= 1")
        return v

    @field_validator("artifact_offload_tokens")
    @classmethod
    def _valid_offload(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"artifact_offload_tokens must be a positive token count, got {v}")
        return v

    @field_validator("max_local_context")
    @classmethod
    def _valid_local_context(cls, v: int | None) -> int | None:
        if v is not None and v < 2048:
            raise ValueError(f"max_local_context must be >= 2048 tokens (or unset), got {v}")
        return v

    # ----- helpers -----

    def is_local(self, model: str) -> bool:
        """True if ``model`` runs on this machine — Ollama or Splash.

        Case-insensitive on the prefix, like :func:`loom.core.model_router.resolve`:
        ``Ollama/qwen3:4b`` built a local model there while reading as cloud
        here, which billed it and skipped the prompt-size guard.
        """
        return (model or "").strip().lower().startswith(LOCAL_PREFIXES)

    def model_for(self, role: str, inherit: str = "general-purpose") -> str:
        """Resolve a subagent role to a model string.

        An explicit ``subagents[role]`` entry always wins — that is the whole
        point of writing one. Otherwise the role inherits from another role by
        name: the reviewer trails the ``advisor`` (a critic should be as sharp
        as the model you'd consult about the same change), while everything
        else trails ``general-purpose``, then the orchestrator.
        """
        explicit = self.subagents.get(role)
        if explicit:
            return explicit
        if inherit == "advisor":
            return self.advisor
        if inherit == "orchestrator":
            return self.orchestrator
        return self.subagents.get(inherit) or self.orchestrator

    def context_window_for(self, model: str, default: int = 32768) -> int:
        return self.context_windows.get(model, default)

    def all_models(self) -> dict[str, str]:
        """role -> model string, including orchestrator and advisor."""
        models = {"orchestrator": self.orchestrator, "advisor": self.advisor}
        models.update(self.subagents)
        return models


# ----------------------------------------------------------------------------
# Load / save
# ----------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _normalize_legacy_roles(data: dict[str, Any]) -> dict[str, Any]:
    """Rename the legacy ``subagents.general`` key to ``general-purpose`` in a
    single config layer. Applied per layer BEFORE merging so a user override
    written under the old name still beats packaged defaults under the new
    one. Within one layer, an explicit ``general-purpose`` wins."""
    subagents = data.get("subagents")
    if isinstance(subagents, dict) and "general" in subagents:
        subagents = dict(subagents)
        subagents.setdefault("general-purpose", subagents.pop("general"))
        data = {**data, "subagents": subagents}
    return data


def ensure_user_config() -> Path:
    """Create ``~/.loom/config.yaml`` from the packaged default if missing."""
    if not USER_CONFIG_PATH.exists():
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DEFAULT_CONFIG_PATH, USER_CONFIG_PATH)
    return USER_CONFIG_PATH


def load_config(path: Path | None = None) -> LoomConfig:
    """Load and validate the Loom config.

    Precedence: explicit ``path`` > ``~/.loom/config.yaml`` > packaged default.
    The packaged default always provides fallback values for missing keys.
    """
    merged = _read_yaml(DEFAULT_CONFIG_PATH)

    if path is not None:
        merged = _deep_merge(merged, _normalize_legacy_roles(_read_yaml(path)))
    else:
        ensure_user_config()
        merged = _deep_merge(merged, _normalize_legacy_roles(_read_yaml(USER_CONFIG_PATH)))

    return LoomConfig(**merged)


def save_config(config: LoomConfig, path: Path | None = None) -> Path:
    target = path or USER_CONFIG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.model_dump(), fh, sort_keys=False, default_flow_style=False)
    return target


def set_value(key: str, value: str, path: Path | None = None) -> LoomConfig:
    """Implements ``loom config set <key> <value>``.

    Supports dotted keys for nested maps, e.g. ``subagents.editor``.
    """
    config = load_config(path)
    data = config.model_dump()

    parts = key.split(".")
    cursor: Any = data
    for part in parts[:-1]:
        nxt = cursor.get(part)
        if not isinstance(nxt, dict):
            # `orchestrator.foo` — a scalar has no keys to descend into.
            if nxt is not None:
                raise ValueError(f"{part!r} is a value, not a section — cannot set {key!r}")
            nxt = {}
            cursor[part] = nxt
        cursor = nxt
    cursor[parts[-1]] = _coerce(value)

    updated = LoomConfig(**data)  # re-validate
    save_config(updated, path)
    return updated


def _coerce(value: str) -> Any:
    """Best-effort scalar coercion for CLI-provided values."""
    low = value.lower()
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
