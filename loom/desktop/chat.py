"""The agent behind a plain chat: one model, no project, no fleet.

A question about anything does not need seven subagents or a file system, and
for a local model their prompts are most of the wait. This one starts from a
short system prompt and two web tools.
"""

from __future__ import annotations

import datetime
from typing import Any

from loom.core.config import LoomConfig
from loom.core.settings import Settings

PROMPT = """You are Loom, a helpful assistant in a desktop app. Today is {today}.

Answer in the language the user writes in. Be direct: lead with the answer, keep
it as short as the question allows, and say when you are not sure. Format with
Markdown; put code in fenced blocks with their language.

When the user asks for something visual or interactive — a page, a diagram, a
chart, a small tool — answer with one complete, self-contained ```html or ```svg
block. The app shows it live next to the chat. It has no network access there,
so inline all CSS and JavaScript and load nothing from a CDN.{web}

You cannot see or change files on this computer. If the user wants work done in
a project folder, tell them to start a Code session in the sidebar."""

WEB = """

Use `web_fetch(url)` to read a page the user names, and `web_search(query)` when
the answer depends on something recent. Do not invent URLs or sources."""


def build_chat(settings: Settings, checkpointer: Any, *, local_only: bool = False) -> Any:
    """An :class:`~loom.core.orchestrator.OrchestratorBundle` for a chat."""
    from langchain.agents import create_agent

    from loom.core.local_pool import build_pool, detect_context_windows
    from loom.core.model_router import build_model
    from loom.core.orchestrator import OrchestratorBundle, _require_local
    from loom.middleware import PolicyMiddleware, ToolErrorGuard
    from loom.tools import web_fetch, web_search

    settings.apply_env()
    config = settings.models
    model_string = config.orchestrator
    if local_only and not config.is_local(model_string):
        model_string = config.model_for("general-purpose")
    if local_only and not config.is_local(model_string):
        raise RuntimeError("Local only is on, but no local model is configured. Pick one in the model menu.")
    config = config.model_copy(update={"orchestrator": model_string, "advisor": model_string, "subagents": {}})
    if config.is_local(model_string):
        pool = build_pool(config)
        config = detect_context_windows(config, pool)
        _require_local(config, "This chat", pool)
    # Search goes to a third party; "local only" means nothing leaves.
    tools = [] if local_only else [web_fetch, web_search]
    model = build_model(model_string, config)
    agent = create_agent(
        model,
        tools,
        system_prompt=PROMPT.format(today=datetime.date.today().isoformat(), web=WEB if tools else ""),
        middleware=[ToolErrorGuard(), PolicyMiddleware(settings), *_trim(model, config, model_string)],
        checkpointer=checkpointer,
    )
    return OrchestratorBundle(
        agent=agent, model_string=model_string, subagent_names=[], mode="chat",
        persistent=checkpointer is not None, active_config=config, has_advisor=False, direct=True,
    )


def _trim(model: Any, config: LoomConfig, model_string: str) -> list[Any]:
    """Summarize old turns before the window is full, at the CLI's threshold."""
    from langchain.agents.middleware import SummarizationMiddleware

    window = config.context_window_for(model_string, default=200_000)
    limit = int(window * config.compaction_threshold)
    return [SummarizationMiddleware(model=model, trigger=("tokens", limit), keep=("messages", 6))]
