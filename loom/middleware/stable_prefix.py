"""Keep the system prompt byte-identical from one project to the next.

A local server reuses its reading of a prompt up to the first byte that differs.
deepagents appends a table that maps its offload directories to host paths, and
those lie in the project (``<root>/.loom/...``): enough to make a local model
read the whole prompt and every tool schema again in each new project, 11 to
14 s on a 30B. ``execute`` starts in the project root, so the relative spelling
names the same directory and never changes.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware


class StablePrefix(AgentMiddleware):
    """Spells ``state_dir`` as ``.loom`` in the system prompt."""

    def __init__(self, state_dir: Any) -> None:
        super().__init__()
        self._real = str(state_dir)

    def _stable(self, request: Any) -> Any:
        message = request.system_message
        if message is None:
            return request
        content = message.content
        if isinstance(content, str):
            content = content.replace(self._real, ".loom")
        else:
            content = [
                {**b, "text": b["text"].replace(self._real, ".loom")}
                if isinstance(b, dict) and isinstance(b.get("text"), str) else b
                for b in content
            ]
        return request.override(system_message=message.model_copy(update={"content": content}))

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._stable(request))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await handler(self._stable(request))
