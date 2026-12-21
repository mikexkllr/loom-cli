"""ReadWindow — a `read_file` with no `limit` reads a window sized to the model.

deepagents reads 100 lines when the model gives no `limit`; Claude Code and
opencode read 2000. On a 600-line file that is six tool calls instead of one,
and with a local model every call is another full round of reasoning: a
Terminal-Bench run paged a 160-line COBOL program in two reads and then read it
again in two more inside the next subagent. The window scales with the model's
context so a small local model is not handed a read it has no room for (the
tool's own token cap still truncates anything larger, with a note to page).

The default lives in the tool function's signature, and LangChain passes a tool
only the arguments the model actually wrote — so neither a schema default nor a
description change reaches it. Filling in ``limit`` on the call does.
"""

from __future__ import annotations

from typing import Any, Callable

try:
    from langchain.agents.middleware import AgentMiddleware
except Exception:  # pragma: no cover

    class AgentMiddleware:  # type: ignore[no-redef]
        pass


MIN_LINES = 100
MAX_LINES = 2000


def read_window_lines(context_window: int) -> int:
    """Lines a default read returns for a model with this context window: about
    an eighth of the window at ~12 tokens a line, between 100 and 2000."""
    return max(MIN_LINES, min(MAX_LINES, context_window // 96))


def read_file_description(lines: int) -> str:
    """deepagents' `read_file` description, with the default it really has."""
    from deepagents.middleware import filesystem as fs

    try:
        video = fs.video_dependencies_available()
    except Exception:  # pragma: no cover - deepagents API drift
        video = False
    base = fs.READ_FILE_VIDEO_TOOL_DESCRIPTION if video else fs.READ_FILE_TOOL_DESCRIPTION
    return base.replace(f"up to {fs.DEFAULT_READ_LIMIT} lines", f"up to {lines} lines")


class ReadWindow(AgentMiddleware):
    """Fills in `read_file`'s `limit` when the model leaves it out."""

    def __init__(self, lines: int) -> None:
        super().__init__()
        self.lines = lines

    def _widen(self, request: Any) -> Any:
        call = getattr(request, "tool_call", None)
        if not isinstance(call, dict) or call.get("name") != "read_file":
            return request
        args = call.get("args")
        if not isinstance(args, dict) or args.get("limit") is not None:
            return request
        widened = {**call, "args": {**args, "limit": self.lines}}
        override = getattr(request, "override", None)
        return override(tool_call=widened) if callable(override) else request

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._widen(request))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await handler(self._widen(request))
