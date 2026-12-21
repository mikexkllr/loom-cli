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

Lines are not a size, though: 2000 lines of G-code came to 53K tokens in one
Terminal-Bench read, since numbers tokenize far worse than the four characters
a token deepagents' own cap assumes. So a default read also stops at 50 KB, as
opencode's does, at a line boundary and with the offset to read on from; and a
default read that fills the whole window says the file may go on, which
deepagents' output never does.
"""

from __future__ import annotations

import re
from typing import Any, Callable

try:
    from langchain.agents.middleware import AgentMiddleware
except Exception:  # pragma: no cover

    class AgentMiddleware:  # type: ignore[no-redef]
        pass


MIN_LINES = 100
MAX_LINES = 2000
MAX_CHARS = 50_000

# deepagents' gutter: the line number (``12``, or ``12.1`` for the second chunk
# of a long line), right-aligned, then two spaces.
_ROW = re.compile(r"^\s*(\d+)(\.\d+)?  ")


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

    def _widen(self, request: Any) -> tuple[Any, bool]:
        call = getattr(request, "tool_call", None)
        if not isinstance(call, dict) or call.get("name") != "read_file":
            return request, False
        args = call.get("args")
        if not isinstance(args, dict) or args.get("limit") is not None:
            return request, False
        override = getattr(request, "override", None)
        if not callable(override):
            return request, False
        return override(tool_call={**call, "args": {**args, "limit": self.lines}}), True

    def _fit(self, result: Any) -> Any:
        """Cap a default read at MAX_CHARS and say where it stopped."""
        content = getattr(result, "content", None)
        if not isinstance(content, str) or getattr(result, "status", None) == "error":
            return result  # an image's content blocks, an error, a Command
        rows = content.split("\n")
        numbered = [m for m in (_ROW.match(r) for r in rows) if m]
        if not numbered:
            return result
        first = int(numbered[0].group(1))
        note = ""
        if len(content) > MAX_CHARS:
            kept = content[: content.rfind("\n", 0, MAX_CHARS) + 1].rstrip("\n")
            last_row = _ROW.match(kept.rsplit("\n", 1)[-1])
            if last_row is None:
                return result
            last = int(last_row.group(1))
            note = (
                f"\n\n[Read stopped at 50 KB: lines {first}–{last} shown. Read on "
                f"with offset={last}, or grep for what you need.]"
            )
            content = kept
        elif sum(1 for m in numbered if m.group(2) is None) >= self.lines:
            last = int(numbered[-1].group(1))
            note = f"\n\n[Lines {first}–{last} shown; the file may go on. Read on with offset={last}.]"
        if not note:
            return result
        copy = getattr(result, "model_copy", None)
        return copy(update={"content": content + note}) if callable(copy) else result

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        request, widened = self._widen(request)
        result = handler(request)
        return self._fit(result) if widened else result

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        request, widened = self._widen(request)
        result = await handler(request)
        return self._fit(result) if widened else result
