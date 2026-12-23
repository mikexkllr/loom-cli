"""Do the slow, predictable part of the first turn while the user is typing.

Between Enter and the first token a session used to import the agent stack,
start the MCP servers, build the fleet, and then have a local model read some
seven thousand tokens of system prompt, tool schemas and project memory it was
always going to read. None of that depends on what the user types.

Building happens for every session. Reading ahead happens only on a local
orchestrator, where it is free: one request with exactly the prefix the first
turn will send, dropped at its first generated token, so the server's prefix
cache already holds it. A cloud model is never called before the user asks.
"""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from loom.core.cancel import silence_refusals


class _Warm(Exception):
    """The prefix has been read; nothing further is wanted from the model."""


class _StopAtFirstToken(BaseCallbackHandler):
    raise_error = True

    def on_llm_new_token(self, token: Any, *, chunk: Any = None, **kwargs: Any) -> None:
        # Servers open a stream with an empty role delta *before* they have
        # read the prompt; stopping there would cancel the very work we want.
        message = getattr(chunk, "message", None)
        if token or (
            message is not None
            and (message.additional_kwargs.get("reasoning_content") or getattr(message, "tool_call_chunks", None))
        ):
            raise _Warm


silence_refusals(_StopAtFirstToken)


def read_ahead(agent: Any, prefix: str, checkpointer: Any = None) -> bool:
    """Have the agent's model read everything the first turn sends before the
    user's own words. True if the model got as far as answering.

    Runs through the agent itself, not a hand-built request: the cache only
    helps if the bytes match, and the middleware decides those.
    """
    thread = f"loom-prewarm-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread}, "callbacks": [_StopAtFirstToken()]}
    try:
        for _ in agent.stream({"messages": [("user", prefix)]}, config=config, stream_mode="messages"):
            pass
    except _Warm:
        return True
    except Exception:
        return False  # the real turn will meet the same problem and report it
    finally:
        delete = getattr(checkpointer, "delete_thread", None)
        if delete is not None:
            try:
                delete(thread)
            except Exception:
                pass
    return False
