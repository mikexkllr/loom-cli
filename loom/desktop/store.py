"""What the desktop app remembers between launches.

Chats live in ``~/.loom/desktop``: an index (``chats.json``) and one transcript
per chat, the events the page drew, so reopening a chat shows what was there.
What the *model* remembers is LangGraph's checkpoint, kept where the CLI keeps
it — a Code chat is also a session ``loom -r`` can continue in the terminal, and
a terminal session can be opened here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from loom.core import config as cfg
from loom.core.text import message_text


def home() -> Path:
    d = cfg.USER_CONFIG_DIR / "desktop"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    """Replace ``path`` in one step: a crash mid-write must not cost the index."""
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return data if isinstance(data, type(default)) else default


def _set_aside_if_broken(path: Path) -> None:
    """The next save would overwrite an unreadable list; keep it to repair."""
    try:
        if isinstance(json.loads(path.read_text(encoding="utf-8")), list):
            return
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        pass
    try:
        os.replace(path, path.with_suffix(".broken.json"))
    except OSError:
        pass


class Transcript:
    """The events of one chat, with streamed deltas joined into blocks.

    A block is written once it is closed, so the file stays small and a reload
    in the middle of an answer still gets the text so far from memory.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.events: list[dict] = []
        self._open: dict[str, dict] = {}
        self._cut_off = False  # the last line was never finished
        if path.exists():
            text = path.read_bytes().decode("utf-8", errors="replace")
            self._cut_off = bool(text) and not text.endswith("\n")
            for line in text.split("\n"):  # splitlines() also splits at U+2028
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # a line cut off by a crash
                if isinstance(event, dict):
                    self.events.append(event)

    def add(self, event: dict) -> None:
        agent = event.get("agent", "")
        if event["type"] in ("text", "thinking"):
            block = self._open.get(agent)
            if block is not None and block["type"] == event["type"]:
                block["delta"] += event["delta"]
                return
            self._close(agent)
            block = dict(event)
            self._open[agent] = block
            self.events.append(block)
            return
        if event["type"] == "turn_end":
            self.close()
        else:
            self._close(agent)
        self.events.append(event)
        self._append(event)

    def close(self) -> None:
        """Write out every block still open."""
        for name in list(self._open):
            self._close(name)

    def _close(self, agent: str) -> None:
        block = self._open.pop(agent, None)
        if block is not None:
            self._append(block)

    def _append(self, event: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", errors="replace", newline="\n") as fh:
            fh.write(("\n" if self._cut_off else "") + json.dumps(event, ensure_ascii=False) + "\n")
        self._cut_off = False


class Store:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._dir = home()
        self._index = self._dir / "chats.json"
        _set_aside_if_broken(self._index)
        self.chats: dict[str, dict] = {
            row["id"]: row for row in _read_json(self._index, []) if isinstance(row, dict) and row.get("id")
        }
        self._prefs_path = self._dir / "prefs.json"
        self.prefs: dict = _read_json(self._prefs_path, {})

    # ----- chats
    def create(self, kind: str, project: str, options: dict, *, title: str = "", thread_id: str = "") -> dict:
        from loom.core.sessions import new_thread_id

        row = {
            "id": uuid.uuid4().hex[:12], "kind": kind, "project": project, "title": title,
            "thread_id": thread_id or new_thread_id(), "created": _now(), "updated": _now(),
            "options": options, "started": bool(thread_id),
        }
        with self._lock:
            self.chats[row["id"]] = row
            self.save()
        return row

    def update(self, chat_id: str, **fields: Any) -> dict:
        with self._lock:
            row = self.chats[chat_id]
            row.update(fields)
            self.save()
            return dict(row)

    def touch(self, chat_id: str) -> None:
        self.update(chat_id, updated=_now())

    def delete(self, chat_id: str) -> None:
        with self._lock:
            row = self.chats.pop(chat_id, None)
            self.save()
        if row is None:
            return
        self.transcript_path(chat_id).unlink(missing_ok=True)
        shutil.rmtree(self._dir / "uploads" / chat_id, ignore_errors=True)
        if row["kind"] == "chat":  # a Code chat's thread also belongs to the CLI
            _forget_thread(self.workspace(), row["thread_id"])

    def save(self) -> None:
        with self._lock:
            _write_json(self._index, list(self.chats.values()))

    def rows(self) -> list[dict]:
        with self._lock:
            return sorted((dict(r) for r in self.chats.values()), key=lambda r: r["updated"], reverse=True)

    def transcript_path(self, chat_id: str) -> Path:
        return self._dir / "transcripts" / f"{chat_id}.jsonl"

    def transcript(self, chat_id: str) -> Transcript:
        return Transcript(self.transcript_path(chat_id))

    def workspace(self) -> Path:
        """The directory plain chats run in: no project, only Loom's own state."""
        d = self._dir / "workspace"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ----- preferences and projects
    def set_prefs(self, **values: Any) -> dict:
        with self._lock:
            self.prefs.update(values)
            _write_json(self._prefs_path, self.prefs)
            return dict(self.prefs)

    def add_project(self, path: str) -> str:
        if not path:
            raise ValueError("choose a folder first")
        root = str(Path(path).expanduser().resolve())
        if not Path(root).is_dir():
            raise ValueError(f"not a folder: {root}")
        projects = [p for p in self.prefs.get("projects", []) if p != root]
        self.set_prefs(projects=[root, *projects][:30])
        return root

    def remove_project(self, path: str) -> None:
        self.set_prefs(projects=[p for p in self.prefs.get("projects", []) if p != path])

    # ----- sessions begun in the terminal
    def terminal_sessions(self, project: str) -> list[dict]:
        """This project's CLI sessions that no chat here continues yet."""
        from loom.core import sessions

        if not (Path(project) / ".loom" / "sessions.json").exists():
            return []  # load_index would create .loom in a folder merely looked at
        known = {r["thread_id"] for r in self.chats.values()}
        rows = [r for r in sessions.load_index(project) if isinstance(r, dict) and r.get("thread_id")]
        fresh = [
            {k: r.get(k, "") for k in ("thread_id", "title", "updated", "turns")}
            for r in rows if r["thread_id"] not in known
        ]
        return sorted(fresh, key=lambda r: str(r["updated"]), reverse=True)

    def open_terminal_session(self, project: str, thread_id: str, options: dict) -> dict:
        row = next((r for r in self.terminal_sessions(project) if r["thread_id"] == thread_id), None)
        if row is None:
            raise ValueError("no such session in this project")
        chat = self.create("code", project, options, title=row["title"], thread_id=thread_id)
        transcript = self.transcript(chat["id"])
        for event in thread_events(project, thread_id, row["title"]):
            transcript.add(event)
        transcript.close()
        return chat


def _checkpointer(cwd: Path | str) -> Any:
    from loom.core.sessions import make_checkpointer

    return make_checkpointer(cwd)[0]


def _forget_thread(cwd: Path, thread_id: str) -> None:
    from loom.core import telemetry

    with telemetry.swallowing("desktop.forget_thread"):
        saver = _checkpointer(cwd)
        saver.delete_thread(thread_id)
        saver.conn.close()


def _thread_messages(project: str, thread_id: str) -> list[Any]:
    """The messages of a checkpointed agent thread.

    deepagents stores them as deltas, which only a graph with the same state
    schema can add up; this one has that and nothing else, so reading a session
    needs no model and builds no fleet.
    """
    from deepagents.graph import DeepAgentState
    from langgraph.graph import START, StateGraph

    graph = StateGraph(DeepAgentState)
    graph.add_node("model", lambda state: {})
    graph.add_edge(START, "model")
    saver = _checkpointer(project)
    try:
        state = graph.compile(checkpointer=saver).get_state({"configurable": {"thread_id": thread_id}})
        return list((state.values or {}).get("messages") or [])
    finally:
        if hasattr(saver, "conn"):
            saver.conn.close()


def thread_events(project: str, thread_id: str, title: str = "") -> list[dict]:
    """A checkpointed conversation as page events."""
    messages = _thread_messages(project, thread_id)
    events: list[dict] = []
    for msg in messages:
        kind = getattr(msg, "type", "")
        if kind == "human":
            events.append({"type": "user", "text": _typed(message_text(msg), title)})
        elif kind == "ai":
            text = message_text(msg)
            if text.strip():
                events.append({"type": "text", "agent": "", "role": "orchestrator", "delta": text})
            for call in msg.tool_calls or []:
                args = {k: str(v)[:2000] for k, v in (call.get("args") or {}).items()}
                brief = next((args[k] for k in ("file_path", "path", "command", "pattern", "url", "subagent_type") if args.get(k)), "")
                events.append(
                    {"type": "tool", "id": call.get("id") or "", "agent": "", "name": call["name"],
                     "brief": brief.splitlines()[0][:100] if brief else "", "args": args}
                )
        elif kind == "tool":
            text = message_text(msg)
            events.append(
                {"type": "tool_result", "id": msg.tool_call_id, "agent": "", "name": msg.name or "",
                 "text": text[:12_000], "truncated": len(text) > 12_000, "error": msg.status == "error"}
            )
    return events


def _typed(text: str, title: str) -> str:
    """What the user typed in a first message that also carries the project
    memory and repo map. The session's title is its beginning. A resumed
    session is told the project root again, in front of any later message."""
    text = re.sub(r"\A\[Project root\]\n[^\n]*\n\n", "", text)
    if not text.startswith(("[Project root]", "[Project memory", "[Repo map]", "[Summary of")):
        return text
    # The title had its whitespace squeezed (sessions.record).
    opening = r"\s+".join(map(re.escape, title.split()[:4]))
    starts = [m.start() for m in re.finditer(rf"(?<=\n\n){opening}", text)] if opening else []
    return text[starts[-1]:] if starts else text.rsplit("\n\n", 1)[-1]
