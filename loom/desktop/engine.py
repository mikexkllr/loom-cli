"""One conversation, one process: a Session that speaks JSON lines.

The host writes commands to stdin and reads events from stdout, one JSON object
per line.

Commands: ``send`` (text, images), ``interrupt``, ``answer`` (id, choice,
feedback), ``options`` (mode, effort), ``undo``, ``compact``, ``quit``.

Events: ``ready``, ``turn_start``, ``thinking``/``text`` (agent, delta),
``tool`` (id, agent, name, brief, diff …), ``tool_result``, ``approval``,
``approval_done``, ``notice``, ``agent_done``, ``turn_end`` (status, receipt),
``undone``, ``compacted``, ``error``.

``agent`` is ``""`` for the orchestrator, else the id of the ``task`` tool call
the subagent is working on, so a page can nest its work under that call.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from loom.core import settings as settings_mod
from loom.core.text import message_text
from loom.ui.repl import Session, _result_text

Emit = Callable[[dict], None]

MODES = ("default", "accept-edits", "plan", "yolo")
# A tool result is a preview in the page; the model still gets all of it.
_RESULT_CHARS = 12_000
_DIFF_LINES = 400


@dataclass
class Options:
    """How a conversation runs. ``model`` empty = the configured orchestrator."""

    kind: str = "code"  # "code": an agent in a project | "chat": a conversation
    mode: str = "default"
    model: str = ""
    effort: str = ""
    local_only: bool = False
    airgap: bool = False
    thread_id: str = ""
    resumed: bool = False
    carry: str = ""  # a /compact summary the next message still has to deliver

    @classmethod
    def parse(cls, data: dict) -> "Options":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and v is not None}
        opts = cls(**known)
        if opts.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if opts.kind not in ("code", "chat"):
            raise ValueError("kind must be code or chat")
        return opts


class _Notices:
    """File the session's console prints to. What the REPL would have said in
    passing ("model not pulled — …") becomes a ``notice`` event."""

    encoding = "utf-8"

    def __init__(self, emit: Emit) -> None:
        self._emit = emit
        self._buf = ""

    def write(self, text: str) -> int:
        self._buf += text
        return len(text)

    def flush(self) -> None:
        text, self._buf = self._buf.strip(), ""
        if text:
            self._emit({"type": "notice", "text": text})

    def isatty(self) -> bool:
        return False


class _SilentWeave:
    """Stands in for the terminal transcript. Asides are the one thing the turn
    says through it that the page must hear."""

    working = None

    def __init__(self, emit: Emit) -> None:
        self._emit = emit
        self._stack: list = []

    def aside(self, message: Any, *, style: str = "") -> None:
        bad = "bad" in f"{style} {getattr(message, 'style', '')}"
        self._emit({"type": "notice", "text": getattr(message, "plain", str(message)), "level": "bad" if bad else "warn"})

    def __getattr__(self, name: str) -> Callable[..., None]:
        return lambda *a, **k: None


@dataclass
class _Tasks:
    """Which ``task`` call each nested stream namespace belongs to. Namespaces
    carry LangGraph's own ids, so they bind to calls in delegation order — the
    same rule as ``Session._attribute_ns``, keeping the call id as well."""

    pending: list[tuple[str, str]] = field(default_factory=list)
    bound: dict[str, tuple[str, str]] = field(default_factory=dict)

    def note(self, call: dict) -> None:
        role = (call.get("args") or {}).get("subagent_type") or "general-purpose"
        self.pending.append((call.get("id") or "", role))

    def owner(self, ns: tuple) -> tuple[str, str]:
        if not ns:
            return "", "orchestrator"
        key = ns[0]
        if key not in self.bound and self.pending:
            self.bound[key] = self.pending.pop(0)
        return self.bound.get(key, ("", "subagent"))


def _shown(diff: list[str]) -> list[str]:
    if len(diff) <= _DIFF_LINES:
        return diff
    return [*diff[:_DIFF_LINES], f"… {len(diff) - _DIFF_LINES} more lines"]


class DesktopSession(Session):
    """A Session whose transcript is a stream of events."""

    def __init__(self, settings: settings_mod.Settings, cwd: str, options: Options, emit: Emit) -> None:
        self.emit = emit
        self.options = options
        super().__init__(
            settings,
            cwd,
            plan=options.mode == "plan",
            yolo=options.mode == "yolo",
            accept_edits=options.mode == "accept-edits",
            local_only=options.local_only,
            airgap=options.airgap and options.kind == "code",
        )
        self._mute()
        self._apply_model()
        self.images: list[dict] = []
        self.stop_requested = threading.Event()
        self.stops = 0  # how often Stop was pressed; a queued message notes it
        self.closing = False
        self._stop_lock = threading.Lock()
        self._diffs: dict[str, list[str]] = {}  # call id -> diff, taken before the write
        self._waiting: dict[str, queue.Queue] = {}
        if options.thread_id:
            self.thread_id = options.thread_id
            self._memory_sent = options.resumed
        self.pending_context = options.carry or None

    # ----- plumbing the REPL draws with
    def _mute(self) -> None:
        self.console.file = _Notices(self.emit)  # type: ignore[assignment]
        self.console.width = 400
        self.weave = _SilentWeave(self.emit)  # type: ignore[assignment]

    def reload_settings(self) -> None:
        super().reload_settings()
        self._mute()
        self._apply_model()

    def _apply_model(self) -> None:
        """The model picked in the window, for this conversation only."""
        models = self.settings.models
        if self.options.effort:
            models.effort = self.options.effort
        if not self.options.model:
            return
        models.orchestrator = self.options.model
        if self.local_only:
            # local-only runs the orchestrator on the general-purpose model.
            models.subagents = {**models.subagents, "general-purpose": self.options.model}

    def _build_bundle(self):
        if self.options.kind == "chat":
            from loom.desktop.chat import build_chat

            return build_chat(self.settings, self.checkpointer, local_only=self.local_only)
        return super()._build_bundle()

    def _root_parts(self) -> list[str]:
        return [] if self.options.kind == "chat" else super()._root_parts()

    def _context_parts(self) -> list[str]:
        return [] if self.options.kind == "chat" else super()._context_parts()

    def _prepare_text(self, text: str) -> Any:
        prepared = super()._prepare_text(text)
        images, self.images = self.images, []
        if not images:
            return prepared
        return [
            {"type": "text", "text": prepared},
            *({"type": "image", "base64": i["data"], "mime_type": i["mime"]} for i in images),
        ]

    # ----- stopping
    def stop_turn(self) -> None:
        """From any thread: end the running turn as Ctrl-C would."""
        with self._stop_lock:
            self.stops += 1
            self.stop_requested.set()
        # Before the open questions are answered: a "no" sends the agent straight
        # back to its model.
        if self._cancel is not None:
            self._cancel.cancel()
        for waiter in list(self._waiting.values()):
            waiter.put(("no", ""))

    def _interruptible(self, stream: Any, first_look: Callable[[Any], None] | None = None):
        """``stream``, drained on a helper thread. A blocked ``next()`` cannot
        be interrupted portably, and a model that is thinking blocks it for a
        minute; polling a queue notices the stop button at once.
        ``first_look`` sees each item before the stream moves on."""
        if self.stop_requested.is_set():
            raise KeyboardInterrupt
        items: queue.Queue = queue.Queue(maxsize=256)
        done = object()
        abandoned = threading.Event()

        def put(item: Any) -> None:
            while not abandoned.is_set():
                try:
                    return items.put(item, timeout=0.2)
                except queue.Full:
                    continue

        def drain() -> None:
            try:
                for item in stream:
                    if first_look is not None:
                        first_look(item)
                    put(item)
                    if abandoned.is_set():
                        return
                put(done)
            except BaseException as exc:  # noqa: BLE001 — re-raised on the turn's thread
                put(exc)

        threading.Thread(target=drain, name="loom-stream", daemon=True).start()
        try:
            while True:
                if self.stop_requested.is_set():
                    raise KeyboardInterrupt
                try:
                    item = items.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is done:
                    return
                if isinstance(item, BaseException):
                    if self.stop_requested.is_set():
                        raise KeyboardInterrupt  # it broke because it was stopped
                    raise item
                yield item
        finally:
            abandoned.set()

    def _invoke(self, agent: Any, inputs: Any, run_config: dict) -> Any:
        once = (super(DesktopSession, self)._invoke(agent, inputs, run_config) for _ in (0,))
        return next(iter(list(self._interruptible(once))))

    # ----- the transcript
    def _note_diffs(self, item: Any) -> None:
        """Without an approval in between, the file may be written by the time
        the page is told about the call."""
        _ns, mode, payload = item
        if mode != "updates":
            return
        for update in (payload or {}).values():
            messages = update.get("messages") if isinstance(update, dict) else None
            for msg in messages if isinstance(messages, list) else []:
                for call in getattr(msg, "tool_calls", None) or []:
                    if call["name"] in ("write_file", "edit_file") and call.get("id"):
                        self._diffs[call["id"]] = self._diff_lines(call["name"], call.get("args") or {})

    def _stream(self, agent, inputs, run_config) -> str | None:
        stream = agent.stream(inputs, config=run_config, stream_mode=["updates", "messages"], subgraphs=True)
        tasks = _Tasks()
        streamed: dict[str, str] = {}  # message id -> text already sent
        final: str | None = None
        for ns, mode, payload in self._interruptible(stream, self._note_diffs):
            agent_id, role = tasks.owner(ns)
            if mode == "messages":
                self._emit_chunk(payload[0], payload[1] or {}, agent_id, role, streamed)
                continue
            for node, update in (payload or {}).items():
                # "Summarization.before_model" and its like rewrite history;
                # what they return was already said.
                messages = update.get("messages") if isinstance(update, dict) and "." not in node else None
                if not isinstance(messages, list):
                    continue
                for msg in messages:
                    kind = getattr(msg, "type", "")
                    if kind == "tool":
                        self._emit_result(msg, agent_id)
                    elif kind == "ai":
                        for call in msg.tool_calls or []:
                            if call["name"] == "task":
                                tasks.note(call)
                            self._emit_call(call, agent_id)
                        text = message_text(msg)
                        if not text.strip():
                            continue
                        if msg.id not in streamed:
                            self.emit({"type": "text", "agent": agent_id, "role": role, "delta": text})
                        if not ns:
                            final = text
        return final

    def _emit_chunk(self, chunk: Any, meta: dict, agent_id: str, role: str, streamed: dict[str, str]) -> None:
        if type(chunk).__name__ != "AIMessageChunk" or meta.get("lc_source") == "summarization":
            return
        text, thinking = self._chunk_parts(chunk)
        if thinking:
            self.emit({"type": "thinking", "agent": agent_id, "role": role, "delta": thinking})
        if text:
            streamed[chunk.id] = text
            self.emit({"type": "text", "agent": agent_id, "role": role, "delta": text})

    def _emit_call(self, call: dict, agent_id: str) -> None:
        name, args = call["name"], call.get("args") or {}
        event: dict = {
            "type": "tool", "id": call.get("id") or "", "agent": agent_id, "name": name,
            "brief": self._call_args_brief(call),
        }
        if name in ("write_file", "edit_file"):
            noted = self._diffs.pop(event["id"], None)
            lines = self._diff_lines(name, args) if noted is None else noted
            # Counted here: the page gets a long diff cut short. The first two
            # lines are the file's names, which begin with +++ and ---.
            event.update(diff=_shown(lines), stat=[sum(line[:1] == sign for line in lines[2:]) for sign in "+-"])
        elif name == "write_todos":
            event["todos"] = args.get("todos") or []
        elif name in ("task", "consult"):
            target = args.get("subagent_type") or ("advisor" if name == "consult" else "general-purpose")
            origin = self.model_origin(target)
            event.update(
                role=target,
                prompt=str(args.get("description") or args.get("question") or ""),
                model=origin[0] if origin else "",
                local=bool(origin and origin[1]),
            )
        else:
            event["args"] = {k: str(v)[:2000] for k, v in args.items()}
        self.emit(event)

    def _emit_result(self, msg: Any, agent_id: str) -> None:
        text = _result_text(getattr(msg, "content", ""))
        self.emit(
            {
                "type": "tool_result",
                "id": getattr(msg, "tool_call_id", "") or "",
                "agent": agent_id,
                "name": getattr(msg, "name", "") or "",
                "text": text[:_RESULT_CHARS],
                "truncated": len(text) > _RESULT_CHARS,
                "error": getattr(msg, "status", "") == "error" or text[:5].lower() == "error",
            }
        )

    def _absorb_result(self, result) -> str | None:
        messages = result.get("messages", []) if isinstance(result, dict) else []
        if not messages:
            return None
        text = message_text(messages[-1])
        self.emit({"type": "text", "agent": "", "role": "orchestrator", "delta": text})
        return text

    # ----- approvals
    def _confirm(self, tool_name: str, tool_input: dict, reason: str) -> "bool | tuple[bool, str]":
        """Ask in the window. Runs on a tool worker thread and blocks it alone:
        parallel calls each get their own card."""
        key = self._allow_key(tool_name, reason)
        if key in self.session_allowed:
            return True
        ask_id = uuid.uuid4().hex[:12]
        # Registered before looking: a stop in between must find the waiter.
        waiter = self._waiting[ask_id] = queue.Queue()
        if self.stop_requested.is_set():
            self._waiting.pop(ask_id, None)
            return False
        args = {k: str(v)[:4000] for k, v in (tool_input or {}).items() if k not in ("old_string", "new_string", "content")}
        if "path" in args:
            args.pop("file_path", None)
        self.emit(
            {
                "type": "approval", "id": ask_id, "name": tool_name, "args": args, "reason": reason,
                "remember": key, "diff": _shown(self._diff_lines(tool_name, tool_input or {})),
            }
        )
        try:
            choice, feedback = waiter.get()
        finally:
            self._waiting.pop(ask_id, None)
        self.emit({"type": "approval_done", "id": ask_id, "choice": choice})
        if choice == "always":
            self.session_allowed.add(key)
        return True if choice in ("yes", "always") else (False, feedback)

    def answer(self, ask_id: str, choice: str, feedback: str = "") -> None:
        waiter = self._waiting.get(ask_id)
        if waiter is not None:
            waiter.put((choice if choice in ("yes", "always") else "no", feedback))

    # ----- one turn, start to receipt
    def turn(self, text: str, images: list[dict] | None = None, stops: int | None = None) -> None:
        """``stops`` is ``self.stops`` as the message came in: a Stop pressed
        while it waited its turn was meant for it."""
        with self._stop_lock:
            if stops is None or stops == self.stops:
                self.stop_requested.clear()
        self._diffs.clear()
        self.images = list(images or [])
        origin = self.model_origin("orchestrator") or ("", False)
        self.emit({"type": "turn_start", "model": origin[0], "local": origin[1]})
        crashed = False
        reply = None
        try:
            reply = self.run_turn(text)
        except Exception as exc:  # noqa: BLE001 — one bad turn must not end the chat
            crashed = True
            self.emit({"type": "notice", "level": "bad", "text": f"{type(exc).__name__}: {exc}"})
        self.console.file.flush()
        failed = crashed or self.last_turn_failed or self.bundle is None
        status = "failed" if failed else "interrupted" if self._interrupted else "complete"
        origin = self.model_origin("orchestrator") or origin
        self.emit(
            {
                "type": "turn_end", "status": status, "receipt": receipt(self),
                "model": origin[0], "local": origin[1],
                "plan_ready": bool(self.plan and reply and status == "complete"),
            }
        )


def receipt(session: Session) -> dict:
    """The turn's cost, and the conversation's: the numbers the CLI prints."""
    tracker = session.tracker
    reference = tracker.cloud_reference()

    def part(usage: Any) -> dict:
        (li, lo), (ci, co) = usage.tokens(usage.local), usage.tokens(usage.cloud)
        return {
            "local_tokens": li + lo, "cloud_tokens": ci + co, "output_tokens": lo + co,
            "cost_usd": round(usage.cloud_cost, 6), "estimated": usage.has_estimates(),
            "saved_usd": round(usage.savings(reference), 6), "local_share": round(usage.local_share(), 4),
        }

    roles = [
        {
            "role": actor.role, "model": actor.model, "local": actor.is_local, "calls": u.calls,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(tracker.turn.cost_of(actor, u), 6),
        }
        for actor, u in tracker.turn.rows()
    ]
    return {"turn": part(tracker.turn), "session": part(tracker.session), "saved_vs": reference, "roles": roles}


# ---------------------------------------------------------------------------
# The process
# ---------------------------------------------------------------------------


def serve(session: DesktopSession, commands: "queue.Queue[dict | None]") -> None:
    """Run commands in order on this thread until ``quit``. What must act while
    a turn runs (``interrupt``, ``answer``) is handled by the reader instead."""
    session.prewarm()
    while (cmd := commands.get()) is not None:
        op = cmd.get("op")
        try:
            if op == "send":
                if not session.closing:
                    session.turn(str(cmd.get("text") or ""), cmd.get("images"), cmd.get("_stops"))
            elif op == "options":
                _set_options(session, cmd)
            elif op == "undo":
                from loom.core import undo

                session.emit({"type": "undone", "files": [str(p) for p in undo.undo_last(session.cwd)]})
            elif op == "compact":
                from loom.ui import slash

                before = session.thread_id
                slash.dispatch(session, "/compact")
                session.console.file.flush()
                session.emit(
                    {"type": "compacted", "ok": session.thread_id != before, "thread_id": session.thread_id,
                     "summary": session.pending_context or ""}
                )
        except Exception as exc:  # noqa: BLE001 — report it and keep the conversation
            session.emit({"type": "notice", "level": "bad", "text": f"{op} failed: {type(exc).__name__}: {exc}"})


def _set_options(session: DesktopSession, cmd: dict) -> None:
    """Mode, model and effort can change mid-conversation: the thread lives in
    the checkpointer, so a rebuilt agent continues it."""
    opts = session.options
    mode = cmd.get("mode")
    if mode in MODES and mode != session.mode:
        session.set_mode(mode)
        opts.mode = mode
    changed = False
    for name in ("model", "effort", "local_only", "airgap"):
        if name in cmd and cmd[name] != getattr(opts, name):
            setattr(opts, name, cmd[name])
            changed = True
    if changed:
        session.local_only = bool(opts.local_only)
        session.airgap = bool(opts.airgap) and opts.kind == "code"
        session.settings.models.effort = ""
        session.reload_settings()
        session.rebuild()


def read_commands(source: Any, session: DesktopSession, commands: "queue.Queue[dict | None]") -> None:
    for line in source:
        try:
            cmd = json.loads(line)
        except ValueError:
            continue
        if not isinstance(cmd, dict):
            continue
        op = cmd.get("op")
        if op == "interrupt":
            session.stop_turn()
        elif op == "answer":
            session.answer(str(cmd.get("id")), str(cmd.get("choice")), str(cmd.get("feedback") or ""))
        elif op == "quit":
            break
        else:
            commands.put({**cmd, "_stops": session.stops} if op == "send" else cmd)
    # The host is gone or wants us gone: nothing may outlive it.
    session.closing = True
    session.stop_turn()
    commands.put(None)


def main(root: str, options_json: str) -> int:
    # stdout is the protocol. Anything else that prints — a library, an MCP
    # server's child, a hook — must not land in the middle of it.
    wire = os.fdopen(os.dup(1), "w", encoding="utf-8", errors="replace", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str)
        with lock:
            try:
                wire.write(line + "\n")
                wire.flush()
            except (BrokenPipeError, ValueError):
                pass

    try:
        options = Options.parse(json.loads(options_json))
        Path(root).mkdir(parents=True, exist_ok=True)
        os.chdir(root)
        settings = settings_mod.load_settings(root)
        session = DesktopSession(settings, root, options, emit)
    except Exception as exc:  # noqa: BLE001 — the page is the only place to say it
        emit({"type": "error", "text": f"{type(exc).__name__}: {settings_mod.explain(exc)}"})
        return 1
    from loom.core import telemetry

    with telemetry.swallowing("desktop.telemetry"):
        telemetry.activate(root)
    commands: queue.Queue = queue.Queue()
    stdin = os.fdopen(os.dup(0), "r", encoding="utf-8")
    threading.Thread(target=read_commands, args=(stdin, session, commands), daemon=True).start()
    emit({"type": "ready", "thread_id": session.thread_id})
    serve(session, commands)
    telemetry.flush()
    from loom.core.mcp import shutdown_mcp

    shutdown_mcp()
    return 0


if __name__ == "__main__":  # source installs; a frozen app runs `loom desktop-engine`
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
