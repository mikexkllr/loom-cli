"""The interactive Loom REPL — a chat UI that lives in the terminal.

Launched by ``loom`` with no task (or ``loom chat``). prompt_toolkit drives the
input line (history, key bindings, the status line); Rich draws everything
else through :mod:`loom.ui.render`.

The transcript is drawn as a **weave**: the orchestrator holds a rail down the
left gutter, and every subagent it delegates to opens its own indented rail
beside it, coloured warm when the work is local and free and cool when it is
billed. A turn's shape — who did what, where, and what it cost — is legible
without reading any of the prose. Slash commands (``/help``, ``/model``,
``/resume`` …) are handled without touching the model.
"""

from __future__ import annotations

import contextlib
import difflib
import itertools
import signal
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rich.markup import escape
from rich.text import Text

from loom.core import hooks as hooks_engine
from loom.core import repomap
from loom.core import sessions as sessions_mod
from loom.core import settings as settings_mod
from loom.core import telemetry
from loom.core import undo
from loom.core.settings import Settings
from loom.core.cancel import TurnCancel
from loom.core.text import message_text
from loom.core.usage import UsageTracker
from loom.middleware import policy
from loom.tools import sandbox
from loom.tools.shell import kill_running
from loom.ui import banner as banner_mod
from loom.ui import render, slash
from loom.ui.render import Thread, Weave, ink
from loom.ui.theme import make_console

# Project memory files, first match wins (Claude Code reads CLAUDE.md; Loom's
# own is LOOM.md but we honor the ecosystem names too).
MEMORY_FILES = ("LOOM.md", "CLAUDE.md", "AGENTS.md")


# HTTP statuses that mean "this request will be refused again as sent": the
# key, the account's credit or plan limit, or access to the model. Retrying
# such a turn only repeats the error after re-sending everything.
_REFUSAL_HINTS = {
    401: "Not retrying. The API key was rejected: check it with /doctor.",
    402: "Not retrying. The account is out of credit or over its plan's usage limit: check the provider's billing page.",
    403: "Not retrying. This key may not use this model, or the provider blocks this client: check the provider's console.",
}


def _result_text(content) -> str:
    """A tool result as the one line the transcript shows. Content blocks are
    named, not dumped: an image `read_file` printed its base64 as the preview."""
    if not isinstance(content, list):
        return str(content or "").strip()
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif isinstance(block, dict):
            data = block.get("base64") or block.get("data") or ""
            size = f", {len(data) * 3 // 4 // 1024 or 1} KB" if data else ""
            kind = block.get("mime_type") or block.get("type") or "content"
            parts.append(f"[{kind}{size}]")
    return "\n".join(p for p in parts if p).strip()


def _said_nothing(final_text: str | None, turn) -> bool:
    """True when a turn produced no answer *and* no model output at all.

    Empty final text alone is not enough — a turn can end on tool work with
    nothing left to say. Zero output tokens across every call is: nothing was
    generated, so nothing was done.
    """
    if (final_text or "").strip():
        return False
    return sum(mu.output_tokens for mu in turn.actors.values()) == 0


def _refused_by_provider(exc: BaseException) -> int | None:
    """The HTTP status of a provider refusal anywhere in ``exc``'s chain, else None."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        status = getattr(cur, "status_code", None)
        if status is None:
            status = getattr(getattr(cur, "response", None), "status_code", None)
        if isinstance(status, int) and status in _REFUSAL_HINTS:
            return status
        cur = cur.__cause__ or cur.__context__
    return None


@contextlib.contextmanager
def _stop_on_interrupt(cancel: TurnCancel) -> Iterator[None]:
    """Make Ctrl-C stop the turn's work before it unwinds the stream.

    LangGraph waits for its worker threads while the KeyboardInterrupt passes
    through it. Cancelling only once it arrived therefore meant waiting out the
    very shell command, generation or approval prompt it was meant to end.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum: int, frame: Any) -> None:
        cancel.cancel()
        kill_running()
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGINT, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before if before is not None else signal.default_int_handler)


class Session:
    """Mutable state for one interactive Loom session."""

    def __init__(
        self,
        settings: Settings,
        cwd: str = ".",
        *,
        plan=False,
        local_only=False,
        yolo=False,
        airgap=False,
        accept_edits=False,
        advisor_threshold: str | None = None,
        headless: bool = False,
    ) -> None:
        self.settings = settings
        self.cwd = Path(cwd).resolve()
        # Nobody at the keyboard (`loom "task"`): the agent is told a question
        # would end the task.
        self.headless = headless
        self.plan = plan
        self.local_only = local_only
        self.yolo = yolo
        self.accept_edits = accept_edits
        self.airgap = airgap
        # A per-run override of `models.advisor_threshold` (--advisor-threshold).
        # Kept here, not written into the settings, so it survives /model and
        # /setup reloading them mid-session.
        self.advisor_threshold = advisor_threshold
        # `/effort` is for this session: a settings reload must not undo it.
        self.effort_set = False
        self.vim = False
        # Tools approved with "don't ask again" — cleared when the session ends.
        self.session_allowed: set[str] = set()
        # One writer at a time on the terminal.
        #
        # LangGraph runs tool calls in worker threads (ToolNode fans them out
        # through an executor, and a stream that includes "messages" always
        # takes the executor path), so an approval prompt is drawn from a
        # different thread than the one streaming tokens. Whoever holds this
        # owns the screen: while the prompt is up the render loop stops drawing
        # instead of scrolling the question away, and two parallel tool calls
        # still can't interleave their prompts.
        #
        # Re-entrant because the same thread may both render and confirm — with
        # streaming off there is no waiter future, so LangGraph runs a lone task
        # inline on the main thread. Never held across ``next(stream)``: the
        # tool being approved is what the stream is waiting on, so holding it
        # there would deadlock.
        import threading

        self._draw_lock = threading.RLock()
        self._interrupted = False
        self.last_turn_failed = False
        self.console = make_console(settings.ui)
        self.weave = Weave(self.console, flat=not settings.ui.weave)
        self.messages: list = []
        self.bundle = None
        # The agent of the fleet most recently torn down by `rebuild()`. It can
        # no longer run a turn, but it shares the checkpointer, so it can still
        # read the thread — which is all `transcript()` needs between a
        # /model, /settings or mode switch and the next turn.
        self._retired_agent = None
        # Subagent attribution: a nested graph streams under a "tools:<id>"
        # namespace whose id is LangGraph's internal task id, not the `task`
        # tool-call id — so it can't be matched back to the call directly.
        # Instead we bind namespaces to the subagent_types seen in `task` calls,
        # in delegation order (see _attribute_ns). Reset per turn in
        # _stream_multi.
        self._pending_subagents: list[str] = []
        self._ns_role: dict[str, str] = {}
        self.thread_id = sessions_mod.new_thread_id()
        self.checkpointer, self.durable = sessions_mod.make_checkpointer(self.cwd)
        self.tracker = UsageTracker(settings.models)
        self.pending_context: str | None = None  # summary injected after /compact
        # `!cmd` runs the user typed since the last turn, sent with the next one.
        self.pending_shell: list[str] = []
        # The latest turn's answer, for `--output-format json` after a loop.
        self.last_answer: str | None = None
        self._memory_sent = False
        self._root_sent = False
        self._cancel: TurnCancel | None = None  # the running turn's
        # Background build of the fleet (see prewarm). `_generation` moves on
        # every rebuild, so a build that finishes late is never installed over
        # the settings that replaced it.
        self._warming: threading.Thread | None = None
        self._generation = 0
        self._unannounced = False  # a built fleet whose substitutions weren't shown yet
        sandbox.set_root(self.cwd)

    # ----- modes (Claude Code-style: default → accept-edits → plan → yolo)
    @property
    def approval_mode(self) -> str:
        if self.yolo:
            return "yolo"
        if self.accept_edits:
            return "accept-edits"
        return "default"

    @property
    def mode(self) -> str:
        """The Shift+Tab-cycled mode: plan wins over the approval modes."""
        return "plan" if self.plan else self.approval_mode

    def set_mode(self, mode: str) -> None:
        """Set the exclusive mode; entering/leaving plan rebuilds the agent
        (plan mode compiles a read-only orchestrator)."""
        was_plan = self.plan
        self.plan = mode == "plan"
        self.accept_edits = mode == "accept-edits"
        self.yolo = mode == "yolo"
        if self.plan != was_plan:
            self.rebuild()

    def cycle_approval_mode(self) -> str:
        order = ("default", "accept-edits", "plan", "yolo")
        nxt = order[(order.index(self.mode) + 1) % len(order)]
        self.set_mode(nxt)
        return nxt

    # Back-compat view used by /status and tests.
    @property
    def usage(self) -> dict:
        session = self.tracker.session
        ci, co = session.tokens(session.cloud)
        li, lo = session.tokens(session.local)
        return {
            "turns": self.tracker.turns,
            "input_tokens": ci + li,
            "output_tokens": co + lo,
            "cached_tokens": session.cache_read_tokens,
            "cloud_cost": session.cloud_cost,
            # True when any of that cost was priced against a model Loom has no
            # published price for. Shown wherever the figure is, or the same
            # number reads as billed in one place and estimated in another.
            "cost_estimated": session.has_estimates(),
            "orchestrator_share": session.orchestrator_share(),
        }

    # ----- lifecycle -----
    def reset(self) -> None:
        self.messages = []
        self._memory_sent = False
        self._root_sent = False
        self.pending_shell = []
        self.pending_context = None
        # New thread_id => the checkpointer's prior state is no longer referenced.
        self.thread_id = sessions_mod.new_thread_id()

    def resume(self, thread_id: str) -> None:
        """Continue ``thread_id``: its checkpointed history is the context."""
        self.thread_id = thread_id
        self.pending_context = None
        self._memory_sent = True  # the resumed thread already has its context
        self._root_sent = False  # the project may have moved, and older threads lack it

    def reload_settings(self) -> None:
        effort = self.settings.models.effort
        self.settings = settings_mod.load_settings(self.cwd)
        if self.effort_set:
            self.settings.models.effort = effort
        self.console = make_console(self.settings.ui)
        self.weave = Weave(self.console, flat=not self.settings.ui.weave)
        self.tracker.config = self.settings.models

    def rebuild(self) -> None:
        """Rebuild the orchestrator after a mode/model/settings change."""
        if getattr(self.bundle, "persistent", False):
            self._retired_agent = getattr(self.bundle, "agent", None) or self._retired_agent
        self.bundle = None  # lazily rebuilt on next turn
        self._generation += 1

    def _build_bundle(self):
        from loom.core.orchestrator import build_orchestrator

        return build_orchestrator(
            self.settings,
            plan=self.plan,
            local_only=self.local_only,
            airgap=self.airgap,
            advisor_threshold=self.advisor_threshold,
            cwd=str(self.cwd),
            checkpointer=self.checkpointer,
            headless=self.headless,
        )

    def prewarm(self) -> None:
        """Build the fleet, and let a local orchestrator read its fixed prompt,
        in the background while the user types (see loom.core.prewarm)."""
        import threading

        if self.bundle is not None or (self._warming is not None and self._warming.is_alive()):
            return
        self._warming = threading.Thread(target=self._prewarm, name="loom-prewarm", daemon=True)
        self._warming.start()

    def _prewarm(self) -> None:
        generation = self._generation
        try:
            bundle = self._build_bundle()
        except Exception:
            return  # the first turn builds again, and reports it where it is seen
        if generation != self._generation or self.bundle is not None:
            return
        self.bundle, self._unannounced = bundle, True
        config = getattr(bundle, "active_config", None) or self.settings.models
        if not bundle.persistent or self._memory_sent or not config.is_local(bundle.model_string):
            return
        from loom.core.prewarm import read_ahead

        read_ahead(bundle.agent, "\n\n".join([*self._root_parts(), *self._context_parts(), "\u2026"]), self.checkpointer)

    def _await_prewarm(self) -> None:
        """Let a running prewarm finish: it is the same work this turn needs,
        and a second copy of it would only compete for the same model."""
        import threading

        warming = self._warming
        if warming is None or warming is threading.current_thread():
            return
        while warming.is_alive():
            warming.join(0.2)  # short waits, so Ctrl-C lands
        self._warming = None

    def ensure_bundle(self):
        self._await_prewarm()
        if self.bundle is None:
            self.bundle = self._build_bundle()
            self._unannounced = True
        if self._unannounced:
            self._unannounced = False
            # Price and classify against what the fleet is really running on:
            # a role rerouted to the cloud fallback is billed as that model,
            # not as the local one the settings still name for it.
            active = getattr(self.bundle, "active_config", None)
            if active is not None:
                self.tracker.config = active
            g = ink(self.console)
            if self.bundle.substitutions:
                # Still local, still free — a note, not a warning.
                roles = ", ".join(
                    f"{role} {g.arrow} {self._substituted_model(role)}"
                    for role in sorted(self.bundle.substitutions)
                )
                render.note(
                    self.console,
                    f"[loom.local]{g.local}[/loom.local] model not pulled — {roles} for this session "
                    f"(still free). [loom.muted]`loom models pull` to use your configured models.[/loom.muted]",
                )
            if self.bundle.fallbacks:
                roles = ", ".join(sorted(self.bundle.fallbacks))
                render.note(
                    self.console,
                    f"no local model available — {roles} running on "
                    f"[loom.cloud]{self.settings.models.cloud_fallback}[/loom.cloud] this session "
                    f"[loom.warn](billed)[/loom.warn].\n"
                    f"  [loom.muted]start Ollama and `loom models pull` to go hybrid "
                    f"{g.dot} /doctor for details[/loom.muted]",
                    kind="warn",
                )
        return self.bundle

    def _run_config(self):
        """LangGraph config: usage callbacks always, thread_id when persistent.

        In ``full`` privacy mode the Langfuse tracer rides along in the same
        callback list as the usage tracker — one more ``BaseCallbackHandler``,
        so it sees every model call the orchestrator and its subagents make
        without any of them knowing it is there. `telemetry.callbacks()`
        returns an empty list in every other mode, so this is a no-op unless
        the user opted in.
        """
        from loom.core import telemetry

        config: dict = {"callbacks": [self.tracker, *telemetry.callbacks()]}
        if self.bundle is not None and self.bundle.persistent:
            config["configurable"] = {"thread_id": self.thread_id}
        return config

    # ----- memory / context helpers -----
    def memory_path(self) -> Path | None:
        for name in MEMORY_FILES:
            p = self.cwd / name
            if p.exists():
                return p
        return None

    def _root_parts(self) -> list[str]:
        """The project's real path, for an orchestrator that holds the shell.
        Not in its system prompt, which has to stay the same across projects."""
        if not getattr(self.bundle, "direct", False):
            return []
        from loom.subagents.base import shell_root_note

        note = shell_root_note().strip()
        return [f"[Project root]\n{note}"] if note else []

    def _context_parts(self) -> list[str]:
        """What a conversation's first message opens with, before the user's
        own words: the project memory file and the repo map."""
        parts: list[str] = []
        mem = self.memory_path()
        if mem is not None:
            try:
                parts.append(f"[Project memory — {mem.name}]\n{mem.read_text(encoding='utf-8', errors='replace')}")
            except OSError:
                pass
        # Losing the repo map costs the orchestrator its one cheap view of
        # the project, which shows up later as worse routing rather than as
        # an error — exactly the kind of degradation nobody traces back.
        with telemetry.swallowing("repl.repo_map"):
            tree = repomap.repo_map(self.cwd)
            if tree:
                parts.append(f"[Repo map]\n{tree}")
        return parts

    def _prepare_text(self, text: str) -> str:
        """Prepend one-time context (project memory, repo map, any /compact
        summary) and expand @file mentions."""
        parts: list[str] = []
        if not self._root_sent and (root := self._root_parts()):
            parts.extend(root)
            self._root_sent = True
        if not self._memory_sent:
            parts.extend(self._context_parts())
            self._memory_sent = True
        if self.pending_context:
            parts.append(f"[Summary of the compacted earlier conversation]\n{self.pending_context}")
            self.pending_context = None
        if self.pending_shell:
            parts.extend(self.pending_shell)
            self.pending_shell = []
        parts.append(self._with_mentions(text))
        return "\n\n".join(parts)

    def run_shell_line(self, command: str) -> None:
        """``!cmd``: run a command in the project root, as the user's own shell.

        Not gated by the permission rules — the user typed it, exactly as they
        would in a terminal. Its output is shown as it arrives and, like Claude
        Code's bash mode, sent with the next prompt so the agent can see what
        the user just saw. Except in airgap: `!cat src/x.py` is raw source, and
        the airgapped orchestrator is a cloud model.
        """
        import subprocess

        if not command:
            render.note(self.console, "type a command after `!`, e.g. !git status", kind="tip")
            return
        chunks: list[str] = []
        try:
            proc = subprocess.Popen(  # noqa: S602 — the user's own command line
                command,
                shell=True,
                cwd=str(self.cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
            )
        except OSError as exc:
            render.note(self.console, f"could not run: {escape(str(exc))}", kind="bad")
            return
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                chunks.append(line)
                self.console.print(Text(line.rstrip("\n"), style="loom.text"), highlight=False)
            code = proc.wait()
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
            render.note(self.console, "interrupted", kind="warn")
            code = 130
        if code:
            render.note(self.console, f"exit code {code}", kind="warn")
        if self.airgap:
            render.note(self.console, "airgap: this output stays on screen, not in the conversation", kind="tip")
            return
        output = "".join(chunks)
        limit = 20_000
        if len(output) > limit:
            output = output[-limit:]
            output = f"[… first part cut; last {limit} characters]\n{output}"
        status = "" if not code else f" (exit code {code})"
        self.pending_shell.append(
            f"[The user ran `{command}` in the project root{status}. Output:]\n{output.rstrip() or '(no output)'}"
        )

    def _with_mentions(self, text: str) -> str:
        """``text`` with its ``@file`` mentions attached — except in airgap.

        An attachment is the file's raw contents pasted into the message the
        orchestrator reads. Airgap exists so that never happens: its
        orchestrator has no ``read_file`` precisely because it is a cloud
        model. Inlining a mention there handed it the source anyway, through
        the one door nobody had locked. The path stays in the message, so the
        orchestrator can send a local subagent to read it.
        """
        if not self.airgap:
            return repomap.expand_mentions(text, self.cwd)
        withheld = [rel for rel, _ in repomap.mentioned_files(text, self.cwd)]
        if not withheld:
            return text
        render.note(
            self.console,
            f"airgap: not attaching {escape(', '.join(withheld))} — a local subagent reads it instead",
            kind="warn",
        )
        return (
            f"{text}\n\n[Airgap: the contents of {', '.join(withheld)} were NOT attached. "
            "Delegate reading to a local subagent and work from its summary.]"
        )

    def transcript(self) -> list:
        """Best-effort transcript: from the graph state if persistent, else local."""
        agent = self._thread_reader()
        if agent is not None:
            # Falling back to the local list silently loses everything the
            # graph persisted, which is what /compact and /resume read.
            with telemetry.swallowing("repl.transcript"):
                state = agent.get_state({"configurable": {"thread_id": self.thread_id}})
                msgs = (state.values or {}).get("messages") or []
                if msgs:
                    return list(msgs)
        return list(self.messages)

    def _thread_reader(self):
        """An agent that can read this session's persisted thread, or None.

        The live one when there is one. Otherwise the one `rebuild()` just
        retired: every /model, /settings and mode switch drops the fleet until
        the next turn, and reading the thread only through the live agent meant
        `/export` and `/compact` found "nothing yet" in a session with an
        hour of history, the moment after any of those commands.

        Deliberately does not build a fleet just to read: that connects MCP
        servers and probes Ollama, which is a lot to set off from `/export`.
        A thread resumed in a fresh process is readable from its first turn.
        """
        if self.bundle is not None:
            return self.bundle.agent if getattr(self.bundle, "persistent", False) else None
        return self._retired_agent

    # ----- a single turn -----
    def run_turn(self, text: str) -> str | None:
        """Run one turn; returns the final assistant text (None on failure)."""
        policy.auto_approve.set(self.yolo)
        policy.auto_approve_edits.set(self.accept_edits)
        policy.confirm_callback.set(self._confirm)
        self._interrupted = False
        self.last_turn_failed = False

        try:
            bundle = self.ensure_bundle()
        except ModuleNotFoundError as exc:
            self.console.print(f"[loom.bad.b]missing dependency:[/loom.bad.b] {escape(str(exc))} — run `uv sync`")
            telemetry.report("bundle.dependency", exc)
            self.last_turn_failed = True
            return None
        except Exception as exc:
            self.console.print(f"[loom.bad.b]could not start orchestrator:[/loom.bad.b] {escape(str(exc))}")
            telemetry.report("bundle.build", exc)
            self.last_turn_failed = True
            return None

        # `user_prompt_submit` hooks see the prompt as typed, before anything is
        # attached to it, and can refuse it — nothing has been billed yet.
        submitted = hooks_engine.user_prompt_submit(self.settings.hooks, text, str(self.cwd))
        if submitted.blocked:
            render.note(
                self.console,
                f"prompt blocked by a user_prompt_submit hook — {escape(submitted.block_reason)}",
                kind="bad",
            )
            self.last_turn_failed = True
            return None

        sessions_mod.record(self.cwd, self.thread_id, text)
        # Unique per turn, not just per (thread, counter): the counter restarts
        # with the process, so a resumed thread would reuse an id that already
        # has snapshots on disk — and a turn whose files look "already
        # snapshotted" is a turn /undo restores to some earlier session's bytes.
        undo.current_turn_id.set(f"{self.thread_id}-t{self.tracker.turns + 1}-{uuid.uuid4().hex[:6]}")
        self.tracker.start_turn()
        text = self._prepare_text(text)

        # With a checkpointer, the graph persists history under thread_id — send
        # only the new turn. Without one, resend the full local transcript.
        if bundle.persistent:
            inputs = {"messages": [("user", text)]}
        else:
            self.messages.append(("user", text))
            inputs = {"messages": list(self.messages)}

        run_config = self._run_config()
        # Only this turn's run carries it: a later /compact must not inherit a
        # cancelled handler.
        cancel = self._cancel = TurnCancel()
        run_config["callbacks"] = [*run_config["callbacks"], cancel]
        final_text: str | None = None
        failed = False
        self.weave.reset()
        # The gap before the first token is the one moment nothing is streaming.
        # The weave retires this the instant it has anything real to draw.
        working = render.Working(self.console, "weaving")
        self.weave.working = working
        working.start()
        try:
            with _stop_on_interrupt(cancel):
                final_text = self._stream(bundle.agent, inputs, run_config)
            if _said_nothing(final_text, self.tracker.turn):
                # A provider that blocks a prompt (Gemini: block_reason=OTHER on
                # a security CTF task) answers with an empty message and no
                # usage. That closed as "✔ turn complete" with exit 0 after 20s
                # — a refusal reported as success, so nothing ever retried it.
                self.weave.aside(
                    Text(
                        "the model returned an empty response and did nothing — the provider "
                        "may have blocked the prompt; try rephrasing or another model (/model)",
                        style="loom.bad.b",
                    )
                )
                failed = True
        except KeyboardInterrupt:
            self._stopped(cancel)
        except Exception as exc:
            refused = _refused_by_provider(exc)
            if refused:
                # A synchronous retry cannot fix a refusal: the same request is
                # refused again, and the retry re-sends the whole turn first.
                self.weave.aside(Text(f"provider refused the request: {exc}", style="loom.bad.b"))
                self.weave.aside(Text(_REFUSAL_HINTS[refused], style="loom.muted"))
                telemetry.report("turn.refused", exc)
                failed = True
                return None
            resuming = self._can_resume(bundle)
            self.weave.aside(
                Text(
                    f"the turn hit an error ({exc}); "
                    + ("resuming where it stopped…" if resuming else "running synchronously…"),
                    style="loom.warn",
                )
            )
            # Reported even though the run recovers: falling back to a
            # synchronous invoke hides a real provider/transport failure behind
            # a working turn, which is exactly how a regression here survives
            # for weeks.
            telemetry.report("turn.stream", exc)
            try:
                # On a persistent thread the graph has already checkpointed
                # everything up to the step that failed — the prompt, the
                # delegations, their results. Sending the prompt again appended
                # a second copy of it *after* that finished work, so the model
                # was asked the same thing twice and, as often as not, did it
                # twice. `None` resumes from the checkpoint instead: only the
                # failed step runs again.
                with _stop_on_interrupt(cancel):
                    result = self._invoke(bundle.agent, None if resuming else inputs, run_config)
            except KeyboardInterrupt:
                self._stopped(cancel)
                return None
            except Exception as exc2:
                self.weave.aside(Text(f"model call failed: {exc2}", style="loom.bad.b"))
                telemetry.report("turn.invoke", exc2)
                failed = True
                return None
            final_text = self._absorb_result(result)
        finally:
            # However the turn ended, nothing it started may keep running: a
            # subagent on a worker thread outlives an abandoned stream.
            cancel.cancel()
            working.stop()
            self.weave.working = None
            undo.current_turn_id.set("")
            # Explicit end-of-turn marker: while it's absent, Loom is still
            # streaming — intermediate text is never the final answer. A turn
            # whose model call failed must not close as complete: that check
            # mark sat under a provider error and read as success.
            self.last_turn_failed = failed
            self.weave.close(self._receipt_text(failed=failed), ok=not (self._interrupted or failed))
            self._run_stop_hooks("failed" if failed else "interrupted" if self._interrupted else "complete")
        if final_text is not None:
            self.last_answer = final_text
        return final_text

    def _stopped(self, cancel: TurnCancel) -> None:
        self._interrupted = True
        cancel.cancel()
        kill_running()
        self.weave.aside(
            Text(
                "interrupted — partial work may have landed; /undo rolls back this turn's writes",
                style="loom.warn",
            )
        )

    def _invoke(self, agent: Any, inputs: Any, run_config: dict) -> Any:
        """Finish a turn whose stream broke."""
        return agent.invoke(inputs, config=run_config)

    def _run_stop_hooks(self, status: str) -> None:
        """Fire the ``stop`` hooks once the turn is over, whatever its outcome.

        Never allowed to raise: this runs in ``run_turn``'s ``finally``, where
        an exception would replace the turn's own result (or its error).
        """
        if not self.settings.hooks.stop:
            return
        try:
            outcome = hooks_engine.stop(self.settings.hooks, status, str(self.cwd))
            for message in outcome.messages:
                render.note(self.console, escape(message.splitlines()[0][:200]) if message else "")
        except Exception as exc:
            telemetry.report("hooks.stop", exc)

    def _can_resume(self, bundle) -> bool:
        """True when this thread stopped mid-run with a step still pending —
        i.e. there is a checkpoint to pick up from rather than a turn to redo."""
        if not getattr(bundle, "persistent", False):
            return False
        try:
            state = bundle.agent.get_state({"configurable": {"thread_id": self.thread_id}})
            return bool(getattr(state, "next", None))
        except Exception as exc:
            telemetry.report("turn.resume_probe", exc)
            return False

    def _receipt_text(self, *, failed: bool = False) -> Text:
        """The turn's receipt, with the money in the accent colour and
        everything free stated as free — the whole reason the fleet exists."""
        label = "turn failed" if failed else "turn interrupted" if self._interrupted else "turn complete"
        parts = [Text(label, style="loom.bad.b" if failed else "loom.muted")]
        receipt = self.tracker.receipt(turn=True)
        if receipt:
            parts.append(Text(receipt, style="loom.muted"))
        return render.join(self.console, parts)

    # ----- plan mode (Claude Code-style: plan → approve → execute) -----
    PLAN_EXECUTE_PROMPT = (
        "The plan you just presented is APPROVED and plan mode is now off. "
        "Implement the plan step by step, verifying as you go. If reality "
        "diverges from the plan, adapt and say so."
    )

    def offer_plan_execution(self) -> None:
        """After a planning turn, offer to approve the plan and execute it
        immediately — plan mode switches off and the same thread continues,
        so the orchestrator implements the plan it just wrote."""
        self.console.print()
        render.rule(self.console, "plan ready", style="loom.warp")
        render.choices(
            self.console,
            [
                ("1", "execute it", "auto-accept edits"),
                ("2", "execute it", "approve each edit"),
                ("3", "keep planning", ""),
            ],
        )
        try:
            choice = render.ask(self.console, "", options=["1", "2", "3"], default="3")
        except (EOFError, KeyboardInterrupt):
            choice = "3"
        if choice not in ("1", "2"):
            render.note(self.console, "still in plan mode — /plan leaves it without executing")
            return
        self.set_mode("accept-edits" if choice == "1" else "default")
        render.note(self.console, f"plan approved — executing in [loom.warp]{self.mode}[/loom.warp] mode", kind="good")
        self.run_turn(self.PLAN_EXECUTE_PROMPT)

    # ----- loop mode -----
    LOOP_NOTE = (
        "\n\n[Loop mode] Work autonomously toward the goal. When the ENTIRE task is "
        "complete and verified, include the exact token LOOP_COMPLETE in your final "
        "message. Otherwise end with a one-line status of what remains."
    )

    def run_loop(self, prompt: str, max_iters: int = 10, until: str | None = None) -> None:
        """Iterate on a task until done: agent signals LOOP_COMPLETE, an
        optional ``until`` shell command exits 0, or max_iters is reached.
        Check failures are fed back into the next iteration."""
        import subprocess

        g = ink(self.console)
        if self.approval_mode == "default":
            render.note(
                self.console,
                "loop mode pauses on every approval — /mode accept-edits or /yolo makes it autonomous",
                kind="tip",
            )
        next_prompt = prompt + self.LOOP_NOTE
        for i in range(1, max_iters + 1):
            self.console.print()
            render.rule(self.console, f"{g.loop} loop {i}/{max_iters}", style="loom.line")
            text = self.run_turn(next_prompt) or ""
            if self._interrupted:
                render.note(self.console, "loop stopped (interrupted)", kind="warn")
                return
            if self.last_turn_failed:
                render.note(self.console, "loop stopped (the turn failed)", kind="bad")
                return
            if until:
                check = subprocess.run(until, shell=True, cwd=self.cwd, capture_output=True, text=True)
                if check.returncode == 0:
                    render.note(
                        self.console, f"loop done — `{until}` passed after {i} iteration(s)", kind="good"
                    )
                    return
                tail = (check.stdout + check.stderr)[-2000:]
                next_prompt = (
                    f"The check command `{until}` still fails (exit {check.returncode}):\n"
                    f"```\n{tail}\n```\nKeep fixing until it passes." + self.LOOP_NOTE
                )
                continue
            if "LOOP_COMPLETE" in text:
                render.note(
                    self.console, f"loop done — agent reported complete after {i} iteration(s)", kind="good"
                )
                return
            next_prompt = "Continue the loop task from where you left off." + self.LOOP_NOTE
        render.note(self.console, f"loop ended after {max_iters} iterations without completing", kind="warn")

    # ----- approval prompt with diff preview (Claude Code-style selector) -----
    @staticmethod
    def _allow_key(tool_name: str, reason: str) -> str:
        """What "don't ask again" remembers. A yes to `edit_file` in the project
        must not become a yes to `edit_file` on `~/.bashrc`, so a path outside
        the project is remembered separately."""
        return f"{tool_name} outside the project" if reason in policy.OUTSIDE_REASONS else tool_name

    def _confirm(self, tool_name: str, tool_input: dict, reason: str) -> "bool | tuple[bool, str]":
        if self._allow_key(tool_name, reason) in self.session_allowed:
            return True
        with self._draw_lock:
            if self._turn_stopped():
                return False
            return self._confirm_locked(tool_name, tool_input, reason)

    def _turn_stopped(self) -> bool:
        return self._cancel is not None and self._cancel.cancelled

    def _confirm_locked(self, tool_name: str, tool_input: dict, reason: str) -> "bool | tuple[bool, str]":
        allow_key = self._allow_key(tool_name, reason)
        if allow_key in self.session_allowed:  # approved while we waited on the lock
            return True
        self.weave.end_block()
        g = ink(self.console)
        head = Text(f"{g.pending} ", style="loom.warn.b")
        head.append(tool_name, style="loom.tool")
        body = [head]
        diff = self._diff_for(tool_name, tool_input or {})
        # With a diff to show, the raw old_string/new_string/content arguments
        # are the same bytes twice — the diff is the readable half.
        hidden = {"old_string", "new_string", "content"} if diff else set()
        # The policy gate adds a project-relative `path` next to the tool's own
        # virtual `file_path` (rules and /undo match on it). Shown together
        # they are one fact twice; the relative one is the readable half.
        if "path" in (tool_input or {}) and "file_path" in (tool_input or {}):
            hidden = hidden | {"file_path"}
        for key, value in (tool_input or {}).items():
            if key in hidden:
                continue
            row = Text("  ")
            row.append(f"{key} ", style="loom.key")
            row.append(str(value)[:200].replace("\n", "↵"), style="loom.text")
            body.append(row)
        if diff:
            body.extend([Text(), diff])
        self.console.print()
        self.console.print(
            render.card(self.console, render.stack(*body), title="approve?", subtitle=reason, style="loom.warn")
        )
        render.choices(
            self.console,
            [
                ("1", "yes", ""),
                ("2", "yes, and don't ask again", f"{allow_key} {g.dot} this session"),
                ("3", "no", "and tell Loom what to do instead"),
            ],
        )
        try:
            choice = render.ask(self.console, "", options=["1", "2", "3"], default="1", stopped=self._turn_stopped)
        except (EOFError, KeyboardInterrupt):
            return False
        if choice == "2":
            self.session_allowed.add(allow_key)
            return True
        if choice == "3":
            try:
                feedback = render.ask(self.console, "what should Loom do instead?", default="", stopped=self._turn_stopped)
            except (EOFError, KeyboardInterrupt):
                feedback = ""
            return (False, feedback.strip())
        return True

    def _diff_for(self, tool_name: str, tool_input: dict) -> Text | None:
        """Unified diff preview for write_file / edit_file approvals."""
        lines = self._diff_lines(tool_name, tool_input)
        return render.diff(self.console, lines) if lines else None

    def _diff_lines(self, tool_name: str, tool_input: dict) -> list[str]:
        """What a write_file / edit_file call would change, as a unified diff.
        Empty for any other tool, and when nothing would change."""
        # deepagents' own FilesystemMiddleware tools (used by the orchestrator
        # directly) key the target path as `file_path`; Loom's sandboxed tools
        # (used by subagents) key it as `path`.
        path = tool_input.get("path") or tool_input.get("file_path")
        if not path:
            return []
        try:
            outside = sandbox.external_path(str(path))
            if outside is not None:
                target, display_path = outside, str(outside).lstrip("/")
            else:
                target = sandbox.resolve_in_sandbox(str(path))
                display_path = target.relative_to(self.cwd)
        except Exception:
            return []
        if tool_name == "edit_file":
            old = str(tool_input.get("old_string", ""))
            new = str(tool_input.get("new_string", ""))
        elif tool_name == "write_file":
            try:
                old = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
            except OSError:
                old = ""
            new = str(tool_input.get("content", ""))
        else:
            return []
        return list(
            difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=f"a/{display_path}", tofile=f"b/{display_path}", lineterm="")
        )

    # ----- rendering (Claude Code style: ⏺ bullets + ⎿ results) -----

    def _orchestrator_model(self) -> str:
        """The model string the orchestrator is (or will be) running on.

        Not always ``models.orchestrator``: local-only puts the orchestrator on
        the general-purpose local model, and an unserved local orchestrator is
        stood in for. Once the fleet is built the bundle knows; before that,
        mirror what the build will choose.
        """
        running = getattr(self.bundle, "model_string", None)
        if isinstance(running, str) and running:
            return running
        cfg = self.settings.models
        if self.local_only:
            from loom.subagents import model_for

            return model_for(cfg, "general-purpose")
        return cfg.orchestrator

    def _configured_model(self, role: str) -> str | None:
        """What the settings assign ``role``, inheritance included, or None for
        a name that is no role at all."""
        from loom.subagents import SPECS, model_for

        cfg = self.settings.models
        if role == "orchestrator":
            return self._orchestrator_model()
        if role == "advisor":
            return cfg.advisor
        if role == "escalation":
            return cfg.escalation_model
        if role in SPECS or role in cfg.subagents:
            # Through the registry, not `cfg.subagents[role]`: a role with no
            # entry of its own still runs on something — the reviewer trails
            # the advisor — and reading the map directly showed it as nothing.
            return model_for(cfg, role) or None
        return None

    def model_origin(self, node: str) -> tuple[str, bool] | None:
        """(model string, is_local) for a role / stream-node name, accounting
        for what the role is *actually* running on this session: a role whose
        local model is unreachable may have been covered by another local model
        (still free) or, failing that, by the billed cloud fallback. None if
        unknown."""
        cfg = self.settings.models
        role = "orchestrator" if node in ("agent", "model") else node
        model = self._configured_model(role)
        if not model:
            return None
        # A built fleet states what each of its members runs on outright.
        if role == "orchestrator" and isinstance(getattr(self.bundle, "model_string", None), str):
            return model, cfg.is_local(model)
        running = (getattr(self.bundle, "subagent_models", None) or {}).get(role)
        if running:
            return running, cfg.is_local(running)
        if role in (getattr(self.bundle, "fallbacks", None) or {}):
            return cfg.cloud_fallback, False
        # The bundle's config carries the substituted local model; the settings
        # config still holds what the user asked for.
        stand_in = self._substituted_model(role)
        if stand_in is not None:
            return stand_in, True
        return model, cfg.is_local(model)

    def _substituted_model(self, role: str) -> str | None:
        """The local model actually serving ``role`` when its configured tag
        wasn't pulled, or None if the role runs as configured."""
        if role not in (getattr(self.bundle, "substitutions", None) or {}):
            return None
        active = getattr(self.bundle, "active_config", None)
        if active is None:
            return None
        if role == "orchestrator":
            return active.orchestrator
        if role == "advisor":
            return active.advisor
        return active.subagents.get(role)

    @staticmethod
    def _where_badge(is_local: bool) -> str:
        return "⌂ local" if is_local else "☁ cloud"

    def local_model_tags(self) -> list[str]:
        """Distinct local (Ollama) model tags assigned to any role, excluding
        roles currently live-fallen-back to the cloud — what's actually
        running on this machine right now."""
        from loom.core.model_router import resolve
        from loom.subagents import SPECS

        cfg = self.settings.models
        # Every role, not only the ones the config spells out — and each asked
        # through `model_origin`, which already knows about fallbacks, stand-ins
        # and the model a built fleet really put the role on.
        roles = dict.fromkeys(("orchestrator", "advisor", "escalation", *cfg.subagents, *SPECS))
        # A built fleet lists its members; a registered role missing from it
        # (the tester with no browser connected) is not running on anything.
        built = getattr(self.bundle, "subagent_models", None)
        tags: list[str] = []
        for role in roles:
            if built is not None and role in SPECS and role not in built:
                continue
            origin = self.model_origin(role)
            if origin is None or not origin[1]:
                continue
            tag = resolve(origin[0]).name
            if tag not in tags:
                tags.append(tag)
        return tags

    # Args worth showing bare — the one that says *what* the call is about.
    # Everything else reads better as "key: value".
    _HEADLINE_ARGS = ("path", "file_path", "command", "pattern", "query", "url", "subagent_type")

    @staticmethod
    def _call_args_brief(call) -> str:
        """A one-line gist of a tool call. The interesting argument — the path
        being read, the command being run — is shown bare, since prefixing it
        with ``path:`` costs width and says nothing."""
        args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {}) or {}
        if not isinstance(args, dict):
            return str(args)[:80]
        for key in Session._HEADLINE_ARGS:
            if args.get(key):
                return str(args[key]).splitlines()[0][:100]
        rest = [k for k in args if args[k] not in (None, "", [], {})]
        if not rest:
            return ""
        return f"{rest[0]}: {str(args[rest[0]]).splitlines()[0][:70]}"

    def _thread_for(self, source: str | None, node: str = "agent") -> Thread:
        """The weave thread a piece of output belongs to.

        Source labels arrive as ``"role · model (⌂ local)"`` (or just
        ``"model (☁ cloud)"`` when no role matched); the orchestrator is
        ``None``/``"orchestrator"``. Anything that isn't the orchestrator is a
        delegated thread and gets its own indented rail."""
        if source in (None, "orchestrator") and node in ("agent", "model", "orchestrator", ""):
            origin = self.model_origin("orchestrator")
            model, is_local = origin if origin else ("", False)
            return self.weave.thread("orchestrator", model, is_local, depth=0)
        label = source or node
        role, _, rest = label.partition(" · ")
        model = rest
        if "(" in model:
            model = model[: model.index("(")].strip()
        # A full label says where it ran in its badge. A bare one says nothing,
        # and "no badge" used to be read as local — which drew a billed role's
        # rail in the free colour. Ask what the role is running on instead.
        is_local = "cloud" not in label
        if not rest:  # bare node name, e.g. a nested graph with no metadata
            role, model = label, ""
            origin = self.model_origin(label)
            if origin:
                model, is_local = origin
        return self.weave.thread(role or label, model, is_local, depth=1)

    def _print_tool_call(self, call, node: str, source: str | None = None) -> None:
        name = call.get("name", "?") if isinstance(call, dict) else getattr(call, "name", "?")
        args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {}) or {}
        thread = self._thread_for(source, node)
        # Delegation calls: name the model that will do the work and where it
        # runs, so a billed hand-off is visible at the moment it happens.
        target = None
        if name == "task" and isinstance(args, dict):
            target = args.get("subagent_type") or "general-purpose"
        elif name == "consult":
            target = "advisor"
        origin = self.model_origin(target) if target else None
        badge = render.model_badge(self.console, origin[0], origin[1]) if origin else None
        self.weave.tool_call(thread, name, self._call_args_brief(call), target=badge)
        # Inline diff for file edits — unless the approval prompt is about to
        # render the same diff anyway.
        if name in ("write_file", "edit_file") and isinstance(args, dict) and not self._will_prompt(name, args):
            diff = self._diff_for(name, args)
            if diff:
                self.weave.block(thread, diff)

    def _will_prompt(self, tool_name: str, tool_input: dict) -> bool:
        """True if this call is about to trigger the interactive approval
        prompt (which shows its own diff preview)."""
        from loom.core import permissions as perm_engine
        from loom.core.permissions import Decision

        if self.yolo or tool_name in self.session_allowed:
            return False
        if self.accept_edits and tool_name in ("write_file", "edit_file"):
            return False
        return perm_engine.check(tool_name, tool_input, self.settings.permissions) is Decision.ask

    def _print_tool_result(self, msg, source: str | None = None, node: str = "agent", nested: bool = False) -> None:
        """A tool result belongs to the thread that *called* the tool, not to
        the graph node that produced it — the node is always "tools". Depth
        comes from the stream namespace: a nested namespace means a subagent
        ran the tool inside its own graph."""
        content = _result_text(getattr(msg, "content", ""))
        if not content:
            return
        lines = content.splitlines()
        bad = str(getattr(msg, "status", "")) == "error" or lines[0].lower().startswith("error")
        stack = self.weave._stack
        depth = 1 if nested else 0
        thread = stack[depth] if depth < len(stack) else self._thread_for(source, node)
        self.weave.tool_result(thread, lines[0][:120], extra_lines=len(lines) - 1, bad=bad)

    def _node_label(self, node: str) -> str:
        """Node name plus its ⌂ local / ☁ cloud badge when the model is known."""
        origin = self.model_origin(node)
        return f"{node} · {self._where_badge(origin[1])}" if origin else node

    def _print_assistant(self, text: str, node: str, source: str | None = None) -> None:
        thread = self._thread_for(source, node)
        self.weave.open(thread)
        self.weave.markdown(text)
        self.weave.end_block()

    @staticmethod
    def _chunk_text(chunk) -> str:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""

    @staticmethod
    def _chunk_parts(chunk) -> tuple[str, str]:
        """(text, reasoning) in a streamed chunk. Reasoning arrives as
        Anthropic-style "thinking" content blocks or as Ollama/OpenAI-compat
        ``additional_kwargs["reasoning_content"]``."""
        text: list[str] = []
        thinking: list[str] = []
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            text.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind == "text":
                    text.append(part.get("text", ""))
                elif kind in ("thinking", "reasoning"):
                    thinking.append(str(part.get("thinking") or part.get("reasoning") or part.get("text") or ""))
        reasoning = (getattr(chunk, "additional_kwargs", None) or {}).get("reasoning_content")
        if reasoning:
            thinking.append(str(reasoning))
        return "".join(text), "".join(thinking)

    def _source_label(self, model: str, provider: str = "") -> str | None:
        """Label for an emitting model: None for the orchestrator itself,
        else "role · model (⌂ local / ☁ cloud)" — so subagent/advisor output
        is attributed, and billed cloud calls are distinguishable from free
        local ones."""
        from loom.core.model_router import LOCAL_PROVIDER_TAGS, resolve

        if not model:
            return None
        cfg = self.settings.models
        if model == resolve(self._orchestrator_model()).name:
            return None
        # A role on Ollama fallback streams under the cloud-fallback model's
        # name, so it simply won't match here and shows as "<model> (☁ cloud)".
        roles = {"advisor": cfg.advisor, "escalation": cfg.escalation_model, **cfg.subagents}
        role = next((r for r, ms in roles.items() if resolve(ms).name == model), None)
        provider = (provider or "").lower()
        if provider:
            is_local = provider in LOCAL_PROVIDER_TAGS
        elif role is not None:
            is_local = cfg.is_local(roles[role])
        else:
            # Ollama tags look like "qwen3:14b"; cloud names never carry a colon.
            is_local = ":" in model and not model.startswith("claude")
        where = "⌂ local" if is_local else "☁ cloud"
        return f"{role} · {model} ({where})" if role else f"{model} ({where})"

    def _note_task(self, call) -> None:
        """Record a ``task`` delegation so the subagent it spawns can be
        attributed to its declared ``subagent_type`` when it streams."""
        name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
        if name != "task":
            return
        args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
        self._pending_subagents.append((args or {}).get("subagent_type") or "general-purpose")

    def _attribute_ns(self, ns: tuple) -> str | None:
        """Map a nested delegation namespace to the subagent that owns it.

        A subagent streams under namespace ``("tools:<id>", ...)``; ``<id>`` is
        LangGraph's internal task id, not the ``task`` tool-call id, so it can't
        be matched back to the call directly. Instead we bind each namespace, on
        first sight, to the next un-bound ``subagent_type`` from ``_note_task``,
        in delegation order. This is authoritative even when the running model
        is ambiguous — e.g. a local role that fell back to the same cloud model
        another role (``reviewer``) already uses, which model-name matching
        would mislabel."""
        if not ns:
            return None
        key = ns[-1]
        if key not in self._ns_role and self._pending_subagents:
            self._ns_role[key] = self._pending_subagents.pop(0)
        return self._ns_role.get(key)

    def _role_label(self, role: str, model: str = "", provider: str = "") -> str:
        """``role · model (⌂ local / ☁ cloud)`` for a subagent identified by its
        namespace. Prefers the actually-running model name from the stream;
        falls back to the role's configured model (fallback-aware) when the
        update carries none."""
        from loom.core.model_router import LOCAL_PROVIDER_TAGS, resolve

        is_local: bool | None = None
        provider = (provider or "").lower()
        if provider:
            is_local = provider in LOCAL_PROVIDER_TAGS
        if not model:
            origin = self.model_origin(role)
            if origin:
                model = resolve(origin[0]).name
                if is_local is None:
                    is_local = origin[1]
        if is_local is None:
            # Ollama tags look like "qwen3:14b"; cloud names never carry a colon.
            is_local = ":" in model and not model.startswith("claude")
        where = "⌂ local" if is_local else "☁ cloud"
        return f"{role} · {model or '?'} ({where})"

    def _stream_source(self, meta: dict | None) -> str | None:
        """Source label for a token chunk, from its callback metadata."""
        meta = meta or {}
        return self._source_label(str(meta.get("ls_model_name") or ""), str(meta.get("ls_provider") or ""))

    def _msg_source(self, msg, nested: bool) -> str:
        """Who produced an updates-mode AI message: "orchestrator", a
        "role · model (badge)" label, or "subagent" when a nested-graph
        message doesn't say which model it came from."""
        rmeta = getattr(msg, "response_metadata", None) or {}
        model = str(rmeta.get("model_name") or rmeta.get("model") or "")
        label = self._source_label(model)
        if label:
            return label
        if model:  # it IS the orchestrator model
            return "orchestrator"
        return "subagent" if nested else "orchestrator"

    def _stream(self, agent, inputs, run_config) -> str | None:
        """Token-level streaming; falls back to per-update rendering when the
        installed langgraph doesn't support multi-mode streams. Returns the
        final assistant text. ``subgraphs=True`` surfaces intermediate steps
        from nested graphs; messages-mode token streaming reaches every model
        call in the run tree (subagents and the advisor included) either way.

        The probe below is load-bearing. ``agent.stream(...)`` is a generator
        function, so it does nothing until the first ``next()`` — an unsupported
        ``stream_mode``/``subgraphs`` raises there, not at the call. Wrapping the
        whole drain in the try meant *any* mid-run TypeError/ValueError — from a
        provider, a tool, a bad chunk — was read as "this stream shape is
        unsupported" and the entire turn was silently re-run from the top, tool
        calls and approval prompts included. Only a failure before the first item
        says anything about the stream shape; after that the error belongs to the
        caller, which reports it and falls back to a synchronous invoke in view.
        """
        if not self.settings.ui.streaming:
            return self._stream_updates(agent.stream(inputs, config=run_config, stream_mode="updates"))
        for kwargs in ({"subgraphs": True}, {}):
            stream = iter(agent.stream(inputs, config=run_config, stream_mode=["updates", "messages"], **kwargs))
            try:
                first = next(stream)
            except StopIteration:
                return None
            except (TypeError, ValueError):
                continue
            try:
                return self._stream_multi(itertools.chain([first], stream))
            except Exception:
                # The drain failed partway, so the generator is suspended at a
                # yield with its Pregel executor — and that pool's worker
                # threads — still open. The caller answers this by running a
                # whole second graph, synchronously, and the abandoned one only
                # tears down whenever the collector reaches it: two runs
                # overlapping for an unbounded stretch. Closing here makes the
                # teardown happen before the fallback, not during it.
                #
                # KeyboardInterrupt is deliberately not caught. __exit__ waits
                # on in-flight nodes, so closing under Ctrl-C would hold the
                # interrupt until the running tool call returned.
                close = getattr(stream, "close", None)  # not every iterator has one
                if close is not None:
                    close()
                raise
        return self._stream_updates(agent.stream(inputs, config=run_config, stream_mode="updates"))

    def _stream_multi(self, stream) -> str | None:
        ui = self.settings.ui
        self._pending_subagents = []  # per-turn subagent attribution state
        self._ns_role = {}
        streamed: set[str] = set()  # finalized token-streamed texts (dedup vs updates)
        buf: list[str] = []
        open_key: tuple[str, str | None] | None = None  # (kind, source) of the open token block
        final_text = None

        def finish_block() -> None:
            nonlocal buf, open_key
            if open_key is not None:
                if open_key[0] == "text" and buf:
                    streamed.add("".join(buf).strip())
                buf = []
                open_key = None
            self.weave.end_block()

        def emit(kind: str, source: str | None, piece: str) -> None:
            """Append tokens to the current block, opening a new rail whenever
            the kind (text vs thinking) or the emitting model changes."""
            nonlocal open_key, buf
            switched = open_key != (kind, source)
            # `open_key` is only a cache of what the weave has open, and the
            # weave is torn down by any other drawing path — most importantly
            # the approval prompt, which runs on a tool worker thread. Trusting
            # the cache alone means `text()` writes to a gutter that no longer
            # exists and every remaining token of the message is dropped without
            # a word: the transcript just stops mid-sentence.
            if switched or not self.weave.is_open():
                if switched and open_key is not None and open_key[0] == "text" and buf:
                    streamed.add("".join(buf).strip())
                    buf = []
                open_key = (kind, source)
                self.weave.open(self._thread_for(source), kind)
            if kind == "text":
                buf.append(piece)
            self.weave.text(piece)

        for item in stream:
            if not isinstance(item, tuple):
                continue
            ns: tuple = ()
            if len(item) == 3:  # subgraphs=True → (namespace, mode, payload)
                ns, mode, payload = item
            elif len(item) == 2:
                mode, payload = item
            else:
                continue
            nested = bool(ns)
            # Taken per item and released before the next `next(stream)`, so an
            # approval prompt can take the screen between chunks — and so this
            # loop never holds it while waiting on the very tool that is asking.
            with self._draw_lock:
                if mode == "messages":
                    chunk, meta = payload
                    if type(chunk).__name__ != "AIMessageChunk":
                        continue
                    text, thinking = self._chunk_parts(chunk)
                    if not text and not thinking:
                        continue
                    role = self._attribute_ns(ns)
                    source = (
                        self._role_label(
                            role, str(meta.get("ls_model_name") or ""), str(meta.get("ls_provider") or "")
                        )
                        if role
                        else self._stream_source(meta)
                    )
                    if thinking and ui.show_thinking:
                        emit("thinking", source, thinking)
                    if text:
                        emit("text", source, text)
                    continue

                # updates mode — structure: tool calls, results, non-streamed text
                finish_block()
                for node, update in (payload or {}).items():
                    msgs = (update or {}).get("messages") if isinstance(update, dict) else None
                    if not msgs:
                        continue
                    msg = msgs[-1]
                    if getattr(msg, "type", "") == "tool":
                        # A `task` result is the delegated thread handing its
                        # summary back and dropping its context. Tie the rail off
                        # first, so the summary reads as arriving on the caller's
                        # rail after the subagent is done — which is what happened.
                        if getattr(msg, "name", "") == "task":
                            self._close_delegated_thread()
                        if ui.show_tool_calls:
                            role = self._attribute_ns(ns) if ns else None
                            self._print_tool_result(
                                msg,
                                source=self._role_label(role) if role else None,
                                node=node,
                                nested=nested,
                            )
                        continue
                    calls = getattr(msg, "tool_calls", []) or []
                    # Learn delegations before attributing, so a subagent's own
                    # nested output binds to the right task in order.
                    for call in calls:
                        self._note_task(call)
                    role = self._attribute_ns(ns)
                    if role:
                        rmeta = getattr(msg, "response_metadata", None) or {}
                        source = self._role_label(role, str(rmeta.get("model_name") or rmeta.get("model") or ""))
                    else:
                        source = self._msg_source(msg, nested)
                    for call in calls:
                        if ui.show_tool_calls:
                            self._print_tool_call(call, node, source=source)
                    text = message_text(msg)
                    if text:
                        if text.strip() and text.strip() not in streamed:
                            self._print_assistant(text, node, source=source)
                        # Nested-graph text is a subagent's answer, not the turn's.
                        if not nested:
                            final_text = text
        with self._draw_lock:
            finish_block()
        if final_text is not None and not (self.bundle and self.bundle.persistent):
            self.messages.append(("assistant", final_text))
        return final_text

    def _close_delegated_thread(self) -> None:
        """Tie off the deepest open subagent rail, if one is open."""
        stack = self.weave._stack
        if len(stack) > 1:
            self.weave.close_thread(stack[-1], "context dropped, summary returned")

    def _stream_updates(self, stream) -> str | None:
        ui = self.settings.ui
        final_text = None
        for chunk in stream:
            with self._draw_lock:  # never held across `next(stream)` — see __init__
                for node, update in (chunk or {}).items():
                    msgs = (update or {}).get("messages") if isinstance(update, dict) else None
                    if not msgs:
                        continue
                    msg = msgs[-1]
                    if getattr(msg, "type", "") == "tool":
                        if ui.show_tool_calls:
                            self._print_tool_result(msg)
                        continue
                    for call in getattr(msg, "tool_calls", []) or []:
                        if ui.show_tool_calls:
                            self._print_tool_call(call, node)
                    # Text blocks only: a Claude reply that also calls a tool
                    # is a block list, and `str()` of it printed the raw
                    # `[{'type': 'tool_use', …}]` into the transcript.
                    text = message_text(msg)
                    if text.strip():
                        self._print_assistant(text, node)
                        final_text = text
        if final_text is not None and not (self.bundle and self.bundle.persistent):
            self.messages.append(("assistant", final_text))
        return final_text

    def _absorb_result(self, result) -> str | None:
        msgs = result.get("messages", []) if isinstance(result, dict) else []
        if msgs:
            text = message_text(msgs[-1])
            self._print_assistant(text, "agent")
            if not (self.bundle and getattr(self.bundle, "persistent", False)):
                self.messages.append(("assistant", text))
            return text
        return None


# ---------------------------------------------------------------------------
# Banner + toolbar
# ---------------------------------------------------------------------------


def _roster(session: Session):
    """The welcome card's fleet summary: who is driving, who advises, and what
    the subagents are running on.

    The subagent roles collapse into one ``fleet`` row — a session has seven of
    them sharing three model tags, and listing all seven turns the card into a
    config dump. Fallback-aware, so a role the cloud is covering because Ollama
    is down is counted as cloud, not quietly listed as free."""
    from loom.core.model_router import resolve
    from loom.subagents import SPECS

    rows = []
    for role in ("orchestrator", "advisor"):
        if role == "advisor" and (session.local_only or session.airgap):
            continue  # no `consult` in the no-cloud modes
        origin = session.model_origin(role)
        if origin:
            rows.append((role, resolve(origin[0]).name, origin[1], ""))

    # The registry, not `models.subagents`: a role the config leaves to
    # inherit (the reviewer) is still a member of the fleet, and still billed.
    local_tags: list[str] = []
    cloud_tags: list[str] = []
    billed = 0
    for role in SPECS:
        origin = session.model_origin(role)
        if origin is None:
            continue
        model, is_local = resolve(origin[0]).name, origin[1]
        if not is_local:
            billed += 1
        bucket = local_tags if is_local else cloud_tags
        if model not in bucket:
            bucket.append(model)
    count = len(SPECS)
    if local_tags:
        note = f"{count} roles" + (f", {billed} on cloud" if billed else "")
        rows.append(("fleet", " · ".join(local_tags), True, note))
    elif cloud_tags:
        rows.append(("fleet", " · ".join(cloud_tags), False, f"{count} roles, no local models"))
    return rows


def _banner(session: Session):
    from loom import __version__

    ui = session.settings.ui
    home = str(Path.home())
    cwd = str(session.cwd)
    if cwd.startswith(home):
        cwd = "~" + cwd[len(home) :]
    body = banner_mod.welcome(
        session.console,
        version=__version__,
        roles=[] if ui.compact else _roster(session),
        cwd=cwd,
        tagline="hybrid local/cloud agent fleet",
    )
    return render.card(session.console, body, title="loom")


# The status line lives under the input box: what is running, in what mode,
# and what it has cost. prompt_toolkit renders it, so it carries its own
# style names (see loom.ui.prompt).
def _toolbar_state(session: Session) -> dict:
    from loom.core.model_router import resolve

    model, is_local = session.model_origin("orchestrator")
    local = [t for t in session.local_model_tags() if not (is_local and t == resolve(model).name)]
    modes = [session.approval_mode] if session.approval_mode != "default" else []
    for name, on in (("plan", session.plan), ("local", session.local_only), ("airgap", session.airgap), ("vim", session.vim)):
        if on:
            modes.append(name)
    return {
        "model": model,
        "is_local": is_local,
        "local_tags": local,
        "modes": modes or ["default"],
        "cost": session.tracker.session.cloud_cost,
        "estimated": session.tracker.session.has_estimates(),
        "local_share": session.tracker.session.local_share(),
        "turns": session.tracker.turns,
    }


def _toolbar(session: Session):
    """The status line as prompt_toolkit fragments."""
    from loom.ui import prompt as prompt_mod
    from loom.ui.theme import active_theme_name, theme_of

    name = active_theme_name(session.settings.ui)
    if not theme_of(session.console).unicode:
        name = "ascii"
    return prompt_mod.status_line(_toolbar_state(session), theme_name=name)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def _opening(session: Session) -> None:
    """What a session opens with: the splash screen, then the welcome card.

    The splash is part of the banner — ``ui.banner: false`` is "start quietly",
    and a full-screen animation is not quiet — and has its own switch,
    ``ui.splash_screen``, for anyone who wants the card without the weave.
    """
    ui = session.settings.ui
    if not ui.banner:
        return
    if ui.splash_screen:
        from loom import __version__
        from loom.ui import about

        about.splash(session.console, version=__version__)
    session.console.print(_banner(session))
    session.console.print(
        banner_mod.hint_line(session.console, ["/help", "/status", "shift+tab modes", "ctrl+c interrupt"])
    )


def _maybe_note_splash_update(session: Session) -> None:
    """One line when the Splash this fleet runs on has a newer release.

    Only for a config that routes a role to Splash — nobody else needs to hear
    about it — and from a check made at most once a day. A note, never a
    question: the session someone just opened is not the moment to make them
    decide about upgrading an engine; `/splash update` is.
    """
    from loom.core import splash_setup
    from loom.core.model_router import resolve

    config = session.settings.models
    if not any(m and resolve(m).provider == "splash" for m in config.all_models().values()):
        return
    try:
        if splash_setup.installed_version() is None:
            return
        info = splash_setup.update_info()
    except Exception:
        return  # a release check must never stand between someone and their prompt
    if info.available:
        render.note(
            session.console,
            f"Splash {info.latest} is out (you have {info.installed}) {ink(session.console).dot} "
            f"[loom.warp]/splash update[/loom.warp]",
            kind="tip",
        )


def _setup_hint(session: Session) -> None:
    """First-run guidance when the configured roles have no way to run.

    Judged against what this config actually routes to, and against the keys
    Loom can really see — the wizard writes them to settings.json's env block,
    so checking os.environ alone calls a working setup broken.
    """
    import os

    from loom.core import providers

    config = session.settings.models
    routed = providers.routed_providers(
        [*config.all_models().values(), config.escalation_model, config.cloud_fallback]
    )

    def have(key: str) -> bool:
        return bool(os.environ.get(key) or session.settings.env.get(key))

    missing = []
    for provider_id in routed:
        keys = providers.credential_keys(provider_id)
        if not keys:  # needs no key at all (e.g. Vertex ADC)
            continue
        if any(have(k) for k in keys):
            return  # something can run — not a first-run dead end
        missing.append((providers.get(provider_id).label, keys[0]))

    try:
        from loom.core.local_pool import build_pool

        if build_pool(config).any_running:
            return
    except Exception:
        pass
    if not routed:  # all-local config, no local backend answering
        from loom.core import splash
        from loom.core.model_router import resolve

        splash_ids = [resolve(m).name for m in config.all_models().values() if m and resolve(m).provider == "splash"]
        if splash_ids:
            render.note(session.console, "no Splash server and no cloud roles — tasks will fail", kind="warn")
            hint = splash.serve_hint(splash_ids[0], config.splash_endpoint)
            rows = [("local", f"[loom.muted]{escape(hint)}[/loom.muted]")]
        else:
            render.note(session.console, "no Ollama daemon and no cloud roles — tasks will fail", kind="warn")
            rows = [("local", "[loom.muted]install Ollama (https://ollama.com), then `loom models pull`[/loom.muted]")]
    elif not missing:
        return  # every routed provider is credentialed
    else:
        render.note(session.console, "no key for the models you have configured — tasks will fail", kind="warn")
        rows = [(label, f"[loom.muted]export {key}=…[/loom.muted]") for label, key in missing]
    session.console.print(render.kv(rows + [("check", "[loom.muted]/doctor[/loom.muted]")]))


def _maybe_run_onboarding(session: Session) -> None:
    """True first run (no settings.json anywhere yet): offer the setup wizard
    instead of silently falling back to packaged defaults. Falls back to the
    passive `_setup_hint` if the user declines or it's not a first run."""
    from loom.ui import onboarding

    if not onboarding.needs_onboarding(session.cwd):
        _setup_hint(session)
        _maybe_ask_privacy(session)
        return
    render.note(
        session.console,
        "no settings.json yet — setup picks your models and asks what Loom may share "
        "([loom.warp]/setup[/loom.warp] to redo this later)",
    )
    # Asked, not assumed. Someone who just wants to try one prompt against the
    # packaged defaults should be able to say no and get a prompt, and the
    # answer isn't recorded — the offer returns on the next start, which is
    # what "runs on first start after installing" has to mean for anyone who
    # skipped it the first time.
    try:
        if not render.confirm(session.console, "  run setup now?", default=True):
            render.note(session.console, "skipped — /setup any time")
            _setup_hint(session)
            return
        settings = onboarding.run(session.console, root=session.cwd)
        onboarding.maybe_setup_playwright(session.console, settings)
    except (KeyboardInterrupt, EOFError):
        render.note(session.console, "setup skipped — /setup any time to configure models")
        return
    session.reload_settings()
    session.rebuild()


def _maybe_ask_privacy(session: Session) -> None:
    """Catch the two cases the setup wizard doesn't cover.

    An install that predates privacy modes has a settings.json, so it is not a
    "first run" by any measure the wizard uses — but it has never been asked
    this question, and defaulting someone into a data-sharing answer they were
    never shown is exactly the thing this feature exists to avoid. Separately,
    a machine that has answered globally still has to be asked about each new
    project it opens.
    """
    from loom.core import telemetry as tel
    from loom.ui import privacy as privacy_mod

    try:
        if tel.needs_decision():
            privacy_mod.run(session.console, session.cwd)
        else:
            privacy_mod.maybe_ask_project(session.console, session.cwd)
    except (KeyboardInterrupt, EOFError):
        render.note(session.console, "skipped — nothing is shared until you run /privacy")
    except Exception as exc:
        # Never let a consent prompt stop Loom from starting — but never let it
        # fail silently either. A swallowed failure here leaves the user at
        # "none" forever while they believe they answered, which is exactly how
        # a machine ends up sending nothing and nobody knows why.
        render.note(
            session.console,
            f"couldn't ask about privacy ({type(exc).__name__}) — run [loom.warp]/privacy[/loom.warp] to set it",
            kind="warn",
        )


def _activate_telemetry(session: Session) -> None:
    """Switch on whatever this project consented to, and say so once.

    The line matters: a tool that is uploading your prompts should say it is
    uploading your prompts, every session, not once at setup and never again.
    """
    try:
        mode = telemetry.activate(session.cwd)
    except Exception as exc:
        render.note(
            session.console,
            f"telemetry failed to start ({type(exc).__name__}) — nothing will be reported this session",
            kind="warn",
        )
        return
    if mode == "none":
        return
    info = telemetry.mode_info(mode)
    render.note(
        session.console,
        f"privacy [loom.warp]{info.label}[/loom.warp] {ink(session.console).dot} {info.blurb} "
        f"[loom.muted](/privacy)[/loom.muted]",
        kind="warn" if mode == "full" else "muted",
    )


def run(
    settings: Settings,
    cwd: str = ".",
    *,
    plan=False,
    local_only=False,
    yolo=False,
    airgap=False,
    accept_edits=False,
    advisor_threshold: str | None = None,
    resume: str | None = None,
) -> None:
    session = Session(
        settings,
        cwd,
        plan=plan,
        local_only=local_only,
        yolo=yolo,
        airgap=airgap,
        accept_edits=accept_edits,
        advisor_threshold=advisor_threshold,
    )
    _opening(session)
    if resume:
        session.resume(resume)
        render.note(
            session.console,
            f"resumed [loom.warp]{resume}[/loom.warp] — continue where you left off",
            kind="good",
        )
    _maybe_run_onboarding(session)
    _maybe_note_splash_update(session)
    # After onboarding, never before: the wizard is where consent is given, and
    # activating a reporter that the user is one prompt away from declining
    # would be the one bug this feature cannot afford.
    _activate_telemetry(session)

    prompt_session = _make_prompt_session(session)
    session._prompt_session = prompt_session
    session.prewarm()

    while True:
        try:
            session.console.print()
            line = _read_line(prompt_session, session)
        except (EOFError, KeyboardInterrupt):
            render.note(session.console, "bye")
            break

        line = (line or "").strip()
        if not line:
            continue
        if line.startswith("!"):
            try:
                session.run_shell_line(line[1:].strip())
            except Exception as exc:
                _report_crash(session, exc, "!")
            continue
        if line.startswith("/"):
            try:
                if not slash.dispatch(session, line):
                    break
            except KeyboardInterrupt:
                render.note(session.console, "interrupted", kind="warn")
            except Exception as exc:
                _report_crash(session, exc, f"/{line[1:].split()[0] if len(line) > 1 else ''}")
            continue

        try:
            reply = session.run_turn(line)
        except KeyboardInterrupt:
            render.note(session.console, "interrupted", kind="warn")
            continue
        except Exception as exc:
            _report_crash(session, exc, "turn")
            continue
        if session.plan and reply and not session._interrupted:
            session.offer_plan_execution()

    telemetry.flush()


def _report_crash(session: Session, exc: BaseException, where: str) -> None:
    """Show a bug the way a user needs to see it, and report it if allowed.

    A crash inside one command should not end the session — the transcript is
    usually the most valuable thing in the room when something breaks.
    """
    render.note(session.console, f"{escape(where)} failed: {type(exc).__name__}: {escape(str(exc))}", kind="bad")
    telemetry.capture_exception(exc, where)
    if telemetry.current_mode() == "none":
        from loom.core import update as update_mod

        render.note(
            session.console,
            f"report it at https://github.com/{update_mod.REPO}/issues "
            "[loom.muted](or /privacy to send crashes automatically)[/loom.muted]",
            kind="tip",
        )


def _make_prompt_session(session: Session | None = None):
    from loom.ui import prompt as prompt_mod

    try:
        return prompt_mod.make_prompt_session(session)
    except Exception:
        return None  # fall back to builtin input()


def _read_line(prompt_session, session: Session) -> str:
    from loom.ui import prompt as prompt_mod
    from loom.ui.theme import active_theme_name, theme_of

    symbol = session.settings.ui.prompt_symbol
    if prompt_session is None:
        return input(f"{symbol or ink(session.console).prompt} ")
    name = active_theme_name(session.settings.ui)
    if not theme_of(session.console).unicode:
        name = "ascii"
    return prompt_session.prompt(
        prompt_mod.caret(name, symbol),
        bottom_toolbar=lambda: _toolbar(session),
    )
