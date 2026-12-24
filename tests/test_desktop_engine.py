"""The desktop engine, in this process: commands in, events out.

``test_desktop.py`` drives a real engine process over HTTP. Here a
``DesktopSession`` runs on a thread with the real ``serve``/``read_commands``
pair and the real agent graph; only the language model is scripted.
"""

import json
import os
import queue
import sys
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from loom.core import config as cfg
from loom.core import ollama
from loom.core import settings as st
from loom.core.text import message_text
from loom.desktop import engine
from loom.middleware import policy

MODEL = "claude-sonnet-5"
WAIT = 30  # a ceiling for a broken engine, never a pause


# ------------------------------------------------------------ a scripted model


class Brain:
    """What the model says. ``reply(messages)`` returns a string, an AIMessage,
    an iterator of string pieces, or raises."""

    def __init__(self):
        self.reply = lambda messages: "All done."
        self.asked: list[list] = []
        self.built: list[tuple[str, str]] = []  # (model, effort)

    def users(self, call=-1) -> list[str]:
        return [message_text(m) for m in self.asked[call] if m.type == "human"]


BRAIN = Brain()


class _Scripted(BaseChatModel):
    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        BRAIN.asked.append(list(messages))
        said = BRAIN.reply(messages)
        ident = f"m{len(BRAIN.asked)}"
        if isinstance(said, AIMessage):
            calls = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(said.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(
                content=said.content, id=ident, tool_call_chunks=calls, additional_kwargs=said.additional_kwargs))
        else:
            for piece in [said] if isinstance(said, str) else said:
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece, id=ident))
                if run_manager:
                    run_manager.on_llm_new_token(piece, chunk=chunk)
                yield chunk
        yield ChatGenerationChunk(message=AIMessageChunk(
            content="", id=ident, usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105},
            response_metadata={"model_name": MODEL}))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        whole = None
        for chunk in self._stream(messages, stop, None, **kwargs):
            whole = chunk if whole is None else whole + chunk
        message = AIMessage(content=whole.message.content, tool_calls=whole.message.tool_calls, id=whole.message.id,
                            usage_metadata=whole.message.usage_metadata,
                            response_metadata=whole.message.response_metadata)
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(name, ident="call_1", **args):
    return {"name": name, "args": args, "id": ident}


def calls(*tool_calls):
    return AIMessage(content="", tool_calls=list(tool_calls))


def on(prompt, *tool_calls, then="All done."):
    """Answer ``prompt`` with tool calls, and everything else with ``then``."""
    return lambda messages: (
        calls(*tool_calls) if messages[-1].type == "human" and prompt in message_text(messages[-1]) else then
    )


# ------------------------------------------------------------ an engine on a thread


class Engine:
    def __init__(self, root, **options):
        self.events: list[dict] = []
        self._changed = threading.Condition()
        self._lines: queue.Queue = queue.Queue()
        self.root = root
        parsed = engine.Options.parse({"kind": "chat", **options})
        self.session = engine.DesktopSession(st.load_settings(root), str(root), parsed, self._on_event)
        self.commands: queue.Queue = queue.Queue()
        self._threads = [
            threading.Thread(target=engine.read_commands, args=(iter(self._lines.get, None), self.session, self.commands), daemon=True),
            threading.Thread(target=engine.serve, args=(self.session, self.commands), daemon=True),
        ]
        for t in self._threads:
            t.start()

    def _on_event(self, event):
        json.dumps(event)  # everything has to cross a pipe
        with self._changed:
            self.events.append(event)
            self._changed.notify_all()

    def tell(self, op, **fields):
        self.raw(json.dumps({"op": op, **fields}))

    def raw(self, line):
        self._lines.put(line + "\n")

    def wait(self, kind, n=1):
        """The ``n``-th event of a kind, once it has been said."""
        def found():
            return [e for e in self.events if e["type"] == kind]
        with self._changed:
            if not self._changed.wait_for(lambda: len(found()) >= n, WAIT):
                raise AssertionError(f"no {kind} #{n}; last events: {self.events[-6:]}")
            return found()[n - 1]

    def turn(self, text, **fields):
        done = len(self.of("turn_end"))
        self.tell("send", text=text, **fields)
        return self.wait("turn_end", done + 1)

    def of(self, kind):
        return [e for e in self.events if e["type"] == kind]

    def said(self):
        return "".join(e["delta"] for e in self.of("text"))

    def hang_up(self):
        self._lines.put(None)

    def ended(self):
        for t in self._threads:
            t.join(WAIT)
        return not any(t.is_alive() for t in self._threads)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    global BRAIN
    BRAIN = Brain()
    home = tmp_path / "loomhome"
    home.mkdir()
    write_settings(home)
    monkeypatch.setenv("LOOM_HOME", str(home))
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", home)
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", home / "config.yaml")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", home / "settings.json")
    monkeypatch.setattr(ollama, "status", lambda config: ollama.OllamaStatus(False, False, [], "http://none"))

    def build(model, config):
        BRAIN.built.append((model, config.effort))
        return _Scripted()

    for where in ("loom.core.model_router", "loom.core.orchestrator", "loom.subagents.base"):
        monkeypatch.setattr(f"{where}.build_model", build)
    # Process-wide slots a turn sets; put back for whichever test runs next.
    for slot in (policy.auto_approve, policy.auto_approve_edits, policy.confirm_callback):
        monkeypatch.setattr(slot, "_value", slot.get())
    return home


def write_settings(home, *, permissions=None, hooks=None, **models):
    roles = ("explorer", "editor", "bash", "searcher", "general-purpose", "tester")
    data = {
        "mcp_servers": {"playwright": {"command": "npx", "enabled": False}},
        "models": {
            "orchestrator": MODEL, "advisor": MODEL, "escalation_model": MODEL, "cloud_fallback": MODEL,
            "orchestration": "direct", "subagents": {r: MODEL for r in roles}, **models,
        },
    }
    if permissions:
        data["permissions"] = permissions
    if hooks:
        data["hooks"] = hooks
    (home / "settings.json").write_text(json.dumps(data))


@pytest.fixture
def start(tmp_path):
    running = []

    def go(**options):
        root = tmp_path / "proj"
        root.mkdir(exist_ok=True)
        running.append(Engine(root, **options))
        return running[-1]

    yield go
    for e in running:
        e.hang_up()
        assert e.ended(), "the engine outlived its host"


def silent(tmp_path, **options):
    """A session with nobody reading commands, for driving one piece at a time."""
    events: list[dict] = []
    parsed = engine.Options.parse({"kind": "chat", **options})
    return engine.DesktopSession(st.load_settings(tmp_path), str(tmp_path), parsed, events.append), events


# ------------------------------------------------------------ options


def test_options_ignore_what_they_do_not_know_and_what_is_unset():
    opts = engine.Options.parse({"kind": "chat", "effort": None, "theme": "dark", "airgap": True})
    assert (opts.kind, opts.mode, opts.effort, opts.airgap) == ("chat", "default", "", True)


@pytest.mark.parametrize("bad, why", [({"mode": "root"}, "mode must be"), ({"kind": "shell"}, "kind must be")])
def test_options_refuse_unknown_modes_and_kinds(bad, why):
    with pytest.raises(ValueError, match=why):
        engine.Options.parse(bad)


# ------------------------------------------------------------ a turn


def test_a_turn_streams_its_thinking_and_text_then_a_receipt(start):
    BRAIN.reply = lambda m: iter(["Hel", "lo ", "wörld 🎉"])
    e = start()
    end = e.turn("hi")
    assert e.said() == "Hello wörld 🎉"
    assert [e.events[0]["type"], e.events[-1]["type"]] == ["turn_start", "turn_end"]
    assert end["status"] == "complete" and end["model"] == MODEL and end["local"] is False
    turn = end["receipt"]["turn"]
    assert turn["cloud_tokens"] == 105 and turn["output_tokens"] == 5 and turn["cost_usd"] > 0
    assert [(r["role"], r["calls"]) for r in end["receipt"]["roles"]] == [("orchestrator", 1)]


def test_the_receipt_adds_up_over_the_conversation(start):
    e = start()
    first, second = e.turn("one")["receipt"], e.turn("two")["receipt"]
    assert second["turn"]["cloud_tokens"] == 105
    assert second["session"]["cloud_tokens"] == 210
    assert second["session"]["cost_usd"] == pytest.approx(first["turn"]["cost_usd"] * 2)


def test_reasoning_is_kept_apart_from_the_answer(start):
    BRAIN.reply = lambda m: AIMessage(content="42", additional_kwargs={"reasoning_content": "six times seven"})
    e = start()
    e.turn("?")
    assert [t["delta"] for t in e.of("thinking")] == ["six times seven"]
    assert e.said() == "42"


def test_project_memory_opens_a_code_session_once(start, tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "LOOM.md").write_text("always use tabs")
    e = start(kind="code")
    e.turn("first")
    e.turn("second")
    first, second = BRAIN.users()
    assert "always use tabs" in first and first.endswith("first")
    assert second == "second"


def test_a_chat_never_sees_the_directory_it_runs_in(start, tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "LOOM.md").write_text("always use tabs")
    e = start()
    e.turn("first")
    assert BRAIN.users() == ["first"]


def test_a_resumed_thread_keeps_its_history_and_gets_no_second_introduction(start, tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "LOOM.md").write_text("always use tabs")
    e = start(kind="code", thread_id="loom-kept")
    e.turn("first")
    e.hang_up()
    assert e.ended()
    again = start(kind="code", thread_id="loom-kept", resumed=True)
    again.turn("second")
    first, second = BRAIN.users()
    assert first.endswith("first") and second.endswith("second")
    assert "always use tabs" in first and "always use tabs" not in second


def test_a_carried_summary_goes_out_with_the_next_message_only(start):
    e = start(carry="we chose Postgres")
    e.turn("go on")
    e.turn("and then")
    first, second = BRAIN.users()
    assert "we chose Postgres" in first and first.endswith("go on")
    assert second == "and then"


def test_images_belong_to_the_message_they_came_with(start):
    e = start()
    e.turn("what is this", images=[{"mime": "image/png", "data": "QUJD"}])
    e.turn("thanks")
    humans = [m.content for m in BRAIN.asked[-1] if m.type == "human"]
    assert humans == [
        [{"type": "text", "text": "what is this"}, {"type": "image", "base64": "QUJD", "mime_type": "image/png"}],
        "thanks",
    ]


# ------------------------------------------------------------ when things go wrong


def test_a_model_error_is_retried_and_the_answer_still_arrives(start):
    def flaky(messages):
        if len(BRAIN.asked) == 1:
            raise OSError("connection reset")
        return "recovered"

    BRAIN.reply = flaky
    e = start()
    end = e.turn("hi")
    assert end["status"] == "complete" and e.said() == "recovered"
    assert any("connection reset" in n["text"] for n in e.of("notice"))
    assert BRAIN.users() == ["hi"]  # asked again, not twice


def test_a_model_that_stays_down_fails_the_turn_but_not_the_chat(start):
    def down(messages):
        raise OSError("no route to host")

    BRAIN.reply = down
    e = start()
    assert e.turn("hi")["status"] == "failed"
    assert any("no route to host" in n["text"] for n in e.of("notice"))
    BRAIN.reply = lambda m: "back"
    assert e.turn("again")["status"] == "complete"
    assert e.said() == "back"


def test_a_failed_model_call_is_shown_as_an_error_not_a_warning(tmp_path):
    session, events = silent(tmp_path)

    class Refused(Exception):
        status_code = 401

    class Agent:
        def stream(self, *a, **k):
            raise Refused("invalid x-api-key")

    session.bundle = fake_bundle(Agent())
    session.turn("hi")
    assert next(e for e in events if "invalid x-api-key" in e.get("text", ""))["level"] == "bad"


def test_a_refused_key_is_not_tried_twice(start):
    class Refused(Exception):
        status_code = 401

    def refuse(messages):
        raise Refused("invalid x-api-key")

    BRAIN.reply = refuse
    e = start()
    assert e.turn("hi")["status"] == "failed"
    assert len(BRAIN.asked) == 1
    assert any("invalid x-api-key" in n["text"] for n in e.of("notice"))


def test_a_crash_inside_a_turn_is_reported_and_survived(start, monkeypatch):
    e = start()
    with monkeypatch.context() as m:
        m.setattr("loom.core.sessions.record", lambda *a: (_ for _ in ()).throw(PermissionError("read-only disk")))
        assert e.turn("hi")["status"] == "failed"
    assert any("read-only disk" in n["text"] for n in e.of("notice"))
    assert e.turn("again")["status"] == "complete"


def test_a_prompt_blocked_by_a_hook_never_reaches_the_model(start, home):
    write_settings(home, hooks={"user_prompt_submit": [{"matcher": "*", "command": "echo not today; exit 1"}]})
    e = start()
    assert e.turn("hi")["status"] == "failed"
    assert BRAIN.asked == []
    assert any("blocked" in n["text"] for n in e.of("notice"))


@pytest.mark.parametrize("line", ["", "not json", '{"op": "send"', '{"op": "dance"}', "{}"])
def test_a_line_it_cannot_use_does_not_end_the_conversation(start, line):
    e = start()
    e.raw(line)
    assert e.turn("hi")["status"] == "complete"
    assert len(BRAIN.asked) == 1


@pytest.mark.parametrize("line", ["[]", "null", "5"])
def test_json_that_is_no_command_does_not_end_the_reader(tmp_path, line):
    session, _ = silent(tmp_path)
    commands = queue.Queue()
    engine.read_commands([line + "\n", '{"op": "undo"}\n'], session, commands)
    assert [commands.get_nowait(), commands.get_nowait()] == [{"op": "undo"}, None]


# ------------------------------------------------------------ approvals


WRITE = call("write_file", file_path="/a.txt", content="hi\n")


def test_yes_covers_one_call(start):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    for n, prompt in enumerate(["write it", "write it again"], 1):
        e.tell("send", text=prompt)
        ask = e.wait("approval", n)
        assert ask["name"] == "write_file" and ask["args"] == {"path": "a.txt"}
        e.tell("answer", id=ask["id"], choice="yes")
        assert e.wait("approval_done", n)["choice"] == "yes"
        e.wait("turn_end", n)
    assert (e.root / "a.txt").read_text() == "hi\n"


def test_always_covers_the_tool_from_then_on_but_not_outside_the_project(start, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("old")
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    e.tell("send", text="write it")
    e.tell("answer", id=e.wait("approval")["id"], choice="always")
    e.wait("turn_end")
    (e.root / "a.txt").unlink()
    assert e.turn("write again")["status"] == "complete"
    assert (e.root / "a.txt").exists() and len(e.of("approval")) == 1

    BRAIN.reply = on("elsewhere", call("edit_file", file_path=str(outside), old_string="old", new_string="new"))
    e.tell("send", text="now elsewhere")
    ask = e.wait("approval", 2)
    assert "outside the project" in ask["reason"] and "outside the project" in ask["remember"]
    e.tell("answer", id=ask["id"], choice="no")
    e.wait("turn_end", 3)
    assert outside.read_text() == "old"


@pytest.mark.parametrize("choice", ["no", "sure", ""])
def test_anything_but_a_yes_declines_and_passes_the_feedback_on(start, choice):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    e.tell("send", text="write it")
    e.tell("answer", id=e.wait("approval")["id"], choice=choice, feedback="use b.txt")
    assert e.wait("turn_end")["status"] == "complete"
    assert e.of("approval_done")[0]["choice"] == "no"
    assert not (e.root / "a.txt").exists()
    assert "use b.txt" in message_text(BRAIN.asked[-1][-1])


def test_parallel_questions_are_answered_one_by_one(start):
    BRAIN.reply = on("both", WRITE, call("write_file", "call_2", file_path="/b.txt", content="b\n"))
    e = start(kind="code")
    e.tell("send", text="write both")
    e.wait("approval", 2)
    asks = {a["args"]["path"]: a["id"] for a in e.of("approval")}
    e.tell("answer", id="nobody", choice="yes")  # a card from an earlier turn
    e.tell("answer", id=asks["b.txt"], choice="yes")
    assert e.wait("approval_done")["id"] == asks["b.txt"]
    e.tell("answer", id=asks["a.txt"], choice="no")
    e.wait("turn_end")
    assert (e.root / "b.txt").exists() and not (e.root / "a.txt").exists()


def test_stopping_while_a_question_is_open_declines_it(start):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    e.tell("send", text="write it")
    ask = e.wait("approval")
    e.tell("interrupt")
    assert e.wait("turn_end")["status"] == "interrupted"
    assert e.wait("approval_done") == {"type": "approval_done", "id": ask["id"], "choice": "no"}
    assert not (e.root / "a.txt").exists()


def test_a_denied_command_is_not_even_asked_about(start, home):
    write_settings(home, permissions={"deny": ["write_file(a.txt)"], "ask": ["write_file"]})
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    assert e.turn("write it")["status"] == "complete"
    assert e.of("approval") == [] and not (e.root / "a.txt").exists()


# ------------------------------------------------------------ modes


def test_accept_edits_writes_without_asking_but_still_asks_for_the_shell(start):
    BRAIN.reply = lambda m: (
        calls(WRITE) if m[-1].type == "human"
        else calls(call("execute", "call_2", command="echo hi")) if m[-1].name == "write_file" else "done"
    )
    e = start(kind="code", mode="accept-edits")
    e.tell("send", text="go")
    ask = e.wait("approval")
    assert ask["name"] == "execute" and ask["args"]["command"] == "echo hi"
    assert (e.root / "a.txt").exists()
    e.tell("answer", id=ask["id"], choice="no")
    e.wait("turn_end")


def test_the_mode_changes_between_turns_and_the_thread_carries_on(start):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code", mode="plan")
    assert e.turn("think about it")["plan_ready"] is True
    # A model that writes regardless gets nowhere, and nobody is asked about it.
    e.turn("write anyway")
    assert not (e.root / "a.txt").exists() and not e.of("approval")

    e.tell("options", mode="yolo")
    end = e.turn("write it")
    assert end["plan_ready"] is False
    assert (e.root / "a.txt").exists() and not e.of("approval")
    assert [u.rsplit("\n\n", 1)[-1] for u in BRAIN.users()] == ["think about it", "write anyway", "write it"]

    e.tell("options", mode="nonsense")
    e.tell("options", mode="default")
    e.tell("send", text="write once more")
    e.tell("answer", id=e.wait("approval")["id"], choice="no")
    assert e.wait("turn_end", 4)["status"] == "complete"


def test_model_and_effort_are_this_conversations_own(start, home):
    e = start(model="claude-opus-4-8", effort="low")
    assert e.turn("hi")["model"] == "claude-opus-4-8"
    assert BRAIN.built[-1] == ("claude-opus-4-8", "low")

    # Changing one keeps the other, though the settings are read again …
    write_settings(home, effort="medium")
    e.tell("options", effort="high")
    e.turn("more")
    assert BRAIN.built[-1] == ("claude-opus-4-8", "high")
    # … and letting go of both returns to what the settings say now.
    e.tell("options", model="", effort="")
    assert e.turn("and more")["model"] == MODEL
    assert BRAIN.built[-1] == (MODEL, "medium")
    assert BRAIN.users() == ["hi", "more", "and more"]
    assert json.loads((home / "settings.json").read_text())["models"]["orchestrator"] == MODEL


@pytest.mark.parametrize("options", [{"kind": "chat", "local_only": True}, {"kind": "code", "local_only": True},
                                     {"kind": "code", "airgap": True}])
def test_without_a_running_local_model_nothing_goes_to_the_cloud_instead(start, home, options):
    write_settings(home, subagents={"general-purpose": "ollama/qwen3:4b", "explorer": "ollama/qwen3:4b"})
    e = start(**options)
    assert e.turn("secret")["status"] == "failed"
    assert BRAIN.asked == []
    assert any("ollama" in n["text"].lower() for n in e.of("notice"))


@pytest.mark.parametrize("kind", [
    "chat",
    "code",
])
def test_local_only_refuses_a_setup_with_no_local_model(start, kind):
    e = start(kind=kind, local_only=True)
    end = e.turn("secret")
    assert BRAIN.asked == [] and end["status"] == "failed"


def test_local_only_can_be_switched_on_and_off_mid_conversation(start):
    e = start()
    e.turn("one")
    e.tell("options", local_only=True)
    assert e.turn("two")["status"] == "failed"
    e.tell("options", local_only=False)
    assert e.turn("three")["status"] == "complete"
    assert BRAIN.users() == ["one", "three"]


# ------------------------------------------------------------ stopping and leaving


@pytest.fixture
def stuck():
    """A model that says one thing and then thinks until it is let go."""
    release = threading.Event()

    def reply(messages):
        if "forever" not in message_text(messages[-1]):
            return "All done."

        def pieces():
            yield "hm"
            release.wait(WAIT)
            yield "never seen"

        return pieces()

    BRAIN.reply = reply
    yield release
    release.set()


def test_stop_does_not_wait_for_a_silent_model(start, stuck):
    e = start()
    e.tell("send", text="think forever")
    e.wait("text")
    began = time.monotonic()
    e.tell("interrupt")
    end = e.wait("turn_end")
    assert time.monotonic() - began < 5 and not stuck.is_set()
    assert end["status"] == "interrupted" and end["plan_ready"] is False
    stuck.set()
    # The stop was for that turn only.
    assert e.turn("next")["status"] == "complete"
    assert e.said() == "hmAll done."


def test_an_idle_stop_does_not_spoil_the_next_turn(start):
    e = start()
    e.turn("one")
    e.tell("interrupt")
    assert e.turn("two")["status"] == "complete"


@pytest.mark.parametrize("goodbye", ["quit", "end of input"])
def test_the_engine_leaves_with_its_host_even_mid_turn(start, stuck, goodbye):
    e = start()
    e.tell("send", text="think forever")
    e.wait("text")
    e.tell("quit") if goodbye == "quit" else e.hang_up()
    assert e.ended() and not stuck.is_set()
    assert e.of("turn_end")[0]["status"] == "interrupted"


def test_the_engine_leaves_with_its_host_while_a_question_is_open(start):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code")
    e.tell("send", text="write it")
    e.wait("approval")
    e.hang_up()
    assert e.ended()
    assert not (e.root / "a.txt").exists()


def test_a_stop_that_arrives_before_the_turn_begins_still_counts(tmp_path):
    session, events = silent(tmp_path)
    commands = queue.Queue()
    # A cold engine finds both lines waiting: the user sent, then thought better.
    reader = [json.dumps({"op": "send", "text": "hi"}), json.dumps({"op": "interrupt"})]
    engine.read_commands(reader, session, commands)
    engine.serve(session, commands)
    assert BRAIN.asked == []


def test_stop_also_ends_the_retry_after_a_failed_stream(tmp_path):
    session, events = silent(tmp_path)

    class Agent:
        def stream(self, *a, **k):
            raise OSError("reset")

        def invoke(self, *a, **k):
            session.stop_turn()
            return {"messages": [AIMessage(content="too late")]}

    session.bundle = fake_bundle(Agent())
    session.turn("hi")
    assert events[-1]["status"] == "interrupted"


def test_stopping_at_a_question_starts_no_further_model_call(tmp_path):
    from loom.core.cancel import TurnCancel

    session, _ = silent(tmp_path, kind="code")
    asked_again, over = [], threading.Event()

    class Agent:
        def stream(self, inputs, config=None, **k):
            yield update(AIMessage(content="may I?", id="a"))
            session._confirm("write_file", {"path": "a.txt", "content": "x"}, "requires approval")
            try:  # what LangGraph does next: hand the refusal to the model
                for handler in config["callbacks"]:
                    if isinstance(handler, TurnCancel):
                        handler.on_chat_model_start({}, [])
                asked_again.append(True)
            finally:
                over.set()

    def page(event):
        if event["type"] == "text":
            over.wait(2)  # the turn's own thread is busy, as it may well be
        elif event["type"] == "approval":
            session.stop_turn()

    session.emit = page
    session.bundle = fake_bundle(Agent())
    session.turn("go")
    assert over.is_set() and asked_again == []


# ------------------------------------------------------------ undo and compact


def test_undo_walks_back_one_turn_at_a_time(start):
    text = {"v": "one\n"}
    BRAIN.reply = lambda m: (
        calls(call("write_file", file_path="/new.txt", content="n") if text["v"] == "one\n"
              else call("edit_file", file_path="/old.txt", old_string="original", new_string="changed"))
        if m[-1].type == "human" else "done"
    )
    e = start(kind="code", mode="yolo")
    (e.root / "old.txt").write_text("original")
    e.turn("first")
    text["v"] = "two\n"
    e.turn("second")
    assert (e.root / "old.txt").read_text() == "changed"
    e.tell("undo")
    assert e.wait("undone")["files"] == ["old.txt"]
    assert (e.root / "old.txt").read_text() == "original" and (e.root / "new.txt").exists()
    e.tell("undo")
    assert e.wait("undone", 2)["files"] == ["new.txt"]
    assert not (e.root / "new.txt").exists()
    e.tell("undo")
    assert e.wait("undone", 3)["files"] == []


def test_a_command_that_fails_says_so_and_the_chat_goes_on(start):
    BRAIN.reply = on("write", WRITE)
    e = start(kind="code", mode="yolo")
    e.turn("write it")
    index = next((e.root / ".loom" / "undo").glob("*/index.json"))
    index.write_text("{")
    e.tell("undo")
    e.wait("notice")
    assert any(n["text"].startswith("undo failed") and n["level"] == "bad" for n in e.of("notice"))
    assert e.turn("hello")["status"] == "complete"


def test_compact_starts_a_fresh_thread_that_knows_the_summary(start):
    e = start(thread_id="loom-old")
    e.turn("we use Postgres")
    BRAIN.reply = lambda m: "Decided: Postgres."
    e.tell("compact")
    done = e.wait("compacted")
    assert done["ok"] and done["summary"] == "Decided: Postgres." and done["thread_id"] != "loom-old"
    e.turn("go on")
    (only,) = BRAIN.users()
    assert "Decided: Postgres." in only and only.endswith("go on") and "we use Postgres" not in only


def test_compacting_nothing_changes_nothing(start):
    e = start(thread_id="loom-old")
    e.tell("compact")
    done = e.wait("compacted")
    assert (done["ok"], done["thread_id"], done["summary"]) == (False, "loom-old", "")
    assert any("nothing to compact" in n["text"] for n in e.of("notice"))


def test_a_failed_compact_keeps_the_conversation(start):
    e = start(thread_id="loom-old")
    e.turn("we use Postgres")

    def down(messages):
        raise OSError("offline")

    BRAIN.reply = down
    e.tell("compact")
    assert e.wait("compacted")["ok"] is False
    assert any("offline" in n["text"] for n in e.of("notice"))
    BRAIN.reply = lambda m: "ok"
    e.turn("go on")
    assert BRAIN.users() == ["we use Postgres", "go on"]


# ------------------------------------------------------------ what the page is shown


def fake_bundle(agent):
    return SimpleNamespace(agent=agent, persistent=False, fallbacks={}, substitutions={}, model_string=MODEL)


def replay(tmp_path, *items):
    """The events for a scripted LangGraph stream."""
    session, events = silent(tmp_path, kind="code")

    class Agent:
        def stream(self, *a, **k):
            yield from items

    session.bundle = fake_bundle(Agent())
    session.turn("go")
    return events


def update(message, ns=(), node="model"):
    return (ns, "updates", {node: {"messages": [message]}})


def test_nested_work_is_filed_under_the_call_that_started_it(tmp_path):
    asked = AIMessage(content="", id="a", tool_calls=[
        call("task", "t1", description="look around", subagent_type="explorer"),
        call("task", "t2", description="change it", subagent_type="editor"),
    ])
    events = replay(
        tmp_path, update(asked),
        update(AIMessage(content="found it", id="b"), ns=("tools:1",)),
        update(AIMessage(content="changed it", id="c"), ns=("tools:2",)),
        update(AIMessage(content="still me", id="d"), ns=("tools:1", "model:9")),
        update(AIMessage(content="All good.", id="e")),
    )
    tasks = [e for e in events if e["type"] == "tool"]
    assert [(t["id"], t["role"], t["prompt"], t["model"], t["local"]) for t in tasks] == [
        ("t1", "explorer", "look around", MODEL, False), ("t2", "editor", "change it", MODEL, False)]
    assert [(e["agent"], e["role"], e["delta"]) for e in events if e["type"] == "text"] == [
        ("t1", "explorer", "found it"), ("t2", "editor", "changed it"), ("t1", "explorer", "still me"),
        ("", "orchestrator", "All good."),
    ]


def test_text_is_shown_once_whether_streamed_or_not(tmp_path):
    events = replay(
        tmp_path,
        ((), "messages", (AIMessageChunk(content="Hi", id="a"), {})),
        update(AIMessage(content="Hi", id="a")),
        update(AIMessage(content=" there", id="b")),
    )
    assert [e["delta"] for e in events if e["type"] == "text"] == ["Hi", " there"]


def test_summarizing_old_turns_is_not_part_of_the_answer(tmp_path):
    events = replay(
        tmp_path,
        ((), "messages", (AIMessageChunk(content="a summary", id="s"), {"lc_source": "summarization"})),
        update(AIMessage(content="old answer", id="o"), node="SummarizationMiddleware.before_model"),
        ((), "updates", {"quiet": None}),
        update(AIMessage(content="new", id="n")),
    )
    assert [e["delta"] for e in events if e["type"] == "text"] == ["new"]


def test_tool_results_are_previews(tmp_path):
    def result(content, ident, **extra):
        return update(ToolMessage(content=content, tool_call_id=ident, name="grep", **extra), node="tools")

    events = replay(
        tmp_path, result("x" * 50_000, "long"), result("fine", "ok"), result("boom", "bad", status="error"),
        result("Error: no such file", "said"),
        result([{"type": "text", "text": "a picture"}, {"type": "image", "base64": "A" * 4096, "mime_type": "image/png"}], "img"),
        update(AIMessage(content="k", id="k")),
    )
    seen = {e["id"]: e for e in events if e["type"] == "tool_result"}
    assert seen["long"]["truncated"] and 0 < len(seen["long"]["text"]) < 50_000
    assert not seen["ok"]["truncated"]
    assert [seen[i]["error"] for i in ("ok", "bad", "said")] == [False, True, True]
    assert "a picture" in seen["img"]["text"] and "AAAA" not in seen["img"]["text"]


def test_tool_cards_say_what_the_call_is_about(tmp_path):
    (tmp_path / "f.py").write_text("a = 1\n")
    todos = [{"content": "x", "status": "pending"}]
    events = replay(tmp_path, update(AIMessage(content="", id="a", tool_calls=[
        call("execute", "1", command="ls -la\necho two"),
        call("edit_file", "2", file_path="/f.py", old_string="a = 1", new_string="a = 2"),
        call("write_todos", "3", todos=todos),
        call("consult", "4", question="which db?"),
        call("grep", "5", pattern="p" * 5000),
    ])), update(AIMessage(content="k", id="k")))
    cards = {e["id"]: e for e in events if e["type"] == "tool"}
    assert cards["1"]["brief"] == "ls -la" and cards["1"]["args"]["command"].endswith("echo two")
    assert {"-a = 1", "+a = 2"} <= set(cards["2"]["diff"])
    assert cards["2"]["stat"] == [1, 1]
    assert cards["3"]["todos"] == todos
    assert (cards["4"]["role"], cards["4"]["prompt"], cards["4"]["model"]) == ("advisor", "which db?", MODEL)
    assert len(cards["5"]["args"]["pattern"]) == 2000


def test_a_write_that_needs_no_approval_still_shows_its_diff(tmp_path):
    written = threading.Event()
    session, events = silent(tmp_path, kind="code", mode="yolo")

    class Agent:
        def stream(self, *a, **k):
            yield update(AIMessage(content="writing", id="a"))
            yield update(AIMessage(content="", id="b", tool_calls=[WRITE]))
            (tmp_path / "a.txt").write_text("hi\n")  # the tool node, one step later
            written.set()
            yield update(AIMessage(content="done", id="c"))

    def slow_page(event):
        if event["type"] == "text":
            written.wait(2)
        events.append(event)

    session.emit = slow_page
    session.bundle = fake_bundle(Agent())
    session.turn("go")
    assert "+hi" in next(e for e in events if e["type"] == "tool")["diff"]


def test_an_empty_answer_is_a_failure_not_a_success(tmp_path):
    events = replay(tmp_path)
    assert events[-1]["status"] == "failed"
    assert any("empty response" in e["text"] for e in events if e["type"] == "notice")


# ------------------------------------------------------------ the plain chat


def test_a_chat_is_told_the_date_and_its_tools(start):
    import datetime

    e = start()
    e.turn("hi")
    system = message_text(BRAIN.asked[-1][0])
    assert datetime.date.today().isoformat() in system and "web_search" in system


def test_a_local_only_chat_is_not_told_about_the_web(tmp_path, monkeypatch):
    from loom.core import orchestrator
    from loom.desktop.chat import build_chat

    monkeypatch.setattr(orchestrator, "_require_local", lambda *a, **k: None)
    settings = st.load_settings(tmp_path)
    settings.models.subagents = {"general-purpose": "ollama/qwen3:4b"}
    bundle = build_chat(settings, None, local_only=True)
    assert bundle.model_string == "ollama/qwen3:4b" and bundle.persistent is False
    bundle.agent.invoke({"messages": [("user", "hi")]})
    assert "web_" not in message_text(BRAIN.asked[-1][0])


def test_a_long_chat_is_summarized_before_the_window_is_full(start, home):
    write_settings(home, context_windows={MODEL: 4000})
    BRAIN.reply = lambda m: "THE SUMMARY" if len(m) == 1 else "ok"
    e = start()
    for n in range(8):
        assert e.turn(f"message {n} " + "word " * 400)["status"] == "complete"
    sent = " ".join(message_text(m) for m in BRAIN.asked[-1])
    assert "THE SUMMARY" in sent and "message 0 " not in sent and "message 7 " in sent
    assert "THE SUMMARY" not in e.said()


# ------------------------------------------------------------ the process


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """``engine.main`` over real file descriptors, put back afterwards."""
    from loom.core import mcp, telemetry

    monkeypatch.setattr(telemetry, "activate", lambda *a, **k: None)
    monkeypatch.setattr(mcp, "shutdown_mcp", lambda: None)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.chdir(tmp_path)
    saved = os.dup(0), os.dup(1)

    def go(root, options, *lines):
        source, wire = tmp_path / "in", tmp_path / "out"
        source.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        with source.open("rb") as stdin, wire.open("wb") as stdout:
            os.dup2(stdin.fileno(), 0)
            os.dup2(stdout.fileno(), 1)
            try:
                code = engine.main(str(root), options)
            finally:
                os.dup2(saved[0], 0)
                os.dup2(saved[1], 1)
        return code, [json.loads(line) for line in wire.read_text(encoding="utf-8").splitlines()]

    yield go
    for fd in saved:
        os.close(fd)


def test_the_process_says_it_is_ready_runs_its_commands_and_leaves(run_main, tmp_path, monkeypatch):
    def chatty_undo(cwd):
        print("a library that prints")
        os.write(1, b"a child that writes\n")
        return ["fünf 🎉.txt"]

    monkeypatch.setattr("loom.core.undo.undo_last", chatty_undo)
    root = tmp_path / "made" / "on demand"
    code, events = run_main(root, '{"kind": "chat", "thread_id": "loom-t"}', '{"op": "undo"}', '{"op": "quit"}')
    assert code == 0 and root.is_dir()
    assert events == [{"type": "ready", "thread_id": "loom-t"}, {"type": "undone", "files": ["fünf 🎉.txt"]}]


def test_an_emoji_cut_in_half_does_not_lose_the_event(run_main, tmp_path, monkeypatch):
    monkeypatch.setattr("loom.core.undo.undo_last", lambda cwd: ["half \ud83d"])
    _, events = run_main(tmp_path / "p", '{"kind": "chat"}', '{"op": "undo"}')
    assert [e["type"] for e in events] == ["ready", "undone"]


@pytest.mark.parametrize("options", ["{", "[]", '{"mode": "root"}'])
def test_a_process_that_cannot_start_says_why(run_main, tmp_path, options):
    code, events = run_main(tmp_path / "p", options)
    assert code == 1
    assert [e["type"] for e in events] == ["error"] and events[0]["text"]


def test_a_long_diff_is_cut_but_counted_whole():
    diff = ["--- a/x", "+++ b/x", "@@ -0,0 +1,900 @@", *["+line"] * 900]
    shown = engine._shown(diff)
    assert len(shown) == engine._DIFF_LINES + 1 and shown[-1] == "… 503 more lines"
    assert engine._shown(diff[:5]) == diff[:5]
