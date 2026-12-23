"""The REPL when things do not go to plan: Ctrl-C in the wrong moment, a prompt
walked away from, an error mid-conversation, a file that isn't UTF-8."""

import contextlib
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessage
from rich.prompt import Prompt

from loom.core import settings as st
from loom.ui import repl, slash
from loom.ui.repl import Session


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    project = tmp_path / "project"
    project.mkdir()
    return Session(st.load_settings(project), cwd=str(project))


class _Agent:
    """Plays one scripted step per model call: a string answers, an exception raises."""

    def __init__(self, stream=(), invoke=(), pending=False):
        self._stream, self._invoke, self.pending = list(stream), list(invoke), pending
        self.sent = []

    def _play(self, steps, inputs):
        self.sent.append(inputs)
        step = steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return AIMessage(content=step)

    def stream(self, inputs, config=None, **kw):
        yield ("updates", {"model": {"messages": [self._play(self._stream, inputs)]}})

    def invoke(self, inputs, config=None):
        return {"messages": [self._play(self._invoke, inputs)]}

    def get_state(self, config):
        if isinstance(self.pending, Exception):
            raise self.pending
        return SimpleNamespace(next=("model",) if self.pending else (), values={})


def _bundle(agent, *, persistent=True):
    return SimpleNamespace(agent=agent, persistent=persistent, fallbacks={}, substitutions={}, model_string="claude-sonnet-5")


def _text(inputs):
    return inputs["messages"][-1][1]


def _answers(monkeypatch, *answers):
    queue = list(answers)

    def ask(*a, **k):
        answer = queue.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(Prompt, "ask", staticmethod(ask))
    return queue


# ------------------------------------------------------------------ interrupts


def test_after_an_interrupt_the_same_session_answers_the_next_prompt(session, capsys):
    session.bundle = _bundle(_Agent(stream=[KeyboardInterrupt(), "here you go"]))
    assert session.run_turn("long task") is None
    assert session._interrupted and not session.last_turn_failed
    assert "/undo" in capsys.readouterr().out
    assert session.run_turn("shorter") == "here you go"
    assert not session._interrupted
    assert "turn complete" in capsys.readouterr().out


def test_ctrl_c_during_the_synchronous_retry_is_an_interrupted_turn(session, capsys):
    session.bundle = _bundle(_Agent(stream=[RuntimeError("502")], invoke=[KeyboardInterrupt()]))
    with contextlib.suppress(KeyboardInterrupt):
        session.run_turn("task")
    assert "turn complete" not in capsys.readouterr().out
    assert session._interrupted


def test_the_shell_line_survives_ctrl_c(session, monkeypatch, capsys):
    killed = []

    class _Proc:
        def __init__(self, *a, **k):
            self.stdout = self._lines()

        def _lines(self):
            yield "first line\n"
            raise KeyboardInterrupt

        def kill(self):
            killed.append(True)

        def wait(self):
            return -9

    monkeypatch.setattr(subprocess, "Popen", _Proc)
    session.run_shell_line("tail -f log")
    assert killed and "interrupted" in capsys.readouterr().out
    (note,) = session.pending_shell
    assert "exit code 130" in note and "first line" in note


# ------------------------------------------------------------------- approvals


@pytest.mark.parametrize("exc", [KeyboardInterrupt, EOFError])
def test_walking_away_from_an_approval_is_a_no(session, monkeypatch, exc):
    _answers(monkeypatch, exc())
    assert session._confirm("execute", {"command": "rm -rf build"}, "requires approval") is False
    assert session.session_allowed == set()


def test_walking_away_from_the_what_instead_question_is_still_a_no(session, monkeypatch):
    _answers(monkeypatch, "3", KeyboardInterrupt())
    assert session._confirm("execute", {"command": "x"}, "requires approval") == (False, "")


def test_no_question_is_asked_for_a_turn_that_was_interrupted(session, monkeypatch):
    from loom.core.cancel import TurnCancel

    _answers(monkeypatch)  # any prompt would pop from an empty list
    session._cancel = TurnCancel()
    session._cancel.cancel()
    assert session._confirm("execute", {"command": "x"}, "requires approval") is False


def test_dont_ask_again_covers_that_tool_only(session, monkeypatch):
    left = _answers(monkeypatch, "2", "1")
    session._confirm("write_file", {"path": "a.txt", "content": "x"}, "requires approval")
    assert session._confirm("write_file", {"path": "b.txt", "content": "x"}, "requires approval") is True
    assert left == ["1"]
    session._confirm("execute", {"command": "x"}, "requires approval")
    assert left == []  # the shell was asked about separately


def test_a_parallel_call_waiting_its_turn_honours_dont_ask_again(session, monkeypatch):
    """Two edits asked at once: answering "don't ask again" to the first must
    not be followed by the same question for the second."""
    asked, release = threading.Event(), threading.Event()
    count = []

    def ask(*a, **k):
        count.append(1)
        asked.set()
        assert release.wait(5)
        return "2"

    monkeypatch.setattr(Prompt, "ask", staticmethod(ask))
    results = []
    call = lambda i: results.append(session._confirm("edit_file", {"path": f"{i}.py"}, "requires approval"))  # noqa: E731
    first = threading.Thread(target=call, args=(1,))
    first.start()
    assert asked.wait(5)
    second = threading.Thread(target=call, args=(2,))
    second.start()
    time.sleep(0.05)
    release.set()
    first.join(5)
    second.join(5)
    assert results == [True, True] and len(count) == 1


@pytest.mark.parametrize(
    ("answer", "mode", "ran"),
    [("1", "accept-edits", True), ("2", "default", True), ("3", "plan", False), (EOFError(), "plan", False)],
)
def test_a_plan_is_only_executed_when_approved(session, monkeypatch, answer, mode, ran):
    session.set_mode("plan")
    turns = []
    monkeypatch.setattr(session, "run_turn", turns.append)
    _answers(monkeypatch, answer)
    session.offer_plan_execution()
    assert session.mode == mode
    assert bool(turns) is ran


# --------------------------------------------------------- errors and what next


def test_a_recovered_turn_leaves_one_copy_of_the_conversation(session):
    """Without a checkpointer the whole transcript is re-sent every turn, so a
    duplicate left by the retry would be paid for in every later one."""
    agent = _Agent(stream=[RuntimeError("502"), "second"], invoke=["first"])
    session.bundle = _bundle(agent, persistent=False)
    assert session.run_turn("one") == "first" and not session.last_turn_failed
    assert session.run_turn("two") == "second"
    roles = [role for role, _ in agent.sent[-1]["messages"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.parametrize("pending", [False, OSError("database is locked")], ids=["nothing-pending", "unreadable"])
def test_without_a_checkpoint_to_resume_the_prompt_is_sent_again(session, pending):
    agent = _Agent(stream=[RuntimeError("502")], invoke=["done"], pending=pending)
    session.bundle = _bundle(agent)
    assert session.run_turn("fix it") == "done"
    assert "fix it" in _text(agent.sent[1])


def test_a_failed_turn_does_not_become_the_answer(session):
    session.bundle = _bundle(_Agent(stream=["good", RuntimeError("502")], invoke=[RuntimeError("503")]))
    session.run_turn("one")
    assert session.run_turn("two") is None
    assert session.last_turn_failed and session.last_answer == "good"


def test_a_loop_stops_when_the_fleet_cannot_be_built(session, monkeypatch):
    builds = []

    def broken():
        builds.append(1)
        raise RuntimeError("no local backend")

    monkeypatch.setattr(session, "_build_bundle", broken)
    session.run_loop("fix it", max_iters=4)
    assert len(builds) == 1


def test_a_loop_stops_at_the_first_failed_turn(session, capsys):
    agent = _Agent(stream=[RuntimeError("502")], invoke=[RuntimeError("503")])
    session.bundle = _bundle(agent)
    session.run_loop("fix it", max_iters=5)
    assert len(agent.sent) == 2  # the turn and its one retry
    assert "loop stopped (the turn failed)" in capsys.readouterr().out


# ----------------------------------------------------- what the first turn sends


def test_mentioned_files_ride_along_and_everything_else_is_left_alone(session):
    (session.cwd / "src").mkdir()
    (session.cwd / "src" / "api.py").write_text("def handler(): ...")
    (session.cwd.parent / "secret.txt").write_text("TOPSECRET")
    agent = _Agent(stream=["ok"])
    session.bundle = _bundle(agent)
    session.run_turn("look at @src/api.py, not @src or @missing.py or @../secret.txt. Ask me@example.com.")
    sent = _text(agent.sent[0])
    assert sent.count("[Attached file:") == 1 and "def handler" in sent
    assert "TOPSECRET" not in sent


def test_a_shell_line_is_sent_once_with_the_next_prompt(session):
    session.run_shell_line("echo from-the-shell; exit 3")
    agent = _Agent(stream=["a", "b"])
    session.bundle = _bundle(agent)
    session.run_turn("why?")
    session.run_turn("and now?")
    assert "from-the-shell" in _text(agent.sent[0]) and "exit code 3" in _text(agent.sent[0])
    assert "from-the-shell" not in _text(agent.sent[1])


def test_a_flood_of_shell_output_keeps_its_end(session):
    session.run_shell_line("i=0; while [ $i -lt 3000 ]; do echo line-$i-padding; i=$((i+1)); done")
    (note,) = session.pending_shell
    assert len(note) < 21_000 and "first part cut" in note
    assert "line-2999-" in note and "line-0-" not in note


def test_an_empty_shell_line_runs_nothing(session, capsys):
    session.run_shell_line("")
    assert session.pending_shell == [] and "!git status" in capsys.readouterr().out


def test_a_memory_file_that_is_not_utf8_does_not_block_every_turn(session):
    (session.cwd / "LOOM.md").write_bytes("Für Löschungen fragen".encode("latin-1"))
    session.bundle = _bundle(_Agent(stream=["ok"]))
    assert session.run_turn("hi") == "ok"


_LEAK = (
    "Session.{} leaves pending_context set, so the summary /compact made of the previous conversation is prepended "
    "to the first message of the new one"
)


def test_clear_after_compact_forgets_the_summary(session):
    session.pending_context = "SUMMARY OF THE OLD TALK"  # what /compact leaves for the next message
    slash.dispatch(session, "/clear")
    assert "SUMMARY OF THE OLD TALK" not in session._prepare_text("something new")


def test_resume_after_compact_does_not_carry_the_summary_over(session):
    session.pending_context = "SUMMARY OF THE OLD TALK"
    session.resume("loom-another")
    assert "SUMMARY OF THE OLD TALK" not in session._prepare_text("go on")


# --------------------------------------------------------------- the main loop


@pytest.fixture
def typed(monkeypatch, tmp_path):
    """Run the REPL over scripted input lines; returns (turns, output)."""
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    for name in ("_opening", "_maybe_run_onboarding", "_activate_telemetry", "_maybe_note_splash_update"):
        monkeypatch.setattr(repl, name, lambda session: None)
    monkeypatch.setattr(repl, "_make_prompt_session", lambda session: None)
    monkeypatch.setattr(Session, "prewarm", lambda self: None)

    def go(*lines, turn=None, **kw):
        queue, turns = list(lines), []

        def read(prompt_session, session):
            line = queue.pop(0) if queue else EOFError()
            if isinstance(line, BaseException):
                raise line
            return line

        def run_turn(self, text):
            turns.append((self.thread_id, text))
            return turn(self, text) if turn else "ok"

        monkeypatch.setattr(repl, "_read_line", read)
        monkeypatch.setattr(Session, "run_turn", run_turn)
        repl.run(st.load_settings(tmp_path), cwd=str(tmp_path), **kw)
        assert not queue, f"the session ended before {queue}"
        return turns

    return go


def test_no_single_failure_ends_the_session(typed, monkeypatch, capsys):
    """The transcript is the most valuable thing in the room when something
    breaks: a crash in a turn, a slash command or a `!` line is reported and
    the next prompt still comes."""

    def turn(session, text):
        if text == "boom":
            raise RuntimeError("bug [/in] a turn")
        if text == "stop":
            raise KeyboardInterrupt
        return "ok"

    def crash(session, args):
        raise ValueError("bug in a command")

    monkeypatch.setitem(slash._REGISTRY, "cost", ("", crash))
    monkeypatch.setattr(Session, "run_shell_line", lambda self, c: (_ for _ in ()).throw(OSError("bug in !")))
    turns = typed("boom", "stop", "/cost", "!ls", "", "   ", None, "still here", turn=turn)
    assert [t for _, t in turns] == ["boom", "stop", "still here"]
    out = capsys.readouterr().out
    for piece in ("turn failed: RuntimeError: bug [/in] a turn", "/cost failed: ValueError", "! failed: OSError", "interrupted", "bye"):
        assert piece in out


def test_exit_and_ctrl_c_at_the_prompt_both_end_it(typed):
    assert typed("hi", "/exit") != []
    assert typed(KeyboardInterrupt()) == []


def test_a_resumed_session_starts_on_its_thread(typed, capsys):
    ((thread, _),) = typed("go on", resume="loom-old")
    assert thread == "loom-old" and "resumed" in capsys.readouterr().out


def test_a_finished_plan_is_offered_and_an_interrupted_one_is_not(typed, monkeypatch):
    offers = []
    monkeypatch.setattr(Session, "offer_plan_execution", lambda self: offers.append(1))

    def turn(session, text):
        session._interrupted = text == "stopped"
        return None if text == "failed" else "the plan"

    typed("stopped", "failed", turn=turn, plan=True)
    assert offers == []
    typed("planned", turn=turn, plan=True)
    assert offers == [1]
    typed("not planning", turn=turn)
    assert offers == [1]
