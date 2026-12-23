"""Things a user does while the fleet is still being built behind the prompt:
change a mode or a model, resume another session, or just type faster than it."""

import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessage

from loom.core import prewarm
from loom.core import settings as st
from loom.ui import slash
from loom.ui.repl import Session

LOCAL, CLOUD = "splash/x/y:Q4", "claude-sonnet-5"


class _Agent:
    """Records each run. ``warm_gate`` holds a read-ahead open until it is set."""

    def __init__(self, warm_gate=None):
        self.warmed, self.turns = [], []
        self.warming = threading.Event()
        self.warm_gate = warm_gate

    def stream(self, inputs, config=None, **kwargs):
        text = inputs["messages"][0][1]
        thread = config["configurable"]["thread_id"]
        stop = next((cb for cb in config["callbacks"] if isinstance(cb, prewarm._StopAtFirstToken)), None)
        if stop is not None:
            self.warmed.append((thread, text))
            self.warming.set()
            if self.warm_gate:
                assert self.warm_gate.wait(5)
            stop.on_llm_new_token("Hi")
        self.turns.append((thread, text))
        yield ("updates", {"model": {"messages": [AIMessage(content="answer")]}})


@pytest.fixture
def make(tmp_path, monkeypatch):
    """A session whose builds are recorded with the modes they were made for;
    a build on the prewarm thread waits for ``gate``."""
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    project = tmp_path / "project"
    project.mkdir()
    gates = []

    def _make(model=LOCAL, *, hold_build=False, warm_gate=None):
        s = Session(st.load_settings(project), cwd=str(project))
        s.builds, s.building, s.gate = [], threading.Event(), threading.Event()
        gates.append(s.gate)
        if not hold_build:
            s.gate.set()

        def build():
            made_for = SimpleNamespace(
                plan=s.plan, local_only=s.local_only, airgap=s.airgap, orchestrator=s.settings.models.orchestrator
            )
            s.building.set()
            if threading.current_thread() is not threading.main_thread():
                assert s.gate.wait(5)
            bundle = SimpleNamespace(
                agent=_Agent(warm_gate), persistent=True, model_string=model, active_config=s.settings.models,
                substitutions={}, fallbacks={}, made_for=made_for,
            )
            s.builds.append(bundle)
            return bundle

        monkeypatch.setattr(s, "_build_bundle", build)
        return s

    yield _make
    for gate in gates:
        gate.set()


@pytest.mark.parametrize(
    ("command", "attribute", "value"),
    [
        ("/plan", "plan", True),
        ("/local", "local_only", True),
        ("/airgap", "airgap", True),
        ("/model orchestrator claude-opus-4-8", "orchestrator", "claude-opus-4-8"),
    ],
)
def test_a_change_during_the_build_is_what_the_turn_runs_on(make, command, attribute, value):
    """A plan-mode turn on a fleet built with write tools, or an airgapped one
    whose orchestrator can read files, would break exactly what the mode promises."""
    s = make(hold_build=True)
    s.prewarm()
    assert s.building.wait(5)
    slash.dispatch(s, command)
    s.gate.set()
    assert s.run_turn("go") == "answer"
    assert getattr(s.bundle.made_for, attribute) == value
    stale = s.builds[0]
    assert stale is not s.bundle and stale.agent.warmed == stale.agent.turns == []


def test_a_change_during_the_read_ahead_drops_that_fleet_too(make):
    gate = threading.Event()
    s = make(warm_gate=gate)
    s.prewarm()
    s._warming.join(0)  # it is parked inside read_ahead
    while not s.builds:
        s._warming.join(0.01)
    assert s.builds[0].agent.warming.wait(5)
    s.set_mode("plan")
    gate.set()
    s.run_turn("plan it")
    assert s.bundle.made_for.plan is True and s.builds[0].agent.turns == []


def test_resuming_while_it_warms_runs_the_turn_on_the_resumed_thread(make):
    gate = threading.Event()
    s = make(warm_gate=gate)
    (s.cwd / "LOOM.md").write_text("house rules")
    s.prewarm()
    while not s.builds:
        s._warming.join(0.01)
    agent = s.builds[0].agent
    assert agent.warming.wait(5)
    s.resume("loom-old")
    gate.set()
    s.run_turn("and now the docs")
    ((thread, text),) = agent.turns
    assert thread == "loom-old" and "and now the docs" in text
    assert "house rules" not in text  # that thread already has it
    assert agent.warmed[0][0] not in ("loom-old", s.thread_id)


def test_a_session_resumed_before_warming_is_built_but_not_read_ahead(make):
    """Its prefix is a history the read-ahead cannot reproduce: reading the
    fresh-session one would only push the useful cache out."""
    s = make()
    s.resume("loom-old")
    s.prewarm()
    s.ensure_bundle()
    assert len(s.builds) == 1 and s.bundle.agent.warmed == []


def test_a_cloud_model_hears_nothing_until_the_user_asks(make):
    s = make(CLOUD)
    (s.cwd / "LOOM.md").write_text("confidential")
    s.prewarm()
    s._warming.join(5)
    assert s.bundle.agent.warmed == s.bundle.agent.turns == []
    s.run_turn("hi")
    assert len(s.bundle.agent.turns) == 1


def test_the_first_turn_waits_for_the_build_instead_of_doing_it_twice(make):
    s = make(hold_build=True)
    s.prewarm()
    s.prewarm()  # e.g. asked for again before it finished
    assert s.building.wait(5)
    threading.Timer(0.05, s.gate.set).start()
    assert s.run_turn("go") == "answer"
    assert len(s.builds) == 1


def test_a_build_that_only_failed_in_the_background_costs_nothing(make, monkeypatch, capsys):
    s = make()
    good = s._build_bundle

    def flaky():
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("server still starting")
        return good()

    monkeypatch.setattr(s, "_build_bundle", flaky)
    s.prewarm()
    assert s.run_turn("go") == "answer" and not s.last_turn_failed
    assert "still starting" not in capsys.readouterr().out


def test_a_read_ahead_that_fails_leaves_the_fleet_usable(make):
    deleted = []

    class _Down:
        def stream(self, *a, **k):
            raise ConnectionError("refused")
            yield

    saver = SimpleNamespace(delete_thread=deleted.append)
    assert prewarm.read_ahead(_Down(), "x", saver) is False
    assert len(deleted) == 1  # its scratch thread never shows up anywhere

    def locked(thread):
        raise OSError("database is locked")

    assert prewarm.read_ahead(_Down(), "x", SimpleNamespace(delete_thread=locked)) is False
