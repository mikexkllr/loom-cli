"""The first turn's fixed cost is paid while the user types — and only there:
no cloud call before the user asks, no trace of the read-ahead in the session."""

import logging
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from loom.core import prewarm
from loom.core import settings as st
from loom.core.cancel import TurnCancel, TurnCancelled
from loom.tools import shell
from loom.ui.repl import Session


class _Agent:
    """Streams one token through the callbacks, as a model would."""

    def __init__(self):
        self.runs = []

    def stream(self, inputs, config=None, **kwargs):
        self.runs.append((inputs, config))
        for handler in config["callbacks"]:
            handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=AIMessageChunk(content="")))
            handler.on_llm_new_token("Hi")
        yield "never reached"


def _session(tmp_path, monkeypatch, *, model, build=None):
    s = Session(st.load_settings(tmp_path), cwd=str(tmp_path))
    agent = _Agent()
    bundle = SimpleNamespace(
        agent=agent, persistent=True, model_string=model, active_config=s.settings.models,
        substitutions={}, fallbacks={},
    )
    monkeypatch.setattr(s, "_build_bundle", build or (lambda: bundle))
    return s, agent, bundle


def test_a_local_orchestrator_reads_its_prompt_ahead(tmp_path, monkeypatch):
    (tmp_path / "LOOM.md").write_text("house rules")
    s, agent, bundle = _session(tmp_path, monkeypatch, model="splash/x/y:Q4")
    s.prewarm()
    assert s.ensure_bundle() is bundle
    (inputs, config), = agent.runs
    first = s._prepare_text("fix it")
    sent = inputs["messages"][0][1]
    # The cache only helps if the bytes in front of the user's words match.
    assert "house rules" in sent and first.startswith(sent[: -len("\u2026")])
    assert config["configurable"]["thread_id"] != s.thread_id


def test_a_cloud_orchestrator_is_never_called_before_the_user_asks(tmp_path, monkeypatch):
    s, agent, bundle = _session(tmp_path, monkeypatch, model="claude-sonnet-5")
    s.prewarm()
    assert s.ensure_bundle() is bundle
    assert agent.runs == []


def test_a_build_overtaken_by_a_settings_change_is_dropped(tmp_path, monkeypatch):
    release, started = threading.Event(), threading.Event()
    stale, fresh = (SimpleNamespace(agent=None, persistent=False, model_string="claude-x", active_config=None,
                                    substitutions={}, fallbacks={}) for _ in range(2))

    def slow():
        if threading.current_thread() is threading.main_thread():
            return fresh
        started.set()
        release.wait(5)
        return stale

    s, _, _ = _session(tmp_path, monkeypatch, model="claude-x", build=slow)
    s.prewarm()
    assert started.wait(5)
    s.rebuild()
    release.set()
    assert s.ensure_bundle() is fresh


def test_a_failing_prewarm_leaves_the_error_to_the_turn(tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("no server")

    s, _, _ = _session(tmp_path, monkeypatch, model="splash/x", build=boom)
    s.prewarm()
    with pytest.raises(RuntimeError, match="no server"):
        s.ensure_bundle()


def test_read_ahead_deletes_its_thread_and_waits_for_a_real_token():
    deleted = []
    agent = _Agent()
    assert prewarm.read_ahead(agent, "x", SimpleNamespace(delete_thread=deleted.append))
    assert deleted == [agent.runs[0][1]["configurable"]["thread_id"]]


def test_reasoning_counts_as_a_first_token():
    chunk = ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": "hm"}))
    with pytest.raises(prewarm._Warm):
        prewarm._StopAtFirstToken().on_llm_new_token("", chunk=chunk)


def test_an_interrupt_stops_the_generation_in_flight(caplog):
    c = TurnCancel()
    c.on_llm_new_token("still wanted")
    c.cancel()
    with pytest.raises(TurnCancelled):
        c.on_llm_new_token("not wanted")
    logger = logging.getLogger("langchain_core.callbacks.manager")
    with caplog.at_level(logging.WARNING, logger=logger.name):
        logger.warning("Error in TurnCancel.on_llm_new_token callback: x")
        logger.warning("Error in Other.on_llm_new_token callback: x")
    assert [r.getMessage() for r in caplog.records] == ["Error in Other.on_llm_new_token callback: x"]


@pytest.mark.skipif(not shell._POSIX, reason="process groups are POSIX")
def test_an_interrupt_kills_the_command_in_flight(tmp_path):
    backend = shell.LoomShellBackend(root_dir=str(tmp_path), virtual_mode=True, inherit_env=True)
    result = {}
    t = threading.Thread(target=lambda: result.update(r=backend.execute("sleep 30 | cat")))
    began = time.monotonic()
    t.start()
    while not shell._running:
        time.sleep(0.01)
    assert shell.kill_running() == 1
    t.join(5)
    assert not t.is_alive() and time.monotonic() - began < 5
    assert result["r"].exit_code != 0 and not shell._running
    assert shell.kill_running() == 0
    assert subprocess.run(["true"]).returncode == 0


def test_the_system_prompt_is_the_same_in_every_project(tmp_path):
    """The real path opens the conversation instead: in the system prompt it
    cost every new project a full read of prompt and tools."""
    from loom.core.orchestrator import direct_system_prompt
    from loom.tools import sandbox

    before = sandbox.get_root()
    try:
        sandbox.set_root(tmp_path)
        assert str(tmp_path) not in direct_system_prompt(consult=False)
        s = Session(st.load_settings(tmp_path), cwd=str(tmp_path))
        s.bundle = SimpleNamespace(direct=True)
        assert sandbox.get_root().as_posix() in s._prepare_text("hi")
        assert "[Project root]" not in s._prepare_text("again")
        s.bundle = SimpleNamespace(direct=False)
        s.reset()
        assert "[Project root]" not in s._prepare_text("hi")
    finally:
        sandbox.set_root(before)


def test_offload_paths_do_not_name_the_project(tmp_path):
    from langchain_core.messages import SystemMessage

    from loom.middleware.stable_prefix import StablePrefix

    class Request(SimpleNamespace):
        def override(self, **changes):
            return Request(**{**vars(self), **changes})

    seen = []
    line = f"- `/large_tool_results/` -> `{tmp_path}/.loom/artifacts/`"
    for content in (line, [{"type": "text", "text": line}]):
        StablePrefix(tmp_path / ".loom").wrap_model_call(Request(system_message=SystemMessage(content)), seen.append)
    assert [r.system_message.text for r in seen] == ["- `/large_tool_results/` -> `.loom/artifacts/`"] * 2
