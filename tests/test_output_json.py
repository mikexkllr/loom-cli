"""`--output-format json`: one JSON object on stdout, the transcript on stderr."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("typer")

import typer
from typer.testing import CliRunner

import loom.cli.main as main_mod
from loom.cli.main import app, task_result
from loom.core.config import LoomConfig
from loom.core.usage import Actor, ModelUsage, UsageTracker

runner = CliRunner()


def _session(answer="done"):
    tracker = UsageTracker(LoomConfig(orchestrator="claude-sonnet-5"))
    tracker.session.actors[Actor("orchestrator", "claude-sonnet-5", False)] = ModelUsage(1000, 200, calls=2)
    tracker.session.actors[Actor("explorer", "qwen3:4b", True)] = ModelUsage(5000, 300, calls=3)
    return SimpleNamespace(thread_id="loom-x", tracker=tracker, last_answer=answer)


@pytest.fixture
def fake_run(monkeypatch):
    calls = {}

    def run(settings, prompt, *, _holder=None, **kw):
        print("⏺ rendered transcript")  # what a real run prints to the console
        _holder["session"] = _session()
        calls.update(kw, prompt=prompt)

    monkeypatch.setattr(main_mod, "_run_task", run)
    monkeypatch.setattr(main_mod, "_maybe_offer_update", lambda: (_ for _ in ()).throw(AssertionError("no update prompt in json mode")))
    return calls


def test_stdout_is_exactly_one_json_object(tmp_path, fake_run):
    result = runner.invoke(app, ["--output-format", "json", "fix it", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "rendered transcript" in result.stderr and "rendered transcript" not in result.stdout
    data = json.loads(result.stdout)
    assert data["result"] == "done" and data["thread_id"] == "loom-x" and data["is_error"] is False
    assert data["usage"]["local"] == {"input_tokens": 5000, "output_tokens": 300}
    assert data["usage"]["by_role"]["explorer"]["local"] is True
    assert data["cost_usd"] > 0 and data["usage"]["by_role"]["orchestrator"]["cost_usd"] == data["cost_usd"]
    assert data["saved_usd"] > 0 and 0 < data["local_share"] < 1


def test_a_failed_run_still_prints_its_json_and_keeps_the_exit_code(tmp_path, monkeypatch):
    def failing(settings, prompt, *, _holder=None, **kw):
        _holder["session"] = _session(answer=None)
        raise typer.Exit(1)

    monkeypatch.setattr(main_mod, "_run_task", failing)
    monkeypatch.setattr(main_mod, "_maybe_offer_update", lambda: None)
    result = runner.invoke(app, ["--output-format", "json", "fix it", "--root", str(tmp_path)])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["is_error"] is True and data["exit_code"] == 1 and data["result"] is None


def test_json_needs_a_task_and_a_known_format(tmp_path):
    assert runner.invoke(app, ["--output-format", "json", "--root", str(tmp_path)]).exit_code == 2
    assert runner.invoke(app, ["--output-format", "yaml", "x", "--root", str(tmp_path)]).exit_code == 2


def test_a_run_that_never_built_a_session_still_answers():
    data = task_result(None, None, code=1, seconds=0.2)
    assert data == {"type": "result", "is_error": True, "exit_code": 1, "result": None, "duration_s": 0.2, "thread_id": None}
