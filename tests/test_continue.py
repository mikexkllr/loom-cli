"""`loom -c` / `loom -r`: pick up a past session from the command line."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("typer")

from typer.testing import CliRunner

import loom.cli.main as main_mod
from loom.cli.main import app
from loom.core import sessions

runner = CliRunner()


def _index(root, *rows):
    d = root / ".loom"
    d.mkdir(exist_ok=True)
    (d / "sessions.json").write_text(json.dumps([
        {"thread_id": t, "title": t, "created": u, "updated": u, "turns": 1} for t, u in rows
    ]))


def test_find_picks_latest_by_number_or_by_id(tmp_path):
    assert sessions.find(tmp_path) is None
    # Index order is creation order; a resumed old thread is updated later.
    _index(tmp_path, ("old", "2026-12-21T10:00:00"), ("new", "2026-12-21T09:00:00"))
    assert sessions.find(tmp_path) == "old"
    assert sessions.find(tmp_path, "1") == "new"  # /resume's numbering
    assert sessions.find(tmp_path, "2") == "old"
    assert sessions.find(tmp_path, "3") is None
    assert sessions.find(tmp_path, "new") == "new"
    assert sessions.find(tmp_path, "nope") is None


@pytest.fixture
def ran(monkeypatch):
    seen = {}
    monkeypatch.setattr(main_mod, "_run_task", lambda *a, **kw: seen.update(kw, prompt=a[1]))
    monkeypatch.setattr(main_mod, "_maybe_offer_update", lambda: None)
    return seen


def test_continue_hands_the_latest_thread_to_the_task(tmp_path, ran):
    _index(tmp_path, ("loom-a", "2026-12-21T10:00:00"), ("loom-b", "2026-12-21T11:00:00"))
    result = runner.invoke(app, ["-c", "and now the docs", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert ran["resume"] == "loom-b" and ran["prompt"] == "and now the docs"


def test_resume_takes_a_thread_id(tmp_path, ran):
    _index(tmp_path, ("loom-a", "2026-12-21T10:00:00"), ("loom-b", "2026-12-21T11:00:00"))
    result = runner.invoke(app, ["--resume", "loom-a", "go on", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert ran["resume"] == "loom-a"


def test_no_flag_means_a_fresh_session(tmp_path, ran):
    _index(tmp_path, ("loom-a", "2026-12-21T10:00:00"))
    runner.invoke(app, ["fresh", "--root", str(tmp_path)])
    assert ran["resume"] is None


def test_continuing_nothing_is_an_error_not_a_fresh_start(tmp_path, ran):
    result = runner.invoke(app, ["-c", "go on", "--root", str(tmp_path)])
    assert result.exit_code == 2 and "no past session" in result.output
    _index(tmp_path, ("loom-a", "2026-12-21T10:00:00"))
    result = runner.invoke(app, ["-r", "loom-zzz", "go on", "--root", str(tmp_path)])
    assert result.exit_code == 2 and "loom-zzz" in result.output
    result = runner.invoke(app, ["-c", "-r", "loom-a", "go on", "--root", str(tmp_path)])
    assert result.exit_code == 2
    assert ran == {}


def test_a_resumed_session_skips_the_memory_preamble():
    from loom.ui.repl import Session

    s = Session.__new__(Session)
    s.thread_id, s._memory_sent = "fresh", False
    s.resume("loom-a")
    assert s.thread_id == "loom-a" and s._memory_sent is True
