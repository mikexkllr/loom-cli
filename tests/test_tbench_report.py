"""How the Terminal-Bench report grades a trial Harbor left without a reward."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "evals" / "tbench.py"


@pytest.fixture
def tbench(monkeypatch):
    spec = importlib.util.spec_from_file_location("tbench_under_test", _PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_tasks_meta", lambda: {"query-optimize": {"verifier_timeout": 1800.0}})
    return mod


def _result(exception: str, graded_for: int | None, rewards: dict | None = None) -> dict:
    verifier = None
    if graded_for is not None:
        start = datetime(2026, 12, 22, 7, 58, 54)
        verifier = {
            "started_at": start.isoformat(),
            "finished_at": (start + timedelta(seconds=graded_for)).isoformat(),
        }
    return {
        "task_name": "terminal-bench/query-optimize",
        "exception_info": {"exception_type": exception},
        "verifier": verifier,
        "verifier_result": {"rewards": rewards} if rewards is not None else None,
    }


def test_a_grader_that_runs_out_after_the_agent_did_is_a_fail(tbench):
    assert tbench._reward(_result("AgentTimeoutError", graded_for=1800)) == 0.0


def test_a_grader_that_stopped_early_leaves_the_trial_ungraded(tbench):
    # Short of its limit, the grader broke for some other reason: infra, not the agent.
    assert tbench._reward(_result("AgentTimeoutError", graded_for=300)) is None


def test_an_infra_error_with_no_grader_stays_ungraded(tbench):
    assert tbench._reward(_result("RuntimeError", graded_for=None)) is None
    assert tbench._reward(_result("AgentSetupTimeoutError", graded_for=None)) is None


def test_a_real_reward_is_kept(tbench):
    assert tbench._reward(_result("AgentTimeoutError", graded_for=600, rewards={"reward": 1.0})) == 1.0
