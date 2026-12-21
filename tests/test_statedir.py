"""Loom's runtime state never shows up in the project's `git status`."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from loom.core import sessions, undo
from loom.core.statedir import GITIGNORE, project_state_dir

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _status(repo) -> str:
    return subprocess.run(
        ["git", "status", "--porcelain", "-uall"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def test_a_session_leaves_the_tree_clean(repo):
    sessions.make_checkpointer(repo)
    sessions.record(repo, "thread-1", "fix the bug")
    undo.current_turn_id.set("t1")
    try:
        (repo / "a.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "a.py"], cwd=repo, check=True)
        undo.snapshot(repo, repo / "a.py")
    finally:
        undo.current_turn_id.set("")
    assert (repo / ".loom" / "sessions.db").exists()
    assert (repo / ".loom" / "undo").is_dir()
    assert _status(repo) == "A  a.py\n"


def test_files_meant_to_be_committed_stay_visible(repo):
    d = project_state_dir(repo)
    (d / "settings.json").write_text("{}")
    (d / "settings.local.json").write_text("{}")
    (d / "commands").mkdir()
    (d / "commands" / "review.md").write_text("review")
    out = _status(repo)
    assert "?? .loom/settings.json" in out
    assert "?? .loom/commands/review.md" in out
    assert "settings.local.json" not in out


def test_a_users_own_gitignore_is_left_alone(repo):
    d = repo / ".loom"
    d.mkdir()
    (d / ".gitignore").write_text("sessions.db\n")
    project_state_dir(repo)
    assert (d / ".gitignore").read_text() == "sessions.db\n"
    assert GITIGNORE.splitlines()[3] == "*"
