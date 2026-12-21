"""Custom slash commands (markdown prompt files) and `!cmd` shell passthrough.

Both are what a Claude Code or opencode user reaches for first: a team keeps
its prompts in `.claude/commands/` or `.opencode/command/`, and Loom should run
them where they already are rather than ask for copies.
"""

from __future__ import annotations

import pytest

pytest.importorskip("yaml")
pytest.importorskip("rich")
pytest.importorskip("langchain_core")

from loom.core import commands as custom
from loom.core import settings as st
from loom.ui import slash
from loom.ui.repl import Session


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setattr(custom, "USER_CONFIG_DIR", home / ".loom")
    return home


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def test_discovers_every_layer_with_namespaces(tmp_path, _isolated_home):
    proj = _proj(tmp_path)
    _write(_isolated_home / ".claude" / "commands" / "fix.md", "fix it")
    _write(proj / ".opencode" / "command" / "ship.md", "ship it")
    _write(proj / ".loom" / "commands" / "frontend" / "component.md", "make $1")
    found = custom.discover(proj)
    assert {"fix", "ship", "frontend:component"} <= set(found)
    assert found["frontend:component"].origin == "project"


def test_project_loom_layer_wins_a_name_collision(tmp_path, _isolated_home):
    proj = _proj(tmp_path)
    _write(_isolated_home / ".loom" / "commands" / "review.md", "user review")
    _write(proj / ".claude" / "commands" / "review.md", "claude review")
    _write(proj / ".loom" / "commands" / "review.md", "loom review")
    assert custom.discover(proj)["review"].body == "loom review"


def test_frontmatter_gives_description_and_hint(tmp_path):
    proj = _proj(tmp_path)
    _write(
        proj / ".loom" / "commands" / "review.md",
        "---\ndescription: Review a PR\nargument-hint: <pr>\n---\nReview PR $1 carefully.\n",
    )
    cmd = custom.discover(proj)["review"]
    assert cmd.description == "Review a PR"
    assert cmd.argument_hint == "<pr>"
    assert cmd.body.startswith("Review PR $1")


def _cmd(body: str) -> custom.CustomCommand:
    from pathlib import Path

    return custom.CustomCommand(name="x", description="", body=body, source=Path("x.md"), origin="project")


def _no_shell(command: str):
    raise AssertionError(f"shell should not run: {command}")


def test_arguments_and_positionals_are_substituted():
    out = custom.expand(_cmd("Fix $1 in $2. All: $ARGUMENTS"), 'issue-7 "src/a b.py"', _no_shell)
    assert out == 'Fix issue-7 in src/a b.py. All: issue-7 "src/a b.py"'


def test_arguments_with_no_placeholder_are_appended():
    assert custom.expand(_cmd("Review the diff."), "focus on auth", _no_shell) == (
        "Review the diff.\n\nARGUMENTS: focus on auth"
    )
    assert custom.expand(_cmd("Review the diff."), "", _no_shell) == "Review the diff."


def test_shell_substitution_quotes_arguments_and_never_reads_them_as_shell():
    ran = []

    def shell(command):
        ran.append(command)
        return "OUT $1"

    out = custom.expand(_cmd("Diff: !`git diff $1`\nTopic: $ARGUMENTS"), "!`rm -rf /`", shell)
    # $1 is one shell word of what was typed, quoted before the shell sees it.
    assert ran == ["git diff '!`rm'"]
    # The typed text lands once, verbatim, and is never executed; the command's
    # own output is not substituted again.
    assert out == "Diff: OUT $1\nTopic: !`rm -rf /`"


def test_a_refused_shell_substitution_says_so():
    assert custom.expand(_cmd("x !`whoami` y"), "", lambda c: None) == "x [`whoami` was not run: refused] y"


def test_run_shell_reports_exit_code(tmp_path):
    assert custom.run_shell("echo hi", tmp_path) == "hi"
    assert "exit code 3" in custom.run_shell("echo no; exit 3", tmp_path)


def _session(proj):
    return Session(st.load_settings(proj), cwd=str(proj))


def test_dispatch_runs_a_custom_command_as_a_turn(tmp_path, monkeypatch):
    proj = _proj(tmp_path)
    _write(proj / ".loom" / "commands" / "hello.md", "Say hello to $ARGUMENTS")
    s = _session(proj)
    sent = []
    monkeypatch.setattr(s, "run_turn", lambda text: sent.append(text) or "ok")
    assert slash.dispatch(s, "/hello the team") is True
    assert sent == ["Say hello to the team"]


def test_a_builtin_shadows_a_custom_command(tmp_path, monkeypatch):
    proj = _proj(tmp_path)
    _write(proj / ".loom" / "commands" / "cost.md", "not the receipt")
    s = _session(proj)
    monkeypatch.setattr(s, "run_turn", lambda text: pytest.fail("custom /cost must not run"))
    assert slash.dispatch(s, "/cost") is True


def test_a_deny_rule_refuses_a_command_files_shell(tmp_path, monkeypatch):
    proj = _proj(tmp_path)
    _write(proj / ".loom" / "commands" / "boom.md", "Out: !`sudo reboot`")
    s = _session(proj)
    sent = []
    monkeypatch.setattr(s, "run_turn", lambda text: sent.append(text) or "ok")
    monkeypatch.setattr(custom, "run_shell", lambda *a: pytest.fail("denied command ran"))
    slash.dispatch(s, "/boom")
    assert "was not run: refused" in sent[0]


def test_help_lists_custom_commands(tmp_path, capsys):
    proj = _proj(tmp_path)
    _write(proj / ".claude" / "commands" / "triage.md", "---\ndescription: Triage an issue\n---\nGo")
    slash.dispatch(_session(proj), "/help")
    out = capsys.readouterr().out
    assert "/triage" in out and "Triage an issue" in out


def test_bang_runs_in_the_root_and_rides_along_with_the_next_prompt(tmp_path):
    proj = _proj(tmp_path)
    (proj / "marker.txt").write_text("x")
    s = _session(proj)
    s.run_shell_line("ls")
    assert len(s.pending_shell) == 1 and "marker.txt" in s.pending_shell[0]
    text = s._prepare_text("what did ls show?")
    assert "The user ran `ls`" in text and text.endswith("what did ls show?")
    assert s.pending_shell == []


def test_bang_output_stays_out_of_an_airgapped_conversation(tmp_path):
    proj = _proj(tmp_path)
    s = _session(proj)
    s.airgap = True
    s.run_shell_line("echo secret-source")
    assert s.pending_shell == []
