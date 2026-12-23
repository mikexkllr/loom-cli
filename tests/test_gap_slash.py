"""Slash commands that change something, or say why they did not."""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from loom.core import ollama, playwright_setup, splash, splash_setup
from loom.core import sessions as sessions_mod
from loom.core import settings as st
from loom.core.usage import Actor, ModelUsage
from loom.ui import onboarding, slash
from loom.ui.repl import Session
from loom.ui.slash import parse_loop_args


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    project = tmp_path / "project"
    project.mkdir()
    return Session(st.load_settings(project), cwd=str(project))


@pytest.fixture
def run(session, capsys):
    def go(line, *, keeps_going=True):
        capsys.readouterr()
        assert slash.dispatch(session, line) is keeps_going
        return " ".join(capsys.readouterr().out.split())

    return go


def _saved(tmp_path):
    path = tmp_path / "user-settings.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _built(session):
    session.bundle = SimpleNamespace(persistent=False, fallbacks={}, substitutions={})


# --------------------------------------------------------------------- general


def test_help_names_every_command_and_exit_is_the_only_way_out(run):
    out = run("/help")
    assert [name for name in slash._REGISTRY if f"/{name}" not in out] == []
    for alias in ("/exit", "/quit", "/q"):
        run(alias, keeps_going=False)
    run("/")  # a bare slash is a typo, not an exit


def test_a_typo_is_told_the_nearest_command(run):
    assert "/compact" in run("/compcat")
    assert "[/nonsense]" in run("/[/nonsense]")  # not a markup crash


@pytest.mark.parametrize(
    ("line", "mode"),
    [("/yolo", "yolo"), ("/mode edits", "accept-edits"), ("/mode normal", "default"), ("/plan", "plan"), ("/plan off", "default")],
)
def test_modes_are_exclusive(session, run, line, mode):
    session.set_mode("yolo" if mode != "yolo" else "plan")
    run(line)
    assert session.mode == mode
    assert [session.plan, session.yolo, session.accept_edits].count(True) == (mode != "default")


def test_yolo_twice_is_back_to_asking(session, run):
    run("/yolo")
    run("/yolo")
    assert session.approval_mode == "default"


# ------------------------------------------------------------------------ loop


@pytest.mark.parametrize(
    ("typed", "until"),
    [('"pytest -q"', "pytest -q"), ("'npm test'", "npm test"), ("make check", "make check"), ('""', None)],
)
def test_loop_until_drops_the_quotes_around_the_command(typed, until):
    assert parse_loop_args(f"fix it --until {typed}") == (10, "fix it", until)


@pytest.mark.parametrize("typed", ["\"grep -q 'done' log.txt || test 'a' = 'a'\"", "test 'a' = 'a'"])
def test_loop_until_keeps_the_commands_own_quotes(typed):
    _, _, until = parse_loop_args(f"fix it --until {typed}")
    assert subprocess.run(until, shell=True, capture_output=True).returncode == 0


def test_loop_without_a_task_explains_itself_and_with_only_a_check_makes_one(session, run, monkeypatch):
    loops = []
    monkeypatch.setattr(session, "run_loop", lambda prompt, **kw: loops.append((prompt, kw)))
    assert "usage" in run("/loop") and "usage" in run("/loop 5")
    assert loops == []
    run('/loop 3 --until "true"')
    assert loops == [("Make the check command `true` pass.", {"max_iters": 3, "until": "true"})]


# ------------------------------------------------- models, and what isn't there


@pytest.fixture
def daemon(monkeypatch):
    state = SimpleNamespace(running=True, models=["qwen3:4b"], pull_code=0, pulled=[])
    monkeypatch.setattr(ollama, "status", lambda cfg: ollama.OllamaStatus(True, state.running, state.models, "http://o"))
    monkeypatch.setattr(ollama, "pull", lambda tag, *a: state.pulled.append(tag) or state.pull_code)
    return state


@pytest.mark.parametrize(
    ("running", "yes", "code", "pulled", "says"),
    [
        (True, True, 0, ["new:1b"], "ready"),
        (True, True, 1, ["new:1b"], "pull failed"),
        (True, False, 0, [], "skipped"),
        (False, True, 0, [], "until then this role runs on"),
    ],
)
def test_assigning_a_model_that_is_not_pulled(run, monkeypatch, daemon, tmp_path, running, yes, code, pulled, says):
    """Whatever the answer, the user is told when the role will be billed."""
    daemon.running, daemon.pull_code = running, code
    monkeypatch.setattr(slash.render, "confirm", lambda *a, **k: yes)
    out = run("/model explorer ollama/new:1b")
    assert daemon.pulled == pulled and says in out
    assert says == "ready" or "(billed)" in out
    assert _saved(tmp_path)["models"]["subagents"]["explorer"] == "ollama/new:1b"


def test_picking_a_model_by_number_name_or_not_at_all(session, run, monkeypatch, daemon, tmp_path):
    monkeypatch.setattr(slash, "_model_candidates", lambda s: [("ollama/qwen3:4b", "local"), ("claude-opus-4-8", "cloud")])
    answers = ["", "2", "ollama/qwen3:4b", "99"]
    monkeypatch.setattr(slash.render, "ask", lambda *a, **k: answers.pop(0))
    assert "cancelled" in run("/model advisor") and _saved(tmp_path) == {}
    run("/model advisor")
    assert session.settings.models.advisor == "claude-opus-4-8"
    run("/model advisor")
    assert session.settings.models.advisor == "ollama/qwen3:4b"


def test_a_model_the_project_overrides_is_not_reported_as_set(session, run, daemon):
    project = session.cwd / ".loom" / "settings.json"
    project.parent.mkdir(exist_ok=True)
    project.write_text(json.dumps({"models": {"advisor": "claude-haiku-4-5"}}))
    out = run("/model advisor claude-opus-4-8")
    assert "is still claude-haiku-4-5" in out and "→ claude-opus-4-8" not in out


def test_a_change_of_model_drops_the_built_fleet(session, run, daemon):
    _built(session)
    run("/model advisor claude-opus-4-8")
    assert session.bundle is None


def test_effort_refuses_nonsense_and_can_go_back_to_the_default(session, run):
    before = session.settings.models.effort
    assert "unknown effort" in run("/effort [/x]") and session.settings.models.effort == before
    _built(session)
    run("/effort high")
    assert session.settings.models.effort == "high" and session.bundle is None
    run("/effort default")
    assert not session.settings.models.effort


def test_ollama_down_and_remove(session, run, monkeypatch, daemon):
    daemon.running = False
    assert "/ollama install" in run("/ollama")
    monkeypatch.setattr(ollama, "remove", lambda tag, endpoint: (tag == "a:1", f"tried {tag}"))
    _built(session)
    assert "tried b:1" in run("/ollama rm b:1") and session.bundle is not None
    assert "tried a:1" in run("/ollama rm a:1") and session.bundle is None


# ---------------------------------------------------------------------- splash


@pytest.fixture
def mac(monkeypatch):
    state = SimpleNamespace(installed=True, running=False, models=[], ready=True, served=[])
    monkeypatch.setattr(
        splash, "status", lambda cfg: splash.SplashStatus(state.installed, state.running, state.models, "http://s")
    )
    monkeypatch.setattr(splash, "serve", lambda model, endpoint: state.served.append(model) or state.ready)
    return state


def test_splash_serve_starts_the_named_or_configured_model(session, run, mac):
    session.settings.models.orchestrator = "claude-sonnet-5"
    assert "usage" in run("/splash serve") and mac.served == []
    _built(session)
    assert "Splash ready" in run("/splash serve a/b:Q4") and session.bundle is None
    session.settings.models.orchestrator = "splash/c/d:Q4"
    mac.ready = False
    out = run("/splash serve")
    assert mac.served == ["a/b:Q4", "c/d:Q4"] and "not ready yet" in out and "splash-serve.log" in out


def test_splash_serve_without_splash_starts_nothing_when_install_is_declined(run, mac, monkeypatch):
    mac.installed = False
    monkeypatch.setattr(onboarding, "ensure_splash", lambda console: False)
    run("/splash serve a/b")
    assert mac.served == []
    assert "/splash install" in run("/splash")


def test_a_role_on_a_model_splash_does_not_serve_is_called_out(session, run, mac):
    mac.running, mac.models = True, ["a/b:Q4"]
    session.settings.models.orchestrator = "splash/c/d:Q4"
    assert "configured but not served: c/d:Q4" in run("/splash")
    out = run("/model advisor splash/e/f:Q4")
    assert "Splash is serving a/b:Q4" in out and "(billed)" in out


def test_splash_install_and_update_verbs(run, monkeypatch):
    offered = []
    monkeypatch.setattr(onboarding, "ensure_splash", lambda console: offered.append("install") or True)
    monkeypatch.setattr(onboarding, "offer_splash_upgrade", lambda *a, **k: offered.append("upgrade"))
    assert "/splash serve" in run("/splash install") and offered == ["install"]
    assert "isn't installed" in run("/splash update")
    monkeypatch.setattr(splash_setup, "installed_version", lambda: "1.2.0")
    assert "already installed" in run("/splash install") and offered == ["install", "upgrade"]


# ---------------------------------------------------- settings, theme, listings


def test_theme_is_saved_and_a_wrong_one_changes_nothing(session, run, tmp_path):
    run("/theme mono")
    assert session.settings.ui.theme == "mono" and _saved(tmp_path)["ui"]["theme"] == "mono"
    run("/theme neon")
    assert session.settings.ui.theme == "mono" and _saved(tmp_path)["ui"]["theme"] == "mono"
    out = run("/theme")
    assert "loom-light" in out and "configured as `mono`" in out


def test_settings_set_applies_to_this_session(session, run, tmp_path):
    _built(session)
    run("/settings permissions.default_mode allow")
    assert session.settings.permissions.default_mode == "allow" and session.bundle is None
    assert "usage" in run("/settings ui.theme") and "ui" not in _saved(tmp_path)


def test_cost_tells_free_from_billed(session, run):
    assert "nothing spent yet" in run("/cost")
    usage = session.tracker.session
    usage.actors[Actor("orchestrator", "claude-sonnet-5", False)] = ModelUsage(1_000_000, 0, calls=2)
    usage.actors[Actor("explorer", "qwen3:4b", True)] = ModelUsage(5_000, 300, calls=3)
    out = run("/cost")
    assert "free" in out and "$3.000" in out and "5,000" in out


def test_listings_show_what_is_configured(session, run):
    session.settings.hooks.stop = [st.Hook(command="notify-send done")]
    assert "notify-send done" in run("/hooks")
    skill = session.cwd / ".loom" / "skills" / "deploy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: deploy\ndescription: Ship it to staging\n---\nbody")
    assert "Ship it to staging" in run("/skills")
    assert "explorer" in run("/agents") and "reviewer" in run("/agents")
    assert run("/cwd").replace(" ", "") == str(session.cwd)
    session.settings.mcp_servers = {}
    assert "no MCP servers configured" in run("/mcp")


def test_playwright_without_node_says_so(run, monkeypatch):
    monkeypatch.setattr(
        playwright_setup, "status", lambda: SimpleNamespace(npx_available=False, browsers_installed=False, browsers_dir="x")
    )
    assert " ".join(playwright_setup.INSTALL_HINT.split())[:20] in run("/playwright")


# ------------------------------------------------------- conversation and files


def test_resume_with_nothing_to_resume_or_a_wrong_name_keeps_the_thread(session, run):
    before = session.thread_id
    assert "no past sessions" in run("/resume")
    sessions_mod.record(session.cwd, "loom-a", "map the repo")
    assert "map the repo" in run("/resume")
    assert "no such session" in run("/resume 7") and session.thread_id == before
    run("/resume 1")
    assert session.thread_id == "loom-a"


def test_compact_with_no_model_keeps_the_conversation(session, run, monkeypatch):
    def refuse(*a, **k):
        raise RuntimeError("no key [/x]")

    monkeypatch.setattr("loom.core.model_router.build_model", refuse)
    assert "nothing to compact" in run("/compact")
    session.messages = [("user", "fix the parser"), ("assistant", "done")]
    thread = session.thread_id
    assert "compact failed" in run("/compact")
    assert session.messages and session.thread_id == thread and session.pending_context is None


def test_init_writes_a_memory_file_only_when_there_is_none(session, run, monkeypatch):
    turns = []
    monkeypatch.setattr(session, "run_turn", turns.append)
    (session.cwd / "CLAUDE.md").write_text("someone else's")
    run("/init")
    assert len(turns) == 1 and "LOOM.md" in turns[0]
    (session.cwd / "LOOM.md").write_text("mine")
    assert "already exists" in run("/init") and len(turns) == 1


@pytest.mark.skipif(os.name != "posix", reason="a file where a directory is needed")
def test_export_to_an_impossible_path_is_a_message(session, run):
    session.messages = [("user", "hi")]
    (session.cwd / "file").write_text("x")
    assert "could not write" in run("/export file/out.md")
    run("/export notes/deep/out.md")
    assert "hi" in (session.cwd / "notes" / "deep" / "out.md").read_text()


def test_undo_with_nothing_to_undo(run):
    assert "nothing to undo" in run("/undo")


def test_a_custom_command_asks_before_its_shell_runs(session, run, monkeypatch):
    path = session.cwd / ".loom" / "commands" / "stamp.md"
    path.parent.mkdir(parents=True)
    path.write_text("state: !`touch ran && echo YES`")
    turns = []
    monkeypatch.setattr(session, "run_turn", turns.append)
    session.settings.permissions = st.Permissions(default_mode="ask")
    monkeypatch.setattr(slash.render, "confirm", lambda *a, **k: False)
    run("/stamp")
    assert not (session.cwd / "ran").exists() and "state: YES" not in turns[0]
    session.yolo = True
    run("/stamp")
    assert (session.cwd / "ran").exists() and "state: YES" in turns[1]
