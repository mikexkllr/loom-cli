"""What a script or CI job sees: exit codes, and one JSON object on stdout
whatever happened to the run."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("deepagents")

from langchain_core.messages import AIMessage
from typer.testing import CliRunner

import loom.cli.main as main_mod
from loom.core import ollama, ollama_setup, playwright_setup, preflight
from loom.core import settings as st
from loom.ui import doctor as doctor_mod
from loom.ui import onboarding
from loom.ui.repl import Session


@pytest.fixture(autouse=True)
def _offline(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    monkeypatch.setattr(main_mod, "_maybe_offer_update", lambda: None)
    monkeypatch.setattr("loom.core.mcp.start_in_background", lambda settings: None)
    monkeypatch.setattr(ollama, "status", lambda cfg: ollama.OllamaStatus(False, False, [], "http://o"))
    # `main` keeps the console of whichever project was themed last.
    monkeypatch.setattr(main_mod, "_retheme", lambda root=".": None)


@pytest.fixture
def loom(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    def go(*args, **kw):
        return CliRunner().invoke(main_mod.app, [*args, f"--root={project}"], **kw)

    go.project = project
    return go


class _Agent:
    def __init__(self, *steps):
        self.steps = list(steps)

    def _next(self):
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, BaseException):
            raise step
        return {"messages": [AIMessage(content=step)]}

    def stream(self, inputs, config=None, **kw):
        yield ("updates", {"model": self._next()})

    def invoke(self, inputs, config=None):
        return self._next()


@pytest.fixture
def fleet(monkeypatch):
    """The real Session on a scripted agent, or on a build that raises."""

    def use(*steps, build=None):
        def _build(self):
            if build is not None:
                raise build
            return SimpleNamespace(
                agent=_Agent(*steps), persistent=False, mode="normal", subagent_names=[], fallbacks={},
                substitutions={}, has_advisor=False, model_string="claude-sonnet-5",
            )

        monkeypatch.setattr(Session, "_build_bundle", _build)

    return use


REFUSED = RuntimeError("connection refused")

OUTCOMES = [
    pytest.param(dict(steps=["all green"]), 0, "all green", id="done"),
    pytest.param(dict(steps=[REFUSED]), 1, None, id="model-down"),
    pytest.param(dict(steps=[KeyboardInterrupt()]), 130, None, id="ctrl-c"),
    pytest.param(dict(build=RuntimeError("--local-only needs Ollama")), 1, None, id="no-backend"),
    pytest.param(dict(build=ImportError("langchain-mistralai is not installed")), 1, None, id="no-provider"),
    pytest.param(dict(build=ModuleNotFoundError("deepagents")), 1, None, id="no-dependency"),
]


@pytest.mark.parametrize(("run", "code", "answer"), OUTCOMES)
def test_exit_code_and_json_agree_on_the_outcome(loom, fleet, run, code, answer):
    fleet(*run.get("steps", ()), build=run.get("build"))
    text = loom("fix the tests")
    assert text.exit_code == code, text.output

    fleet(*run.get("steps", ()), build=run.get("build"))
    result = loom("fix the tests", "--output-format", "json")
    assert result.exit_code == code
    assert len(result.stdout.splitlines()) == 1
    data = json.loads(result.stdout)
    assert (data["exit_code"], data["is_error"], data["result"]) == (code, code != 0, answer)
    assert data["thread_id"].startswith("loom-") and data["cost_usd"] == 0


def test_the_reason_for_a_failure_is_on_stderr_in_json_mode(loom, fleet):
    fleet(REFUSED)
    result = loom("fix it", "--output-format", "json")
    assert "connection refused" in result.stderr and "connection refused" not in result.stdout


def test_a_crash_inside_the_turn_is_an_error_not_a_traceback(loom, fleet, monkeypatch):
    fleet("x")

    def crash(self, text):
        raise KeyError("bug [/x]")

    monkeypatch.setattr(Session, "run_turn", crash)
    result = loom("fix it")
    assert result.exit_code == 1 and "task failed: KeyError" in result.output and "Traceback" not in result.output
    assert json.loads(loom("fix it", "--output-format=json").stdout)["is_error"] is True


def test_a_loop_that_fails_partway_reports_the_failure(loom, fleet):
    fleet("made progress", REFUSED)
    result = loom("fix it", "--loop", "3", "--output-format", "json")
    data = json.loads(result.stdout)
    assert result.exit_code == 1 and data["is_error"] is True


def test_a_loop_whose_check_passes_exits_0(loom, fleet):
    fleet("fixed")
    assert loom("fix it", "--loop", "3", "--until", "true").exit_code == 0


def _is_one_json_object(result):
    try:
        return json.loads(result.stdout)["is_error"] is True
    except ValueError:
        return False


@pytest.mark.parametrize("build", [ValueError("unknown provider 'foo'"), KeyboardInterrupt()], ids=["value-error", "ctrl-c"])
def test_json_is_printed_when_the_build_fails_unexpectedly(loom, fleet, build):
    fleet(build=build)
    assert _is_one_json_object(loom("fix it", "--output-format", "json"))


@pytest.mark.parametrize("problem", ["settings", "resume"])
def test_json_is_printed_when_the_run_never_starts(loom, fleet, problem):
    fleet("x")
    args = ["fix it", "--output-format", "json"]
    if problem == "settings":
        (loom.project / ".loom").mkdir()
        (loom.project / ".loom" / "settings.json").write_text("{,}")
    else:
        args.append("--continue")
    result = loom(*args)
    assert result.exit_code == 2
    assert _is_one_json_object(result)


def test_an_unknown_effort_is_refused_before_anything_runs(loom, fleet):
    fleet(build=AssertionError("built"))
    result = loom("fix it", "--effort", "ludicrous")
    assert result.exit_code == 2 and "--effort takes" in result.output


# ------------------------------------------------------------ subcommand codes


def test_models_status_fails_without_a_daemon(loom, monkeypatch):
    assert loom("models", "status").exit_code == 1
    monkeypatch.setattr(ollama, "status", lambda cfg: ollama.OllamaStatus(False, True, [], "http://o"))
    monkeypatch.setattr(ollama, "missing_models", lambda cfg: ["qwen3:4b"])
    result = loom("models", "status")
    assert result.exit_code == 0 and "missing: qwen3:4b" in result.output


def test_a_failed_pull_stops_and_passes_its_code_on(loom, monkeypatch):
    pulled = []
    monkeypatch.setattr(ollama, "missing_models", lambda cfg: ["a:1", "b:1", "c:1"])
    monkeypatch.setattr(ollama, "pull", lambda tag, *a: pulled.append(tag) or (3 if tag == "b:1" else 0))
    result = loom("models", "pull")
    assert result.exit_code == 3 and pulled == ["a:1", "b:1"]


def test_models_serve_and_install_fail_when_the_daemon_does_not_come_up(loom, monkeypatch):
    monkeypatch.setattr(ollama_setup, "is_up", lambda endpoint: False)
    monkeypatch.setattr(ollama_setup, "serve", lambda endpoint: False)
    monkeypatch.setattr(onboarding, "ensure_ollama", lambda console, cfg: False)
    monkeypatch.setattr(ollama, "pull", lambda *a: pytest.fail("pulled without a daemon"))
    assert loom("models", "serve").exit_code == 1
    assert loom("models", "install").exit_code == 1
    monkeypatch.setattr(ollama_setup, "serve", lambda endpoint: True)
    assert loom("models", "serve").exit_code == 0


def test_deleting_a_model_needs_a_yes(loom, monkeypatch):
    removed = []
    monkeypatch.setattr(ollama, "installed_sizes", lambda cfg: {"a:1": 5_000_000_000})
    monkeypatch.setattr(ollama, "remove", lambda tag, endpoint: removed.append(tag) or (tag == "a:1", "msg"))
    result = loom("models", "rm", "a:1", input="")  # piped, nobody to ask
    assert result.exit_code == 0 and removed == [] and "kept" in result.output
    assert loom("models", "rm", "a:1", "--yes").exit_code == 0
    assert loom("models", "rm", "b:1", "-y").exit_code == 1
    assert removed == ["a:1", "b:1"]


@pytest.mark.parametrize(("npx", "browser", "code"), [(False, False, 1), (True, False, 1), (True, True, 0)])
def test_playwright_status_codes(monkeypatch, npx, browser, code):
    monkeypatch.setattr(
        playwright_setup, "status",
        lambda: SimpleNamespace(npx_available=npx, browsers_installed=browser, browsers_dir="/b"),
    )
    assert CliRunner().invoke(main_mod.app, ["playwright", "status"]).exit_code == code


def test_doctor_probe_fails_the_exit_code_when_a_model_does_not_answer(loom, monkeypatch):
    monkeypatch.setattr(doctor_mod, "checkup", lambda *a: None)
    verdict = SimpleNamespace(ok=False)

    def check_plan(plan, models):
        return [(["advisor"], preflight.Check("claude-opus-4-8", verdict.ok, "ok" if verdict.ok else "auth", "401", "check the key"))]

    monkeypatch.setattr(preflight, "check_plan", check_plan)
    result = loom("doctor", "--probe")
    assert result.exit_code == 1 and "check the key" in result.output
    verdict.ok = True
    assert loom("doctor", "--probe").exit_code == 0


def test_settings_init_never_overwrites_a_project_file(loom):
    assert loom("settings", "init").exit_code == 0
    path = loom.project / ".loom" / "settings.json"
    assert isinstance(json.loads(path.read_text()), dict)
    path.write_text('{"ui": {"theme": "mono"}}')
    assert "exists" in loom("settings", "init").output
    assert path.read_text() == '{"ui": {"theme": "mono"}}'


def test_settings_and_config_refuse_bad_values_and_leave_the_file_alone(loom, tmp_path):
    assert loom("settings", "set", "ui.theme", "mono").exit_code == 0
    before = (tmp_path / "user-settings.json").read_text()
    assert loom("settings", "set", "ui.theme", "neon").exit_code == 1
    assert loom("config", "set", "effort", "ludicrous").exit_code == 1
    assert (tmp_path / "user-settings.json").read_text() == before
    assert "mono" in loom("settings", "show", "ui").output
    assert loom("settings", "show", "nonsense").exit_code == 1


def test_a_cancelled_setup_exits_1_and_saves_nothing(loom, tmp_path, monkeypatch):
    def cancel(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(onboarding, "run", cancel)
    result = loom("setup")
    assert result.exit_code == 1 and "setup cancelled" in result.output
    assert not (tmp_path / "user-settings.json").exists()
