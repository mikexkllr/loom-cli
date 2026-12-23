"""The wizard after the questions: installing nothing without a yes, repairing
a plan that does not answer, and saving where it takes effect."""

import io
import json
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.prompt import Prompt

from loom.core import ollama, ollama_setup, preflight, splash
from loom.core import providers as prov
from loom.core import recommendations as rec
from loom.core import settings as st
from loom.core.config import LoomConfig
from loom.ui import onboarding as ob

HW = rec.Hardware(os_name="Darwin", ram_gb=32, gpu_vendor="apple", vram_gb=32)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", tmp_path / "user-settings.json")
    # The wizard makes the keys it collects live; keep them out of this process.
    monkeypatch.setattr(st.Settings, "apply_env", lambda self: None)
    for p in prov.PROVIDERS:
        for v in p.env_vars:
            monkeypatch.delenv(v.key, raising=False)


@pytest.fixture
def console():
    return Console(file=io.StringIO(), width=300)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root


def _said(console):
    return " ".join(console.file.getvalue().split())


def _confirms(monkeypatch, *answers):
    queue = list(answers)
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: queue.pop(0))
    return queue


def _prompts(monkeypatch, *answers):
    queue = list(answers)
    monkeypatch.setattr(Prompt, "ask", staticmethod(lambda *a, **k: queue.pop(0)))
    return queue


# ------------------------------------------------------------- getting Ollama


@pytest.fixture
def box(monkeypatch):
    """A machine without Ollama, whose installer and daemon can be scripted."""
    b = SimpleNamespace(up=False, binary=None, automatic=True, install_code=0, starts=True, did=[])
    method = SimpleNamespace(automatic=True, display="brew install ollama", note="", needs_root=False, label="Homebrew")
    monkeypatch.setattr(ollama_setup, "is_up", lambda endpoint: b.up)
    monkeypatch.setattr(ob.shutil, "which", lambda name: b.binary)
    monkeypatch.setattr(ollama_setup, "install_methods", lambda: [method] if b.automatic else [])
    monkeypatch.setattr(ollama_setup, "install", lambda console, m: b.did.append("install") or b.install_code)
    monkeypatch.setattr(ollama_setup, "serve", lambda endpoint: b.did.append("serve") or b.starts)
    return b


@pytest.mark.parametrize(
    ("setup", "yes", "ok", "did"),
    [
        (dict(up=True), [], True, []),
        (dict(), [False], False, []),
        (dict(), [True, True], True, ["install", "serve"]),
        (dict(install_code=1), [True], False, ["install"]),
        (dict(automatic=False), [], False, []),
        (dict(binary="/bin/ollama"), [False], False, []),
        (dict(binary="/bin/ollama"), [True], True, ["serve"]),
        (dict(binary="/bin/ollama", starts=False), [True], False, ["serve"]),
    ],
    ids=["up", "declined", "install", "install-fails", "no-installer", "start-declined", "start", "start-fails"],
)
def test_ollama_is_installed_and_started_only_with_a_yes(console, monkeypatch, box, setup, yes, ok, did):
    vars(box).update(setup)
    left = _confirms(monkeypatch, *yes)
    assert ob.ensure_ollama(console, LoomConfig()) is ok
    assert box.did == did and left == []


def test_nothing_is_installed_here_for_a_daemon_that_lives_elsewhere(console, box):
    assert ob.ensure_ollama(console, LoomConfig(ollama_endpoint="http://192.168.1.9:11434")) is False
    assert box.did == [] and "192.168.1.9" in _said(console)


# -------------------------------------------------------- picking a Splash model


@pytest.mark.parametrize(("ready", "says"), [(True, "Splash ready"), (False, "still starting")])
def test_picking_a_splash_model_can_start_the_server(console, monkeypatch, ready, says):
    served = []
    monkeypatch.setattr(splash, "is_downloaded", lambda model: False)
    monkeypatch.setattr(splash, "serve", lambda model, endpoint: served.append(model) or ready)
    _prompts(monkeypatch, "me/custom:Q4")
    _confirms(monkeypatch, True)
    status = splash.SplashStatus(True, False, [], "http://s")
    assert ob.prompt_splash_model(console, LoomConfig(), status) == "splash/me/custom:Q4"
    assert served == ["me/custom:Q4"] and says in _said(console)


def test_a_different_model_than_the_running_one_is_not_started_over_it(console, monkeypatch):
    monkeypatch.setattr(splash, "is_downloaded", lambda model: False)
    monkeypatch.setattr(splash, "serve", lambda *a: pytest.fail("one server serves one model"))
    _confirms(monkeypatch, False)  # "use it?"
    _prompts(monkeypatch, "1")
    status = splash.SplashStatus(True, True, ["a/b:Q4"], "http://s")
    assert ob.prompt_splash_model(console, LoomConfig(), status) == f"splash/{splash.RECOMMENDED[0].model_id}"
    assert "one model at a time" in _said(console)


# ------------------------------------------------------------ verify and repair


def _check(model, state="ok"):
    return preflight.Check(model, state == "ok", state, state, "")


@pytest.fixture
def repair(console, project, monkeypatch):
    """Runs _verify_and_repair with one scripted probe result per round."""

    def go(models, *rounds):
        probes, probed = list(rounds), []

        def check_plan(live, config):
            probed.append(dict(live))
            states = probes.pop(0) if len(probes) > 1 else probes[0]
            return [([role], _check(model, states.get(role, "ok"))) for role, model in live.items()]

        monkeypatch.setattr(preflight, "check_plan", check_plan)
        settings = ob.apply_plan(project, "user", models, {})
        models, settings = ob._verify_and_repair(
            console, models, settings, root=project, scope="user", known_env={}, hw=HW
        )
        return models, settings, probed

    return go


PLAN = {"orchestrator": "anthropic:claude-sonnet-5", "explorer": "ollama/qwen3:4b"}


def test_a_plan_that_answers_is_left_alone(console, repair):
    models, _, probed = repair(dict(PLAN), {})
    assert models == PLAN and len(probed) == 1 and "every model answered" in _said(console)


def test_a_missing_local_model_is_pulled_and_checked_again(console, repair, monkeypatch):
    pulled = []
    monkeypatch.setattr(ollama, "pull", lambda tag, *a: pulled.append(tag) or 0)
    _confirms(monkeypatch, True)
    _, _, probed = repair(dict(PLAN), {"explorer": "not-pulled"}, {})
    assert pulled == ["qwen3:4b"] and len(probed) == 2


def test_a_backend_that_is_off_is_not_a_reason_to_pick_another_model(console, repair, monkeypatch):
    _prompts(monkeypatch)  # any question would fail
    models, _, probed = repair(dict(PLAN), {"explorer": "offline"})
    assert models == PLAN and len(probed) == 1 and "start the Ollama daemon" in _said(console)


def test_a_refused_model_can_be_replaced_and_the_choice_is_saved(repair, project, monkeypatch):
    _prompts(monkeypatch, "1")
    monkeypatch.setattr(ob, "prompt_cloud_model", lambda *a, **k: "claude-haiku-4-5")
    models, settings, probed = repair(dict(PLAN), {"orchestrator": "forbidden"}, {})
    assert settings.models.orchestrator == models["orchestrator"] == "anthropic:claude-haiku-4-5"
    assert probed[1]["orchestrator"] == "anthropic:claude-haiku-4-5"
    assert st.load_settings(project).models.orchestrator == "anthropic:claude-haiku-4-5"


def test_a_refused_key_is_asked_for_again_before_another_model(repair, project, monkeypatch):
    asked = []
    _prompts(monkeypatch, "1")
    monkeypatch.setattr(ob, "prompt_credentials", lambda *a, **k: asked.append("key") or {"ANTHROPIC_API_KEY": "sk-new"})
    monkeypatch.setattr(ob, "prompt_cloud_model", lambda *a, **k: asked.append("model") or "claude-sonnet-5")
    repair(dict(PLAN), {"orchestrator": "auth"}, {})
    assert asked == ["key", "model"]
    assert st.load_settings(project).env["ANTHROPIC_API_KEY"] == "sk-new"


def test_keeping_a_refused_model_is_allowed(console, repair, monkeypatch):
    _prompts(monkeypatch, "2")
    models, _, probed = repair(dict(PLAN), {"orchestrator": "forbidden"})
    assert models == PLAN and len(probed) == 1


def test_a_provider_that_stays_down_does_not_trap_anyone(console, repair, monkeypatch):
    _prompts(monkeypatch, "1", "1")
    monkeypatch.setattr(ob, "prompt_cloud_model", lambda *a, **k: "claude-sonnet-5")
    _, _, probed = repair(dict(PLAN), {"orchestrator": "error"})
    assert len(probed) == 2 and "still unverified" in _said(console)


def test_a_failed_or_declined_pull_is_not_reported_as_progress(console, monkeypatch):
    failures = [(["a"], _check("ollama/a:1", "not-pulled")), (["b"], _check("ollama/b:1", "not-pulled"))]
    pulled = []
    monkeypatch.setattr(ollama, "pull", lambda tag, *a: pulled.append(tag) or 1)
    _confirms(monkeypatch, False, True)
    assert ob.offer_pulls(console, failures, LoomConfig()) is False
    assert pulled == ["b:1"]


# ------------------------------------------------- a save another layer overrides


@pytest.mark.parametrize(("choice", "in_force", "scope"), [("1", "claude-opus-4-8", "project"), ("2", "claude-haiku-4-5", "user")])
def test_a_shadowed_save_is_never_reported_as_done(console, project, monkeypatch, choice, in_force, scope):
    path = project / ".loom" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"models": {"orchestrator": "claude-haiku-4-5"}, "ui": {"theme": "mono"}}))
    models = {"orchestrator": "claude-opus-4-8"}
    settings = ob.apply_plan(project, "user", models, {})
    _prompts(monkeypatch, choice)
    settings, where = ob._resolve_shadowing(console, models, settings, root=project, scope="user", env={})
    assert (settings.models.orchestrator, where) == (in_force, scope)
    assert "not in effect" in _said(console)
    assert json.loads(path.read_text())["ui"] == {"theme": "mono"}


def test_cancelling_the_privacy_step_keeps_the_models_just_picked(console, project, monkeypatch):
    from loom.ui import privacy

    def cancel(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(privacy, "run", cancel)
    monkeypatch.setattr(rec, "detect_hardware", lambda: HW)
    monkeypatch.setattr(ob, "prompt_local", lambda *a, **k: "qwen3:4b")
    _prompts(monkeypatch, "quick")
    _confirms(monkeypatch, False)  # no cloud provider
    settings = ob.run(console, root=project, scope="project", verify=False)
    assert settings.models.is_local(settings.models.subagents["explorer"])
    assert (project / ".loom" / "settings.json").exists()
    assert "privacy left unset" in _said(console)
