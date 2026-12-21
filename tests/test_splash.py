"""Splash as Loom's second local backend.

Everything Loom decides about a local model — is it free, is it private, may
airgap use it, what context does it hold, what stands in when it is down —
used to be "is it Ollama?". These tests pin each of those decisions for a
``splash/`` model, plus the one place Splash must *not* be treated like
Ollama: nothing ever tries to `ollama pull` a Splash model id.
"""

import io

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("httpx")

from rich.console import Console

from loom.core import model_router as mr
from loom.core import ollama
from loom.core import splash
from loom.core.config import LoomConfig
from loom.core.local_pool import build_pool, detect_context_windows, plan_local_roles

QWEN = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"
SPLASH_QWEN = f"splash/{QWEN}"


def _config(**kw) -> LoomConfig:
    defaults = dict(
        orchestrator="claude-sonnet-4-6",
        advisor="claude-opus-4-8",
        subagents={"explorer": SPLASH_QWEN, "editor": SPLASH_QWEN},
        cloud_fallback="claude-haiku-4-5",
    )
    defaults.update(kw)
    return LoomConfig(**defaults)


def _splash_status(running=True, models=(QWEN,), context=None) -> splash.SplashStatus:
    return splash.SplashStatus(
        installed=True,
        running=running,
        models=list(models),
        endpoint="http://127.0.0.1:8000",
        context=dict(context if context is not None else ({QWEN: 262144} if running else {})),
    )


def _ollama_status(running=False, models=()) -> ollama.OllamaStatus:
    return ollama.OllamaStatus(installed=False, running=running, models=list(models), endpoint="http://x")


# --------------------------------------------------------------- model strings


def test_a_splash_model_resolves_to_a_local_backend_with_its_full_id():
    """The id keeps its owner, repo and GGUF variant: it is exactly what
    `splash serve --model` was given, and Splash 404s any other name."""
    rm = mr.resolve(SPLASH_QWEN)
    assert rm.provider == "splash"
    assert rm.name == QWEN
    assert rm.is_local and not rm.is_ollama
    assert mr.resolve(f"Splash/{QWEN}").provider == "splash"


@pytest.mark.parametrize("model", [SPLASH_QWEN, f"Splash/{QWEN}", f"splash:{QWEN}", "ollama/qwen3:4b"])
def test_config_counts_both_backends_as_local(model):
    assert LoomConfig().is_local(model)


def test_cloud_models_are_still_cloud():
    assert not LoomConfig().is_local("claude-sonnet-5")
    assert not mr.resolve("google:gemini-4-argon").is_local


def test_a_splash_model_is_built_against_the_splash_server():
    mr.clear_model_cache()
    model = mr.build_model(SPLASH_QWEN, _config(splash_endpoint="http://127.0.0.1:8123"))
    assert model.model_name == QWEN
    assert str(model.openai_api_base).rstrip("/") == "http://127.0.0.1:8123/v1"
    # Streamed turns must still report tokens, or the receipt's local share is blind.
    assert model.stream_usage is True
    # No forced temperature: Splash applies the family's published sampling.
    assert model.temperature is None
    mr.clear_model_cache()


def test_splash_calls_identify_as_splash_not_openai():
    """Usage accounting and the ⌂/☁ badges read `ls_provider`. A plain
    ChatOpenAI says "openai" — which would bill free local tokens."""
    mr.clear_model_cache()
    model = mr.build_model(SPLASH_QWEN, _config())
    assert model._get_ls_params()["ls_provider"] == "splash"
    assert "splash" in mr.LOCAL_PROVIDER_TAGS
    mr.clear_model_cache()


def test_an_api_key_is_sent_when_the_server_wants_one(monkeypatch):
    monkeypatch.setenv("SPLASH_API_KEY", "s3cret")
    mr.clear_model_cache()
    model = mr.build_model(SPLASH_QWEN, _config())
    assert model.openai_api_key.get_secret_value() == "s3cret"
    mr.clear_model_cache()


def test_nothing_ever_tries_to_ollama_pull_a_splash_model():
    config = _config(subagents={"explorer": SPLASH_QWEN, "bash": "ollama/qwen3:4b"})
    assert ollama.required_local_models(config) == ["qwen3:4b"]


# -------------------------------------------------------------- status probe


class _Resp:
    def __init__(self, body, code=200):
        self._body, self.status_code = body, code

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("x", request=None, response=None)

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


@pytest.mark.real_splash
def test_status_reads_the_served_model_its_aliases_and_context(monkeypatch):
    body = {
        "object": "list",
        "data": [
            {"id": QWEN, "object": "model", "max_model_len": 262144},
            {"id": "qwen", "object": "model", "root": QWEN, "context_length": 262144},
        ],
    }
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen["url"], seen["auth"] = url, (headers or {}).get("Authorization")
        return _Resp(body)

    monkeypatch.setattr(splash.httpx, "get", fake_get)
    st = splash.status(_config(splash_endpoint="http://127.0.0.1:8000/"))
    assert st.running
    assert st.models == [QWEN, "qwen"]
    assert st.context == {QWEN: 262144, "qwen": 262144}
    assert seen["url"] == "http://127.0.0.1:8000/v1/models"
    assert seen["auth"] == "Bearer not-needed"


@pytest.mark.real_splash
def test_something_else_on_port_8000_is_not_a_splash_server(monkeypatch):
    """8000 is every dev server's default port; a page that isn't an OpenAI
    model list must read as "not running", not as models."""
    monkeypatch.setattr(splash.httpx, "get", lambda *a, **k: _Resp(ValueError("not json")))
    assert not splash.status(_config()).running
    monkeypatch.setattr(splash.httpx, "get", lambda *a, **k: _Resp({"hello": "world"}))
    assert not splash.status(_config()).running


@pytest.mark.real_splash
def test_a_server_that_is_down_is_not_running(monkeypatch):
    import httpx

    def refuse(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(splash.httpx, "get", refuse)
    st = splash.status(_config())
    assert not st.running and st.models == []


def test_serve_command_names_a_non_default_port():
    assert splash.serve_command(QWEN) == ["splash", "serve", "--model", QWEN]
    assert splash.serve_command(QWEN, "http://127.0.0.1:8123")[-2:] == ["--port", "8123"]


# --------------------------------------------------------------- local pool


def test_the_pool_only_knocks_on_splash_when_a_role_uses_it(monkeypatch):
    def boom(config):
        raise AssertionError("Splash probed for a config that never names it")

    monkeypatch.setattr(splash, "status", boom)
    pool = build_pool(_config(subagents={"explorer": "ollama/qwen3:4b"}), _ollama_status(True, ["qwen3:4b"]))
    assert pool.running and not pool.splash_running


def test_a_running_splash_server_serves_its_model_and_its_aliases():
    pool = build_pool(_config(), _ollama_status(), _splash_status(models=(QWEN, "qwen")))
    assert pool.any_running
    assert pool.serves(SPLASH_QWEN)
    assert pool.serves("splash/qwen")
    assert not pool.serves("splash/unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
    # Ollama being down says nothing about Splash, and vice versa.
    assert not pool.serves("ollama/qwen3:4b")


def test_context_comes_from_the_server_and_is_not_capped(monkeypatch):
    """Splash fits the limit to the Mac's memory itself; capping it at Loom's
    Ollama KV budget would make the guard escalate prompts the server holds."""
    from loom.core import recommendations

    monkeypatch.setattr(recommendations, "auto_context_budget", lambda: 32768)
    config = detect_context_windows(_config(), build_pool(_config(), _ollama_status(), _splash_status()))
    assert config.context_window_for(SPLASH_QWEN) == 262144


def test_an_explicit_local_context_cap_still_applies_to_splash():
    """A 1M-token server window would put compaction at 700K tokens; someone
    who set max_local_context meant it for every local model."""
    config = _config(max_local_context=131072)
    config = detect_context_windows(config, build_pool(config, _ollama_status(), _splash_status()))
    assert config.context_window_for(SPLASH_QWEN) == 131072


def test_splash_down_falls_back_to_a_served_ollama_model_before_the_cloud():
    config = _config(
        subagents={"explorer": SPLASH_QWEN, "bash": "ollama/qwen3:4b"},
        context_windows={SPLASH_QWEN: 65536, "ollama/qwen3:4b": 32768},
    )
    pool = build_pool(config, _ollama_status(True, ["qwen3:4b"]), _splash_status(running=False, models=()))
    plan = plan_local_roles(config, pool)
    assert plan.substituted == {"explorer": SPLASH_QWEN}
    assert plan.config.subagents["explorer"] == "ollama/qwen3:4b"
    assert plan.cloud == {}


def test_splash_down_and_nothing_else_local_goes_to_the_cloud_fallback():
    config = _config()
    pool = build_pool(config, _ollama_status(), _splash_status(running=False, models=()))
    plan = plan_local_roles(config, pool)
    assert set(plan.cloud) == {"explorer", "editor"}
    assert plan.config.subagents["explorer"] == "claude-haiku-4-5"


# ------------------------------------------------------------ airgap / local-only


def test_local_only_with_splash_up_needs_no_ollama():
    from loom.core.orchestrator import _require_local

    config = _config(subagents={"explorer": SPLASH_QWEN, "bash": "ollama/qwen3:4b"})
    _require_local(config, "airgap", build_pool(config, _ollama_status(False), _splash_status()))


def test_local_only_with_splash_down_says_how_to_start_it():
    from loom.core.orchestrator import _require_local

    config = _config()
    pool = build_pool(config, _ollama_status(False), _splash_status(running=False, models=()))
    with pytest.raises(RuntimeError) as err:
        _require_local(config, "local-only", pool)
    message = str(err.value)
    assert "local-only mode needs local models" in message
    assert f"splash serve --model {QWEN}" in message
    assert "Ollama" not in message  # no Ollama role, so no Ollama advice


# ---------------------------------------------------------------- receipts


def test_splash_tokens_are_free_even_under_an_alias():
    """Splash reports the real model id even when the request named an alias,
    so the config can't always vouch for the name — the provider tag must."""
    from loom.core.usage import UsageTracker

    tracker = UsageTracker(_config())
    assert tracker._is_local(QWEN, "openai") is True  # configured name wins
    assert tracker._is_local("unsloth/Some-Other-Model", "splash") is True
    assert tracker._is_local("gpt-5", "openai") is False


# ---------------------------------------------------------------- preflight


def test_preflight_reports_a_down_server_with_the_command_to_start_it(monkeypatch):
    from loom.core import preflight

    monkeypatch.setattr(splash, "status", lambda config: _splash_status(running=False, models=()))
    check = preflight.check_model(SPLASH_QWEN, _config())
    assert not check.ok and check.state == "offline"
    assert f"splash serve --model {QWEN}" in check.hint


def test_preflight_catches_a_server_serving_another_model(monkeypatch):
    from loom.core import preflight

    other = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    monkeypatch.setattr(splash, "status", lambda config: _splash_status(models=(other,), context={}))
    check = preflight.check_model(SPLASH_QWEN, _config())
    assert not check.ok and check.state == "missing"
    assert other in check.detail


def test_preflight_passes_a_served_model_with_its_context(monkeypatch):
    from loom.core import preflight

    monkeypatch.setattr(splash, "status", lambda config: _splash_status())
    check = preflight.check_model(SPLASH_QWEN, _config())
    assert check.ok and check.is_local
    assert "256K" in check.detail


# ------------------------------------------------------------------- CLI / wizard


def test_loom_models_pull_explains_instead_of_asking_ollama(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from loom.cli import main as cli

    pulled = []
    monkeypatch.setattr(ollama, "pull", lambda *a, **k: pulled.append(a) or 0)
    result = CliRunner().invoke(cli.app, ["models", "pull", SPLASH_QWEN, "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert pulled == []
    assert "splash serve --model" in result.output


def test_the_wizard_offers_splash_first_on_a_mac_that_has_it(monkeypatch):
    from loom.core import recommendations as rec
    from loom.ui import onboarding as ob

    monkeypatch.setattr(ob, "_apple_silicon", lambda: True)
    monkeypatch.setattr(splash, "status", lambda config: _splash_status())
    asked = []

    def ask(question, **kwargs):
        asked.append(question)
        return "splash"

    monkeypatch.setattr(ob, "Prompt", type("P", (), {"ask": staticmethod(ask)}))
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: True)  # use the served model
    hw = rec.Hardware(os_name="Darwin", ram_gb=64, gpu_vendor="apple", vram_gb=64)
    model = ob.prompt_local(Console(file=io.StringIO()), hw, _config())
    assert model == SPLASH_QWEN
    assert "splash" in asked[0] and "ollama" in asked[0]


def test_quick_setup_puts_every_local_role_on_the_splash_model():
    from loom.core import recommendations as rec
    from loom.ui import onboarding as ob

    hw = rec.Hardware(os_name="Darwin", ram_gb=64, gpu_vendor="apple", vram_gb=64)
    plan = ob.default_role_plan(hw, SPLASH_QWEN, None)
    assert set(plan.values()) == {SPLASH_QWEN}
    # A bare tag still means Ollama, as it always has.
    assert set(ob.default_role_plan(hw, "qwen3:14b", None).values()) == {"ollama/qwen3:14b"}


def test_without_splash_the_wizard_asks_nothing_new(monkeypatch):
    """Off Apple silicon (or with Splash not installed) the question would be
    noise: Ollama is the only answer, so it isn't asked as one."""
    from loom.core import recommendations as rec
    from loom.ui import onboarding as ob

    monkeypatch.setattr(ob, "_apple_silicon", lambda: False)
    monkeypatch.setattr(ob, "prompt_local_model", lambda console, hw, config=None: "qwen3:14b")
    hw = rec.Hardware(os_name="Linux", ram_gb=64, gpu_vendor="nvidia", vram_gb=24)
    assert ob.prompt_local(Console(file=io.StringIO()), hw, _config()) == "ollama/qwen3:14b"


# -------------------------------------------------------------------- /splash


def _repl_session(tmp_path):
    pytest.importorskip("langchain_core")
    from loom.core import settings as st
    from loom.ui.repl import Session

    session = Session(st.load_settings(tmp_path), cwd=str(tmp_path))
    session.console.width = 120
    return session


def test_slash_splash_reports_what_the_server_serves(tmp_path, monkeypatch, capsys):
    from loom.ui import slash

    monkeypatch.setattr(splash, "status", lambda config: _splash_status())
    assert slash.dispatch(_repl_session(tmp_path), "/splash") is True
    out = capsys.readouterr().out
    assert QWEN in out and "256K context" in out
    assert "no role uses it yet" in out


def test_slash_splash_says_how_to_start_a_server_that_is_down(tmp_path, monkeypatch, capsys):
    from loom.ui import slash

    monkeypatch.setattr(splash, "status", lambda config: _splash_status(running=False, models=()))
    assert slash.dispatch(_repl_session(tmp_path), "/splash") is True
    out = capsys.readouterr().out
    assert "no Splash server" in out and "/splash serve" in out
