"""Doctor's verdicts: red only for what this config needs, and the words
"(billed)" wherever a local role is about to cost money."""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from loom.core import ollama, playwright_setup, preflight, splash
from loom.core.config import LoomConfig
from loom.core.settings import Settings
from loom.ui import doctor

ROLES = ("explorer", "editor", "bash", "searcher", "reviewer", "general-purpose", "tester")


@pytest.fixture
def machine(monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    m = SimpleNamespace(
        ollama=ollama.OllamaStatus(True, True, ["qwen3:4b"], "http://o"),
        splash=splash.SplashStatus(False, False, [], "http://s"),
        npx=True,
        browser=True,
    )
    monkeypatch.setattr(ollama, "status", lambda cfg: m.ollama)
    monkeypatch.setattr(splash, "status", lambda cfg: m.splash)
    monkeypatch.setattr(
        playwright_setup, "status",
        lambda: SimpleNamespace(npx_available=m.npx, browsers_installed=m.browser, browsers_dir="/b"),
    )
    return m


def _settings(local="ollama/qwen3:4b", **kw):
    models = LoomConfig(
        orchestrator="claude-sonnet-5", advisor="claude-opus-4-8", escalation_model="claude-sonnet-5",
        cloud_fallback="claude-haiku-4-5", subagents={r: local for r in ROLES},
    )
    return Settings(models=models, mcp_servers={}, **kw)


def _checkup(settings, tmp_path):
    """{label: (mark, detail)} as printed."""
    console = Console(file=io.StringIO(), width=300)
    doctor.checkup(console, settings, tmp_path)
    rows = {}
    for line in console.file.getvalue().splitlines():
        mark, _, rest = line.strip().partition(" ")
        if mark in "✔◇✘" and rest:
            label, _, detail = rest.strip().partition("  ")
            rows[label] = (mark, detail.strip())
    return rows


def test_a_working_hybrid_setup_is_green(machine, tmp_path):
    rows = _checkup(_settings(env={"ANTHROPIC_API_KEY": "sk-x"}), tmp_path)
    assert rows["ollama"][0] == rows["local models"][0] == rows["npx"][0] == "✔"
    assert ("✔", "ANTHROPIC_API_KEY set") in rows.values()  # the key /setup wrote counts
    assert "cloud fallback" not in rows
    assert "sk-x" not in str(rows)


def test_ollama_down_says_what_it_will_cost(machine, tmp_path):
    machine.ollama = ollama.OllamaStatus(False, False, [], "http://o")
    rows = _checkup(_settings(), tmp_path)
    assert rows["ollama"][0] == "✘" and "binary not installed" in rows["ollama"][1]
    assert rows["cloud fallback"] == ("◇", "local roles will run on claude-haiku-4-5 (billed)")
    assert ("✘", "ANTHROPIC_API_KEY not set") in rows.values()


@pytest.mark.parametrize(
    ("installed", "row", "cost"), [(["qwen3:8b"], "local fallback", "(free)"), ([], "cloud fallback", "(billed)")]
)
def test_a_model_that_is_not_pulled_says_who_covers_for_it(machine, tmp_path, installed, row, cost):
    machine.ollama = ollama.OllamaStatus(True, True, installed, "http://o")
    settings = _settings()
    settings.models.subagents["bash"] = "ollama/qwen3:8b"  # only a configured model may stand in
    rows = _checkup(settings, tmp_path)
    assert rows["local models"][0] == "✘" and "qwen3:4b" in rows["local models"][1]
    assert "explorer" in rows[row][1] and rows[row][1].endswith(cost)
    assert len({"local fallback", "cloud fallback"} & set(rows)) == 1


def test_splash_down_or_serving_something_else(machine, tmp_path):
    settings = _settings(local="splash/a/b:Q4")
    machine.ollama = ollama.OllamaStatus(True, False, [], "http://o")
    rows = _checkup(settings, tmp_path)
    assert rows["ollama"][0] == "◇"  # nothing here needs Ollama
    assert rows["splash"][0] == "✘" and rows["cloud fallback"][1].endswith("(billed)")

    machine.splash = splash.SplashStatus(True, True, ["c/d:Q4"], "http://s", {"c/d:Q4": 65536})
    rows = _checkup(settings, tmp_path)
    assert rows["splash"][0] == "✔" and "64K context" in rows["splash"][1]
    assert rows["splash models"] == ("✘", "a/b:Q4 not served")

    machine.splash = splash.SplashStatus(True, True, ["a/b:Q4"], "http://s")
    rows = _checkup(settings, tmp_path)
    assert not {"splash models", "cloud fallback", "local fallback"} & set(rows)


def test_a_missing_browser_or_node_is_named(machine, tmp_path):
    machine.browser = False
    assert _checkup(_settings(), tmp_path)["playwright browsers"][0] == "✘"
    machine.npx = False
    rows = _checkup(_settings(), tmp_path)
    assert rows["npx"][0] == "✘" and "playwright browsers" not in rows


def test_the_probe_asks_each_model_once_and_counts_the_silent_ones(machine, monkeypatch):
    asked = []

    def check(model, config, timeout=0):
        asked.append(model)
        if model == "claude-opus-4-8":
            raise RuntimeError("socket closed")
        ok = model != "claude-haiku-4-5"
        return preflight.Check(model, ok, "ok" if ok else "forbidden", "fine" if ok else "403", "" if ok else "opt in [/x]")

    monkeypatch.setattr(preflight, "check_model", check)
    console = Console(file=io.StringIO(), width=300)
    assert doctor.probe(console, _settings()) == 2
    assert sorted(asked) == ["claude-haiku-4-5", "claude-opus-4-8", "claude-sonnet-5", "ollama/qwen3:4b"]
    out = console.file.getvalue()
    assert "socket closed" in out and "opt in [/x]" in out
