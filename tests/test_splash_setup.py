"""Installing and updating Splash from Loom.

Two properties matter more than the plumbing. Loom never offers Splash where it
can't run, and never runs a Homebrew command the user didn't see and approve.
And an upgrade never pulls the files out from under a running server:
Homebrew's post-upgrade cleanup deletes the old Cellar directory, which is
exactly where `splash serve` executes from.
"""

import io
import json

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("httpx")

from rich.console import Console

from loom.core import splash, splash_setup
from loom.core.config import LoomConfig

real = pytest.mark.real_splash  # these tests stub only what they mean to


def _console() -> Console:
    from loom.core.settings import UISettings
    from loom.ui.theme import make_console

    console = make_console(UISettings(theme="mono"))
    console.file = io.StringIO()
    console.width = 160
    return console


def _out(console: Console) -> str:
    return console.file.getvalue()


# ------------------------------------------------------------ can it run here


@real
@pytest.mark.parametrize(
    "platform_, machine, chip, macos, ok, why",
    [
        ("darwin", "arm64", 4, (26, 7, 3), True, ""),
        ("darwin", "arm64", 3, (26, 4), True, ""),
        ("darwin", "arm64", 2, (26, 7), False, "M3 or newer (this Mac has an M2)"),
        ("darwin", "arm64", 4, (26, 3, 1), False, "macOS 26.4 or later (this Mac runs 26.3.1)"),
        ("darwin", "x86_64", None, (15, 0), False, "Apple silicon"),
        ("linux", "x86_64", None, None, False, "macOS only"),
    ],
)
def test_splash_is_only_offered_where_it_runs(monkeypatch, platform_, machine, chip, macos, ok, why):
    monkeypatch.setattr(splash_setup.sys, "platform", platform_)
    monkeypatch.setattr(splash_setup.platform, "machine", lambda: machine)
    monkeypatch.setattr(splash_setup, "chip_generation", lambda: chip)
    monkeypatch.setattr(splash_setup, "macos_version", lambda: macos)
    verdict = splash_setup.support()
    assert verdict.ok is ok
    assert why in verdict.reason


# ------------------------------------------------------------------ versions


@real
def test_a_homebrew_install_names_its_version_in_its_path(monkeypatch):
    monkeypatch.setattr(splash_setup.shutil, "which", lambda name: "/opt/homebrew/bin/splash")
    monkeypatch.setattr(splash_setup.os.path, "realpath", lambda p: "/opt/homebrew/Cellar/splash/1.8.2/bin/splash")

    def no_subprocess(*a, **k):
        raise AssertionError("the Cellar path already says which version this is")

    monkeypatch.setattr(splash_setup.subprocess, "run", no_subprocess)
    assert splash_setup.installed_version() == "1.8.2"
    assert splash_setup.brew_managed()


@real
def test_any_other_install_is_asked_for_its_version(monkeypatch):
    import subprocess

    monkeypatch.setattr(splash_setup.shutil, "which", lambda name: "/Applications/Splash.app/bin/splash")
    monkeypatch.setattr(splash_setup.os.path, "realpath", lambda p: p)
    monkeypatch.setattr(
        splash_setup.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="Splash 1.9.1\n")
    )
    assert splash_setup.installed_version() == "1.9.1"
    assert not splash_setup.brew_managed()


@real
def test_not_installed_is_none(monkeypatch):
    monkeypatch.setattr(splash_setup.shutil, "which", lambda name: None)
    assert splash_setup.installed_version() is None
    assert splash_setup.update_info() == splash_setup.UpdateInfo(None, None, False)


@pytest.mark.parametrize(
    "latest, installed, newer",
    [("1.9.1", "1.8.2", True), ("1.10.0", "1.9.9", True), ("1.8.2", "1.8.2", False), ("1.8.2", "1.9.1", False)],
)
def test_versions_compare_as_numbers_not_strings(latest, installed, newer):
    assert splash_setup.is_newer(latest, installed) is newer


class _Resp:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


@real
def test_the_release_check_is_made_once_a_day(monkeypatch):
    calls = []
    monkeypatch.setattr(splash_setup.httpx, "get", lambda *a, **k: calls.append(a) or _Resp({"tag_name": "v1.9.1"}))
    assert splash_setup.latest_version(use_cache=False) == "1.9.1"
    assert splash_setup.latest_version() == "1.9.1"
    assert len(calls) == 1, "a cached answer went back to GitHub"


@real
def test_a_failed_check_is_retried_later_not_every_start(monkeypatch):
    import httpx

    def down(*a, **k):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(splash_setup.httpx, "get", down)
    assert splash_setup.latest_version(use_cache=False) is None
    cached = json.loads(splash_setup._cache_path().read_text())
    assert cached["latest"] is None

    def boom(*a, **k):
        raise AssertionError("retried inside the failure window")

    monkeypatch.setattr(splash_setup.httpx, "get", boom)
    assert splash_setup.latest_version() is None


@real
def test_doctor_style_lookups_never_touch_the_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("refresh=False went to GitHub")

    monkeypatch.setattr(splash_setup.httpx, "get", boom)
    splash_setup._cache_path().unlink(missing_ok=True)
    assert splash_setup.latest_version(refresh=False) is None
    splash_setup._cache_path().write_text(json.dumps({"checked": 0, "latest": "1.9.1"}))
    assert splash_setup.latest_version(refresh=False) == "1.9.1"  # stale, but it's what we know


# ------------------------------------------------------------------- upgrade


def _record_runs(monkeypatch, codes=None):
    runs = []
    codes = list(codes or [])

    def run(console, argv, env=None):
        runs.append((argv, (env or {}).get("HOMEBREW_NO_INSTALL_CLEANUP")))
        return codes.pop(0) if codes else 0

    monkeypatch.setattr(splash_setup, "_run", run)
    return runs


def test_an_upgrade_refreshes_the_tap_first(monkeypatch):
    runs = _record_runs(monkeypatch)
    assert splash_setup.upgrade(_console(), keep_previous=False) == 0
    assert runs == [(("brew", "update"), None), (("brew", "upgrade", "incoai/tap/splash"), None)]


def test_a_running_server_keeps_the_files_it_runs_from(monkeypatch):
    runs = _record_runs(monkeypatch)
    splash_setup.upgrade(_console(), keep_previous=True)
    assert runs[-1] == (("brew", "upgrade", "incoai/tap/splash"), "1")
    assert splash_setup.upgrade_display(keep_previous=True).endswith(
        "HOMEBREW_NO_INSTALL_CLEANUP=1 brew upgrade incoai/tap/splash"
    )


def test_a_failed_refresh_stops_before_the_upgrade(monkeypatch):
    runs = _record_runs(monkeypatch, codes=[1])
    assert splash_setup.upgrade(_console(), keep_previous=False) == 1
    assert len(runs) == 1


# ------------------------------------------------------------ the offers (UI)


def _installed(monkeypatch, versions):
    """installed_version() answers from ``versions`` in turn (before/after)."""
    seq = list(versions)
    monkeypatch.setattr(splash_setup, "installed_version", lambda: seq.pop(0) if len(seq) > 1 else seq[0])


def test_an_upgrade_is_shown_and_asked_before_it_runs(monkeypatch):
    from loom.ui import onboarding as ob

    _installed(monkeypatch, ["1.9.1"])
    monkeypatch.setattr(splash_setup, "server_running_from_cellar", lambda: True)
    upgraded = []
    monkeypatch.setattr(splash_setup, "upgrade", lambda console, keep_previous: upgraded.append(keep_previous) or 0)
    asked = []
    monkeypatch.setattr(ob.render, "confirm", lambda console, q, **k: asked.append(q) or True)
    console = _console()
    info = splash_setup.UpdateInfo("1.8.2", "1.9.1", brew=True)
    assert ob.offer_splash_upgrade(console, info) is True
    out = _out(console)
    assert "brew update && HOMEBREW_NO_INSTALL_CLEANUP=1 brew upgrade incoai/tap/splash" in out
    assert asked and upgraded == [True]
    assert "restart your Splash server" in out and "brew cleanup splash" in out


def test_declining_the_upgrade_runs_nothing(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(splash_setup, "upgrade", lambda *a, **k: pytest.fail("upgraded without a yes"))
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: False)
    info = splash_setup.UpdateInfo("1.8.2", "1.9.1", brew=True)
    assert ob.offer_splash_upgrade(_console(), info) is False


def test_the_desktop_app_is_told_not_upgraded(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(splash_setup, "upgrade", lambda *a, **k: pytest.fail("brew can't upgrade the app"))
    console = _console()
    assert ob.offer_splash_upgrade(console, splash_setup.UpdateInfo("1.8.2", "1.9.1", brew=False)) is False
    assert "isn't Homebrew's" in _out(console)


def test_a_tap_that_lags_the_release_is_reported_not_celebrated(monkeypatch):
    from loom.ui import onboarding as ob

    _installed(monkeypatch, ["1.8.2"])  # still the old one after "upgrading"
    monkeypatch.setattr(splash_setup, "upgrade", lambda *a, **k: 0)
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: True)
    console = _console()
    assert ob.offer_splash_upgrade(console, splash_setup.UpdateInfo("1.8.2", "1.9.1", brew=True)) is False
    assert "tap may not carry 1.9.1 yet" in _out(console)


def test_install_is_never_offered_on_a_mac_it_cant_run_on(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(splash_setup, "support", lambda: splash_setup.Support(False, "Splash needs an Apple M3"))
    monkeypatch.setattr(splash_setup, "install", lambda console: pytest.fail("installed on unsupported hardware"))
    console = _console()
    assert ob.ensure_splash(console) is False
    assert "M3" in _out(console)


def test_without_homebrew_it_points_at_the_desktop_app(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(splash_setup, "support", lambda: splash_setup.Support(True))
    monkeypatch.setattr(splash_setup, "has_brew", lambda: False)
    console = _console()
    assert ob.ensure_splash(console) is False
    assert "Splash.dmg" in _out(console)


def test_install_shows_the_command_then_runs_it(monkeypatch):
    from loom.ui import onboarding as ob

    _installed(monkeypatch, [None, "1.9.1"])
    monkeypatch.setattr(splash_setup, "support", lambda: splash_setup.Support(True))
    monkeypatch.setattr(splash_setup, "has_brew", lambda: True)
    monkeypatch.setattr(splash_setup, "install", lambda console: 0)
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: True)
    console = _console()
    assert ob.ensure_splash(console) is True
    out = _out(console)
    assert "brew install incoai/tap/splash" in out and "Splash 1.9.1 installed" in out


# ------------------------------------------------------------------- the wizard


def _hw():
    from loom.core import recommendations as rec

    return rec.Hardware(os_name="Darwin", ram_gb=64, gpu_vendor="apple", vram_gb=64)


def test_setup_installs_splash_on_a_mac_that_can_run_it(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(ob, "_apple_silicon", lambda: True)
    monkeypatch.setattr(splash_setup, "support", lambda: splash_setup.Support(True))
    asked = []
    monkeypatch.setattr(ob.render, "confirm", lambda console, q, **k: asked.append(q) or True)
    monkeypatch.setattr(ob, "ensure_splash", lambda console, ask=True: True)
    monkeypatch.setattr(ob, "prompt_splash_model", lambda console, config, st=None: "splash/picked")
    monkeypatch.setattr(ob, "prompt_local_model", lambda *a, **k: pytest.fail("fell through to Ollama"))
    assert ob.prompt_local(_console(), _hw(), LoomConfig()) == "splash/picked"
    # The one yes covers the command, so the command is in the question.
    assert "brew install incoai/tap/splash" in asked[0]


def test_saying_no_to_splash_leaves_ollama_as_it_was(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(ob, "_apple_silicon", lambda: True)
    monkeypatch.setattr(splash_setup, "support", lambda: splash_setup.Support(True))
    monkeypatch.setattr(ob.render, "confirm", lambda *a, **k: False)
    monkeypatch.setattr(ob, "ensure_splash", lambda *a, **k: pytest.fail("installed after a no"))
    monkeypatch.setattr(ob, "prompt_local_model", lambda *a, **k: "qwen3:14b")
    assert ob.prompt_local(_console(), _hw(), LoomConfig()) == "ollama/qwen3:14b"


def test_setup_offers_the_update_when_splash_is_chosen(monkeypatch):
    from loom.ui import onboarding as ob

    monkeypatch.setattr(ob, "_apple_silicon", lambda: True)
    monkeypatch.setattr(
        splash, "status", lambda config: splash.SplashStatus(True, False, [], config.splash_endpoint)
    )
    monkeypatch.setattr(ob, "Prompt", type("P", (), {"ask": staticmethod(lambda *a, **k: "splash")}))
    offered = []
    monkeypatch.setattr(ob, "offer_splash_upgrade", lambda console, info=None, ask=True: offered.append(True))
    monkeypatch.setattr(ob, "prompt_splash_model", lambda console, config, st=None: "splash/picked")
    assert ob.prompt_local(_console(), _hw(), LoomConfig()) == "splash/picked"
    assert offered == [True]


# --------------------------------------------------------- loom update / REPL


def test_loom_update_offers_splash_before_replacing_itself(monkeypatch):
    from typer.testing import CliRunner

    from loom.cli import main as cli
    from loom.ui import onboarding as ob

    order = []
    monkeypatch.setattr(splash_setup, "installed_version", lambda: "1.8.2")
    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: splash_setup.UpdateInfo("1.8.2", "1.9.1", True))
    monkeypatch.setattr(ob, "offer_splash_upgrade", lambda console, info=None, ask=True: order.append("splash"))
    from loom.core import update as update_mod

    monkeypatch.setattr(update_mod, "is_frozen", lambda: order.append("loom") or False)
    result = CliRunner().invoke(cli.app, ["update"])
    assert result.exit_code == 0, result.output
    assert order == ["splash", "loom"], "Loom's own swap never returns, so Splash has to go first"


def test_loom_update_says_nothing_about_splash_when_it_isnt_installed():
    from typer.testing import CliRunner

    from loom.cli import main as cli

    result = CliRunner().invoke(cli.app, ["update"])
    assert "Splash" not in result.output


def test_loom_update_reports_an_up_to_date_splash(monkeypatch):
    from typer.testing import CliRunner

    from loom.cli import main as cli

    monkeypatch.setattr(splash_setup, "installed_version", lambda: "1.9.1")
    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: splash_setup.UpdateInfo("1.9.1", "1.9.1", True))
    result = CliRunner().invoke(cli.app, ["update"])
    assert "Splash 1.9.1 is up to date" in result.output


def _session(tmp_path, subagents=None):
    pytest.importorskip("langchain_core")
    from loom.core import settings as st
    from loom.ui.repl import Session

    settings = st.load_settings(tmp_path)
    if subagents is not None:
        models = settings.models.model_copy(update={"subagents": subagents})
        settings = settings.model_copy(update={"models": models})
    session = Session(settings, cwd=str(tmp_path))
    session.console.width = 140
    return session


def test_a_splash_fleet_hears_about_a_new_release_at_startup(tmp_path, monkeypatch, capsys):
    from loom.ui import repl

    monkeypatch.setattr(splash_setup, "installed_version", lambda: "1.8.2")
    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: splash_setup.UpdateInfo("1.8.2", "1.9.1", True))
    repl._maybe_note_splash_update(_session(tmp_path, {"explorer": "splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"}))
    out = capsys.readouterr().out
    assert "Splash 1.9.1 is out (you have 1.8.2)" in out and "/splash update" in out


def test_a_fleet_without_splash_never_checks(tmp_path, monkeypatch, capsys):
    from loom.ui import repl

    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: pytest.fail("checked for a fleet that doesn't use it"))
    repl._maybe_note_splash_update(_session(tmp_path, {"explorer": "ollama/qwen3:4b"}))
    assert "Splash" not in capsys.readouterr().out


def test_slash_splash_update_when_already_current(tmp_path, monkeypatch, capsys):
    from loom.ui import slash

    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: splash_setup.UpdateInfo("1.9.1", "1.9.1", True))
    assert slash.dispatch(_session(tmp_path), "/splash update") is True
    assert "Splash 1.9.1 is the latest" in capsys.readouterr().out


def test_slash_splash_update_offline(tmp_path, monkeypatch, capsys):
    from loom.ui import slash

    monkeypatch.setattr(splash_setup, "update_info", lambda **kw: splash_setup.UpdateInfo("1.8.2", None, True))
    assert slash.dispatch(_session(tmp_path), "/splash update") is True
    assert "couldn't reach GitHub" in capsys.readouterr().out


def test_doctor_shows_a_known_update_without_asking_github(tmp_path, monkeypatch, capsys):
    from loom.ui import slash

    seen = {}

    def info(**kw):
        seen.update(kw)
        return splash_setup.UpdateInfo("1.8.2", "1.9.1", True)

    monkeypatch.setattr(splash_setup, "update_info", info)
    session = _session(tmp_path, {"explorer": "splash/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"})
    assert slash.dispatch(session, "/doctor") is True
    out = capsys.readouterr().out
    assert "splash update" in out and "1.9.1 available (you have 1.8.2)" in out
    assert seen.get("refresh") is False
