"""Loom AI Desktop's launcher: the lock, the PATH, the window or the browser,
and the icon. Nothing here opens a window, a browser or the real home."""

import http.client
import importlib.util
import os
import plistlib
import shlex
import signal
import subprocess
import sys
import types
import webbrowser
from pathlib import Path

import pytest

pytest.importorskip("deepagents")

from loom.core import config as cfg
from loom.core import settings as st
from loom.desktop import app
from loom.desktop import server as server_mod

posix = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX shell")


@pytest.fixture(autouse=True)
def fake_home(tmp_path, monkeypatch):
    """A home of its own, and a browser that only writes down what it was given."""
    home = tmp_path / "home dir"
    loom = home / ".loom"
    loom.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("LOOM_HOME", str(loom))
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", loom)
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", loom / "config.yaml")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", loom / "settings.json")
    return home


@pytest.fixture(autouse=True)
def opened(monkeypatch):
    urls = []
    monkeypatch.setattr(webbrowser, "open", urls.append)
    return urls


# ------------------------------------------------------------ one window at a time

HOLD = """
import sys
from pathlib import Path
from loom.core import config as cfg
cfg.USER_CONFIG_DIR = Path(sys.argv[1])
from loom.desktop import app
held = app._lock()
print("held", flush=True)
sys.stdin.read()
"""


@posix
def test_a_second_launch_is_refused_until_the_first_is_gone_even_by_a_crash(monkeypatch, fake_home, opened):
    monkeypatch.setattr(server_mod, "start", lambda port: pytest.fail("a second host was started"))
    first = subprocess.Popen([sys.executable, "-c", HOLD, str(fake_home / ".loom")], cwd=Path(__file__).parents[1],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert first.stdout.readline() == "held\n"
        with pytest.raises(app.AlreadyOpen, match="already open"):
            app.run(browser=True)
        assert opened == []
    finally:
        first.send_signal(signal.SIGKILL)
        first.communicate()
    assert (fake_home / ".loom" / "desktop" / "lock").exists()  # left behind, and no obstacle
    app._lock().close()


# ------------------------------------------------------------ PATH


@pytest.fixture
def login_shell(tmp_path, monkeypatch):
    """Start as the Dock would, with a login shell whose profile is ``profile``."""
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def make(profile):
        shell = tmp_path / "my shell"
        # What `$SHELL -ilc <command>` does: read the profile, run the command.
        shell.write_text(f'#!/bin/sh\n{profile}\neval "$2"\n')
        shell.chmod(0o755)
        monkeypatch.setenv("SHELL", str(shell))

    return make


@posix
def test_the_login_shells_path_comes_first_and_nothing_is_lost(login_shell, monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/only/here")
    login_shell('echo "Welcome back!"; PATH="/opt/home brew/bin:/usr/bin::/usr/bin"')
    app.adopt_login_path()
    assert os.environ["PATH"] == "/opt/home brew/bin:/usr/bin:/only/here"


@posix
@pytest.mark.parametrize("profile", ["exit 1", "echo broken; exit 0", "PATH="])
def test_a_broken_profile_leaves_the_path_alone(login_shell, profile):
    login_shell(profile)
    app.adopt_login_path()
    assert os.environ["PATH"] == "/usr/bin:/bin"


@posix
def test_a_missing_or_hanging_shell_leaves_the_path_alone(login_shell, monkeypatch):
    monkeypatch.setenv("SHELL", "/no/such/shell")
    app.adopt_login_path()

    def hang(*args, timeout, **kwargs):
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(app.subprocess, "run", hang)
    app.adopt_login_path()
    assert os.environ["PATH"] == "/usr/bin:/bin"


@posix
def test_a_greeting_that_is_not_utf8_does_not_stop_the_app(login_shell):
    login_shell(r"printf 'Gr\374\337e\n'; PATH=/opt/bin")
    app.adopt_login_path()
    assert os.environ["PATH"].startswith("/opt/bin")


def test_in_a_terminal_the_path_is_already_right(login_shell, monkeypatch):
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(app.subprocess, "run", lambda *a, **k: pytest.fail("a shell was started"))
    app.adopt_login_path()
    assert os.environ["PATH"] == "/usr/bin:/bin"


# ------------------------------------------------------------ window or browser


@pytest.fixture
def launch(monkeypatch):
    """Run the app; ``while_open(server)`` is called once the page is up. Checks
    that closing it frees the port and the lock."""
    monkeypatch.setattr(app, "adopt_login_path", lambda: None)
    servers = []
    real = server_mod.start
    monkeypatch.setattr(server_mod, "start", lambda port: servers.append(real(port)) or servers[-1])

    def run(while_open=lambda server: None, **kwargs):
        class CtrlC:
            def wait(self):
                while_open(servers[-1])
                raise KeyboardInterrupt

        monkeypatch.setattr(app, "threading", types.SimpleNamespace(Event=CtrlC))
        try:
            app.run(**kwargs)
        finally:
            assert servers[-1].host_app._stop.is_set()
            servers[-1].server_close()
            app._lock().close()  # free again
        return servers[-1]

    return run


def fetch(server, path="/", **headers):
    conn = http.client.HTTPConnection(*server.server_address, timeout=5)
    conn.request("GET", path, headers=headers)
    reply = conn.getresponse()
    body = reply.read()
    conn.close()
    return reply, body


def fake_webview(monkeypatch, start, picked=None, **extra):
    """A pywebview that opens nothing."""
    made = []

    class Window:
        def create_file_dialog(self, kind):
            made.append(kind)
            return picked

    module = types.ModuleType("webview")
    module.__spec__ = importlib.util.spec_from_loader("webview", loader=None)
    module.settings = {}
    module.FOLDER_DIALOG = "old folder"
    module.create_window = lambda title, url, **kw: made.append(url) or Window()
    module.start = start
    for name, value in extra.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "webview", module)
    return made


def test_without_a_web_view_the_page_opens_in_the_browser(launch, monkeypatch, opened, capsys):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    pages = []

    def look(server):
        reply, _ = fetch(server, opened[0].removeprefix(server.origin))
        pages.append(fetch(server, reply.headers["Location"], Cookie=reply.headers["Set-Cookie"].split(";")[0]))

    server = launch(look)
    assert opened == [server.url]
    assert pages[0][0].status == 200 and b"<html" in pages[0][1]
    # The address in the terminal must not sign anybody in.
    said = capsys.readouterr().out
    assert server.origin in said and server.token not in said


def test_the_browser_can_be_asked_for(launch, monkeypatch, opened):
    windows = fake_webview(monkeypatch, start=lambda: pytest.fail("a window was opened"))
    launch(browser=True)
    assert len(opened) == 1 and windows == []


def test_the_window_shows_the_page_and_no_browser(launch, monkeypatch, opened):
    windows = fake_webview(monkeypatch, start=lambda: None)
    server = launch()
    assert windows == [server.url] and opened == []


def test_a_machine_with_no_web_view_falls_back_to_the_browser(launch, monkeypatch, opened):
    def start():
        raise RuntimeError("You must have either QT or GTK with Python extensions installed")

    fake_webview(monkeypatch, start=start)
    launch()
    assert len(opened) == 1


@pytest.mark.parametrize("picked, path", [(None, None), ((), None), ("/a b", "/a b"), (("/a b",), "/a b")])
@pytest.mark.parametrize("extra, kind", [({}, "old folder"), ({"FileDialog": types.SimpleNamespace(FOLDER="new")}, "new")])
def test_the_windows_folder_dialog_works_with_old_and_new_pywebview(monkeypatch, picked, path, extra, kind):
    host = types.SimpleNamespace(pick_folder=None)
    made = fake_webview(monkeypatch, start=lambda: None, picked=picked, **extra)
    app._in_window(types.SimpleNamespace(url="http://x", host_app=host))
    assert host.pick_folder() == path
    assert made == ["http://x", kind]


# ------------------------------------------------------------ launchers


@pytest.fixture
def python(tmp_path, monkeypatch):
    """This install's interpreter, somewhere awkward. Writes down its arguments."""
    folder = tmp_path / "it's a \"dev\" $HOME 100%"
    folder.mkdir()
    exe = folder / "python"
    exe.write_text(f'#!/bin/sh\n{{ pwd; printf "%s\\n" "$@"; }} > {shlex.quote(str(tmp_path / "started"))}\n')
    exe.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(exe))
    return exe


STARTS_LOOM = ["-P", "-c", "from loom.cli.main import run; run()", "desktop"]


@posix
def test_the_mac_launcher_starts_this_install(monkeypatch, fake_home, python, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    made = app.install_launcher()
    assert made == fake_home / "Applications" / "Loom.app"
    info = plistlib.loads((made / "Contents" / "Info.plist").read_bytes())
    script = made / "Contents" / "MacOS" / info["CFBundleExecutable"]
    assert (made / "Contents" / "Resources" / f"{info['CFBundleIconFile']}.icns").read_bytes()[:4] == b"icns"
    subprocess.run([script], check=True, cwd="/")
    where, *args = (tmp_path / "started").read_text().splitlines()
    assert Path(where).resolve() == fake_home.resolve() and args == STARTS_LOOM


def test_installing_again_replaces_our_launcher_and_nobody_elses(monkeypatch, fake_home):
    monkeypatch.setattr(sys, "platform", "darwin")
    made = app.install_launcher()
    (made / "left-over").write_text("")
    assert app.install_launcher() == made and not (made / "left-over").exists()

    (made / "Contents" / "Resources" / "launcher").unlink()  # as in the downloaded app
    before = sorted(made.rglob("*"))
    with pytest.raises(RuntimeError, match="move it away first"):
        app.install_launcher()
    assert sorted(made.rglob("*")) == before


def entry_of(path):
    head, *lines = path.read_text(encoding="utf-8").splitlines()
    assert head == "[Desktop Entry]"
    return dict(line.split("=", 1) for line in lines)


@posix
def test_the_linux_launcher_starts_this_install(monkeypatch, fake_home, python):
    monkeypatch.setattr(sys, "platform", "linux")
    made = app.install_launcher()
    share = fake_home / ".local" / "share"
    assert made == share / "applications" / "loom-desktop.desktop"
    entry = entry_of(made)
    assert entry["Type"] == "Application" and entry["Terminal"] == "false"
    assert "<svg" in (share / "icons" / "hicolor" / "scalable" / "apps" / f"{entry['Icon']}.svg").read_text()
    # The value is unescaped as a string, then split as a shell would; %% is a
    # percent sign. Python's shlex, unlike a shell, leaves the backslash in "\\$".
    line = entry["Exec"].replace("\\\\", "\\").replace("\\$", "$").replace("%%", "%")
    assert shlex.split(line) == [str(python), *STARTS_LOOM]


def test_the_linux_launcher_goes_where_xdg_says(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    assert app.install_launcher() == tmp_path / "data" / "applications" / "loom-desktop.desktop"


def test_the_linux_launcher_quotes_as_the_desktop_entry_spec_says(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "executable", "/usr/bin/python3")
    outside = "".join(entry_of(app.install_launcher())["Exec"].split('"')[::2])
    assert not set(outside) & set("'\\><~|&;$*?#()`")


def test_a_released_binary_is_started_directly(monkeypatch):
    from loom.core import update

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "executable", "/opt/loom/loom")
    monkeypatch.setattr(update, "is_frozen", lambda: True)
    assert entry_of(app.install_launcher())["Exec"] == "/opt/loom/loom desktop"


def test_windows_is_told_what_to_do_instead(monkeypatch, fake_home):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="download"):
        app.install_launcher()
    assert not (fake_home / "Applications").exists()
