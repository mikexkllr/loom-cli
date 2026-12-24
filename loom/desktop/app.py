"""Loom AI Desktop's window: the host's page in the system's own web view.

pywebview uses WKWebView, WebView2 or WebKitGTK, so there is no second browser
to ship. Without it (a source install lacking the ``desktop`` extra, a machine
with no web view) the same page opens in the default browser.
"""

from __future__ import annotations

import os
import plistlib
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

from loom.desktop.store import home

HERE = Path(__file__).parent


class AlreadyOpen(RuntimeError):
    """Another Loom window owns the chat index."""


def _lock() -> Any:
    """Hold ``~/.loom/desktop/lock`` while the app runs: two hosts would each
    write their own idea of the chat index over the other's."""
    fh = open(home() / "lock", "a+")  # noqa: SIM115 — held for the process's life
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise AlreadyOpen("Loom AI Desktop is already open.") from exc
    return fh


def adopt_login_path() -> None:
    """Give an app started from the Dock the PATH a terminal has. launchd hands
    it four system directories, so git, node, uv and Homebrew's tools — what a
    coding agent runs all day — would all be "command not found"."""
    if os.name == "nt" or sys.stdin is not None and sys.stdin.isatty():
        return
    shell = os.environ.get("SHELL") or "/bin/zsh"
    mark = "__loom_path__"
    try:
        out = subprocess.run(  # noqa: S603 — the user's own login shell
            [shell, "-ilc", f'printf "{mark}%s{mark}" "$PATH"'],
            capture_output=True, encoding="utf-8", errors="replace", timeout=5, stdin=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    parts = out.split(mark)
    if len(parts) >= 3 and parts[1]:
        have = os.environ.get("PATH", "").split(os.pathsep)
        merged = dict.fromkeys([*parts[1].split(os.pathsep), *have])
        os.environ["PATH"] = os.pathsep.join(p for p in merged if p)


def has_window() -> bool:
    import importlib.util

    return importlib.util.find_spec("webview") is not None


def run(*, browser: bool = False, port: int = 0) -> None:
    """Open the app and return when it is closed."""
    lock = _lock()
    adopt_login_path()
    from loom.desktop import server as server_mod

    server = server_mod.start(port)
    try:
        if browser or not has_window():
            _in_browser(server)
        else:
            try:
                _in_window(server)
            except Exception as exc:  # noqa: BLE001 — pywebview without GTK, Qt or WebView2
                print(f"No window could be opened ({exc}).", file=sys.stderr)
                server.host_app.pick_folder = None
                _in_browser(server)
    finally:
        server.host_app.shutdown()
        server.shutdown()
        lock.close()


def _in_browser(server: Any) -> None:
    webbrowser.open(server.url)
    print(f"Loom AI Desktop is open in your browser ({server.origin}). Ctrl-C closes it.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


def _in_window(server: Any) -> None:
    import webview

    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    window = webview.create_window(
        "Loom", server.url, width=1240, height=820, min_size=(720, 480), background_color="#181819", text_select=True,
    )

    if sys.platform == "darwin":
        _blend_title_bar(window, server.host_app)

    def pick_folder() -> str | None:
        kind = getattr(webview, "FileDialog", None)
        chosen = window.create_file_dialog(kind.FOLDER if kind else webview.FOLDER_DIALOG)
        if not chosen:
            return None
        return chosen if isinstance(chosen, str) else chosen[0]

    server.host_app.pick_folder = pick_folder
    webview.start()


def _blend_title_bar(window: Any, host: Any) -> None:
    """Let the page fill the window, as Mac apps with a sidebar do; the close,
    minimize and zoom buttons stay, over the page. The page says when one of its
    headers is pressed, and macOS moves the window: pywebview's own drag region
    throws it off the screen on a second display."""
    pressed: list[Any] = [None]

    def blend() -> None:  # on the main thread, before the page is asked for
        import AppKit

        native = window.native
        native.setStyleMask_(native.styleMask() | AppKit.NSWindowStyleMaskFullSizeContentView)
        native.setTitlebarAppearsTransparent_(True)
        native.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        # An empty toolbar makes the bar as tall as the page's header, which
        # centres the buttons in it.
        native.setToolbar_(AppKit.NSToolbar.alloc().initWithIdentifier_("loom"))
        native.setToolbarStyle_(AppKit.NSWindowToolbarStyleUnifiedCompact)
        native.setTitlebarSeparatorStyle_(AppKit.NSTitlebarSeparatorStyleNone)
        # pywebview paints the bar, which would hide the page's header.
        bar = native.standardWindowButton_(AppKit.NSWindowCloseButton).superview().superview()
        bar.setBackgroundColor_(AppKit.NSColor.clearColor())

        def note(event: Any) -> Any:
            pressed[0] = event
            return event

        AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(AppKit.NSEventMaskLeftMouseDown, note)
        host.move_window = move
        host.overlay_titlebar = True

    def move(zoom: bool) -> None:  # from a request's thread
        import AppKit
        from PyObjCTools import AppHelper

        def go() -> None:
            if zoom:
                window.native.performZoom_(None)
            elif pressed[0] is not None and AppKit.NSEvent.pressedMouseButtons() & 1:
                window.native.performWindowDragWithEvent_(pressed[0])

        AppHelper.callAfter(go)

    events = getattr(window, "events", None)
    if events is not None:
        events.before_show += blend


# ---------------------------------------------------------------------------
# An icon in the Dock or the application menu, for a source install
# ---------------------------------------------------------------------------


def install_launcher() -> Path:
    """Put Loom among the system's applications; returns what was written.

    The released app is a bundle of its own (packaging/loom-desktop.spec). This
    one starts the Loom that is installed right here.
    """
    from loom.core import update

    command = [str(update.executable()), "desktop"] if update.is_frozen() else [
        sys.executable, "-P", "-c", "from loom.cli.main import run; run()", "desktop"]
    if sys.platform == "darwin":
        return _mac_launcher(command)
    if sys.platform.startswith("linux"):
        return _linux_launcher(command)
    raise RuntimeError("On Windows, use the Loom AI Desktop download, or pin `loom desktop` yourself.")


def _quote(command: list[str]) -> str:
    import shlex

    return shlex.join(command)


def _quote_exec(arg: str) -> str:
    """One argument of a desktop entry's Exec line: only double quotes quote
    there, and the line is unescaped once more as a string."""
    if re.fullmatch(r"[\w@+=:,./-]+", arg, re.ASCII):
        return arg
    quoted = re.sub(r'(["`$\\])', r"\\\1", arg)
    return '"' + quoted.replace("\\", "\\\\").replace("%", "%%") + '"'


def _mac_launcher(command: list[str]) -> Path:
    from loom import __version__

    app = Path.home() / "Applications" / "Loom.app"
    if app.exists() and not (app / "Contents" / "Resources" / "launcher").exists():
        raise RuntimeError(f"{app} is not a launcher made by `loom desktop --install`; move it away first.")
    shutil.rmtree(app, ignore_errors=True)
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Resources").mkdir()
    (app / "Contents" / "Resources" / "launcher").write_text("made by `loom desktop --install`\n")
    shutil.copyfile(HERE / "icon.icns", app / "Contents" / "Resources" / "icon.icns")
    with (app / "Contents" / "Info.plist").open("wb") as fh:
        plistlib.dump(
            {
                "CFBundleName": "Loom", "CFBundleDisplayName": "Loom", "CFBundleIdentifier": "ai.loom.desktop.launcher",
                "CFBundleExecutable": "loom-desktop", "CFBundleIconFile": "icon", "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": __version__, "CFBundleVersion": __version__,
                "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "11.0",
            },
            fh,
        )
    script = app / "Contents" / "MacOS" / "loom-desktop"
    script.write_text(f"#!/bin/sh\ncd \"$HOME\"\nexec {_quote(command)}\n", encoding="utf-8")
    script.chmod(0o755)
    return app


def _linux_launcher(command: list[str]) -> Path:
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    icon = data / "icons" / "hicolor" / "scalable" / "apps" / "loom-desktop.svg"
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "web" / "icon.svg", icon)
    entry = data / "applications" / "loom-desktop.desktop"
    entry.parent.mkdir(parents=True, exist_ok=True)
    line = " ".join(_quote_exec(part) for part in command)
    entry.write_text(
        "[Desktop Entry]\nType=Application\nName=Loom\nComment=Hybrid local and cloud AI assistant\n"
        f"Exec={line}\nIcon=loom-desktop\nCategories=Development;\nTerminal=false\n",
        encoding="utf-8",
    )
    return entry
