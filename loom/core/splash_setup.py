"""Install and update Splash, so choosing it is one answer too.

Kept apart from :mod:`loom.core.splash` the way ``ollama_setup`` is kept apart
from ``ollama``: that module talks to a running server, this one shells out to
Homebrew. The same three rules hold, because this installs software on
someone's machine:

* **Homebrew only.** ``incoai/tap/splash`` is Splash's own channel, it undoes
  cleanly (``brew uninstall splash``), and it is how ``brew upgrade`` finds new
  versions later. Without Homebrew Loom points at the desktop app instead.
* **The exact command is always shown before it runs**, and always confirmed.
* **Never offered where it can't run.** Splash needs an Apple M3 or newer on
  macOS 26.4+; offering an install that Homebrew then refuses — or that
  installs and can't start — is worse than not offering it.

Updates have one trap this module exists to avoid: ``brew upgrade`` deletes
the previous version's Cellar directory when it finishes, and a running
``splash serve`` executes out of exactly that directory (its Python server
imports lazily from it). So while a server is running from the Cellar the
upgrade runs with ``HOMEBREW_NO_INSTALL_CLEANUP=1``, and the caller says to
restart the server and ``brew cleanup splash`` afterwards.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from rich.console import Console

FORMULA = "incoai/tap/splash"
INSTALL_COMMAND = ("brew", "install", FORMULA)
REFRESH_COMMAND = ("brew", "update")
UPGRADE_COMMAND = ("brew", "upgrade", FORMULA)
RELEASES_API = "https://api.github.com/repos/incoai/splash/releases/latest"
APP_URL = "https://github.com/incoai/splash/releases/latest/download/Splash.dmg"
BREW_URL = "https://brew.sh"

MIN_CHIP = 3  # M3
MIN_MACOS = (26, 4)
# A release check is one unauthenticated GitHub API call (60 an hour per IP);
# once a day is plenty for a notice, and a failed check is retried after half
# an hour rather than on every start.
CHECK_TTL = 24 * 3600
FAILURE_TTL = 30 * 60


# ----------------------------------------------------------------------------
# Can this Mac run it at all?
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Support:
    ok: bool
    reason: str = ""  # why not, in words — empty when ok


def chip_generation() -> int | None:
    """The N in "Apple MN …", from ``sysctl``; None when it can't be read."""
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Apple M(\d+)", brand or "")
    return int(match.group(1)) if match else None


def macos_version() -> tuple[int, ...] | None:
    release = platform.mac_ver()[0]
    try:
        return tuple(int(part) for part in release.split(".")) if release else None
    except ValueError:
        return None


def support() -> Support:
    """Whether Splash can run on this machine, and if not, why."""
    if sys.platform != "darwin":
        return Support(False, "Splash runs on macOS only")
    if platform.machine() != "arm64":
        return Support(False, "Splash needs Apple silicon")
    chip = chip_generation()
    if chip is None or chip < MIN_CHIP:
        mac = f"this Mac has an M{chip}" if chip else "this Mac's chip could not be read"
        return Support(False, f"Splash needs an Apple M{MIN_CHIP} or newer ({mac})")
    version = macos_version()
    if version is None or version < MIN_MACOS:
        have = ".".join(map(str, version)) if version else "an unknown version"
        return Support(False, f"Splash needs macOS {'.'.join(map(str, MIN_MACOS))} or later (this Mac runs {have})")
    return Support(True)


def has_brew() -> bool:
    return shutil.which("brew") is not None


# ----------------------------------------------------------------------------
# What is installed, and what is current
# ----------------------------------------------------------------------------


def installed_version() -> str | None:
    """The installed Splash version, e.g. ``"1.8.2"``; None when it isn't installed.

    A Homebrew install says so in its path (``Cellar/splash/1.8.2/bin``), which
    costs nothing; anything else is asked with ``splash --version``.
    """
    binary = shutil.which("splash")
    if binary is None:
        return None
    cellar = re.search(r"/Cellar/splash/(\d+(?:\.\d+)+)/", os.path.realpath(binary))
    if cellar:
        return cellar.group(1)
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+(?:\.\d+)+)", out or "")
    return match.group(1) if match else None


def brew_managed() -> bool:
    """True if the ``splash`` on PATH is Homebrew's — the only kind
    ``brew upgrade`` can update. The desktop app updates itself."""
    binary = shutil.which("splash")
    return bool(binary) and "/Cellar/" in os.path.realpath(binary)


def server_running_from_cellar() -> bool:
    """True if a Splash process is executing out of Homebrew's Cellar.

    Asked of the process table rather than the configured endpoint: a server
    on another port (``splash serve --port 18000``) runs from the same files,
    and an upgrade's cleanup would pull them out from under it just the same.
    """
    try:
        return subprocess.run(
            ["pgrep", "-f", "/Cellar/splash/"], capture_output=True, timeout=3, check=False
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def parse_version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def is_newer(latest: str, installed: str) -> bool:
    return parse_version(latest) > parse_version(installed)


def _cache_path() -> Path:
    from loom.core import config as cfg

    return cfg.USER_CONFIG_DIR / "splash_update_check.json"


def latest_version(*, use_cache: bool = True, refresh: bool = True, timeout: float = 3.0) -> str | None:
    """The newest Splash release tag, from GitHub; None if it can't be learnt.

    Cached for a day (half an hour after a failure) so a startup notice costs
    one request a day, not one per session. ``refresh=False`` never touches
    the network — whatever the cache last learnt, however old — which is what
    ``doctor`` wants. Never raises.
    """
    path = _cache_path()
    now = time.time()
    if use_cache or not refresh:
        try:
            cached = json.loads(path.read_text())
            ttl = CHECK_TTL if cached.get("latest") else FAILURE_TTL
            if not refresh or now - float(cached.get("checked", 0)) < ttl:
                return cached.get("latest") or None
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    if not refresh:
        return None
    from loom import __version__

    latest: str | None = None
    try:
        resp = httpx.get(
            RELEASES_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": f"loom/{__version__}"},
            timeout=timeout,
            follow_redirects=True,
        )
        resp.raise_for_status()
        tag = str(resp.json().get("tag_name") or "").lstrip("v")
        latest = tag if parse_version(tag) else None
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        latest = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"checked": now, "latest": latest}))
    except OSError:
        pass
    return latest


@dataclass(frozen=True)
class UpdateInfo:
    installed: str | None
    latest: str | None
    brew: bool  # installed through Homebrew, so `brew upgrade` can update it

    @property
    def available(self) -> bool:
        return bool(self.installed and self.latest and is_newer(self.latest, self.installed))


def update_info(*, use_cache: bool = True, refresh: bool = True) -> UpdateInfo:
    installed = installed_version()
    if installed is None:
        return UpdateInfo(None, None, False)
    return UpdateInfo(installed, latest_version(use_cache=use_cache, refresh=refresh), brew_managed())


# ----------------------------------------------------------------------------
# Doing it
# ----------------------------------------------------------------------------


def _run(console: "Console", argv: tuple[str, ...], env: dict[str, str] | None = None) -> int:
    """Run ``argv`` in this terminal, so Homebrew's own prompts reach the user."""
    try:
        return subprocess.run(list(argv), check=False, env=env).returncode
    except FileNotFoundError:
        console.print(f"[loom.bad.b]{argv[0]} not found[/loom.bad.b]")
        return 127
    except KeyboardInterrupt:
        console.print("[loom.warn]cancelled[/loom.warn]")
        return 130


def install(console: "Console") -> int:
    """``brew install incoai/tap/splash``. Returns the exit code."""
    return _run(console, INSTALL_COMMAND)


def upgrade(console: "Console", *, keep_previous: bool) -> int:
    """``brew update`` then ``brew upgrade incoai/tap/splash``.

    The refresh is what makes the tap's new formula visible at all — without
    it Homebrew answers "already installed" for a version that is out of date.
    ``keep_previous`` skips Homebrew's post-upgrade cleanup, which would
    delete the directory a running server executes from.
    """
    code = _run(console, REFRESH_COMMAND)
    if code != 0:
        return code
    env = {**os.environ, "HOMEBREW_NO_INSTALL_CLEANUP": "1"} if keep_previous else None
    return _run(console, UPGRADE_COMMAND, env=env)


def upgrade_display(*, keep_previous: bool) -> str:
    """The upgrade as one line a person could type."""
    prefix = "HOMEBREW_NO_INSTALL_CLEANUP=1 " if keep_previous else ""
    return f"{' '.join(REFRESH_COMMAND)} && {prefix}{' '.join(UPGRADE_COMMAND)}"
