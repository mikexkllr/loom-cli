"""Self-update against a fake GitHub: whatever goes wrong before the swap, the
installed binary stays the one that works and nothing is left lying next to it.

httpx is real down to the transport, which is a MockTransport; exec, exit and
the Windows helper are stubbed, so no test can replace or leave this process.
"""

import hashlib
import io
import os
import sys

import httpx
import pytest


from rich.console import Console
from typer.testing import CliRunner

import loom.cli.main as main_mod
from loom.core import update

OLD, NEW = b"the old build", b"the new build" * 1000
ASSET = "loom-linux-x64"


class _Left(BaseException):
    """What exec/exit do instead of leaving the process."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def github(monkeypatch):
    """Routes httpx to ``handler(request)``; tests set ``serve[path] = response``."""
    serve: dict = {}

    def handler(request):
        reply = serve.get(request.url.path.rsplit("/", 1)[1], httpx.Response(404))
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(update.httpx, "get", client.get)
    monkeypatch.setattr(update.httpx, "stream", client.stream)
    return serve


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A frozen Linux install at tmp_path/bin/loom."""
    binary = tmp_path / "bin" / "loom"
    binary.parent.mkdir()
    binary.write_bytes(OLD)
    left = []

    def leave(kind):
        def go(*args):
            left.append((kind, *args))
            raise _Left

        return go

    monkeypatch.setattr(sys, "executable", str(binary))
    monkeypatch.setattr(update.os, "_exit", leave("exit"))
    monkeypatch.setattr(update.os, "execve", leave("exec"))
    monkeypatch.setattr(update.subprocess, "Popen", lambda *a, **k: pytest.fail("started a process"))
    monkeypatch.setattr(update.platform, "system", lambda: "Linux")
    monkeypatch.setattr(update.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(update, "CACHE_PATH", tmp_path / "update_check.json")
    monkeypatch.setattr(update, "is_frozen", lambda: True)
    return binary, left


def _check(expected=NEW):
    return update.UpdateCheck(asset=ASSET, current_sha256=_sha(OLD), latest_sha256=_sha(expected))


def _console():
    return Console(file=io.StringIO(), width=200)


def _only_the_old_binary(binary):
    assert binary.read_bytes() == OLD
    assert [p.name for p in binary.parent.iterdir()] == ["loom"]


APPLY = [
    pytest.param(lambda r, c: update.apply(r, console=c), id="apply"),
    pytest.param(lambda r, c: update.apply_and_relaunch(r, console=c, argv=["-c"]), id="relaunch"),
]


class _DiesMidway(httpx.SyncByteStream):
    def __init__(self, exc):
        self.exc = exc

    def __iter__(self):
        yield NEW[:100]
        raise self.exc


# ---------------------------------------------------------------- the download


@pytest.mark.parametrize("apply", APPLY)
def test_a_verified_download_becomes_the_executable(installed, github, apply):
    binary, left = installed
    github[ASSET] = httpx.Response(200, content=NEW)
    with pytest.raises(_Left):
        apply(_check(), _console())
    assert binary.read_bytes() == NEW
    assert os.access(binary, os.X_OK)
    assert [p.name for p in binary.parent.iterdir()] == ["loom"]
    assert len(left) == 1
    if left[0][0] == "exec":
        assert left[0][1:3] == (str(binary), [str(binary), "-c"])


@pytest.mark.parametrize("apply", APPLY)
def test_a_checksum_mismatch_replaces_nothing(installed, github, apply):
    binary, left = installed
    github[ASSET] = httpx.Response(200, content=b"not what was published")
    with pytest.raises(RuntimeError, match="checksum mismatch.*nothing replaced"):
        apply(_check(), _console())
    _only_the_old_binary(binary)
    assert left == []


@pytest.mark.parametrize("apply", APPLY)
@pytest.mark.parametrize("exc", [httpx.ReadError("connection reset"), KeyboardInterrupt()], ids=["reset", "ctrl-c"])
def test_an_interrupted_download_leaves_no_trace(installed, github, apply, exc):
    binary, left = installed
    github[ASSET] = httpx.Response(200, stream=_DiesMidway(exc))
    with pytest.raises(type(exc)):
        apply(_check(), _console())
    _only_the_old_binary(binary)
    assert left == []


def test_a_release_without_this_asset_is_an_error_not_a_binary(installed, github):
    binary, _ = installed
    github[ASSET] = httpx.Response(404, content=b"Not Found")
    with pytest.raises(httpx.HTTPStatusError):
        update.apply(_check(), console=_console())
    _only_the_old_binary(binary)


def test_an_unwritable_install_directory_says_what_to_do(installed, github, monkeypatch):
    binary, _ = installed

    def refuse(**kw):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(update.tempfile, "mkstemp", refuse)
    with pytest.raises(RuntimeError, match="can't write to .*user-writable"):
        update.apply(_check(), console=_console())
    _only_the_old_binary(binary)


# -------------------------------------------------------------------- the swap


def _swap_fails(monkeypatch):
    def refuse(src, dst):
        raise PermissionError(1, "Operation not permitted", str(dst))

    monkeypatch.setattr(update.os, "replace", refuse)


def test_a_failed_swap_on_relaunch_keeps_the_old_binary_and_cleans_up(installed, github, monkeypatch):
    binary, left = installed
    github[ASSET] = httpx.Response(200, content=NEW)
    _swap_fails(monkeypatch)
    with pytest.raises(PermissionError):
        update.apply_and_relaunch(_check(), console=_console(), argv=[])
    _only_the_old_binary(binary)
    assert left == []


def test_a_failed_swap_on_update_keeps_the_old_binary(installed, github, monkeypatch):
    binary, left = installed
    github[ASSET] = httpx.Response(200, content=NEW)
    _swap_fails(monkeypatch)
    with pytest.raises(PermissionError):
        update.apply(_check(), console=_console())
    assert binary.read_bytes() == OLD
    assert left == []


def test_a_failed_swap_on_update_leaves_no_download_behind(installed, github, monkeypatch):
    binary, _ = installed
    github[ASSET] = httpx.Response(200, content=NEW)
    _swap_fails(monkeypatch)
    with pytest.raises(PermissionError):
        update.apply(_check(), console=_console())
    _only_the_old_binary(binary)


def test_windows_never_touches_the_locked_exe(installed, github, monkeypatch):
    """The running .exe is locked: the verified file waits next to it and a
    detached helper moves it into place."""
    binary, left = installed
    scheduled = []
    monkeypatch.setattr(update.platform, "system", lambda: "Windows")
    monkeypatch.setattr(update, "_schedule_windows_swap", lambda new, old: scheduled.append((new.read_bytes(), old)))
    github[ASSET] = httpx.Response(200, content=NEW)
    console = _console()
    update.apply(_check(), console=console)
    assert scheduled == [(NEW, binary)]
    assert binary.read_bytes() == OLD and left == []
    assert "after loom exits" in console.file.getvalue()


def test_a_windows_relaunch_passes_on_the_new_builds_exit_code(installed, github, monkeypatch):
    binary, _ = installed
    started = []

    class _Child:
        def __init__(self, argv):
            started.append(argv)

        def wait(self):
            return 7

    monkeypatch.setattr(update.platform, "system", lambda: "Windows")
    monkeypatch.setattr(update, "_schedule_windows_swap", lambda new, old: None)
    monkeypatch.setattr(update.subprocess, "Popen", _Child)
    github[ASSET] = httpx.Response(200, content=NEW)
    with pytest.raises(SystemExit) as exc:
        update.apply_and_relaunch(_check(), console=_console(), argv=["fix it"])
    assert exc.value.code == 7
    assert started[0][1:] == ["fix it"] and started[0][0] != str(binary)


# ------------------------------------------------------------------- the check


def test_check_reads_this_platforms_line_of_the_published_checksums(installed, github):
    github["checksums.txt"] = httpx.Response(
        200, text=f"{'0' * 64}  loom-macos-arm64\n\ngarbage\n{_sha(OLD)} *{ASSET}\n"
    )
    assert update.check().up_to_date


def test_check_refuses_a_release_with_no_checksum_for_this_platform(installed, github):
    github["checksums.txt"] = httpx.Response(200, text=f"{_sha(NEW)}  loom-macos-arm64\n")
    with pytest.raises(RuntimeError, match=f"no checksum published for {ASSET}"):
        update.check()
    # At startup the same release is silence, not an error.
    assert update.check_for_startup() is None


@pytest.mark.parametrize("cache", ["{not json", "[]", '"x"', '{"asset": "loom-linux-x64", "failed_at": "soon"}'])
def test_a_corrupt_check_cache_never_stops_a_start(installed, github, cache):
    update.CACHE_PATH.write_text(cache)
    github["checksums.txt"] = httpx.Response(200, text=f"{_sha(NEW)}  {ASSET}\n")
    update.check_for_startup()  # must not raise


@pytest.mark.parametrize(
    ("system", "machine", "asset"),
    [
        ("Darwin", "arm64", "loom-macos-arm64"),
        ("Darwin", "x86_64", "loom-macos-x64"),
        ("Linux", "aarch64", "loom-linux-arm64"),
        ("Windows", "AMD64", "loom-windows-x64.exe"),
    ],
)
def test_asset_names_match_what_the_release_workflow_publishes(monkeypatch, system, machine, asset):
    monkeypatch.setattr(update.platform, "system", lambda: system)
    monkeypatch.setattr(update.platform, "machine", lambda: machine)
    assert update.asset_name() == asset


# ---------------------------------------------------------------- `loom update`


@pytest.fixture
def loom_update(installed, monkeypatch):
    monkeypatch.setattr(main_mod, "_update_splash", lambda: None)
    return lambda: CliRunner().invoke(main_mod.app, ["update"])


def test_loom_update_says_when_there_is_nothing_to_do(installed, github, loom_update):
    github["checksums.txt"] = httpx.Response(200, text=f"{_sha(OLD)}  {ASSET}\n")
    result = loom_update()
    assert result.exit_code == 0 and "up to date" in result.output
    _only_the_old_binary(installed[0])


def test_loom_update_offline_exits_1(installed, github, loom_update):
    github["checksums.txt"] = httpx.ConnectError("offline [/x]")
    result = loom_update()
    assert result.exit_code == 1 and "update check failed" in result.output


def test_loom_update_with_a_corrupt_download_exits_1(installed, github, loom_update):
    github["checksums.txt"] = httpx.Response(200, text=f"{_sha(NEW)}  {ASSET}\n")
    github[ASSET] = httpx.Response(200, content=b"truncated")
    result = loom_update()
    assert result.exit_code == 1 and "update failed" in result.output
    _only_the_old_binary(installed[0])


def test_a_failed_update_at_startup_carries_on_with_the_old_build(monkeypatch, capsys):
    monkeypatch.setattr(update, "check_for_startup", _check)
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr(main_mod.render, "confirm", lambda *a, **k: True)

    def fail(*a, **k):
        raise RuntimeError("checksum mismatch")

    monkeypatch.setattr(update, "apply_and_relaunch", fail)
    main_mod._maybe_offer_update()
    out = " ".join(capsys.readouterr().out.split())
    assert "checksum mismatch" in out and "continuing with the current version" in out
