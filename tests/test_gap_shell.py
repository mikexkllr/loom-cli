"""LoomShellBackend at its edges: what a kill reaches, what it must not, and
what the model is told about output it did not get in full."""

import os
import signal
import threading
import time

import pytest

pytest.importorskip("deepagents")

from loom.tools import shell

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")


def _backend(tmp_path, **kw):
    return shell.LoomShellBackend(root_dir=tmp_path, virtual_mode=True, inherit_env=True, **kw)


def _wait(until, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not until():
        if time.monotonic() > deadline:
            pytest.fail("condition never came true")
        time.sleep(0.01)


def _alive(pid: int) -> bool:
    """Running, and not merely a zombie nobody has reaped (containers)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def _pid(path) -> int:
    _wait(lambda: path.exists() and path.read_text().strip())
    return int(path.read_text())


def test_kill_running_takes_the_commands_children_with_it(tmp_path):
    out = {}
    t = threading.Thread(target=lambda: out.update(r=_backend(tmp_path).execute("sleep 60 & echo $! > pid; wait")))
    t.start()
    child = _pid(tmp_path / "pid")
    assert shell.kill_running() == 1
    t.join(5)
    assert not t.is_alive() and out["r"].exit_code != 0
    _wait(lambda: not _alive(child))


def test_kill_running_leaves_a_server_an_earlier_command_started(tmp_path):
    """`nohup server &` returned long ago: interrupting a later turn must not
    take down the service the user asked for."""
    r = _backend(tmp_path).execute("nohup sleep 60 > /dev/null 2>&1 & echo $! > pid")
    assert r.exit_code == 0
    server = _pid(tmp_path / "pid")
    try:
        assert shell.kill_running() == 0
        assert _alive(server)
    finally:
        os.kill(server, signal.SIGKILL)


def test_kill_running_stops_every_parallel_command(tmp_path):
    threads = [
        threading.Thread(target=_backend(tmp_path).execute, args=(f"touch up{i}; sleep 60",)) for i in range(3)
    ]
    for t in threads:
        t.start()
    _wait(lambda: len(list(tmp_path.glob("up*"))) == 3)
    assert shell.kill_running() == 3
    for t in threads:
        t.join(5)
    assert not any(t.is_alive() for t in threads) and not shell._running


def test_a_timed_out_command_is_forgotten(tmp_path):
    r = _backend(tmp_path).execute("sleep 60", timeout=1)
    assert r.exit_code == 124 and "nohup" in r.output
    assert shell.kill_running() == 0


def test_the_next_command_runs_normally_after_a_kill(tmp_path):
    b = _backend(tmp_path)
    t = threading.Thread(target=b.execute, args=("touch up; sleep 60",))
    t.start()
    _wait((tmp_path / "up").exists)
    shell.kill_running()
    t.join(5)
    assert b.execute("echo fine").output == "fine\n"


def test_a_command_cannot_wait_for_input(tmp_path):
    r = _backend(tmp_path).execute("cat; echo done", timeout=10)
    assert r.exit_code == 0 and r.output.strip() == "done"


@pytest.mark.parametrize("command", ["", None, 5])
def test_a_command_that_is_not_one_is_an_error_result(tmp_path, command):
    assert _backend(tmp_path).execute(command).exit_code == 1


def test_a_zero_timeout_is_refused(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        _backend(tmp_path).execute("true", timeout=0)


def test_a_project_directory_that_is_gone_is_an_error_result(tmp_path):
    root = tmp_path / "gone"
    root.mkdir()
    b = _backend(root)
    root.rmdir()
    r = b.execute("true")
    assert r.exit_code == 1 and "Error executing command" in r.output
    assert not shell._running


def test_binary_output_is_text_not_a_crash(tmp_path):
    r = _backend(tmp_path).execute(r"printf '\377\376ok'")
    assert r.exit_code == 0 and r.output.endswith("ok")


def test_long_output_says_it_was_cut_and_keeps_the_exit_code(tmp_path):
    r = _backend(tmp_path, max_output_bytes=100).execute("head -c 500 /dev/zero | tr '\\0' x; exit 3")
    assert r.truncated and "truncated at 100 bytes" in r.output
    assert r.exit_code == 3 and r.output.endswith("Exit code: 3")


def test_long_non_ascii_output_says_it_was_cut_too(tmp_path):
    (tmp_path / "f").write_text("ü" * 80, encoding="utf-8")  # 160 bytes
    r = _backend(tmp_path, max_output_bytes=100).execute("cat f")
    assert r.output.count("ü") < 80  # it was cut …
    assert r.truncated  # … and has to say so


def test_stderr_survives_a_timeout(tmp_path):
    r = _backend(tmp_path).execute("echo 'waiting for lock' >&2; sleep 60", timeout=1)
    assert r.exit_code == 124 and "waiting for lock" in r.output


@pytest.mark.skipif(shell._SHELL == "/bin/sh", reason="no bash here")
def test_commands_run_in_bash(tmp_path):
    result = _backend(tmp_path).execute("[[ a == a ]] && cat <(echo hi) &> out.txt; cat out.txt")
    assert (result.output.strip(), result.exit_code) == ("hi", 0)
