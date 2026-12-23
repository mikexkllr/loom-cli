"""Ctrl-C ends what the turn is doing, wherever that is happening: LangGraph
waits for its workers while the KeyboardInterrupt passes through it, so work
that is only cancelled afterwards is waited out instead."""

import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from rich.console import Console

from loom.core.cancel import TurnCancel
from loom.tools import shell
from loom.ui import render
from loom.ui.repl import _stop_on_interrupt

posix = pytest.mark.skipif(os.name != "posix", reason="posix signals and ptys")


@posix
def test_ctrl_c_kills_the_command_the_unwinding_stream_waits_for(tmp_path):
    cancel = TurnCancel()
    backend = shell.LoomShellBackend(root_dir=tmp_path, virtual_mode=True, inherit_env=True)
    threading.Timer(0.7, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    before, started = signal.getsignal(signal.SIGINT), time.time()
    with pytest.raises(KeyboardInterrupt), _stop_on_interrupt(cancel):
        with ThreadPoolExecutor() as workers:  # waits on exit, as LangGraph does
            workers.submit(backend.execute, "sleep 20")
            time.sleep(20)
    assert time.time() - started < 10
    assert cancel.cancelled and signal.getsignal(signal.SIGINT) is before


_ASK = """
import sys, threading, time
from loom.ui import render
from rich.console import Console
stop = threading.Event()
def ask():
    try: print("answer", render.ask(Console(), "", options=["1", "2"], default="1", stopped=stop.is_set))
    except (EOFError, KeyboardInterrupt) as exc: print("ended", type(exc).__name__)
t = threading.Thread(target=ask); t.start()
if sys.argv[1] == "stop": time.sleep(0.5); stop.set()
t.join(8); print("alive", t.is_alive(), flush=True)
"""


@posix
@pytest.mark.parametrize(
    ("how", "typed", "expected"),
    [("stop", b"", "ended KeyboardInterrupt"), ("type", b"2\n", "answer 2"), ("type", b"\n", "answer 1"), ("type", b"\x04", "ended EOFError")],
)
def test_an_approval_prompt_can_be_walked_away_from(how, typed, expected):
    import pty

    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, "-c", _ASK, how], stdin=slave, stdout=subprocess.PIPE, text=True)
    os.write(master, typed)
    out, _ = proc.communicate(timeout=30)
    os.close(master)
    os.close(slave)
    assert expected in out and "alive False" in out


def test_without_a_terminal_the_prompt_is_the_plain_one(monkeypatch):
    seen = {}
    monkeypatch.setattr("rich.prompt.Prompt.ask", staticmethod(lambda *a, **k: seen.update(k) or "1"))
    monkeypatch.setattr(sys, "stdin", open(os.devnull))
    assert render.ask(Console(), "", stopped=lambda: False) == "1" and seen["stream"] is None
