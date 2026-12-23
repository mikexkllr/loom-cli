"""A Splash server that is down, talks nonsense, wants a key, or takes too long.

Only stubs: no request, no `splash` process. Time is a fake clock."""

from types import SimpleNamespace

import httpx
import pytest


from loom.core import config as cfg
from loom.core import splash
from loom.core.config import LoomConfig

pytestmark = pytest.mark.real_splash
MODEL = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"
ENDPOINT = "http://127.0.0.1:9"


@pytest.fixture
def server(monkeypatch):
    """Routes splash's httpx.get to ``reply`` (a Response, an exception, or a callable)."""
    state = SimpleNamespace(reply=httpx.ConnectError("refused"), requests=[])

    def handler(request):
        state.requests.append(request)
        reply = state.reply(request) if callable(state.reply) else state.reply
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(splash.httpx, "get", httpx.Client(transport=httpx.MockTransport(handler)).get)
    return state


def _status():
    return splash.status(LoomConfig(splash_endpoint=ENDPOINT))


# -------------------------------------------------------------- status answers


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.Response(200, text="<html>vite</html>"),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(200, json=None),
        httpx.Response(200, json={"data": {"id": MODEL}}),
        httpx.Response(200, content=b"\xff\xfe\x00"),
    ],
    ids=["timeout", "500", "html", "list", "null", "data-object", "bytes"],
)
def test_a_garbage_answer_is_no_server(server, reply):
    server.reply = reply
    st = _status()
    assert (st.running, st.models, st.context) == (False, [], {})


def test_broken_entries_do_not_hide_the_served_model(server):
    server.reply = httpx.Response(
        200, json={"data": [None, "x", {}, {"id": 7}, {"id": ""}, {"id": MODEL, "max_model_len": "lots"}]}
    )
    st = _status()
    assert st.running and st.models == [MODEL] and st.context == {}


def test_a_malformed_endpoint_is_not_a_crash(server):
    assert not splash.status(LoomConfig(splash_endpoint="http://[::bad")).running
    assert splash.is_ready("http://[::bad") is False
    assert splash.serve_command(MODEL, "http://127.0.0.1:notaport") == ["splash", "serve", "--model", MODEL]


def test_a_server_with_a_key_answers_only_the_right_one(server, monkeypatch):
    server.reply = lambda request: (
        httpx.Response(200, json={"data": [{"id": MODEL}]})
        if request.headers["Authorization"] == "Bearer s3cret"
        else httpx.Response(401)
    )
    assert not _status().running
    monkeypatch.setenv("SPLASH_API_KEY", "s3cret")
    assert _status().models == [MODEL]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("refused"),
        httpx.Response(401),
        httpx.Response(200, text="nope"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"data": [{"id": MODEL, "reasoning": ["high"]}]}),
        httpx.Response(200, json={"data": [{"id": "another"}]}),
    ],
    ids=["down", "401", "text", "no-data", "odd-reasoning", "other-model"],
)
def test_a_model_is_still_built_when_the_server_cannot_say_its_effort(server, reply):
    pytest.importorskip("langchain_openai")
    server.reply = reply
    model = splash.chat_model(MODEL, ENDPOINT)
    assert model.model_name == MODEL and not model.reasoning_effort


# --------------------------------------------------------------------- serving


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A Mac with Splash installed; `ready_after` is when /ready turns 200."""
    m = SimpleNamespace(now=0.0, ready_after=5.0, started=[], popen_error=None, exit_code=None)
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", tmp_path / "loom-home")
    monkeypatch.setattr(splash.shutil, "which", lambda name: "/opt/bin/splash")
    monkeypatch.setattr(
        splash, "time",
        SimpleNamespace(monotonic=lambda: m.now, sleep=lambda s: setattr(m, "now", m.now + s)),
    )
    monkeypatch.setattr(splash, "is_ready", lambda endpoint, timeout=1.0: bool(m.started) and m.now >= m.ready_after)

    def popen(argv, **kw):
        if m.popen_error:
            raise m.popen_error
        m.started.append((argv, kw))
        return SimpleNamespace(poll=lambda: m.exit_code)

    monkeypatch.setattr(splash.subprocess, "Popen", popen)
    return m


def test_serve_does_not_wait_for_a_server_that_died(machine):
    machine.exit_code, machine.ready_after = 1, 999
    assert splash.serve(MODEL, "http://127.0.0.1:18123") is False
    assert machine.now == 0


def test_serve_starts_the_server_detached_and_waits_for_it(machine):
    assert splash.serve(MODEL, "http://127.0.0.1:18123") is True
    ((argv, kw),) = machine.started
    assert argv == ["/opt/bin/splash", "serve", "--model", MODEL, "--port", "18123"]
    assert kw["start_new_session"] is True  # Ctrl-C in Loom must not reach it
    assert kw["stdout"].name == splash.log_path()
    assert machine.now == 5.0


def test_serve_gives_up_waiting_but_leaves_the_server_loading(machine):
    machine.ready_after = 10_000
    assert splash.serve(MODEL, timeout=30) is False
    assert len(machine.started) == 1 and 30 <= machine.now < 35


def test_serve_does_not_start_a_second_server(machine, monkeypatch):
    monkeypatch.setattr(splash, "is_ready", lambda *a, **k: True)
    assert splash.serve(MODEL) is True and machine.started == []


def test_serve_never_starts_a_process_for_a_remote_endpoint(machine):
    assert splash.serve(MODEL, "http://192.168.1.20:8000") is False and machine.started == []


def test_serve_without_the_binary_or_with_a_broken_one_is_false(machine, monkeypatch):
    machine.popen_error = OSError("bad CPU type in executable")
    assert splash.serve(MODEL) is False
    monkeypatch.setattr(splash.shutil, "which", lambda name: None)
    assert splash.serve(MODEL) is False


def test_downloaded_is_judged_by_the_hugging_face_cache_in_use(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert not splash.is_downloaded(MODEL)
    (tmp_path / "hub" / "models--unsloth--Qwen3.8-27B-GGUF").mkdir(parents=True)
    assert splash.is_downloaded(MODEL)
    assert not splash.is_downloaded("just-a-name")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "elsewhere"))
    assert not splash.is_downloaded(MODEL)
