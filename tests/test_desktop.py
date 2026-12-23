"""Loom AI Desktop, driven the way its page drives it: HTTP to the host, a real
engine process behind it, and a stand-in for the local model server."""

import http.client
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("deepagents")

from loom.core import config as cfg
from loom.core import settings as st
from loom.desktop import catalog, engine, store
from loom.desktop import server as server_mod

MODEL = "test/stub-GGUF:Q4"


class _Model(BaseHTTPRequestHandler):
    """An OpenAI-compatible server whose answer follows from the last message."""

    seen: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": MODEL, "context_length": 64000}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, delta, finish=None):
        data = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(body)
        last = body["messages"][-1]
        text = last["content"] if isinstance(last["content"], str) else json.dumps(last["content"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self._chunk({"role": "assistant", "content": ""})
            self._chunk({"reasoning_content": "let me see"})
            if last["role"] == "user" and "make the file" in text:
                args = json.dumps({"file_path": "/hello.txt", "content": "hi\n"})
                self._chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                             "function": {"name": "write_file", "arguments": args}}]})
                self._chunk({}, "tool_calls")
            elif last["role"] == "user" and "forever" in text:
                while True:
                    self._chunk({"content": "tick "})
                    time.sleep(0.02)
            else:
                self._chunk({"content": "All "})
                self._chunk({"content": "done."})
                self._chunk({}, "stop")
            usage = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "choices": [],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


class Client:
    def __init__(self, server):
        self.server = server
        self.port = server.server_address[1]
        self.cookie = f"loom_{self.port}={server.token}"

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        sent = {"Cookie": self.cookie, "Origin": self.server.origin, **{k.replace("_", "-"): v for k, v in headers.items()}}
        conn.request(method, path, json.dumps(body) if body is not None else None, sent)
        reply = conn.getresponse()
        data = reply.read()
        conn.close()
        return reply, data

    def get(self, path):
        reply, data = self.request("GET", f"/api/{path}")
        assert reply.status == 200, data
        return json.loads(data)

    def post(self, path, **body):
        reply, data = self.request("POST", f"/api/{path}", body)
        assert reply.status == 200, data
        return json.loads(data)

    def until(self, chat_id, done, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = self.get(f"chats/{chat_id}")
            if done(snap):
                return snap
            time.sleep(0.05)
        raise AssertionError(f"timed out; last events: {snap['events'][-6:]} {snap['chat']}")


def _kinds(snap):
    return [e["type"] for e in snap["events"]]


def _turns(n):
    return lambda snap: _kinds(snap).count("turn_end") >= n and snap["chat"]["status"] == "idle"


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    _Model.seen = []
    home = tmp_path / "loomhome"
    home.mkdir()
    role = f"splash/{MODEL}"
    (home / "settings.json").write_text(json.dumps({
        "mcp_servers": {"playwright": {"command": "npx", "enabled": False}},
        "models": {
            "orchestrator": role, "advisor": role, "escalation_model": role, "cloud_fallback": role,
            "splash_endpoint": f"http://127.0.0.1:{model.server_address[1]}",
            "subagents": {r: role for r in ("explorer", "editor", "bash", "searcher", "general-purpose", "tester")},
        },
    }))
    monkeypatch.setenv("LOOM_HOME", str(home))
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", home)
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", home / "config.yaml")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", home / "settings.json")
    server = server_mod.start()
    yield Client(server)
    server.host_app.shutdown()
    server.shutdown()
    model.shutdown()


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


# ------------------------------------------------------------ whole turns


def test_a_chat_answers_remembers_and_survives_its_engine(client):
    chat = client.post("chats", kind="chat")["chat"]["id"]
    client.post(f"chats/{chat}/send", text="hello there")
    snap = client.until(chat, _turns(1))
    assert _kinds(snap) == ["user", "turn_start", "thinking", "text", "turn_end"]
    assert snap["events"][3]["delta"] == "All done."
    end = snap["events"][-1]
    assert end["status"] == "complete" and end["local"]
    assert end["receipt"]["turn"]["local_tokens"] == 105 and end["receipt"]["turn"]["cost_usd"] == 0
    assert snap["chat"]["title"] == "hello there"

    # Settings changes and idle time replace the process; the thread carries on.
    client.server.host_app.chat(chat).close()
    client.post(f"chats/{chat}/send", text="and again")
    client.until(chat, _turns(2))
    said = [m["content"] for m in _Model.seen[-1]["messages"] if m["role"] == "user"]
    assert said == ["hello there", "and again"]
    # And a relaunch of the app shows the same transcript.
    assert [e["type"] for e in store.Store().transcript(chat).events] == _kinds(client.get(f"chats/{chat}"))


def test_a_code_session_asks_before_writing_and_undo_restores(client, project):
    chat = client.post("chats", kind="code", project=str(project))["chat"]["id"]
    client.post(f"chats/{chat}/send", text="make the file")
    snap = client.until(chat, lambda s: s["approvals"])
    ask = snap["approvals"][0]
    assert ask["name"] == "write_file" and "+hi" in ask["diff"]
    assert snap["chat"]["status"] == "waiting"
    assert not (project / "hello.txt").exists()
    client.post(f"chats/{chat}/answer", id=ask["id"], choice="yes")
    snap = client.until(chat, _turns(1))
    assert (project / "hello.txt").read_text() == "hi\n"
    result = next(e for e in snap["events"] if e["type"] == "tool_result")
    assert result["id"] == "call_1" and not result["error"]
    client.post(f"chats/{chat}/undo")
    client.until(chat, lambda s: "undone" in _kinds(s))
    assert not (project / "hello.txt").exists()
    # The terminal sees the same session.
    index = json.loads((project / ".loom" / "sessions.json").read_text())
    assert [r["thread_id"] for r in index] == [snap["chat"]["thread_id"]]


def test_declining_tells_the_model_what_to_do_instead(client, project):
    chat = client.post("chats", kind="code", project=str(project))["chat"]["id"]
    client.post(f"chats/{chat}/send", text="make the file")
    ask = client.until(chat, lambda s: s["approvals"])["approvals"][0]
    client.post(f"chats/{chat}/answer", id=ask["id"], choice="no", feedback="call it bye.txt")
    client.until(chat, _turns(1))
    assert not (project / "hello.txt").exists()
    assert "call it bye.txt" in _Model.seen[-1]["messages"][-1]["content"]


def test_stop_ends_a_turn_at_once_and_the_queue_goes_on(client):
    chat = client.post("chats", kind="chat")["chat"]["id"]
    client.post(f"chats/{chat}/send", text="count forever")
    client.until(chat, lambda s: any(e["type"] == "text" for e in s["events"]))
    client.post(f"chats/{chat}/send", text="then this")
    assert client.get(f"chats/{chat}")["chat"]["queued"] == ["then this"]
    began = time.monotonic()
    client.post(f"chats/{chat}/interrupt")
    snap = client.until(chat, lambda s: "turn_end" in _kinds(s))
    assert time.monotonic() - began < 3
    assert next(e for e in snap["events"] if e["type"] == "turn_end")["status"] == "interrupted"
    snap = client.until(chat, _turns(2))
    assert snap["events"][-1]["status"] == "complete" and snap["chat"]["queued"] == []


def test_an_approval_can_be_answered_by_stopping(client, project):
    chat = client.post("chats", kind="code", project=str(project))["chat"]["id"]
    client.post(f"chats/{chat}/send", text="make the file")
    client.until(chat, lambda s: s["approvals"])
    client.post(f"chats/{chat}/interrupt")
    snap = client.until(chat, _turns(1))
    assert snap["approvals"] == [] and not (project / "hello.txt").exists()


def test_an_engine_that_dies_fails_the_turn_instead_of_hanging(client):
    chat = client.post("chats", kind="chat")["chat"]["id"]
    client.post(f"chats/{chat}/send", text="count forever")
    client.until(chat, lambda s: any(e["type"] == "text" for e in s["events"]))
    client.server.host_app.chat(chat).proc.kill()
    snap = client.until(chat, _turns(1))
    assert snap["events"][-1]["status"] == "failed"
    assert "stopped unexpectedly" in snap["events"][-2]["text"]


def test_an_image_reaches_the_model(client):
    chat = client.post("chats", kind="chat")["chat"]["id"]
    client.post(f"chats/{chat}/send", text="what is this", images=[{"mime": "image/png", "data": "iVBORw0KGgo="}])
    client.until(chat, _turns(1))
    content = _Model.seen[-1]["messages"][-1]["content"]
    assert {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}} in content


def test_a_terminal_session_opens_in_the_window(client, project):
    chat = client.post("chats", kind="code", project=str(project), options={"mode": "yolo"})["chat"]
    client.post(f"chats/{chat['id']}/send", text="make the file")
    client.until(chat["id"], _turns(1))
    client.post(f"chats/{chat['id']}/delete")  # the project's own session stays
    root = str(project.resolve())
    rows = client.get(f"terminal?project={root}")
    assert [r["thread_id"] for r in rows] == [chat["thread_id"]]
    opened = client.post("terminal", project=root, thread_id=chat["thread_id"])
    snap = client.get(f"chats/{opened['id']}")
    assert _kinds(snap) == ["user", "tool", "tool_result", "text"]
    assert snap["events"][0]["text"] == "make the file"
    client.post(f"chats/{opened['id']}/send", text="more")
    client.until(opened["id"], _turns(1))
    assert "make the file" in json.dumps(_Model.seen[-1]["messages"])


# ------------------------------------------------------------ who may talk to the host


@pytest.mark.parametrize(
    "headers",
    [{"Cookie": ""}, {"Cookie": "loom_1=x"}, {"Origin": "https://evil.example"}, {"Host": "evil.example"}],
)
def test_other_origins_are_refused(client, headers):
    reply, _ = client.request("POST", "/api/chats", {"kind": "chat"}, **headers)
    assert reply.status == 403
    assert client.get("state")["chats"] == []


def test_another_sites_page_cannot_read_either(client):
    assert client.request("GET", "/api/state", Sec_Fetch_Site="cross-site")[0].status == 403
    assert client.request("GET", "/", Cookie="")[0].status == 403


def test_the_launch_link_signs_the_window_in(client):
    reply, _ = client.request("GET", f"/?token={client.server.token}", Cookie="")
    assert reply.status == 303 and "HttpOnly; SameSite=Strict" in reply.headers["Set-Cookie"]
    assert client.request("GET", "/?token=guess", Cookie="")[0].status == 403


def test_static_files_stay_inside_the_web_folder(client):
    assert client.request("GET", "/app.js")[0].status == 200
    for path in ("/../server.py", "/%2e%2e/server.py", "/..%2fserver.py", "//etc/passwd"):
        assert client.request("GET", path)[0].status == 404


def test_a_preview_is_sandboxed(client):
    url = client.post("preview", html="<script>1</script>")["url"]
    reply, body = client.request("GET", url)
    policy = reply.headers["Content-Security-Policy"]
    assert policy.startswith("sandbox allow-scripts") and "allow-same-origin" not in policy
    assert "default-src 'none'" in policy and b"<script>" in body


def test_only_web_links_are_opened(client, monkeypatch):
    opened = []
    monkeypatch.setattr(server_mod.webbrowser, "open", opened.append)
    assert client.request("POST", "/api/open", {"url": "file:///etc/passwd"})[0].status == 400
    client.post("open", url="https://example.com")
    assert opened == ["https://example.com"]


# ------------------------------------------------------------ settings


def test_a_key_can_be_set_but_never_read_back(client):
    client.post("settings", key="env:OPENAI_API_KEY", value="sk-very-secret")
    view = client.get("settings")
    assert "sk-very-secret" not in json.dumps(view)
    key = next(k for p in view["providers"] for k in p["keys"] if k["key"] == "OPENAI_API_KEY")
    assert key["set"]
    if os.name == "posix":
        assert st.USER_SETTINGS_PATH.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "key", ["permissions.deny", "hooks.stop", "env:PATH", "mcp_servers.x.command", "mcp:nope", "role:nobody", "ui.theme"]
)
def test_the_page_cannot_change_what_may_run(client, key):
    before = st.USER_SETTINGS_PATH.read_text()
    assert client.request("POST", "/api/settings", {"key": key, "value": "x"})[0].status == 400
    assert st.USER_SETTINGS_PATH.read_text() == before


@pytest.mark.real_splash  # the fixture's stub server, not this machine's
def test_models_lists_what_the_local_server_has(client):
    listing = client.get("models")
    row = next(m for m in listing["models"] if m["id"] == f"splash/{MODEL}")
    assert row["local"] and row["effort"]
    assert listing["default"] == f"splash/{MODEL}"


def test_changes_shows_uncommitted_work(client, project):
    root = client.server.host_app.store.add_project(str(project))
    assert client.get(f"changes?project={root}")["git"] is False
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], cwd=project, check=True)
    (project / "a.txt").write_text("one\n")
    subprocess.run([*git, "add", "."], cwd=project, check=True)
    subprocess.run([*git, "commit", "-qm", "x"], cwd=project, check=True)
    (project / "a.txt").write_text("two\n")
    (project / "b.txt").write_text("new\n")
    seen = client.get(f"changes?project={root}")
    assert "-one\n+two" in seen["diff"] and "b.txt" in seen["untracked"]
    assert client.get(f"files?project={root}&q=a.t") == ["a.txt"]
    assert client.request("GET", "/api/changes?project=/etc")[0].status == 404


# ------------------------------------------------------------ pieces


def test_local_only_pins_the_picked_model(tmp_path):
    options = engine.Options.parse({"model": "splash/a/b:Q4", "local_only": True})
    s = engine.DesktopSession(st.load_settings(tmp_path), str(tmp_path), options, lambda e: None)
    assert s._orchestrator_model() == "splash/a/b:Q4"


def test_a_local_only_chat_has_no_way_out(tmp_path, monkeypatch):
    from loom.core import orchestrator
    from loom.desktop.chat import build_chat

    monkeypatch.setattr(orchestrator, "_require_local", lambda *a, **k: None)
    settings = st.load_settings(tmp_path)
    settings.models.orchestrator = "claude-sonnet-5"
    bundle = build_chat(settings, None, local_only=True)
    assert settings.models.is_local(bundle.model_string)
    assert bundle.agent.nodes["tools"].bound.tools_by_name == {}
    settings.models.subagents = {"general-purpose": "claude-sonnet-5"}
    with pytest.raises(RuntimeError, match="no local model"):
        build_chat(settings, None, local_only=True)


def test_bad_options_are_refused_before_they_are_stored(client):
    assert client.request("POST", "/api/chats", {"kind": "chat", "options": {"mode": "root"}})[0].status == 400
    assert client.request("POST", "/api/chats", {"kind": "code", "project": "/no/such/dir"})[0].status == 400
    assert client.get("state")["chats"] == []


def test_a_transcript_cut_off_by_a_crash_still_opens(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "user", "text": "hi"}\n{"type": "te')
    assert store.Transcript(path).events == [{"type": "user", "text": "hi"}]


def test_typed_text_is_found_behind_the_project_memory():
    raw = "[Project memory — A.md]\nrules\n\n[Repo map]\n3 files\n\nfix the login\n\nit breaks"
    assert store._typed(raw, "fix the login it breaks") == "fix the login\n\nit breaks"
    assert store._typed("plain", "plain") == "plain"


def test_only_one_window_owns_the_chats(client):
    from loom.desktop import app

    held = app._lock()
    with pytest.raises(app.AlreadyOpen):
        app._lock()
    held.close()
    app._lock().close()


def test_starting_a_cloud_model_locally_is_refused(client):
    with pytest.raises(ValueError, match="does not run on this machine"):
        catalog.start_local("claude-sonnet-5")
