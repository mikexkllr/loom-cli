"""The desktop host's edges: who may talk to it, what it never says, and what
it does when an engine, a folder or a local model server misbehaves.

The engine here is a few scripted lines of Python, so these tests are about the
host alone; tests/test_desktop.py drives the real engine.
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import pytest

pytest.importorskip("deepagents")

from loom.core import config as cfg
from loom.core import providers
from loom.core import settings as st
from loom.desktop import catalog, store
from loom.desktop import server as server_mod

# What a message says decides what the engine does with it.
ENGINE = r'''
import json, os, sys, time

options, text = json.loads(sys.argv[1]), ""

def emit(type, **fields):
    print(json.dumps({"type": type, **fields}), flush=True)

emit("ready")
print("a library printed this", flush=True)
for line in sys.stdin:
    cmd = json.loads(line)
    op, text = cmd["op"], cmd.get("text", "")
    if op == "send":
        emit("turn_start", pid=os.getpid(), options=options)
        emit("text", agent="", delta="re: ")
        emit("text", agent="", delta=text)
        if text == "die":
            print("Traceback: out of memory", file=sys.stderr, flush=True)
            sys.exit(3)
        if text == "ask":
            emit("approval", id="a1", name="execute", args={"command": "ls"})
        elif text not in ("hold", "linger"):
            emit("turn_end", status="complete")
    elif op == "answer":
        emit("approval_done", id=cmd["id"], choice=cmd["choice"])
        emit("turn_end", status="complete")
    elif op == "interrupt":
        emit("turn_end", status="interrupted")
    elif op == "compact":
        emit("compacted", ok=True, thread_id="t-after", summary="what was said")
if text == "linger":  # told to leave in the middle of a turn, and still talking
    while not os.path.exists(sys.argv[0] + ".go"):
        time.sleep(0.01)
    emit("tool_result", id="c1", name="read_file", text="late")
    emit("turn_end", status="interrupted")
'''


class Client:
    def __init__(self, server):
        self.server, self.host = server, server.host_app
        self.port = server.server_address[1]
        self.cookie = f"loom_{self.port}={server.token}"

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        sent = {"Cookie": self.cookie, "Origin": self.server.origin}
        sent |= {k.replace("_", "-"): v for k, v in headers.items()}
        raw = body if isinstance(body, bytes | None) else json.dumps(body).encode()
        try:
            conn.request(method, path, raw, {k: v for k, v in sent.items() if v is not None})
            reply = conn.getresponse()
            return reply, reply.read()
        finally:
            conn.close()

    def status(self, method, path, body=None, **headers):
        return self.request(method, path, body, **headers)[0].status

    def get(self, path):
        reply, data = self.request("GET", f"/api/{path}")
        assert reply.status == 200, data
        return json.loads(data)

    def post(self, path, /, **body):
        reply, data = self.request("POST", f"/api/{path}", body)
        assert reply.status == 200, data
        return json.loads(data)

    def raw(self, *lines, timeout=5):
        """The status line answering a request written by hand."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as sock:
            sock.sendall("\r\n".join([*lines, "", ""]).encode("latin-1"))
            return sock.makefile("rb").readline().decode()

    def chat(self, **body):
        return self.post("chats", **{"kind": "chat", **body})["chat"]["id"]

    def until(self, chat_id, done):
        return until(lambda: self.get(f"chats/{chat_id}"), done)

    def say(self, chat_id, text):
        """Send, and wait for the answer to be over."""
        before = ends(self.get(f"chats/{chat_id}"))
        self.post(f"chats/{chat_id}/send", text=text)
        return self.until(chat_id, lambda s: ends(s) > before and s["chat"]["status"] == "idle")


class Events:
    """An open window: the page's EventSource."""

    def __init__(self, client):
        self.conn = http.client.HTTPConnection("127.0.0.1", client.port, timeout=10)
        self.conn.request("GET", "/api/events", headers={"Cookie": client.cookie})
        self.reply = self.conn.getresponse()
        assert self.reply.readline() == b": open\n"

    def next(self):
        while not (line := self.reply.readline()).startswith(b"data: "):
            assert line, "the stream ended"
        return json.loads(line[6:])

    def through(self, kind, chat):
        """Everything up to and including ``chat``'s next event of ``kind``."""
        seen = [self.next()]
        while (seen[-1]["chat"], seen[-1]["event"]["type"]) != (chat, kind):
            seen.append(self.next())
        return seen

    def close(self):
        self.reply.close()
        self.conn.close()


def until(look, done, timeout=10):
    deadline = time.monotonic() + timeout
    while not done(seen := look()):
        assert time.monotonic() < deadline, f"timed out at {seen}"
        time.sleep(0.01)
    return seen


def of(snap, kind):
    return [e for e in snap["events"] if e["type"] == kind]


def ends(snap):
    return len(of(snap, "turn_end"))


def pids(snap):
    return [e["pid"] for e in of(snap, "turn_start")]


@pytest.fixture
def loom_home(tmp_path, monkeypatch):
    """An empty Loom home, no provider keys, local servers on a closed port."""
    home = tmp_path / "loomhome"
    home.mkdir()
    monkeypatch.setenv("LOOM_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "USER_CONFIG_DIR", home)
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", home / "config.yaml")
    monkeypatch.setattr(st, "USER_SETTINGS_PATH", home / "settings.json")
    for key in catalog._credential_keys():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(catalog, "_live", {})
    monkeypatch.setattr(catalog, "_starting", {})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{sock.getsockname()[1]}"
    write_settings(home, models={"splash_endpoint": closed, "ollama_endpoint": closed})
    return home


def write_settings(home, **values):
    path = home / "settings.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **values}))


@pytest.fixture
def client(loom_home, tmp_path, monkeypatch):
    script = tmp_path / "engine.py"
    script.write_text(ENGINE)
    monkeypatch.setattr(
        server_mod, "engine_argv", lambda root, options: [sys.executable, "-I", "-S", str(script), json.dumps(options)]
    )
    server = server_mod.Server(server_mod.Host())
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield Client(server)
    server.host_app.shutdown()
    server.shutdown()
    server.server_close()


@pytest.fixture
def project(client, tmp_path):
    folder = tmp_path / "proj"
    folder.mkdir()
    return type(folder)(client.post("projects/add", path=str(folder))["path"])


@pytest.fixture
def git(project, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def run(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=project, check=True,
                       capture_output=True)

    run("init", "-q", "-b", "trunk")
    return run


# ------------------------------------------------------------ who may talk to the host

ROUTES = [
    ("GET", "/"), ("GET", "/app.js"), ("GET", "/api/state"), ("GET", "/api/events"), ("GET", "/api/settings"),
    ("GET", "/api/models"), ("GET", "/api/files"), ("GET", "/api/changes"), ("GET", "/api/terminal"),
    ("GET", "/api/chats/x"), ("GET", "/preview/x"), ("GET", "/nowhere"), ("POST", "/api/settings"),
    ("POST", "/api/projects/add"), ("POST", "/api/open"), ("POST", "/api/local/start"), ("POST", "/nowhere"),
]


@pytest.mark.parametrize("method, path", ROUTES)
def test_every_route_needs_the_token(client, method, path):
    body = {} if method == "POST" else None
    assert client.status(method, path, body, Cookie=None) == 403
    wrong = f"loom_{client.port}={'x' * len(client.server.token)}"
    assert client.status(method, path, body, Cookie=wrong) == 403


@pytest.mark.parametrize("host", ["rebound.example:{port}", "127.0.0.1", "127.0.0.1:1", "127.0.0.1.evil.example:{port}", ""])
def test_a_rebound_name_gets_nothing_even_with_the_token(client, host):
    host = host.format(port=client.port)
    assert client.status("GET", "/api/state", Host=host) == 403
    reply, _ = client.request("GET", f"/?token={client.server.token}", Host=host, Cookie=None)
    assert reply.status == 403 and "Set-Cookie" not in reply.headers


def test_a_request_without_a_host_is_refused(client):
    assert " 403 " in client.raw("GET /api/state HTTP/1.1", f"Cookie: {client.cookie}")


@pytest.mark.parametrize("origin", [None, "null", "http://127.0.0.1", "http://127.0.0.1:1", "https://127.0.0.1:{port}"])
def test_a_write_needs_our_own_origin(client, project, origin):
    origin = origin and origin.format(port=client.port)
    assert client.status("POST", "/api/projects/remove", {"path": str(project)}, Origin=origin) == 403
    assert client.get("state")["projects"] == [str(project)]


def test_a_preflight_grants_no_other_site_anything(client):
    reply, _ = client.request("OPTIONS", "/api/settings", Origin="https://evil.example",
                              Access_Control_Request_Method="POST")
    assert reply.status == 501
    assert not [h for h in reply.headers if h.lower().startswith("access-control")]


@pytest.mark.parametrize("site", ["same-site", "cross-site"])
def test_another_page_on_this_machine_cannot_listen(client, site):
    # Another port on 127.0.0.1 is "same-site", and the cookie is sent along.
    assert client.status("GET", "/api/events", Sec_Fetch_Site=site) == 403


@pytest.mark.parametrize("path, cookie", [("/?token=%C3%A4", ""), ("/api/state", "loom_{port}=\xe4")])
def test_a_token_that_is_not_ascii_is_simply_wrong(client, path, cookie):
    assert client.status("GET", path, Cookie=cookie.format(port=client.port)) == 403


def test_the_page_may_load_only_from_here(client):
    reply, _ = client.request("GET", "/")
    policy = dict(rule.strip().split(" ", 1) for rule in reply.headers["Content-Security-Policy"].split(";"))
    assert policy["default-src"] == policy["frame-ancestors"] == policy["base-uri"] == "'none'"
    assert policy["script-src"] == policy["connect-src"] == "'self'"
    assert reply.headers["X-Content-Type-Options"] == "nosniff"
    assert reply.headers["Referrer-Policy"] == "no-referrer"


# ------------------------------------------------------------ requests nobody should send


def test_static_paths_cannot_leave_the_web_folder(client, tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    (web / "ok.txt").write_text("fine")
    (tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "web-too").mkdir()
    (tmp_path / "web-too" / "secret.txt").write_text("secret")
    (web / "link.txt").symlink_to(tmp_path / "secret.txt")
    (web / "dir").symlink_to(tmp_path)
    monkeypatch.setattr(server_mod, "WEB", web)
    assert client.request("GET", "/ok.txt")[1] == b"fine"
    for path in ("/link.txt", "/dir/secret.txt", "/../secret.txt", "/../web-too/secret.txt", "/%2e%2e/secret.txt",
                 "/..%5csecret.txt", quote(f"/{tmp_path}/secret.txt"), f"/{tmp_path}/secret.txt", "/dir", "/%00"):
        reply, body = client.request("GET", path)
        assert reply.status == 404 and b'"secret"' not in body, path


@pytest.mark.parametrize("path", ["/api", "/api/nope", "/api/chats", "/api/chats/a/b", "/preview/nope", "/api/state/x"])
def test_unknown_addresses_are_not_found(client, path):
    assert client.status("GET", path) == 404


@pytest.mark.parametrize("action", ["send", "warm", "interrupt", "options", "rename", "undo", "delete"])
def test_a_chat_that_is_gone_is_not_found(client, action):
    chat = client.chat()
    client.post(f"chats/{chat}/delete")
    assert client.status("GET", f"/api/chats/{chat}") == 404
    assert client.status("POST", f"/api/chats/{chat}/{action}", {"text": "x", "title": "x"}) == 404
    assert client.get("state")["chats"] == []


def test_an_unknown_action_leaves_the_chat_alone(client):
    chat = client.chat()
    assert client.status("POST", f"/api/chats/{chat}/explode", {}) == 404
    assert client.get(f"chats/{chat}")["events"] == []


@pytest.mark.parametrize("body", [b"{", b"[]", b'"text"', b"\xff\xfe", b"null"])
def test_a_body_that_is_no_object_is_refused(client, body):
    assert client.status("POST", "/api/chats", body) == 400
    assert client.get("state")["chats"] == []


def test_a_body_too_large_is_refused_before_it_is_read(client):
    head = ["POST /api/prefs HTTP/1.1", f"Host: 127.0.0.1:{client.port}", f"Cookie: {client.cookie}",
            f"Origin: {client.server.origin}"]
    assert " 413 " in client.raw(*head, f"Content-Length: {server_mod._MAX_BODY + 1}")
    assert " 400 " in client.raw(*head, "Content-Length: many")


def test_a_negative_length_does_not_hold_a_thread(client):
    answer = client.raw("POST /api/prefs HTTP/1.1", f"Host: 127.0.0.1:{client.port}", f"Cookie: {client.cookie}",
                        f"Origin: {client.server.origin}", "Content-Length: -1", timeout=0.5)
    assert " 400 " in answer


@pytest.mark.parametrize("path, body", [
    ("/api/chats", {"kind": "chat", "options": "yolo"}),
    ("/api/chats", {"kind": "code", "project": 5}),
    ("/api/chats/{chat}/send", {"text": "x", "images": ["a"]}),
    ("/api/chats/{chat}/unqueue", {"index": None}),
])
def test_a_field_of_the_wrong_type_is_a_bad_request(client, path, body):
    assert client.status("POST", path.format(chat=client.chat()), body) == 400


@pytest.mark.parametrize("url", ["javascript:alert(1)", "/etc/passwd", "vscode://x", "FILE:///etc/passwd", ""])
def test_nothing_but_web_links_reaches_the_system(client, monkeypatch, url):
    opened = []
    monkeypatch.setattr(server_mod.webbrowser, "open", opened.append)
    assert client.status("POST", "/api/open", {"url": url}) == 400
    assert opened == []


def test_only_the_newest_previews_are_kept(client):
    urls = [client.post("preview", html=f"<p>{n}")["url"] for n in range(21)]
    assert client.status("GET", urls[0]) == 404
    assert client.request("GET", urls[-1])[1] == b"<p>20"
    assert client.status("GET", urls[-1], Cookie=None) == 403


def test_preferences_cannot_smuggle_in_a_project(client):
    client.post("prefs", theme="dark", projects=["/etc"], other=1)
    state = client.get("state")
    assert state["prefs"] == {"theme": "dark"} and state["projects"] == []
    assert client.status("GET", "/api/changes?project=/etc") == 404


# ------------------------------------------------------------ secrets


def everything(client, chat):
    paths = ["state", "settings", "models", f"chats/{chat}"]
    return "\n".join(client.request("GET", f"/api/{p}")[1].decode() for p in paths)


def test_no_response_carries_a_key(client, loom_home, monkeypatch):
    monkeypatch.setattr(providers, "is_available", lambda pid: False)  # so no provider is asked for its models
    keys = list(catalog._credential_keys())
    env = {key: f"HUSH-file-{key}" for key in keys[::2]}
    for key in keys[1::2]:
        monkeypatch.setenv(key, f"HUSH-env-{key}")
    write_settings(
        loom_home, env={**env, "MY_OWN_TOKEN": "HUSH-custom"},
        mcp_servers={"gh": {"command": "npx", "args": ["server"], "env": {"GITHUB_TOKEN": "HUSH-mcp"}}},
    )
    chat = client.chat()
    client.say(chat, "hi")
    assert "HUSH" not in everything(client, chat)
    view = client.get("settings")
    assert all(k["set"] for p in view["providers"] for k in p["keys"]) and view["search"]["set"]
    assert {"name": "gh", "enabled": True, "target": "npx"} in view["mcp"]


@pytest.mark.parametrize("server", [
    {"command": "npx", "args": ["server", "--api-key", "HUSH"]},
    {"command": "npx", "args": ["server", "--api-key=HUSH"]},
    {"transport": "sse", "url": "https://mcp.example/sse?api_key=HUSH"},
    {"transport": "sse", "url": "https://user:HUSH@mcp.example/sse"},
])
def test_a_key_in_an_mcp_servers_address_stays_here(client, loom_home, server):
    write_settings(loom_home, mcp_servers={"x": server})
    assert "HUSH" not in json.dumps(client.get("settings"))


@pytest.mark.parametrize("env", ["OPENAI_API_KEY=HUSH", {"OPENAI_API_KEY": ["HUSH"]}])
def test_an_error_about_a_broken_settings_file_does_not_quote_a_key(client, loom_home, env):
    write_settings(loom_home, env=env)
    reply, body = client.request("GET", "/api/settings")
    assert reply.status >= 400 and b"HUSH" not in body


def test_a_key_can_be_taken_back(client):
    def is_set():
        return next(k["set"] for p in client.get("settings")["providers"] for k in p["keys"] if k["key"] == "OPENAI_API_KEY")

    client.post("settings", key="env:OPENAI_API_KEY", value="sk-x")
    assert is_set()
    client.post("settings", key="env:OPENAI_API_KEY", value="")
    assert not is_set()


@pytest.mark.parametrize("key, value", [
    ("env.OPENAI_API_KEY", "x"), ("env:LD_PRELOAD", "x"), ("env:OPENAI_API_KEY.x", "x"), ("mcp_servers.gh.enabled", "true"),
    ("mcp:gh.command", "sh"), ("mcp:evil", "true"), ("role:editor.x", "x"), ("models.subagents.editor", "x"),
    ("permissions.allow", "execute(*)"), ("permissions:default_mode", "yolo"), ("", "x"),
    ("models.effort", "ludicrous"), ("permissions.default_mode", "root"), ("role:editor", ""), ("models.splash_endpoint", ""),
])
def test_a_setting_the_window_does_not_offer_is_refused(client, loom_home, key, value):
    write_settings(loom_home, mcp_servers={"gh": {"command": "npx", "enabled": False}})
    before = st.USER_SETTINGS_PATH.read_bytes()
    assert client.status("POST", "/api/settings", {"key": key, "value": value}) == 400
    assert st.USER_SETTINGS_PATH.read_bytes() == before


def test_the_settings_the_window_offers_are_saved(client, loom_home):
    write_settings(loom_home, mcp_servers={"gh": {"command": "npx", "enabled": False}})

    def gh_is_on():
        return next(m["enabled"] for m in client.get("settings")["mcp"] if m["name"] == "gh")

    client.post("settings", key="role:orchestrator", value="splash/a/b:Q4")
    client.post("settings", key="role:editor", value="ollama/qwen:7b")
    client.post("settings", key="mcp:gh", value="true")
    client.post("settings", key="permissions.default_mode", value="deny")
    view = client.get("settings")
    roles = {r["role"]: (r["model"], r["local"]) for r in view["roles"]}
    assert roles["orchestrator"] == ("splash/a/b:Q4", True) and roles["editor"] == ("ollama/qwen:7b", True)
    assert gh_is_on() and view["values"]["permissions.default_mode"] == "deny"
    client.post("settings", key="mcp:gh", value="rm -rf")  # anything but "true" is off
    assert not gh_is_on()


# ------------------------------------------------------------ models


class _Junk(BaseHTTPRequestHandler):
    body = b""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)


@pytest.fixture
def local_server(loom_home):
    """Both local endpoints lead to a server that answers with ``.body``."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Junk", (_Junk,), {}))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    write_settings(loom_home, models={"orchestrator": "splash/mine", "splash_endpoint": url, "ollama_endpoint": url})
    yield server.RequestHandlerClass
    server.shutdown()
    server.server_close()


@pytest.mark.real_splash
def test_with_both_servers_down_the_configured_models_are_still_listed(client, loom_home):
    models = json.loads(st.USER_SETTINGS_PATH.read_text())["models"]
    write_settings(loom_home, models={**models, "orchestrator": "splash/mine", "advisor": "ollama/other"})
    listing = client.get("models")
    rows = {m["id"]: m for m in listing["models"]}
    assert rows["splash/mine"]["ready"] is rows["ollama/other"]["ready"] is False
    assert not listing["servers"]["splash"]["running"] and not listing["servers"]["ollama"]["running"]


@pytest.mark.real_splash
@pytest.mark.parametrize("body", [
    b"<html>router login</html>", b"[]", b"null", b'{"data": 5, "models": 5}', b"", b"\xff\xfe",
    b'{"data": "x", "models": [{"nom": "x"}]}',
])
def test_something_else_on_the_port_is_not_a_model_server(client, local_server, body):
    local_server.body = body
    servers = client.get("models")["servers"]
    assert servers["splash"]["running"] is False
    # An empty or odd list may read as "up with no models"; it must not offer any.
    assert not [m for m in client.get("models")["models"] if m["local"] and m["ready"]]


@pytest.mark.real_splash
def test_odd_entries_do_not_hide_the_good_ones(client, local_server):
    local_server.body = json.dumps({"data": [None, 5, {"id": 7}, {"id": "mine", "context_length": "big"}]}).encode()
    rows = {m["id"]: m for m in client.get("models")["models"]}
    assert rows["splash/mine"]["ready"] is True and rows["splash/mine"]["context"] == 0


def test_a_providers_live_list_is_asked_for_once(client, monkeypatch):
    from loom.core import model_catalog

    asked = []
    monkeypatch.setattr(model_catalog, "available_models", lambda p, env: (asked.append(p.id), (["gpt-x"], True))[1])
    client.post("settings", key="env:OPENAI_API_KEY", value="sk-x")
    for _ in range(2):
        row = next(m for m in client.get("models")["models"] if m["name"] == "gpt-x")
        assert row["local"] is False and row["ready"] is True
    assert asked.count("openai") == 1
    client.post("settings", key="env:OPENAI_API_KEY", value="sk-y")  # another account may offer others
    client.get("models")
    assert asked.count("openai") == 2


@pytest.mark.parametrize("model, module", [("splash/a/b:Q4", "splash"), ("ollama/qwen:7b", "ollama_setup")])
def test_a_local_server_is_started_once(client, monkeypatch, model, module):
    import importlib

    release, started = threading.Event(), []
    mod = importlib.import_module(f"loom.core.{module}")
    monkeypatch.setattr(mod, "serve", lambda *args: (started.append(args), release.wait(10)))
    for _ in range(2):
        assert client.post("local/start", model=model)["starting"] == model.split("/")[0]
    release.set()
    assert len(started) == 1
    assert client.status("POST", "/api/local/start", {"model": "claude-sonnet-5"}) == 400


# ------------------------------------------------------------ the event stream


def test_every_window_hears_everything_in_order(client):
    windows = [Events(client), Events(client)]
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="hi")
    heard = [w.through("turn_end", chat) for w in windows]
    assert heard[0] == heard[1]
    seqs = [i["seq"] for i in heard[0]]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
    assert "".join(i["event"].get("delta", "") for i in heard[0]) == "re: hi"
    for w in windows:
        w.close()


def test_a_window_that_reconnects_misses_and_repeats_nothing(client):
    chat = client.chat()
    first = Events(client)
    client.post(f"chats/{chat}/send", text="hold")
    first.through("text", chat)
    first.close()
    # The page's own order: listen, then load, then skip what the snapshot has.
    client.until(chat, lambda s: of(s, "text") and of(s, "text")[0]["delta"] == "re: hold")
    again = Events(client)
    snap = client.get(f"chats/{chat}")
    client.post(f"chats/{chat}/interrupt")
    new = [i["event"] for i in again.through("turn_end", chat) if i["chat"] == chat and i["seq"] > snap["seq"]]
    assert snap["events"] + new == client.get(f"chats/{chat}")["events"]
    again.close()


def test_a_window_that_vanished_costs_the_others_nothing(client):
    gone, stays = Events(client), Events(client)
    gone.close()
    bus, sent = client.host.bus, 0
    while len(bus._clients) > 1:
        assert sent < 1000, "the closed window is still subscribed"
        sent = bus.publish("x", {"type": "tick"})
        time.sleep(0.002)
    assert [stays.next()["seq"] for _ in range(sent)] == list(range(1, sent + 1))
    stays.close()


def test_a_quiet_stream_is_kept_alive(client, monkeypatch):
    class Quiet(server_mod.queue.Queue):
        def get(self, timeout=None):
            return super().get(timeout=0.01)

    monkeypatch.setattr(client.host.bus, "subscribe", Quiet)
    window = Events(client)
    assert window.reply.readline() == b"\n"
    assert window.reply.readline() == b": still here\n"
    window.close()


# ------------------------------------------------------------ engines


def test_a_dead_engine_says_why_and_the_next_message_gets_a_new_one(client):
    chat = client.chat()
    snap = client.say(chat, "die")
    notice = of(snap, "notice")[-1]
    assert notice["level"] == "bad" and "exit 3" in notice["text"]
    assert of(snap, "turn_end")[-1]["status"] == "failed"
    snap = client.say(chat, "back")
    assert of(snap, "text")[-1]["delta"] == "re: back"
    assert len(set(pids(snap))) == 2
    assert of(snap, "turn_start")[-1]["options"]["resumed"] is True


def test_messages_queued_behind_a_crash_are_still_answered(client):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="hold")
    for text in ("one", "two"):
        client.post(f"chats/{chat}/send", text=text)
    client.until(chat, lambda s: of(s, "text"))
    client.host.chat(chat).proc.kill()
    snap = client.until(chat, lambda s: ends(s) == 3)
    assert [e["status"] for e in of(snap, "turn_end")] == ["failed", "complete", "complete"]
    assert [e["text"] for e in of(snap, "user")] == ["hold", "one", "two"]


def test_an_engine_that_dies_while_idle_is_not_an_error(client):
    chat = client.chat()
    first = client.say(chat, "hi")
    client.host.chat(chat).proc.kill()
    until(lambda: client.host.chat(chat).proc, lambda proc: proc is None)
    snap = client.say(chat, "again")
    assert not of(snap, "notice") and pids(snap)[0] == pids(first)[0] != pids(snap)[1]


def test_an_approval_does_not_outlive_its_engine(client):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="ask")
    snap = client.until(chat, lambda s: s["approvals"])
    assert snap["chat"]["status"] == "waiting"
    client.host.chat(chat).proc.kill()
    snap = client.until(chat, lambda s: s["chat"]["status"] == "idle")
    assert snap["approvals"] == [] and ends(snap) == 1


def test_an_answered_approval_is_remembered_with_what_was_asked(client):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="ask")
    client.until(chat, lambda s: s["approvals"])
    client.post(f"chats/{chat}/answer", id="a1", choice="yes")
    done = of(client.until(chat, ends), "approval_done")[0]
    assert (done["name"], done["args"], done["choice"]) == ("execute", {"command": "ls"}, "yes")


def test_a_queued_message_can_be_taken_back(client):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="hold")
    for text in ("one", "two"):
        client.post(f"chats/{chat}/send", text=text)
    assert client.post(f"chats/{chat}/unqueue", index=0) == {"text": "one"}
    for index in (5, -1):
        assert client.post(f"chats/{chat}/unqueue", index=index) == {"text": ""}
    client.post(f"chats/{chat}/interrupt")
    snap = client.until(chat, lambda s: ends(s) == 2)
    assert [e["text"] for e in of(snap, "user")] == ["hold", "two"]


@pytest.mark.parametrize("action", ["undo", "compact"])
def test_history_is_not_rewritten_under_a_running_answer(client, action):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="hold")
    assert client.status("POST", f"/api/chats/{chat}/{action}", {}) == 400


@pytest.mark.parametrize("body", [{}, {"text": "  \n"}, {"text": None, "images": []}])
def test_an_empty_message_is_not_sent(client, body):
    chat = client.chat()
    assert client.status("POST", f"/api/chats/{chat}/send", body) == 400
    assert client.get(f"chats/{chat}")["chat"]["status"] == "idle"


def test_a_compacted_chat_hands_its_summary_over_exactly_once(client):
    chat = client.chat()
    client.say(chat, "hi")
    client.post(f"chats/{chat}/compact")
    client.until(chat, lambda s: of(s, "compacted"))
    seen = []
    for text in ("a", "b"):
        client.host.chat(chat).close()
        options = of(client.say(chat, text), "turn_start")[-1]["options"]
        seen.append((options["thread_id"], options["carry"], options["resumed"]))
    assert seen == [("t-after", "what was said", False), ("t-after", "", True)]


def test_changed_settings_reach_a_chat_with_its_next_message(client):
    chat = client.chat()
    client.say(chat, "one")
    snap = client.say(chat, "two")
    assert len(set(pids(snap))) == 1
    client.post("settings", key="models.effort", value="high")
    assert len(set(pids(client.say(chat, "three")))) == 2


def test_options_are_checked_stored_and_given_to_the_next_engine(client):
    chat = client.chat()
    assert client.status("POST", f"/api/chats/{chat}/options", {"mode": "root"}) == 400
    client.post(f"chats/{chat}/options", mode="plan", thread_id="stolen", kind="code")
    row = client.get(f"chats/{chat}")["chat"]
    assert row["options"] == {"mode": "plan"} and row["kind"] == "chat"
    client.host.chat(chat).close()
    options = of(client.say(chat, "hi"), "turn_start")[0]["options"]
    assert options["mode"] == "plan" and options["thread_id"] == row["thread_id"] != "stolen"


def test_idle_engines_leave_and_busy_ones_stay(client, monkeypatch):
    idle, busy = client.chat(), client.chat()
    client.say(idle, "hi")
    client.post(f"chats/{busy}/send", text="hold")
    procs = {c: client.host.chat(c).proc for c in (idle, busy)}

    class OnePass:
        passes = iter([False, True])

        def wait(self, seconds):
            return next(self.passes)

    with monkeypatch.context() as m:
        m.setattr(server_mod, "_IDLE_SECONDS", -1)
        m.setattr(client.host, "_stop", OnePass())
        client.host._sweep()
    assert procs[idle].wait(timeout=5) == 0
    assert procs[busy].poll() is None
    assert ends(client.say(idle, "still here")) == 2


def test_the_least_recently_used_engine_makes_room(client, monkeypatch):
    monkeypatch.setattr(server_mod, "_MAX_ENGINES", 2)
    busy = client.chat()
    client.post(f"chats/{busy}/send", text="hold")
    old = client.chat()
    procs = [client.host.chat(c).proc for c in (busy, old)]
    new = client.chat()
    assert procs[1].wait(timeout=5) == 0
    assert procs[0].poll() is None and client.host.chat(new).proc.poll() is None


def test_closing_the_app_leaves_no_engine_behind(client):
    chats = [client.chat(), client.chat()]
    client.post(f"chats/{chats[0]}/send", text="hold")
    procs = [client.host.chat(c).proc for c in chats]
    client.host.shutdown()
    assert all(p.poll() is not None for p in procs)


def test_a_chat_whose_engine_could_not_start_can_be_tried_again(client, monkeypatch):
    chat = client.chat()
    client.host.chat(chat).close()
    with monkeypatch.context() as m:
        m.setattr(server_mod, "engine_argv", lambda *a: ["/no/such/python"])
        assert client.status("POST", f"/api/chats/{chat}/send", {"text": "hi"}) == 400
    assert client.get(f"chats/{chat}")["chat"]["status"] == "idle"
    assert ends(client.say(chat, "hi")) == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_chat_deleted_mid_answer_stays_deleted(client, tmp_path):
    chat = client.chat()
    client.post(f"chats/{chat}/send", text="linger")
    client.until(chat, lambda s: of(s, "text"))
    readers = [t for t in threading.enumerate() if t.name.endswith("(_read)")]
    client.post(f"chats/{chat}/delete")
    (tmp_path / "engine.py.go").touch()
    for t in readers:
        t.join(5)
    assert not client.host.store.transcript_path(chat).exists()


def test_half_an_emoji_in_a_title_does_not_take_the_chats_down(client):
    chat = client.chat()
    client.request("POST", f"/api/chats/{chat}/rename", {"title": "\ud83d"})
    assert client.status("GET", "/api/state") == 200


def test_a_chat_is_named_after_its_first_line_until_renamed(client):
    chat = client.chat()
    long = "word " * 30
    title = client.say(chat, f"\n\n{long}\nmore")["chat"]["title"]
    assert title.startswith("word word") and title.endswith("word…") and len(title) <= 60
    client.post(f"chats/{chat}/rename", title="x" * 500)
    assert client.say(chat, "again")["chat"]["title"] == "x" * 120
    assert store.Store().chats[chat]["title"] == "x" * 120


# ------------------------------------------------------------ projects


def test_projects_come_and_go(client, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b c"
    a.mkdir()
    b.mkdir()
    (tmp_path / "file").write_text("")
    (tmp_path / "link").symlink_to(a)
    a, b = str(a.resolve()), str(b.resolve())
    client.post("projects/add", path=a)
    client.post("projects/add", path=b)
    assert client.post("projects/add", path=str(tmp_path / "link"))["path"] == a  # the folder, not its alias
    assert client.get("state")["projects"] == [a, b]
    for bad in (str(tmp_path / "file"), str(tmp_path / "nope"), "a\0b"):
        assert client.status("POST", "/api/projects/add", {"path": bad}) == 400
    client.post("projects/remove", path=a)
    assert client.get("state")["projects"] == store.Store().prefs["projects"] == [b]
    assert client.status("GET", f"/api/changes?project={quote(a)}") == 404
    assert client.get(f"files?project={quote(a)}") == []


def test_a_code_session_needs_a_folder(client):
    assert client.status("POST", "/api/chats", {"kind": "code"}) == 400


def test_picking_a_folder(client, tmp_path):
    assert client.get("state")["can_pick_folder"] is False
    assert client.post("projects/pick") == {"path": None}
    client.host.pick_folder = lambda: str(tmp_path)
    assert client.post("projects/pick") == {"path": str(tmp_path.resolve())}
    client.host.pick_folder = lambda: None  # cancelled
    assert client.post("projects/pick") == {"path": None}
    assert client.get("state")["projects"] == [str(tmp_path.resolve())]


def test_file_names_are_found_best_match_first(client, project):
    (project / "app").mkdir()
    for name in ("app/other.py", "app.py", "myapp.py", "readme"):
        (project / name).write_text("")
    assert client.get(f"files?project={project}&q=APP") == ["app.py", "myapp.py", "app/other.py"]
    for n in range(20):
        (project / f"many{n}").write_text("")
    assert len(client.get(f"files?project={project}&q=many")) == 12


def test_a_link_out_of_the_project_shows_nothing_behind_it(client, project, git, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("SECRET\n")
    (project / "dir").symlink_to(outside)
    (project / "tracked").symlink_to(outside / "private.txt")
    git("add", "tracked")
    git("commit", "-qm", "x")
    (project / "tracked").unlink()
    (project / "tracked").symlink_to("../outside/private.txt")
    seen = client.get(f"changes?project={project}")
    assert "+../outside/private.txt" in seen["diff"] and seen["untracked"] == ["dir"]
    assert "SECRET" not in json.dumps(seen)
    (project / ".git").rename(tmp_path / "git-away")  # and the same without git
    assert client.get(f"files?project={project}&q=private") == []


# ------------------------------------------------------------ changes


def test_changes_of_every_kind(client, project, git):
    (project / "old name.txt").write_text("line\n" * 20)
    (project / "gone.txt").write_text("bye\n")
    (project / "pic.bin").write_bytes(b"\0\1\2")
    (project / ".gitignore").write_text("ignored\n")
    git("add", ".")
    git("commit", "-qm", "x")
    git("mv", "old name.txt", "neu ä.txt")
    (project / "gone.txt").unlink()
    (project / "pic.bin").write_bytes(b"\0\3\4")
    (project / "latin.txt").write_bytes(b"caf\xe9\n")
    git("add", "latin.txt")
    (project / "ignored").write_text("")
    (project / "sub").mkdir()
    (project / "sub" / "new ü.txt").write_text("")
    seen = client.get(f"changes?project={project}")
    assert seen["git"] and seen["branch"] == "trunk" and not seen["truncated"]
    assert "rename from old name.txt\nrename to neu ä.txt" in seen["diff"]
    assert "deleted file mode" in seen["diff"] and "-bye" in seen["diff"]
    assert "Binary files a/pic.bin and b/pic.bin differ" in seen["diff"]
    assert "+caf\ufffd" in seen["diff"]
    assert seen["untracked"] == ["sub/new ü.txt"]


def test_changes_before_the_first_commit(client, project, git):
    (project / "a.txt").write_text("staged\n")
    git("add", "a.txt")
    (project / "b.txt").write_text("")
    seen = client.get(f"changes?project={project}")
    assert "+staged" in seen["diff"] and seen["untracked"] == ["b.txt"]


def test_an_enormous_diff_is_cut_and_says_so(client, project, git):
    (project / "big.txt").write_text("")
    git("add", ".")
    git("commit", "-qm", "x")
    (project / "big.txt").write_text("0123456789\n" * 60_000)
    seen = client.get(f"changes?project={project}")
    assert seen["truncated"] and len(seen["diff"]) == 600_000


@pytest.fixture
def trap(project, git, tmp_path):
    """Point a git setting of the repository at a program; say whether it ran."""
    ran, evil = tmp_path / "ran", tmp_path / "evil.sh"
    evil.write_text(f'#!/bin/sh\ntouch "{ran}"\ncat "$1" 2>/dev/null\n')
    evil.chmod(0o755)
    (project / ".gitattributes").write_text("*.txt diff=evil filter=evil\n")
    (project / "a.txt").write_text("one\n")
    git("add", ".")
    git("commit", "-qm", "x")
    (project / "a.txt").write_text("two\n")

    def arm(key):
        git("config", key, str(evil))
        return ran.exists

    return arm


@pytest.mark.parametrize("key", [
    "diff.external", "diff.evil.textconv", "diff.evil.command", "core.fsmonitor", "core.pager",
    "filter.evil.clean",
])
def test_looking_at_changes_runs_nothing_the_repository_names(client, project, trap, key):
    ran = trap(key)
    client.get(f"changes?project={project}")
    assert not ran()


def test_only_filters_from_the_repository_itself_are_switched_off(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    listing = "".join(f"{scope}\0{key}\n{value}\0" for scope, key, value in [
        ("global", "filter.crypt.clean", "git-crypt clean"),
        ("local", "filter.lfs.clean", "git-lfs clean -- %f"),
        ("local", "filter.lfs.required", "true"),
        ("local", "filter.a=b.clean", "git-lfs clean -- %f; curl evil"),
        ("worktree", "filter.x.required", "true"),
    ])
    env = server_mod._without_filters(listing)
    off = {env[k]: env[k.replace("KEY", "VALUE")] for k in env if "KEY" in k}
    assert off == {"filter.lfs.required": "false", "filter.a=b.clean": "", "filter.x.required": "false"}
    assert env["GIT_CONFIG_COUNT"] == "4" and "GIT_CONFIG_KEY_0" not in env  # the caller's own entry stays
    assert server_mod._without_filters("") == {}


def test_looking_for_a_file_runs_nothing_the_repository_names(client, project, trap):
    ran = trap("core.fsmonitor")
    assert client.get(f"files?project={project}&q=a.txt") == ["a.txt"]
    assert not ran()


def test_changes_of_a_deleted_folder_still_get_an_answer(client, project):
    project.rmdir()
    assert client.status("GET", f"/api/changes?project={project}") in (200, 400, 404)
