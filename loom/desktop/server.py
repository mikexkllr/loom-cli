"""The desktop host: owns the chats and their engines, serves the page.

Everything binds to the loopback interface. That alone does not keep other
programs' web pages out, so every request also needs the per-launch token (set
as a cookie when the window opens) and a Host header naming this server, and
every write needs our own Origin. See ``Handler._allowed``.
"""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from loom.core import settings as settings_mod
from loom.desktop.store import Store

WEB = Path(__file__).parent / "web"
_MAX_BODY = 40 * 1024 * 1024
_IDLE_SECONDS = 20 * 60
_MAX_ENGINES = 8
OPTION_KEYS = ("mode", "model", "effort", "local_only", "airgap")

PAGE_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "font-src 'self'; connect-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
# A preview runs whatever a model wrote. `sandbox` without allow-same-origin
# gives it an origin of its own, so it cannot use this server's cookie, and no
# source list names a host, so it cannot send anything anywhere.
PREVIEW_CSP = (
    "sandbox allow-scripts allow-modals; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; "
    "style-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:; base-uri 'none'; form-action 'none'"
)


def engine_argv(root: str, options: dict) -> list[str]:
    from loom.core import update

    payload = json.dumps(options)
    if update.is_frozen():
        return [sys.executable, "desktop-engine", root, payload]
    # -P: the engine starts inside no project, and a project's own `json.py`
    # must never be importable by it.
    return [sys.executable, "-P", "-m", f"{__package__}.engine", root, payload]


class Bus:
    """Fan-out of events to every open window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: set[queue.Queue] = set()
        self.seq = 0

    def publish(self, chat_id: str, event: dict) -> int:
        with self._lock:
            self.seq += 1
            item = {"seq": self.seq, "chat": chat_id, "event": event}
            for client in self._clients:
                client.put(item)
            return self.seq

    def subscribe(self) -> queue.Queue:
        client: queue.Queue = queue.Queue()
        with self._lock:
            self._clients.add(client)
        return client

    def unsubscribe(self, client: queue.Queue) -> None:
        with self._lock:
            self._clients.discard(client)


class Chat:
    """A chat and, while it is in use, the engine process behind it."""

    def __init__(self, host: "Host", row: dict) -> None:
        self.host = host
        self.id = row["id"]
        self.lock = threading.RLock()
        self.transcript = host.store.transcript(self.id)
        self.proc: subprocess.Popen | None = None
        self.running = False
        self.approvals: dict[str, dict] = {}
        self.queued: list[dict] = []
        self.gone = False  # deleted: whatever the engine still says is dropped
        self.stale = False  # settings changed: restart the engine before the next turn
        self.used = time.monotonic()
        self._stderr: deque[str] = deque(maxlen=40)

    @property
    def row(self) -> dict:
        return self.host.store.chats[self.id]

    def status(self) -> str:
        return "waiting" if self.approvals else "running" if self.running else "idle"

    def emit(self, event: dict, *, record: bool = True) -> None:
        with self.lock:
            if record:
                self.transcript.add(event)
            self.host.bus.publish(self.id, event)

    def announce(self) -> None:
        with self.lock:
            if not self.gone:
                self.host.bus.publish("", {"type": "chat", "chat": self.summary()})

    def summary(self) -> dict:
        return {**self.row, "status": self.status(), "queued": [m["text"] for m in self.queued]}

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "chat": self.summary(), "events": list(map(dict, self.transcript.events)),
                "approvals": list(self.approvals.values()), "seq": self.host.bus.seq,
            }

    # ----- engine
    def ensure_engine(self) -> None:
        with self.lock:
            self.used = time.monotonic()
            if self.stale and not self.running:
                self._stop_engine()
            if self.proc is not None and self.proc.poll() is None:
                return
            row = self.row
            root = row["project"] if row["kind"] == "code" else str(self.host.store.workspace())
            options = {
                **{k: row["options"].get(k) for k in OPTION_KEYS},
                "kind": row["kind"], "thread_id": row["thread_id"], "resumed": bool(row.get("started")),
                "carry": row.get("carry", ""),
            }
            self.stale = False
            self._stderr.clear()
            self.proc = subprocess.Popen(  # noqa: S603 — our own interpreter
                engine_argv(root, options),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env={**os.environ, "LOOM_NO_ANIM": "1", "TERM": "dumb"},
                start_new_session=os.name == "posix",
            )
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
            threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()
        self.host.trim_engines(keep=self)

    def _stop_engine(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()  # end of input: the engine stops its turn and leaves
        except OSError:
            pass
        threading.Thread(target=_reap, args=(proc,), daemon=True).start()

    def tell(self, **command: Any) -> bool:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return False
            try:
                self.proc.stdin.write(json.dumps(command) + "\n")
                self.proc.stdin.flush()
                return True
            except (OSError, ValueError):
                return False

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        for line in proc.stderr:
            self._stderr.append(line.rstrip())

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            self._on_event(event)
        proc.wait()
        with self.lock:
            if self.proc is not proc:
                return  # stopped on purpose, or already replaced
            self.proc = None
            if not self.running:
                return
            tail = "\n".join(list(self._stderr)[-8:])
        self._on_event({"type": "notice", "level": "bad", "text": f"The engine stopped unexpectedly (exit {proc.returncode}).\n{tail}".strip()})
        self._on_event({"type": "turn_end", "status": "failed", "receipt": None})

    def _on_event(self, event: dict) -> None:
        kind = event["type"]
        if kind == "ready":
            return
        if kind == "error":  # the engine could not start at all
            self._on_event({"type": "notice", "level": "bad", "text": event["text"]})
            if self.running:
                self._on_event({"type": "turn_end", "status": "failed", "receipt": None})
            return
        with self.lock:
            if self.gone:
                return
            if kind == "approval":
                self.approvals[event["id"]] = event
            elif kind == "approval_done":
                asked = self.approvals.pop(event["id"], {})
                event = {**event, "name": asked.get("name", ""), "args": asked.get("args", {})}
            elif kind == "turn_end":
                self.running = False
                self.approvals.clear()
                self.host.store.touch(self.id)
            elif kind == "compacted" and event.get("ok"):
                self.host.store.update(self.id, thread_id=event["thread_id"], started=False, carry=event["summary"])
            self.emit(event, record=kind != "approval")
        if kind in ("approval", "approval_done", "turn_end"):
            self.announce()
        if kind == "turn_end":
            self.used = time.monotonic()
            self._next()

    # ----- what the user does
    def send(self, text: str, images: list[dict] | None = None) -> None:
        message = {"text": text, "images": images or []}
        with self.lock:
            if self.running:
                self.queued.append(message)
                self.announce()
                return
            self._start(message)
        self.announce()

    def _start(self, message: dict) -> None:
        # Before ``running``: a stale engine is only replaced between turns, and
        # a start that fails must leave the chat able to try again.
        self.ensure_engine()
        self.running = True
        row = self.row
        previews = [f"data:{i['mime']};base64,{i['data']}" for i in message["images"]]
        self.emit({"type": "user", "text": message["text"], "images": previews, "at": time.time()})
        self.host.store.update(
            self.id, started=True, carry="", title=row["title"] or _title(message["text"]),
        )
        self.host.store.touch(self.id)
        if not self.tell(op="send", **message):
            self._on_event({"type": "error", "text": "The engine did not start. " + "\n".join(self._stderr)})

    def _next(self) -> None:
        with self.lock:
            if self.running or not self.queued:
                return
            message = self.queued.pop(0)
            try:
                self._start(message)
            except OSError as exc:
                self.emit({"type": "notice", "level": "bad", "text": f"The engine did not start, so this was not sent: {message['text']}\n{exc}"})
        self.announce()

    def set_options(self, changes: dict) -> None:
        changes = {k: v for k, v in changes.items() if k in OPTION_KEYS}
        with self.lock:
            self.host.store.update(self.id, options={**self.row["options"], **changes})
            # Applied by the engine between turns; one that isn't running reads
            # the row when it starts.
            self.tell(op="options", **changes)
        self.announce()

    def close(self) -> None:
        with self.lock:
            self.running = False
            self.queued.clear()
            self._stop_engine()


def _reap(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _title(text: str) -> str:
    line = next((s.strip() for s in text.splitlines() if s.strip()), "New chat")
    return line if len(line) <= 60 else line[:59].rsplit(" ", 1)[0] + "…"


class Host:
    """Everything the API can do, with no HTTP in it."""

    def __init__(self) -> None:
        self.store = Store()
        self.bus = Bus()
        self._chats: dict[str, Chat] = {}
        self._lock = threading.RLock()
        self.previews: dict[str, str] = {}
        # Set by the native window; a browser tab cannot open a folder dialog.
        self.pick_folder: Callable[[], str | None] | None = None
        # The page reaches under the window's title bar and leaves room for its buttons.
        self.overlay_titlebar = False
        self.move_window: Callable[[bool], None] | None = None
        self._stop = threading.Event()
        threading.Thread(target=self._sweep, daemon=True).start()

    def chat(self, chat_id: str) -> Chat:
        with self._lock:
            if chat_id not in self.store.chats:
                raise KeyError("no such chat")
            if chat_id not in self._chats:
                self._chats[chat_id] = Chat(self, self.store.chats[chat_id])
            return self._chats[chat_id]

    def new_chat(self, kind: str, project: str = "", options: dict | None = None) -> Chat:
        from loom.desktop.engine import Options

        options = {k: v for k, v in (options or {}).items() if k in OPTION_KEYS}
        Options.parse({**options, "kind": kind})  # refuse a bad value before it is stored
        if kind == "code":
            project = self.store.add_project(project)
        chat = self.chat(self.store.create(kind, project if kind == "code" else "", options)["id"])
        chat.ensure_engine()  # starts warming up while the first message is typed
        chat.announce()
        return chat

    def delete(self, chat_id: str) -> None:
        chat = self.chat(chat_id)
        with chat.lock:
            chat.gone = True
        chat.close()
        with self._lock:
            self._chats.pop(chat_id, None)
        self.store.delete(chat_id)
        self.bus.publish("", {"type": "deleted", "id": chat_id})

    def state(self) -> dict:
        from loom import __version__

        rows = []
        for row in self.store.rows():
            live = self._chats.get(row["id"])
            rows.append(live.summary() if live else {**row, "status": "idle", "queued": []})
        prefs = self.store.prefs
        return {
            "version": __version__, "chats": rows, "projects": prefs.get("projects", []),
            "prefs": {k: v for k, v in prefs.items() if k != "projects"},
            "can_pick_folder": self.pick_folder is not None, "home": str(Path.home()),
            "overlay_titlebar": self.overlay_titlebar,
        }

    # ----- engines
    def trim_engines(self, keep: Chat) -> None:
        with self._lock:
            idle = sorted(
                (c for c in self._chats.values() if c.proc is not None and not c.running and c is not keep),
                key=lambda c: c.used,
            )
            live = sum(c.proc is not None for c in self._chats.values())
        for chat in idle[: max(0, live - _MAX_ENGINES)]:
            chat.close()

    def _sweep(self) -> None:
        while not self._stop.wait(60):
            for chat in list(self._chats.values()):
                if chat.proc is not None and not chat.running and time.monotonic() - chat.used > _IDLE_SECONDS:
                    chat.close()

    def settings_changed(self) -> None:
        for chat in list(self._chats.values()):
            chat.stale = True

    def shutdown(self) -> None:
        self._stop.set()
        procs = [c.proc for c in self._chats.values() if c.proc is not None]
        for chat in list(self._chats.values()):
            chat.close()
        deadline = time.monotonic() + 4
        for proc in procs:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()

    # ----- models and settings
    def models(self) -> dict:
        from loom.desktop.catalog import models

        return models()

    def files(self, project: str, query: str) -> list[str]:
        from loom.core import repomap

        root = Path(project)
        if project not in self.store.prefs.get("projects", []):
            return []
        names = repomap._git_files(root)
        if names is None:
            names = repomap._walk_files(root)
        q = query.lower()
        hits = [n for n in names if q in n.lower()]
        hits.sort(key=lambda n: (q not in n.rsplit("/", 1)[-1].lower(), len(n), n))
        return hits[:12]

    def changes(self, project: str) -> dict:
        """The project's uncommitted work, for the review panel."""
        if project not in self.store.prefs.get("projects", []):
            raise ValueError("not an open project")

        env = dict(os.environ)

        def git(*args: str) -> str:
            done = subprocess.run(  # noqa: S603, S607
                ["git", "-c", "core.fsmonitor=false", "-c", "core.quotepath=false", *args],
                cwd=project, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, env=env,
            )
            return done.stdout if done.returncode == 0 else ""

        if not git("rev-parse", "--is-inside-work-tree"):
            return {"git": False, "branch": "", "diff": "", "untracked": []}
        env.update(_without_filters(git("config", "--show-scope", "-z", "--get-regexp", r"^filter\.")))
        base = "HEAD" if git("rev-parse", "--verify", "HEAD") else "--cached"
        diff = git("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=dirty", base, "--", ".")
        untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
        return {
            "git": True, "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "diff": diff[:600_000], "truncated": len(diff) > 600_000, "untracked": untracked[:200],
        }


def _without_filters(listing: str) -> dict[str, str]:
    """The environment that switches off the content filters a repository's own
    config names. `git diff` runs them, and looking at a folder must not start a
    program that came with it. Git LFS, set up per repository, stays on."""
    fields = listing.split("\0")
    off = []
    for scope, entry in zip(fields[::2], fields[1::2], strict=False):
        key, _, value = entry.partition("\n")
        if scope in ("local", "worktree") and not re.fullmatch(r"git-lfs (clean|smudge)( --skip)? -- %f|git-lfs filter-process( --skip)?", value):
            # A required filter that is empty would be an error instead.
            off.append((key, "false" if key.endswith(".required") else ""))
    have = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
    env = {"GIT_CONFIG_COUNT": str(have + len(off))} if off else {}
    for i, (key, value) in enumerate(off, have):
        env |= {f"GIT_CONFIG_KEY_{i}": key, f"GIT_CONFIG_VALUE_{i}": value}
    return env


def _whole(value: Any) -> Any:
    """``value`` with half emoji replaced: UTF-8 cannot carry them, so one in a
    title would make the chat list impossible to send or save."""
    if isinstance(value, str):
        return value if value.isascii() else value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, list):
        return [_whole(v) for v in value]
    if isinstance(value, dict):
        return {_whole(k): _whole(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: Host, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.host_app = host
        self.token = secrets.token_urlsafe(32)

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def url(self) -> str:
        """The address that signs a window in. Contains the token: open it,
        never log it."""
        return f"{self.origin}/?token={self.token}"

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"
    server_version = "Loom"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        pass  # request lines carry the token once; and nobody reads them

    # ----- access
    def _is_token(self, given: str) -> bool:
        return secrets.compare_digest(given.encode("utf-8", "replace"), self.server.token.encode())

    def _allowed(self) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False  # DNS rebinding: another site's name pointed at us
        cookies = dict(
            part.strip().split("=", 1) for part in (self.headers.get("Cookie") or "").split(";") if "=" in part
        )
        if not self._is_token(cookies.get(f"loom_{port}", "")):
            return False
        if self.command != "GET":
            return self.headers.get("Origin") in (self.server.origin, f"http://localhost:{port}")
        return self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")

    # ----- replies
    def _send(self, body: bytes, kind: str, status: int = 200, **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False, default=str).encode(), "application/json", status)

    def _refuse(self, status: int, why: str) -> None:
        self.close_connection = True
        self._json({"error": why}, status)

    # ----- GET
    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        port = self.server.server_address[1]
        if url.path == "/" and "token" in query:
            if self.headers.get("Host") == f"127.0.0.1:{port}" and self._is_token(query["token"]):
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Set-Cookie", f"loom_{port}={self.server.token}; HttpOnly; SameSite=Strict; Path=/")
                self.send_header("Location", "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        if not self._allowed():
            return self._refuse(403, "Open Loom from its own window.")
        try:
            self._get(url.path, query)
        except (ConnectionError, TimeoutError):
            raise  # the page left
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
            self._refuse(404, settings_mod.explain(exc))

    def _get(self, path: str, query: dict) -> None:
        app = self.server.host_app
        parts = [unquote(p) for p in path.strip("/").split("/")]
        match parts:
            case ["api", "state"]:
                self._json(app.state())
            case ["api", "events"]:
                self._events()
            case ["api", "models"]:
                self._json(app.models())
            case ["api", "settings"]:
                from loom.desktop.catalog import settings_view

                self._json(settings_view())
            case ["api", "files"]:
                self._json(app.files(query.get("project", ""), query.get("q", "")))
            case ["api", "changes"]:
                self._json(app.changes(query.get("project", "")))
            case ["api", "terminal"]:
                self._json(app.store.terminal_sessions(query.get("project", "")))
            case ["api", "chats", chat_id]:
                self._json(app.chat(chat_id).snapshot())
            case ["preview", key] if key in app.previews:
                self._send(
                    app.previews[key].encode(), "text/html; charset=utf-8",
                    Content_Security_Policy=PREVIEW_CSP,
                )
            case _:
                self._static(path)

    def _static(self, path: str) -> None:
        name = path.lstrip("/") or "index.html"
        file = (WEB / name).resolve()
        if not file.is_relative_to(WEB.resolve()) or not file.is_file():
            raise KeyError("not found")
        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        if file.suffix == ".js":
            kind = "text/javascript"  # Windows registries map this to text/plain
        self._send(file.read_bytes(), f"{kind}; charset=utf-8", Content_Security_Policy=PAGE_CSP)

    def _events(self) -> None:
        client = self.server.host_app.bus.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b": open\n\n")
            self.wfile.flush()
            while True:
                try:
                    items = [client.get(timeout=15)]
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
                    continue
                while len(items) < 500:  # what piled up goes out in one write
                    try:
                        items.append(client.get_nowait())
                    except queue.Empty:
                        break
                data = "".join(f"data: {json.dumps(i, ensure_ascii=False, default=str)}\n\n" for i in items)
                self.wfile.write(data.encode())
                self.wfile.flush()
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.server.host_app.bus.unsubscribe(client)

    # ----- POST
    def do_POST(self) -> None:
        if not self._allowed():
            return self._refuse(403, "Open Loom from its own window.")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0:
                return self._refuse(400, "That is no length.")
            if length > _MAX_BODY:
                return self._refuse(413, "That is larger than 40 MB.")
            body = _whole(json.loads(self.rfile.read(length) or b"{}"))
            if not isinstance(body, dict):
                raise ValueError("expected an object")
            result = self._post([unquote(p) for p in urlparse(self.path).path.strip("/").split("/")], body)
            self._json(result if result is not None else {"ok": True})
        except KeyError as exc:
            self._refuse(404, settings_mod.explain(exc))
        except (ConnectionError, TimeoutError):
            raise
        except (TypeError, AttributeError):
            self._refuse(400, "That request is malformed.")
        except (ValueError, RuntimeError, OSError) as exc:
            self._refuse(400, settings_mod.explain(exc))

    def _post(self, parts: list[str], body: dict) -> Any:
        app = self.server.host_app
        match parts:
            case ["api", "chats"]:
                return app.new_chat(body.get("kind", "chat"), body.get("project", ""), body.get("options")).snapshot()
            case ["api", "chats", chat_id, action]:
                return self._chat_action(app.chat(chat_id), action, body)
            case ["api", "terminal"]:
                row = app.store.open_terminal_session(body["project"], body["thread_id"], body.get("options") or {})
                app.chat(row["id"]).announce()
                return row
            case ["api", "projects", "pick"]:
                picked = app.pick_folder() if app.pick_folder else None
                return {"path": app.store.add_project(picked) if picked else None}
            case ["api", "projects", "add"]:
                return {"path": app.store.add_project(str(body["path"]))}
            case ["api", "projects", "remove"]:
                return app.store.remove_project(str(body["path"]))
            case ["api", "window", "drag" | "zoom" as what]:
                if app.move_window:
                    app.move_window(what == "zoom")
                return None
            case ["api", "prefs"]:
                app.store.set_prefs(**{k: v for k, v in body.items() if k in ("theme", "defaults", "panel")})
                return None
            case ["api", "settings"]:
                from loom.desktop.catalog import change_setting

                change_setting(str(body["key"]), str(body["value"]))
                app.settings_changed()
                return None
            case ["api", "local", "start"]:
                from loom.desktop.catalog import start_local

                return start_local(str(body.get("model") or ""))
            case ["api", "preview"]:
                key = secrets.token_urlsafe(12)
                app.previews[key] = str(body["html"])
                for old in list(app.previews)[:-20]:
                    del app.previews[old]
                return {"url": f"/preview/{key}"}
            case ["api", "open"]:
                url = str(body["url"])
                if urlparse(url).scheme not in ("http", "https", "mailto"):
                    raise ValueError("only web links open from here")
                webbrowser.open(url)
                return None
        raise KeyError("not found")

    def _chat_action(self, chat: Chat, action: str, body: dict) -> Any:
        app = self.server.host_app
        if action == "send":
            text, images = str(body.get("text") or ""), body.get("images") or []
            if not text.strip() and not images:
                raise ValueError("nothing to send")
            chat.send(text, [{"mime": str(i["mime"]), "data": str(i["data"])} for i in images])
        elif action == "warm":
            chat.ensure_engine()
        elif action == "interrupt":
            chat.tell(op="interrupt")
        elif action == "unqueue":
            with chat.lock:
                index = int(body.get("index", -1))
                removed = chat.queued.pop(index) if 0 <= index < len(chat.queued) else None
            chat.announce()
            return {"text": removed["text"] if removed else ""}
        elif action == "answer":
            chat.tell(op="answer", id=body["id"], choice=body["choice"], feedback=body.get("feedback", ""))
        elif action == "options":
            from loom.desktop.engine import Options

            Options.parse({k: v for k, v in body.items() if k in OPTION_KEYS})
            chat.set_options(body)
        elif action == "rename":
            app.store.update(chat.id, title=str(body["title"])[:120])
            chat.announce()
        elif action in ("undo", "compact"):
            if chat.running:
                raise ValueError("Wait for the answer to finish first.")
            chat.ensure_engine()
            chat.tell(op=action)
        elif action == "delete":
            app.delete(chat.id)
        else:
            raise KeyError("not found")
        return None


def start(port: int = 0) -> Server:
    """A running server on a loopback port (0 = any free one)."""
    server = Server(Host(), port)
    threading.Thread(target=server.serve_forever, name="loom-desktop-http", daemon=True).start()
    return server


