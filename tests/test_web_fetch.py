"""web_fetch: one URL as readable text, against a local server (no network)."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from loom.core import permissions as perm
from loom.core.settings import Permissions
from loom.tools.fetch import html_to_text, web_fetch

PAGE = b"""<!doctype html><html><head><title>Widget API</title>
<style>body{color:red}</style><script>alert(1)</script></head>
<body><nav>Home</nav><h1>Widget</h1><p>Call <code>spin(n)</code> to spin
n times.</p><ul><li>fast</li><li>safe</li></ul>
<a href="https://example.com/more">more</a><pre>x = 1
  y = 2</pre></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        routes = {
            "/page": (200, "text/html; charset=utf-8", PAGE),
            "/data": (200, "application/json", b'{"ok": true}'),
            "/big": (200, "text/plain", b"a" * 50_000),
            "/png": (200, "image/png", b"\x89PNG...."),
            "/missing": (404, "text/html", b"nope"),
        }
        status, ctype, body = routes.get(self.path, (404, "text/plain", b""))
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_html_becomes_readable_text():
    title, text = html_to_text(PAGE.decode())
    assert title == "Widget API"
    assert "# Widget" in text and "Call spin(n) to spin n times." in text
    assert "- fast" in text and "more (https://example.com/more)" in text
    assert "x = 1\n  y = 2" in text  # <pre> keeps its layout
    assert "alert" not in text and "color:red" not in text


def test_fetch_a_page(server):
    out = web_fetch.invoke({"url": f"{server}/page"})
    assert out.startswith(f"URL: {server}/page\nTitle: Widget API")
    assert "# Widget" in out


def test_json_comes_back_as_is(server):
    assert web_fetch.invoke({"url": f"{server}/data"}).endswith('{"ok": true}')


def test_long_pages_are_cut_with_a_note(server):
    out = web_fetch.invoke({"url": f"{server}/big", "max_chars": 1000})
    assert "more characters" in out and out.count("a") < 1100


def test_errors_say_what_happened(server):
    assert "HTTP 404" in web_fetch.invoke({"url": f"{server}/missing"})
    assert "image/png" in web_fetch.invoke({"url": f"{server}/png"})
    assert "http(s) URL" in web_fetch.invoke({"url": "file:///etc/passwd"})


def test_web_fetch_asks_by_default_and_rules_can_name_a_site():
    default = Permissions(default_mode="ask", allow=["read_file", "web_search"])
    assert perm.check("web_fetch", {"url": "https://docs.python.org/3/"}, default) is perm.Decision.ask
    docs = Permissions(default_mode="ask", allow=["web_fetch(https://docs.python.org/*)"])
    assert perm.check("web_fetch", {"url": "https://docs.python.org/3/"}, docs) is perm.Decision.allow
    assert perm.check("web_fetch", {"url": "https://evil.example/"}, docs) is perm.Decision.ask
