"""``web_fetch`` — read one web page as text: a doc page, an issue, a changelog.

``web_search`` needs a Tavily key and returns snippets; most lookups an agent
makes are "read this URL" — the page an error message links to, the API
reference for the version that is pinned. Claude Code and opencode both ship a
fetch tool for that. This one needs no key and no extra dependency: the HTML is
reduced to readable text with the standard library's parser.

Not in the default allow list, so it asks before it fetches unless a rule
allows it (``web_fetch(https://docs.python.org/*)``) or yolo is on.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

import httpx
from langchain_core.tools import tool

_MAX_BYTES = 2_000_000
_TIMEOUT = 20
_USER_AGENT = "Mozilla/5.0 (compatible; loom-cli; +https://github.com/mikexkllr/loom-cli)"

_SKIP = {"script", "style", "noscript", "svg", "head", "template", "iframe"}
_BLOCK = {
    "p", "div", "section", "article", "main", "header", "footer", "nav", "aside",
    "br", "hr", "li", "ul", "ol", "table", "tr", "pre", "blockquote", "dd", "dt",
    "h1", "h2", "h3", "h4", "h5", "h6", "form", "figure", "figcaption",
}


class _Text(HTMLParser):
    """HTML → readable text: blocks on their own lines, headings marked, link
    targets kept, scripts and styles dropped, <pre> left as it is."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0
        self._pre = 0
        self._href: str | None = None
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in _SKIP:
            self._skip += 1
            return
        if tag == "pre":
            self._pre += 1
        if tag in _BLOCK:
            self.out.append("\n")
        if tag in ("h1", "h2", "h3", "h4"):
            self.out.append("#" * int(tag[1]) + " ")
        if tag == "li":
            self.out.append("- ")
        if tag == "a":
            self._href = dict(attrs).get("href")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag == "pre":
            self._pre = max(0, self._pre - 1)
        if tag == "a" and self._href and self._href.startswith(("http://", "https://")):
            self.out.append(f" ({self._href})")
            self._href = None
        if tag in _BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._skip:
            return
        self.out.append(data if self._pre else re.sub(r"\s+", " ", data))

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [line.rstrip() for line in raw.splitlines()]
        text = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_text(html: str) -> tuple[str, str]:
    """``(title, text)`` of an HTML document."""
    parser = _Text()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 — a malformed page still yields what was parsed
        pass
    return parser.title.strip(), parser.text()


@tool
def web_fetch(url: str, max_chars: int = 20_000) -> str:
    """Fetch one web page and return its readable text.

    Use it to read a specific URL — documentation for the version in use, the
    page an error message points to, an issue or changelog. HTML is reduced to
    plain text (headings marked with #, link targets in parentheses); JSON and
    other text come back as they are. Output stops at ``max_chars``.
    """
    if not url.startswith(("http://", "https://")):
        return "error: web_fetch takes an http(s) URL"
    try:
        with httpx.Client(follow_redirects=True, timeout=_TIMEOUT, headers={"User-Agent": _USER_AGENT}) as client:
            with client.stream("GET", url) as resp:
                status = resp.status_code
                ctype = resp.headers.get("content-type", "").lower()
                body = b""
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > _MAX_BYTES:
                        break
                final = str(resp.url)
                encoding = resp.encoding or "utf-8"
    except httpx.HTTPError as exc:
        return f"error: could not fetch {url}: {exc}"
    if status >= 400:
        return f"error: {url} answered HTTP {status}"
    if ctype and not any(t in ctype for t in ("text/", "json", "xml", "javascript")):
        return f"error: {final} is {ctype.split(';')[0]}, not a page web_fetch can read"
    text = body.decode(encoding, errors="replace")
    title = ""
    if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype html", "<html")):
        title, text = html_to_text(text)
    max_chars = max(1000, int(max_chars))
    cut = ""
    if len(text) > max_chars:
        cut = f"\n\n[… {len(text) - max_chars} more characters; fetch again with a larger max_chars to read on]"
        text = text[:max_chars]
    head = f"URL: {final}" + (f"\nTitle: {title}" if title else "")
    return f"{head}\n\n{text}{cut}"
