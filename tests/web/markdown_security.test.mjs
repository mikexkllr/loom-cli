// markdown.js shows text that a model wrote, and a model repeats what web pages
// and files told it. Whatever that text is, it may only become the elements
// below, and its links may only lead to the web or to a mail address.
import assert from "node:assert/strict";
import { test } from "node:test";
import { html, walk } from "./dom.mjs";
import { loadMarkdown, loadPage, settle, source } from "./load.mjs";

const { markdown, highlight, Streaming, document, raf } = await loadMarkdown();

const TAGS = new Set(("p br hr h2 h3 h4 h5 h6 strong em s code pre a span figure figcaption button blockquote " +
  "div table thead tbody tr th td ul ol li input").split(" "));
const ATTRIBUTES = new Set(["class", "href", "title", "data-external", "type", "start", "disabled", "checked"]);
const CLASSES = /^(|path|code|link|link strong|table|center|right|task|t-[csnkf])$/;

function audit(nodes, input) {
  const say = (what) => `${what}\ninput: ${JSON.stringify(input)}\noutput: ${html(nodes)}`;
  for (const node of walk(nodes)) {
    assert.ok(TAGS.has(node.localName), say(`unexpected <${node.localName}>`));
    assert.match(node.className, CLASSES, say("a class came from the text"));
    for (const name of node.attributes.keys()) assert.ok(ATTRIBUTES.has(name), say(`unexpected attribute ${name}`));
    if (node.localName === "input") assert.ok(node.type === "checkbox" && node.disabled, say("a live input"));
    if (node.localName !== "button") assert.equal(node.listeners.size, 0, say("a handler outside the buttons"));
    for (const name of ["href", "data-external"]) {
      const url = node.getAttribute(name);
      if (url === null) continue;
      assert.equal(node.localName, "a", say("a target on something that is no link"));
      // Parsed as a browser would, relative to the page's own origin.
      let parsed;
      try { parsed = new URL(url, "app://page/"); } catch { continue; } // leads nowhere
      assert.match(parsed.protocol, /^(https?|mailto):$/, say("a link with a dangerous scheme"));
    }
  }
}

const SCRIPT_URLS = [
  "javascript:alert(1)", "JaVaScRiPt:alert(1)", "javascript://https://example.org/%0aalert(1)", "java\tscript:alert(1)",
  "java\nscript:alert(1)", "java\0script:alert(1)", "\u0001javascript:alert(1)", "\u00a0javascript:alert(1)", " javascript:alert(1)",
  "&#106;avascript:alert(1)", "&#x6A;avascript&colon;alert(1)", "javascript&#58;alert(1)", "java&Tab;script:alert(1)",
  "%6aavascript:alert(1)", "javascript%3Aalert(1)", "\\javascript:alert(1)", "vbscript:msgbox(1)", "VBSCRIPT:msgbox(1)",
  "data:text/html,<script>alert(1)</script>", "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==", "DATA:image/svg+xml,<svg/onload=alert(1)>",
  "blob:https://example.org/x", "file:///etc/passwd", "about:blank", "view-source:https://example.org", "//evil.example/x", "/api/open", "#x",
];
const MARKUP = [
  "<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "<svg onload=alert(1)>", "<svg><script>alert(1)</script></svg>",
  "<iframe srcdoc='<script>alert(1)</script>'></iframe>", '<a href="javascript:alert(1)">x</a>', "<style>*{display:none}</style>",
  "<math><mi//xlink:href='data:x,<script>alert(1)</script>'>", "<!--><img src=x onerror=alert(1)>-->", "<input autofocus onfocus=alert(1)>",
  "&lt;script&gt;alert(1)&lt;/script&gt;", "</code></pre><script>alert(1)</script>", "<details open ontoggle=alert(1)>", "<base href=//evil.example>",
];

for (const markup of MARKUP) {
  test(`raw HTML stays text everywhere: ${markup}`, () => {
    for (const around of ["%", "# %", "> %", "- %", "1. %", "- [ ] %", "**%**", "*%*", "~~%~~", "`%`", "| a |\n|---|\n| % |", "| % |\n|---|\n| b |",
      "```\n%\n```", "```html\n%", "``` %\nx\n```", "[%](https://example.org)", "[x](https://example.org/%)"]) {
      const text = around.replace("%", () => markup);
      const nodes = markdown(text, () => {});
      audit(nodes, text);
    }
    assert.equal(html(markdown(`a ${markup}`)).includes("<script"), false);
    assert.equal(markdown(markup).map((n) => n.textContent).join(""), markup, "the reader sees exactly what was written");
  });
}

for (const url of SCRIPT_URLS) {
  test(`no link to ${JSON.stringify(url)}`, () => {
    for (const text of [`[x](${url})`, `[x](<${url}>)`, `![x](${url})`, `[x](${url} "title")`, `<${url}>`, url, `**[x](${url})**`, `| [x](${url}) |\n|---|`,
      `[${url}](https://example.org)`, `[x][1]\n\n[1]: ${url}`]) audit(markdown(text), text);
    for (const node of walk(markdown(`[x](${url})`))) assert.equal(node.getAttribute("href"), null);
  });
}

test("web and mail links work, and hand their address to the host instead of navigating", () => {
  for (const url of ["https://example.org/a?b=1&c=2#d", "http://localhost:3000", "HTTPS://EXAMPLE.ORG", "mailto:a@example.org"]) {
    const [a] = walk(markdown(`[label](${url})`)).filter((n) => n.localName === "a");
    assert.equal(a.getAttribute("href"), url);
    assert.equal(a.getAttribute("data-external"), url);
    assert.equal(a.title, url, "hovering shows where a link really goes");
    assert.equal(a.textContent, "label");
  }
});

test("quotes in a link cannot break out into attributes", () => {
  for (const text of [
    '[x](https://example.org/"onmouseover="alert(1))', "[x](https://example.org/'onclick='alert(1))", '[x](https://example.org "a" onclick="alert(1)")',
    '[x](https://example.org "\\" onclick=\\"alert(1)")', '[x"onclick="alert(1)](https://example.org)', 'https://example.org/"onclick="alert(1)',
    '[x](https://example.org/`"><img/src=x/onerror=alert(1)>)',
  ]) audit(markdown(text), text);
  const [a] = walk(markdown('[x](https://example.org/"onmouseover="alert)')).filter((n) => n.localName === "a");
  assert.deepEqual([...a.attributes.keys()].sort(), ["data-external", "href", "title"]);
  assert.equal(a.getAttribute("href"), 'https://example.org/"onmouseover="alert');
});

test("the language name of a code block is only ever a caption", () => {
  for (const lang of ['"><img src=x onerror=alert(1)>', "js onclick=alert(1)", "x\" class=\"primary", "__proto__", "constructor", "<script>"]) {
    const text = `\`\`\`${lang}\ncode\n\`\`\``;
    const nodes = markdown(text, () => {});
    audit(nodes, text);
    assert.equal(nodes[0].querySelector("pre").textContent, "code");
  }
});

test("an image is a link, so showing an answer fetches nothing", () => {
  const nodes = markdown("![chart](https://tracker.example/pixel.png?secret=1)");
  assert.equal(html(nodes).includes("<img"), false);
  assert.equal(nodes[0].querySelector("a").textContent, "chart");
});

test("HTML and SVG blocks are source text until someone opens the preview", () => {
  const opened = [];
  const code = "<svg onload=alert(1)><script>alert(2)</script></svg>";
  for (const lang of ["html", "svg", "HTML", "xml"]) {
    const nodes = markdown(`\`\`\`${lang}\n${code}\n\`\`\``, (...args) => opened.push(args));
    audit(nodes, code);
    assert.equal(nodes[0].querySelector("pre").textContent, code);
    assert.equal(opened.length, 0, "nothing runs by itself");
    nodes[0].querySelectorAll("button").find((b) => b.textContent === "Open preview").click();
    assert.deepEqual(opened.splice(0), [[code, lang.toLowerCase()]]);
  }
});

test("a preview is offered for finished HTML and SVG only", () => {
  const offers = (text, handler = () => {}) => markdown(text, handler)[0].textContent.includes("Open preview");
  assert.equal(offers("```html\n<b>x</b>"), false, "still arriving");
  assert.equal(offers("```js\n<svg></svg>\n```"), false);
  assert.equal(offers("```xml\n<note/>\n```"), false);
  assert.equal(offers("```html\n<b>x</b>\n```", null), false, "no panel to open it in");
  assert.equal(offers("```html\n<b>x</b>\n```"), true);
});

test("the preview goes to the host and comes back as a frame, never into the page", async () => {
  const page = await loadPage({
    chats: [{ id: "a", title: "Chat a", kind: "chat", project: "", options: {}, status: "idle", queued: [], updated: "2026" }],
    routes: {
      "chats/a": (_) => ({ chat: { status: "idle" }, approvals: [], seq: 0, events: [{ type: "text", agent: "", delta: "```html\n<script>alert(1)</script>\n```" }] }),
      preview: { url: "/preview/123" },
    },
  });
  await page.open("Chat a");
  page.emit("a", { type: "turn_end", status: "complete", receipt: null });
  assert.equal(page.$("panel").hidden, true);
  page.button("Open preview").click();
  await settle();
  assert.deepEqual(page.sent("preview"), [{ html: "<script>alert(1)</script>" }]);
  const frame = page.$("panel-body").querySelector("iframe");
  assert.equal(frame.src, "/preview/123");
  assert.equal(frame.getAttribute("srcdoc"), null);
  assert.equal(page.document.querySelectorAll("script").length, 1, "only the page's own script");
});

test("text that arrives in pieces is as safe as text that arrives whole", () => {
  const text = `${MARKUP.join("\n\n")}\n\n[x](javascript:alert(1)) [y](https://example.org/"onclick=)\n\n\`\`\`html\n${MARKUP[0]}\n\`\`\`\n`;
  const node = document.createElement("div");
  const stream = new Streaming(node, () => {});
  for (let i = 0; i < text.length; i += 7) {
    stream.push(text.slice(i, i + 7));
    raf.paint();
    audit(node.childNodes, text.slice(0, i + 7));
  }
  stream.finish();
  audit(node.childNodes, text);
});

test("random mixtures of markup and markdown never escape", () => {
  let seed = 20260803;
  const next = (n) => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  const pieces = [...MARKUP, ...SCRIPT_URLS, "[", "](", ")", "<", ">", '"', "'", "`", "```", "```html\n", "\n", "\n\n", "| ", "|---|\n", "- ", "1. ", "> ", "# ",
    "**", "*", "_", "~~", "\\", "https://example.org/", "mailto:", "x", " ", "&quot;", "\u202e", "\u2028", "- [x] "];
  for (let round = 0; round < 3000; round++) {
    const text = Array.from({ length: 1 + next(14) }, () => pieces[next(pieces.length)]).join("");
    audit(markdown(text, () => {}), text);
  }
});

test("highlighting only colours code, it never changes or interprets it", () => {
  for (const code of [...MARKUP, "/* <b> */ \"</span>\" '\\'' `x` # <i>\n0x1F 1_000 def f(a): return None", "'unclosed", '"""open', "", "\\", "\u0000é😀"]) {
    const nodes = highlight(code);
    audit(nodes, code);
    assert.equal(nodes.map((n) => n.textContent ?? n).join(""), code);
  }
});

test("neither script has a way to turn a string into HTML or code", () => {
  for (const name of ["markdown.js", "app.js"])
    assert.doesNotMatch(source(name), /\b(innerHTML|outerHTML|insertAdjacentHTML|srcdoc|DOMParser|createContextualFragment|eval|document\.write)\b|new Function/);
});
