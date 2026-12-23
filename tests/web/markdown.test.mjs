// What markdown.js makes of the markdown that models write.
import assert from "node:assert/strict";
import { test } from "node:test";
import { html } from "./dom.mjs";
import { loadMarkdown } from "./load.mjs";

const copied = [];
const timers = [];
const { markdown, inline, highlight, Streaming, document, raf } = await loadMarkdown({
  navigator: { clipboard: { writeText: async (text) => copied.push(text) } },
  setTimeout: (fn) => timers.push(fn),
});

const show = (text) => html(markdown(text));
const same = (text, expected) => assert.equal(show(text), expected, JSON.stringify(text));
const codeOf = (node) => node.querySelector("pre").textContent;
const a = (url, label = url) => `<a href="${url}" title="${url}" data-external="${url}">${label}</a>`;

test("paragraphs, line breaks and headings", () => {
  same("", "");
  same(" \n\n ", "");
  same("a\nb\n\nc", "<p>a\nb</p><p>c</p>");
  same("a\r\nb\r\rc", "<p>a\nb</p><p>c</p>");
  same("a  \nb\\\nc", "<p>a<br>b<br>c</p>");
  same("# One\n###### Six ##\ntext", "<h2>One</h2><h6>Six</h6><p>text</p>");
  same("#hashtag\n\n####### seven", "<p>#hashtag</p><p>####### seven</p>");
  same("text\n# Title", "<p>text</p><h2>Title</h2>");
  same("a\n\n---\n\n* * *\n___", "<p>a</p><hr><hr><hr>");
});

test("emphasis, strong, strike", () => {
  same("*a* _b_ **c** ~~d~~", "<p><em>a</em> <em>b</em> <strong>c</strong> <s>d</s></p>");
  same("**a *b* `c`**", "<p><strong>a <em>b</em> <code>c</code></strong></p>");
  same("**a\nb**", "<p><strong>a\nb</strong></p>");
  same("**Note:** text", "<p><strong>Note:</strong> text</p>");
});

test("names and arithmetic are not emphasis", () => {
  for (const text of ["snake_case_name", "__init__.py is_a_file", "2 * 3 * 4", "a * b", "*", "**", "_", "~~", "**open", "*open", "a_b c_d", "5 ** 2 ** 3", "f(*args, **kwargs)"])
    same(text, `<p>${text}</p>`);
  // Without spaces CommonMark reads this as emphasis as well.
  same("5*6*78", "<p>5<em>6</em>78</p>");
});

test("inline code keeps its content literally", () => {
  same("`a *b* [c](https://e.org) <d>`", "<p><code>a *b* [c](https://e.org) &lt;d&gt;</code></p>");
  same("`` a`b ``", "<p><code>a`b</code></p>");
  same("`open", "<p>`open</p>");
  same("`a``", "<p>`a``</p>");
});

test("links", () => {
  same("[a](https://e.org) b", `<p>${a("https://e.org", "a")} b</p>`);
  same('[a](https://e.org "Title")', `<p>${a("https://e.org", "a")}</p>`);
  same("[](https://e.org)", `<p>${a("https://e.org")}</p>`);
  same("See https://e.org/x?a=1, or (https://e.org/y).", `<p>See ${a("https://e.org/x?a=1")}, or (${a("https://e.org/y")}).</p>`);
  same("[app.py](src/app.py)", '<p><span class="path">app.py</span></p>');
  same("[a] (b) [c]", "<p>[a] (b) [c]</p>");
});

test("unicode goes through unharmed", () => {
  same("**Größe** 漢字 😀 *naïve* `ü` e\u0301", "<p><strong>Größe</strong> 漢字 😀 <em>naïve</em> <code>ü</code> e\u0301</p>");
  same("| Ä | 😀 |\n|---|---|\n| 漢 | é |", show("| Ä | 😀 |\n| - | - |\n| 漢 | é |"));
  assert.equal(codeOf(markdown("```\n😀 ß\u200d漢\n```")[0]), "😀 ß\u200d漢");
});

test("tables with alignment", () => {
  same("| L | C | R | N |\n|:--|:-:|--:|---|\n| 1 | **2** | 3 | 4 |",
    '<div class="table"><table><thead><tr><th>L</th><th class="center">C</th><th class="right">R</th><th>N</th></tr></thead>' +
    '<tbody><tr><td>1</td><td class="center"><strong>2</strong></td><td class="right">3</td><td>4</td></tr></tbody></table></div>');
});

test("table cells: escaped pipes, missing and extra cells, no outer pipes", () => {
  const rows = (text) => markdown(text)[0].querySelectorAll("tr").map((r) => r.children.map((c) => c.textContent));
  assert.deepEqual(rows("| a | b |\n|---|---|\n| `x \\| y` | z |"), [["a", "b"], ["x | y", "z"]]);
  assert.deepEqual(rows("a | b\n--- | ---\n1 | 2\n"), [["a", "b"], ["1", "2"]]);
  assert.deepEqual(rows("| a | b |\n|---|---|\n| 1 |\n| 1 | 2 | 3 |\n| | 2 |"), [["a", "b"], ["1"], ["1", "2"], ["", "2"]]);
  assert.deepEqual(rows("| a |\n|---|\n| 1 |"), [["a"], ["1"]]);
});

test("a table ends at the first line that is none, and needs its delimiter row", () => {
  assert.deepEqual(markdown("| a |\n|---|\n| 1 |\n\nafter").map((n) => n.localName), ["div", "p"]);
  same("a | b", "<p>a | b</p>");
  same("a | b\n---", "<p>a | b</p><hr>");
  same("| a | b |\n|---|", "<p>| a | b |\n|---|</p>");
});

test("nested lists", () => {
  same("- a\n  - b\n    - c\n  - d\n- e", "<ul><li>a<ul><li>b<ul><li>c</li></ul></li><li>d</li></ul></li><li>e</li></ul>");
  same("- a\n    - b\n- c", "<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>");
  same("1. a\n   - b\n2. c", '<ol start="1"><li>a<ul><li>b</li></ul></li><li>c</li></ol>');
  same("text\n* a\n+ b", "<p>text</p><ul><li>a</li><li>b</li></ul>");
});

test("ordered lists keep their first number, also across blank lines", () => {
  same("3. a\n4. b", '<ol start="3"><li>a</li><li>b</li></ol>');
  same("0) a", '<ol start="0"><li>a</li></ol>');
  same("1. a\n\n2. b", '<ol start="1"><li>a</li><li>b</li></ol>');
  assert.equal(markdown("1. a\n\n```\nx\n```\n\n2. b").at(-1).getAttribute("start"), "2");
  same("2026.5 is no list\n1.5 neither", "<p>2026.5 is no list\n1.5 neither</p>");
});

test("list items hold paragraphs, code and tasks", () => {
  same("- a\n\n  more\n- b", "<ul><li>a<p>more</p></li><li>b</li></ul>");
  same("- a\nlazy", "<ul><li>a\nlazy</li></ul>");
  const [list] = markdown("1. run\n   ```sh\n   if x\n     y\n\n   fi\n   ```\n2. done");
  assert.equal(codeOf(list), "if x\n  y\n\nfi");
  assert.equal(list.children.length, 2);
  same("- [x] a\n- [ ] b", '<ul><li class="task"><input type="checkbox" disabled checked>a</li><li class="task"><input type="checkbox" disabled>b</li></ul>');
});

test("quotes hold blocks", () => {
  same("> a\n> - b\n>\n> > c\nd", "<blockquote><p>a</p><ul><li>b</li></ul><blockquote><p>c</p></blockquote></blockquote><p>d</p>");
});

test("code blocks: language, literal content, fence lengths", () => {
  const [figure, after] = markdown("```Python title=x\n# *no*\n\n\n  | a |\n```\nafter");
  assert.equal(figure.querySelector("figcaption").children[0].textContent, "python");
  assert.equal(codeOf(figure), "# *no*\n\n\n  | a |");
  assert.equal(after.textContent, "after");
  assert.equal(codeOf(markdown("````md\n```js\nx\n```\n````")[0]), "```js\nx\n```");
  assert.equal(codeOf(markdown("~~~\n```\n~~~")[0]), "```");
  assert.equal(markdown("```\n```")[0].querySelector("figcaption").children[0].textContent, "text");
});

test("a code block that is still open shows what has arrived", () => {
  const nodes = markdown("before\n```js\nlet a = 1;\n\n# not a title");
  assert.equal(nodes.length, 2);
  assert.equal(codeOf(nodes[1]), "let a = 1;\n\n# not a title");
  assert.equal(markdown("```")[0].localName, "figure");
});

test("Copy takes the code, not the caption, and says so", async () => {
  const button = markdown("```js\na < b\n```")[0].querySelectorAll("button").at(-1);
  button.click();
  await Promise.resolve();
  assert.deepEqual(copied, ["a < b"]);
  assert.equal(button.textContent, "Copied");
  timers.pop()();
  assert.equal(button.textContent, "Copy");
});

test("highlighting tells comments, strings, numbers, keywords and calls apart", () => {
  const marks = (code) => highlight(code).filter((n) => typeof n !== "string").map((n) => [n.className, n.textContent]);
  assert.deepEqual(marks('return f("a", 42) // x'), [["t-k", "return"], ["t-f", "f"], ["t-s", '"a"'], ["t-n", "42"], ["t-c", "// x"]]);
  assert.deepEqual(marks("color: #ff0000"), []);
  assert.deepEqual(highlight("x".repeat(60001)), ["x".repeat(60001)], "a huge block is shown plain");
});

// ---------------------------------------------------------------- streaming
const ANSWER = `# Plan

Intro with **bold
text** and \`code\`.

1. First

   \`\`\`py
   def f():

       return "x"
   \`\`\`

2. Second
   - nested

   more

Table:

| a | b |
|:-:|--:|
| 1 | \`x\\|y\` |

> quote
> - item

\`\`\`\`md
\`\`\`js
let a;
\`\`\`

still code
\`\`\`\`

Last [link](https://e.org) *end*.
`;

test("every step of a streamed answer looks like the text so far", () => {
  const node = document.createElement("div");
  const stream = new Streaming(node, null);
  for (let i = 0; i < ANSWER.length; i++) {
    stream.push(ANSWER[i]);
    raf.paint();
    assert.equal(html(node.childNodes), show(ANSWER.slice(0, i + 1)), `after ${JSON.stringify(ANSWER.slice(0, i + 1).slice(-40))}`);
  }
  stream.finish();
  assert.equal(html(node.childNodes), show(ANSWER));
});

test("finished paragraphs are kept while the rest arrives, and one frame draws many deltas", () => {
  const node = document.createElement("div");
  const stream = new Streaming(node, null);
  stream.push("one\n\n");
  stream.push("two\n");
  assert.equal(raf.waiting.size, 1);
  raf.paint();
  stream.push("three\n");
  raf.paint();
  const first = node.childNodes[0];
  stream.push("\nfour");
  raf.paint();
  assert.equal(node.childNodes[0], first);
  assert.equal(node.textContent, "onetwo\nthreefour");
  stream.push("!");
  stream.finish();
  assert.equal(raf.waiting.size, 0, "no frame draws the tail a second time");
  assert.equal(node.textContent, "onetwo\nthreefour!");
});

// ---------------------------------------------------------------- speed
// The limit is far above what these take (a few ms each) and far below what a
// pattern that backtracks would need.
const quick = (text, render = markdown) => {
  const from = performance.now();
  render(text);
  const took = performance.now() - from;
  assert.ok(took < 1500, `${took.toFixed(0)} ms for ${text.length} characters of ${JSON.stringify(text.slice(0, 20))}`);
};

test("long input is rendered quickly", () => {
  quick("word ".repeat(100_000));
  quick("A line with **bold**, `code` and https://e.org/x.\n\n".repeat(4000));
  quick("- item\n".repeat(10_000));
  quick(`| a | b |\n|---|---|\n${"| 1 | 2 |\n".repeat(5000)}`);
  quick(`\`\`\`js\n${"const a = f(1); // x\n".repeat(20_000)}`);
  quick("x".repeat(500_000));
});

test("marks that never close do not backtrack", () => {
  for (const piece of ["**a ", "*a ", "_a ", "~~a ", "[a](b", '[a](b "', "`a``b```c", "https://", "<", "\\", "|-", "- ", "1. "])
    quick(`x ${piece.repeat(Math.floor(10_000 / piece.length))}`);
  for (const text of [`# ${"#".repeat(10_000)}x`, `# ${" ".repeat(10_000)}x`, `a|b\n${" ".repeat(10_000)}-x`, `a|b\n${"|-".repeat(5000)}x`, "[".repeat(10_000), `${"-".repeat(10_000)}x`])
    quick(text);
  for (const code of ["/*", '"', "'", '"""', "`", "<!--", "\\", "1_"]) quick(code.repeat(Math.floor(20_000 / code.length)), highlight);
});

// ---------------------------------------------------------------- once broken
test("a long run of backticks inside a line is quick", () => {
  const from = performance.now();
  inline(`a${"`".repeat(1500)}`);
  assert.ok(performance.now() - from < 60);
});

test("thousands of nested quotes do not overflow the stack", () => {
  assert.doesNotThrow(() => markdown(">".repeat(20_000)));
});

test("thousands of nested bullets do not overflow the stack", () => {
  assert.doesNotThrow(() => markdown("+ - ".repeat(10_000)));
});

test("a table right below a line of text is a table", () => {
  assert.deepEqual(markdown("Result:\n| a | b |\n|---|---|\n| 1 | 2 |").map((n) => n.localName), ["p", "div"]);
});

test("two blank lines inside a list item's code block", () => {
  const nodes = markdown("1. run\n   ```py\n   a\n\n\n   b\n   ```\n2. done");
  assert.equal(nodes.length, 1);
  assert.equal(codeOf(nodes[0]), "a\n\n\nb");
});

test("```code``` within one line does not open a block", () => {
  same("```foo```\ntext", "<p><code>foo</code>\ntext</p>");
});

test("a link address may contain parentheses", () => {
  const url = "https://en.wikipedia.org/wiki/Loom_(disambiguation)";
  same(`[Loom](${url})`, `<p>${a(url, "Loom")}</p>`);
  same(`See ${url} now`, `<p>See ${a(url)} now</p>`);
});

test("***bold italic***", () => {
  assert.equal(markdown("***x***")[0].textContent, "x");
});

test("a backslash makes a mark literal", () => {
  same("\\*a\\* and \\_b\\_", "<p>*a* and _b_</p>");
});

test("underscores inside words with umlauts are literal", () => {
  same("fuß_ball_übung", "<p>fuß_ball_übung</p>");
});

test("code inside a link label", () => {
  same("[`f()`](https://e.org)", `<p>${a("https://e.org", "<code>f()</code>")}</p>`);
});
