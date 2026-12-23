// Markdown to DOM nodes. Never builds HTML from text: a model's output can hold
// anything a web page or a file on disk held, so every character of it goes in
// through textContent and the only elements are the ones made here.

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== "list" && key !== "role") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const PARENS = "\\([^\\s()<>]*\\)"; // one balanced level, as in …/Loom_(disambiguation)
const INLINE = new RegExp(
  [
    "\\\\(?<escaped>[!-\\/:-@\\[-`{-~])",
    // The run of backticks is taken whole or not at all: letting it shrink is cubic.
    "(?<!`)(?<ticks>`+)(?!`)(?<code>[\\s\\S]*?[^`])\\k<ticks>(?!`)",
    `!?\\[(?<label>[^\\]\\n]*)\\]\\(<?(?<href>(?:[^\\s()>]|${PARENS})+)>?(?:\\s+"[^"]*")?\\)`,
    "\\*\\*\\*(?=\\S)(?<both>[\\s\\S]*?\\S)\\*\\*\\*",
    "\\*\\*(?=\\S)(?<bold>[\\s\\S]*?\\S)\\*\\*",
    "~~(?=\\S)(?<strike>[\\s\\S]*?\\S)~~",
    "\\*(?=[^\\s*])(?<star>[^*\\n]*?[^\\s*])\\*(?!\\*)",
    "(?<![\\p{L}\\p{N}_])_(?=\\S)(?<under>[^_\\n]*?\\S)_(?![\\p{L}\\p{N}_])",
    `(?<bare>https?:\\/\\/(?:[^\\s<>"'\`()\\]]|${PARENS})*(?:[^\\s<>"'\`()\\].,;:!?]|${PARENS}))`,
  ].join("|"),
  "gu",
);

// `links: false` inside a link's own label.
export function inline(text, links = true) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    last = m.index + m[0].length;
    const g = m.groups;
    if (g.escaped !== undefined) out.push(g.escaped);
    else if (g.code !== undefined) out.push(el("code", {}, g.code.trim() || g.code));
    else if (g.href !== undefined) out.push(...(links ? [link(g.href, g.label ? inline(g.label, false) : g.href)] : inline(g.label, false)));
    else if (g.both !== undefined) out.push(el("strong", {}, el("em", {}, ...inline(g.both, links))));
    else if (g.bold !== undefined) out.push(el("strong", {}, ...inline(g.bold, links)));
    else if (g.strike !== undefined) out.push(el("s", {}, ...inline(g.strike, links)));
    else if (g.star !== undefined) out.push(el("em", {}, ...inline(g.star, links)));
    else if (g.under !== undefined) out.push(el("em", {}, ...inline(g.under, links)));
    else out.push(links ? link(g.bare, g.bare) : g.bare);
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function link(url, label) {
  if (!/^(https?:|mailto:)/i.test(url)) return el("span", { class: "path" }, label);
  // Opened by the host in the user's browser; the window itself never navigates.
  return el("a", { href: url, title: url, "data-external": url }, label);
}

const KEYWORDS = new Set(
  ("abstract and as async await break case catch class const continue def default del do elif else enum except export extends " +
    "false False finally fn for from func function global go if impl implements import in interface is lambda let match mod mut new nil None " +
    "not null or package pass private protected pub public raise return self static struct super switch this throw true True try type typeof " +
    "undefined use var void while with yield select insert update delete where join group order by limit create table echo then fi done esac local").split(" "),
);
const CODE = /(\/\*[\s\S]*?\*\/|(?:^|(?<=\s))#(?![\da-fA-F]{3,8}\b).*|\/\/.*|<!--[\s\S]*?-->)|("""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|\b(\d[\d_.]*(?:e[+-]?\d+)?|0x[\da-f]+)\b|([A-Za-z_]\w*)(?=(\s*\()?)/gim;

export function highlight(code) {
  if (code.length > 60000) return [code];
  const out = [];
  let last = 0;
  for (const m of code.matchAll(CODE)) {
    const kind = m[1] ? "c" : m[2] ? "s" : m[3] ? "n" : KEYWORDS.has(m[4]) ? "k" : m[5] ? "f" : "";
    if (!kind) continue;
    if (m.index > last) out.push(code.slice(last, m.index));
    out.push(el("span", { class: `t-${kind}` }, m[0]));
    last = m.index + m[0].length;
  }
  out.push(code.slice(last));
  return out;
}

const PREVIEW = new Set(["html", "svg"]);

function fence(lang, code, closed, onPreview) {
  const name = (lang || "").split(/[\s{:]/)[0].toLowerCase();
  const copy = el("button", { class: "link", type: "button" }, "Copy");
  copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(code);
    copy.textContent = "Copied";
    setTimeout(() => (copy.textContent = "Copy"), 1200);
  });
  const canPreview = closed && onPreview && (PREVIEW.has(name) || (name === "xml" && /<svg/i.test(code)));
  return el("figure", { class: "code" },
    el("figcaption", {}, el("span", {}, name || "text"),
      canPreview && el("button", { class: "link strong", type: "button", onclick: () => onPreview(code, name) }, "Open preview"), copy),
    el("pre", {}, el("code", {}, ...highlight(code))));
}

// A backtick fence has no backticks in its language: ```foo``` is inline code.
const FENCE = /^\s{0,3}(`{3,}(?!.*`)|~{3,})\s*(.*)$/;
const BLOCK = /^\s{0,3}(#{1,6}\s|>)/;
const DEEPEST = 40; // quotes and lists inside each other; further in, it is text
const LIST = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const TABLE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));

const startsTable = (lines, i) => lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") &&
  TABLE.test(lines[i + 1]) && cells(lines[i]).length === cells(lines[i + 1]).length;

export function markdown(text, onPreview, depth = 0) {
  if (depth > DEEPEST) return [el("p", {}, text)];
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m = line.match(FENCE);
    if (m) {
      const body = [];
      const end = new RegExp(`^\\s{0,3}${m[1][0]}{${m[1].length},}\\s*$`);
      i++;
      while (i < lines.length && !end.test(lines[i])) body.push(lines[i++]);
      out.push(fence(m[2], body.join("\n"), i < lines.length, onPreview));
      i++;
      continue;
    }
    if ((m = line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*$/))) {
      out.push(el(`h${Math.min(6, m[1].length + 1)}`, {}, ...inline(m[2])));
      i++;
      continue;
    }
    if (RULE.test(line)) { out.push(el("hr")); i++; continue; }
    if (/^\s{0,3}>/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s{0,3}>/.test(lines[i])) body.push(lines[i++].replace(/^\s{0,3}>\s?/, ""));
      out.push(el("blockquote", {}, ...markdown(body.join("\n"), onPreview, depth + 1)));
      continue;
    }
    if (startsTable(lines, i)) {
      const align = cells(lines[i + 1]).map((c) => (/^:.*:$/.test(c) ? "center" : /:$/.test(c) ? "right" : ""));
      const row = (tag, src) => el("tr", {}, cells(src).slice(0, align.length).map((c, n) => el(tag, { class: align[n] }, ...inline(c))));
      const head = row("th", line);
      const body = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) body.push(row("td", lines[i++]));
      out.push(el("div", { class: "table" }, el("table", {}, el("thead", {}, head), el("tbody", {}, body))));
      continue;
    }
    if (LIST.test(line)) {
      const [list, next] = readList(lines, i, onPreview, depth);
      out.push(list);
      i = next;
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !BLOCK.test(lines[i]) && !FENCE.test(lines[i]) &&
           !RULE.test(lines[i]) && !(para.length && (LIST.test(lines[i]) || startsTable(lines, i)))) para.push(lines[i++]);
    if (!para.length) para.push(lines[i++]);
    const nodes = [];
    para.forEach((p, n) => {
      if (n) nodes.push(/ {2,}$|\\$/.test(para[n - 1]) ? el("br") : "\n");
      nodes.push(p.replace(/\\$/, "").trimEnd());
    });
    // Inline marks may span lines: join the text runs between hard breaks.
    const joined = [];
    for (const n of nodes) typeof n === "string" && typeof joined.at(-1) === "string" ? (joined[joined.length - 1] += n) : joined.push(n);
    out.push(el("p", {}, joined.flatMap((n) => (typeof n === "string" ? inline(n) : [n]))));
  }
  return out;
}

function readList(lines, start, onPreview, depthOfList) {
  const first = lines[start].match(LIST);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const list = el(ordered ? "ol" : "ul", ordered ? { start: parseInt(first[2], 10) } : {});
  let i = start;
  while (i < lines.length) {
    const m = lines[i].match(LIST);
    if (!m || m[1].length < base || m[1].length > base + 1 || /\d/.test(m[2]) !== ordered) break;
    const indent = m[0].length - m[3].length;
    const body = [m[3]];
    i++;
    while (i < lines.length) {
      const depth = lines[i].match(/^\s*/)[0].length;
      if (!lines[i].trim()) {
        let ahead = i + 1;
        while (ahead < lines.length && !lines[ahead].trim()) ahead++;
        if (ahead < lines.length && lines[ahead].match(/^\s*/)[0].length > base) {
          while (i < ahead) { body.push(""); i++; }
          continue;
        }
        break;
      }
      if (depth > base) body.push(lines[i++].slice(Math.min(depth, indent)));
      else if (!LIST.test(lines[i]) && !BLOCK.test(lines[i]) && !FENCE.test(lines[i])) body.push(lines[i++]);
      else break;
    }
    const task = body[0].match(/^\[([ xX])\]\s+(.*)$/);
    if (task) body[0] = task[2];
    let nodes = markdown(body.join("\n"), onPreview, depthOfList + 1);
    if (nodes[0]?.tagName === "P") nodes = [...nodes[0].childNodes, ...nodes.slice(1)];
    list.append(el("li", { class: task ? "task" : undefined },
      task && el("input", { type: "checkbox", disabled: true, checked: task[1] !== " " }), nodes));
    if (!lines[i]?.trim() && LIST.test(lines[i + 1] ?? "") && lines[i + 1].match(/^\s*/)[0].length === base) i++;
  }
  return [list, i];
}

// Text that is still arriving. Re-rendering a long answer on every token is
// quadratic, so finished paragraphs are rendered once and only the tail again.
export class Streaming {
  constructor(node, onPreview) {
    this.node = node;
    this.onPreview = onPreview;
    this.text = "";
    this.done = 0;
    this.tail = [];
    this.frame = 0;
  }
  push(delta) {
    this.text += delta;
    this.frame ||= requestAnimationFrame(() => this.draw());
  }
  draw() {
    this.frame = 0;
    const cut = this.stable();
    this.tail.forEach((n) => n.remove());
    if (cut > this.done) {
      this.node.append(...markdown(this.text.slice(this.done, cut), this.onPreview));
      this.done = cut;
    }
    this.tail = markdown(this.text.slice(this.done), this.onPreview);
    this.node.append(...this.tail);
  }
  stable() {
    let fenced = false, at = this.done, pos = this.done;
    const lines = this.text.slice(this.done).split("\n");
    lines.pop(); // the last line may still grow
    lines.forEach((line, n) => {
      pos += line.length + 1;
      if (FENCE.test(line)) fenced = !fenced;
      const next = lines[n + 1];
      if (!fenced && !line.trim() && next !== undefined && next.trim() && !/^\s/.test(next) && !LIST.test(next)) at = pos;
    });
    return at;
  }
  finish() {
    cancelAnimationFrame(this.frame);
    this.node.replaceChildren(...markdown(this.text, this.onPreview));
  }
}
