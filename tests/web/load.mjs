// Runs the page's own scripts, unchanged, against the DOM in dom.mjs.
import { readFileSync } from "node:fs";
import { compileFunction } from "node:vm";
import { createDocument } from "./dom.mjs";

const WEB = new URL("../../loom/desktop/web/", import.meta.url);
export const source = (name) => readFileSync(new URL(name, WEB), "utf8");

// The scripts are ES modules served from "/". Wrapped in an async function they
// get their globals as parameters, and keep their file name and line numbers.
function run(name, scope, exports = "") {
  const code = source(name).replace(/^import \{.*\} from "\/markdown\.js";/m, "").replace(/^export (?=function|class|const)/gm, "");
  const body = `return (async () => {${code}\n${exports}})()`;
  return compileFunction(body, Object.keys(scope), { filename: name })(...Object.values(scope));
}

function frames() {
  let id = 0;
  const waiting = new Map();
  return {
    requestAnimationFrame: (fn) => { waiting.set(++id, fn); return id; },
    cancelAnimationFrame: (n) => waiting.delete(n),
    paint: () => { const now = [...waiting.values()]; waiting.clear(); now.forEach((fn) => fn()); },
    waiting,
  };
}

export async function loadMarkdown({ document = createDocument(), navigator = {}, setTimeout = () => 0, raf = frames() } = {}) {
  const { requestAnimationFrame, cancelAnimationFrame } = raf;
  const api = await run("markdown.js", { document, navigator, setTimeout, requestAnimationFrame, cancelAnimationFrame },
    "return { el, inline, highlight, markdown, Streaming };");
  return { ...api, document, raf };
}

export const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((done) => setImmediate(done)); };

const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => data });
export const failure = (status, error) => ({ failure: true, status, error });

// The whole page: index.html, app.js, a host that answers from `routes`
// ({"chats/a": data | (body) => data | promise}) and an event stream.
export async function loadPage({ chats = [], routes = {}, models = [], platform = "MacIntel", state = {} } = {}) {
  const document = createDocument(source("index.html"));
  const raf = frames();
  const clock = { now: 1_000_000 };
  const calls = [];
  const notes = [];
  const streams = [];
  const table = {
    state: () => ({ chats: structuredClone(chats), projects: ["/home/me/proj"], prefs: {}, home: "/home/me", version: "1", ...state }),
    models: () => ({ models, servers: {}, default: "splash/org/Main-GGUF:Q4" }),
    prefs: {},
    ...routes,
  };
  const fetch = async (url, init = {}) => {
    const path = url.replace(/^\/api\//, "");
    const body = init.body === undefined ? undefined : JSON.parse(init.body);
    calls.push({ path, body });
    const route = table[path.split("?")[0]] ?? {};
    const data = await (typeof route === "function" ? route(body, path) : route);
    return data?.failure ? reply({ error: data.error }, data.status) : reply(data);
  };
  class EventSource { constructor(url) { this.url = url; streams.push(this); } }
  class Notification { static permission = "granted"; constructor(title, options) { notes.push({ title, ...options }); } }
  const navigator = { platform, clipboard: { writeText: async () => {} } };
  const setTimeout = () => 0;
  const markdown = await loadMarkdown({ document, navigator, setTimeout, raf });
  const { el, highlight, Streaming } = markdown;
  await run("app.js", {
    el, highlight, markdown: markdown.markdown, Streaming, document, navigator, fetch, EventSource, Notification,
    globalThis: { Notification }, window: { focus() {} }, innerWidth: 1200, innerHeight: 800,
    matchMedia: () => ({ matches: false, addEventListener() {} }), Date: Object.assign(class extends Date {}, { now: () => clock.now }),
    setTimeout, clearTimeout() {}, setInterval() {},
    requestAnimationFrame: raf.requestAnimationFrame, cancelAnimationFrame: raf.cancelAnimationFrame,
  });
  await settle();

  let seq = 0;
  const $ = (id) => document.getElementById(id);
  const page = {
    $, document, calls, notes, clock, paint: raf.paint, stream: streams[0],
    log: $("log"),
    text: () => $("log").textContent,
    all: (selector) => $("log").querySelectorAll(selector),
    one: (selector) => $("log").querySelector(selector),
    button: (label, root = document.body) => root.querySelectorAll("button").find((b) => b.textContent.includes(label)),
    // One event as the host sends it.
    emit(chat, event, at = ++seq) { seq = at; streams[0].onmessage({ data: JSON.stringify({ seq: at, chat, event }) }); },
    async open(title) { page.button(title, $("chats")).click(); await settle(); },
    sent: (path) => calls.filter((c) => c.path === path).map((c) => c.body),
  };
  return page;
}

export const chat = (id, more = {}) => ({
  id, title: `Chat ${id}`, kind: "code", project: "/home/me/proj", thread_id: `t-${id}`,
  options: {}, status: "idle", queued: [], updated: "2026-01-01T00:00:00", ...more,
});
export const snapshot = (row, events = [], more = {}) => ({ chat: row, events, approvals: [], seq: 0, ...more });
