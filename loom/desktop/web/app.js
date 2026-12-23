import { el, markdown, Streaming } from "/markdown.js";

const $ = (id) => document.getElementById(id);
const mac = navigator.platform.startsWith("Mac");
const MODES = [
  ["default", "Ask first", "Edits and commands wait for your approval"],
  ["accept-edits", "Accept edits", "File edits go through; commands still ask"],
  ["plan", "Plan", "Reads only, then proposes a plan to approve"],
  ["yolo", "Auto-approve", "Nothing asks. Your deny rules still apply"],
];
const EFFORTS = [["", "Default effort"], ["none", "No thinking"], ["low", "Low effort"], ["medium", "Medium effort"], ["high", "High effort"], ["xhigh", "Maximum effort"]];

const app = {
  state: { chats: [], projects: [], prefs: {} },
  models: { models: [], servers: {}, default: "" },
  current: null,      // the open chat's id, or null on a start page
  draft: null,        // {kind, project} of a chat that has no first message yet
  view: null,         // the open chat's Transcript
  images: [],
  files: [],
  unread: new Set(),
  loading: 0, // the ticket of the chat being opened
  tickets: 0,
};

// ---------------------------------------------------------------- talking to the host
async function api(path, body) {
  const reply = await fetch(`/api/${path}`, body === undefined ? {} : { method: "POST", body: JSON.stringify(body) });
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.error || `Loom answered ${reply.status}`);
  return data;
}
const act = (action, body = {}) => api(`chats/${app.current}/${action}`, body).catch(fail);
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => ($("toast").hidden = true), 5000);
}
const fail = (error) => toast(error.message || String(error));

function listen() {
  const source = new EventSource("/api/events");
  let dropped = false;
  source.onopen = async () => {
    if (!dropped) return;
    dropped = false;            // what was said meanwhile is in the transcript
    await refresh();
    if (app.current) open(app.current);
  };
  source.onerror = () => (dropped = true);
  source.onmessage = ({ data }) => {
    const { seq, chat, event } = JSON.parse(data);
    if (event.type === "chat") return upsert(event.chat);
    if (event.type === "deleted") return removed(event.id);
    if (chat === app.current && app.view) {
      if (app.loading) app.view.early.push([seq, event]);
      else if (seq > app.view.seq) app.view.add(event);
    } else if (event.type === "turn_end" || event.type === "approval") {
      app.unread.add(chat);
      drawChats();
      notify(chat, event);
    }
    if (chat === app.current && document.hidden && ["turn_end", "approval"].includes(event.type)) notify(chat, event);
  };
}
function notify(id, event) {
  if (globalThis.Notification?.permission !== "granted") return;
  const title = chatRow(id)?.title || "Loom";
  const note = new Notification(title, { body: event.type === "approval" ? `Wants to run ${event.name}` : "Finished", tag: id });
  note.onclick = () => { window.focus(); open(id); };
}

// ---------------------------------------------------------------- numbers and names
const tokens = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${(n / 1000).toFixed(n < 1e4 ? 1 : 0)}K` : `${n || 0}`);
const money = (v) => (v >= 1 ? `$${v.toFixed(2)}` : v > 0 && v < 0.001 ? "<$0.001" : `$${(v || 0).toFixed(3)}`);
const base = (path) => path.split(/[\\/]/).filter(Boolean).pop() || path;
const tilde = (path) => (app.state.home && path.startsWith(app.state.home) ? "~" + path.slice(app.state.home.length) : path);
const chatRow = (id) => app.state.chats.find((c) => c.id === id);
const model = (id) => app.models.models.find((m) => m.id === id);
const isLocal = (id) => model(id)?.local ?? /^(ollama|splash)[/:]/.test(id || "");
const modelName = (id) => (model(id)?.name || id || "").split("/").pop().replace(/-GGUF(?=:|$)/, "");

// ---------------------------------------------------------------- the transcript
const VERBS = {
  read_file: "Read", ls: "List", glob: "Find files", grep: "Search", write_file: "Write", edit_file: "Edit", execute: "Run",
  web_fetch: "Fetch page", web_search: "Search web", write_todos: "Plan", consult: "Ask advisor", delete: "Delete",
};

class Transcript {
  constructor(root, seq = 0) {
    Object.assign(this, { root, seq, early: [], tools: new Map(), asks: new Map(), lanes: new Map(), local: true, live: false });
  }
  // A lane is where one agent's output goes: the page, or inside its `task` card.
  lane(agent) {
    if (!this.lanes.has(agent)) {
      const home = agent && this.tools.get(agent)?.sub;
      this.lanes.set(agent, { node: home || this.root, work: home || null, open: null });
    }
    return this.lanes.get(agent);
  }
  close(lane) {
    if (!lane.open) return;
    if (lane.open.kind === "text") lane.open.stream.finish();
    else {
      const s = Math.round((Date.now() - lane.open.at) / 1000);
      lane.open.node.open = false;
      lane.open.label.textContent = this.live && s > 0 ? `Thought for ${s} s` : "Thought";
    }
    lane.open = null;
  }
  work(lane, agent) {
    if (agent) return lane.node;
    if (!lane.work) {
      lane.work = el("div", { class: `work ${this.local ? "on-local" : "on-cloud"}` });
      this.root.append(lane.work);
    }
    return lane.work;
  }
  add(event) {
    const stick = atEnd();
    this[`on_${event.type}`]?.(event);
    if (stick) toEnd();
  }
  on_user(e) {
    this.closeAll();
    this.root.append(el("div", { class: "user" }, (e.images || []).map((src) => el("img", { src, alt: "Attached image" })), e.text));
    this.lanes.clear();
    this.busy(true);
  }
  on_turn_start(e) {
    this.local = e.local;
    this.busy(true, e.local ? "Working on this machine" : "Working in the cloud");
  }
  on_text(e) {
    const lane = this.lane(e.agent);
    if (lane.open?.kind !== "text") {
      this.close(lane);
      const node = el("div", { class: "md" });
      if (e.agent) lane.node.append(node);
      else { lane.work = null; this.root.append(node); }
      lane.open = { kind: "text", stream: new Streaming(node, preview) };
    }
    lane.open.stream.push(e.delta);
    this.keepBusyLast();
  }
  on_thinking(e) {
    const lane = this.lane(e.agent);
    if (lane.open?.kind !== "thinking") {
      this.close(lane);
      const label = el("summary", {}, "Thinking…");
      const body = el("div");
      const node = el("details", { class: "think" }, label, body);
      this.work(lane, e.agent).append(node);
      lane.open = { kind: "thinking", node, label, body, at: Date.now() };
    }
    lane.open.body.append(e.delta);
    if (lane.open.node.open) lane.open.body.scrollTop = lane.open.body.scrollHeight;
    this.keepBusyLast();
  }
  on_tool(e) {
    const lane = this.lane(e.agent);
    this.close(lane);
    const state = el("span", { class: "state" }, "running");
    const head = el("summary", {}, el("b", {}, e.role ? e.role : VERBS[e.name] || e.name.replaceAll("_", " ")));
    const node = el("details", { class: "tool busy" }, head);
    const card = { node, state, event: e };
    if (e.name === "task" || e.name === "consult") {
      head.append(el("span", { class: "brief" }, e.prompt || ""),
        e.model && el("span", { class: e.local ? "local" : "cloud", title: e.local ? "Ran on this machine" : "Billed" }, modelName(e.model)) || "");
      card.sub = el("div", { class: `sub work ${e.local ? "on-local" : "on-cloud"}` }, el("div", { class: "prompt" }, e.prompt || ""));
      node.append(card.sub);
      node.open = this.live;
    } else {
      head.append(el("span", { class: "brief" }, e.name === "write_todos" ? "" : e.brief || ""));
      if (e.todos) { node.append(todos(e.todos)); node.open = true; }
      else if (e.diff?.length) { node.append(el("div", { class: "out" }, diff(e.diff))); node.open = this.live; }
      else if (e.args?.command) node.append(el("div", { class: "out" }, el("pre", {}, e.args.command)));
    }
    head.append(state);
    this.work(lane, e.agent).append(node);
    if (e.id) this.tools.set(e.id, card);
    this.keepBusyLast();
  }
  on_tool_result(e) {
    const card = this.tools.get(e.id);
    if (!card) return;
    if (card.sub) { const lane = this.lanes.get(e.id); if (lane) this.close(lane); }
    card.node.classList.remove("busy");
    card.node.classList.toggle("bad", e.error);
    const lines = e.text ? e.text.split("\n").length : 0;
    const declined = e.text.startsWith("[policy]");
    card.state.textContent = declined ? "not run" : e.error ? "failed" : card.event.diff?.length || card.event.todos || card.sub ? "done" : lines > 1 ? `${lines} lines` : "done";
    if (card.sub) card.sub.append(el("div", { class: "md" }, markdown(e.text, preview)));
    else if (e.text && !card.event.todos && (!card.event.diff?.length || e.error || declined))
      card.node.append(el("div", { class: "out" }, el("pre", {}, e.text + (e.truncated ? "\n… the model saw the rest" : ""))));
    if (card.sub) card.node.open = false;
  }
  on_approval(e) {
    if (this.asks.has(e.id)) return;
    this.busy(false);
    // The card shows the same diff or command; once is enough.
    const twin = [...this.tools.values()].findLast((c) => c.event.name === e.name && c.node.classList.contains("busy"));
    if (twin) twin.node.open = false;
    const feedback = el("input", { placeholder: "Or tell Loom what to do instead", "aria-label": "What to do instead" });
    const answer = (choice) => act("answer", { id: e.id, choice, feedback: feedback.value });
    const args = Object.entries(e.args || {}).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]);
    const node = el("form", { class: "ask", onsubmit: (ev) => { ev.preventDefault(); answer("no"); } },
      el("h3", {}, `${VERBS[e.name] || e.name}${e.reason === "requires approval" ? "?" : ` ${e.reason}?`}`),
      el("dl", {}, args), e.diff?.length ? el("div", { class: "out" }, diff(e.diff)) : null,
      el("div", { class: "actions" },
        el("button", { class: "primary", type: "button", onclick: () => answer("yes") }, "Allow once"),
        el("button", { type: "button", onclick: () => answer("always"), title: "Until this chat's engine restarts" }, `Always allow ${e.remember}`),
        el("button", { type: "submit" }, "Don't allow"), feedback));
    this.asks.set(e.id, node);
    this.root.append(node);
    node.querySelector(".primary").focus({ preventScroll: true });
  }
  on_approval_done(e) {
    this.asks.get(e.id)?.remove();
    this.asks.delete(e.id);
    if (!this.asks.size) this.busy(true, "Working");
    if (this.live) $("input").focus({ preventScroll: true });
  }
  on_notice(e) {
    this.closeAll();
    this.root.append(el("div", { class: `notice ${e.level || ""}` }, e.text));
    this.keepBusyLast();
  }
  on_undone(e) {
    this.root.append(el("div", { class: "notice" }, e.files.length ? `Restored ${e.files.length} file(s): ${e.files.join(", ")}` : "Nothing to undo."));
  }
  on_compacted(e) {
    this.root.append(el("div", { class: "notice" }, e.ok ? "Conversation compacted. A summary goes along with your next message." : "Nothing was compacted."));
  }
  on_turn_end(e) {
    this.closeAll();
    this.busy(false);
    for (const card of this.tools.values()) if (card.node.classList.contains("busy")) {
      card.node.classList.remove("busy");
      card.state.textContent = "stopped";
    }
    this.asks.forEach((n) => n.remove());
    this.asks.clear();
    if (e.receipt) this.root.append(...receipt(e));
    else if (e.status !== "complete") this.root.append(el("div", { class: "notice bad" }, "The turn failed."));
    if (e.plan_ready && this.live) this.root.append(planCard());
    if (this.live && !$("panel").hidden && panel.kind === "changes") showChanges();
  }
  closeAll() { this.lanes.forEach((lane) => this.close(lane)); this.lanes.forEach((lane, id) => { if (!id) lane.work = null; }); }
  busy(on, text) {
    this.spinner?.remove();
    this.spinner = null;
    if (!on) return;
    this.spinner = el("div", { class: "notice" }, text || "Starting");
    this.root.append(this.spinner);
  }
  keepBusyLast() { if (this.spinner && this.root.lastChild !== this.spinner) this.root.append(this.spinner); }
}

function todos(items) {
  const mark = { completed: "✓", in_progress: "→", pending: "·" };
  return el("ul", { class: "todos" }, items.map((t) => el("li", { class: t.status }, `${mark[t.status] || "·"} ${t.content}`)));
}
function diff(lines) {
  return el("div", { class: "diff" }, lines.map((line) => {
    const kind = /^(\+\+\+|---|@@|diff |index |new file|deleted file|similarity|rename)/.test(line) ? "h" : line[0] === "+" ? "a" : line[0] === "-" ? "d" : "";
    return el("div", { class: kind }, line || " ");
  }));
}
function receipt(e) {
  const t = e.receipt.turn;
  const total = t.local_tokens + t.cloud_tokens || 1;
  const parts = [];
  if (e.status !== "complete") parts.push(e.status === "interrupted" ? "Stopped" : "Failed");
  if (t.local_tokens) parts.push(`${tokens(t.local_tokens)} tokens here, free`);
  if (t.cloud_tokens) parts.push(`${tokens(t.cloud_tokens)} in the cloud, ${t.estimated ? "about " : ""}${money(t.cost_usd)}`);
  if (t.saved_usd >= 0.001) parts.push(`saved ~${money(t.saved_usd)}`);
  const s = e.receipt.session;
  if (s.cost_usd > t.cost_usd) parts.push(`${money(s.cost_usd)} this session`);
  const table = el("div", { class: "table roles", hidden: true }, el("table", {},
    el("thead", {}, el("tr", {}, ["Role", "Model", "Calls", "In", "Out", "Cost"].map((h, n) => el("th", { class: n > 1 ? "right" : "" }, h)))),
    el("tbody", {}, e.receipt.roles.map((r) => el("tr", {}, el("td", {}, r.role), el("td", { class: r.local ? "local" : "cloud" }, modelName(r.model)),
      [r.calls, tokens(r.input_tokens), tokens(r.output_tokens), r.local ? "free" : money(r.cost_usd)].map((v) => el("td", { class: "right" }, String(v))))))));
  const bar = el("div", { class: "receipt" },
    el("span", { class: "selvage", "aria-hidden": "true" }, el("i", { class: "l", style: `width:${(100 * t.local_tokens) / total}%` }), el("i", { class: "c", style: `width:${(100 * t.cloud_tokens) / total}%` })),
    el("button", { type: "button", title: "Show who used what", onclick: () => (table.hidden = !table.hidden) }, parts.join(", ") || "No tokens used"));
  return [bar, table];
}
function planCard() {
  const go = async (mode) => {
    card.remove();
    await setOption("mode", mode);
    send("The plan you just presented is APPROVED and plan mode is now off. Implement the plan step by step, verifying as you go. If reality diverges from the plan, adapt and say so.");
  };
  const card = el("div", { class: "ask" }, el("h3", {}, "Carry out this plan?"), el("div", { class: "actions" },
    el("button", { class: "primary", type: "button", onclick: () => go("accept-edits") }, "Yes, accept edits"),
    el("button", { type: "button", onclick: () => go("default") }, "Yes, ask before each edit"),
    el("button", { type: "button", onclick: () => { card.remove(); $("input").focus(); } }, "Keep planning")));
  return card;
}

const scroll = $("scroll");
const atEnd = () => scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 90;
const toEnd = () => requestAnimationFrame(() => (scroll.scrollTop = scroll.scrollHeight));
scroll.addEventListener("scroll", () => ($("to-end").hidden = atEnd()), { passive: true });
$("to-end").onclick = toEnd;

// ---------------------------------------------------------------- chats
async function refresh() {
  app.state = await api("state");
  drawChats();
}
function upsert(row) {
  const at = app.state.chats.findIndex((c) => c.id === row.id);
  if (at >= 0) app.state.chats[at] = row; else app.state.chats.unshift(row);
  if (row.project && !app.state.projects.includes(row.project)) app.state.projects.unshift(row.project);
  drawChats();
  if (row.id === app.current) drawHead();
}
function removed(id) {
  app.state.chats = app.state.chats.filter((c) => c.id !== id);
  drawChats();
  if (id === app.current) start("chat");
}
function drawChats() {
  const q = $("search").value.trim().toLowerCase();
  const rows = app.state.chats.filter((c) => !q || `${c.title} ${c.project}`.toLowerCase().includes(q))
    .sort((a, b) => b.updated.localeCompare(a.updated));
  const line = (c) => el("button", { class: "chat", type: "button", "aria-current": String(c.id === app.current), onclick: () => open(c.id), title: c.title,
      oncontextmenu: (ev) => { ev.preventDefault(); chatMenu(c.id, ev); } },
    el("span", {}, c.title || (c.kind === "code" ? "New session" : "New chat")),
    c.status !== "idle" ? el("i", { class: c.status, title: c.status === "waiting" ? "Waiting for your approval" : "Working" }) : app.unread.has(c.id) ? el("i", { class: "unread", title: "New answer" }) : null);
  const groups = app.state.projects.map((p) => [p, rows.filter((c) => c.kind === "code" && c.project === p)]).filter(([, list]) => list.length || !q);
  const chats = rows.filter((c) => c.kind === "chat");
  $("chats").replaceChildren(
    ...groups.flatMap(([p, list]) => [
      el("h2", { title: p }, el("span", {}, base(p)), el("button", { type: "button", "aria-label": `New session in ${base(p)}`, onclick: () => start("code", p) }, "＋")), ...list.map(line)]),
    ...(chats.length ? [el("h2", {}, el("span", {}, "Chats")), ...chats.map(line)] : []));
}
$("search").oninput = drawChats;

async function open(id) {
  const ticket = (app.loading = ++app.tickets);
  Object.assign(app, { current: id, draft: null });
  app.unread.delete(id);
  const log = el("div");
  const view = (app.view = new Transcript(log));
  drawChats();
  drawHead();
  try {
    const snap = await api(`chats/${id}`);
    if (ticket !== app.loading) return;
    snap.events.forEach((e) => view.add(e));
    snap.approvals.forEach((e) => view.add(e));
    view.seq = snap.seq;
    if (snap.chat.status === "idle") view.busy(false);
    view.live = true;
    $("log").replaceChildren(log);
    app.loading = 0;
    view.early.filter(([seq]) => seq > snap.seq).forEach(([, e]) => view.add(e));
    toEnd();
  } catch (error) {
    if (ticket !== app.loading) return; // another chat was opened meanwhile
    app.loading = 0;
    fail(error);
  }
  $("input").focus();
}

// A new chat exists only on screen until its first message.
function start(kind, project = "") {
  app.loading = 0;
  Object.assign(app, { current: null, view: null, draft: { kind, project, options: { ...(app.state.prefs.defaults || {}) } } });
  if (kind === "chat") app.draft.options.mode = "default";
  drawChats();
  drawHead();
  const node = el("div", { class: "start" });
  if (kind === "chat") {
    node.append(el("h2", {}, "What do you want to know?"), el("p", {}, "Ask anything, or have a page, chart or small tool drawn next to the chat. For work on your files, start a code session."));
    node.append(folders());
  } else if (!project) {
    node.append(el("h2", {}, "Which project?"), el("p", {}, "Loom reads, edits and runs things in one folder. It asks before it touches anything outside."), folders());
  } else {
    node.append(el("h2", {}, `What should change in ${base(project)}?`), el("p", {}, tilde(project)));
    api(`terminal?project=${encodeURIComponent(project)}`).then((rows) => {
      if (!rows.length || app.draft?.project !== project) return;
      node.append(el("h3", {}, "Continue from the terminal"), el("div", { class: "choices" }, rows.slice(0, 6).map((r) =>
        el("button", { type: "button", onclick: async () => { try { const row = await api("terminal", { project, thread_id: r.thread_id }); upsert(await api(`chats/${row.id}`).then((s) => s.chat)); open(row.id); } catch (e) { fail(e); } } },
          el("b", {}, r.title.slice(0, 60)), el("span", {}, String(r.updated).replace("T", " "))))));
    }).catch(fail);
  }
  $("log").replaceChildren(node);
  $("input").focus();
}
function folders() {
  return el("div", { class: "choices" },
    app.state.projects.slice(0, 6).map((p) => el("button", { type: "button", onclick: () => start("code", p) }, el("b", {}, base(p)), el("span", {}, tilde(p)))),
    el("button", { type: "button", onclick: pickFolder }, el("b", {}, "Open a folder…"), el("span", {}, "Start a code session there")));
}
async function pickFolder() {
  try {
    let path;
    if (app.state.can_pick_folder) path = (await api("projects/pick", {})).path;
    else {
      const typed = await askText("Open a folder", "Full path of the project folder", app.state.home + "/");
      if (typed) path = (await api("projects/add", { path: typed })).path;
    }
    if (!path) return;
    await refresh();
    start("code", path);
  } catch (error) { fail(error); }
}

function options() { return app.draft ? app.draft.options : chatRow(app.current)?.options || {}; }
function drawHead() {
  const row = app.draft || chatRow(app.current) || {};
  const opts = options();
  const code = row.kind === "code";
  $("title").textContent = app.draft ? (code ? "New code session" : "New chat") : row.title || "";
  $("where").textContent = row.project ? tilde(row.project) : "";
  document.title = $("title").textContent ? `${$("title").textContent} · Loom` : "Loom";
  $("chat-menu").hidden = !app.current;
  $("show-changes").hidden = !(code && row.project);
  const chosen = opts.model || app.models.default;
  $("pick-model").textContent = chosen ? modelName(chosen) : "Pick a model";
  $("pick-model").className = `pick ${chosen ? (isLocal(chosen) ? "local" : "cloud") : ""}`;
  $("pick-model").title = chosen ? `${chosen}: ${isLocal(chosen) ? "runs on this machine, free" : "runs in the cloud, billed"}` : "";
  $("pick-mode").hidden = !code;
  $("pick-mode").textContent = MODES.find(([id]) => id === (opts.mode || "default"))[1];
  $("pick-effort").hidden = !model(chosen)?.effort;
  $("pick-effort").textContent = EFFORTS.find(([id]) => id === (opts.effort || app.models.effort || ""))?.[1] || "Default effort";
  $("local-only").setAttribute("aria-pressed", String(!!opts.local_only));
  $("local-only").title = opts.local_only ? "Nothing in this chat goes to a cloud model" : "Keep this chat off every cloud model";
  const busy = row.status && row.status !== "idle";
  $("stop").hidden = !busy;
  $("send").textContent = busy ? "Queue" : "Send";
  $("input").placeholder = code ? (row.project ? "Describe the change. @ mentions a file" : "Choose a folder first") : "Message Loom";
  $("hint").textContent = opts.local_only && !isLocal(chosen) ? "Local only is on: this runs on your local general-purpose model instead." : code && opts.mode === "yolo" ? "Auto-approve is on: commands run without asking." : "";
  $("queue").replaceChildren(...(row.queued || []).map((text, index) => el("div", { class: "chip" }, el("span", {}, `Next: ${text}`),
    el("button", { type: "button", "aria-label": "Take back", onclick: async () => { const r = await act("unqueue", { index }); if (r?.text && !$("input").value) { $("input").value = r.text; grow(); } } }, "✕"))));
}
async function setOption(name, value) {
  if (app.draft) app.draft.options[name] = value;
  else {
    const row = chatRow(app.current);
    row.options = { ...row.options, [name]: value };
    await act("options", { [name]: value });
  }
  const defaults = { ...(app.state.prefs.defaults || {}), [name]: value };
  if (name === "mode") delete defaults.mode; // a new session always starts by asking
  app.state.prefs.defaults = defaults;
  api("prefs", { defaults }).catch(fail);
  drawHead();
}

// ---------------------------------------------------------------- composer
const input = $("input");
const grow = () => { input.style.height = "auto"; input.style.height = `${input.scrollHeight}px`; };
async function send(text) {
  const images = app.images.map(({ mime, data }) => ({ mime, data }));
  const quoted = app.files.map((f) => `[Attached file: ${f.name}]\n\`\`\`\n${f.text}\n\`\`\``);
  const full = [text, ...quoted].filter(Boolean).join("\n\n");
  if (!full.trim() && !images.length) return;
  if (app.draft?.kind === "code" && !app.draft.project) return pickFolder();
  const kept = [app.images, app.files];
  [app.images, app.files] = [[], []];
  drawAttached();
  try {
    if (app.draft) {
      const snap = await api("chats", { kind: app.draft.kind, project: app.draft.project, options: app.draft.options });
      upsert(snap.chat);
      await open(snap.chat.id);
    }
    await api(`chats/${app.current}/send`, { text: full, images });
    toEnd();
  } catch (error) {
    [app.images, app.files] = kept;
    drawAttached();
    input.value ||= text;
    grow();
    fail(error);
  }
}
$("composer").onsubmit = (event) => {
  event.preventDefault();
  const text = input.value;
  input.value = "";
  grow();
  closeMenu();
  if (globalThis.Notification?.permission === "default") Notification.requestPermission();
  if (app.current && /^\/(undo|compact)\s*$/.test(text)) return act(text.trim().slice(1));
  send(text);
};
$("stop").onclick = () => act("interrupt");
input.oninput = () => { grow(); mention(); };
input.onkeydown = (event) => {
  if (menuKeys(event)) return;
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  else if (event.key === "Tab" && event.shiftKey && !$("pick-mode").hidden) {
    event.preventDefault();
    const at = MODES.findIndex(([id]) => id === (options().mode || "default"));
    setOption("mode", MODES[(at + 1) % MODES.length][0]);
  }
};
async function mention() {
  const project = app.draft?.project || chatRow(app.current)?.project;
  const found = input.value.slice(0, input.selectionStart).match(/(?:^|\s)@([\w./-]*)$/);
  if (!project || !found) { if (menu.owner === "mention") closeMenu(); return; }
  const files = await api(`files?project=${encodeURIComponent(project)}&q=${encodeURIComponent(found[1])}`).catch(() => []);
  if (!files.length) return closeMenu();
  showMenu("mention", input, files.map((name) => ({ label: base(name), note: name, run: () => {
    const end = input.selectionStart, from = end - found[1].length;
    input.setRangeText(`${name} `, from, end, "end");
    input.focus();
  } })));
}

const IMAGE = /^image\/(png|jpeg|gif|webp)$/;
async function attach(list) {
  for (const file of list) {
    if (IMAGE.test(file.type)) {
      const url = await new Promise((done) => { const r = new FileReader(); r.onload = () => done(r.result); r.readAsDataURL(file); });
      app.images.push({ name: file.name, mime: file.type, data: url.split(",")[1], url });
      continue;
    }
    if (file.size > 400_000) { toast(`${file.name} is too large to paste into a message (400 KB at most).`); continue; }
    const text = await file.text();
    if (text.includes("\0")) { toast(`${file.name} isn't a text file or an image, so Loom can't read it here.`); continue; }
    app.files.push({ name: file.name, text });
  }
  drawAttached();
}
function drawAttached() {
  const chip = (list) => list.map((item) => el("div", { class: "chip" }, item.url ? el("img", { src: item.url, alt: "" }) : null, el("span", {}, item.name),
    el("button", { type: "button", "aria-label": `Remove ${item.name}`, onclick: () => { list.splice(list.indexOf(item), 1); drawAttached(); } }, "✕")));
  $("attached").replaceChildren(...chip(app.images), ...chip(app.files));
}
$("attach").onclick = () => $("file").click();
$("file").onchange = () => { attach([...$("file").files]); $("file").value = ""; };
input.onpaste = (event) => { const files = [...event.clipboardData.files]; if (files.length) { event.preventDefault(); attach(files); } };
const box = document.querySelector(".box");
document.ondragover = (event) => { event.preventDefault(); box.classList.add("drop"); };
document.ondragleave = (event) => { if (!event.relatedTarget) box.classList.remove("drop"); };
document.ondrop = (event) => { event.preventDefault(); box.classList.remove("drop"); attach([...event.dataTransfer.files]); };

// ---------------------------------------------------------------- menus
const menu = { owner: "", items: [], at: 0 };
function showMenu(owner, anchor, items, { search = false } = {}) {
  Object.assign(menu, { owner, items: [], at: 0, anchor });
  const node = $("menu");
  const draw = (q = "") => {
    let group;
    menu.items = [];
    menu.at = 0;
    const rows = items.filter((i) => !q || `${i.label} ${i.note || ""} ${i.group || ""}`.toLowerCase().includes(q)).slice(0, 200).flatMap((item) => {
      const button = el("button", { type: "button", role: "menuitem", class: item.class, "aria-checked": item.checked === undefined ? undefined : String(item.checked),
        onmousedown: (ev) => ev.preventDefault(), onclick: () => { closeMenu(); item.run(); } }, item.label, item.note && el("small", {}, item.note));
      menu.items.push(button);
      const head = item.group && item.group !== group ? [el("h4", {}, (group = item.group))] : [];
      return [...head, button];
    });
    list.replaceChildren(...(rows.length ? rows : [el("div", { class: "empty" }, "Nothing matches.")]));
    mark();
  };
  const list = el("div");
  const field = search && el("input", { type: "search", placeholder: "Search", oninput: () => draw(field.value.trim().toLowerCase()), onkeydown: menuKeys });
  node.replaceChildren(...(field ? [field, list] : [list]));
  draw();
  node.hidden = false;
  const at = anchor.getBoundingClientRect ? anchor.getBoundingClientRect() : { left: anchor.clientX, top: anchor.clientY, bottom: anchor.clientY };
  const size = node.getBoundingClientRect();
  node.style.left = `${Math.max(8, Math.min(at.left, innerWidth - size.width - 8))}px`;
  node.style.top = `${at.top - size.height - 6 > 8 ? at.top - size.height - 6 : Math.min(at.bottom + 6, innerHeight - size.height - 8)}px`;
  if (field) field.focus();
}
const mark = () => menu.items.forEach((b, n) => { b.classList.toggle("at", n === menu.at); if (n === menu.at) b.scrollIntoView({ block: "nearest" }); });
function closeMenu() { $("menu").hidden = true; menu.owner = ""; }
function menuKeys(event) {
  if ($("menu").hidden) return false;
  if (event.key === "Escape") { closeMenu(); input.focus(); }
  else if (event.key === "ArrowDown") menu.at = Math.min(menu.items.length - 1, menu.at + 1);
  else if (event.key === "ArrowUp") menu.at = Math.max(0, menu.at - 1);
  else if (event.key === "Enter" || event.key === "Tab") menu.items[menu.at]?.click();
  else return false;
  event.preventDefault();
  event.stopPropagation();
  mark();
  return true;
}
document.addEventListener("mousedown", (event) => { if (!$("menu").hidden && !$("menu").contains(event.target)) closeMenu(); });

$("pick-model").onclick = () => {
  loadModels();
  const chosen = options().model || app.models.default;
  const local = options().local_only;
  showMenu("model", $("pick-model"), app.models.models.filter((m) => !local || m.local).map((m) => ({
    label: modelName(m.id), group: `${m.group}, ${m.local ? "free" : "billed"}`, checked: m.id === chosen, class: m.local ? "local" : "cloud",
    note: [m.ready ? "" : m.local ? "not running, click to start" : "no key set", m.context ? `${tokens(m.context)} context` : ""].filter(Boolean).join(", "),
    run: () => { setOption("model", m.id); if (m.local && !m.ready) startServer(m.id); },
  })), { search: app.models.models.length > 8 });
};
$("pick-mode").onclick = () => showMenu("mode", $("pick-mode"), MODES.map(([id, label, note]) => ({ label, note, checked: id === (options().mode || "default"), run: () => setOption("mode", id) })));
$("pick-effort").onclick = () => showMenu("effort", $("pick-effort"), EFFORTS.map(([id, label]) => ({ label, checked: id === (options().effort || ""), run: () => setOption("effort", id) })));
$("local-only").onclick = () => setOption("local_only", !options().local_only);
function chatMenu(id, anchor) {
  const row = chatRow(id);
  const on = (action, body) => api(`chats/${id}/${action}`, body || {}).catch(fail);
  showMenu("chat", anchor, [
    { label: "Rename", run: async () => { const title = await askText("Rename", "Title", row.title); if (title) on("rename", { title }); } },
    ...(row.kind === "code" ? [{ label: "Undo last file changes", note: "Restores what the last turn wrote", run: () => on("undo") }] : []),
    { label: "Compact", note: "Replace the conversation with a summary to free up context", run: () => on("compact") },
    ...(row.kind === "code" ? [{ label: "Copy terminal command", note: "Continue this session with loom -r", run: () => navigator.clipboard.writeText(`cd '${row.project.replaceAll("'", "'\\''")}' && loom -r ${row.thread_id}`).then(() => toast("Copied")) }] : []),
    { label: "Delete", class: "danger", run: async () => { if (await confirmBox(`Delete “${row.title || "this chat"}”?`, row.kind === "code" ? "The project's files are not touched." : "It can't be brought back.", "Delete")) on("delete"); } },
  ]);
}
$("chat-menu").onclick = () => chatMenu(app.current, $("chat-menu"));

// ---------------------------------------------------------------- side panel
const panel = { kind: "" };
function showPanel(kind, title, tools, ...body) {
  panel.kind = kind;
  $("panel-title").textContent = title;
  $("panel-tools").replaceChildren(...tools);
  $("panel-body").replaceChildren(...body);
  $("panel").hidden = false;
}
$("panel-close").onclick = () => { $("panel").hidden = true; $("panel-body").replaceChildren(); };
async function preview(code, lang) {
  try {
    const html = lang === "html" ? code : `<!doctype html><meta charset="utf-8"><style>html,body{height:100%;margin:0}body{display:grid;place-items:center}svg{max-width:96vw;max-height:96vh}</style>${code}`;
    const { url } = await api("preview", { html });
    const frame = el("iframe", { src: url, title: "Preview" });
    const save = el("button", { class: "quiet", type: "button", onclick: () => {
      const link = el("a", { href: URL.createObjectURL(new Blob([code])), download: lang === "html" ? "page.html" : "image.svg" });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    } }, "Save");
    showPanel("preview", "Preview", [save, el("button", { class: "quiet", type: "button", onclick: () => (frame.src = url) }, "Reload")], frame);
  } catch (error) { fail(error); }
}
async function showChanges() {
  const project = app.draft?.project || chatRow(app.current)?.project;
  try {
    const { git, branch, diff: text, untracked } = await api(`changes?project=${encodeURIComponent(project)}`);
    const again = el("button", { class: "quiet", type: "button", onclick: showChanges }, "Refresh");
    if (!git) return showPanel("changes", "Changes", [again], el("div", { class: "empty" }, "This folder isn't a git repository, so there is nothing to compare with."));
    const files = text.split(/^(?=diff --git )/m).filter((f) => f.startsWith("diff --git"));
    const nodes = files.map((f) => {
      const lines = f.trimEnd().split("\n");
      const name = (f.match(/^\+\+\+ b\/(.*)$/m) || f.match(/^--- a\/(.*)$/m) || f.match(/ b\/(.*)$/m) || [])[1] || "file";
      const hunks = lines.slice(Math.max(0, lines.findIndex((l) => l.startsWith("@@"))));
      const count = (c) => hunks.filter((l) => l[0] === c).length;
      return el("details", { class: "file", open: files.length <= 8 }, el("summary", {}, `${name}  `, el("span", { class: "local", style: "color:var(--good)" }, `+${count("+")} `), el("span", { style: "color:var(--bad)" }, `−${count("-")}`)), diff(hunks.slice(0, 3000)));
    });
    const fresh = untracked.map((name) => el("div", { class: "file" }, el("details", { class: "file" }, el("summary", {}, `${name}  `, el("span", { style: "color:var(--good)" }, "new")))));
    showPanel("changes", branch ? `Changes on ${branch}` : "Changes", [again], ...(nodes.length + fresh.length ? [...nodes, ...fresh] : [el("div", { class: "empty" }, "No uncommitted changes.")]));
  } catch (error) { fail(error); }
}
$("show-changes").onclick = () => (!$("panel").hidden && panel.kind === "changes" ? $("panel-close").click() : showChanges());
$("grip").onpointerdown = (event) => {
  $("grip").setPointerCapture(event.pointerId);
  document.body.classList.add("dragging");
  $("grip").onpointermove = (e) => ($("panel").style.width = `${Math.max(280, Math.min(innerWidth - 460, innerWidth - e.clientX))}px`);
  $("grip").onpointerup = () => { $("grip").onpointermove = null; document.body.classList.remove("dragging"); };
};

// ---------------------------------------------------------------- dialogs
function dialog(...children) {
  const node = $("dialog");
  node.replaceChildren(el("div", {}, ...children));
  node.showModal();
  return new Promise((done) => (node.onclose = () => done(node.returnValue)));
}
async function askText(title, label, value = "") {
  const field = el("input", { value, "aria-label": label, style: "width:100%;padding:7px 10px;border:1px solid var(--line);border-radius:7px;background:var(--sunk)" });
  const done = dialog(el("form", { method: "dialog" }, el("h2", {}, title), el("p", {}, label), field,
    el("div", { class: "actions", style: "margin-top:16px" }, el("button", { class: "primary", value: "ok" }, "OK"), el("button", { value: "" }, "Cancel"))));
  field.select();
  return (await done) === "ok" ? field.value.trim() : "";
}
async function confirmBox(title, text, yes) {
  return (await dialog(el("form", { method: "dialog" }, el("h2", {}, title), el("p", {}, text),
    el("div", { class: "actions" }, el("button", { class: "danger", value: "ok" }, yes), el("button", { value: "", autofocus: true }, "Cancel"))))) === "ok";
}
$("open-settings").onclick = async () => {
  try {
    const s = await api("settings");
    const save = async (key, value) => { try { await api("settings", { key, value }); toast("Saved. Applies from the next message."); await loadModels(); } catch (e) { fail(e); } };
    const row = (label, control) => el("label", { class: "row" }, el("span", {}, label), control);
    const pick = (key, list) => { const node = el("select", { onchange: () => save(key, node.value) }, list.map(([v, l]) => el("option", { value: v, selected: v === s.values[key] }, l))); return node; };
    const field = (key, value, props = {}) => { const node = el("input", { value, spellcheck: false, ...props, onchange: () => save(key, node.value.trim()) }); return node; };
    const names = { cloud_fallback: "fallback without a local model", escalation: "escalation for long prompts" };
    const theme = el("select", { onchange: () => setTheme(theme.value) }, [["", "Match the system"], ["dark", "Dark"], ["light", "Light"]].map(([v, l]) => el("option", { value: v, selected: v === (app.state.prefs.theme || "") }, l)));
    await dialog(el("h2", {}, "Settings"), row("Appearance", theme),
      row("Without a rule, tools", pick("permissions.default_mode", [["ask", "ask first"], ["allow", "run"], ["deny", "are refused"]])),
      row("Thinking", pick("models.effort", [["", "model's default"], ...s.efforts.map((e) => [e, e])])),
      row("Main model works", pick("models.orchestration", [["auto", "directly if local, through subagents if cloud"], ["direct", "always directly"], ["delegate", "always through subagents"]])),
      el("h3", {}, "Models by role"), el("p", {}, "Amber runs on this machine and is free. Blue is billed. The model menu in a chat overrides the main one."),
      ...s.roles.map((r) => row(names[r.role] || r.role, field(`role:${r.role}`, r.model, { "aria-label": r.role, class: r.local ? "local" : "cloud" }))),
      el("h3", {}, "Local servers"), row("Splash address", field("models.splash_endpoint", s.values["models.splash_endpoint"])), row("Ollama address", field("models.ollama_endpoint", s.values["models.ollama_endpoint"])),
      el("h3", {}, "Keys"), el("p", {}, `Stored in ${tilde(s.path)}. A saved key is never shown again.`),
      ...s.providers.filter((p) => p.available).flatMap((p) => p.keys.map((k) => row(k.label, field(`env:${k.key}`, "", { type: k.secret ? "password" : "text", placeholder: k.set ? "Set" : k.required ? "Not set" : "Optional", autocomplete: "off" })))),
      row("Web search (Tavily)", field("env:LOOM_SEARCH_API_KEY", "", { type: "password", placeholder: s.search.set ? "Set" : "Not set", autocomplete: "off" })),
      el("h3", {}, "MCP servers"), ...(s.mcp.length ? s.mcp.map((m) => { const on = el("input", { type: "checkbox", checked: m.enabled, onchange: () => save(`mcp:${m.name}`, String(on.checked)) }); return row(m.name, el("span", {}, on, ` ${m.target}`)); }) : [el("p", {}, "None configured.")]),
      el("p", { style: "margin-top:18px" }, `Permission rules, hooks and MCP servers are edited in ${tilde(s.path)}. Telemetry: ${s.privacy}. Loom ${app.state.version}.`),
      el("form", { method: "dialog", class: "actions" }, el("button", { class: "primary" }, "Done")));
    document.querySelectorAll("#dialog .row input").forEach((n) => n.blur());
  } catch (error) { fail(error); }
};
function setTheme(theme) {
  if (theme !== undefined) { app.state.prefs.theme = theme; api("prefs", { theme }).catch(fail); }
  const want = app.state.prefs.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = want;
}
matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => setTheme());

// ---------------------------------------------------------------- models and servers
async function loadModels() {
  app.models = await api("models").catch((e) => { fail(e); return app.models; });
  $("servers").replaceChildren(...Object.entries(app.models.servers).filter(([, s]) => s.installed || s.running).map(([name, s]) =>
    el("div", { title: s.endpoint }, el("i", { class: s.running ? "up" : "" }), `${name[0].toUpperCase()}${name.slice(1)} ${s.running ? "running" : "not running"}`)));
  drawHead();
}
async function startServer(id) {
  try {
    const { log } = await api("local/start", { model: id });
    toast(`Starting the local server. A first start downloads the model; progress is in ${tilde(log)}.`);
  } catch (error) { fail(error); }
}

// ---------------------------------------------------------------- window
document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-external]");
  if (link) { event.preventDefault(); api("open", { url: link.dataset.external }).catch(fail); }
});
document.addEventListener("keydown", (event) => {
  const cmd = mac ? event.metaKey : event.ctrlKey;
  if (cmd && event.key.toLowerCase() === "n") { event.preventDefault(); event.shiftKey ? start("code", app.draft?.project || chatRow(app.current)?.project || "") : start("chat"); }
  else if (cmd && event.key === ",") { event.preventDefault(); $("open-settings").click(); }
  else if (cmd && event.key.toLowerCase() === "b") { event.preventDefault(); $("toggle-side").click(); }
  else if (event.key === "Escape" && $("menu").hidden && !$("dialog").open && !$("stop").hidden) act("interrupt");
});
document.querySelectorAll("kbd[data-key]").forEach((k) => (k.textContent = mac ? `${k.dataset.key.startsWith("⇧") ? "⇧⌘" : "⌘"}N` : `Ctrl+${k.dataset.key.startsWith("⇧") ? "Shift+" : ""}N`));
$("toggle-side").onclick = () => document.body.classList.toggle("no-side");
$("new-chat").onclick = () => start("chat");
$("new-code").onclick = () => start("code");

await refresh();
setTheme();
listen();
start("chat");
loadModels();
setInterval(() => { if (!document.hidden) loadModels(); }, 60_000);
