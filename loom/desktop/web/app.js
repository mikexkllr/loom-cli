import { el, highlight, markdown, Streaming } from "/markdown.js";

const $ = (id) => document.getElementById(id);
const mac = navigator.platform.startsWith("Mac");
const MODES = [
  ["default", "Ask first", "Edits and commands wait for your approval", "hand"],
  ["accept-edits", "Accept edits", "File edits go through; commands still ask", "edit"],
  ["plan", "Plan", "Reads only, then proposes a plan to approve", "map"],
  ["yolo", "Auto-approve", "Nothing asks. Your deny rules still apply", "bolt"],
];
const EFFORTS = [["", "Default effort"], ["none", "No thinking"], ["low", "Low effort"], ["medium", "Medium effort"], ["high", "High effort"], ["xhigh", "Maximum effort"]];

const icon = (name) => el("i", { class: `i i-${name}` });
const pick = (id, name, text, more = "") => { $(id).className = `pick ${more}`; $(id).replaceChildren(typeof name === "string" ? icon(name) : name, el("span", {}, text), icon("chevron")); };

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
function ago(stamp) {
  const m = Math.max(0, (Date.now() - new Date(stamp).getTime()) / 60_000);
  return m < 1 ? "now" : m < 60 ? `${Math.floor(m)}m` : m < 1440 ? `${Math.floor(m / 60)}h` : m < 10_080 ? `${Math.floor(m / 1440)}d` : `${Math.floor(m / 10_080)}w`;
}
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
const ICONS = {
  read_file: "file", ls: "folder", glob: "search", grep: "search", write_file: "edit", edit_file: "edit", execute: "terminal",
  web_fetch: "globe", web_search: "globe", write_todos: "list", consult: "bulb", task: "agent", delete: "trash",
};
// What a folded run of tools says: [several, one].
const DID = {
  read_file: ["read # files", "read a file"], ls: ["listed # folders", "listed a folder"], glob: ["searched # times", "searched"],
  write_file: ["wrote # files", "wrote a file"], edit_file: ["made # edits", "made an edit"], execute: ["ran # commands", "ran a command"],
  web_fetch: ["fetched # pages", "fetched a page"], web_search: ["searched the web # times", "searched the web"], write_todos: ["updated the plan", "updated the plan"],
  task: ["used # subagents", "used a subagent"], consult: ["asked the advisor # times", "asked the advisor"], delete: ["deleted # files", "deleted a file"],
};
function summary(cards) {
  const count = new Map();
  for (const { event } of cards) { const kind = event.name === "grep" ? "glob" : DID[event.name] ? event.name : "other"; count.set(kind, (count.get(kind) || 0) + 1); }
  const said = [...count].map(([kind, n]) => (DID[kind] || ["used # other tools", "used another tool"])[n > 1 ? 0 : 1].replace("#", n)).join(", ");
  return said[0].toUpperCase() + said.slice(1);
}
const stat = (add, del) => el("span", { class: "stat" }, el("span", { class: "plus" }, `+${add}`), el("span", { class: "minus" }, `−${del}`));
// Transcripts from before the engine counted have only the diff itself.
const changedBy = (e) => e.stat || ["+", "-"].map((sign) => e.diff.filter((l) => l[0] === sign && !/^(\+\+\+|---) /.test(l)).length);
function copyButton(text, title) {
  const face = icon("copy");
  return el("button", { class: "icon", type: "button", title, "aria-label": title, onclick: async () => {
    await navigator.clipboard.writeText(text());
    face.className = "i i-check";
    setTimeout(() => (face.className = "i i-copy"), 1200);
  } }, face);
}

class Transcript {
  constructor(root, seq = 0) {
    Object.assign(this, { root, seq, early: [], tools: new Map(), asks: new Map(), lanes: new Map(), local: true, live: false, plan: null, edits: new Map(), answer: "", since: 0 });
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
      lane.open.node.classList.remove("thinking");
      lane.open.label.textContent = this.live && s > 0 ? `Thought for ${s} s` : "Thought";
    }
    lane.open = null;
  }
  work(lane, agent) {
    if (agent) return lane.node;
    if (!lane.work) {
      const label = el("summary");
      const steps = el("div", { class: "steps" });
      lane.work = { label, steps, cards: [], node: el("details", { class: `work ${this.local ? "on-local" : "on-cloud"}`, open: true }, label, steps) };
      this.root.append(lane.work.node);
    }
    return lane.work.steps;
  }
  // The agent has moved on: several steps fold into one line that says what they were.
  seal(lane) {
    const group = lane.work;
    lane.work = null;
    if (!group || group.cards.length < 2) return;
    group.sealed = true;
    group.node.classList.add("sealed");
    group.node.open = false;
    this.relabel(group);
  }
  relabel(group) {
    if (!group?.sealed) return;
    const failed = group.cards.filter((c) => c.node.classList.contains("bad")).length;
    group.label.replaceChildren(el("span", {}, summary(group.cards)), failed ? el("span", { class: "danger" }, `${failed} failed`) : "");
  }
  add(event) {
    const stick = atEnd();
    this[`on_${event.type}`]?.(event);
    if (stick) toEnd();
  }
  on_user(e) {
    this.closeAll();
    this.undo?.remove(); // it takes back the last turn only
    this.root.append(el("div", { class: "user" }, (e.images || []).map((src) => el("img", { src, alt: "Attached image" })), e.text, copyButton(() => e.text, "Copy message")));
    this.lanes.clear();
    this.edits.clear();
    this.setPlan(null);
    this.answer = "";
    this.since = this.live || !e.at ? Date.now() : e.at * 1000;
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
      else { this.seal(lane); this.answer = ""; this.root.append(node); }
      lane.open = { kind: "text", stream: new Streaming(node, preview) };
    }
    lane.open.stream.push(e.delta);
    if (!e.agent) this.answer += e.delta;
    this.keepBusyLast();
  }
  on_thinking(e) {
    const lane = this.lane(e.agent);
    if (lane.open?.kind !== "thinking") {
      this.close(lane);
      const label = el("summary", {}, "Thinking…");
      const body = el("div");
      const node = el("details", { class: "think thinking" }, label, body);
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
    const head = el("summary", {}, icon(ICONS[e.name] || "tool"), el("b", {}, e.role ? e.role : VERBS[e.name] || e.name.replaceAll("_", " ")));
    const node = el("details", { class: "tool busy" }, head);
    const steps = this.work(lane, e.agent);
    const card = { node, state, event: e, group: e.agent ? null : lane.work };
    card.group?.cards.push(card);
    if (e.name === "task" || e.name === "consult") {
      head.append(el("span", { class: "brief" }, e.prompt || ""),
        e.model && el("span", { class: e.local ? "local" : "cloud", title: e.local ? "Ran on this machine" : "Billed" }, modelName(e.model)) || "");
      card.sub = el("div", { class: `sub ${e.local ? "on-local" : "on-cloud"}` }, el("div", { class: "prompt" }, e.prompt || ""));
      node.append(card.sub);
      node.open = this.live;
    } else {
      head.append(el("span", { class: "brief" }, e.name === "write_todos" ? "" : e.brief || ""));
      if (e.todos) { node.append(todos(e.todos)); node.open = true; if (!e.agent) this.setPlan(e.todos); }
      else if (e.diff?.length) { head.append(stat(...changedBy(e))); node.append(el("div", { class: "out" }, diff(e.diff))); node.open = this.live; }
      else if (e.args?.command) node.append(el("div", { class: "out" }, el("pre", { class: "cmd" }, e.args.command)));
    }
    head.append(state);
    steps.append(node);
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
    card.state.classList.toggle("plain", card.state.textContent === "done");
    if (card.event.diff?.length && !e.error && !declined) {
      const name = card.event.diff.find((l) => l.startsWith("+++ "))?.replace(/^\+\+\+ (b\/)?/, "") || card.event.brief || "file";
      const sum = this.edits.get(name) || [0, 0];
      this.edits.set(name, changedBy(card.event).map((n, i) => n + sum[i]));
    }
    this.relabel(card.group);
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
      el("h3", {}, icon(ICONS[e.name] || "tool"), `${VERBS[e.name] || e.name}${e.reason === "requires approval" ? "?" : ` ${e.reason}?`}`),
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
    this.undo?.remove();
    this.root.append(el("div", { class: "notice" }, e.files.length ? `Restored ${e.files.length} file(s): ${e.files.join(", ")}` : "Nothing to undo."));
    if (this.live) countChanges();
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
    this.setPlan(null);
    if (this.edits.size) this.root.append(this.changed());
    if (e.receipt) this.root.append(...receipt(e, this.answer));
    else if (e.status !== "complete") this.root.append(el("div", { class: "notice bad" }, "The turn failed."));
    if (e.plan_ready && this.live) this.root.append(planCard());
    if (this.live) countChanges();
  }
  changed() {
    const files = [...this.edits];
    const sum = (n) => files.reduce((all, [, s]) => all + s[n], 0);
    this.undo = el("button", { class: "quiet", type: "button", title: "Restore what this turn wrote", onclick: () => act("undo") }, icon("undo"), "Undo");
    return el("div", { class: "changed" },
      el("header", {}, `${files.length} file${files.length > 1 ? "s" : ""} changed`, stat(sum(0), sum(1)), el("span", { class: "grow" }), this.undo,
        el("button", { class: "quiet", type: "button", onclick: showChanges }, icon("diff"), "Review")),
      files.map(([name, [add, del]]) => el("div", { class: "row-file" }, el("span", { title: name }, name), stat(add, del))));
  }
  setPlan(items) { this.plan = items; if (app.view === this) drawPlan(); }
  closeAll() { this.lanes.forEach((lane) => this.close(lane)); this.lanes.forEach((lane, id) => { if (!id) this.seal(lane); }); }
  busy(on, text) {
    this.spinner?.remove();
    this.spinner = null;
    if (!on) return;
    this.clock = el("span", { class: "clock" });
    this.spinner = el("div", { class: "notice" }, el("i", { class: "spin" }), el("span", { class: "doing" }, text || "Starting"), this.clock);
    this.root.append(this.spinner);
  }
  tick() {
    const s = Math.floor((Date.now() - this.since) / 1000);
    if (this.spinner && this.since && s > 0) this.clock.textContent = s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
  }
  keepBusyLast() { if (this.spinner && this.root.lastChild !== this.spinner) this.root.append(this.spinner); }
}

function todos(items) {
  const mark = { completed: "✓", in_progress: "→", pending: "·" };
  return el("ul", { class: "todos" }, items.map((t) => el("li", { class: t.status }, `${mark[t.status] || "·"} ${t.content}`)));
}
function drawPlan() {
  const items = app.view?.plan;
  $("plan").hidden = !items?.length;
  if (!items?.length) return $("plan").replaceChildren();
  const done = items.filter((t) => t.status === "completed").length;
  const now = items.find((t) => t.status === "in_progress") || items.find((t) => t.status !== "completed");
  $("plan").replaceChildren(el("details", { open: !!$("plan").querySelector("details")?.open },
    el("summary", {}, icon("list"), el("b", {}, now ? now.content : "All steps done"), el("span", { class: "count" }, `${done} of ${items.length}`)), todos(items)));
}
// `numbers` only where the lines are a file's own: an edit's diff counts from its first line.
function diff(lines, numbers = false) {
  let before = 0, after = 0;
  const colour = lines.length <= 600;
  return el("div", { class: "diff" }, lines.map((line) => {
    const kind = /^(\+\+\+ |--- |@@|diff |index |new file|deleted file|similarity|rename)/.test(line) ? "h" : line[0] === "+" ? "a" : line[0] === "-" ? "d" : "";
    const at = kind === "h" && line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)/);
    if (at) [before, after] = [+at[1], +at[2]];
    let n;
    if (kind !== "h") { n = kind === "d" ? before : after; if (kind !== "a") before++; if (kind !== "d") after++; }
    return el("div", { class: kind, "data-n": numbers && kind !== "h" ? String(n) : undefined }, colour && kind !== "h" && line ? [line[0], ...highlight(line.slice(1))].filter(Boolean) : line || " ");
  }));
}
function receipt(e, answer) {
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
    el("button", { type: "button", title: "Show who used what", onclick: () => (table.hidden = !table.hidden) }, parts.join(", ") || "No tokens used"),
    answer.trim() ? copyButton(() => answer.trim(), "Copy answer") : null);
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
const look = () => app.state.prefs.panel || {}; // how this window is arranged
function setLook(changes) {
  app.state.prefs.panel = { ...look(), ...changes };
  api("prefs", { panel: app.state.prefs.panel }).catch(fail);
}
const SHOWN = 6;
const unfolded = new Set(); // projects listed in full
const sorted = () => [...app.state.chats].sort((a, b) => b.updated.localeCompare(a.updated));
const named = (c) => c.title || (c.kind === "code" ? "New session" : "New chat");
function drawChats() {
  const rows = sorted();
  const line = (c) => el("div", { class: "line" }, el("button", { class: "chat", type: "button", "aria-current": String(c.id === app.current), onclick: () => open(c.id), title: c.title, "data-when": ago(c.updated),
      oncontextmenu: (ev) => { ev.preventDefault(); chatMenu(c.id, ev); } },
    el("span", {}, named(c)),
    c.status !== "idle" ? el("i", { class: c.status, title: c.status === "waiting" ? "Waiting for your approval" : "Working" }) : app.unread.has(c.id) ? el("i", { class: "unread", title: "New answer" }) : null),
  el("button", { class: "icon", type: "button", "aria-label": `Actions for ${named(c)}`, onclick: (ev) => chatMenu(c.id, ev.currentTarget) }, icon("more")));
  const shut = new Set(look().shut || []);
  const group = (key, name, sign, list, add, menu) => {
    const closed = shut.has(key);
    const fold = () => { closed ? shut.delete(key) : shut.add(key); setLook({ shut: [...shut] }); drawChats(); };
    const all = unfolded.has(key) || list.length <= SHOWN + 1;
    const shown = closed ? [] : list.filter((c, n) => all || n < SHOWN || c.id === app.current || c.status !== "idle" || app.unread.has(c.id));
    return el("section", { class: sign ? "in-project" : "" },
      el("h2", { oncontextmenu: menu && ((ev) => { ev.preventDefault(); menu(ev); }) },
        el("button", { type: "button", title: key, "aria-expanded": String(!closed), onclick: fold }, sign && icon(sign), el("span", {}, name), el("i", { class: `i i-right turn ${closed ? "shut" : ""}` })), add),
      shown.map(line),
      shown.length < list.length && !closed ? el("button", { class: "more-chats", type: "button", onclick: () => { unfolded.add(key); drawChats(); } }, `Show ${list.length - shown.length} more`) : null);
  };
  const chats = rows.filter((c) => c.kind === "chat");
  $("chats").replaceChildren(
    ...app.state.projects.map((p) => group(p, base(p), "folder", rows.filter((c) => c.kind === "code" && c.project === p),
      el("button", { class: "icon", type: "button", "aria-label": `New session in ${base(p)}`, title: "New session", onclick: () => start("code", p) }, icon("plus")),
      (at) => showMenu("project", at, [
        { label: "New session", icon: "compose", run: () => start("code", p) },
        { label: "Remove from the sidebar", icon: "close", note: "Files and sessions are kept", run: async () => { try { await api("projects/remove", { path: p }); await refresh(); } catch (e) { fail(e); } } },
      ]))),
    ...(chats.length ? [group("Chats", "Chats", "", chats)] : []));
}

// ---------------------------------------------------------------- find anything
function palette() {
  const key = (k) => (mac ? `⌘${k}` : `Ctrl+${k}`);
  const code = projectNow();
  showMenu("palette", null, [
    ...sorted().map((c) => ({ label: named(c), note: c.project ? base(c.project) : "", icon: c.kind === "code" ? "code" : "chat", group: "Recent", hint: ago(c.updated), run: () => open(c.id) })),
    { label: "New chat", icon: "compose", group: "Actions", hint: key("N"), run: () => start("chat") },
    { label: "New code session", icon: "code", group: "Actions", hint: mac ? "⇧⌘N" : "Ctrl+Shift+N", run: () => start("code", code) },
    { label: "Open a folder…", icon: "folder-plus", group: "Actions", run: pickFolder },
    ...(code ? [{ label: "Review changes", icon: "diff", group: "Actions", run: showChanges }] : []),
    { label: "Choose a model", icon: "server", group: "Actions", run: () => $("pick-model").click() },
    { label: "Show or hide the sidebar", icon: "side", group: "Actions", hint: key("B"), run: () => $("toggle-side").click() },
    { label: "Switch between light and dark", icon: "eye", group: "Actions", run: () => { setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light"); } },
    { label: "Settings", icon: "gear", group: "Actions", hint: key(","), run: () => $("open-settings").click() },
    ...app.state.projects.map((p) => ({ label: base(p), note: tilde(p), icon: "folder", group: "New session in", run: () => start("code", p) })),
  ], { search: "Search chats, projects and actions", brief: 8 });
}
$("open-search").onclick = palette;

async function open(id) {
  const ticket = (app.loading = ++app.tickets);
  Object.assign(app, { current: id, draft: null });
  app.unread.delete(id);
  const log = el("div");
  const view = (app.view = new Transcript(log));
  drawPlan();
  countChanges();
  drawChats();
  drawHead();
  grow(); // the start page's box is taller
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
  drawPlan();
  countChanges();
  const heading = kind === "chat" ? "What do you want to know?" : project ? `What should change in ${base(project)}?` : "Which project?";
  $("log").replaceChildren(el("div", { class: "start" }, el("h2", {}, heading)));
  const below = $("below");
  const ideas = (list) => el("div", { class: "ideas" }, list.map(([sign, label, text]) => el("button", { type: "button", onclick: () => { input.value = text; grow(); input.focus(); } }, icon(sign), label)));
  if (kind === "chat") {
    below.replaceChildren(ideas([
      ["gauge", "Draw a chart", "Draw a chart of "], ["code", "Build a small tool", "Build a small interactive page that "], ["bulb", "Explain something", "Explain, with an example, "]]),
      el("h3", {}, "Start a code session"), folders());
  } else if (!project) below.replaceChildren(folders());
  else {
    below.replaceChildren(ideas([
      ["map", "Explain the project", "Explain how this project is put together and where to start reading."],
      ["search", "Find a bug", "Look for a real bug in this project, show me how it fails, then fix it."],
      ["diff", "Review my changes", "Review my uncommitted changes. Look for bugs first, style last."]]));
    api(`terminal?project=${encodeURIComponent(project)}`).then((rows) => {
      if (!rows.length || app.draft?.project !== project) return;
      below.append(el("h3", {}, "Continue from the terminal"), el("div", { class: "choices" }, rows.slice(0, 6).map((r) =>
        el("button", { type: "button", onclick: async () => { try { const row = await api("terminal", { project, thread_id: r.thread_id }); upsert(await api(`chats/${row.id}`).then((s) => s.chat)); open(row.id); } catch (e) { fail(e); } } },
          icon("terminal"), el("b", {}, r.title.slice(0, 80)), el("span", {}, ago(r.updated))))));
    }).catch(fail);
  }
  $("input").focus();
}
function folders() {
  return el("div", { class: "choices" },
    app.state.projects.slice(0, 5).map((p) => el("button", { type: "button", onclick: () => start("code", p) }, icon("folder"), el("b", {}, base(p)), el("span", {}, tilde(p)))),
    el("button", { type: "button", onclick: pickFolder }, icon("folder-plus"), el("b", {}, "Open a folder…")));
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

const projectNow = () => app.draft?.project || chatRow(app.current)?.project || "";
function options() { return app.draft ? app.draft.options : chatRow(app.current)?.options || {}; }
function drawHead() {
  const row = app.draft || chatRow(app.current) || {};
  const opts = options();
  const code = row.kind === "code";
  $("title").textContent = app.draft ? (code ? "New code session" : "New chat") : row.title || "";
  $("main").classList.toggle("starting", !!app.draft);
  $("where").replaceChildren(...(row.project && !app.draft ? [icon("folder"), el("span", {}, base(row.project))] : []));
  $("where").title = row.project ? tilde(row.project) : "";
  document.title = $("title").textContent ? `${$("title").textContent} · Loom` : "Loom";
  $("chat-menu").hidden = !app.current;
  $("show-changes").hidden = !(code && row.project);
  const chosen = opts.model || app.models.default;
  pick("pick-model", el("i", { class: `dot ${chosen ? (isLocal(chosen) ? "local" : "cloud") : ""}` }), chosen ? modelName(chosen) : "Pick a model");
  $("pick-project").hidden = !app.draft;
  if (app.draft) pick("pick-project", row.project ? "folder" : "chat", row.project ? base(row.project) : code ? "Choose a folder" : "No project");
  $("pick-model").title = chosen ? `${chosen}: ${isLocal(chosen) ? "runs on this machine, free" : "runs in the cloud, billed"}` : "";
  $("pick-mode").hidden = !code;
  const mode = MODES.find(([id]) => id === (opts.mode || "default"));
  pick("pick-mode", mode[3], mode[1], `mode-${mode[0]}`);
  $("pick-mode").title = `${mode[2]} (Shift+Tab)`;
  $("pick-effort").hidden = !model(chosen)?.effort;
  pick("pick-effort", "gauge", EFFORTS.find(([id]) => id === (opts.effort || app.models.effort || ""))?.[1] || "Default effort");
  $("local-only").setAttribute("aria-pressed", String(!!opts.local_only));
  $("local-only").title = opts.local_only ? "Nothing in this chat goes to a cloud model" : "Keep this chat off every cloud model";
  const busy = row.status && row.status !== "idle";
  $("stop").hidden = !busy;
  $("send").replaceChildren(icon("up"), el("span", { class: "sr" }, busy ? "Queue" : "Send"));
  $("send").title = busy ? "Queue for after this turn" : "Send";
  $("input").placeholder = code ? (row.project ? "Describe the change. @ for files, / for commands" : "Choose a folder first") : "Message Loom";
  $("hint").textContent = opts.local_only && !isLocal(chosen) ? "Local only is on: this runs on your local general-purpose model instead." : code && opts.mode === "yolo" ? "Auto-approve is on: commands run without asking." : "";
  $("queue").replaceChildren(...(row.queued || []).map((text, index) => el("div", { class: "chip" }, el("span", {}, `Next: ${text}`),
    el("button", { class: "icon", type: "button", "aria-label": "Take back", onclick: async () => { const r = await act("unqueue", { index }); if (r?.text && !$("input").value) { $("input").value = r.text; grow(); } } }, icon("close")))));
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
function commands() {
  const row = chatRow(app.current);
  const code = (app.draft || row)?.kind === "code";
  // Enter takes the first, so the ones that change nothing come first.
  return [
    ...(projectNow() ? [{ label: "/diff", note: "Review uncommitted changes", icon: "diff", run: showChanges }] : []),
    ...(code ? [{ label: "/plan", note: "Read only, then propose a plan", icon: "map", run: () => setOption("mode", "plan") }] : []),
    { label: "/model", note: "Choose the model", icon: "server", run: () => $("pick-model").click() },
    { label: "/resume", note: "Find an earlier conversation", icon: "search", run: palette },
    { label: "/clear", note: "Start again with an empty conversation", icon: "compose", run: () => start(code ? "code" : "chat", projectNow()) },
    ...(row ? [{ label: "/compact", note: "Replace the conversation with a summary", icon: "compact", run: () => act("compact") }] : []),
    ...(row && code ? [{ label: "/undo", note: "Restore what the last turn wrote", icon: "undo", run: () => act("undo") }] : []),
    { label: "/config", note: "Settings", icon: "gear", run: () => $("open-settings").click() },
  ];
}
async function mention() {
  const typed = input.value.match(/^\/\w*$/);
  if (typed) {
    const fits = commands().filter((c) => c.label.startsWith(typed[0].toLowerCase()));
    if (fits.length) return showMenu("mention", document.querySelector(".box"), fits.map((c) => ({ ...c, run: () => { input.value = ""; grow(); c.run(); } })));
  }
  const project = projectNow();
  const found = input.value.slice(0, input.selectionStart).match(/(?:^|\s)@([\w./-]*)$/);
  if (!project || !found) { if (menu.owner === "mention") closeMenu(); return; }
  const files = await api(`files?project=${encodeURIComponent(project)}&q=${encodeURIComponent(found[1])}`).catch(() => []);
  if (!files.length) return closeMenu();
  showMenu("mention", document.querySelector(".box"), files.map((name) => ({ label: base(name), note: name, icon: "file", run: () => {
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
  const chip = (list) => list.map((item) => el("div", { class: "chip" }, item.url ? el("img", { src: item.url, alt: "" }) : icon("file"), el("span", {}, item.name),
    el("button", { class: "icon", type: "button", "aria-label": `Remove ${item.name}`, onclick: () => { list.splice(list.indexOf(item), 1); drawAttached(); } }, icon("close"))));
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
function showMenu(owner, anchor, items, { search = "", brief = 200 } = {}) {
  Object.assign(menu, { owner, items: [], at: 0, anchor });
  const node = $("menu");
  node.className = owner === "palette" ? "palette" : "";
  const draw = (q = "") => {
    let group;
    const seen = {};
    menu.items = [];
    menu.at = 0;
    const rows = items.filter((i) => !q || `${i.label} ${i.note || ""} ${i.group || ""}`.toLowerCase().includes(q))
      .filter((i) => q || (seen[i.group] = (seen[i.group] || 0) + 1) <= brief).slice(0, 200).flatMap((item) => {
      const button = el("button", { type: "button", role: "menuitem", class: item.class, "aria-checked": item.checked === undefined ? undefined : String(item.checked),
        onmousedown: (ev) => ev.preventDefault(), onclick: () => { closeMenu(); item.run(); } }, 
        typeof item.icon === "string" ? icon(item.icon) : item.icon?.(), el("span", {}, item.label, item.note && el("small", {}, item.note)), item.hint && el("kbd", {}, item.hint), item.checked && icon("check"));
      menu.items.push(button);
      const head = item.group && item.group !== group ? [el("h4", {}, (group = item.group))] : [];
      return [...head, button];
    });
    list.replaceChildren(...(rows.length ? rows : [el("div", { class: "empty" }, "Nothing matches.")]));
    mark();
  };
  const list = el("div");
  const field = search && el("input", { type: "search", placeholder: search, "aria-label": search, oninput: () => draw(field.value.trim().toLowerCase()), onkeydown: menuKeys });
  node.replaceChildren(...(field ? [field, list] : [list]));
  draw();
  node.hidden = false;
  if (!anchor) return field.focus();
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
    label: modelName(m.id), group: `${m.group}, ${m.local ? "free" : "billed"}`, checked: m.id === chosen, class: m.local ? "local" : "cloud", icon: () => el("i", { class: `dot ${m.local ? "local" : "cloud"}` }),
    note: [m.ready ? "" : m.local ? "not running, click to start" : "no key set", m.context ? `${tokens(m.context)} context` : ""].filter(Boolean).join(", "),
    run: () => { setOption("model", m.id); if (m.local && !m.ready) startServer(m.id); },
  })), { search: app.models.models.length > 8 ? "Search models" : "" });
};
$("pick-mode").onclick = () => showMenu("mode", $("pick-mode"), MODES.map(([id, label, note, sign]) => ({ label, note, icon: sign, checked: id === (options().mode || "default"), run: () => setOption("mode", id) })));
$("pick-effort").onclick = () => showMenu("effort", $("pick-effort"), EFFORTS.map(([id, label]) => ({ label, checked: id === (options().effort || ""), run: () => setOption("effort", id) })));
$("pick-project").onclick = () => showMenu("project", $("pick-project"), [
  { label: "No project", note: "Just a chat", icon: "chat", checked: app.draft?.kind === "chat", run: () => start("chat") },
  ...app.state.projects.map((p) => ({ label: base(p), note: tilde(p), icon: "folder", checked: p === app.draft?.project, run: () => start("code", p) })),
  { label: "Open a folder…", icon: "folder-plus", run: pickFolder },
], { search: app.state.projects.length > 8 ? "Search projects" : "" });
$("local-only").onclick = () => setOption("local_only", !options().local_only);
function chatMenu(id, anchor) {
  const row = chatRow(id);
  const on = (action, body) => api(`chats/${id}/${action}`, body || {}).catch(fail);
  showMenu("chat", anchor, [
    { label: "Rename", icon: "edit", run: async () => { const title = await askText("Rename", "Title", row.title); if (title) on("rename", { title }); } },
    ...(row.kind === "code" ? [{ label: "Undo last file changes", icon: "undo", note: "Restores what the last turn wrote", run: () => on("undo") }] : []),
    { label: "Compact", icon: "compact", note: "Replace the conversation with a summary to free up context", run: () => on("compact") },
    ...(row.kind === "code" ? [{ label: "Copy terminal command", icon: "terminal", note: "Continue this session with loom -r", run: () => navigator.clipboard.writeText(`cd '${row.project.replaceAll("'", "'\\''")}' && loom -r ${row.thread_id}`).then(() => toast("Copied")) }] : []),
    { label: "Delete", icon: "trash", class: "danger", run: async () => { if (await confirmBox(`Delete “${row.title || "this chat"}”?`, row.kind === "code" ? "The project's files are not touched." : "It can't be brought back.", "Delete")) on("delete"); } },
  ]);
}
$("chat-menu").onclick = () => chatMenu(app.current, $("chat-menu"));

// ---------------------------------------------------------------- side panel
const panel = { kind: "" };
function showPanel(kind, title, note, tools, ...body) {
  panel.kind = kind;
  $("panel-note").replaceChildren(...[note].flat());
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
    const save = el("button", { class: "icon", type: "button", title: "Save", "aria-label": "Save", onclick: () => {
      const link = el("a", { href: URL.createObjectURL(new Blob([code])), download: lang === "html" ? "page.html" : "image.svg" });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    } }, icon("save"));
    showPanel("preview", "Preview", "", [save, el("button", { class: "icon", type: "button", title: "Reload", "aria-label": "Reload", onclick: () => (frame.src = url) }, icon("refresh"))], frame);
  } catch (error) { fail(error); }
}
async function readChanges(project) {
  const { git, branch = "", diff: text = "", untracked = [], truncated } = await api(`changes?project=${encodeURIComponent(project)}`);
  const files = text.split(/^(?=diff --git )/m).filter((f) => f.startsWith("diff --git")).map((f) => {
    const lines = f.trimEnd().split("\n");
    const name = (f.match(/^\+\+\+ b\/(.*)$/m) || f.match(/^--- a\/(.*)$/m) || f.match(/ b\/(.*)$/m) || [])[1] || "file";
    const from = lines.findIndex((l) => l.startsWith("@@"));
    const hunks = from < 0 ? [] : lines.slice(from);
    const count = (c) => hunks.filter((l) => l[0] === c).length;
    return { name, hunks, add: count("+"), del: count("-") };
  });
  return { git, branch, files, untracked, truncated, add: files.reduce((n, f) => n + f.add, 0), del: files.reduce((n, f) => n + f.del, 0) };
}
function drawCount(changes) {
  const some = changes?.files.length || changes?.untracked.length;
  $("show-changes").replaceChildren(icon("diff"), "Changes", ...(some ? [stat(changes.add, changes.del)] : []));
}
// The number on the Changes button, and the panel if it is open.
async function countChanges() {
  const project = projectNow();
  const open = !$("panel").hidden && panel.kind === "changes";
  if (open && !project) $("panel-close").click();
  drawCount(null);
  if (!project) return;
  if (open) return showChanges();
  const changes = await readChanges(project).catch(() => null); // the panel says what is wrong
  if (project === projectNow()) drawCount(changes);
}
async function showChanges() {
  const project = projectNow();
  try {
    const changes = await readChanges(project);
    if (project !== projectNow()) return;
    drawCount(changes);
    const { git, branch, files, untracked, truncated, add, del } = changes;
    const again = el("button", { class: "icon", type: "button", title: "Refresh", "aria-label": "Refresh", onclick: showChanges }, icon("refresh"));
    if (!git) return showPanel("changes", "Changes", "", [again], el("div", { class: "empty" }, "This folder isn't a git repository, so there is nothing to compare with."));
    const nodes = files.map((f) => el("details", { class: "file", open: files.length <= 8 },
      el("summary", {}, el("span", { title: f.name }, f.name), stat(f.add, f.del)),
      f.hunks.length ? diff(f.hunks.slice(0, 3000), true) : el("div", { class: "empty" }, "No text to compare.")));
    const fresh = untracked.map((name) => el("div", { class: "file fresh" }, el("summary", {}, el("span", { title: name }, name), el("span", { class: "stat plus" }, "new"))));
    showPanel("changes", "Changes", [...(branch ? [`on ${branch}  `] : []), ...(files.length ? [stat(add, del)] : [])], [again],
      ...(nodes.length + fresh.length ? [...nodes, ...fresh] : [el("div", { class: "empty" }, "No uncommitted changes.")]),
      ...(truncated ? [el("div", { class: "empty" }, "The rest of this diff is too large to show here.")] : []));
  } catch (error) { fail(error); }
}
$("show-changes").onclick = () => (!$("panel").hidden && panel.kind === "changes" ? $("panel-close").click() : showChanges());
function drag(grip, move, done) {
  grip.onpointerdown = (event) => {
    grip.setPointerCapture(event.pointerId);
    document.body.classList.add("dragging");
    grip.onpointermove = move;
    grip.onpointerup = grip.onpointercancel = () => { grip.onpointermove = grip.onpointerup = grip.onpointercancel = null; document.body.classList.remove("dragging"); done(); };
  };
}
drag($("grip"), (e) => ($("panel").style.width = `${Math.max(280, Math.min(innerWidth - 460, innerWidth - e.clientX))}px`), () => setLook({ width: $("panel").style.width }));
drag($("side-grip"), (e) => ($("sidebar").style.width = `${Math.max(200, Math.min(420, e.clientX))}px`), () => setLook({ side: $("sidebar").style.width }));

// ---------------------------------------------------------------- dialogs
function dialog(...children) {
  const node = $("dialog");
  node.className = "";
  node.replaceChildren(el("div", {}, ...children));
  node.showModal();
  return new Promise((done) => (node.onclose = () => done(node.returnValue)));
}
async function askText(title, label, value = "") {
  const field = el("input", { value, "aria-label": label, class: "field" });
  const done = dialog(el("form", { method: "dialog" }, el("h2", {}, title), el("p", {}, label), field,
    el("div", { class: "actions" }, el("button", { type: "button", onclick: () => $("dialog").close("") }, "Cancel"), el("button", { class: "primary", value: "ok" }, "OK"))));
  field.select();
  return (await done) === "ok" ? field.value.trim() : "";
}
async function confirmBox(title, text, yes) {
  return (await dialog(el("form", { method: "dialog" }, el("h2", {}, title), el("p", {}, text),
    el("div", { class: "actions" }, el("button", { value: "", autofocus: true }, "Cancel"), el("button", { class: "danger", value: "ok" }, yes))))) === "ok";
}
$("open-settings").onclick = async () => {
  try {
    const s = await api("settings");
    const save = async (key, value) => { try { await api("settings", { key, value }); toast("Saved. Applies from the next message."); await loadModels(); } catch (e) { fail(e); } };
    const row = (label, control) => el("label", { class: "row" }, el("span", {}, label), control);
    const choose = (key, list) => { const node = el("select", { onchange: () => save(key, node.value) }, list.map(([v, l]) => el("option", { value: v, selected: v === s.values[key] }, l))); return node; };
    const field = (key, value, props = {}) => { const node = el("input", { value, spellcheck: false, ...props, onchange: () => save(key, node.value.trim()) }); return node; };
    const names = { orchestrator: "Main model", cloud_fallback: "Without a local model", escalation: "Long prompts" };
    const title = (role) => names[role] || role[0].toUpperCase() + role.slice(1).replaceAll("-", " ");
    const theme = el("select", { onchange: () => setTheme(theme.value) }, [["", "Match the system"], ["dark", "Dark"], ["light", "Light"]].map(([v, l]) => el("option", { value: v, selected: v === (app.state.prefs.theme || "") }, l)));
    const panes = [
      ["gear", "General", row("Appearance", theme),
        row("Tools without a rule", choose("permissions.default_mode", [["ask", "Ask first"], ["allow", "Run"], ["deny", "Are refused"]])),
        row("Thinking", choose("models.effort", [["", "Model's default"], ...s.efforts.map((e) => [e, e[0].toUpperCase() + e.slice(1)])])),
        row("How the main model works", choose("models.orchestration", [["auto", "Directly if local, else through subagents"], ["direct", "Always directly"], ["delegate", "Always through subagents"]])),
        el("p", { style: "margin-top:16px" }, `Permission rules, hooks and MCP servers are edited in ${tilde(s.path)}.`)],
      ["agent", "Models", el("p", {}, "Amber runs on this machine and is free. Blue is billed. The model menu in a chat overrides the main one."),
        el("datalist", { id: "known-models" }, app.models.models.map((m) => el("option", { value: m.id }))),
        ...s.roles.map((r) => row(title(r.role), field(`role:${r.role}`, r.model, { "aria-label": r.role, list: "known-models", class: r.local ? "local" : "cloud" })))],
      ["key", "Keys", el("p", {}, `Stored in ${tilde(s.path)}. A saved key is never shown again.`),
        ...s.providers.filter((p) => p.available).flatMap((p) => p.keys.map((k) => row(k.label, field(`env:${k.key}`, "", { type: k.secret ? "password" : "text", placeholder: k.set ? "Set" : k.required ? "Not set" : "Optional", autocomplete: "off" })))),
        row("Web search (Tavily)", field("env:LOOM_SEARCH_API_KEY", "", { type: "password", placeholder: s.search.set ? "Set" : "Not set", autocomplete: "off" }))],
      ["server", "Local servers", row("Splash address", field("models.splash_endpoint", s.values["models.splash_endpoint"])), row("Ollama address", field("models.ollama_endpoint", s.values["models.ollama_endpoint"]))],
      ["plug", "MCP servers", ...(s.mcp.length ? s.mcp.map((m) => { const on = el("input", { type: "checkbox", checked: m.enabled, onchange: () => save(`mcp:${m.name}`, String(on.checked)) }); return row(m.name, el("span", {}, on, ` ${m.target}`)); }) : [el("p", {}, `None configured. Add them in ${tilde(s.path)}.`)])],
    ].map(([sign, name, ...body]) => ({ sign, name, node: el("section", {}, el("h2", {}, name), ...body) }));
    const tabs = panes.map((p) => el("button", { type: "button", onclick: () => show(p) }, icon(p.sign), p.name));
    const show = (p) => panes.forEach((q, n) => { q.node.hidden = q !== p; tabs[n].setAttribute("aria-current", String(q === p)); });
    show(panes[0]);
    const closed = dialog(el("div", { class: "settings" }, el("nav", {}, el("b", {}, "Settings"), ...tabs, el("small", {}, `Loom ${app.state.version}, telemetry: ${s.privacy}`)),
      el("div", { class: "panes" }, el("form", { method: "dialog" }, el("button", { class: "icon", "aria-label": "Close settings" }, icon("close"))), ...panes.map((p) => p.node))));
    $("dialog").className = "wide";
    await closed;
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
    el("div", { title: `${s.running ? "Running" : "Not running"} at ${s.endpoint}` }, el("i", { class: `dot ${s.running ? "up" : ""}` }), `${name[0].toUpperCase()}${name.slice(1)}`)));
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
// With the title bar gone the page's headers do its job: drag, and double-click to zoom.
document.addEventListener("mousedown", (event) => {
  if (!app.state.overlay_titlebar || event.button || !event.target.closest("[data-drag]") || event.target.closest("button")) return;
  event.preventDefault();
  api(`window/${event.detail === 2 ? "zoom" : "drag"}`, {}).catch(fail);
});
document.addEventListener("keydown", (event) => {
  const cmd = mac ? event.metaKey : event.ctrlKey;
  if (cmd && event.key.toLowerCase() === "n") { event.preventDefault(); event.shiftKey ? start("code", projectNow()) : start("chat"); }
  else if (cmd && event.key.toLowerCase() === "k") { event.preventDefault(); if (!$("dialog").open) menu.owner === "palette" ? closeMenu() : palette(); }
  else if (cmd && event.key === ",") { event.preventDefault(); $("open-settings").click(); }
  else if (cmd && event.key.toLowerCase() === "b") { event.preventDefault(); $("toggle-side").click(); }
  else if (event.key === "Escape" && $("menu").hidden && !$("dialog").open && !$("stop").hidden) act("interrupt");
});
document.querySelectorAll("kbd[data-key]").forEach((k) => (k.textContent = mac ? k.dataset.key.replace(/(?=\w)/, "⌘") : `Ctrl+${k.dataset.key.replace("⇧", "Shift+")}`));
$("toggle-side").onclick = () => setLook({ hidden: document.body.classList.toggle("no-side") });
$("new-chat").onclick = () => start("chat");
$("new-code").onclick = () => start("code");

await refresh();
setTheme();
document.body.classList.toggle("overlay", !!app.state.overlay_titlebar);
document.body.classList.toggle("no-side", !!look().hidden);
if (look().side) $("sidebar").style.width = look().side;
if (look().width) $("panel").style.width = look().width;
listen();
start("chat");
loadModels();
setInterval(() => { if (!document.hidden) loadModels(); }, 60_000);
setInterval(() => app.view?.tick(), 1000);
setInterval(() => { if (!document.hidden && $("menu").hidden) drawChats(); }, 60_000);
