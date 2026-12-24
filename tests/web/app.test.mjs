// The page, driven the way the host drives it: events come in on the stream,
// clicks go out as requests. What counts is what the user sees and what is sent.
import assert from "node:assert/strict";
import { test } from "node:test";
import { html } from "./dom.mjs";
import { chat, failure, loadPage, settle, snapshot } from "./load.mjs";

const MODELS = [
  { id: "splash/org/Main-GGUF:Q4", name: "org/Main-GGUF:Q4", local: true, ready: true, group: "Splash" },
  { id: "anthropic:big", name: "Big", local: false, ready: true, group: "Anthropic", effort: true },
];
const usage = (more = {}) => ({ local_tokens: 0, cloud_tokens: 0, cost_usd: 0, saved_usd: 0, estimated: false, ...more });
const receipt = (turn, roles = [], session = turn) => ({ turn: usage(turn), session: usage(session), roles });
const APPROVAL = { type: "approval", id: "ask1", name: "execute", args: { command: "rm -r build" }, reason: "requires approval", remember: "execute", diff: [] };

// A page with chat "a" open, by default in the middle of a turn.
async function opened({ events = [], row = {}, more = {}, routes = {}, chats = [] } = {}) {
  const a = chat("a", { status: "running", ...row });
  const page = await loadPage({ chats: [a, ...chats], models: MODELS, routes: { "chats/a": () => snapshot(a, events, more), ...routes } });
  await page.open("Chat a");
  page.say = (...list) => { list.forEach((e) => page.emit("a", e)); page.paint(); };
  return page;
}
const text = (delta, agent = "") => ({ type: "text", agent, delta });
const thinking = (delta, agent = "") => ({ type: "thinking", agent, delta });
const tool = (id, name, more = {}) => ({ type: "tool", id, name, agent: "", brief: "", args: {}, ...more });
const result = (id, body = "", more = {}) => ({ type: "tool_result", id, agent: "", name: "", text: body, truncated: false, error: false, ...more });

test("the page starts on a new chat and lists what the host has", async () => {
  const page = await loadPage({ chats: [chat("a"), chat("b", { kind: "chat", project: "" })], models: MODELS });
  assert.match(page.text(), /What do you want to know\?/);
  assert.equal(page.$("title").textContent, "New chat");
  assert.deepEqual(page.$("chats").querySelectorAll(".chat").map((b) => b.textContent), ["Chat a", "Chat b"]);
  assert.equal(page.$("pick-model").textContent, "Main:Q4");
  assert.equal(page.stream.url, "/api/events");
});

test("text arrives in one block, thinking and tools split it", async () => {
  const page = await opened();
  page.say({ type: "user", text: "hi <b>" }, { type: "turn_start", local: true }, text("One **t"), text("wo**"));
  assert.equal(page.one(".user").textContent, "hi <b>");
  assert.equal(html(page.all(".md")), '<div class="md"><p>One <strong>two</strong></p></div>');
  page.say(tool("t1", "read_file", { brief: "a.py" }), result("t1", "x\ny"), text("After"));
  assert.deepEqual(page.all(".md").map((n) => n.textContent), ["One two", "After"]);
  const order = page.log.children[0].children.map((n) => n.className);
  assert.deepEqual(order, ["user", "md", "work on-local", "md", "notice"]);
});

test("a delta is on screen after the next frame, and complete when the block ends", async () => {
  const page = await opened();
  page.emit("a", text("not yet"));
  assert.equal(page.one(".md").textContent, "");
  page.emit("a", { type: "turn_end", status: "complete", receipt: null });
  assert.equal(page.one(".md").textContent, "not yet");
});

test("thinking is folded away and says how long it took", async () => {
  const page = await opened();
  page.say(thinking("let me "), thinking("<see>"));
  const block = page.one(".think");
  assert.equal(block.querySelector("summary").textContent, "Thinking…");
  assert.equal(block.children[1].textContent, "let me <see>");
  page.clock.now += 4200;
  page.say(text("Answer"));
  assert.equal(block.querySelector("summary").textContent, "Thought for 4 s");
  assert.equal(block.open, false);
  assert.equal(page.all(".think").length, 1);
});

test("a tool card goes from running to its result", async () => {
  const page = await opened();
  page.say(tool("t1", "execute", { brief: "ls", args: { command: "ls -l" } }));
  const card = page.one(".tool");
  assert.equal(card.querySelector("summary").textContent, "Runlsrunning");
  assert.ok(card.classList.contains("busy"));
  page.say(result("t1", "a\nb\nc"));
  assert.equal(card.querySelector(".state").textContent, "3 lines");
  assert.ok(!card.classList.contains("busy") && !card.classList.contains("bad"));
  assert.deepEqual(card.querySelectorAll("pre").map((n) => n.textContent), ["ls -l", "a\nb\nc"]);
});

test("results: failed, declined, cut short, empty, unknown tool", async () => {
  const page = await opened();
  const state = (id, name, ...rest) => {
    page.say(tool(id, name), result(id, ...rest));
    const card = page.all(".tool").at(-1);
    return [card.querySelector("b").textContent, card.querySelector(".state").textContent, card.classList.contains("bad")];
  };
  assert.deepEqual(state("1", "execute", "error: no", { error: true }), ["Run", "failed", true]);
  assert.deepEqual(state("2", "execute", "[policy] declined"), ["Run", "not run", false]);
  assert.deepEqual(state("3", "my_mcp_tool", ""), ["my mcp tool", "done", false]);
  assert.deepEqual(state("4", "grep", "x", { truncated: true }), ["Search", "done", false]);
  assert.match(page.all(".tool").at(-1).textContent, /the model saw the rest/);
  page.say(result("nobody", "lost"));
  assert.equal(page.all(".tool").length, 4);
});

test("parallel tools each get their own result", async () => {
  const page = await opened();
  page.say(tool("1", "ls"), tool("2", "glob"), result("2", "second"), result("1", "first"));
  assert.deepEqual(page.all(".tool").map((n) => n.querySelector("pre").textContent), ["first", "second"]);
});

test("edits show a coloured diff, plans a checklist", async () => {
  const page = await opened();
  page.say(tool("1", "edit_file", { diff: ["@@ -1 +1 @@", "-<old>", "+new", " same"] }), result("1", "Updated"),
    tool("2", "write_todos", { todos: [{ status: "completed", content: "a" }, { status: "in_progress", content: "b" }, { status: "pending", content: "c" }] }), result("2", "ok"));
  assert.deepEqual(page.one(".diff").children.map((n) => [n.className, n.textContent]), [["h", "@@ -1 +1 @@"], ["d", "-<old>"], ["a", "+new"], ["", " same"]]);
  assert.deepEqual(page.one(".todos").children.map((n) => n.textContent), ["✓ a", "→ b", "· c"]);
  assert.equal(page.text().includes("Updated"), false, "the diff already says it");
});

test("a subagent's output stays inside its card", async () => {
  const page = await opened();
  page.say({ type: "turn_start", local: false }, tool("t", "task", { role: "coder", prompt: "Do it", model: "splash/org/Main-GGUF:Q4", local: true }),
    thinking("hm", "t"), tool("in", "ls", { agent: "t" }), result("in", "f", { agent: "t" }), text("inner", "t"), text("outer"));
  const card = page.one(".tool");
  assert.equal(card.querySelector("b").textContent, "coder");
  assert.equal(card.querySelector(".local").textContent, "Main:Q4");
  assert.ok(card.querySelector(".think") && card.querySelector(".tool"));
  assert.equal(card.querySelector(".md").textContent, "inner");
  assert.equal(page.all(".md").at(-1).textContent, "outer");
  assert.equal(card.contains(page.all(".md").at(-1)), false);
  page.say(result("t", "**done**"));
  assert.equal(card.querySelectorAll(".md").at(-1).textContent, "done");
  assert.equal(card.open, false);
});

test("unknown events, and events nobody can place, change nothing", async () => {
  const page = await opened();
  page.say(text("x"));
  const before = html(page.log);
  page.say({ type: "future_thing", text: "?" }, { type: "ready" }, { type: "error", text: "handled by the host" }, { type: "constructor" }, { type: "" });
  assert.equal(html(page.log), before);
});

test("events that were already shown, or belong to another chat, are not shown", async () => {
  const page = await opened({ events: [text("known")], more: { seq: 10 } });
  page.emit("a", text(" twice"), 10);
  page.emit("b", text(" foreign"), 11);
  page.emit("a", text(" new"), 12);
  page.paint();
  assert.equal(page.all(".md").map((n) => n.textContent).join("|"), "known new");
});

test("what is said while a chat is loading is added once, in order", async () => {
  let answer;
  const a = chat("a", { status: "running" });
  const page = await loadPage({ chats: [a], routes: { "chats/a": () => new Promise((done) => (answer = done)) } });
  await page.open("Chat a");
  page.emit("a", text("two "), 2);
  page.emit("a", text("three"), 3);
  answer(snapshot(a, [text("one two ")], { seq: 2 }));
  await settle();
  page.paint();
  assert.equal(page.one(".md").textContent, "one two three");
});

// ---------------------------------------------------------------- replay
const TURN = [
  { type: "user", text: "go", images: ["data:image/png;base64,AA"] }, { type: "turn_start", local: false },
  thinking("a"), thinking("b"), text("I will "), text("**look**.\n\n- x"), tool("1", "read_file", { brief: "a.py" }), result("1", "l1\nl2"),
  tool("2", "edit_file", { diff: ["-a", "+b"] }), { ...APPROVAL, name: "edit_file" }, { type: "approval_done", id: "ask1", choice: "yes" }, result("2", "ok"),
  tool("3", "task", { role: "coder", prompt: "p", model: "anthropic:big", local: false }), thinking("c", "3"), text("sub ", "3"), text("text", "3"),
  tool("4", "ls", { agent: "3" }), result("4", "f", { agent: "3" }), result("3", "report"),
  { type: "notice", level: "warn", text: "careful" }, text("Done"), text("."),
  { type: "turn_end", status: "complete", receipt: receipt({ local_tokens: 10, cloud_tokens: 20, cost_usd: 0.5 }) },
  { type: "undone", files: ["a.py"] }, { type: "compacted", ok: true },
];
// What the host stores: deltas joined per agent, no approval (server.py, store.py).
function recorded(events) {
  const out = [], open = new Map();
  for (const e of events) {
    if (e.type === "approval") continue;
    const block = open.get(e.agent ?? "");
    if ("delta" in e && block?.type === e.type) { block.delta += e.delta; continue; }
    open.delete(e.agent ?? "");
    out.push({ ...e });
    if ("delta" in e) open.set(e.agent, out.at(-1));
  }
  return out;
}

test("a reopened chat looks like it did when it was streamed", async () => {
  const live = await opened();
  live.say(...TURN);
  const replayed = await opened({ events: recorded(TURN), row: { status: "idle" } });
  // Live, cards that matter are unfolded; that is the only difference.
  const shown = (page) => html(page.log.children[0]).replaceAll(" open>", ">").replaceAll(" open ", " ");
  assert.equal(shown(replayed), shown(live));
  assert.ok(replayed.all(".tool").every((n) => !n.open));
  assert.equal(replayed.all(".notice").some((n) => /Starting|Working/.test(n.textContent)), false);
});

test("a chat reopened in the middle of a turn goes on where it was", async () => {
  const cut = 5; // within the first text
  const page = await opened({ events: recorded(TURN.slice(0, cut)), more: { seq: cut } });
  page.emit("a", TURN[cut], cut + 1);
  page.paint();
  assert.equal(page.one(".md").textContent, "I will look.x");
  assert.match(page.text(), /Working in the cloud/);
});

test("after a lost connection the chat is read again", async () => {
  const page = await opened({ events: [text("all of it")] });
  const reads = () => page.sent("chats/a").length;
  page.stream.onopen();
  await settle();
  assert.equal(reads(), 1, "the first connection has missed nothing");
  page.stream.onerror();
  await page.stream.onopen();
  await settle();
  assert.equal(reads(), 2);
  assert.equal(page.all(".md").length, 1);
});

// ---------------------------------------------------------------- approvals
test("an approval appears once, sends the choice and disappears", async () => {
  const page = await opened({ more: { approvals: [APPROVAL], seq: 1 } });
  page.emit("a", APPROVAL, 2);
  assert.equal(page.all(".ask").length, 1);
  const card = page.one(".ask");
  assert.equal(card.querySelector("h3").textContent, "Run?");
  assert.equal(card.querySelector("dl").textContent, "commandrm -r build");
  assert.equal(page.all(".notice").length, 0, "it waits, it does not work");
  page.button("Allow once").click();
  await settle();
  assert.deepEqual(page.sent("chats/a/answer"), [{ id: "ask1", choice: "yes", feedback: "" }]);
  page.say({ type: "approval_done", id: "ask1", choice: "yes" });
  assert.equal(page.all(".ask").length, 0);
  assert.equal(page.one(".notice").textContent, "Working");
  assert.equal(page.document.activeElement, page.$("input"));
});

test("always and no are sent as such, with what to do instead", async () => {
  const page = await opened();
  page.say({ ...APPROVAL, reason: "is outside the project" });
  assert.equal(page.document.activeElement.textContent, "Allow once");
  assert.equal(page.one(".ask").querySelector("h3").textContent, "Run is outside the project?");
  page.button("Always allow execute").click();
  page.one(".ask").querySelector("input").value = "use trash";
  page.button("Don't allow").click();
  await settle();
  assert.deepEqual(page.sent("chats/a/answer").map((b) => [b.choice, b.feedback]), [["always", ""], ["no", "use trash"]]);
});

test("two approvals are independent, and the end of the turn clears both", async () => {
  const page = await opened();
  page.say(APPROVAL, { ...APPROVAL, id: "ask2", args: { command: "two" } }, { type: "approval_done", id: "ask1", choice: "no" });
  assert.deepEqual(page.all(".ask").map((n) => n.querySelector("dd").textContent), ["two"]);
  assert.equal(page.all(".notice").length, 0, "still waiting for the other");
  page.say({ type: "turn_end", status: "interrupted", receipt: receipt({}) });
  assert.equal(page.all(".ask").length, 0);
});

test("an approval in another chat is announced, not shown here", async () => {
  const page = await opened({ chats: [chat("b")] });
  page.emit("b", APPROVAL);
  assert.equal(page.all(".ask").length, 0);
  assert.deepEqual(page.notes, [{ title: "Chat b", body: "Wants to run execute", tag: "b" }]);
  assert.ok(page.button("Chat b", page.$("chats")).querySelector(".unread"));
});

test("a finished plan can be carried out", async () => {
  const page = await opened();
  page.say({ type: "turn_end", status: "complete", receipt: null, plan_ready: true });
  page.button("Yes, accept edits").click();
  await settle();
  assert.deepEqual(page.sent("chats/a/options"), [{ mode: "accept-edits" }]);
  assert.match(page.sent("chats/a/send")[0].text, /APPROVED/);
  assert.equal(page.all(".ask").length, 0);
});

// ---------------------------------------------------------------- the end of a turn
const receiptOf = async (turn, { status = "complete", roles, session } = {}) => {
  const page = await opened();
  page.say({ type: "turn_end", status, receipt: receipt(turn, roles, session) });
  return page;
};
const line = (page) => page.one(".receipt").querySelector("button").textContent;

test("the receipt of a local turn is free", async () => {
  const page = await receiptOf({ local_tokens: 12_345, saved_usd: 0.25 });
  assert.equal(line(page), "12K tokens here, free, saved ~$0.250");
  assert.equal(page.one(".l").getAttribute("style"), "width:100%");
});

test("the receipt of a cloud turn has its price", async () => {
  assert.equal(line(await receiptOf({ cloud_tokens: 1500, cost_usd: 1.234 })), "1.5K in the cloud, $1.23");
  assert.equal(line(await receiptOf({ cloud_tokens: 999, cost_usd: 0.0004, estimated: true })), "999 in the cloud, about <$0.001");
  assert.equal(line(await receiptOf({ cloud_tokens: 2_500_000, cost_usd: 0.01 }, { session: { cost_usd: 3 } })), "2.5M in the cloud, $0.010, $3.00 this session");
});

test("a mixed receipt splits the bar and lists who used what", async () => {
  const page = await receiptOf({ local_tokens: 300, cloud_tokens: 100, cost_usd: 0.02 }, { roles: [
    { role: "orchestrator", model: "anthropic:big", local: false, calls: 2, input_tokens: 90, output_tokens: 10, cost_usd: 0.02 },
    { role: "coder", model: "splash/org/Main-GGUF:Q4", local: true, calls: 1, input_tokens: 200, output_tokens: 100, cost_usd: 0 }] });
  assert.deepEqual([".l", ".c"].map((s) => page.one(s).getAttribute("style")), ["width:75%", "width:25%"]);
  const table = page.one(".roles");
  assert.equal(table.hidden, true);
  page.one(".receipt").querySelector("button").click();
  assert.equal(table.hidden, false);
  assert.deepEqual(table.querySelector("tbody").children.map((r) => r.children.map((c) => c.textContent)),
    [["orchestrator", "Big", "2", "90", "10", "$0.020"], ["coder", "Main:Q4", "1", "200", "100", "free"]]);
});

test("stopped and failed turns say so, and nothing keeps running", async () => {
  assert.equal(line(await receiptOf({}, { status: "interrupted" })), "Stopped");
  assert.equal(line(await receiptOf({ local_tokens: 5 }, { status: "failed" })), "Failed, 5 tokens here, free");
  assert.equal(line(await receiptOf({})), "No tokens used");
  const page = await opened();
  page.say({ type: "turn_start", local: true }, tool("1", "execute"), { type: "notice", level: "bad", text: "The engine stopped <unexpectedly>" }, { type: "turn_end", status: "failed", receipt: null });
  assert.equal(page.one(".state").textContent, "stopped");
  assert.deepEqual(page.all(".notice").map((n) => [n.className, n.textContent]), [["notice bad", "The engine stopped <unexpectedly>"], ["notice bad", "The turn failed."]]);
});

test("the stop button is there while a turn runs, and interrupts it; so does Escape", async () => {
  const page = await opened();
  assert.equal(page.$("stop").hidden, false);
  assert.equal(page.$("send").textContent, "Queue");
  page.$("stop").click();
  page.document.body.dispatch("keydown", { key: "Escape" });
  await settle();
  assert.equal(page.sent("chats/a/interrupt").length, 2);
  page.emit("", { type: "chat", chat: chat("a", { status: "idle" }) });
  assert.equal(page.$("stop").hidden, true);
  assert.equal(page.$("send").textContent, "Send");
  page.document.body.dispatch("keydown", { key: "Escape" });
  assert.equal(page.sent("chats/a/interrupt").length, 2);
});

// ---------------------------------------------------------------- writing
test("the first message creates the chat, then sends", async () => {
  const b = chat("b", { kind: "chat", project: "" });
  const page = await loadPage({ routes: { chats: snapshot(b), "chats/b": snapshot(b) }, models: MODELS });
  page.$("input").value = "hello";
  page.$("input").dispatch("keydown", { key: "Enter", isComposing: true });
  page.$("input").dispatch("keydown", { key: "Enter", shiftKey: true });
  await settle();
  assert.equal(page.sent("chats").length, 0, "neither composing nor a new line sends");
  page.$("input").dispatch("keydown", { key: "Enter" });
  await settle();
  assert.deepEqual(page.sent("chats"), [{ kind: "chat", project: "", options: { mode: "default" } }]);
  assert.deepEqual(page.sent("chats/b/send"), [{ text: "hello", images: [] }]);
  assert.equal(page.$("input").value, "");
});

test("a message that could not be sent is given back", async () => {
  const page = await opened({ routes: { "chats/a/send": failure(500, "The engine is gone") } });
  page.$("input").value = "precious";
  page.$("composer").requestSubmit();
  await settle();
  assert.equal(page.$("input").value, "precious");
  assert.equal(page.$("toast").textContent, "The engine is gone");
  assert.equal(page.$("toast").hidden, false);
});

test("empty messages are not sent; /undo and /compact are actions", async () => {
  const page = await opened();
  for (const value of ["  ", "/undo", "/compact ", "/undo that please"]) {
    page.$("input").value = value;
    page.$("composer").requestSubmit();
    await settle();
  }
  assert.equal(page.sent("chats/a/undo").length, 1);
  assert.equal(page.sent("chats/a/compact").length, 1);
  assert.deepEqual(page.sent("chats/a/send").map((b) => b.text), ["/undo that please"]);
});

test("queued messages are listed and can be taken back", async () => {
  const page = await opened({ row: { queued: ["first <b>", "second"] }, routes: { "chats/a/unqueue": { text: "second" } } });
  const chips = page.$("queue").children;
  assert.deepEqual(chips.map((n) => n.querySelector("span").textContent), ["Next: first <b>", "Next: second"]);
  chips[1].querySelector("button").click();
  await settle();
  assert.deepEqual(page.sent("chats/a/unqueue"), [{ index: 1 }]);
  assert.equal(page.$("input").value, "second");
});

test("links in an answer are opened by the host", async () => {
  const page = await opened();
  page.say(text("[docs](https://e.org/x)"));
  const event = page.one("a").dispatch("click");
  await settle();
  assert.equal(event.defaultPrevented, true);
  assert.deepEqual(page.sent("open"), [{ url: "https://e.org/x" }]);
});

// ---------------------------------------------------------------- the list of chats
test("chats appear, change and disappear as the host says", async () => {
  const page = await opened({ row: { status: "idle" } });
  page.emit("", { type: "chat", chat: chat("b", { title: "<i>New</i>", status: "waiting", updated: "2026-02-01" }) });
  assert.deepEqual(page.$("chats").querySelectorAll(".chat").map((n) => n.textContent), ["<i>New</i>", "Chat a"]);
  assert.ok(page.$("chats").querySelector(".waiting"));
  page.emit("", { type: "chat", chat: chat("a", { title: "Renamed" }) });
  assert.equal(page.$("title").textContent, "Renamed");
  page.document.body.dispatch("keydown", { key: "k", metaKey: true });
  const field = page.$("menu").querySelector("input");
  field.value = "renam";
  field.dispatch("input");
  assert.deepEqual(page.$("menu").querySelectorAll("button").map((n) => n.querySelector("span").textContent), ["Renamedproj"]);
  page.emit("", { type: "deleted", id: "a" });
  assert.match(page.text(), /What do you want to know\?/);
});

test("an answer in another chat marks it until it is opened", async () => {
  const b = chat("b");
  const page = await opened({ chats: [b], routes: { "chats/b": snapshot(b) } });
  page.emit("b", { type: "turn_end", status: "complete", receipt: null });
  assert.ok(page.$("chats").querySelector(".unread"));
  await page.open("Chat b");
  assert.equal(page.$("chats").querySelector(".unread"), null);
});

test("the slower of two chats does not replace the one opened last", async () => {
  const pending = {};
  const rows = [chat("a"), chat("b")];
  const later = (id) => () => new Promise((done) => (pending[id] = done));
  const page = await loadPage({ chats: rows, routes: { "chats/a": later("a"), "chats/b": later("b") } });
  await page.open("Chat a");
  await page.open("Chat b");
  pending.b(snapshot(rows[1], [text("from b")]));
  await settle();
  pending.a(snapshot(rows[0], [text("from a")]));
  await settle();
  page.paint();
  assert.equal(page.text(), "from b");
});

// ---------------------------------------------------------------- the shape of a turn
const EDIT = ["--- a/src/a.py", "+++ b/src/a.py", "@@ -1,2 +1,2 @@", "--- old comment", "+new", "+two"];

test("several steps fold into one line once the agent goes on", async () => {
  const page = await opened();
  page.say(tool("1", "read_file"), result("1", "x"), tool("2", "read_file"), result("2", "x"), tool("3", "execute"));
  const group = page.one(".work");
  assert.ok(group.open && !group.classList.contains("sealed"), "work in progress stays in view");
  page.say(text("Done"));
  assert.equal(group.open, false);
  assert.equal(group.querySelector("summary").textContent, "Read 2 files, ran a command");
  page.say(result("3", "error", { error: true }));
  assert.equal(group.querySelector("summary").textContent, "Read 2 files, ran a command1 failed");
});

test("the turn's changed files are added up, without the refused ones", async () => {
  const page = await opened();
  page.say(tool("1", "edit_file", { diff: EDIT, stat: [2, 1] }), result("1", "ok"), tool("2", "write_file", { diff: EDIT, stat: [500, 0] }), result("2", "ok"),
    tool("3", "edit_file", { diff: ["+++ b/no.py", "+x"] }), result("3", "[policy] declined"), { type: "turn_end", status: "complete", receipt: null });
  const card = page.one(".changed");
  assert.match(card.textContent, /^1 file changed\+502−1/);
  assert.equal(card.querySelector(".row-file").textContent, "src/a.py+502−1");
  page.button("Undo", card).click();
  await settle();
  assert.equal(page.sent("chats/a/undo").length, 1);
  const counted = () => page.calls.filter((c) => c.path.startsWith("changes")).length;
  const before = counted();
  page.say({ type: "undone", files: ["src/a.py"] });
  assert.equal(counted(), before + 1, "the Changes button is counted again");
  assert.equal(page.button("Undo", card), undefined, "undo only reaches the last turn");
});

test("the plan stays above the message box while the turn runs", async () => {
  const page = await opened();
  page.say(tool("1", "write_todos", { todos: [{ status: "completed", content: "a" }, { status: "in_progress", content: "b" }] }));
  assert.equal(page.$("plan").hidden, false);
  assert.equal(page.$("plan").querySelector("summary").textContent, "b1 of 2");
  page.say({ type: "turn_end", status: "complete", receipt: null });
  assert.equal(page.$("plan").hidden, true);
});

test("a slash lists the commands, and Enter runs the one that fits", async () => {
  const page = await opened();
  const type = (value) => { page.$("input").value = value; page.$("input").dispatch("input"); };
  type("/");
  assert.equal(page.$("menu").querySelector("button").querySelector("span").textContent.startsWith("/diff"), true);
  type("/comp");
  page.$("input").dispatch("keydown", { key: "Enter" });
  await settle();
  assert.equal(page.sent("chats/a/compact").length, 1);
  assert.equal(page.sent("chats/a/send").length, 0);
  assert.equal(page.$("input").value, "");
});

test("the changes panel numbers the lines as the file has them", async () => {
  const diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -7,2 +7,3 @@\n same\n-old\n+new\n+more\n";
  const page = await opened({ routes: { changes: { git: true, branch: "main", diff, untracked: ["b.py"], truncated: true } } });
  assert.equal(page.$("show-changes").textContent, "Changes+2−1");
  page.$("show-changes").click();
  await settle();
  const lines = page.$("panel-body").querySelector(".diff").children.slice(1);
  assert.deepEqual(lines.map((n) => [n.dataset.n, n.textContent]), [["7", " same"], ["8", "-old"], ["8", "+new"], ["9", "+more"]]);
  assert.match(page.$("panel-body").textContent, /b\.pynew.*too large/);
});

test("the headers move the window only where they replace its title bar", async () => {
  for (const overlay_titlebar of [true, false]) {
    const page = await loadPage({ state: { overlay_titlebar } });
    const press = (id, detail) => page.$(id).dispatch("mousedown", { button: 0, detail });
    press("title", 1); press("title", 2); press("toggle-side", 1); press("input", 1);
    await settle();
    assert.deepEqual(page.calls.map((c) => c.path).filter((c) => c.startsWith("window")), overlay_titlebar ? ["window/drag", "window/zoom"] : []);
  }
});

test("a project folds, lists six sessions, and remembers how it was left", async () => {
  const page = await loadPage({ chats: Array.from({ length: 9 }, (_, n) => chat(`c${n}`)) });
  const rows = () => page.$("chats").querySelectorAll(".chat").length;
  assert.equal(rows(), 6);
  page.button("Show 3 more", page.$("chats")).click();
  assert.equal(rows(), 9);
  page.button("proj", page.$("chats")).click();
  assert.equal(rows(), 0);
  assert.deepEqual(page.sent("prefs").at(-1), { panel: { shut: ["/home/me/proj"] } });
});

// ---------------------------------------------------------------- known bugs
// Reported, not fixed yet; see the note in markdown.test.mjs.
async function race(between, first) {
  const pending = {};
  const rows = [chat("a"), chat("b")];
  const later = (id) => () => new Promise((done) => (pending[id] = done));
  const page = await loadPage({ chats: rows, routes: { "chats/a": later("a"), "chats/b": later("b") } });
  await page.open("Chat a");
  await between(page);
  await page.open("Chat b");
  pending.a(first(rows[0]));
  await settle();
  pending.b(snapshot(rows[1], [text("from b")]));
  await settle();
  page.paint();
  return page;
}

test("chat, New chat, other chat: the last one is shown", async () => {
  const page = await race((p) => p.$("new-chat").click(), (row) => snapshot(row, [text("from a")]));
  assert.equal(page.text(), "from b");
});

test("a chat that fails to load does not take the next one with it", async () => {
  const page = await race(() => {}, () => failure(404, "No such chat"));
  assert.equal(page.text(), "from b");
});
